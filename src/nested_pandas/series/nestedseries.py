from functools import wraps
from typing import Any

import pandas as pd
from pandas.api.extensions import no_default

from nested_pandas._indexing import (
    ValueWrappingILocIndexer,
    ValueWrappingLocIndexer,
    warns_on_chained_assignment,
)
from nested_pandas.series._registry import get_series_class, register_series_class, series_from_manager
from nested_pandas.series.dtype import NestedDtype, table_orient_for_nested

__all__ = ["NestedSeries"]


def nested_only(func):
    """Decorator to designate certain functions can only be used with NestedDtype."""

    @wraps(func)  # This ensures the original function's metadata is preserved
    def wrapper(*args, **kwargs):
        if not isinstance(args[0].dtype, NestedDtype):
            raise TypeError(f"'{func.__name__}' can only be used with a NestedDtype, not '{args[0].dtype}'.")

        result = func(*args, **kwargs)
        return result

    return wrapper


class _NestedSeriesResult(pd.Series):
    """The result of an operation on a NestedSeries that is not of NestedDtype, until pandas finalizes
    it, which turns it into a plain pandas Series.

    It only exists for ``pd.concat`` of nested series of different dtypes.
    pandas has no common dtype for them, so it concatenates them as objects,
    which are no longer nested. The one moment to refuse it is when pandas
    calls ``__finalize__`` on the result, with the series that were
    concatenated, and it calls that of the class of the result. So the
    result must be of a class of ours, although it is not nested any more.
    """

    def __finalize__(self, other, method=None, **kwargs):
        """Refuse a concatenation of nested series of different dtypes, and hand back a plain pandas
        Series finalized as usual, see :meth:`pandas.Series.__finalize__`."""
        if method == "concat":
            # The distinct NestedDtype objects of the series that were concatenated. A nested dtype is
            # compared as a whole: the names, the order and the types of its sub-columns.
            dtypes = {obj.dtype for obj in other.objs if isinstance(obj, pd.Series)}
            nested_dtypes = sorted((dtype for dtype in dtypes if isinstance(dtype, NestedDtype)), key=str)
            if len(nested_dtypes) > 1:
                raise TypeError(
                    f"Cannot concatenate nested series of different dtypes, {nested_dtypes[0]} and "
                    f"{nested_dtypes[1]}. Cast them to the same dtype first, with astype()."
                )
        return pd.Series(self, copy=False).__finalize__(other, method=method, **kwargs)


def _series_for_dtype_or_result(data=None, *args, **kwargs) -> pd.Series:
    """Build a Series in the class registered for its dtype, as
    :func:`nested_pandas.series._registry.series_for_dtype` does, or else as a
    :class:`_NestedSeriesResult`, see ``NestedSeries._constructor``"""
    series = pd.Series(data, *args, **kwargs)
    series_class = get_series_class(series.dtype) or _NestedSeriesResult
    return series_class(series, copy=False)


class NestedSeries(pd.Series):
    """
    A Series that can contain nested data structures, such as lists or data-frames.
    This class extends the functionality of a standard pandas Series to handle nested data.

    A single DataFrame can be assigned to one or more rows with ``[]``,
    ``.loc``, ``.iloc``, :meth:`fillna`, :meth:`where` and :meth:`mask`, which
    plain pandas Series holding nested data reject or misread. So can, with
    ``[]``, ``.loc`` and ``.iloc``, a dict of the nested columns.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    @property
    def _constructor(self):
        """Constructor pandas uses for the results of Series operations.

        Results that are still of NestedDtype, such as slices, ``take``,
        ``copy`` or boolean filtering, stay a NestedSeries. Results of any
        other dtype, such as ``isna()``, become a plain pandas Series, by way
        of :class:`_NestedSeriesResult`.
        """
        return _series_for_dtype_or_result

    def _constructor_from_mgr(self, mgr, axes):
        """Build the result of a Series operation from its block manager, as :attr:`_constructor`
        would, but directly in its class.

        pandas' own version builds a pandas Series and passes it to
        :attr:`_constructor`, which builds two more. This is what most
        operations go through, such as slicing and ``copy``, and it makes
        them as fast as on a pandas Series. It relies on pandas internals,
        and can be removed without changing any result.
        """
        return series_from_manager(mgr, axes, default=_NestedSeriesResult)

    def _wrap_nested_value(self, value: Any, *, mappings: bool = False) -> Any:
        """Wrap a DataFrame value so that pandas passes it to the extension array as one element.

        pandas inspects a DataFrame value before the extension array is
        consulted, taking it for a frame to align with the series. With
        ``mappings``, a dict of the nested columns is wrapped too. Other
        values, and any value when the dtype is not a NestedDtype, are
        unchanged.
        """
        if not isinstance(self.dtype, NestedDtype):
            return value
        return self.dtype.construct_array_type()._wrap_element(value, self.dtype, mappings=mappings)

    def _wrap_assigned_value(self, key: Any, value: Any, *, positional: bool = False) -> Any:
        """The value to assign with ``.loc`` or ``.iloc``, see :mod:`nested_pandas._indexing`: a
        DataFrame, or a dict of the nested columns, wrapped as one element."""
        return self._wrap_nested_value(value, mappings=True)

    @property
    def loc(self) -> ValueWrappingLocIndexer:
        """Label-based indexer, see :attr:`pandas.Series.loc`. A DataFrame is assigned as one element to
        each selected row."""
        return ValueWrappingLocIndexer("loc", self)

    @property
    def iloc(self) -> ValueWrappingILocIndexer:
        """Position-based indexer, see :attr:`pandas.Series.iloc`. A DataFrame is assigned as one element
        to each selected row."""
        return ValueWrappingILocIndexer("iloc", self)

    def fillna(self, value=None, **kwargs):
        """Fill missing rows, see :meth:`pandas.Series.fillna`. ``value`` may be a DataFrame, which fills
        every missing row."""
        return super().fillna(self._wrap_nested_value(value), **kwargs)

    def where(self, cond, other=no_default, **kwargs):
        """Keep the rows where ``cond`` is True, see :meth:`pandas.Series.where`. ``other`` may be a
        DataFrame, which replaces every other row."""
        return super().where(cond, self._wrap_nested_value(other), **kwargs)

    def mask(self, cond, other=no_default, **kwargs):
        """Replace the rows where ``cond`` is True, see :meth:`pandas.Series.mask`. ``other`` may be a
        DataFrame, which replaces every one of these rows."""
        return super().mask(cond, self._wrap_nested_value(other), **kwargs)

    def _repr_html_(self) -> str | None:
        """HTML repr of a nested series: its cells rendered as in a one-column NestedFrame.

        Plain pandas Series have no HTML repr, so for any other dtype this
        returns None and notebooks show the text repr.
        """
        if not isinstance(self.dtype, NestedDtype):
            return None
        # Imported here because nestedframe.core imports this module
        from nested_pandas.nestedframe.core import NestedFrame

        return NestedFrame(self.to_frame())._repr_html_()

    @property
    @nested_only
    def columns(self):
        """Returns the names of the nested columns of the nested series as a list."""
        return self.nest.columns

    @property
    @nested_only
    def flat_length(self):
        """Returns the length of the flattened nested series."""
        return self.nest.flat_length

    @nested_only
    def len(self):
        """Returns the lengths of the list-packed nested series."""
        return self.nest.len()

    def __getitem__(self, key):
        """Equip getitem with ability to handle nested data."""

        # Pure pandas Series behavior if not a NestedDtype
        if not isinstance(self.dtype, NestedDtype):
            return super().__getitem__(key)

        # Return a flattened series for a single column
        if isinstance(key, str) and key in self.columns:
            return self.nest[key]

        # For list-like keys, perform sub-column selection
        elif isinstance(key, list | tuple) and all(isinstance(k, str) for k in key):
            return self.nest[key]

        # Handle boolean masking. A mask over the flat rows of the nested dataframes filters these
        # rows. A mask over the rows of the series itself selects rows, as in pandas, which is also
        # what methods such as dropna() rely on. One that could be either is taken as a flat mask.
        if isinstance(key, pd.Series) and pd.api.types.is_bool_dtype(key.dtype):
            is_row_mask = len(key) == len(self) and key.index.equals(self.index)
            if is_row_mask and len(key) != self.flat_length:
                return super().__getitem__(key)
            return self.nest[key]

        # Otherwise, fall back to the default behavior
        return super().__getitem__(key)

    @warns_on_chained_assignment
    def __setitem__(self, key, value):
        """Equip setitem with ability to handle nested data."""
        # Pure pandas Series behavior if not a NestedDtype
        if not isinstance(self.dtype, NestedDtype):
            return super().__setitem__(key, value)

        # Use nest setitem when setting on a single field
        if isinstance(key, str) and key in self.columns:
            self.nest[key] = value
            return

        return super().__setitem__(key, self._wrap_nested_value(value, mappings=True))

    def to_json(self, path_or_buf=None, *, orient=None, **kwargs):
        """Convert the series to a JSON string, see :meth:`pandas.Series.to_json`.

        A nested series is written with ``orient="table"``, the only format
        that ``pandas.read_json(..., orient="table")`` reads back as a nested
        series. Asking for another ``orient`` raises a ``ValueError``. This
        works for nested columns of simple types: with sub-columns such as
        lists or timestamps with a time zone, the data is written in full but
        is read back as objects.

        Series of other dtypes are written as in pandas.
        """
        if isinstance(self.dtype, NestedDtype):
            orient = table_orient_for_nested(orient)
        return super().to_json(path_or_buf, orient=orient, **kwargs)

    @nested_only
    def explode(self, columns: list[str] | str | None = None) -> pd.DataFrame:
        """Unpack nested series into dataframe of flat arrays.

        Parameters
        ----------
        columns : list[str] or str or None, optional
            Names of the column(s) to include. Default is None, which means all columns.

        Returns
        -------
        pd.DataFrame
            Dataframe of flat arrays.

        Examples
        --------

        >>> from nested_pandas.datasets.generation import generate_data
        >>> nf = generate_data(5, 2, seed=1)

        >>> nf["nested"].explode()
                   t       flux  flux_error band
        0    8.38389  80.074457         1.0    r
        0   13.40935  89.460666         1.0    g
        1   13.70439  96.826158         1.0    g
        1   8.346096   8.504421         1.0    g
        2   4.089045  31.342418         1.0    g
        2  11.173797   3.905478         1.0    g
        3  17.562349  69.232262         1.0    r
        3   2.807739  16.983042         1.0    r
        4   0.547752  87.638915         1.0    g
        4    3.96203   87.81425         1.0    r

        """
        return self.nest.to_flat(columns=columns)

    @nested_only
    def to_lists(self, columns: list[str] | str | None = None) -> pd.DataFrame:
        """Convert nested series into dataframe of list-array columns.

        Parameters
        ----------
        columns : list[str] or str or None, optional
            Names of the column(s) to include. Default is None, which means all columns.

        Returns
        -------
        pd.DataFrame
            Dataframe of list-arrays.

        Examples
        --------

        >>> from nested_pandas.datasets.generation import generate_data
        >>> nf = generate_data(5, 2, seed=1)

        >>> nf["nested"].to_lists()
                                   t                       flux flux_error       band
        0  [ 8.38389029 13.4093502 ]  [80.07445687 89.46066635]    [1. 1.]  ['r' 'g']
        1  [13.70439001  8.34609605]  [96.82615757  8.50442114]    [1. 1.]  ['g' 'g']
        2  [ 4.08904499 11.17379657]  [31.34241782  3.90547832]    [1. 1.]  ['g' 'g']
        3  [17.56234873  2.80773877]  [69.23226157 16.98304196]    [1. 1.]  ['r' 'r']
        4    [0.54775186 3.96202978]  [87.63891523 87.81425034]    [1. 1.]  ['g' 'r']
        """
        return self.nest.to_lists(columns=columns)


register_series_class(NestedDtype, NestedSeries)
