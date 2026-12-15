# This code is massively adopted from pandas' ArrowExtensionArray. Pandas license is required for this code:
#
# BSD 3-Clause License
#
# Copyright (c) 2008-2011, AQR Capital Management, LLC, Lambda Foundry, Inc. and PyData Development Team
# All rights reserved.
#
# Copyright (c) 2011-2024, Open source contributors.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice, this
#   list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
#
# * Neither the name of the copyright holder nor the names of its
#   contributors may be used to endorse or promote products derived from
#   this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

from __future__ import annotations  # Self in Python 3.10

from collections.abc import Callable, Generator, Iterable, Iterator, Mapping, Sequence
from typing import Any, Literal, NoReturn, cast

import numpy as np
import pandas as pd
import pyarrow as pa
from numpy.typing import ArrayLike, DTypeLike
from pandas import Index
from pandas._typing import InterpolateOptions
from pandas.api.extensions import no_default
from pandas.api.types import is_float, pandas_dtype
from pandas.core.arrays import ArrowExtensionArray, ExtensionArray  # type: ignore[attr-defined]
from pandas.core.dtypes.common import is_float_dtype
from pandas.core.indexers import (  # type: ignore[attr-defined]
    check_array_indexer,
    unpack_tuple_and_ellipses,
    validate_indices,
)
from pandas.io.formats.format import format_array  # type: ignore[attr-defined]

from nested_pandas.series._storage import (
    ListStructStorage,
    StructListStorage,
    TableStorage,
)

# noqa
from nested_pandas.series.dtype import NestedDtype
from nested_pandas.series.nestedseries import NestedSeries  # noqa
from nested_pandas.series.utils import (
    chunk_lengths,
    downcast_large_list_array,
    is_pa_type_a_list,
    normalize_list_array,
    normalize_struct_list_type,
    rechunk,
    replace_with_mask,
    safe_cast,
    scalars_to_pa_array,
    struct_field_names,
    transpose_struct_list_type,
)

__all__ = ["NestedExtensionArray"]


BOXED_NESTED_EXTENSION_ARRAY_FORMAT_TRICK = True
"""Use a trick to by-pass pandas limitations on extension array formatting

Pandas array formatting works in a way, that Pandas objects are always
being formatted with `str()`, see _GenericArrayFormatter._format_strings()
method:
https://github.com/pandas-dev/pandas/blob/0d85d57b18b18e6b216ff081eac0952cb27d0e13/pandas/io/formats/format.py#L1219

_GenericArrayFormatter is used after _ExtensionArrayFormatter was called
initially and extracted values from the extension array with
np.asarray(values, dtype=object):
https://github.com/pandas-dev/pandas/blob/0d85d57b18b18e6b216ff081eac0952cb27d0e13/pandas/io/formats/format.py#L1516

Since our implementation of numpy conversion would return an object array
of data-frames, these data-frames would always be converted using `str()`,
which produces ugly and unreadable output. That's why when `__array__` is
called we check if it was actually called by _ExtensionArrayFormatter and
instead of returning a numpy array of data-frames, we return an array of
`_DataFrameWrapperForRepresentation` objects. That class is used for that
purposes only and should never be used for anything else.
"""
try:
    from pandas.io.formats.format import _ExtensionArrayFormatter  # type: ignore[attr-defined]
except ImportError:
    BOXED_NESTED_EXTENSION_ARRAY_FORMAT_TRICK = False

NESTED_EXTENSION_ARRAY_FORMATTING_MAX_ITEMS_TO_SHOW = 1
"""Maximum number of nested data-frame's rows to show inside a parent object"""


def _is_called_from_func(func: Callable) -> bool:
    """Check if the given function appears in the call stack by matching its code object.

    Parameters
    ----------
    func
        Function to check

    Returns
    -------
    bool
    """
    from inspect import currentframe

    frame = currentframe()
    while frame:
        if frame.f_code is func.__code__:
            return True
        frame = frame.f_back  # Move up the call stack
    return False


def _is_called_from_ext_array_fmter_fmt_strings():
    """Check if the code was called from _ExtensionArrayFormatter._format_strings

    Returns
    -------
    bool
    """
    if not BOXED_NESTED_EXTENSION_ARRAY_FORMAT_TRICK:
        raise RuntimeError("Set BOXED_NESTED_EXTENSION_ARRAY_FORMAT_TRICK to True")
    return _is_called_from_func(_ExtensionArrayFormatter._format_strings)


class _DataFrameWrapperForRepresentation:
    """A class used to store nested data-frames for the formatting purposes

    It encapsulates the input data-frame and gives access to all its attributes

    Parameters
    ----------
    df : pd.DataFrame
        Data

    Notes
    -----
    Do not use it out of the formatting code
    """

    def __init__(self, df):
        self.__internal_nested_df = df

    def __getattr__(self, item):
        return getattr(self.__internal_nested_df, item)

    def __len__(self):
        return len(self.__internal_nested_df)


class _NestedElement:
    """A nested dataframe to store as one element, in a form that pandas passes on untouched.

    pandas inspects the value of an assignment before the extension array
    gets it. It takes a DataFrame for a frame, and a dict for a Series, to
    align with the target, which sets missing values or raises, depending on
    the indexer. It has no
    reason to look inside an object of this class, so it hands it to
    :meth:`NestedExtensionArray.__setitem__`, which unwraps it.

    Parameters
    ----------
    scalar : pa.StructScalar
        The element, already converted to the pyarrow type of the array it
        is meant for, see :meth:`NestedExtensionArray._wrap_element`.
    """

    def __init__(self, scalar: pa.StructScalar) -> None:
        self.scalar = scalar


def to_pyarrow_dtype(
    dtype: NestedDtype | pd.ArrowDtype | pa.DataType | None,
) -> pa.DataType | None:
    """Convert the dtype to pyarrow.DataType"""
    if isinstance(dtype, NestedDtype):
        return dtype.pyarrow_dtype
    if isinstance(dtype, pd.ArrowDtype):
        return dtype.pyarrow_dtype
    if isinstance(dtype, pa.DataType):
        return dtype
    return None


def convert_df_to_pa_scalar(df: pd.DataFrame, *, pa_type: pa.StructType | None) -> pa.Scalar:
    d = {}
    types = {}
    columns = df.columns
    target_fields: dict[str, pa.Field] = {}
    if pa_type is not None:
        names = struct_field_names(pa_type)
        columns = names + list(set(columns) - set(names))
        target_fields = {field.name: field for field in pa_type}
    for column in columns:
        series = df[column]
        target = target_fields.get(column)
        if isinstance(series.dtype, NestedDtype):
            # We do know that array is NestedExtensionArray and does have .to_pyarrow_scalar
            scalar = series.array.to_pyarrow_scalar(list_struct=True)  # type: ignore[attr-defined]
            ty = scalar.type
            # Align to the target column type here (per-array, via safe_cast) instead of
            # casting the whole assembled struct scalar below: Scalar.cast corrupts a
            # null-typed child the same way as arrow#43838's array cast does. Canary:
            # test_pyarrow_null_bugs.py::test_pyarrow_43838_null_list_identity_cast.
            if target is not None and ty != target.type and is_pa_type_a_list(target.type):
                scalar = pa.scalar(safe_cast(scalar.values, target.type.value_type), type=target.type)
                ty = target.type
        else:
            array = pa.array(series)
            if target is not None and is_pa_type_a_list(target.type):
                array = safe_cast(array, target.type.value_type)
                ty = target.type
            else:
                ty = pa.large_list(array.type)
            scalar = pa.scalar(array, type=ty)
        d[column] = scalar
        types[column] = ty
    return pa.scalar(d, type=pa.struct(types), from_pandas=True)


class NestedExtensionArray(ExtensionArray):
    """Pandas extension array for nested dataframes

    Parameters
    ----------
    values : pyarrow.Array or pyarrow.ChunkedArray
        The array to be wrapped, must be a struct array with all fields being list
        arrays of the same lengths.

    validate : bool, default True
        Whether to validate the input array.

    Raises
    ------
    ValueError
        If the input array is not a struct array or if any of the fields is not
        a list array or if the list arrays have different lengths.
    """

    # Constructor and initialized attributes #

    _storage: ListStructStorage
    _dtype: NestedDtype

    def __init__(self, values: pa.Array | pa.ChunkedArray, *, validate: bool = True) -> None:
        if isinstance(values, pa.Array):
            values = pa.chunked_array([values])

        # If list-struct
        if is_pa_type_a_list(values.type):
            list_struct_storage = ListStructStorage(values)
        # If struct-list
        else:
            struct_list_storage = StructListStorage(values, validate=validate)
            list_struct_storage = ListStructStorage.from_struct_list_storage(struct_list_storage)

        self._storage = list_struct_storage
        self._dtype = NestedDtype(self._storage.type)

    # End of Constructor and initialized attributes #

    # ExtensionArray overrides #

    @classmethod
    def _from_sequence(cls, scalars, *, dtype=None, copy: bool = False) -> Self:  # type: ignore[name-defined] # noqa: F821
        """Construct a NestedExtensionArray from a sequence of scalars.

        Parameters
        ----------
        scalars : Sequence
            The sequence of scalars: disctionaries, DataFrames, None, pd.NA, pa.Array or anything convertible
            to PyArrow scalars.
        dtype : dtype or None
            dtype of the resulting array
        copy : bool
            Ignored, because PyArrow arrays are immutable.
        """
        del copy

        if isinstance(dtype, NestedDtype):
            try:
                return cls._from_arrow_like(scalars, dtype=dtype)
            except ValueError:
                pass

        pa_type = to_pyarrow_dtype(dtype)
        pa_array = cls._box_pa_array(scalars, pa_type=pa_type)
        return cls(pa_array)

    # Tricky to implement but required by things like pd.read_csv
    @classmethod
    def _from_sequence_of_strings(cls, strings, dtype, *, copy: bool = False) -> Self:  # type: ignore[name-defined, misc] # noqa: F821
        # I don't know why mypy complains, the method IS in the base class
        return super()._from_sequence_of_strings(strings, dtype=dtype, copy=copy)  # type: ignore[misc]

    # We do not implement it. ArrowExtensionArray does not implement it for struct arrays
    @classmethod
    def _from_factorized(cls, values, original):
        return super()._from_factorized(values, original)

    def __getitem__(self, item: ScalarIndexer) -> Self | pd.DataFrame:  # type: ignore[name-defined, override] # noqa: F821
        item = check_array_indexer(self, item)

        if isinstance(item, np.ndarray):
            if len(item) == 0:
                return self._wrap_selection(pa.chunked_array([], type=self.dtype.pyarrow_dtype))
            pa_item = pa.array(item)
            if item.dtype.kind in "iu":
                return self._wrap_selection(self.struct_array.take(pa_item))
            if item.dtype.kind == "b":
                return self._wrap_selection(self.struct_array.filter(pa_item))
            # It should be covered by check_array_indexer above
            raise IndexError(
                "Only integers, slices and integer or boolean arrays are valid indices."
            )  # pragma: no cover

        if isinstance(item, tuple):
            item = unpack_tuple_and_ellipses(item)

        if item is Ellipsis:
            item = slice(None)

        if not isinstance(item, int | np.integer | slice):
            raise IndexError(
                "only integers, slices (`:`), ellipsis (`...`), numpy.newaxis (`None`) and integer or "
                "boolean arrays are valid indices"
            )

        scalar_or_array = self.struct_array[item]
        if isinstance(scalar_or_array, pa.StructScalar):
            return self._convert_struct_scalar_to_df(
                scalar_or_array, copy=False, na_value=self.dtype.na_value
            )
        # Logically, it must be a pa.ChunkedArray if it is not a scalar
        return self._wrap_selection(cast(pa.ChunkedArray, scalar_or_array))

    def _check_writable(self) -> None:
        """Raise the ValueError of pandas if the array is read-only.

        pandas marks an array read-only when it hands it out from an object
        that must not change through it, such as an Index. Every method that
        changes the array in place checks it first.
        """
        if self._readonly:
            raise ValueError("Cannot modify read-only array")

    def _wrap_selection(self, pa_array: pa.ChunkedArray) -> Self:  # type: ignore[name-defined] # noqa: F821
        """Wrap a selection from this array, carrying over the read-only flag."""
        result = type(self)(pa_array, validate=False)
        result._readonly = self._readonly
        return result

    def __setitem__(self, key, value) -> None:
        # TODO: optimize for many chunk_lens
        # https://github.com/lincc-frameworks/nested-pandas/issues/53

        self._check_writable()

        key = check_array_indexer(self, key)

        if isinstance(key, tuple):
            key = unpack_tuple_and_ellipses(key)

        if not isinstance(key, np.ndarray):
            np_mask = np.zeros(len(self), dtype=np.bool_)
            np_mask[key] = True
            key = np_mask

        if len(key) == 0:
            return

        # For integer keys, `value_index` maps each set position (in mask order) to the element
        # of a sequence `value` to take. With duplicate keys the first one wins, as in pandas'
        # ArrowExtensionArray (pandas GH#58530).
        value_index: np.ndarray | None = None
        if key.dtype.kind in "iu":
            key = np.where(key < 0, key + len(self), key)
            if key.min() < 0 or key.max() >= len(self):
                raise IndexError("index out of bounds")
            _, value_index = np.unique(key, return_index=True)
            np_mask = np.zeros(len(self), dtype=np.bool_)
            np_mask[key] = True
            pa_mask = pa.array(np_mask)
            n_values = len(key)
        elif key.dtype.kind == "b":
            pa_mask = pa.array(key)
            n_values = int(key.sum())
        # Should be covered by check_array_indexer
        else:  # pragma: no cover
            raise IndexError(
                "Only integers, slices and integer or boolean arrays are valid indices."
            )  # pragma: no cover

        if n_values == 0:
            # Nothing is selected, e.g. by an empty slice or a mask that is all False, so there is
            # nothing to set. A sequence of values must then be empty too.
            sequence_types = (list, tuple, np.ndarray, pd.Series, ExtensionArray, pa.Array, pa.ChunkedArray)
            if isinstance(value, sequence_types) and len(value) > 0:
                raise ValueError(f"cannot set 0 element(s) with a sequence of length {len(value)}")
            return

        # Try to convert to struct_scalar first, if it fails, convert to array
        try:
            scalar = self._box_pa_scalar(value, pa_type=self._pyarrow_dtype)
        except (ValueError, TypeError):
            # Copy will happen later in replace_with_mask() anyway
            value = self._box_pa_array(value, pa_type=self._pyarrow_dtype)
            if len(value) != n_values:
                raise ValueError(
                    f"cannot set {n_values} element(s) with a sequence of length {len(value)}"
                ) from None
            if value_index is not None:
                value = value.take(value_index)
        else:
            # Our replace_with_mask implementation doesn't work with scalars
            value = pa.repeat(scalar, pa.compute.sum(pa_mask).as_py())

        # We cannot use pa.compute.replace_with_mask(), it is not implemented for struct arrays:
        # https://github.com/apache/arrow/issues/29558
        # self._struct_array = pa.compute.replace_with_mask(self._struct_array, pa_mask, value)
        self.struct_array = replace_with_mask(self.struct_array, pa_mask, value)

    def __len__(self) -> int:
        return len(self._storage)

    def __iter__(self) -> Iterator[pd.DataFrame]:
        for value in self._struct_storage:
            yield self._convert_struct_scalar_to_df(value, copy=False, na_value=self.dtype.na_value)

    # We do not implement it yet, because pa.compute.equal does not work for struct arrays
    # ArrowExtensionArray does not implement it for struct arrays neither
    def __eq__(self, other):
        """Not supported, raises ``TypeError``. Use :meth:`equals` to compare two whole arrays."""
        self._raise_not_comparable("==")

    def __ne__(self, other):
        """Not supported, raises ``TypeError``. Use :meth:`equals` to compare two whole arrays."""
        self._raise_not_comparable("!=")

    def __contains__(self, item: object) -> bool:
        """Whether the array has a missing value, for a missing ``item``. Not supported for any other
        item, raises ``TypeError``: it would take comparing the nested dataframes."""
        if item is None or item is pd.NA or (is_float(item) and np.isnan(item)):
            return self._hasna
        self._raise_not_comparable("in")

    def to_numpy(
        self,
        dtype: DTypeLike | None = None,
        copy: bool = False,
        na_value: Any = no_default,
    ) -> np.ndarray:
        """Convert the extension array to a numpy array.

        Parameters
        ----------
        dtype : None
            This parameter is left for compatibility with the base class
            method, but it is not used. dtype of the returned array is
            always an object.
        copy : bool, default False
            Whether to copy the data. It is not guaranteed that the data
            will not be copied if copy is False.
        na_value : Any, optional
            The value to use for missing values. If not provided, pd.NA
            will be used.

        Returns
        -------
        np.ndarray
            The numpy array of pd.DataFrame objects. Each element is a single
            time-series.
        """
        if na_value is no_default:
            na_value = self.dtype.na_value

        # Hack with np.empty is the only way to force numpy to create a 1-d array of objects
        result = np.empty(shape=len(self), dtype=object)

        for i, value in enumerate(self._struct_storage):
            result[i] = self._convert_struct_scalar_to_df(value, copy=copy, na_value=na_value)

        return result

    @property
    def dtype(self) -> NestedDtype:
        """ExtensionArray dtype"""
        return self._dtype

    @property
    def nbytes(self) -> int:
        """Number of bytes consumed by the data in memory."""
        return self._storage.nbytes

    def isna(self) -> np.ndarray:
        """Boolean NumPy array indicating if each value is missing."""
        # Fast paths adopted from ArrowExtensionArray
        null_count = self.list_array.null_count
        if null_count == 0:
            return np.zeros(len(self), dtype=bool)
        if null_count == len(self):
            return np.ones(len(self), dtype=bool)

        return self.list_array.is_null().to_numpy()

    @property
    def _hasna(self) -> bool:
        return self.list_array.null_count > 0

    def astype(self, dtype, copy: bool = True):
        """Cast to a NumPy array or ExtensionArray with 'dtype'.

        Added for compatibility with Pandas v3.0+, which relies
        more directly on Pyarrow's `Array.cast()` method. Pyarrow is unable
        to handle casts between list-of-structs and struct-of-lists, so we
        handle those more directly here.

        Parameters
        ----------
        dtype : dtype or str
            Typecode or data-type to which the array is cast.
        copy : bool, default True
            Whether to copy the data, even if not necessary.

        Returns
        -------
        np.ndarray or ExtensionArray
        """
        dtype = pandas_dtype(dtype)

        if dtype == self.dtype:
            return self.copy() if copy else self

        if isinstance(dtype, pd.ArrowDtype):
            pa_type = dtype.pyarrow_dtype
            source = self.list_array if is_pa_type_a_list(pa_type) else self.struct_array
            pa_array = source.cast(pa_type)
            return ArrowExtensionArray(pa_array)

        return super().astype(dtype, copy=copy)

    # We do not implement it yet, neither ArrowExtensionArray does for struct arrays
    def interpolate(
        self,
        *,
        method: InterpolateOptions,
        axis: int,
        index: Index,
        limit,
        limit_direction,
        limit_area,
        copy: bool,
        **kwargs,
    ) -> Self:  # type: ignore[name-defined] # noqa: F821
        """Interpolate missing values, not implemented yet."""
        return super().interpolate(  # type: ignore[misc]
            method=method,
            axis=axis,
            index=index,
            limit=limit,
            limit_direction=limit_direction,
            limit_area=limit_area,
            copy=copy,
            **kwargs,
        )

    def take(
        self,
        indices,
        *,
        allow_fill: bool = False,
        fill_value: Any = None,
    ) -> Self:  # type: ignore[name-defined] # noqa: F821
        """
        Take elements from an array.

        Parameters
        ----------
        indices : sequence of int or one-dimensional np.ndarray of int
            Indices to be taken.
        allow_fill : bool, default False
            How to handle negative values in `indices`.

            * False: negative values in `indices` indicate positional indices
              from the right (the default). This is similar to
              :func:`numpy.take`.

            * True: negative values in `indices` indicate
              missing values. These values are set to `fill_value`. Any other
              negative values raise a ``ValueError``.

        fill_value : any, optional
            Fill value to use for NA-indices when `allow_fill` is True.
            This may be ``None``, in which case pd.NA is used.

        Returns
        -------
        NestedExtensionArray

        Raises
        ------
        IndexError
            When the indices are out of bounds for the array.
        ValueError
            When `indices` contains negative values other than ``-1``
            and `allow_fill` is True.
        """
        # Massively adopted from ArrowExtensionArray

        indices_array = np.asanyarray(indices)

        if len(self) == 0 and (indices_array >= 0).any():
            raise IndexError("cannot do a non-empty take from the empty array")
        if indices_array.size > 0 and indices_array.max() >= len(self):
            raise IndexError("out of bounds value in 'indices'.")

        if allow_fill:
            fill_value = self._box_pa_scalar(fill_value, pa_type=self._pyarrow_dtype)

            fill_mask = indices_array < 0
            if not fill_mask.any():
                # Nothing to fill, using list-array should be faster
                return type(self)(self.list_array.take(indices))
            validate_indices(indices_array, len(self))
            indices_array = pa.array(indices_array, mask=fill_mask)

            result = self.struct_array.take(indices_array)
            if not pa.compute.is_null(fill_value).as_py():
                result = pa.compute.if_else(fill_mask, fill_value, result)
            # Validate for fill_value
            return type(self)(result, validate=True)

        if (indices_array < 0).any():
            # Don't modify in-place
            indices_array = np.copy(indices_array)
            indices_array[indices_array < 0] += len(self)
        # list_array should be faster
        return type(self)(self.list_array.take(indices_array))

    def copy(self) -> Self:  # type: ignore[name-defined] # noqa: F821
        """Return a copy of the extension array.

        This implementation returns a shallow copy of the extension array,
        because the underlying PyArrow array is immutable.
        """
        return type(self)(self.list_array)

    def view(self, dtype=None) -> Self:  # type: ignore[name-defined] # noqa: F821
        """Return another array over the same data, read-only if this one is.

        The pyarrow data is immutable and assigning to an array replaces it,
        so this is a shallow copy: assigning to the view does not change this
        array. pandas takes a view each time it makes a shallow copy of a
        Series, and the default, a slice of the whole array, is far slower.
        """
        if dtype is not None:
            raise NotImplementedError(dtype)
        result = self.copy()
        result._readonly = self._readonly
        return result

    def _formatter(self, boxed: bool = False) -> Callable[[Any], str | None]:
        if boxed:

            def box_formatter(value):
                if value is pd.NA:
                    return str(pd.NA)
                # Select first few rows
                df = value.iloc[:NESTED_EXTENSION_ARRAY_FORMATTING_MAX_ITEMS_TO_SHOW]
                # Format to strings using Pandas default formatters

                def format_series(series):
                    if is_float_dtype(series.dtype):
                        # Format with the default Pandas formatter and strip white-spaces it adds
                        return pd.Series(format_array(series.to_numpy(), None)).str.strip()
                    # Convert to string, add extra quotes for strings
                    return series.apply(repr)

                def format_row(row):
                    return ", ".join(f"{name}: {value}" for name, value in zip(row.index, row, strict=True))

                # Format series to strings
                df = df.apply(format_series, axis=0)
                str_rows = "; ".join(f"{{{format_row(row)}}}" for _index, row in df.iterrows())
                if len(value) <= NESTED_EXTENSION_ARRAY_FORMATTING_MAX_ITEMS_TO_SHOW:
                    return f"[{str_rows}]"
                return f"[{str_rows}; …] ({len(value)} rows)"

            return box_formatter
        return repr

    @classmethod
    def _concat_same_type(cls, to_concat: Sequence[Self]) -> Self:  # type: ignore[name-defined] # noqa: F821
        chunks = [chunk for ext_array in to_concat for chunk in ext_array.list_array.iterchunks()]
        pa_array = pa.chunked_array(chunks)
        return cls(pa_array)

    def equals(self, other) -> bool:
        """
        Check equality with another NestedExtensionArray.

        Parameters
        ----------
        other : NestedExtensionArray
            The other NestedExtensionArray to compare with.

        Returns
        -------
        bool
            Whether the two NestedExtensionArrays are equal.
        """
        if not isinstance(other, type(self)):
            return False
        return self._storage == other._storage

    def _raise_not_comparable(self, operation: str) -> NoReturn:
        """Raise the TypeError of the operations that need to compare or order the elements."""
        raise TypeError(
            f"{operation} is not supported for nested columns: nested dataframes cannot be hashed, "
            "compared or ordered as whole values"
        )

    def _values_for_factorize(self) -> tuple[np.ndarray, Any]:
        """Not supported: nested dataframes cannot be hashed.

        pandas hashes these values for ``factorize``, ``groupby``, ``merge``
        and ``DataFrame.duplicated``. Without this, its hash table would
        take every element for a different one, and give wrong results.
        """
        self._raise_not_comparable("Hashing")

    def duplicated(self, keep: Literal["first", "last", False] = "first") -> np.ndarray:
        """Not supported, raises ``TypeError``: nested dataframes cannot be compared as whole values.

        This is also what ``Series.duplicated`` and ``Series.drop_duplicates`` raise.
        """
        self._raise_not_comparable("duplicated()")

    def unique(self) -> Self:  # type: ignore[name-defined] # noqa: F821
        """Not supported, raises ``TypeError``: nested dataframes cannot be compared as whole values.

        This is also what ``Series.unique`` and ``Series.nunique`` raise.
        """
        self._raise_not_comparable("unique()")

    def value_counts(self, dropna: bool = True) -> pd.Series:
        """Not supported, raises ``TypeError``: nested dataframes cannot be compared as whole values.

        This is also what ``Series.value_counts`` raises.
        """
        self._raise_not_comparable("value_counts()")

    def _values_for_argsort(self) -> np.ndarray:
        """Not supported: nested dataframes have no order.

        pandas sorts these values for ``argsort``, ``sort_values``,
        ``argmin`` and ``argmax``. An array without any nested dataframe to
        order, empty or of missing values only, gives placeholder values, so
        that pandas handles it as it does for any array.
        """
        if self.list_array.null_count == len(self):
            return np.empty(len(self), dtype=object)
        self._raise_not_comparable("Sorting")

    def searchsorted(self, value, side="left", sorter=None):
        """Not supported, raises ``TypeError``: nested dataframes have no order."""
        self._raise_not_comparable("searchsorted()")

    def _rank(self, **kwargs):
        """Not supported, raises ``TypeError``: nested dataframes have no order.

        This is what ``Series.rank`` raises.
        """
        self._raise_not_comparable("rank()")

    def _mode(self, dropna: bool = True) -> Self:  # type: ignore[name-defined] # noqa: F821
        """Not supported, raises ``TypeError``: nested dataframes cannot be compared as whole values.

        This is what ``Series.mode`` raises.
        """
        self._raise_not_comparable("mode()")

    def isin(self, values) -> np.ndarray:
        """Not supported, raises ``TypeError``: nested dataframes cannot be compared as whole values.

        This is also what ``Series.isin`` raises.
        """
        self._raise_not_comparable("isin()")

    def dropna(self) -> Self:  # type: ignore[name-defined] # noqa: F821
        """Return a new ExtensionArray with missing values removed.

        Note that this applies to the top-level struct array, not to the list arrays.
        """
        return type(self)(pa.compute.drop_null(self.list_array))

    # End of ExtensionArray overrides #

    # Additional magic methods #

    def __arrow_array__(self, type=None):
        """Convert the extension array to a PyArrow array."""
        # list_array is the default "external" representation
        if type is None:
            return self.list_array
        # safe_cast avoids pyarrow's null-typed nested cast bug (arrow#43838).
        # Canary: test_pyarrow_null_bugs.py::test_pyarrow_43838_null_list_identity_cast.
        source = self.struct_array if pa.types.is_struct(type) else self.list_array
        return safe_cast(source, type)

    def __array__(self, dtype=None, copy=True):
        """Convert the extension array to a numpy array.

        Parameters
        ----------
        dtype : numpy.dtype, optional
            The dtype of the resulting array
        copy : bool, default True
            Whether to return a copy of the data

        Returns
        -------
        numpy.ndarray
            The numpy array representation of the extension array
        """
        if copy is False:
            # The object array is always newly built, so a no-copy conversion cannot be honored
            raise ValueError("Unable to avoid copy while creating an array as requested.")
        array = self.to_numpy(dtype=dtype, copy=copy)

        # Check if called inside _ExtensionArrayFormatter._format_strings
        # If yes, repack nested data-frames into a wrapper object, so
        # Pandas would call our _formatter method on them.
        if (
            BOXED_NESTED_EXTENSION_ARRAY_FORMAT_TRICK
            and dtype == np.object_
            and _is_called_from_ext_array_fmter_fmt_strings()
        ):
            for i, df in enumerate(array):
                # Could be data-frame or NA
                if isinstance(df, pd.DataFrame):
                    array[i] = _DataFrameWrapperForRepresentation(df)

        return array

    # Adopted from ArrowExtensionArray
    def __getstate__(self):
        state = self.__dict__.copy()
        state["_storage"] = ListStructStorage(self.list_array.combine_chunks())
        return state

    # End of Additional magic methods #

    @classmethod
    def is_input_pa_type_supported(cls, pa_type: pa.DataType) -> bool:
        """Check whether a pyarrow data type is supported by the constructor.

        Calling this method is cheaper than trying to construct the array,
        because data transformations are avoided.

        Parameters
        ----------
        pa_type : pyarrow.DataType
            The pyarrow data type to check for compatibility with
            NestedExtensionArray.

        Returns
        -------
        bool
            ``True`` if ``pa_type`` is a supported input type for
            NestedExtensionArray, ``False`` otherwise.

        Examples
        --------
        Check support for a list-of-structs type::

            >>> import pyarrow as pa
            >>> value_type = pa.struct([("a", pa.int64())])
            >>> pa_type = pa.list_(value_type)
            >>> NestedExtensionArray.is_input_pa_type_supported(pa_type)
            True

        Check support for an unsupported primitive type::

            >>> NestedExtensionArray.is_input_pa_type_supported(pa.int64())
            False
        """
        if is_pa_type_a_list(pa_type):
            list_type = cast(
                pa.ListType | pa.LargeListType | pa.FixedSizeListType,
                pa_type,
            )
            return pa.types.is_struct(list_type.value_type)

        try:
            _ = normalize_struct_list_type(pa_type)
        except ValueError:
            return False
        return True

    @classmethod
    def _box_pa_scalar(cls, value, *, pa_type: pa.DataType | None) -> pa.Scalar:
        """Convert a value to a PyArrow scalar with the specified type."""
        if isinstance(value, _NestedElement):
            value = value.scalar
            if pa_type is None or value.type == pa_type:
                return value
        if isinstance(value, pa.Scalar):
            if pa_type is None:
                return value
            return value.cast(pa_type)
        if value is pd.NA or value is None:
            return pa.scalar(None, type=pa_type, from_pandas=True)
        if isinstance(value, pd.DataFrame):
            return convert_df_to_pa_scalar(value, pa_type=pa_type)
        return pa.scalar(value, type=pa_type, from_pandas=True)

    @classmethod
    def _wrap_element(cls, value: Any, dtype: NestedDtype, *, mappings: bool = False) -> Any:
        """Wrap a DataFrame to assign as one element of an array of ``dtype``, so that pandas passes it
        to :meth:`__setitem__` untouched, see :class:`_NestedElement`. Any other value is returned as is.

        With ``mappings``, a mapping whose keys are the nested columns, such
        as a dict, is wrapped as well. This is for assignments, where pandas
        would align it as a Series. It is not for methods like ``fillna``,
        where a mapping gives a value per label.

        The element is converted here, so that one that does not fit the
        dtype raises before pandas is involved, which could otherwise fall
        back to an object column.

        Raises
        ------
        ValueError
            If a DataFrame does not have the columns of the nested column, or
            if the value cannot be converted to an element of ``dtype``.
        """
        expected_columns = list(dtype.column_dtypes)
        if isinstance(value, pd.DataFrame):
            kind = "DataFrame"
            if sorted(map(str, value.columns)) != sorted(expected_columns):
                raise ValueError(
                    f"Cannot set a DataFrame with columns {list(value.columns)} as an element of {dtype}: "
                    f"its columns must be {expected_columns}"
                )
        elif mappings and isinstance(value, Mapping) and sorted(map(str, value)) == sorted(expected_columns):
            # A mapping with other keys is left to pandas, for which it gives a value per label
            kind = type(value).__name__
        else:
            return value
        try:
            scalar = cls._box_pa_scalar(value, pa_type=dtype.pyarrow_dtype)
        except (ValueError, TypeError, pa.ArrowException) as e:
            raise ValueError(f"Cannot set a {kind} as an element of {dtype}: {e}") from e
        return _NestedElement(scalar)

    @classmethod
    def _box_pa_array(cls, value, *, pa_type: pa.DataType | None) -> pa.Array | pa.ChunkedArray:
        """Convert a value to a PyArrow array with the specified type."""
        if isinstance(value, cls):
            pa_array = value.struct_array
        elif isinstance(value, pa.Array | pa.ChunkedArray):
            pa_array = value
        else:
            try:
                pa_array = pa.array(value, type=pa_type)
            except (ValueError, TypeError, KeyError):
                scalars: list[pa.Scalar] = []
                for v in value:
                    # If pa_type is not specified, then cast to the first non-null type
                    if pa_type is None and len(scalars) > 0 and not isinstance(scalars[-1], pa.NullScalar):
                        pa_type = scalars[-1].type
                    scalars.append(cls._box_pa_scalar(v, pa_type=pa_type))
                # We recast the scalars to the specified type.
                # Logically, we should 1) have `pa_type is not None` here,
                # 2) only "head" null-scalars to be not cast to the specified type.
                # However, we just cast everything to the specified type here.
                if pa_type is None:
                    pa_type = scalars[-1].type
                # scalars_to_pa_array (not `[s.cast(pa_type) for s in scalars]` then
                # `pa.array(scalars)`) avoids two pyarrow null-typed-nested-field
                # issues: Scalar.cast corrupting a null child the same way as
                # arrow#43838 (canary:
                # test_pyarrow_null_bugs.py::test_pyarrow_43838_null_list_identity_cast),
                # and pa.array raising "ArrowNotImplementedError: AppendScalar for
                # type null" when a struct/list scalar has a null child (no upstream
                # issue filed for that one; canary:
                # test_pyarrow_null_bugs.py::test_pyarrow_struct_array_from_null_field_scalars).
                pa_array = scalars_to_pa_array(scalars, pa_type)
                # We already copied the data into scalars

        # We always cast - even if the type is the same, it does not hurt
        # If the type is different, the result may still be a view, so we do not set copy=False
        # safe_cast (not plain .cast()) avoids arrow#43838; canary:
        # test_pyarrow_null_bugs.py::test_pyarrow_43838_null_list_identity_cast.
        if pa_type is not None:
            pa_array = safe_cast(pa_array, pa_type)

        return pa_array

    @classmethod
    def _from_arrow_like(cls, arraylike, dtype: NestedDtype | None = None) -> Self:  # type: ignore[name-defined] # noqa: F821
        if isinstance(arraylike, cls):
            if dtype is None or dtype == arraylike.dtype:
                return arraylike
            array = arraylike.list_array
        elif isinstance(arraylike, pa.Array | pa.ChunkedArray):
            array = arraylike
        else:
            array = pa.array(arraylike)

        if dtype is None:
            return cls(array)

        try:
            cast_array = array.cast(dtype.pyarrow_dtype)
        except (ValueError, TypeError, KeyError, pa.ArrowNotImplementedError):
            try:
                cast_array = array.cast(dtype.list_struct_pa_dtype)
            except (ValueError, TypeError, KeyError, pa.ArrowNotImplementedError):
                raise ValueError(f"Cannot cast input to {dtype}") from None
        return cls(cast_array)

    def _convert_struct_scalar_to_df(
        self,
        value: pa.StructScalar,
        *,
        copy: bool,
        na_value: Any = None,
        pyarrow_dtypes: bool = False,
    ) -> Any:
        """Converts a struct scalar of equal-length list scalars to a pd.DataFrame

        No validation is done, so the input must be a struct scalar with all fields being list scalars
        of the same lengths.

        Parameters
        ----------
        value : pa.StructScalar
            The struct scalar to convert.
        copy : bool
            Whether to copy the data.
        na_value : Any, optional
            The value to use for nulls.
        pyarrow_dtypes : bool, optional
            Whether to use pd.ArrowDtype. Nested fields will always
            have NestedDtype.
        """
        if pa.compute.is_null(value).as_py():
            return na_value
        series = {}
        for name, list_scalar in value.items():
            dtype: pd.ArrowDtype | NestedDtype | None = self.dtype.column_dtype(name)
            # It gave pd.ArrowDtype for non-NestedDtype fields,
            # make it None if we'd like to use pandas "ordinary" dtypes.
            if not pyarrow_dtypes and not isinstance(dtype, NestedDtype):
                dtype = None
            series[name] = pd.Series(
                list_scalar.values,
                # mypy doesn't understand that dtype is ExtensionDtype | None
                dtype=dtype,  # type: ignore[arg-type]
                copy=copy,
                name=name,
            )
        return pd.DataFrame(series, copy=False)

    @property
    def _list_storage(self):
        return self._storage

    @_list_storage.setter
    def _list_storage(self, value) -> None:
        self._storage = value
        self._dtype = NestedDtype(self._storage.type)

    @property
    def _struct_storage(self) -> StructListStorage:
        return StructListStorage.from_list_struct_storage(self._list_storage)

    @property
    def _table_storage(self) -> TableStorage:
        return TableStorage.from_list_struct_storage(self._list_storage)

    @property
    def list_array(self) -> pa.ChunkedArray:
        """Pyarrow chunked list-struct array representation"""
        return self._list_storage.data

    @list_array.setter
    def list_array(self, value: pa.ChunkedArray) -> None:
        self._list_storage = ListStructStorage(value)

    @property
    def struct_array(self) -> pa.ChunkedArray:
        """Pyarrow chunked struct-list array representation

        Returns
        -------
        pa.ChunkedArray
            Pyarrow chunked-array of struct-list arrays.
        """
        return self._struct_storage.data

    @struct_array.setter
    def struct_array(self, value: pa.ChunkedArray) -> None:
        struct_storage = StructListStorage(value)
        self._list_storage = ListStructStorage.from_struct_list_storage(struct_storage)

    @property
    def pa_table(self) -> pa.Table:
        """Pyarrow table representation of the extension array.

        Returns
        -------
        pa.Table
            Pyarrow table where each column is a list array corresponding
            to a field of the struct array.
        """
        return self._table_storage.data

    @pa_table.setter
    def pa_table(self, value: pa.Table) -> None:
        table_storage = TableStorage(value)
        self._list_storage = ListStructStorage.from_table_storage(table_storage)

    @classmethod
    def from_sequence(cls, scalars, *, dtype: NestedDtype | pd.ArrowDtype | pa.DataType = None) -> Self:  # type: ignore[name-defined] # noqa: F821
        """Construct a NestedExtensionArray from a sequence of items

        Parameters
        ----------
        scalars : Sequence
            The sequence of items: dictionaries (key is column name, value is array-like of nested elements),
            DataFrames, None, pd.NA, pa.Array or anything convertible to PyArrow scalars of struct type with
            list fields of the same lengths.
        dtype : dtype or None
            NestedDtype of the resulting array, or a type to infer from: pd.ArrowDtype or pa.DataType.

        Returns
        -------
        NestedExtensionArray
            The constructed extension array.
        """
        return cls._from_sequence(scalars, dtype=dtype)

    @property
    def _pyarrow_dtype(self) -> pa.StructType:
        """PyArrow data type of the extension array"""
        return self._dtype.pyarrow_dtype

    @property
    def _pyarrow_list_struct_dtype(self) -> pa.LargeListType:
        """PyArrow data type of the list-struct view over the ext. array"""
        return transpose_struct_list_type(self._pyarrow_dtype)

    @classmethod
    def from_arrow_ext_array(cls, array: ArrowExtensionArray) -> Self:  # type: ignore[name-defined] # noqa: F821
        """Create a NestedExtensionArray from pandas' ArrowExtensionArray"""
        return cls(array._pa_array)

    def to_arrow_ext_array(self, list_struct: bool = False, large_list: bool = False) -> ArrowExtensionArray:
        """Convert the extension array to pandas' ArrowExtensionArray

        Parameters
        ----------
        list_struct : bool, optional
            If False (default), return struct-list array, otherwise return
            list-struct array.
        large_list : bool, optional
            If False (default), use regular ``list_`` (int32 offsets). Set to True to
            use ``large_list`` (int64 offsets), which is required when the total number
            of nested elements across all rows exceeds ~2.1 billion (int32 max).
        """
        arr = self.list_array if list_struct else self.struct_array
        if not large_list:
            arr = downcast_large_list_array(arr)
        return ArrowExtensionArray(arr)

    def to_pyarrow_scalar(
        self, list_struct: bool = False, large_list: bool = False
    ) -> pa.LargeListScalar | pa.ListScalar:
        """Convert to a pyarrow scalar of a list type

        Parameters
        ----------
        list_struct : bool, optional
            If False (default), return list-struct-list scalar,
            otherwise list-list-struct scalar.
        large_list : bool, optional
            If False (default), use regular ``list_`` (int32 offsets). Set to True to
            use ``large_list`` (int64 offsets), which is required when the total number
            of nested elements across all rows exceeds ~2.1 billion (int32 max).

        Returns
        -------
        pyarrow.LargeListScalar or pyarrow.ListScalar
        """
        pa_array = self.list_array if list_struct else self.struct_array
        list_type = pa.large_list if large_list else pa.list_
        pa_type = list_type(pa_array.type)
        return cast(pa.LargeListScalar | pa.ListScalar, pa.scalar(pa_array, type=pa_type))

    @property
    def list_offsets(self) -> pa.Array:
        """The list offsets of the field arrays.

        It is a chunk array of list offsets of the first field array.
        (Since all fields are validated to have the same offsets.)

        Returns
        -------
        pa.ChunkedArray
            The list offsets of the field arrays.
        """
        # Cheap path for a single chunk
        if self._storage.num_chunks == 1:
            return self.list_array.chunk(0).offsets

        zero_and_lengths = pa.chunked_array(
            [
                pa.array([0], type=pa.int64()),
                pa.array(self.list_lengths, type=pa.int64()),
            ]
        )
        offsets = pa.compute.cumulative_sum(zero_and_lengths)
        return offsets.chunk(0) if offsets.num_chunks == 1 else offsets.combine_chunks()

    @property
    def field_names(self) -> list[str]:
        """Names of the nested columns"""
        return struct_field_names(self._pyarrow_dtype)

    @property
    def list_lengths(self) -> np.ndarray:
        """Lengths of the list arrays"""
        list_lengths = pa.compute.list_value_length(self.list_array)
        list_lengths = pa.compute.fill_null(list_lengths, 0)
        return np.asarray(list_lengths)

    @property
    def flat_length(self) -> int:
        """Length of the flat arrays"""
        sum_result = pa.compute.sum(self.list_lengths).as_py()
        if sum_result is None:
            sum_result = 0
        return sum_result

    @property
    def num_chunks(self) -> int:
        """Number of chunk_lens in underlying pyarrow.ChunkedArray"""
        return self._storage.num_chunks

    def get_list_index(self) -> np.ndarray:
        """Keys mapping values to lists"""
        if len(self) == 0:
            # Since we have no list offsets, return an empty array
            return np.array([], dtype=int)
        list_index = np.arange(len(self), dtype=int)
        return np.repeat(list_index, self.list_lengths)

    def iter_field_lists(self, field: str) -> Generator[np.ndarray]:
        """Iterate over single field nested lists, as numpy arrays

        Parameters
        ----------
        field : str
            The name of the field to iterate over.

        Yields
        ------
        np.ndarray
            The numpy array view over a list scalar.
        """
        for chunk in self.struct_array.iterchunks():
            struct_array: pa.StructArray = cast(pa.StructArray, chunk)
            list_array: pa.LargeListArray = cast(pa.LargeListArray, struct_array.field(field))
            for list_scalar in list_array:
                yield np.asarray(list_scalar.values)

    def view_fields(self, fields: str | list[str]) -> Self:  # type: ignore[name-defined] # noqa: F821
        """Get a view of the extension array with the specified fields only

        Parameters
        ----------
        fields : str or list of str
            The name of the field or a list of names of the fields to include.

        Returns
        -------
        NestedExtensionArray
            The view of the array with only the specified fields.
        """
        if isinstance(fields, str):
            fields = [fields]
        if len(set(fields)) != len(fields):
            raise ValueError("Duplicate field names are not allowed")
        if not set(fields).issubset(self.field_names):
            raise ValueError(f"Some fields are not found, given: {fields}, available: {self.field_names}")

        new = self.copy()
        new.pa_table = new.pa_table.select(fields)
        return new

    def set_flat_field(self, field: str, value: ArrayLike, *, keep_dtype: bool = False) -> None:
        """Set the field from flat-array of values

        Note that if this updates the dtype, it would not affect the dtype of
        the NestedSeries back-ended by this extension array.

        Parameters
        ----------
        field : str
            The name of the field.
        value : ArrayLike
            The 'flat' array of values to be set.
        keep_dtype : bool, default False
            Whether to keep the original dtype of the field. If True,
            now new field will be created, and the dtype of the existing
            field will be kept. If False, the dtype of the field will be
            inferred from the input value.
        """
        self._check_writable()
        # TODO: optimize for the case when the input is a pa.ChunkedArray

        if keep_dtype:
            if field not in self.field_names:
                raise ValueError(
                    "If keep_dtype is True, the field must exist in the series. "
                    f"Got: {field}, available: {self.field_names}"
                )
            # Get the current element type of list-array
            pa_type = self._pyarrow_dtype.field(field).type.value_type
        else:
            pa_type = None

        if np.ndim(value) == 0:
            value = np.repeat(value, self.flat_length)

        try:
            pa_array = pa.array(value, from_pandas=True, type=pa_type)
        except (ValueError, TypeError) as e:
            raise TypeError(
                f"New values must be convertible to the existing element pyarrow type, {pa_type}. "
                "If you want to replace field with values of a new type, use series.nest.set_flat_column() "
                "or NestedExtensionArray.set_flat_field(..., keep_dtype=False) instead."
            ) from e

        if len(pa_array) != self.flat_length:
            raise ValueError("The input must be a struct_scalar or have the same length as the flat arrays")

        if isinstance(pa_array, pa.ChunkedArray):
            pa_array = pa_array.combine_chunks()
        field_list_array = pa.LargeListArray.from_arrays(values=pa_array, offsets=self.list_offsets)

        return self.set_list_field(field, field_list_array, keep_dtype=keep_dtype)

    def set_list_field(self, field: str, value: ArrayLike, *, keep_dtype: bool = False) -> None:
        """Set the field from list-array

        Note that if this updates the dtype, it would not affect the dtype of
        the NestedSeries back-ended by this extension array.

        Parameters
        ----------
        field : str
            The name of the field.
        value : ArrayLike
            The list-array of values to be set.
        keep_dtype : bool, default False
            Whether to keep the original dtype of the field. If True,
            now new field will be created, and the dtype of the existing
            field will be kept. If False, the dtype of the field will be
            inferred from the input value.
        """
        self._check_writable()
        # TODO: optimize for the case when the input is a pa.ChunkedArray

        if keep_dtype:
            if field not in self.field_names:
                raise ValueError(
                    "If keep_dtype is True, the field must exist in the series. "
                    f"Got: {field}, available: {self.field_names}"
                )
            pa_type = self._pyarrow_dtype.field(field).type
        else:
            pa_type = None

        try:
            pa_array = pa.array(value, from_pandas=True, type=pa_type)
        except (ValueError, TypeError) as e:
            raise TypeError(
                f"New values must be convertible to the existing list pyarrow type, {pa_type}. "
                "If you want to replace field with values of a new type, use series.nest.set_list_column() "
                "or NestedExtensionArray.set_list_field(..., keep_dtype=False) instead."
            ) from e

        pa_array = normalize_list_array(pa_array)

        if len(pa_array) != len(self):
            raise ValueError("The length of the list-array must be equal to the length of the series")

        pa_array = rechunk(pa_array, chunk_lengths(self.pa_table.column(0)))

        if field in self.field_names:
            field_idx = self.field_names.index(field)
            pa_table = self.pa_table.drop(field).add_column(field_idx, field, pa_array)
        else:
            pa_table = self.pa_table.append_column(field, pa_array)
        self.pa_table = pa_table

    def fill_field_lists(self, field: str, value: ArrayLike, *, keep_dtype: bool = False) -> None:
        """Fill list-arrays with values from the input array

        The input value array must have as many elements as the array, e.g.
        number of lists, not number of elements in the lists.

        .fill_value("a", [1,2,3]) would set "a" to be
        [1, 1, ...], [2, 2, ...], [3, 3, ...]

        Parameters
        ----------
        field : str
            The name of the field to fill.
        value : ArrayLike
            The array of values to fill the field with. The length of the array
            is len(self).
        keep_dtype : bool, default False
            Whether to keep the original dtype of the field. If True,
            now new field will be created, and the dtype of the existing
            field will be kept. If False, the dtype of the field will be
            inferred from the input value.
        """
        self._check_writable()
        if np.ndim(value) == 0:
            raise ValueError(
                "The input array must be 1-dimensional, please use NestedExtenstionArray.set_flat_field() or"
                " .nest.with_flat_field() for scalars"
            )
        if np.size(value) != len(self):
            raise ValueError("The length of the input array must be equal to the length of the series")
        if isinstance(value, pa.ChunkedArray | pa.Array):
            value = pa.compute.take(value, self.get_list_index())
        else:
            value = np.repeat(value, self.list_lengths)
        return self.set_flat_field(field, value, keep_dtype=keep_dtype)

    def pop_fields(self, fields: Iterable[str]):
        """Delete fields from the struct array

        Note that at least one field must be left in the struct array.

        Parameters
        ----------
        fields : iterable of str
            The names of the fields to delete.
        """
        self._check_writable()
        fields = frozenset(fields)

        if not fields.issubset(self.field_names):
            raise ValueError(f"Some fields are not found, given: {fields}, available: {self.field_names}")

        fields_to_keep = [field for field in self.field_names if field not in fields]

        if len(fields_to_keep) == 0:
            raise ValueError("Cannot delete all fields")

        self.pa_table = self.pa_table.select(fields_to_keep)
