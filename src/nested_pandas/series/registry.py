"""Registry of the Series subclass that series of an extension dtype are returned as.

A column of a nested or tensor dtype is more useful as the Series subclass
made for it, ``NestedSeries`` or ``TensorSeries``, than as a plain pandas
Series. Each subclass registers itself for its dtype next to its
implementation, with :func:`register_series_class`, so this module imports
none of them.

``NestedFrame`` and the subclasses then give pandas the functions below as
the constructors of the Series it builds: the columns of a frame and the
results of Series operations. So a Series comes in the class registered for
its dtype whatever operation made it, and as a plain pandas Series if there
is none.

The registry is internal for now: it is not part of the public API.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from pandas.api.extensions import ExtensionDtype

__all__ = [
    "get_series_class",
    "register_series_class",
    "series_for_dtype",
    "series_from_manager",
    "wrap_series",
]

_SERIES_CLASSES: dict[type[ExtensionDtype], type[pd.Series]] = {}
"""The registered Series subclasses, by the class of their dtype."""


def register_series_class(dtype_class: type[ExtensionDtype], series_class: type[pd.Series]) -> None:
    """Register the Series subclass that series of an extension dtype are returned as.

    Parameters
    ----------
    dtype_class : type[ExtensionDtype]
        The class of the extension dtype. It also stands for its subclasses,
        unless one of them is registered itself.
    series_class : type[pd.Series]
        The ``pd.Series`` subclass for series of this dtype. It must be
        constructible from a pandas Series of the dtype, as
        ``series_class(series, copy=False)``, and carry no state of its own:
        pandas builds new ones from the data alone.
    """
    _SERIES_CLASSES[dtype_class] = series_class


def get_series_class(dtype: Any) -> type[pd.Series] | None:
    """The Series subclass registered for a dtype, or None if there is none.

    The class of the dtype is looked up first, then its base classes, so that
    the most specific registration wins.
    """
    for dtype_class in type(dtype).__mro__:
        series_class = _SERIES_CLASSES.get(dtype_class)
        if series_class is not None:
            return series_class
    return None


def wrap_series(series: pd.Series) -> pd.Series:
    """Return a series as the Series subclass registered for its dtype, or unchanged if there is none."""
    series_class = get_series_class(series.dtype)
    if series_class is None or isinstance(series, series_class):
        return series
    return series_class(series, copy=False)


def series_for_dtype(data=None, *args, **kwargs) -> pd.Series:
    """Build a Series as ``pandas.Series`` does, in the class registered for its dtype if there is one.

    This is what pandas gets as ``_constructor`` and ``_constructor_sliced``,
    the constructors of the results of Series operations and of the columns
    and rows of a frame.
    """
    return wrap_series(pd.Series(data, *args, **kwargs))


def series_from_manager(
    mgr, axes, default: type[pd.Series] = pd.Series, *, use_registry: bool = True
) -> pd.Series:
    """Build a Series from its block manager, in the class registered for its dtype, or in ``default``.
    Without ``use_registry`` it is always built in ``default``.

    This is what ``_constructor_from_mgr`` and ``_constructor_sliced_from_mgr``
    do in pandas, which most operations go through, such as selecting a
    column, slicing and ``copy``. pandas' own versions build a pandas Series
    and pass it to the constructor, which builds more of them. Building it
    once, directly in its class, makes these operations as fast as in pandas.
    It relies on pandas internals: without it, pandas falls back to the
    constructor, with the same results.
    """
    series_class = (get_series_class(mgr.dtype) if use_registry else None) or default
    series = series_class._from_mgr(mgr, axes=axes)
    # pandas' versions do this too: __init__ did not run, and the caller sets the real name
    object.__setattr__(series, "_name", None)
    return series
