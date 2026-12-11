"""``.loc`` and ``.iloc`` indexers that let a Series or DataFrame subclass rewrap an assigned value.

pandas inspects the value of an assignment before the extension array of the
target gets it. It takes a DataFrame for a frame to align and a numpy array
for a sequence of values, so a nested dataframe or a tensor meant as a single
element is misread: the assignment raises, or sets missing values. The
indexers here give the object they belong to the chance to rewrap the value,
in a form that pandas passes on untouched, before pandas looks at it.

The object implements ``_wrap_assigned_value(key, value, *, positional)``,
which gets the key and the value of the assignment, and whether the key is
positional (``.iloc``) or by label (``.loc``), and returns the value to assign.
"""

from typing import Any

import pandas as pd
import pyarrow as pa

# pandas does not expose its indexer classes. Subclassing them relies on: the classes existing under
# these names, their ``(name, obj)`` constructor, and ``__setitem__`` being the single entry point of
# assignment (it is marked @final, hence the type: ignore on the override). pyproject.toml pins the
# pandas minor versions this has been checked with.
from pandas.core.indexing import _iLocIndexer, _LocIndexer  # type: ignore[attr-defined]

__all__ = ["ValueWrappingILocIndexer", "ValueWrappingLocIndexer"]


class _ValueWrappingMixin:
    """Assignment through an indexer, with the value rewrapped by the object it belongs to."""

    obj: Any
    name: str

    def __setitem__(self, key, value) -> None:  # type: ignore[misc]
        # Nothing here may keep a reference to self.obj before pandas has run: pandas detects chained
        # assignment by counting the references to it.
        wrapped = self.obj._wrap_assigned_value(key, value, positional=self.name == "iloc")
        dtype = self.obj.dtype if self.obj.ndim == 1 else None
        super().__setitem__(key, wrapped)  # type: ignore[misc]
        if dtype is not None and self.obj.dtype != dtype:
            self._restore_dtype(dtype)

    def _restore_dtype(self, dtype: Any) -> None:
        """Give a Series its extension dtype back, if pandas turned it into a Series of objects that
        are all elements of that dtype.

        pandas 3.0 adds a row for a new label through an object Series, which
        leaves the elements, and the rewrapped one, as objects. A Series that
        holds anything else, because the assigned value was not an element, is
        left as pandas made it.
        """
        series = self.obj
        try:
            array = dtype.construct_array_type()._from_sequence(series.to_numpy(dtype=object), dtype=dtype)
        except (ValueError, TypeError, pa.ArrowException):
            return
        series._update_inplace(pd.Series(array, index=series.index, name=series.name))


class ValueWrappingLocIndexer(_ValueWrappingMixin, _LocIndexer):
    """``.loc`` of an object that rewraps assigned values, see this module."""


class ValueWrappingILocIndexer(_ValueWrappingMixin, _iLocIndexer):
    """``.iloc`` of an object that rewraps assigned values, see this module."""
