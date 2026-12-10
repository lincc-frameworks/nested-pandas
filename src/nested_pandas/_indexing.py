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
        value = self.obj._wrap_assigned_value(key, value, positional=self.name == "iloc")
        super().__setitem__(key, value)  # type: ignore[misc]


class ValueWrappingLocIndexer(_ValueWrappingMixin, _LocIndexer):
    """``.loc`` of an object that rewraps assigned values, see this module."""


class ValueWrappingILocIndexer(_ValueWrappingMixin, _iLocIndexer):
    """``.iloc`` of an object that rewraps assigned values, see this module."""
