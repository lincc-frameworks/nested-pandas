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

import functools
import sys
import warnings
from typing import Any

import pandas as pd
import pandas.core.common as com
import pyarrow as pa
from pandas.compat import CHAINED_WARNING_DISABLED
from pandas.compat._constants import REF_COUNT

# pandas does not expose its indexer classes. Subclassing them relies on: the classes existing under
# these names, their ``(name, obj)`` constructor, and ``__setitem__`` being the single entry point of
# assignment (it is marked @final, hence the type: ignore on the override). pyproject.toml pins the
# pandas minor versions this has been checked with.
from pandas.core.indexing import _iLocIndexer, _LocIndexer  # type: ignore[attr-defined]
from pandas.errors import ChainedAssignmentError
from pandas.errors.cow import _chained_assignment_msg

__all__ = ["ValueWrappingILocIndexer", "ValueWrappingLocIndexer", "warns_on_chained_assignment"]


def warns_on_chained_assignment(setitem):
    """Decorate an overridden ``__setitem__`` so that it warns, as pandas does, when it runs on a
    temporary object.

    With copy-on-write, ``frame["column"][key] = value`` sets the value in a
    temporary Series that is then dropped, so it never changes ``frame``.
    pandas warns about it at the top of ``Series.__setitem__`` and
    ``DataFrame.__setitem__``, when nothing but the running statement refers
    to the object. A subclass that overrides ``__setitem__`` adds a reference
    of its own, which hides the temporary from pandas' check.

    The function this gives is what Python calls for ``obj[key] = value``, so
    it stands exactly where pandas' own ``__setitem__`` would, and makes
    pandas' check from there before calling the override. The check is
    copied from pandas and uses pandas' constants and helpers, which know how
    each Python version counts references. This is the one place to update
    if pandas changes it: compare with ``pandas.Series.__setitem__``.
    """
    # Added in pandas 3.1
    is_setitem_syntax_in_caller_frame = getattr(com, "is_setitem_syntax_in_caller_frame", lambda: True)

    @functools.wraps(setitem)
    def setitem_with_check(self, key, value):
        if (
            not CHAINED_WARNING_DISABLED
            and sys.getrefcount(self) <= REF_COUNT
            and not com.is_local_in_caller_frame(self)
            and is_setitem_syntax_in_caller_frame()
        ):
            warnings.warn(_chained_assignment_msg, ChainedAssignmentError, stacklevel=2)
        return setitem(self, key, value)

    return setitem_with_check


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
