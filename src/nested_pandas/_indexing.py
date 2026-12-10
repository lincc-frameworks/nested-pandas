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

__all__ = [
    "CHAINED_WARNING_DISABLED",
    "REF_COUNT",
    "ValueWrappingILocIndexer",
    "ValueWrappingLocIndexer",
    "is_local_in_caller_frame",
    "is_setitem_syntax_in_caller_frame",
    "warn_chained_assignment",
]


is_local_in_caller_frame = com.is_local_in_caller_frame
is_setitem_syntax_in_caller_frame = getattr(com, "is_setitem_syntax_in_caller_frame", lambda: True)
"""The helpers of pandas' chained-assignment check. The second one was added in pandas 3.1."""


def warn_chained_assignment() -> None:
    """Emit pandas' chained-assignment warning, pointing at the statement that called ``__setitem__``.

    With copy-on-write, ``frame["column"][key] = value`` sets the value in a
    temporary Series that is then dropped, so it never changes ``frame``.
    pandas warns about it at the top of ``Series.__setitem__`` and
    ``DataFrame.__setitem__``, when nothing but the running statement refers
    to the object. A subclass that overrides ``__setitem__`` adds a reference
    of its own, which hides the temporary from that check.

    So an override makes pandas' check itself, first thing, and calls this
    function if it holds::

        if (
            not CHAINED_WARNING_DISABLED
            and sys.getrefcount(self) <= REF_COUNT
            and not is_local_in_caller_frame(self)
            and is_setitem_syntax_in_caller_frame()
        ):
            warn_chained_assignment()

    The condition is pandas' own, with pandas' constants and helpers, which
    know how each Python version counts references. It cannot be moved into a
    function: it counts the references to ``self`` and looks at the frame
    that called ``__setitem__``, and both change one call further down.
    """
    warnings.warn(_chained_assignment_msg, ChainedAssignmentError, stacklevel=3)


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
