"""Assigning one nested dataframe, or one tensor, through every kind of key that pandas takes.

``NestedSeries``, ``TensorSeries`` and ``NestedFrame`` rewrap the value of an
assignment and leave the key to pandas, see ``nested_pandas._indexing``. So an
assignment must set exactly the rows that the same assignment sets in a plain
pandas object. Each test here makes it with every key that suits an index,
and compares with a pandas Series, or DataFrame, of integers.
"""

import warnings

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from nested_pandas import NestedDtype, NestedFrame, TensorSeries
from nested_pandas.series.nestedseries import NestedSeries

N_ROWS = 6
ASSIGNED = 99
"""The value that marks the assigned element, and the assigned rows of the pandas reference."""

MASK = np.array([True, False, True, False, False, True])


def nested_element(value: int) -> pd.DataFrame:
    """A nested dataframe marked with ``value``."""
    return pd.DataFrame({"a": [value, value]})


def tensor_element(value: int) -> np.ndarray:
    """A tensor marked with ``value``."""
    return np.full((2, 2), float(value))


ELEMENTS = {
    "nested_dataframe": lambda: nested_element(ASSIGNED),
    "nested_dict": lambda: {"a": [ASSIGNED, ASSIGNED]},
    "tensor": lambda: tensor_element(ASSIGNED),
}
"""The elements to assign, by name."""

INDEXES = {
    "int_labels": pd.Index([10, 11, 12, 13, 14, 15]),
    "str_labels": pd.Index(list("abcdef")),
    "duplicate_labels": pd.Index(["a", "a", "b", "b", "c", "c"]),
    "datetime": pd.date_range("2026-01-01", periods=N_ROWS, freq="D"),
    "multi_index": pd.MultiIndex.from_product([["x", "y", "z"], [1, 2]]),
    "range_index": pd.RangeIndex(N_ROWS),
}
"""The indexes of the objects assigned into, by name."""

POSITION_KEYS = {
    "int": 2,
    "negative int": -1,
    "numpy int": np.int64(3),
    "list": [0, 4],
    "int array": np.array([5, 0]),
    "range": range(1, 3),
    "slice": slice(1, 4),
    "slice with step": slice(None, None, 2),
    "bool array": MASK,
    "callable": lambda obj: [1, 2],
    "empty list": [],
    "empty slice": slice(3, 3),
    "all-False mask": np.zeros(N_ROWS, dtype=bool),
    "Ellipsis": Ellipsis,
}
"""Keys for ``.iloc``, by name."""


def label_keys(index: pd.Index) -> dict:
    """Keys for ``.loc`` and ``[]`` that suit the index, by name."""
    keys = {
        "label": index[2],
        "list of labels": [index[0], index[4]],
        "pandas Index of labels": index[[1, 2]],
        "slice of labels": slice(index[1], index[3]),
        "slice(None)": slice(None),
        "bool array": MASK,
        "bool list": MASK.tolist(),
        "bool Series": pd.Series(MASK, index=index),
        "nullable bool array": pd.array([True, None, False, True, False, False], dtype="boolean"),
        "callable": lambda obj: MASK,
        "empty list": [],
        "all-False mask": np.zeros(N_ROWS, dtype=bool),
        "Ellipsis": Ellipsis,
    }
    if isinstance(index, pd.DatetimeIndex):
        keys["partial date string"] = "2026-01-03"
        keys["slice of date strings"] = slice("2026-01-02", "2026-01-04")
    if isinstance(index, pd.MultiIndex):
        keys["first level"] = "y"
        keys["tuple of all levels"] = ("z", 1)
        keys["list of tuples"] = [("x", 1), ("z", 2)]
    return keys


def assign(obj, target: str, key, value) -> None:
    """Assign ``value`` to the rows ``key`` selects in a Series, or in column "col" of a DataFrame."""
    if target == "series[]":
        obj[key] = value
    elif target == "series.loc":
        obj.loc[key] = value
    elif target == "series.iloc":
        obj.iloc[key] = value
    elif target == "frame.loc":
        obj.loc[key, "col"] = value
    elif target == "frame.iloc":
        obj.iloc[key, 1] = value
    else:  # pragma: no cover
        raise ValueError(target)


def marks(column: pd.Series) -> list:
    """The value marking each element of a column: of integers, nested dataframes or tensors."""
    result: list[int | None] = []
    for element in column:
        if isinstance(element, pd.DataFrame):
            result.append(int(element["a"].iloc[0]))
        elif isinstance(element, np.ndarray):
            result.append(int(element.ravel()[0]))
        else:
            result.append(None if pd.isna(element) else int(element))
    return result


def make_column(element_name: str, index: pd.Index) -> pd.Series:
    """A column of ``N_ROWS`` elements of the kind of the element, each marked with its position."""
    if element_name == "tensor":
        stack = np.stack([tensor_element(position) for position in range(N_ROWS)])
        return TensorSeries.from_stack(stack, index=index)
    dtype = NestedDtype.from_columns({"a": pa.int64()})
    series = NestedSeries([nested_element(position) for position in range(N_ROWS)], index=index, dtype=dtype)
    # A copy, so that the tests also cover series that are the result of an operation
    return series.copy()


TARGETS = ["series[]", "series.loc", "series.iloc", "frame.loc", "frame.iloc"]


@pytest.mark.parametrize("index_name", INDEXES)
@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("element_name", ELEMENTS)
def test_assign_element_with_every_key(element_name, target, index_name):
    """One element assigned with each key lands in the rows where pandas puts a value with that key."""
    index = INDEXES[index_name]
    keys = POSITION_KEYS if target.endswith("iloc") else label_keys(index)
    in_frame = target.startswith("frame")

    failures = []
    n_compared = 0
    for key_name, key in keys.items():
        # What pandas does with this key, on integers marked with their positions
        reference = pd.Series(np.arange(N_ROWS), index=index)
        if in_frame:
            reference = pd.DataFrame({"x": np.arange(N_ROWS), "col": reference})
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                assign(reference, target, key, ASSIGNED)
        except Exception:  # noqa: BLE001
            continue  # pandas does not take this key for this index
        expected = marks(reference["col"] if in_frame else reference)

        column = make_column(element_name, index)
        obj = NestedFrame({"x": np.arange(N_ROWS), "col": column}) if in_frame else column
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                assign(obj, target, key, ELEMENTS[element_name]())
        except Exception as error:  # noqa: BLE001
            failures.append(f"{key_name}: {type(error).__name__}: {error}")
            continue
        result = obj["col"] if in_frame else obj
        n_compared += 1
        if type(result.dtype) is not type(column.dtype):
            failures.append(f"{key_name}: the column became {result.dtype}")
        elif marks(result) != expected:
            failures.append(f"{key_name}: got {marks(result)}, pandas gives {expected}")

    assert not failures, "\n".join(failures)
    assert n_compared >= 8, "pandas rejected most keys, the test compares too little"
