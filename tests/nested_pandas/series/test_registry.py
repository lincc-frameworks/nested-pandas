"""Tests of the registry of Series subclasses, and of the Series pandas builds through it."""

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from pandas.api.extensions import ExtensionDtype

from nested_pandas import NestedDtype, NestedFrame, NestedSeries, TensorDtype, TensorSeries
from nested_pandas.datasets import generate_data
from nested_pandas.series import _registry as registry
from nested_pandas.series._registry import (
    get_series_class,
    register_series_class,
    series_for_dtype,
    wrap_series,
)


@pytest.fixture
def nf():
    """A NestedFrame with base columns "a" and "b", a nested column and a tensor column."""
    frame = generate_data(4, 3, seed=1)
    frame["image"] = np.arange(16.0).reshape(4, 2, 2)
    return frame


def test_get_series_class():
    """The registered classes are found by dtype, and other dtypes have none."""
    assert get_series_class(NestedDtype.from_columns({"a": pa.int64()})) is NestedSeries
    assert get_series_class(TensorDtype(pa.fixed_shape_tensor(pa.float64(), [2, 2]))) is TensorSeries
    for dtype in (np.dtype("float64"), pd.ArrowDtype(pa.int64()), pd.StringDtype(), np.dtype(object)):
        assert get_series_class(dtype) is None


def test_register_series_class_for_dtype_subclasses(monkeypatch):
    """A registration stands for the subclasses of the dtype, unless one is registered itself."""
    monkeypatch.setattr(registry, "_SERIES_CLASSES", dict(registry._SERIES_CLASSES))

    class BaseDtype(ExtensionDtype):
        """A dtype to register a Series class for."""

    class SubDtype(BaseDtype):
        """A dtype that inherits the registration of its base class."""

    class OtherSubDtype(BaseDtype):
        """A dtype with a registration of its own."""

    class BaseSeries(pd.Series):
        """The Series class of BaseDtype."""

    class OtherSeries(pd.Series):
        """The Series class of OtherSubDtype."""

    # Registered in the order that a first-match lookup would get wrong
    register_series_class(BaseDtype, BaseSeries)
    register_series_class(OtherSubDtype, OtherSeries)

    assert get_series_class(BaseDtype()) is BaseSeries
    assert get_series_class(SubDtype()) is BaseSeries
    assert get_series_class(OtherSubDtype()) is OtherSeries


def test_registry_is_not_changed_by_other_tests():
    """Only the classes of this package are registered."""
    assert {NestedDtype: NestedSeries, TensorDtype: TensorSeries} == registry._SERIES_CLASSES


def test_wrap_series(nf):
    """A series is returned in the class of its dtype, the same object if it is in it already."""
    nested, tensors, plain = nf["nested"], nf["image"], nf["a"]

    wrapped = wrap_series(pd.Series(nested))
    assert type(wrapped) is NestedSeries
    assert wrapped.array.equals(nested.array)
    assert wrap_series(nested) is nested

    assert type(wrap_series(pd.Series(tensors))) is TensorSeries
    assert wrap_series(tensors) is tensors

    assert wrap_series(plain) is plain
    assert type(plain) is pd.Series


def test_series_for_dtype(nf):
    """The constructor builds a Series as pandas does, in the class of its dtype."""
    built = series_for_dtype(nf["nested"].array, index=[5, 6, 7, 8], name="other")
    assert type(built) is NestedSeries
    assert built.index.tolist() == [5, 6, 7, 8] and built.name == "other"

    assert type(series_for_dtype(nf["image"].array)) is TensorSeries
    assert type(series_for_dtype([1, 2, 3])) is pd.Series
    assert type(series_for_dtype(dtype="float64")) is pd.Series


COLUMN_ACCESS = {
    "getitem": lambda frame, column: frame[column],
    "loc": lambda frame, column: frame.loc[:, column],
    "iloc": lambda frame, column: frame.iloc[:, frame.columns.get_loc(column)],
    "get": lambda frame, column: frame.get(column),
    "attribute": lambda frame, column: getattr(frame, column),
    "items": lambda frame, column: dict(frame.items())[column],
    "xs": lambda frame, column: frame.xs(column, axis=1),
    "pop": lambda frame, column: frame.copy().pop(column),
    "squeeze": lambda frame, column: frame[[column]].squeeze(axis=1),
    "sliced frame": lambda frame, column: frame.iloc[:2][column],
    "queried frame": lambda frame, column: frame.query("a > -1")[column],
    "copied frame": lambda frame, column: frame.copy()[column],
}


@pytest.mark.parametrize("access", COLUMN_ACCESS)
def test_frame_columns_come_in_the_class_of_their_dtype(nf, access):
    """However a column of a NestedFrame is selected, it comes in the Series class of its dtype."""
    select = COLUMN_ACCESS[access]
    assert type(select(nf, "nested")) is NestedSeries
    assert type(select(nf, "image")) is TensorSeries
    assert type(select(nf, "a")) is pd.Series


def test_other_series_of_a_frame_are_pandas_series(nf):
    """Rows, reductions and descriptions of a NestedFrame are plain pandas Series."""
    assert type(nf.iloc[0]) is pd.Series
    assert type(nf.loc[0]) is pd.Series
    assert type(nf.dtypes) is pd.Series
    assert type(nf[["a", "b"]].sum()) is pd.Series
    assert type(nf.isna()["nested"]) is pd.Series
    assert type(nf.count()) is pd.Series
    assert all(type(row) is pd.Series for _, row in nf.iterrows())


def test_rows_of_a_frame_of_one_nested_dtype_are_pandas_series():
    """A row is a pandas Series even when every column has the same nested dtype, so that its labels,
    the columns of the frame, are not taken for nested sub-columns."""
    element = pd.DataFrame({"a": [1, 2]})
    dtype = NestedDtype.from_columns({"a": pa.int64()})
    # One of the columns is called like the nested sub-column
    frame = NestedFrame(
        {
            "n": NestedSeries([element, element], dtype=dtype),
            "a": NestedSeries([element, element], dtype=dtype),
        }
    )

    rows = [frame.iloc[0], frame.loc[1], frame.xs(0), next(frame.iterrows())[1]]
    for row in rows:
        assert type(row) is pd.Series
        pd.testing.assert_frame_equal(row["a"], element)
    # The row itself has the nested dtype, which is what would make it a NestedSeries
    assert frame.iloc[0].dtype == dtype

    assert type(frame["a"]) is NestedSeries
    assert type(frame.iloc[:, 1]) is NestedSeries


def test_sub_columns_are_pandas_series(nf):
    """A sub-column of a nested column is a flat pandas Series, as before."""
    assert type(nf["nested.t"]) is pd.Series
    assert len(nf["nested.t"]) == 12


def test_selected_column_does_not_share_writes_with_the_frame(nf):
    """Writing to a selected column, through pandas or through the nest accessor, leaves the frame as
    it is: copy-on-write."""
    before = nf["nested.t"].tolist()
    tensors_before = nf["image"].to_stack().copy()

    column = nf["nested"]
    column["t"] = np.zeros(12)
    column.nest["flux"] = -1.0
    column.iloc[0] = None
    assert nf["nested.t"].tolist() == before
    assert not nf["nested"].isna().any()

    tensors = nf["image"]
    tensors.iloc[0] = np.zeros((2, 2))
    np.testing.assert_array_equal(nf["image"].to_stack(), tensors_before)


def test_results_of_series_operations_follow_the_dtype(nf):
    """The result of an operation on one of the Series classes comes in the class of its own dtype."""
    assert type(nf["image"].iloc[:2]) is TensorSeries
    assert type(nf["image"].copy()) is TensorSeries
    assert type(nf["image"].isna()) is pd.Series
    assert type(nf["image"].astype(object)) is pd.Series

    assert type(nf["nested"].iloc[:2]) is NestedSeries
    assert type(nf["nested"].isna()) is pd.Series

    # The constructor pandas gets from each class builds the class of the data, not its own
    assert type(nf["nested"]._constructor(nf["image"].array)) is TensorSeries
    assert type(nf["image"]._constructor(nf["nested"].array)) is NestedSeries
    assert type(nf["image"]._constructor([1, 2, 3])) is pd.Series


def test_plain_pandas_frames_are_unchanged(nf):
    """A pandas DataFrame holding the same columns gives pandas Series, the registry is for NestedFrame."""
    plain = pd.DataFrame(nf)
    assert type(plain["nested"]) is pd.Series
    assert type(plain["image"]) is pd.Series
    assert type(NestedFrame(plain)["nested"]) is NestedSeries
