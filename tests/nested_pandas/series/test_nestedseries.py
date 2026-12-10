import pickle

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from nested_pandas import NestedDtype
from nested_pandas.series.nestedseries import NestedSeries


def test_init_nestedseries():
    """Test initialization of NestedSeries."""
    series = pd.Series(
        data=[
            (np.array([1, 2]), np.array([0, 1])),
            (np.array([3, 4]), np.array([0, 1])),
            (np.array([5, 6]), np.array([0, 1])),
        ],
        index=[0, 1, 2],
        dtype=NestedDtype(pa.struct([("a", pa.list_(pa.int64())), ("b", pa.list_(pa.int64()))])),
    )
    nested_series = NestedSeries(series)

    assert isinstance(nested_series, NestedSeries)
    assert nested_series.dtype == NestedDtype(
        pa.struct([("a", pa.list_(pa.int64())), ("b", pa.list_(pa.int64()))])
    )
    assert nested_series.index.equals(pd.Index([0, 1, 2]))


def test_repr_html():
    """Test the HTML repr renders nested cells like a one-column NestedFrame, with the same cap, and
    is absent for other dtypes."""
    from nested_pandas import NestedFrame
    from nested_pandas.display import MAX_RENDERED

    n = MAX_RENDERED + 2
    base = NestedFrame(data={"c": [[1, 2, 3]] * n}, index=range(10, 10 + n)).nest_lists(["c"], name="nested")
    series = base["nested"]
    assert isinstance(series, NestedSeries)
    html = series._repr_html_()
    assert html.count("+2 rows") == MAX_RENDERED
    assert html.count("not rendered in preview") == 2
    assert ">11</th>" in html  # the index is kept
    assert f"{n} rows x 1 columns" in html
    assert NestedSeries([1, 2, 3])._repr_html_() is None


def test_nestedonly_decorator():
    """Test nested_only decorator."""

    series = NestedSeries([1, 2, 3, 4, 5])

    # Check nested only properties for decorator functionality
    for prop in ["columns", "flat_length"]:
        with pytest.raises(TypeError, match=f"'{prop}' can only be used with a NestedDtype"):
            getattr(series, prop)

    # Check nested only methods for decorator functionality
    for func in ["len", "explode", "to_lists"]:
        with pytest.raises(TypeError, match=f"'{func}' can only be used with a NestedDtype"):
            getattr(series, func)()


def test_nestedseries_columns():
    """Test columns property of NestedSeries."""
    series = NestedSeries(
        data=[
            (np.array([1, 2]), np.array([0, 1])),
            (np.array([3, 4]), np.array([0, 1])),
        ],
        index=[0, 1],
        dtype=NestedDtype(pa.struct([("a", pa.list_(pa.int64())), ("b", pa.list_(pa.int64()))])),
    )

    assert series.columns == ["a", "b"]


def test_nestedseries_flat_length():
    """Test flat_length property of NestedSeries."""
    series = NestedSeries(
        data=[
            (np.array([1, 2]), np.array([0, 1])),
            (np.array([3, 4]), np.array([0, 1])),
        ],
        index=[0, 1],
        dtype=NestedDtype(pa.struct([("a", pa.list_(pa.int64())), ("b", pa.list_(pa.int64()))])),
    )

    assert series.flat_length == 4


def test_nestedseries_len():
    """Test len() method of NestedSeries."""
    series = NestedSeries(
        data=[
            (np.array([1, 2]), np.array([0, 1])),
            (np.array([3, 4]), np.array([0, 1])),
        ],
        index=[0, 1],
        dtype=NestedDtype(pa.struct([("a", pa.list_(pa.int64())), ("b", pa.list_(pa.int64()))])),
    )

    assert list(series.len()) == [2, 2]


def test_nestedseries_getitem_single_column():
    """Test getitem for a single column in NestedSeries."""
    series = NestedSeries(
        data=[
            (np.array([1, 2]), np.array([0, 1])),
            (np.array([3, 4]), np.array([0, 1])),
        ],
        index=[0, 1],
        dtype=NestedDtype(pa.struct([("a", pa.list_(pa.int64())), ("b", pa.list_(pa.int64()))])),
    )

    result = series["a"]
    expected = pd.Series([1, 2, 3, 4], index=[0, 0, 1, 1], dtype=pd.ArrowDtype(pa.int64()), name="a")
    pd.testing.assert_series_equal(result, expected)


def test_nestedseries_getitem_multiple_columns():
    """Test getitem for multiple columns in NestedSeries."""
    series = NestedSeries(
        data=[
            (np.array([1, 2]), np.array([0, 1])),
            (np.array([3, 4]), np.array([0, 1])),
        ],
        index=[0, 1],
        dtype=NestedDtype(pa.struct([("a", pa.list_(pa.int64())), ("b", pa.list_(pa.int64()))])),
    )

    result = series[["a", "b"]]
    expected = series  # Full selection returns the original structure
    pd.testing.assert_series_equal(result, expected)


def test_nestedseries_getitem_masking():
    """Test getitem with boolean masking in NestedSeries."""
    series = NestedSeries(
        data=[
            (np.array([1, 2]), np.array([0, 1])),
            (np.array([3, 4]), np.array([0, 1])),
        ],
        index=[0, 1],
        dtype=NestedDtype(pa.struct([("a", pa.list_(pa.int64())), ("b", pa.list_(pa.int64()))])),
        name="nested",
    )

    mask = pd.Series([True, False, False, True], index=[0, 0, 1, 1], dtype=bool, name="mask")
    result = series[mask]
    assert result.flat_length == 2


def test_nestedseries_getitem_index():
    """Test getitem with ordinary index selection in NestedSeries."""
    series = NestedSeries(
        data=[
            (np.array([1, 2]), np.array([0, 1])),
            (np.array([3, 4]), np.array([0, 1])),
        ],
        index=[0, 1],
        dtype=NestedDtype(pa.struct([("a", pa.list_(pa.int64())), ("b", pa.list_(pa.int64()))])),
    )

    result = series[0]
    expected = pd.DataFrame({"a": [1, 2], "b": [0, 1]}, index=[0, 1])
    pd.testing.assert_frame_equal(result, expected)


def test_nestedseries_getitem_non_nested_dtype():
    """Test setitem with a non-nested dtype."""
    series = NestedSeries(
        data=[1, 2, 3],
        index=[0, 1, 2],
        dtype=pd.ArrowDtype(pa.int64()),
    )

    assert series[0] == 1


def test_nestedseries_setitem_non_nested_dtype():
    """Test setitem with a non-nested dtype."""
    series = NestedSeries(
        data=[1, 2, 3],
        index=[0, 1, 2],
        dtype=pd.ArrowDtype(pa.int64()),
    )

    series[0] = 10
    assert series[0] == 10


def test_nestedseries_setitem_single_column():
    """Test setitem for a single column in NestedSeries."""
    series = NestedSeries(
        data=[
            (np.array([1, 2]), np.array([0, 1])),
            (np.array([3, 4]), np.array([0, 1])),
        ],
        index=[0, 1],
        dtype=NestedDtype(pa.struct([("a", pa.list_(pa.int64())), ("b", pa.list_(pa.int64()))])),
    )

    series["a"] = pd.Series([10, 20, 30, 40], index=[0, 0, 1, 1])
    expected = pd.Series([10, 20, 30, 40], index=[0, 0, 1, 1], dtype=pd.ArrowDtype(pa.int64()), name="a")
    pd.testing.assert_series_equal(series["a"], expected)

    series["a"] = 5
    expected = pd.Series([5, 5, 5, 5], index=[0, 0, 1, 1], dtype=pd.ArrowDtype(pa.int64()), name="a")
    pd.testing.assert_series_equal(series["a"], expected)


def test_nestedseries_explode():
    """Test explode method of NestedSeries."""
    series = NestedSeries(
        data=[
            (np.array([1, 2]), np.array([0, 1])),
            (np.array([3, 4]), np.array([0, 1])),
        ],
        index=[0, 1],
        dtype=NestedDtype(pa.struct([("a", pa.list_(pa.int64())), ("b", pa.list_(pa.int64()))])),
    )

    flat_df = series.explode()
    assert isinstance(flat_df, pd.DataFrame)
    assert list(flat_df.columns) == ["a", "b"]
    assert flat_df.shape == (4, 2)


def test_nestedseries_explode_single_column():
    """Test explode method of NestedSeries for a single column."""
    series = NestedSeries(
        data=[
            (np.array([1, 2]), np.array([0, 1])),
            (np.array([3, 4]), np.array([0, 1])),
        ],
        index=[0, 1],
        dtype=NestedDtype(pa.struct([("a", pa.list_(pa.int64())), ("b", pa.list_(pa.int64()))])),
    )

    flat_series = series.explode(columns="a")
    assert isinstance(flat_series, pd.DataFrame)
    assert flat_series.columns == ["a"]
    assert flat_series.shape == (4, 1)


def test_nestedseries_to_lists():
    """Test to_lists method of NestedSeries."""
    series = NestedSeries(
        data=[
            (np.array([1, 2]), np.array([0, 1])),
            (np.array([3, 4]), np.array([0, 1])),
        ],
        index=[0, 1],
        dtype=NestedDtype(pa.struct([("a", pa.list_(pa.int64())), ("b", pa.list_(pa.int64()))])),
    )

    lists = series.to_lists()
    assert len(lists) == 2
    assert lists["a"][0] == [1, 2]
    assert lists["a"][1] == [3, 4]


def test_nestedseries_to_lists_single_column():
    """Test to_lists method of NestedSeries for a single column."""
    series = NestedSeries(
        data=[
            (np.array([1, 2]), np.array([0, 1])),
            (np.array([3, 4]), np.array([0, 1])),
        ],
        index=[0, 1],
        dtype=NestedDtype(pa.struct([("a", pa.list_(pa.int64())), ("b", pa.list_(pa.int64()))])),
    )

    lists = series.to_lists(columns="a")
    assert len(lists) == 2
    assert lists["a"][0] == [1, 2]
    assert lists["a"][1] == [3, 4]


def _element(value: int, n_rows: int = 2) -> pd.DataFrame:
    """A nested dataframe of ``n_rows`` rows, with ``value`` in column "a"."""
    return pd.DataFrame({"a": [value] * n_rows})


def _first_values(series: pd.Series) -> list:
    """The first value of column "a" of each element, or None for a missing element."""
    return [None if element is pd.NA else int(element["a"].iloc[0]) for element in series]


@pytest.fixture
def nested_series():
    """A NestedSeries of [df(0), NA, df(2)] with index [10, 11, 12]."""
    dtype = NestedDtype.from_columns({"a": pa.int64()})
    return NestedSeries([_element(0), None, _element(2)], index=[10, 11, 12], dtype=dtype, name="nested")


@pytest.mark.parametrize(
    "assign,expected",
    [
        (lambda s, df: s.__setitem__(11, df), [0, 9, 2]),
        (lambda s, df: s.loc.__setitem__(11, df), [0, 9, 2]),
        (lambda s, df: s.iloc.__setitem__(1, df), [0, 9, 2]),
        (lambda s, df: s.iloc.__setitem__(-1, df), [0, None, 9]),
        (lambda s, df: s.iloc.__setitem__(slice(0, 2), df), [9, 9, 2]),
        (lambda s, df: s.loc.__setitem__(slice(11, 12), df), [0, 9, 9]),
        (lambda s, df: s.loc.__setitem__([10, 12], df), [9, None, 9]),
        (lambda s, df: s.__setitem__(np.array([True, True, False]), df), [9, 9, 2]),
        (lambda s, df: s.loc.__setitem__(s.isna(), df), [0, 9, 2]),
        (lambda s, df: s.loc.__setitem__(13, df), [0, None, 2, 9]),  # a new label
    ],
)
def test_nestedseries_assign_dataframe_as_element(nested_series, assign, expected):
    """A DataFrame assigned with [], .loc or .iloc is stored as one element in each selected row."""
    assign(nested_series, _element(9, n_rows=3))
    assert isinstance(nested_series.dtype, NestedDtype)
    assert _first_values(nested_series) == expected
    assert [
        len(element) for element in nested_series if element is not pd.NA and element["a"].iloc[0] == 9
    ] == [3] * expected.count(9)


def test_nestedseries_fillna_where_mask_with_dataframe(nested_series):
    """fillna, where and mask take a DataFrame as the element to fill with, and leave the series as is."""
    element = _element(9)
    assert _first_values(nested_series.fillna(element)) == [0, 9, 2]
    assert _first_values(nested_series.where(np.array([True, False, False]), element)) == [0, 9, 9]
    assert _first_values(nested_series.mask(np.array([True, False, False]), element)) == [9, None, 2]
    assert _first_values(nested_series) == [0, None, 2]

    # Without a DataFrame they behave as in pandas
    assert _first_values(nested_series.where(np.array([True, False, False]))) == [0, None, None]
    assert _first_values(nested_series.mask(np.array([True, False, False]))) == [None, None, 2]


@pytest.mark.parametrize(
    "assign,expected",
    [
        (lambda s, d: s.__setitem__(11, d), [0, 5, 2]),
        (lambda s, d: s.loc.__setitem__(11, d), [0, 5, 2]),
        (lambda s, d: s.iloc.__setitem__(1, d), [0, 5, 2]),
        (lambda s, d: s.iloc.__setitem__(slice(0, 2), d), [5, 5, 2]),
    ],
)
def test_nestedseries_assign_dict_as_element(nested_series, assign, expected):
    """A dict of the nested columns assigned with [], .loc or .iloc is stored as one element."""
    assign(nested_series, {"a": [5, 5]})
    assert _first_values(nested_series) == expected


def test_nestedseries_assign_other_values(nested_series):
    """Other values are assigned as before: None, and a list of one element per row"""
    nested_series.loc[10] = None
    nested_series.loc[[11, 12]] = [_element(6), _element(7)]
    assert _first_values(nested_series) == [None, 6, 7]


@pytest.mark.parametrize(
    "assign",
    [
        lambda s, df: s.__setitem__(11, df),
        lambda s, df: s.loc.__setitem__(11, df),
        lambda s, df: s.iloc.__setitem__(1, df),
        lambda s, df: s.fillna(df),
        lambda s, df: s.where(np.array([True, False, True]), df),
    ],
)
def test_nestedseries_assign_dataframe_with_other_columns_raises(nested_series, assign):
    """A DataFrame whose columns are not those of the nested column raises, and changes nothing."""
    with pytest.raises(ValueError, match="its columns must be"):
        assign(nested_series, pd.DataFrame({"other": [1.0]}))
    assert isinstance(nested_series.dtype, NestedDtype)
    assert _first_values(nested_series) == [0, None, 2]


def test_nestedseries_indexers_of_other_dtypes_are_unchanged():
    """A NestedSeries of another dtype assigns as a pandas Series"""
    series = NestedSeries([1, 2, 3])
    series.loc[0] = 10
    series.iloc[1] = 20
    assert series.fillna(0).tolist() == [10, 20, 3]


@pytest.mark.parametrize(
    "operation",
    [
        lambda s: s.duplicated(),
        lambda s: s.drop_duplicates(),
        lambda s: s.value_counts(),
        lambda s: s.value_counts(dropna=False),
        lambda s: s.unique(),
        lambda s: s.nunique(),
        lambda s: s.is_unique,
        lambda s: s.isin([_element(0)]),
        lambda s: pd.factorize(s),
    ],
)
def test_nestedseries_operations_comparing_elements_raise(nested_series, operation):
    """Operations that need to tell equal elements apart raise, for a NestedSeries and a pandas one."""
    for series in (nested_series, pd.Series(nested_series)):
        with pytest.raises(TypeError, match="not supported for nested columns"):
            operation(series)


@pytest.mark.parametrize(
    "operation",
    [
        lambda s: s.copy(),
        lambda s: s.iloc[:2],
        lambda s: s.head(2),
        lambda s: s.loc[[10, 12]],
        lambda s: s[np.array([True, False, True])],
        lambda s: s.take([2, 0]),
        lambda s: s.sort_index(ascending=False),
        lambda s: s.rename("other"),
        lambda s: s.reset_index(drop=True),
        lambda s: s.reindex([10, 11, 99]),
        lambda s: s.shift(1),
        lambda s: s.drop(10),
        lambda s: s.fillna(_element(9)),
        lambda s: s.where(np.array([True, False, True]), _element(9)),
        lambda s: s.astype(s.dtype),
        lambda s: pd.concat([s, s]),
        lambda s: pickle.loads(pickle.dumps(s)),
    ],
)
def test_nestedseries_results_of_nested_dtype_stay_nestedseries(nested_series, operation):
    """Results of operations that are still of NestedDtype are NestedSeries, with its methods."""
    result = operation(nested_series)
    assert type(result) is NestedSeries
    assert result.dtype == nested_series.dtype
    assert result.columns == ["a"]


@pytest.mark.parametrize(
    "operation",
    [
        lambda s: s.isna(),
        lambda s: s.astype(object),
        lambda s: s.map(lambda element: 1),
        lambda s: s.index.to_series(),
        lambda s: s["a"],
    ],
)
def test_nestedseries_results_of_other_dtypes_are_pandas_series(nested_series, operation):
    """Results of operations that are not of NestedDtype are plain pandas Series."""
    result = operation(nested_series)
    assert type(result) is pd.Series
    assert not isinstance(result.dtype, NestedDtype)


def test_nestedseries_assign_to_derived_series(nested_series):
    """A series derived from a NestedSeries takes a DataFrame as an element like the original does."""
    derived = nested_series.copy()
    derived.loc[11] = _element(9)
    derived.iloc[0] = {"a": [8, 8]}
    sliced = derived.iloc[1:]
    sliced.loc[12] = _element(7)
    assert _first_values(derived) == [8, 9, 2]
    assert _first_values(sliced) == [9, 7]
    assert _first_values(nested_series) == [0, None, 2]


def test_nestedseries_boolean_series_masks(nested_series):
    """A boolean Series over the rows of the series selects rows, and one over the flat rows of the
    nested dataframes filters these."""
    assert _first_values(nested_series.dropna()) == [0, 2]
    assert _first_values(nested_series[nested_series.notna()]) == [0, 2]
    assert type(nested_series.dropna()) is NestedSeries

    flat_mask = nested_series["a"] > 0
    assert len(flat_mask) == 4 and len(nested_series) == 3
    filtered = nested_series[flat_mask]
    assert len(filtered) == 3
    assert filtered.nest.flat_length == 2

    with pytest.raises(ValueError, match="Boolean mask must have the same index"):
        nested_series[pd.Series([True, False])]
