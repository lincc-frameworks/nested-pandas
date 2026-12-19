import re
import warnings
from collections import OrderedDict
from io import StringIO

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from numba import njit
from pandas.compat import CHAINED_WARNING_DISABLED
from pandas.testing import assert_frame_equal, assert_index_equal

from nested_pandas import NestedDtype, NestedFrame
from nested_pandas.datasets import generate_data
from nested_pandas.nestedframe.core import _SeriesFromNest
from nested_pandas.series.packer import pack_lists


def test_nestedframe_construction():
    """Test NestedFrame construction"""
    base = NestedFrame(data={"a": [1, 2, 3], "b": [2, 4, 6]}, index=[0, 1, 2])

    assert isinstance(base, NestedFrame)
    assert_frame_equal(base, pd.DataFrame({"a": [1, 2, 3], "b": [2, 4, 6]}, index=[0, 1, 2]))

    list_struct_array = pa.array(
        [[{"x": 1, "y": 1.0}], [{"x": 2, "y": 2.0}], [{"x": 3, "y": 3.0}, {"x": 4, "y": 4.0}]]
    )
    list_struct_series = pd.Series(list_struct_array, dtype=pd.ArrowDtype(list_struct_array.type))
    nested_series = pd.Series(list_struct_series, dtype=NestedDtype(list_struct_array.type))

    nf = NestedFrame(base.to_dict(orient="series") | {"list_struct": list_struct_series})
    # Test auto-cast to nested
    assert_frame_equal(nf, base.assign(list_struct=nested_series))


def test_nestedframe_construction_dotted_columns():
    """Test that "nested.field" columns are packed into a nested column by the constructor"""
    data = [
        [1, [60000.0, 60001.0, 60002.0], [18.5, 18.7, 18.6], 10.0],
        [2, [60000.5, 60003.0, 60010.0], [20.1, 20.0, 19.9], 20.0],
    ]
    nf = NestedFrame(data, columns=["id", "lc.time", "lc.mag", "ra"])

    expected = NestedFrame(data, columns=["id", "time", "mag", "ra"]).nest_lists(["time", "mag"], "lc")
    assert_frame_equal(nf, expected)
    assert nf["lc.time"].dtype == pd.ArrowDtype(pa.float64())
    assert nf["lc.mag"].dtype == pd.ArrowDtype(pa.float64())

    # dict input with columns selection
    nf = NestedFrame({"id": [1, 2], "lc.mag": [[18.5, None], [20.1]]}, columns=["id", "lc.mag"])
    assert nf.nested_columns == ["lc"]
    assert nf["lc.mag"].dtype == pd.ArrowDtype(pa.float64())
    assert nf["lc.mag"].isna().tolist() == [False, True, False]

    # empty input
    nf = NestedFrame([], columns=["id", "lc.mag"])
    assert nf.nested_columns == ["lc"]


def test_nestedframe_construction_two_nested_columns():
    """Test that "nested.field" columns are packed into multiple nested columns by the constructor"""
    data = [
        [1, [60000.0, 60001.0], [4000.0, 5000.0, 6000.0], [18.5, 18.7], [1.0, 2.0, 3.0]],
        [2, [60002.0], [], [20.1], []],
    ]
    nf = NestedFrame(data, columns=["id", "lc.time", "sed.wave", "lc.mag", "sed.flux"])

    expected = (
        NestedFrame(data, columns=["id", "time", "wave", "mag", "flux"])
        .nest_lists(["time", "mag"], "lc")
        .nest_lists(["wave", "flux"], "sed")
    )
    assert_frame_equal(nf, expected)
    assert list(nf["lc"].columns) == ["time", "mag"]
    assert list(nf["sed"].columns) == ["wave", "flux"]


def test_nestedframe_construction_dotted_columns_errors():
    """Test errors when "nested.field" columns cannot be packed"""
    # mismatched list lengths
    with pytest.raises(ValueError):
        NestedFrame([[[60000.0, 60001.0], [18.5]]], columns=["lc.time", "lc.mag"])
    # scalar values
    with pytest.raises(ValueError):
        NestedFrame([[60000.0, 18.5]], columns=["lc.time", "lc.mag"])
    # conflicting with an existing column
    with pytest.raises(ValueError, match="already exists"):
        NestedFrame([[1, [18.5]]], columns=["lc", "lc.mag"])


def test_nestedseries_construction():
    """Test NestedSeries construction"""
    series = _SeriesFromNest([1, 2, 3], index=[0, 2, 4])

    assert isinstance(series, _SeriesFromNest)
    assert series[4] == 3

    # Exercise the constructor used during promoting operations
    combine_left = _SeriesFromNest([1, 2, 3], index=[0, 2, 4]) + pd.Series([1, 2, 3], index=[0, 2, 4])
    assert isinstance(combine_left, _SeriesFromNest)
    combine_right = pd.Series([1, 2, 3], index=[0, 2, 4]) + _SeriesFromNest([1, 2, 3], index=[0, 2, 4])
    assert isinstance(combine_right, _SeriesFromNest)

    # Exercising the expanddim constructor
    frame = series.to_frame()
    assert isinstance(frame, NestedFrame)
    assert (frame[0] == [1, 2, 3]).all()


def test_html_repr():
    """Just make sure the html representation code doesn't throw any errors"""

    base = NestedFrame(data={"a": [1, 2, 3], "b": [2, 4, 6]}, index=[0, 1, 2])

    assert list(base.all_columns.keys()) == ["base"]
    assert list(base.all_columns["base"]) == list(base.columns)

    nested = pd.DataFrame(
        data={"c": [0, 2, 4, 1, 4, 3, 1, 4, 1], "d": [5, 4, 7, 5, 3, 1, 9, 3, 4]},
        index=[0, 0, 0, 1, 1, 1, 2, 2, 2],
    )

    base = base.join_nested(nested, "nested")

    # Check nested repr
    base._repr_html_()

    # Check repr path without nested cols
    base[["a", "b"]]._repr_html_()

    # Check repr truncation for larger nf
    nf = generate_data(100, 2)
    nf._repr_html_()


def test_html_repr_empty_list():
    """Make sure the html representation handles empty lists correctly"""
    base = NestedFrame(data={"a": [1, 2], "b": [2, 4], "c": [[1, 2, 3], []]}, index=[0, 1])
    base = base.nest_lists(columns=["c"], name="nested")
    assert base["nested"].iloc[1].empty
    html = base._repr_html_()
    assert "+-1 rows" not in html and "None" in html


def test_html_repr_missing_nested_cell():
    """Make sure the html representation shows a missing nested cell as NA, for frames and series"""
    base = NestedFrame(data={"a": [1, 2, 3]}, index=[0, 1, 2])
    nested = pd.DataFrame({"c": [1.0, 2.0, 3.0]}, index=[0, 0, 2])
    base = base.join_nested(nested, "nested")
    assert base["nested"].iloc[1] is pd.NA

    for html in (base._repr_html_(), base["nested"]._repr_html_()):
        assert "&lt;NA&gt;" in html
        assert "None" not in html


def test_html_repr_small_rows():
    """Make sure the html representation handles small nested sub-frames correctly"""
    # 0 rows: displayed as None (same as Null)
    base = NestedFrame(data={"a": [1, 2], "b": [2, 4], "c": [[1, 2, 3], []]}, index=[0, 1])
    base = base.nest_lists(columns=["c"], name="nested")
    html = base._repr_html_()
    assert "+0 rows" not in html
    assert "None" in html  # empty sub-frame shown as None

    # 1 row: no "+0 rows" footer
    base = NestedFrame(data={"a": [1, 2], "b": [2, 4], "c": [[42], [1, 2, 3]]}, index=[0, 1])
    base = base.nest_lists(columns=["c"], name="nested")
    html = base._repr_html_()
    assert "+0 rows" not in html

    # 2 rows: show both rows, no "+1 rows" footer
    base = NestedFrame(data={"a": [1], "b": [2], "c": [[10, 20]]}, index=[0])
    base = base.nest_lists(columns=["c"], name="nested")
    html = base._repr_html_()
    assert "+1 rows" not in html


def test_html_repr_caps_rendered_nested_cells():
    """Make sure each nested column renders MAX_RENDERED cells as sub-frames and placeholders after,
    with empty cells not counted."""
    from nested_pandas.display import MAX_RENDERED

    n = MAX_RENDERED + 3
    lists = [[1, 2, 3]] * n
    lists[0] = []
    base = NestedFrame(data={"a": range(n), "c": lists, "d": lists}, index=range(n))
    base = base.nest_lists(columns=["c"], name="nested_c").nest_lists(columns=["d"], name="nested_d")
    html = base._repr_html_()
    assert html.count("+2 rows") == 2 * MAX_RENDERED
    assert html.count("not rendered in preview") == 2 * 2
    assert f"{n} rows x 3 columns" in html


def test_all_columns():
    """Test the all_columns function"""

    base = NestedFrame(data={"a": [1, 2, 3], "b": [2, 4, 6]}, index=[0, 1, 2])

    assert list(base.all_columns.keys()) == ["base"]
    assert list(base.all_columns["base"]) == list(base.columns)

    nested = pd.DataFrame(
        data={"c": [0, 2, 4, 1, 4, 3, 1, 4, 1], "d": [5, 4, 7, 5, 3, 1, 9, 3, 4]},
        index=[0, 0, 0, 1, 1, 1, 2, 2, 2],
    )

    base = base.join_nested(nested, "nested")

    assert list(base.all_columns.keys()) == ["base", "nested"]
    assert list(base.all_columns["nested"]) == list(nested.columns)


def test_nested_columns():
    """Test that nested_columns correctly retrieves the nested base columns"""

    base = NestedFrame(data={"a": [1, 2, 3], "b": [2, 4, 6]}, index=[0, 1, 2])

    nested = pd.DataFrame(
        data={"c": [0, 2, 4, 1, 4, 3, 1, 4, 1], "d": [5, 4, 7, 5, 3, 1, 9, 3, 4]},
        index=[0, 0, 0, 1, 1, 1, 2, 2, 2],
    )

    base = base.join_nested(nested, "nested")

    assert base.nested_columns == ["nested"]


def test_is_known_hierarchical_column():
    """Test that hierarchical column labels can be identified"""

    base = NestedFrame(data={"a": [1, 2, 3], "b": [2, 4, 6]}, index=[0, 1, 2])

    nested = pd.DataFrame(
        data={"c": [0, 2, 4, 1, 4, 3, 1, 4, 1], "d": [5, 4, 7, 5, 3, 1, 9, 3, 4]},
        index=[0, 0, 0, 1, 1, 1, 2, 2, 2],
    )

    base = base.join_nested(nested, "nested")

    assert base._is_known_hierarchical_column("nested.c")
    assert not base._is_known_hierarchical_column("nested.b")
    assert not base._is_known_hierarchical_column("base.a")


def test_is_known_column():
    """
    Test that known (non-hierarchical) columns can be identified.  The key
    point to test is that columns which might look like they are nested,
    but which are already known to not be, are correctly identified.
    """
    base = NestedFrame(data={"R. A.": [1, 2, 3], "nested.b": [2, 4, 6]}, index=[0, 1, 2])
    nested = pd.DataFrame(
        data={"c": [0, 2, 4, 1, 4, 3, 1, 4, 1], "d": [5, 4, 7, 5, 3, 1, 9, 3, 4]},
        index=[0, 0, 0, 1, 1, 1, 2, 2, 2],
    )

    base = base.join_nested(nested, "nested")

    assert base._is_known_column("R. A.")
    assert base._is_known_column("`R. A.`")
    assert base._is_known_column("nested.b")

    # In this context, the "." delimiter matters a lot, so the following, which would be
    # acceptable in an .eval() context, is not acceptable here.
    assert not base._is_known_column("nested . b")
    assert not base._is_known_column("nested. c")
    assert not base._is_known_column("nested  .d")

    # But hierarchical ones should also work
    assert base._is_known_column("nested.c")
    assert base._is_known_column("nested.d")


def test_series_methods_on_nest_in_query_eval():
    """Test that a nest can also be treated as a Series.
    .isna() and .notna() should be available and work, for example.
    """

    base = NestedFrame(data={"a": [1, 2, 3], "b": [2, 4, 6]}, index=[0, 1, 2])

    nested = pd.DataFrame(
        data={"c": [0, 2, 4, 1, 4, 3, 1, 4, 1], "d": [5, 4, 7, 5, 3, 1, 9, 3, 4]},
        index=[0, 0, 0, 1, 1, 1, 2, 2, 2],
    )

    base = base.join_nested(nested, "nested")

    # Prepare to test isna, notna
    base.loc[1, "nested"] = None

    assert (base["nested"].isna() == base.eval("nested.isna()")).all()
    assert (base["nested"].notna() == base.eval("nested.notna()")).all()

    assert len(base[base["nested"].isna()]) == 1
    assert len(base.query("nested.isna()")) == 1


def test_get_nested_column():
    """Test that __getitem__ can retrieve a nested column"""

    base = NestedFrame(data={"a": [1, 2, 3], "b": [2, 4, 6]}, index=[0, 1, 2])

    nested = pd.DataFrame(
        data={"c": [0, 2, 4, 1, 4, 3, 1, 4, 1], "d": [5, 4, 7, 5, 3, 1, 9, 3, 4]},
        index=[0, 0, 0, 1, 1, 1, 2, 2, 2],
    )

    base = base.join_nested(nested, "nested")

    base_c = base["nested.c"]

    # check basic properties
    assert isinstance(base_c, pd.Series)
    assert np.array_equal(np.array([0, 2, 4, 1, 4, 3, 1, 4, 1]), base_c.values.to_numpy())


def test_get_nested_columns():
    """Test that __getitem__ can retrieve a list including nested columns"""
    base = NestedFrame(data={"a": [1, 2, 3], "b": [2, 4, 6]}, index=[0, 1, 2])

    nested = pd.DataFrame(
        data={"c": [0, 2, 4, 1, 4, 3, 1, 4, 1], "d": [5, 4, 7, 5, 3, 1, 9, 3, 4]},
        index=[0, 0, 0, 1, 1, 1, 2, 2, 2],
    )

    base = base.join_nested(nested, "nested")

    df = base[["a", "b", "nested.c"]]
    assert np.all(df.columns == ["a", "b", "nested"])
    assert list(df.dtypes["nested"].column_dtypes.keys()) == ["c"]
    assert np.all(df["nested"].iloc[0].columns == ["c"])

    df = base[["a", "b", "nested.c", "nested.d"]]
    assert np.all(df.columns == ["a", "b", "nested"])
    assert list(df.dtypes["nested"].column_dtypes.keys()) == ["c", "d"]
    assert np.all(df["nested"].iloc[0].columns == ["c", "d"])

    df = base[["a", "b", "nested.d", "nested.c"]]
    assert np.all(df.columns == ["a", "b", "nested"])
    assert list(df.dtypes["nested"].column_dtypes.keys()) == ["d", "c"]
    assert np.all(df["nested"].iloc[0].columns == ["d", "c"])

    df = base[["nested.c"]]
    assert np.all(df.columns == ["nested"])
    assert list(df.dtypes["nested"].column_dtypes.keys()) == ["c"]
    assert np.all(df["nested"].iloc[0].columns == ["c"])

    df = base[["a", "b"]]
    assert np.all(df.columns == ["a", "b"])

    df = base[["a", "b", "nested"]]
    assert np.all(df.columns == ["a", "b", "nested"])
    assert list(df.dtypes["nested"].column_dtypes.keys()) == ["c", "d"]
    assert np.all(df["nested"].iloc[0].columns == ["c", "d"])


def test_get_nested_columns_errors():
    """Test that __getitem__ errors with missing columns"""
    base = NestedFrame(data={"a": [1, 2, 3], "b": [2, 4, 6]}, index=[0, 1, 2])

    nested = pd.DataFrame(
        data={"c": [0, 2, 4, 1, 4, 3, 1, 4, 1], "d": [5, 4, 7, 5, 3, 1, 9, 3, 4]},
        index=[0, 0, 0, 1, 1, 1, 2, 2, 2],
    )

    base = base.join_nested(nested, "nested")

    # Escaping the list of columns for a strict check
    with pytest.raises(KeyError, match=re.escape("['c']")):
        _ = base[["a", "c"]]
    with pytest.raises(KeyError, match=re.escape("['nested.g']")):
        _ = base[["a", "nested.c", "nested.g"]]
    with pytest.raises(KeyError, match=re.escape("['wrong.b']")):
        _ = base[["a", "nested.c", "wrong.b"]]
    with pytest.raises(KeyError, match=re.escape("['c', 'wrong.b']")):
        _ = base[["c", "nested.c", "wrong.b"]]


def test_getitem_empty_bool_array():
    """Test that __getitem__ works as expected with an empty boolean array"""
    base = NestedFrame(data={"a": [1, 2, 3], "b": [2, 4, 6]}, index=[0, 1, 2])

    nested = pd.DataFrame(
        data={"c": [0, 2, 4, 1, 4, 3, 1, 4, 1], "d": [5, 4, 7, 5, 3, 1, 9, 3, 4]},
        index=[0, 0, 0, 1, 1, 1, 2, 2, 2],
    )

    base = base.join_nested(nested, "nested")

    bool_index = np.array([], dtype=bool)

    with pytest.raises(ValueError, match="Item wrong length"):
        _ = base[bool_index]

    df = base.iloc[:0][bool_index]
    assert len(df) == 0
    assert np.all(df.columns == base.columns)
    assert df.dtypes.equals(base.dtypes)


def test_set_or_replace_nested_col():
    """Test that __setitem__ can set or replace a column in an existing nested structure"""

    base = NestedFrame(data={"a": [1, 2, 3], "b": [2, 4, 6]}, index=[0, 1, 2])
    c = [0, 2, 4, 1, 4, 3, 1, 4, 1]
    nested = pd.DataFrame(
        data={"c": c, "d": [5, 4, 7, 5, 3, 1, 9, 3, 4]},
        index=[0, 0, 0, 1, 1, 1, 2, 2, 2],
    )

    base = base.join_nested(nested, "nested")

    # test direct replacement
    base["nested.c"] = base["nested.c"] + 1
    assert np.array_equal(np.array(c) + 1, base["nested.c"].values.to_numpy())

    # test += syntax
    base["nested.c"] += 1
    assert np.array_equal(
        np.array(c) + 2,  # 2 now, chained from above
        base["nested.c"].values.to_numpy(),
    )

    # test new column assignment
    base["nested.e"] = base["nested.d"] * 2

    assert "e" in base.nested.nest.columns
    assert np.array_equal(base["nested.d"].values.to_numpy() * 2, base["nested.e"].values.to_numpy())

    # test assignment a new column with list-repeated values
    base["nested.a"] = base["a"]

    assert "a" in base.nested.nest.columns
    assert np.array_equal(np.unique(base["a"].to_numpy()), np.unique(base["nested.a"].to_numpy()))

    # rest replacement with a list-repeated column
    base["nested.c"] = base["a"] + base["b"] - 99

    assert np.array_equal(base["a"] + base["b"] - 99, np.unique(base["nested.c"].to_numpy()))


def test_set_new_nested_col():
    """Test that __setitem__ can create a new nested structure"""
    base = NestedFrame(data={"a": [1, 2, 3], "b": [2, 4, 6]}, index=[0, 1, 2])
    c = [0, 2, 4, 1, 4, 3, 1, 4, 1]
    nested = pd.DataFrame(
        data={"c": c, "d": [5, 4, 7, 5, 3, 1, 9, 3, 4]},
        index=[0, 0, 0, 1, 1, 1, 2, 2, 2],
    )
    base = base.join_nested(nested, "nested")

    # assign column cd in new_nested from c+d in nested
    base["new_nested.cd"] = base["nested.c"] + base["nested.d"]

    assert "new_nested" in base.nested_columns
    assert "cd" in base["new_nested"].nest.columns

    assert np.array_equal(
        base["new_nested.cd"].values.to_numpy(),
        base["nested.c"].values.to_numpy() + base["nested.d"].values.to_numpy(),
    )


def test_set_item_combine_nested():
    """Test that operations like nf['new'] = nf[['c', 'd']] work as expected"""
    list_nf = NestedFrame(
        {
            "a": ["cat", "dog", "bird"],
            "b": [1, 2, 3],
            "c": [[1, 2, 3], [4, 5, 6], [7, 8, 9]],
            "d": [[10, 20, 30], [40, 50, 60], [70, 80, 90]],
        }
    )

    list_nf = list_nf.nest_lists(["c"], "c")
    list_nf = list_nf.nest_lists(["d"], "d")

    list_nf["nested"] = list_nf[["c", "d"]]

    assert "nested" in list_nf.columns
    assert list_nf.nested.nest.columns == ["c", "d"]
    assert len(list_nf.nested.explode()) == 9


def test_set_list_struct_col():
    """Test that __setitem__ would cast list-struct columns to nested."""
    nf = generate_data(10, 3)
    nf["a"] = nf["a"].astype(pd.ArrowDtype(pa.float64()))
    nf["b"] = nf["b"].astype(pd.ArrowDtype(pa.float64()))

    list_struct_array = pa.array(nf.nested)
    list_struct_series = pd.Series(list_struct_array, dtype=pd.ArrowDtype(list_struct_array.type))

    nf["nested2"] = list_struct_series
    assert_frame_equal(nf.nested.explode(), nf.nested2.explode())

    nf = nf.assign(nested3=list_struct_series)
    assert_frame_equal(nf.nested.explode(), nf.nested3.explode())


def test_get_dot_names():
    """Test the ability to still work with column names with '.' characters outside of nesting"""
    nf = NestedFrame.from_flat(
        NestedFrame({"a": [1, 2, 3, 4], ".b.": [1, 1, 3, 3], "R.A.": [3, None, 6, 5]}, index=[1, 1, 2, 2]),
        base_columns=[".b."],
    )

    assert len(nf[".b."]) == 2
    assert len(nf["nested.R.A."]) == 4


def test_nesting_limit():
    """Test the ability to prevent nesting beyond a depth of 1."""
    nf = NestedFrame.from_flat(
        NestedFrame({"a": [1, 2, 3, 4], ".b.": [1, 1, 3, 3], "R.A.": [3, None, 6, 5]}, index=[1, 1, 2, 2]),
        base_columns=[".b."],
    )
    with pytest.raises(ValueError):
        # The error gets triggered for the attempt to create new nested columns; if the column has
        # already been created, it should be fine.
        nf["nested.c.d.e"] = nf[".b."]
    nf["nested.c"] = nf["nested.R.A."]
    # Test that the above works with backticks, too, even in cases where they are not strictly necessary.
    nf["`nested.d`"] = nf["`.b.`"]


def test_join_nested_with_flat_df():
    """Test that join_nested correctly adds a nested column to the base df"""

    base = NestedFrame(data={"a": [1, 2, 3], "b": [2, 4, 6]}, index=[0, 1, 2])

    nested = pd.DataFrame(
        data={"c": [0, 2, 4, 1, 4, 3, 1, 4, 1], "d": [5, 4, 7, 5, 3, 1, 9, 3, 4]},
        index=[0, 0, 0, 1, 1, 1, 2, 2, 2],
    )

    base = base.join_nested(nested, "nested")

    assert "nested" in base.columns
    # to_flat() gives pd.ArrowDtype, so we skip dtype check here
    assert_frame_equal(base.nested.explode(), nested, check_dtype=False)


def test_join_nested_with_flat_df_and_mismatched_index():
    """Test join_nested when index values of base are missing matches in nested"""

    base = NestedFrame(data={"a": [1, 2, 3], "b": [2, 4, 6], "new_index": [0, 1, 3]}, index=[0, 1, 2])

    nested = pd.DataFrame(
        data={
            "c": [0, 2, 4, 1, 4, 3, 1, 4, 1],
            "d": [5, 4, 7, 5, 3, 1, 9, 3, 4],
            # A column we can have as an alternative joining index with 'on'
            "new_index": [1, 1, 1, 1, 2, 2, 5, 5, 5],
        },
        # no data for base index value of "2" and introduces new index value "4"
        index=[0, 0, 0, 1, 1, 1, 1, 4, 4],
    )

    # Add the nested frame in a "left" fashion, where the index of the "left"
    # frame (our base layer) is preserved
    left_res = base.join_nested(nested, "nested", how="left")
    assert "nested" in left_res.columns
    # Check that the index of the base layer is being used
    assert (left_res.index == base.index).all()
    for idx in left_res.index:
        # Check that the nested column is aligned correctly to the base layer
        if idx in nested.index:
            assert left_res.loc[idx]["nested"] is not None
        else:  # idx only in base.index
            assert left_res.loc[idx]["nested"] is pd.NA

    # Test that the default behavior is the same as how="left" by comparing the pandas dataframes
    default_res = base.join_nested(nested, "nested")
    assert_frame_equal(left_res, default_res)

    # Test still adding the nested frame in a "left" fashion but on the "new_index" column
    left_res_on = base.join_nested(nested, "nested", how="left", on="new_index")
    assert "nested" in left_res_on.columns
    # Check that the index of the base layer is still being used
    assert (left_res_on.index == base.index).all()
    # Assert that the new_index column we joined on was dropped from the nested layer
    # but is present in the base layer
    assert "new_index" in left_res_on.columns
    assert "new_index" not in left_res_on["nested"].explode().columns

    # For each index in the columns we joined on, check that values are aligned correctly
    for i in range(len(left_res_on.new_index)):
        # The actual "index" value we "joined" on.
        join_idx = left_res_on.new_index.iloc[i]
        # Check that the nested column is aligned correctly to the base layer
        if join_idx in nested["new_index"].values:
            assert left_res_on.iloc[i]["nested"] is not None
            # Check that it is present in new the index we constructed for the nested layer
            assert join_idx in left_res_on["nested"].explode().index
        else:
            # Use an iloc
            assert left_res_on.iloc[i]["nested"] is pd.NA
            assert join_idx not in left_res_on["nested"].explode().index

    # Single-element list is equivalent to passing the column name as a string
    left_res_on_list = base.join_nested(nested, "nested", how="left", on=["new_index"])
    assert_frame_equal(left_res_on_list, left_res_on)

    # Test adding the nested frame in a "right" fashion, where the index of the "right"
    # frame (our nested layer) is preserved
    right_res = base.join_nested(nested, "nested", how="right")
    assert "nested" in right_res.columns
    # Check that the index of the nested layer is being used. Note that separate
    # from a traditional join this will not be the same as our nested layer index
    # and is just dropping values from the base layer that don't have a match in
    # the nested layer.
    assert (right_res.index == nested.index.unique()).all()
    # For each index check that the base layer is aligned correctly to the nested layer
    for idx in right_res.index:
        # Check that the nested column is aligned correctly to the base layer. Here
        # it should never be None
        assert right_res.loc[idx]["nested"] is not None
        # Check the values for each column in our "base" layer
        for col in base.columns:
            assert col in right_res.columns
            if idx not in base.index:
                # We expect a NaN value in the base layer due to the "right" join
                assert pd.isna(right_res.loc[idx][col])
            else:
                assert not pd.isna(right_res.loc[idx][col])

    # Test still adding the nested frame in a "right" fashion but on the "new_index" column
    right_res_on = base.join_nested(nested, "nested", how="right", on="new_index")
    assert "nested" in right_res_on.columns
    # Check that rows were dropped if the base layer's "new_index" value is not present
    # in the "right" nested layer
    assert (right_res_on.new_index.values == np.unique(nested.new_index.values)).all()

    # Check that the new_index column we joined on was dropped from the nested layer
    assert "new_index" not in right_res_on["nested"].explode().columns
    # Check that the flattend nested layer has the same index as the original column we joined on
    all(right_res_on.nested.explode().index.values == nested.new_index.values)

    # For each index check that the base layer is aligned correctly to the nested layer
    for i in range(len(right_res_on)):
        # The actual "index" value we "joined" on. Since it was a right join, guaranteed to
        # be in the "new_index" column of the orignal frame we wanted to nest
        join_idx = right_res_on.new_index.iloc[i]
        assert join_idx in nested["new_index"].values

        # Check the values for each column in our "base" layer
        for col in base.columns:
            if col != "new_index":
                assert col in right_res_on.columns
                if join_idx not in base.new_index.values:
                    # We expect a NaN value in the base layer due to the "right" join
                    assert pd.isna(right_res_on.iloc[i][col])
                else:
                    assert not pd.isna(right_res_on.iloc[i][col])

    # Test the "outer" behavior
    outer_res = base.join_nested(nested, "nested", how="outer")
    assert "nested" in outer_res.columns
    # We expect the new index to be the union of the base and nested indices
    assert set(outer_res.index) == set(base.index).union(set(nested.index))
    for idx in outer_res.index:
        # Check that the nested column is aligned correctly to the base layer
        if idx in nested.index:
            assert outer_res.loc[idx]["nested"] is not None
        else:  # idx only in base.index
            assert outer_res.loc[idx]["nested"] is pd.NA
        # Check the values for each column in our "base" layer
        for col in base.columns:
            assert col in outer_res.columns
            if idx not in base.index:
                # We expect a NaN value in the base layer due to the "outer" join
                assert pd.isna(outer_res.loc[idx][col])
            else:
                assert not pd.isna(outer_res.loc[idx][col])

    # Test still adding the nested frame in an "outer" fashion but with on the "new_index" column
    outer_res_on = base.join_nested(nested, "nested", how="outer", on="new_index")
    assert "nested" in outer_res_on.columns
    # We expect the result's new_index column to be the set union of the values of that column
    # in the base and nested frames
    assert set(outer_res_on.new_index) == set(base.new_index).union(set(nested.new_index))

    # Check that the new_index column we joined on was dropped from the nested layer
    assert "new_index" not in outer_res_on["nested"].explode().columns
    # Check that the flattend nested layer has the same index as the original column we joined on
    # Note that it does not have index values only present in the base layer since those empty rows
    # are dropped when we flatten the nested frame.
    all(outer_res_on.nested.explode().index.values == nested.new_index.values)

    for i in range(len(outer_res_on)):
        # The actual "index" value we "joined" on.
        join_idx = outer_res_on.new_index.iloc[i]
        # Check that the nested column is aligned correctly to the base layer
        if join_idx not in nested["new_index"].values:
            assert outer_res_on.iloc[i]["nested"] is pd.NA
        else:
            assert outer_res_on.iloc[i]["nested"] is not None
        # Check the values for each column in our "base" layer
        for col in base.columns:
            if col != "new_index":
                assert col in outer_res_on.columns
                if join_idx in base.new_index.values:
                    # We expect a NaN value in the base layer due to the "outer" join
                    assert not pd.isna(outer_res_on.iloc[i][col])
                else:
                    assert pd.isna(outer_res_on.iloc[i][col])

    # Test the "inner" behavior
    inner_res = base.join_nested(nested, "nested", how="inner")
    assert "nested" in inner_res.columns
    # We expect the new index to be the set intersection of the base and nested indices
    assert set(inner_res.index) == set(base.index).intersection(set(nested.index))
    for idx in inner_res.index:
        # None of our nested values should be None
        assert inner_res.loc[idx]["nested"] is not None
        # Check the values for each column in our "base" layer
        for col in base.columns:
            assert col in inner_res.columns
            assert not pd.isna(inner_res.loc[idx][col])

    # Test still adding the nested frame in a "inner" fashion but on the "new_index" column
    inner_res_on = base.join_nested(nested, "nested", how="inner", on="new_index")
    assert "nested" in inner_res_on.columns
    # We expect the new index to be the set intersection of the base and nested column we used
    # for the 'on' argument
    assert set(inner_res_on.new_index) == set(base.new_index).intersection(set(nested.new_index))
    # Check that the new_index column we joined on was dropped from the nested layer
    assert "new_index" not in right_res_on["nested"].explode().columns

    # Since we have confirmed that the "nex_index" column was the intersection that we expected
    # we know that none of the joined values should be none
    assert not inner_res_on.isnull().values.any()


def test_join_nested_with_multi_column_on():
    """Test that join_nested can use a list of columns as a join key"""

    base = NestedFrame(data={"a": [1, 1, 2, 2, 3, 3], "b": [4, 5, 4, 5, 4, 5], "d": [1, 2, 3, 4, 5, 6]})

    nested = pd.DataFrame(
        data={
            "a": [1, 1, 2, 2, 3, 3, 3],
            "b": [4, 4, 4, 5, 5, 5, 6],
            "c": [1, 2, 3, 4, 5, 6, 7],
        }
    )

    # left (default): all base rows kept
    left = base.join_nested(nested, "lc", on=["a", "b"])
    assert len(left) == 6
    # the original index is preserved
    assert list(left.index) == list(base.index)
    # the "on" columns are removed from the nested structure
    assert "a" in left.columns
    assert "b" in left.columns
    assert "a" not in left["lc"].nest.columns
    assert "b" not in left["lc"].nest.columns
    # the data was joined correctly for each (a,b) pair
    assert list(left.iloc[0]["lc"]["c"]) == [1, 2]  # matches for (1,4)
    assert left.iloc[1]["lc"] is pd.NA  # no matches for (1,5)
    assert list(left.iloc[2]["lc"]["c"]) == [3]  # matches for (2,4)
    assert list(left.iloc[3]["lc"]["c"]) == [4]  # matches for (2,5)
    assert left.iloc[4]["lc"] is pd.NA  # no matches for (3,4)
    assert list(left.iloc[5]["lc"]["c"]) == [5, 6]  # matches for (3,5)

    # inner: similar to left, but has only base rows with a nested match
    inner = base.join_nested(nested, "lc", on=["a", "b"], how="inner")
    assert list(inner.index) == [0, 2, 3, 5]
    pd.testing.assert_frame_equal(left[~left["lc"].isna()], inner)

    # right: all nested rows are kept
    right = base.join_nested(nested, "lc", on=["a", "b"], how="right")
    assert len(right) == 5
    # (a,b) pair (3,6) is in nested but in not base
    unmatched = right[(right["a"] == 3) & (right["b"] == 6)]
    assert len(unmatched) == 1
    assert list(unmatched.iloc[0]["lc"]["c"]) == [7]
    # unmatched base rows get NaN base cols
    assert pd.isna(unmatched.iloc[0]["d"])

    # outer: union of both
    outer = base.join_nested(nested, "lc", on=["a", "b"], how="outer")
    assert len(outer) == 7
    # unmatched base rows get None nested
    unmatched_base = outer[(outer["a"] == 1) & (outer["b"] == 5)]
    assert unmatched_base.iloc[0]["lc"] is pd.NA
    unmatched_base2 = outer[(outer["a"] == 3) & (outer["b"] == 4)]
    assert unmatched_base2.iloc[0]["lc"] is pd.NA
    # unmatched nested rows get NaN base cols
    unmatched_nested = outer[(outer["a"] == 3) & (outer["b"] == 6)]
    assert pd.isna(unmatched_nested.iloc[0]["d"])


def test_join_nested_with_series():
    """Test that join_nested correctly adds a nested column to the base df"""

    base = NestedFrame(data={"a": [1, 2, 3], "b": [2, 4, 6]}, index=[0, 1, 2])

    nested = pd.Series(
        data=[pd.DataFrame({"c": [0, 1]}), pd.DataFrame({"c": [1, 2]}), pd.DataFrame({"c": [2, 3]})],
        index=[0, 1, 2],
        name="c",
    )

    base = base.join_nested(nested, "nested")

    assert "nested" in base.columns
    for i in range(3):
        assert_frame_equal(base.iloc[i]["nested"], nested[i])


def test_join_nested_with_series_and_mismatched_index():
    """Test join_nested when index values of base are missing matches in nested"""
    base = NestedFrame(data={"a": [1, 2, 3], "b": [2, 4, 6]}, index=[0, 1, 2])

    nested = pd.Series(
        data=[pd.DataFrame({"c": [0, 1]}), pd.DataFrame({"c": [2, 3]})],
        index=[0, 2],  # no data for index value of "1"
        name="c",
    )

    base = base.join_nested(nested, "nested")

    assert "nested" in base.columns
    assert pd.isna(base.loc[1]["nested"])


def test_join_nested_for_empty_df():
    """Test that .join_nested() works for empty frame and empty input"""
    base = NestedFrame(data={"a": [], "b": []}, index=[])
    nested = pd.DataFrame(data={"c": []}, index=[])
    new_base = base.join_nested(nested, "nested")

    # Check original frame is unchanged
    assert_frame_equal(base, NestedFrame(data={"a": [], "b": []}, index=[]))

    assert "nested" in new_base.columns
    assert_frame_equal(new_base.nested.explode(), nested.astype(pd.ArrowDtype(pa.float64())))


@pytest.mark.parametrize("pandas", [False, True])
@pytest.mark.parametrize("on", [None, "a", "c"])
def test_from_flat(on, pandas):
    """Test the NestedFrame.from_flat functionality"""

    if pandas:
        nf = pd.DataFrame(
            {"a": [1, 1, 1, 2, 2], "b": [2, 2, 2, 4, 4], "c": [1, 2, 3, 4, 5], "d": [2, 4, 6, 8, 10]},
            index=[0, 0, 0, 1, 1],
        )
    else:
        nf = NestedFrame(
            {"a": [1, 1, 1, 2, 2], "b": [2, 2, 2, 4, 4], "c": [1, 2, 3, 4, 5], "d": [2, 4, 6, 8, 10]},
            index=[0, 0, 0, 1, 1],
        )

    out_nf = NestedFrame.from_flat(nf, base_columns=["a", "b"], on=on, name="new_nested")

    if on is None:
        assert list(out_nf.columns) == ["a", "b", "new_nested"]
        assert list(out_nf.new_nested.nest.columns) == ["c", "d"]
        assert len(out_nf) == 2
    elif on == "a":
        assert list(out_nf.columns) == ["b", "new_nested"]
        assert list(out_nf.new_nested.nest.columns) == ["c", "d"]
        assert len(out_nf) == 2
    elif on == "c":  # not what a user likely wants, but should still work
        assert list(out_nf.columns) == ["a", "b", "new_nested"]
        assert list(out_nf.new_nested.nest.columns) == ["d"]
        assert len(out_nf) == 5


def test_recover_from_flat():
    """test that going to_flat and then from_flat recovers the same df"""
    nf = generate_data(5, 10, seed=1)

    flat = nf["nested"].explode()

    nf2 = NestedFrame.from_flat(nf[["a", "b"]].join(flat), base_columns=["a", "b"], name="nested")

    assert nf2.equals(nf)


def test_from_flat_omitting_columns():
    """test that from_flat successfully produces subsets"""
    flat = NestedFrame(
        {"a": [1, 1, 1, 2, 2], "b": [2, 2, 2, 4, 4], "c": [1, 2, 3, 4, 5], "d": [2, 4, 6, 8, 10]},
        index=[0, 0, 0, 1, 1],
    )

    # omit a base column
    nf = NestedFrame.from_flat(flat, base_columns=["b"], nested_columns=["c", "d"])
    assert list(nf.columns) == ["b", "nested"]
    assert list(nf.nested.nest.columns) == ["c", "d"]

    # omit a nested column
    nf = NestedFrame.from_flat(flat, base_columns=["a", "b"], nested_columns=["c"])
    assert list(nf.columns) == ["a", "b", "nested"]
    assert list(nf.nested.nest.columns) == ["c"]


def test_from_lists():
    """Test NestedFrame.from_lists behavior"""
    # Test a dataframe with no rows
    empty_nf = NestedFrame({"c": [], "d": [], "e": []}, index=[], columns=["c", "d", "e"])
    res = NestedFrame.from_lists(empty_nf, base_columns=["c", "d"], list_columns=["e"])
    assert list(res.columns) == ["c", "d", "nested"]
    assert list(res.nested_columns) == ["nested"]
    assert res.shape == (0, 3)

    # Test a dataframe with no rows and no base columns
    res = NestedFrame.from_lists(empty_nf[["e"]], name="nested")
    assert isinstance(res, NestedFrame)
    assert list(res.columns) == ["nested"]
    assert list(res.nested_columns) == ["nested"]
    assert res.shape == (0, 1)

    # An empty dataframe whose list columns carry a pyarrow list dtype should produce the
    # same nested dtype as an equivalent non-empty dataframe (regression test for a bug where
    # the empty case left the columns double-nested, e.g. `e: list<double>` instead of `e: double`).
    empty_typed_nf = NestedFrame(
        {
            "c": pd.array([], dtype=pd.ArrowDtype(pa.int64())),
            "d": pd.array([], dtype=pd.ArrowDtype(pa.int64())),
            "e": pd.array([], dtype=pd.ArrowDtype(pa.list_(pa.float64()))),
        }
    )
    nonempty_typed_nf = NestedFrame(
        {
            "c": pd.array([1], dtype=pd.ArrowDtype(pa.int64())),
            "d": pd.array([2], dtype=pd.ArrowDtype(pa.int64())),
            "e": pd.array([[1.0, 2.0]], dtype=pd.ArrowDtype(pa.list_(pa.float64()))),
        }
    )
    empty_res = NestedFrame.from_lists(empty_typed_nf, base_columns=["c", "d"], list_columns=["e"])
    nonempty_res = NestedFrame.from_lists(nonempty_typed_nf, base_columns=["c", "d"], list_columns=["e"])
    assert empty_res.dtypes["nested"] == nonempty_res.dtypes["nested"]

    nf = NestedFrame(
        {"c": [1, 2, 3], "d": [2, 4, 6], "e": [[1, 2, 3], [4, 5, 6], [7, 8, 9]]}, index=[0, 1, 2]
    )

    # Test a few combinations
    res = NestedFrame.from_lists(nf, base_columns=["c", "d"], name="nested_e")
    assert list(res.columns) == ["c", "d", "nested_e"]
    assert list(res.nested_columns) == ["nested_e"]

    res = NestedFrame.from_lists(nf, base_columns=["c", "d"], list_columns=["e"])
    assert list(res.columns) == ["c", "d", "nested"]
    assert list(res.nested_columns) == ["nested"]

    res = NestedFrame.from_lists(nf, list_columns=["e"])
    assert list(res.columns) == ["c", "d", "nested"]
    assert list(res.nested_columns) == ["nested"]

    # Test a using a non-iterable base column as a list column
    with pytest.raises(ValueError):
        res = NestedFrame.from_lists(nf, base_columns=["d"], list_columns=["e", "c"])

    # Check for the no list columns error
    with pytest.raises(ValueError):
        res = NestedFrame.from_lists(nf, base_columns=["c", "d", "e"])

    # Multiple list columns (of uneven length)
    nf2 = NestedFrame(
        {
            "c": [1, 2, 3],
            "d": [2, 4, 6],
            "e": [[1, 2, 3], [4, 5, 6, 7], [8, 9]],
            "f": [[10, 20, 30], [40, 50, 60, 70], [80, 90]],
        },
        index=[0, 1, 2],
    )

    res = NestedFrame.from_lists(nf2, list_columns=["e", "f"])
    assert list(res.columns) == ["c", "d", "nested"]
    assert list(res.nested_columns) == ["nested"]
    assert list(res.nested.nest.columns) == ["e", "f"]

    # Check for subsetting
    res = NestedFrame.from_lists(nf, base_columns=["c"], list_columns=["e"])
    assert list(res.columns) == ["c", "nested"]
    assert list(res.nested_columns) == ["nested"]

    res = NestedFrame.from_lists(nf, base_columns=[], list_columns=["e"])
    assert list(res.columns) == ["nested"]
    assert list(res.nested_columns) == ["nested"]

    res = NestedFrame.from_lists(nf[["e"]], base_columns=None, list_columns=None)
    assert list(res.columns) == ["nested"]
    assert list(res.nested_columns) == ["nested"]


def test_query():
    """Test that NestedFrame.query handles nested queries correctly"""

    base = NestedFrame(data={"a": [1, 2, 2, 3], "b": [2, 3, 4, 6]}, index=[0, 1, 1, 2])

    nested = pd.DataFrame(
        data={"c": [0, 2, 4, 1, 4, 3, 1, 4, 1], "d": [5, 4, 7, 5, 3, 1, 9, 3, 4]},
        index=[0, 0, 0, 1, 1, 1, 2, 2, 2],
    )

    # Test vanilla queries
    base = base.join_nested(nested, "nested")
    assert len(base.query("a > 2")) == 1

    # Check for the multi-layer error
    with pytest.raises(ValueError):
        base.query("a > 2 & nested.c > 1")
    # Create another nest in order to further test the multi-layer error
    base_2 = base.eval("nest2.c = nested.c + 1")
    assert len(base_2.nested_columns) == 2
    with pytest.raises(ValueError):
        base_2.query("nested.c > 1 & nest2.c > 2")

    # Test nested queries
    nest_queried = base.query("nested.c > 1")
    assert len(nest_queried.nested.explode()) == 7

    nest_queried = base.query("(nested.c > 1) and (nested.d>2)")
    assert len(nest_queried.nested.explode()) == 5

    # Check edge conditions
    with pytest.raises(ValueError):
        # Expression must be a string
        base.query(3 + 4)

    # Verify that inplace queries will change the shape of the instance.
    base.query("(a % 2) == 1", inplace=True)
    assert base.shape == (2, 3)
    # A chunk of the nested rows will be gone, too.
    assert base["nested.c"].shape == (6,)
    assert base["nested.d"].shape == (6,)

    # Now query into the nest, throwing away most rows.  First, check that
    # without inplace=True, the original is not affected.
    assert base.query("nested.c + nested.d > 9")["nested.c"].shape == (2,)
    assert base.query("nested.c + nested.d > 9")["nested.d"].shape == (2,)
    # and verify the original:
    assert base["nested.c"].shape == (6,)
    assert base["nested.d"].shape == (6,)

    # Then, with inplace=True, 'base' should be changed in-place.
    base.query("nested.c + nested.d > 9", inplace=True)
    assert base["nested.c"].shape == (2,)
    assert base["nested.d"].shape == (2,)


def test_query_on_non_identifier_columns():
    """
    Column names very often follow the same rules as Python identifiers, but
    they are not required to.  Test that query() can handle such names.
    """
    # Taken from GH#174
    nf = NestedFrame(data={"dog": [1, 2, 3], "good dog": [2, 4, 6]}, index=[0, 1, 2])
    nested = pd.DataFrame(
        data={"a": [0, 2, 4, 1, 4, 3, 1, 4, 1], "b": [5, 4, 7, 5, 3, 1, 9, 3, 4]},
        index=[0, 0, 0, 1, 1, 1, 2, 2, 2],
    )
    nf = nf.join_nested(nested, "bad dog")
    nf2 = nf.query("`good dog` > 3")
    assert nf.shape == (3, 3)
    assert nf2.shape == (2, 3)
    nf3 = nf.query("`bad dog`.a > 2")
    assert nf3["bad dog"].nest["a"].size == 4

    # And also for columns within the nested columns.
    # Taken from GH#176
    nf = NestedFrame(data={"dog": [1, 2, 3], "good dog": [2, 4, 6]}, index=[0, 1, 2])
    nested = pd.DataFrame(
        data={"n/a": [0, 2, 4, 1, 4, 3, 1, 4, 1], "n/b": [5, 4, 7, 5, 3, 1, 9, 3, 4]},
        index=[0, 0, 0, 1, 1, 1, 2, 2, 2],
    )
    nf = nf.join_nested(nested, "bad dog")
    nf4 = nf.query("`bad dog`.`n/a` > 2")
    assert nf4["bad dog"].nest["n/a"].size == 4


def test_dropna():
    """Test that dropna works on all layers"""

    base = NestedFrame(data={"a": [1, 2, 3], "b": [2, np.nan, 6]}, index=[0, 1, 2])

    nested = pd.DataFrame(
        data={"c": [0, 2, 4, 1, np.nan, 3, 1, 4, 1], "d": [5, 4, 7, 5, 3, 1, 9, 3, 4]},
        index=[0, 0, 0, 1, 1, 1, 2, 2, 2],
    )

    base = base.join_nested(nested, "nested")

    # Test basic functionality
    dn_base = base.dropna(subset=["b"])
    assert len(dn_base) == 2
    assert len(dn_base["nested"].explode() == 6)

    # Test on_nested kwarg
    dn_on_nested = base.dropna(on_nested="nested")
    assert len(dn_on_nested) == 3
    assert len(dn_on_nested["nested"].explode() == 8)

    # Test hierarchical column subset
    dn_hierarchical = base.dropna(subset="nested.c")
    assert len(dn_hierarchical) == 3
    assert len(dn_hierarchical["nested"].explode() == 8)

    # Test hierarchical column subset and on_nested
    dn_hierarchical = base.dropna(on_nested="nested", subset="nested.c")
    assert len(dn_hierarchical) == 3
    assert len(dn_hierarchical["nested"].explode() == 8)


def test_dropna_layer_as_base_column():
    """Test that a nested column still works as a top level column for dropna"""
    nf = generate_data(10, 100, seed=1).query("nested.t>19.75")
    nf = nf.dropna(subset=["nested"])

    # make sure rows have been dropped as expected
    assert len(nf) == 6


def test_dropna_inplace_base():
    """Test in-place behavior of dropna"""

    base = NestedFrame(data={"a": [1, 2, 3], "b": [np.nan, 4, 6]}, index=[0, 1, 2])

    nested = pd.DataFrame(
        data={"c": [0, 2, 4, 1, np.nan, 3, 1, 4, 1], "d": [5, 4, 7, 5, 3, 1, 9, 3, 4]},
        index=[0, 0, 0, 1, 1, 1, 2, 2, 2],
    )

    base = base.join_nested(nested, "nested")

    # Test inplace=False with base layer
    dn_base = base.dropna(subset=["b"], inplace=False)
    assert not dn_base.equals(base)

    # Test inplace=True with base layer
    base.dropna(subset=["b"], inplace=True)
    assert dn_base.equals(base)


def test_dropna_inplace_nested():
    """Test in-place behavior of dropna"""

    base = NestedFrame(data={"a": [1, 2, 3], "b": [np.nan, 4, 6]}, index=[0, 1, 2])

    nested = pd.DataFrame(
        data={"c": [0, 2, 4, 1, np.nan, 3, 1, 4, 1], "d": [5, 4, 7, 5, 3, 1, 9, 3, 4]},
        index=[0, 0, 0, 1, 1, 1, 2, 2, 2],
    )

    base = base.join_nested(nested, "nested")

    # Test inplace=False with nested layer
    dn_base = base.dropna(on_nested="nested", inplace=False)
    assert not dn_base.nested.explode().equals(base.nested.explode())

    # Test inplace=True with nested layer
    base.dropna(on_nested="nested", inplace=True)
    assert dn_base.equals(base)


def test_dropna_errors():
    """Test that the various dropna exceptions trigger"""

    base = NestedFrame(data={"a": [1, 2, 3], "b": [2, np.nan, 6]}, index=[0, 1, 2])

    nested = pd.DataFrame(
        data={"c": [0, 2, 4, 1, np.nan, 3, 1, 4, 1], "d": [5, 4, 7, 5, 3, 1, 9, 3, 4]},
        index=[0, 0, 0, 1, 1, 1, 2, 2, 2],
    )

    base = base.join_nested(nested, "nested")

    # Test multi-target
    with pytest.raises(ValueError):
        base.dropna(subset=["b", "nested.c"])

    # Test no-target
    with pytest.raises(ValueError):
        base.dropna(subset=["not_nested.c"])

    # Test bad on-nested value
    with pytest.raises(ValueError):
        base.dropna(on_nested="not_nested")

    # Test on-nested + subset disagreement
    with pytest.raises(ValueError):
        base.dropna(on_nested="nested", subset=["b"])


def test_sort_values():
    """Test that sort_values works on all layers"""

    base = NestedFrame(data={"a": [1, 2, 3], "b": [2, 3, 6]}, index=[0, 1, 2])

    nested = pd.DataFrame(
        data={"c": [0, 2, 4, 1, 4, 3, 1, 4, 1], "d": [5, 4, 7, 5, 3, 1, 9, 3, 4]},
        index=[0, 0, 0, 1, 1, 1, 2, 2, 2],
    )

    base = base.join_nested(nested, "nested")

    # Test basic functionality
    sv_base = base.sort_values("b")
    assert list(sv_base.index) == [0, 1, 2]

    # Test on nested column
    sv_base = base.sort_values(["nested.d"])
    assert list(sv_base.iloc[0]["nested"]["d"]) == [4, 5, 7]

    # Test multi-layer error trigger
    with pytest.raises(ValueError):
        base.sort_values(["a", "nested.c"])

    # Test inplace=True
    base.sort_values("nested.d", inplace=True)
    assert list(base.iloc[0]["nested"]["d"]) == [4, 5, 7]


def test_sort_values_ascension():
    """Test that sort_values works with various ascending settings"""

    base = NestedFrame(data={"a": [1, 2, 3], "b": [2, 3, 6]}, index=[0, 1, 2])

    nested = pd.DataFrame(
        data={"c": [0, 2, 4, 1, 4, 3, 1, 4, 1], "d": [5, 4, 7, 5, 3, 1, 9, 3, 4]},
        index=[0, 0, 0, 1, 1, 1, 2, 2, 2],
    )

    base = base.join_nested(nested, "nested")

    # Test ascending=False
    sv_base = base.sort_values("nested.d", ascending=False)
    assert list(sv_base.iloc[0]["nested"]["d"]) == [7, 5, 4]

    # Test list ascending
    sv_base = base.sort_values("nested.d", ascending=[False])
    assert list(sv_base.iloc[0]["nested"]["d"]) == [7, 5, 4]

    # Test multi-by multi-ascending
    sv_base = base.sort_values(["nested.d", "nested.c"], ascending=[False, True])
    assert list(sv_base.iloc[0]["nested"]["d"]) == [7, 5, 4]


def test_get_subcolumns():
    """Tests that we can get subcolumns from a NestedFrame"""
    nf = generate_data(5, 10, seed=1)
    nf["nested2"] = nf["nested"]

    assert nf.get_subcolumns("nested") == ["nested.t", "nested.flux", "nested.flux_error", "nested.band"]
    assert nf.get_subcolumns(["nested", "nested2"]) == [
        "nested.t",
        "nested.flux",
        "nested.flux_error",
        "nested.band",
        "nested2.t",
        "nested2.flux",
        "nested2.flux_error",
        "nested2.band",
    ]
    assert nf.get_subcolumns() == nf.get_subcolumns(nf.nested_columns)


def test_map_rows():
    """Tests that we can call map_rows on a NestedFrame with a custom function."""
    nf = NestedFrame(
        data={"a": [1, 2, 3], "b": [2, 4, 6]},
        index=pd.Index([0, 1, 2], name="idx"),
    )

    to_pack = pd.DataFrame(
        data={
            "time": [1, 2, 3, 1, 2, 4, 2, 1, 4],
            "c": [0, 2, 4, 10, 4, 3, 1, 4, 1],
            "d": [5, 4, 7, 5, 3, 1, 9, 3, 4],
        },
        index=pd.Index([0, 0, 0, 1, 1, 1, 2, 2, 2], name="idx"),
    )

    to_pack2 = pd.DataFrame(
        data={
            "time2": [
                1,
                2,
                3,
                1,
                2,
                3,
                1,
                2,
                4,
            ],  # TODO: fix duplicate name in join once to_list subset bug fixed
            "e": [2, 9, 4, 1, 23, 3, 1, 4, 1],
            "f": [5, 4, 7, 5, 3, 25, 9, 3, 4],
        },
        index=pd.Index([0, 0, 0, 1, 1, 1, 2, 2, 2], name="idx"),
    )

    # Add two nested layers to pack into our dataframe
    nf = nf.join_nested(to_pack, "packed").join_nested(to_pack2, "packed2")

    # Define a simple custom function to apply to the nested data
    def get_max(row):
        # returns the max value within each specified column
        return pd.Series([row["packed.c"].max(), row["packed.d"].max()], index=["max_col1", "max_col2"])

    # The expected max values for of our nested columns
    expected_max_c = [4, 10, 4]
    expected_max_d = [7, 5, 9]
    expected_max_e = [9, 23, 4]

    # Batch only on columns in the first packed layer
    result = nf.map_rows(get_max, columns=["packed.c", "packed.d"])
    assert len(result) == len(nf)
    assert isinstance(result, NestedFrame)
    assert result.index.name == "idx"
    for i in range(len(result)):
        assert result["max_col1"].values[i] == expected_max_c[i]
        assert result["max_col2"].values[i] == expected_max_d[i]

    # Test that columns=None gives the same result
    result_none = nf.map_rows(get_max, columns=None)
    assert result.equals(result_none)

    # As does columns="packed"
    result_packed = nf.map_rows(get_max, columns="packed")
    assert result.equals(result_packed)

    # Test the "args" input container
    def get_max(col1, col2):
        # returns the max value within each specified column
        return pd.Series([col1.max(), col2.max()], index=["max_col1", "max_col2"])

    result_args = nf.map_rows(get_max, columns=["packed.c", "packed.d"], row_container="args")
    assert result.equals(result_args)

    def get_max2(row):
        # returns the max value within each specified column
        return pd.Series([row["packed.c"].max(), row["packed2.e"].max()], index=["max_col1", "max_col2"])

    # Batch on columns in the first and second packed layers
    result = nf.map_rows(get_max2, columns=["packed.c", "packed2.e"])
    assert len(result) == len(nf)
    assert isinstance(result, NestedFrame)
    assert result.index.name == "idx"
    for i in range(len(result)):
        assert result["max_col1"].values[i] == expected_max_c[i]
        assert result["max_col2"].values[i] == expected_max_e[i]

    # Test that we can pass a scalar from the base layer to the map_rows function and that
    # the user can also provide non-column arguments (in this case, the list of column names)
    def offset_avg(offset, col_to_avg, column_names):
        # A simple function which adds a scalar 'offset' to a column which is then averaged.
        return pd.Series([(offset + col_to_avg).mean()], index=column_names)

    expected_offset_avg = [
        sum([2, 4, 6]) / 3.0,
        sum([14, 8, 7]) / 3.0,
        sum([7, 10, 7]) / 3.0,
    ]

    result = nf.map_rows(
        offset_avg, columns=["b", "packed.c"], row_container="args", column_names=["offset_avg"]
    )
    assert len(result) == len(nf)
    assert isinstance(result, NestedFrame)
    assert result.index.name == "idx"
    for i in range(len(result)):
        assert result["offset_avg"].values[i] == expected_offset_avg[i]

    # Verify that we can understand a string argument to the map_rows function,
    # so long as it isn't a column name.
    def make_id(row, prefix_str):
        return f"{prefix_str}{row['b']}"

    result = nf.map_rows(make_id, columns="b", prefix_str="some_id_")
    assert result[0][1] == "some_id_4"

    # Check for output_names length error
    with pytest.raises(ValueError):
        result = nf.map_rows(
            get_max, columns=["packed.c", "packed.d"], output_names=["only_one_name"], row_container="args"
        )

    # Test output_names as a string (single output)
    def get_single_max(row):
        return row["packed.c"].max()

    result = nf.map_rows(get_single_max, columns=["packed.c"], output_names="max_c")
    assert len(result) == len(nf)
    assert list(result.columns) == ["max_c"]
    for i in range(len(result)):
        assert result["max_c"].values[i] == expected_max_c[i]

    # Test output_names as a list (multiple outputs)
    def get_max_pair(row):
        return pd.Series([row["packed.c"].max(), row["packed.d"].max()], index=["max_col1", "max_col2"])

    result = nf.map_rows(
        get_max_pair, columns=["packed.c", "packed.d"], output_names=["custom_max1", "custom_max2"]
    )
    assert len(result) == len(nf)
    assert list(result.columns) == ["custom_max1", "custom_max2"]
    for i in range(len(result)):
        assert result["custom_max1"].values[i] == expected_max_c[i]
        assert result["custom_max2"].values[i] == expected_max_d[i]

    # Verify that append_columns=True works as expected.
    # Ensure that even with non-unique indexes, the final result retains
    # the original index (nested-pandas#301)
    nf.index = pd.Index([0, 1, 1], name="non-unique")
    result = nf.map_rows(get_max, columns=["packed.c", "packed.d"], append_columns=True, row_container="args")
    assert len(result) == len(nf)
    assert isinstance(result, NestedFrame)
    result_c = list(result.columns)
    nf_c = list(nf.columns)
    # The result should have the original columns plus the new max columns
    assert result_c[: len(nf_c)] == nf_c
    assert result_c[len(nf_c) :] == ["max_col1", "max_col2"]
    assert result.index.name == "non-unique"
    assert list(result.index) == [0, 1, 1]
    for i in range(len(result)):
        assert result["max_col1"].values[i] == expected_max_c[i]
        assert result["max_col2"].values[i] == expected_max_d[i]
        # The original columns should still be present
        assert result["packed.c"].values[i] == to_pack["c"].values[i]
        assert result["packed.d"].values[i] == to_pack["d"].values[i]


def test_map_rows_append_subcolumn():
    """Tests that we can append nested sub-columns using map_rows."""
    nf = generate_data(5, 4, seed=1)

    def create_columns(flux):
        """Add base column, and two nested sub-columns."""
        return {"c": flux.max(), "nested.x": flux - flux.mean(), "other.y": flux * 2}

    result = nf.map_rows(create_columns, columns=["nested.flux"], row_container="args", append_columns=True)
    assert isinstance(result, NestedFrame)
    assert len(nf) == len(result)

    result_c = list(result.columns)
    nf_c = list(nf.columns)
    assert nf_c == ["a", "b", "nested"]
    # There are two new columns ("c" and "other")
    assert result_c == nf_c + ["c", "other"]
    # There is one sub-column for the new "other" nested column
    assert result.get_subcolumns("other") == ["other.y"]
    # There is a new sub-column for the existing "nested" nested column
    assert result.get_subcolumns("nested") == nf.get_subcolumns("nested") + ["nested.x"]

    for i in range(len(result)):
        # Check the values are correct for each row
        result_row = result.iloc[i]
        nf_row_flux = nf.iloc[i]["nested"]["flux"]
        assert result_row["c"] == nf_row_flux.max()
        assert all(result_row["nested"]["x"] == nf_row_flux - nf_row_flux.mean())
        assert all(result_row["other"]["y"] == nf_row_flux * 2)


def test_map_rows_nestedframe_creation():
    """Tests the creation of NestedFrame in `map_rows`, when the results
    consist of one array per row."""
    nf = generate_data(5, 4, seed=1)

    # Set some non-default indices to test that the creation of
    # NestedFrame aligns the results by the indices correctly.
    nf = nf.set_index(np.arange(10003, 10008))

    def create_columns(flux):
        """Return a single array per row"""
        return flux - flux.mean()

    result = nf.map_rows(
        create_columns,
        columns=["nested.flux"],
        output_names=["nested.x"],
        row_container="args",
        append_columns=True,
    )
    assert isinstance(result, NestedFrame)
    assert len(nf) == len(result)

    for i in range(len(result)):
        # Check the values are correct for each row
        result_row = result.iloc[i]
        nf_row_flux = nf.iloc[i]["nested"]["flux"]
        assert all(result_row["nested"]["x"] == nf_row_flux - nf_row_flux.mean())


def test_map_rows_duplicated_cols():
    """Tests nf.map_rows() to correctly handle duplicated column names."""
    nf = NestedFrame(
        data={"a": [1, 2, 3], "b": [2, 4, 6]},
        index=pd.Index([0, 1, 2], name="idx"),
    )

    to_pack = pd.DataFrame(
        data={
            "time": [1, 2, 3, 1, 2, 4, 2, 1, 4],
            "c": [0, 2, 4, 10, 4, 3, 1, 4, 1],
            "d": [5, 4, 7, 5, 3, 1, 9, 3, 4],
        },
        index=pd.Index([0, 0, 0, 1, 1, 1, 2, 2, 2], name="idx"),
    )

    to_pack2 = pd.DataFrame(
        data={
            "time2": [
                1,
                2,
                3,
                1,
                2,
                3,
                1,
                2,
                4,
            ],  # TODO: fix duplicate name in join once to_list subset bug fixed
            "e": [2, 9, 4, 1, 23, 3, 1, 4, 1],
            "f": [5, 4, 7, 5, 3, 25, 9, 3, 4],
        },
        index=pd.Index([0, 0, 0, 1, 1, 1, 2, 2, 2], name="idx"),
    )

    # Add two nested layers to pack into our dataframe
    nf = nf.join_nested(to_pack, "packed").join_nested(to_pack2, "packed2")

    def cols_allclose(col1, col2):
        return pd.Series([np.allclose(col1, col2)], index=["allclose"])

    result = nf.map_rows(cols_allclose, columns=["packed.time", "packed2.f"], row_container="args")
    assert_frame_equal(
        result, pd.DataFrame({"allclose": [False, False, False]}, index=pd.Index([0, 1, 2], name="idx"))
    )

    result = nf.map_rows(cols_allclose, columns=["packed.c", "packed.c"], row_container="args")
    assert_frame_equal(
        result, pd.DataFrame({"allclose": [True, True, True]}, index=pd.Index([0, 1, 2], name="idx"))
    )


def test_map_rows_infer_nesting():
    """Test that nesting inference works in map_rows"""

    ndf = generate_data(3, 20, seed=1)

    # Test simple case
    def complex_output(flux):
        return {
            "max_flux": np.max(flux),
            "lc.flux_quantiles": np.quantile(flux, [0.1, 0.2, 0.3, 0.4, 0.5]),
        }

    result = ndf.map_rows(complex_output, columns="nested.flux", row_container="args")
    assert list(result.columns) == ["max_flux", "lc"]
    assert list(result.lc.nest.columns) == ["flux_quantiles"]

    # Test multi-column nested output
    def complex_output(flux):
        return {
            "max_flux": np.max(flux),
            "lc.flux_quantiles": np.quantile(flux, [0.1, 0.2, 0.3, 0.4, 0.5]),
            "lc.labels": [0.1, 0.2, 0.3, 0.4, 0.5],
        }

    result = ndf.map_rows(complex_output, columns=["nested.flux"], row_container="args")
    assert list(result.columns) == ["max_flux", "lc"]
    assert list(result.lc.nest.columns) == ["flux_quantiles", "labels"]

    # Test integer names
    def complex_output(flux):
        return np.max(flux), np.quantile(flux, [0.1, 0.2, 0.3, 0.4, 0.5]), [0.1, 0.2, 0.3, 0.4, 0.5]

    result = ndf.map_rows(complex_output, columns="nested.flux", row_container="args")
    assert list(result.columns) == [0, 1, 2]

    # Test multiple nested structures output
    def complex_output(flux):
        return {
            "max_flux": np.max(flux),
            "lc.flux_quantiles": np.quantile(flux, [0.1, 0.2, 0.3, 0.4, 0.5]),
            "lc.labels": [0.1, 0.2, 0.3, 0.4, 0.5],
            "meta.colors": ["green", "red", "blue"],
        }

    result = ndf.map_rows(complex_output, columns="nested.flux", row_container="args")
    assert list(result.columns) == ["max_flux", "lc", "meta"]
    assert list(result.lc.nest.columns) == ["flux_quantiles", "labels"]
    assert list(result.meta.nest.columns) == ["colors"]

    # Test only nested structure output
    def complex_output(flux):
        return {
            "lc.flux_quantiles": np.quantile(flux, [0.1, 0.2, 0.3, 0.4, 0.5]),
            "lc.labels": [0.1, 0.2, 0.3, 0.4, 0.5],
        }

    result = ndf.map_rows(complex_output, columns="nested.flux", row_container="args")
    assert list(result.columns) == ["lc"]
    assert list(result.lc.nest.columns) == ["flux_quantiles", "labels"]


def test_map_rows_list_expands_nested_columns():
    """Regression test for #555: a bare nested-column name in a list should expand like the str branch."""
    nf = NestedFrame(
        data={"a": [1, 2, 3]},
        index=pd.Index([0, 1, 2], name="idx"),
    )
    to_pack = pd.DataFrame(
        data={
            "t": [1, 2, 3, 4, 5, 6, 7, 8, 9],
            "flux": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0],
        },
        index=pd.Index([0, 0, 0, 1, 1, 1, 2, 2, 2], name="idx"),
    )
    nf = nf.join_nested(to_pack, "nested")

    def max_flux(row):
        return row["nested.flux"].max()

    result_str = nf.map_rows(max_flux, columns="nested", output_names="max_flux")
    result_list = nf.map_rows(max_flux, columns=["nested"], output_names="max_flux")

    assert result_str.equals(result_list)
    assert list(result_list["max_flux"]) == [30.0, 60.0, 90.0]

    result_list_mixed = nf.map_rows(
        lambda row: row["nested.flux"].max() - row["a"],
        columns=["a", "nested"],
        output_names="result",
    )
    result_str_mixed = nf.map_rows(
        lambda row: row["nested.flux"].max() - row["a"],
        columns=["a", "nested.t", "nested.flux"],
        output_names="result",
    )
    assert result_list_mixed.equals(result_str_mixed)


def test_map_rows_arg_errors():
    """Test that map_rows errors based on non-column args trigger as expected"""

    ndf = generate_data(10, 10, seed=1)

    def func(a, flux, add):
        """a function that takes a scalar, a column, and a boolean"""
        if add:
            return {"nested2.flux": flux + a}
        return {"nested2.flux": flux + a}

    with pytest.raises(TypeError):
        ndf.map_rows(func, columns=["a", "nested.flux", True], row_container="args")

    with pytest.raises(ValueError):
        ndf.map_rows(func, columns=["ab", "nested.flux"], add=True, row_container="args")

    # this should work
    ndf.map_rows(func, ["a", "nested.flux"], add=True, row_container="args")

    with pytest.raises(ValueError, match="Unknown row_container"):
        ndf.map_rows(func, ["a", "nested.flux"], add=True, row_container="UNKNOWN_VALUE")


def test_map_rows_njit():
    """
    Test that map_rows can handle a njit function
    Note: Numba-jitted helper functions appear as uncovered in coverage reports
          because codecov cannot trace into compiled machine code.
    """
    base = NestedFrame(data={"a": [1, 2, 3], "b": [2, 4, 6]}, index=[0, 1, 2])
    nested = pd.DataFrame(
        data={"c": [0, 2, 4, 1, 4, 3, 1, 4, 1], "d": [5, 4, 7, 5, 3, 1, 9, 3, 4]},
        index=[0, 0, 0, 1, 1, 1, 2, 2, 2],
    )
    nested2 = pd.DataFrame(
        data={"e": [0, 2, 4, 1, 4, 3, 1, 4, 1], "f": [5, 4, 7, 5, 3, 1, 9, 3, 4]},
        index=[0, 0, 0, 1, 1, 1, 2, 2, 2],
    )
    base = base.join_nested(nested, "nested").join_nested(nested2, "nested2")

    # testing 1 nested argument
    @njit
    def nested1(c):
        """testing function that takes a nested column argument"""
        return np.max(c)

    expected_max_c = [4, 4, 4]

    result1 = base.map_rows(
        nested1,
        columns=["nested.c"],
        row_container="args",
        output_names="max_c",
        njit=True,
    )
    assert isinstance(result1, NestedFrame)
    assert list(result1.columns) == ["max_c"]
    for i in range(len(result1)):
        assert result1["max_c"].values[i] == expected_max_c[i]

    # testing 1 base argument
    @njit
    def base1(a):
        """testing function that takes a base column argument"""
        return 2 * a

    expected_a_double = [2, 4, 6]

    result2 = base.map_rows(
        base1,
        columns=["a"],
        row_container="args",
        output_names="a_double",
        njit=True,
    )
    assert isinstance(result2, NestedFrame)
    assert list(result2.columns) == ["a_double"]
    for i in range(len(result2)):
        assert result2["a_double"].values[i] == expected_a_double[i]

    # testing 2 nested arguments
    @njit
    def two_nested_sum(c, e):
        return np.sum(c) + np.sum(e)

    expected_sum_c_e = [12, 16, 12]

    result3 = base.map_rows(
        two_nested_sum,
        columns=["nested.c", "nested2.e"],
        row_container="args",
        output_names="sum_c_e",
        njit=True,
    )
    assert isinstance(result3, NestedFrame)
    assert list(result3.columns) == ["sum_c_e"]
    for i in range(len(result3)):
        assert result3["sum_c_e"].values[i] == expected_sum_c_e[i]

    # testing 2 base arguments
    @njit
    def two_base_sum(a, b):
        return a + b

    expected_sum_a_b = [3, 6, 9]

    result4 = base.map_rows(
        two_base_sum,
        columns=["a", "b"],
        row_container="args",
        output_names="sum_a_b",
        njit=True,
    )
    assert isinstance(result4, NestedFrame)
    assert list(result4.columns) == ["sum_a_b"]
    for i in range(len(result4)):
        assert result4["sum_a_b"].values[i] == expected_sum_a_b[i]

    # testing 1 base + 1 nested
    @njit
    def base_nested_sum(a, c):
        return a + np.sum(c)

    expected_sum_a_c = [7, 10, 9]

    result5 = base.map_rows(
        base_nested_sum,
        columns=["a", "nested.c"],
        row_container="args",
        output_names="sum_a_c",
        njit=True,
    )
    assert isinstance(result5, NestedFrame)
    assert list(result5.columns) == ["sum_a_c"]
    for i in range(len(result5)):
        assert result5["sum_a_c"].values[i] == expected_sum_a_c[i]

    # testing 1 nested + 1 base
    @njit
    def nested_base_sum(c, a):
        return np.sum(c) + a

    result6 = base.map_rows(
        nested_base_sum,
        columns=["nested.c", "a"],
        row_container="args",
        output_names="sum_c_a",
        njit=True,
    )
    assert isinstance(result6, NestedFrame)
    assert list(result6.columns) == ["sum_c_a"]
    for i in range(len(result6)):
        assert result6["sum_c_a"].values[i] == expected_sum_a_c[i]

    # testing error rasing
    def two_nested_sum_py(c, e):
        return np.sum(c) + np.sum(e)

    # using python custom function with njit=True should raise an error
    with pytest.raises(ValueError):
        base.map_rows(
            two_nested_sum_py,
            columns=["nested.c", "nested2.e"],
            row_container="args",
            output_names="sum_c_e",
            njit=True,
        )

    # row_container="dict" is not compatible with njit, should raise an error
    with pytest.raises(ValueError):
        base.map_rows(
            two_nested_sum_py,
            columns=["nested.c", "nested2.e"],
            row_container="dict",
            output_names="sum_c_e",
            njit=True,
        )


def test_scientific_notation():
    """
    Test that NestedFrame.query handles constants that are written in scientific notation.
    """
    # https://github.com/lincc-frameworks/nested-pandas/issues/59
    base = NestedFrame({"a": [1, 1e-2, 3]}, index=[0, 1, 2])
    selected = base.query("a > 1e-1")
    assert list(selected.index) == [0, 2]


def test_drop():
    """Test that we can drop nested columns from a NestedFrame"""
    base = NestedFrame(data={"a": [1, 2, 3], "b": [2, 4, 6]}, index=[0, 1, 2])
    nested = pd.DataFrame(
        data={"c": [0, 2, 4, 1, 4, 3, 1, 4, 1], "d": [5, 4, 7, 5, 3, 1, 9, 3, 4]},
        index=[0, 0, 0, 1, 1, 1, 2, 2, 2],
    )
    nested2 = pd.DataFrame(
        data={"e": [0, 2, 4, 1, 4, 3, 1, 4, 1], "f": [5, 4, 7, 5, 3, 1, 9, 3, 4]},
        index=[0, 0, 0, 1, 1, 1, 2, 2, 2],
    )
    base = base.join_nested(nested, "nested").join_nested(nested2, "nested2")

    # test axis=0 drop
    dropped_base = base.drop(0, axis=0)
    assert len(dropped_base) == len(base) - 1

    # Test dropping a base column
    dropped_base = base.drop("a", axis=1)
    assert len(dropped_base.columns) == len(base.columns) - 1
    assert "a" not in dropped_base.columns

    # Test dropping a nested column
    dropped_nested = base.drop("nested.c", axis=1)
    assert len(dropped_nested.columns) == len(base.columns)
    assert "c" not in dropped_nested.nested.nest.columns

    # Test dropping a non-existent column
    with pytest.raises(KeyError):
        base.drop("not_a_column", axis=1)

    # Test dropping multiple columns
    dropped_multiple = base.drop(["a", "nested.c"], axis=1)
    assert len(dropped_multiple.columns) == len(base.columns) - 1
    assert "a" not in dropped_multiple.columns
    assert "c" not in dropped_multiple.nested.nest.columns

    # Test multiple nested structures
    dropped_multiple = base.drop(["nested.c", "nested2.f"], axis=1)
    assert len(dropped_multiple.columns) == len(base.columns)
    assert "c" not in dropped_multiple.nested.nest.columns
    assert "f" not in dropped_multiple.nested2.nest.columns

    # Test inplace=True for both base and nested columns
    base2 = base.copy()
    base2.drop(["a", "nested.c"], axis=1, inplace=True)
    assert "a" not in base2.columns
    assert "c" not in base2["nested"].nest.columns
    assert "b" in base2.columns
    assert "d" in base2["nested"].nest.columns

    # Test inplace=False for both base and nested columns
    base3 = base.copy()
    dropped = base3.drop(["a", "nested.c"], axis=1, inplace=False)
    assert "a" not in dropped.columns
    assert "c" not in dropped["nested"].nest.columns
    assert "b" in dropped.columns
    assert "d" in dropped["nested"].nest.columns
    # Original is unchanged
    assert "a" in base3.columns
    assert "c" in base3["nested"].nest.columns

    # Test error for missing columns in multi-drop
    with pytest.raises(KeyError):
        base.drop(["not_a_column", "nested.c"], axis=1)
    with pytest.raises(KeyError):
        base.drop(["a", "nested.not_a_field"], axis=1)

    # Test dropping nested column using 'columns='
    dropped_cols = base.drop(columns="nested.c")
    assert "c" not in dropped_cols.nested.nest.columns

    # Test dropping multiple nested columns using 'columns='
    dropped_multcols = base.drop(columns=["nested.c", "nested2.f"])
    assert "c" not in dropped_multcols.nested.nest.columns
    assert "f" not in dropped_multcols.nested2.nest.columns


def test_split():
    """Test that split correctly splits a nested column by a categorical sub-column"""
    nf = generate_data(5, 5, seed=1)

    # Test basic split
    result = nf.split("nested", by="band")
    assert "nested" in result.columns
    assert "nested_r" in result.columns
    assert "nested_g" in result.columns
    assert isinstance(result["nested_r"].dtype, NestedDtype)
    assert isinstance(result["nested_g"].dtype, NestedDtype)

    # Test filtering correctness
    assert (result["nested_r"].nest["band"] == "r").all()
    assert (result["nested_g"].nest["band"] == "g").all()

    # Test values=None
    unique_bands = nf["nested.band"].unique()
    for band in unique_bands:
        assert f"nested_{band}" in result.columns

    # values= as list subset
    result_subset = nf.split("nested", by="band", values=["g"])
    assert "nested_g" in result_subset.columns
    assert "nested_r" not in result_subset.columns

    # values= as string: iterated as characters
    result_str = nf.split("nested", by="band", values="rg")
    assert "nested_r" in result_str.columns
    assert "nested_g" in result_str.columns

    # values= as empty list
    result_empty_list = nf.split("nested", by="band", values=[])
    assert "nested_r" not in result_empty_list.columns
    assert "nested_g" not in result_empty_list.columns
    assert "nested" in result_empty_list.columns

    # values= as empty string
    result_empty_str = nf.split("nested", by="band", values="")
    assert "nested_r" not in result_empty_str.columns
    assert "nested_g" not in result_empty_str.columns

    # Test values= with values not present in the data, equivalent to values="z5" or values=["z", "5"]
    result_missing = nf.split("nested", by="band", values=["z", 5])
    assert "nested_z" in result_missing.columns
    assert "nested_5" in result_missing.columns
    assert result_missing["nested_z"].isna().all()
    assert result_missing["nested_5"].isna().all()

    # drop_by_col=True
    result_drop_by = nf.split("nested", by="band", drop_by_col=True)
    assert "band" not in result_drop_by["nested_r"].nest.columns
    assert "band" not in result_drop_by["nested_g"].nest.columns
    assert "t" in result_drop_by["nested_r"].nest.columns
    assert "flux" in result_drop_by["nested_r"].nest.columns

    # drop_nested=True
    result_drop_nested = nf.split("nested", by="band", drop_nested=True)
    assert "nested" not in result_drop_nested.columns
    assert "nested_r" in result_drop_nested.columns
    assert "nested_g" in result_drop_nested.columns

    # both drop options together
    result_drop_both = nf.split("nested", by="band", drop_by_col=True, drop_nested=True)
    assert "nested" not in result_drop_both.columns
    assert "band" not in result_drop_both["nested_r"].nest.columns

    # original frame is not modified
    assert "nested_r" not in nf.columns
    assert "nested_g" not in nf.columns


def test_split_errors():
    """Test that split raises ValueError for invalid inputs"""
    nf = generate_data(5, 5, seed=1)

    with pytest.raises(ValueError, match="not a nested column"):
        nf.split("doesnotexist", by="band")

    with pytest.raises(ValueError, match="not a sub-column"):
        nf.split("nested", by="doesnotexist")


def test_split_empty_frame():
    """Test that split handles an empty NestedFrame correctly"""
    nf = generate_data(5, 5, seed=1).iloc[:0]
    result = nf.split("nested", by="band")
    assert isinstance(result, NestedFrame)
    assert len(result) == 0

    # values provided columns must appear as all-NA
    result_explicit = nf.split("nested", by="band", values=["r", "g"])
    assert "nested_r" in result_explicit.columns
    assert "nested_g" in result_explicit.columns
    assert result_explicit["nested_r"].isna().all()
    assert result_explicit["nested_g"].isna().all()

    # drop_nested=True must still be honoured on empty frame
    result_drop = nf.split("nested", by="band", values=["r"], drop_nested=True)
    assert "nested" not in result_drop.columns
    assert "nested_r" in result_drop.columns


def test_min():
    """Test min function return correct result with and without the nested columns"""
    base = NestedFrame(data={"a": [1, 2, 3], "b": [2, 4, 6], "c": ["x", "y", "z"]}, index=[0, 1, 2])
    nested = pd.DataFrame(
        data={"d": [10, 11, 20, 21, 3, 31, 32], "y": [1, 10, 20, 30, 40, 50, 60]}, index=[0, 0, 1, 1, 1, 2, 2]
    )
    nested2 = pd.DataFrame(
        data={"e": [0, 2, 4, 1, 4, 1, 4, 1], "f": [5, 4, 7, 5, 1, 9, 3, 4]},
        index=[0, 0, 0, 1, 1, 2, 2, 2],
    )

    # only base columns
    r0 = base.min(numeric_only=True)
    assert (r0 == pd.Series({"a": 1, "b": 2})).all()
    r1 = base.min()
    assert (r1 == pd.Series({"a": 1, "b": 2, "c": "x"})).all()

    # nan tests
    nested_clean = pd.DataFrame(
        data={"g": [1, 0, 3, 4, 5, 6], "h": [1, 2, 3, 4, 5, 6]}, index=[0, 0, 1, 1, 2, 2]
    )
    base_clean = base.join_nested(nested_clean, "nested_clean")
    min_clean = base_clean.min()
    expected_clean = pd.Series({"a": 1, "b": 2, "c": "x", "nested_clean.g": 0, "nested_clean.h": 1})
    assert (min_clean == expected_clean).all()

    nested_nan = pd.DataFrame(
        data={"g": [1, np.nan, 3, 4, 5, 6], "h": [np.nan, np.nan, 3, 4, np.nan, 6]}, index=[0, 0, 1, 1, 2, 2]
    )
    base_nan = base.join_nested(nested_nan, "nested_nan")
    min_nan = base_nan.min()
    assert isinstance(min_nan, pd.Series)
    expected_nan = pd.Series({"a": 1, "b": 2, "c": "x", "nested_nan.g": 1, "nested_nan.h": 3})
    assert (min_nan == expected_nan).all()

    # 1 nested column
    base = base.join_nested(nested, "nested")
    r2 = base.min(exclude_nest=True, numeric_only=True)
    assert (r2 == pd.Series({"a": 1, "b": 2})).all()
    r3 = base.min(exclude_nest=True)
    assert (r3 == pd.Series({"a": 1, "b": 2, "c": "x"})).all()
    r4 = base.min()
    expected4 = pd.Series({"a": 1, "b": 2, "c": "x", "nested.d": 3, "nested.y": 1})
    assert (r4 == expected4).all()

    # 2 nested columns
    base = base.join_nested(nested2, "nested2")
    r5 = base.min(exclude_nest=True, numeric_only=True)
    assert (r5 == pd.Series({"a": 1, "b": 2})).all()
    r6 = base.min(exclude_nest=True)
    assert (r6 == pd.Series({"a": 1, "b": 2, "c": "x"})).all()
    r7 = base.min()
    expected7 = pd.Series(
        {
            "a": 1,
            "b": 2,
            "c": "x",
            "nested.d": 3,
            "nested.y": 1,
            "nested2.e": 0,
            "nested2.f": 1,
        }
    )
    assert (r7 == expected7).all()

    # only nested column
    base2 = NestedFrame(data={"x": [0, 1, 2]}, index=[0, 1, 2])
    nested3 = NestedFrame(data={"a": [1, 2, 3, 4, 5, 6], "b": [2, 4, 6, 8, 9, 0]}, index=[0, 0, 1, 1, 1, 2])
    base2 = base2.join_nested(nested3, "nested3")
    base2 = base2.drop(["x"], axis=1)
    r8 = base2.min(exclude_nest=True)
    assert isinstance(r8, pd.Series)
    assert r8.empty
    r9 = base2.min()
    assert (r9 == pd.Series({"nested3.a": 1, "nested3.b": 0})).all()


def test_max():
    """Test max function return correct result with and without the nested columns"""
    base = NestedFrame(data={"a": [1, 2, 3], "b": [2, 4, 6], "c": ["x", "y", "z"]}, index=[0, 1, 2])
    nested = pd.DataFrame(
        data={"d": [10, 11, 20, 21, 3, 31, 32], "y": [1, 10, 20, 30, 40, 50, 60]}, index=[0, 0, 1, 1, 1, 2, 2]
    )
    nested2 = pd.DataFrame(
        data={"e": [0, 2, 4, 1, 4, 1, 4, 1], "f": [5, 4, 7, 5, 1, 9, 3, 4]},
        index=[0, 0, 0, 1, 1, 2, 2, 2],
    )

    # only base columns
    r0 = base.max(numeric_only=True)
    assert (r0 == pd.Series({"a": 3, "b": 6})).all()
    r1 = base.max()
    assert (r1 == pd.Series({"a": 3, "b": 6, "c": "z"})).all()

    # nan tests
    nested_clean = pd.DataFrame(
        data={"g": [1, 0, 3, 4, 5, 6], "h": [1, 2, 3, 4, 5, 6]}, index=[0, 0, 1, 1, 2, 2]
    )
    base_clean = base.join_nested(nested_clean, "nested_clean")
    max_clean = base_clean.max()
    expected_clean = pd.Series({"a": 3, "b": 6, "c": "z", "nested_clean.g": 6, "nested_clean.h": 6})
    assert (max_clean == expected_clean).all()

    nested_nan = pd.DataFrame(
        data={"g": [1, np.nan, 3, 4, np.nan, np.nan], "h": [np.nan, np.nan, 3, 4, 5, np.nan]},
        index=[0, 0, 1, 1, 2, 2],
    )
    base_nan = base.join_nested(nested_nan, "nested_nan")
    max_nan = base_nan.max()
    assert isinstance(max_nan, pd.Series)
    expected_nan = pd.Series({"a": 3, "b": 6, "c": "z", "nested_nan.g": 4, "nested_nan.h": 5})
    assert (max_nan == expected_nan).all()

    # 1 nested column
    base = base.join_nested(nested, "nested")
    r2 = base.max(exclude_nest=True, numeric_only=True)
    assert (r2 == pd.Series({"a": 3, "b": 6})).all()
    r3 = base.max(exclude_nest=True)
    assert (r3 == pd.Series({"a": 3, "b": 6, "c": "z"})).all()
    r4 = base.max()
    expected4 = pd.Series({"a": 3, "b": 6, "c": "z", "nested.d": 32, "nested.y": 60})
    assert (r4 == expected4).all()

    # 2 nested columns
    base = base.join_nested(nested2, "nested2")
    r5 = base.max(exclude_nest=True, numeric_only=True)
    assert (r5 == pd.Series({"a": 3, "b": 6})).all()
    r6 = base.max(exclude_nest=True)
    assert (r6 == pd.Series({"a": 3, "b": 6, "c": "z"})).all()
    r7 = base.max()
    expected7 = pd.Series(
        {
            "a": 3,
            "b": 6,
            "c": "z",
            "nested.d": 32,
            "nested.y": 60,
            "nested2.e": 4,
            "nested2.f": 9,
        }
    )
    assert (r7 == expected7).all()

    # only nested column
    base2 = NestedFrame(data={"x": [0, 1, 2]}, index=[0, 1, 2])
    nested3 = NestedFrame(data={"a": [1, 2, 3, 4, 5, 6], "b": [2, 4, 6, 8, 9, 0]}, index=[0, 0, 1, 1, 1, 2])
    base2 = base2.join_nested(nested3, "nested3")
    base2 = base2.drop(["x"], axis=1)
    r8 = base2.max(exclude_nest=True)
    assert isinstance(r8, pd.Series)
    assert r8.empty
    r9 = base2.max()
    assert (r9 == pd.Series({"nested3.a": 6, "nested3.b": 9})).all()


def test_describe():
    """Test NestedFrame.describe gives correct results with and without the nested columns"""
    base_mix = NestedFrame(data={"a": [1, 2, 3], "b": ["2", "4", "6"], "c": ["x", "y", "z"]}, index=[0, 1, 2])
    base_num = NestedFrame(data={"a": [1, 2, 3], "b": [2, 3, 2], "c": [55, 55, 55]}, index=[0, 1, 2])
    base_obj = NestedFrame(
        data={"a": ["a", "b", "c"], "b": ["2", "4", "6"], "c": ["x", "y", "z"]}, index=[0, 1, 2]
    )

    nested_num = pd.DataFrame(
        data={"d": [10, 11, 20, 21, 3, 31, 32], "y": [1, 2, 3, 4, 5, 6, 7]}, index=[0, 0, 1, 1, 1, 2, 2]
    )
    nested_mix = pd.DataFrame(
        data={"e": ["A", "B", "C", "A", "E", "A", "A", "B"], "f": [5, 4, 7, 5, 1, 9, 3, 4]},
        index=[0, 0, 0, 1, 1, 2, 2, 2],
    )

    # empty NestedFrame
    nf = NestedFrame()
    with pytest.raises(ValueError):
        nf.describe()

    # base columns with mixed type
    r0 = base_mix.describe()
    assert isinstance(r0, NestedFrame)
    assert "a" in r0.columns
    assert "mean" in r0.index
    assert r0.loc["mean", "a"] == 2

    r1 = base_mix.describe(include="all")
    assert isinstance(r1, NestedFrame)
    assert "c" in r1.columns
    assert "max" in r1.index
    assert r1.loc["max", "a"] == 3
    assert "freq" in r1.index
    assert r1.loc["freq", "c"] == 1

    r2 = base_mix.describe(include=object)
    assert isinstance(r2, NestedFrame)
    assert "c" in r2.columns
    assert r2.shape[1] == 2
    assert "freq" in r2.index

    r3 = base_mix.describe(exclude=np.number)
    assert isinstance(r3, NestedFrame)
    assert "a" not in r3.columns
    assert "c" in r3.columns
    assert "freq" in r3.index

    r4 = base_mix.describe(exclude=object)
    assert isinstance(r4, NestedFrame)
    assert "a" in r4.columns
    assert "c" not in r4.columns
    assert "min" in r4.index
    assert r4.loc["min", "a"] == 1

    # base columns with number only
    r5 = base_num.describe()
    assert isinstance(r5, NestedFrame)
    assert "c" in r5.columns
    assert "count" in r5.index
    assert r5.loc["50%", "b"] == 2

    with pytest.raises(ValueError):
        base_num.describe(exclude=np.number)

    # adding number nested columns
    base_mix = base_mix.join_nested(nested_num, "nested_num")
    r6 = base_mix.describe()
    assert isinstance(r6, NestedFrame)
    assert r6.shape[1] == 3
    assert "nested_num.d" in r6.columns

    r7 = base_mix.describe(include=object)
    assert isinstance(r7, NestedFrame)
    assert r7.shape[1] == 2
    assert "b" in r7.columns

    r8 = base_mix.describe(include="all")
    assert isinstance(r8, NestedFrame)
    assert r8.shape[1] == 5
    assert "b" in r8.columns
    assert "nested_num.d" in r8.columns

    r9 = base_mix.describe(exclude=object)
    assert isinstance(r9, NestedFrame)
    assert r9.shape[1] == 3
    assert "b" not in r9.columns

    r10 = base_mix.describe(exclude_nest=True, include="all")
    assert isinstance(r10, NestedFrame)
    assert r10.shape[1] == 3
    assert "a" in r10.columns
    assert "b" in r10.columns

    base_num = base_num.join_nested(nested_num, "nested_num")
    with pytest.raises(ValueError):
        base_num.describe(exclude=np.number)

    # adding mixed type nested columns
    base_mix = base_mix.join_nested(nested_mix, "nested_mix")
    r11 = base_mix.describe()
    assert isinstance(r11, NestedFrame)
    assert r11.shape[1] == 4
    assert "nested_num.d" in r11.columns
    assert "nested_mix.f" in r11.columns
    assert r11.loc["min", "nested_mix.f"] == 1

    r12 = base_mix.describe(include=object)
    assert isinstance(r12, NestedFrame)
    assert r12.shape[1] == 2
    assert "b" in r12.columns
    assert r12.loc["unique", "b"] == 3

    r13 = base_mix.describe(include="all")
    assert isinstance(r13, NestedFrame)
    assert r13.shape[1] == 7
    assert "nested_num.y" in r13.columns
    assert "nested_mix.e" in r13.columns

    r14 = base_mix.describe(exclude=object)
    assert isinstance(r14, NestedFrame)
    assert r14.shape[1] == 5
    assert "b" not in r14.columns
    assert "nested_mix.e" in r14.columns

    r15 = base_mix.describe(exclude_nest=True)
    assert isinstance(r15, NestedFrame)
    assert r15.shape[1] == 1
    assert "a" in r15.columns
    assert "b" not in r15.columns

    r16 = base_mix.describe(percentiles=[0.1, 0.5, 0.9])
    assert "10%" in r16.index
    assert "90%" in r16.index
    assert r16.loc["10%", "a"] == 1.2

    # only nested column
    base2 = NestedFrame(data={"x": [0, 1, 2]}, index=[0, 1, 2])
    base2 = base2.join_nested(nested_mix, "nested_mix").join_nested(nested_num, "nested_num")
    base2 = base2.drop(["x"], axis=1)
    r17 = base2.describe()
    assert isinstance(r17, NestedFrame)
    assert r17.shape[1] == 3
    assert "nested_num.d" in r17.columns
    assert "min" in r17.index

    with pytest.raises(ValueError):
        base2.describe(include=object)

    # edge case: object base with numeric nest
    base_obj = base_obj.join_nested(nested_mix, "nested_mix").join_nested(nested_num, "nested_num")
    r18 = base_obj.describe()
    assert isinstance(r18, NestedFrame)
    assert r18.shape[1] == 3
    assert "nested_mix.f" in r18.columns
    assert "top" not in r18.index


def test_explode_1():
    """Test NestedFrame.explode gives correct result for flattening specified nested columns"""
    base = NestedFrame(
        data={
            "a": [[1, 2, 3], 4, [5, 6]],
            "b": ["2", "4", "6"],
            "c": [["x1", "x2", "x3"], "y", ["z1", "z2"]],
        },
        index=[0, 1, 2],
    )

    nested_num = pd.DataFrame(
        data={"d": [10, 11, 20, 21, 30, 31, 32], "e": [1, 2, 3, 4, 5, 6, 7]}, index=[0, 0, 1, 1, 1, 2, 2]
    )
    nested_mix = pd.DataFrame(
        data={"f": ["A", "B", "C", "D", "E", "A", "A", "B"], "g": [5, 4, 7, 5, 1, 9, 3, 4]},
        index=[0, 0, 0, 1, 1, 2, 2, 2],
    )
    base = base.join_nested(nested_num, "nested_num").join_nested(nested_mix, "nested_mix")

    # explode on base columns
    r1 = base.explode(column=["a"])
    assert r1.shape[0] == 6
    assert r1.shape[1] == 5
    expected1 = pd.Series([1, 2, 3, 4, 5, 6], index=[0, 0, 0, 1, 2, 2])
    assert (r1["a"] == expected1).all()

    r2 = base.explode(column="c", ignore_index=True)
    expected2 = pd.Series(["x1", "x2", "x3", "y", "z1", "z2"])
    assert (r2["c"] == expected2).all()

    r3 = base.explode(column=["a", "c"])
    assert (r3["a"] == expected1).all()
    expected3 = pd.Series(["x1", "x2", "x3", "y", "z1", "z2"], index=[0, 0, 0, 1, 2, 2])
    assert (r3["c"] == expected3).all()

    # explode on nested column error
    with pytest.raises(ValueError):
        base.explode(column=["nested_num", "nested_mix"])

    with pytest.raises(ValueError):
        base.explode(column=["nested_num", "a"])

    # explode on nested column
    r4 = base.explode(column="nested_num")
    assert r4.shape[1] == 6
    expected4 = pd.Series([1, 2, 3, 4, 5, 6, 7], index=[0, 0, 1, 1, 1, 2, 2])
    assert (r4["e"] == expected4).all()

    r5 = base.explode(column="nested_mix", ignore_index=True)
    assert r5.shape[1] == 6
    expected5 = pd.Series(["A", "B", "C", "D", "E", "A", "A", "B"])
    assert (r5["f"] == expected5).all()


def test_explode_non_unique_index():
    """Test NestedFrame.explode function with non-unique index"""
    n_base = 100
    n_layer = 3

    nf = generate_data(n_base, n_layer)
    # Add a new nested column which has the same element length as the "nested"
    nf["aligned_nested.aligned_t"] = nf["nested.t"]
    # Add a new nested column which has different lengths
    nf["unaligned_nested"] = nf.map_rows(
        lambda x: {"unaligned_nested.unaligned_t": x[:2]}, columns="nested.t", row_container="args"
    ).reset_index(drop=True)
    # Add a list column which has the same lengths
    # large_list=False: pandas < 3 does not support DataFrame.explode on large_list columns
    nf["aligned_list_t"] = nf["nested"].nest.to_lists("t", large_list=False)["t"]
    # Add a list column which has different lengths
    nf["unaligned_list_t"] = nf["nested"].nest.to_lists("t", large_list=False)["t"].list[:2]
    # Make index non-unique
    nf.index = np.tile(np.arange(10), 10)
    nf.index.name = "my_index"

    # Check that explode does nothing on a non-list base column
    assert_frame_equal(nf, nf.explode("a"))

    # Check that explode works on a base column. Compared as pandas DataFrames: the nested columns of
    # a NestedFrame are NestedSeries, and those of a pandas DataFrame are pandas Series.
    assert_frame_equal(
        pd.DataFrame(nf).explode("unaligned_list_t"),
        pd.DataFrame(nf.explode("unaligned_list_t")),
    )
    assert_frame_equal(
        pd.DataFrame(nf).explode("aligned_list_t", ignore_index=True),
        pd.DataFrame(nf.explode("aligned_list_t", ignore_index=True)),
    )

    # Check that explode works on a single nested column
    nested_exploded = nf.explode("nested")
    assert nested_exploded.shape == (
        n_base * n_layer,
        len(nf.columns) - 1 + len(nf.all_columns["nested"]),
    )
    assert_index_equal(nested_exploded.index, pd.Index(np.repeat(nf.index, n_layer), name="my_index"))

    # Check that explode works on two nested columns
    two_nested_exploded = nf.explode(["nested", "aligned_nested"])
    assert two_nested_exploded.shape == (
        n_base * n_layer,
        len(nf.columns) - 2 + len(nf.all_columns["nested"]) + len(nf.all_columns["aligned_nested"]),
    )
    assert "t" in two_nested_exploded.columns
    assert "aligned_t" in two_nested_exploded.columns
    assert_index_equal(two_nested_exploded.index, pd.Index(np.repeat(nf.index, n_layer), name="my_index"))

    # Check that explode works on a mix of list-column and nested column
    list_nested_exploded = nf.explode(["nested", "aligned_list_t"], ignore_index=True)
    assert list_nested_exploded.shape == (
        n_base * n_layer,
        len(nf.columns) - 1 + len(nf.all_columns["nested"]),
    )
    assert_index_equal(list_nested_exploded.index, pd.Index(range(n_base * n_layer)))

    # Check that explode fails when running on "unaligned" list columns
    with pytest.raises(ValueError):
        nf.explode(["aligned_list_t", "unaligned_list_t"])

    # Check that explode fails when running on "unaligned" nested columns
    with pytest.raises(ValueError):
        nf.explode(["nested", "unaligned_nested"])

    # Check that explode fails when running on nested and list columns, which are not aligned
    with pytest.raises(ValueError):
        nf.explode(["nested", "unaligned_list_t"])

    # Check that explode fails on invalid `columns` inputs
    # Empty input
    with pytest.raises(ValueError):
        nf.explode([])
    # Non-string, non-list values
    with pytest.raises(ValueError):
        nf.explode(b"nested")
    with pytest.raises(ValueError):
        nf.explode(("nested", "aligned_nested"))
    # Repeated column names
    with pytest.raises(ValueError):
        nf.explode(["nested"] * 2)
    # Non-existing columns
    with pytest.raises(ValueError):
        nf.explode("XXX")
    with pytest.raises(ValueError):
        nf.explode(["nested", "XXX"])
    with pytest.raises(ValueError):
        nf.explode(["nested", "XXX", "AAA"])


def test_fillna():
    """Test NestedFrame.fillna give correct result with NA/NaN filled"""

    base = NestedFrame(data={"a": [np.nan, np.nan, 3], "b": [2, np.nan, 6]}, index=[0, 1, 2])
    nested = pd.DataFrame(
        data={"c": [0, 2, np.nan, 1, np.nan, 3, 1, 4, 1], "d": [np.nan, 4, np.nan, 5, 3, 1, np.nan, 3, 4]},
        index=[0, 0, 0, 1, 1, 1, 2, 2, 2],
    )
    nested2 = pd.DataFrame(
        data={"e": [np.nan, np.nan, np.nan, 1, 4, np.nan, 4, 1], "f": [5, 4, 7, 5, 1, 9, 3, 4]},
        index=[0, 0, 0, 1, 1, 2, 2, 2],
    )

    # only base columns
    r0 = base.fillna(0)
    assert (r0["a"] == pd.Series([0, 0, 3])).all()
    assert (r0["b"] == pd.Series([2, 0, 6])).all()

    # 1 nested column
    base = base.join_nested(nested, "nested")
    r1 = base.fillna(0)
    expected1 = pd.Series([0, 4, 0, 5, 3, 1, 0, 3, 4], index=[0, 0, 0, 1, 1, 1, 2, 2, 2])
    assert (r1["nested.d"] == expected1).all()

    r2 = base.fillna({"a": 0, "b": 1, "nested.c": 2, "nested.d": 3})
    expected2 = pd.Series([0, 2, 2, 1, 2, 3, 1, 4, 1], index=[0, 0, 0, 1, 1, 1, 2, 2, 2])
    assert (r2["nested.c"] == expected2).all()
    assert (r2["a"] == pd.Series([0, 0, 3])).all()

    r3 = base.fillna(0, limit=1)
    assert np.isnan(r3["a"][1])

    # 2 nested columns
    base = base.join_nested(nested2, "nested2")
    r4 = base.fillna(0)
    expected4 = pd.Series([0, 0, 0, 1, 4, 0, 4, 1], index=[0, 0, 0, 1, 1, 2, 2, 2])
    assert (r4["nested2.e"] == expected4).all()

    # inplace check
    expected5 = pd.Series([0, 2, np.nan, 1, np.nan, 3, 1, 4, 1], index=[0, 0, 0, 1, 1, 1, 2, 2, 2])
    assert (base["nested.c"] == expected5).all()

    base.fillna({"nested.c": 0}, inplace=True)
    expected6 = pd.Series([0, 2, 0, 1, 0, 3, 1, 4, 1], index=[0, 0, 0, 1, 1, 1, 2, 2, 2])
    assert (base["nested.c"] == expected6).all()


def test_eval():
    """
    Test basic behavior of NestedFrame.eval, and that it can handle nested references
    the same as the nest accessor.
    """
    nf = NestedFrame(
        data={"a": [1, 2, 3], "b": [2, 4, 6]},
        index=pd.Index([0, 1, 2], name="idx"),
    )

    to_pack = pd.DataFrame(
        data={
            "time": [1, 2, 3, 1, 2, 4, 2, 1, 4],
            "c": [0, 2, 4, 10, 4, 3, 1, 4, 1],
            "d": [5, 4, 7, 5, 3, 1, 9, 3, 4],
        },
        index=pd.Index([0, 0, 0, 1, 1, 1, 2, 2, 2], name="idx"),
    )

    nf = nf.join_nested(to_pack, "packed")
    p5 = nf.eval("packed.d > 5")
    assert isinstance(p5, _SeriesFromNest)
    assert p5.any()
    assert not p5.all()
    assert list(p5.loc[p5].index) == [0, 2]

    r1 = nf.eval("packed.c + packed.d")
    r2 = nf["packed"].nest["c"] + nf["packed"].nest["d"]
    r3 = nf["packed.c"] + nf["packed.d"]
    assert (r1 == r2).all()
    assert (r2 == r3).all()


def test_eval_funcs():
    """
    Test the ability to use expected methods and functions within eval(),
    on nested columns.
    """
    # Verifies https://github.com/lincc-frameworks/nested-pandas/issues/146
    nf = NestedFrame.from_flat(NestedFrame({"a": [1, 2], "b": [3, None]}, index=[1, 1]), base_columns=[])
    assert nf["nested.b"].shape == (2,)
    assert nf.query("nested.b.isna()")["nested.b"].shape == (1,)

    assert nf["nested.a"].max() == nf.eval("nested.a.max()") == 2
    assert nf["nested.a"].min() == nf.eval("nested.a.min()") == 1


def test_mixed_eval_funcs():
    """
    Test operations across base and nested.  Whether these evaluations
    work is data-dependent, since the dimensions of the base and
    nested columns are not guaranteed to be compatible, but when they
    are, it should work as expected.
    """
    nf = NestedFrame(
        data={"a": [1, 2, 3], "b": [2, 4, 6]},
        index=pd.Index([0, 1, 2], name="idx"),
    )

    to_pack = pd.DataFrame(
        data={
            "time": [1, 2, 3, 1, 2, 4, 2, 1, 4],
            "c": [0, 2, 4, 10, 4, 3, 1, 4, 1],
            "d": [5, 4, 7, 5, 3, 1, 9, 3, 4],
        },
        index=pd.Index([0, 0, 0, 1, 1, 1, 2, 2, 2], name="idx"),
    )
    # Reduction
    nf = nf.join_nested(to_pack, "packed")
    assert (nf.eval("a + packed.c.median()") == pd.Series([4, 5, 6])).all()

    # Across the nest: each base column element applies to each of its indexes
    assert (nf.eval("a + packed.c") == nf["a"] + nf["packed.c"]).all()


def test_eval_assignment():
    """
    Test eval strings that perform assignment, within base columns, nested columns,
    and across base and nested.
    """
    nf = NestedFrame(
        data={"a": [1, 2, 3], "b": [2, 4, 6]},
        index=pd.Index([0, 1, 2], name="idx"),
    )
    to_pack = pd.DataFrame(
        data={
            "time": [1, 2, 3, 1, 2, 4, 2, 1, 4],
            "c": [0, 2, 4, 10, 4, 3, 1, 4, 1],
            "d": [5, 4, 7, 5, 3, 1, 9, 3, 4],
        },
        index=pd.Index([0, 0, 0, 1, 1, 1, 2, 2, 2], name="idx"),
    )
    nf = nf.join_nested(to_pack, "packed")
    # Assigning to new base columns from old base columns
    nf_b = nf.eval("c = a + 1")
    assert len(nf_b.columns) == len(nf.columns) + 1
    assert (nf_b["c"] == nf["a"] + 1).all()

    # Assigning to new nested columns from old nested columns
    nf_nc = nf.eval("packed.e = packed.c + 1")
    assert len(nf_nc.packed.nest.columns) == len(nf["packed"].nest.columns) + 1
    assert (nf_nc["packed.e"] == nf["packed.c"] + 1).all()

    # Verify that overwriting a nested column works
    nf_nc_2 = nf_nc.eval("packed.e = packed.c * 2")
    assert len(nf_nc_2.packed.nest.columns) == len(nf_nc["packed"].nest.columns)
    assert (nf_nc_2["packed.e"] == nf["packed.c"] * 2).all()

    # Assigning to new nested columns from a combo of base and nested
    nf_nx = nf.eval("packed.f = a + packed.c")
    assert len(nf_nx.packed.nest.columns) == len(nf["packed"].nest.columns) + 1
    assert (nf_nx["packed.f"] == nf["a"] + nf["packed.c"]).all()
    assert (nf_nx["packed.f"] == pd.Series([1, 3, 5, 12, 6, 5, 4, 7, 4], index=to_pack.index)).all()

    # Only supporting one level of nesting at present.
    with pytest.raises(ValueError):
        nf.eval("packed.c.inner = packed.c * 2 + packed.d")

    # Assigning to new base columns from nested columns.  This can't be done because
    # it would attempt to create base column values that were "between indexes", or as
    # Pandas puts, duplicate index labels.
    with pytest.raises(ValueError):
        nf.eval("g = packed.c * 2")

    # Create new nests via eval()
    nf_n2 = nf.eval("p2.c2 = packed.c * 2")
    assert len(nf_n2.p2.nest.columns) == 1
    assert (nf_n2["p2.c2"] == nf["packed.c"] * 2).all()
    assert (nf_n2["p2.c2"] == pd.Series([0, 4, 8, 20, 8, 6, 2, 8, 2], index=to_pack.index)).all()
    assert len(nf_n2.columns) == len(nf.columns) + 1  # new packed column
    assert len(nf_n2.p2.nest.columns) == 1

    # Assigning to new columns across two different nests
    nf_n3 = nf_n2.eval("p2.d = p2.c2 + packed.d * 2 + b")
    assert len(nf_n3.p2.nest.columns) == 2
    assert (nf_n3["p2.d"] == nf_n2["p2.c2"] + nf["packed.d"] * 2 + nf["b"]).all()

    # Now test multiline and inplace=True
    # Verify the resolution of GH#159, where a nested column created in
    # an existing nest during a multi-line eval was not being recognized
    # in a subsequent line.
    nf.eval(
        """
        c = a + b
        packed.e = packed.d * 2
        p2.e = packed.e + c
        p2.f = p2.e + b
        """,
        inplace=True,
    )
    assert set(nf.nested_columns) == {"packed", "p2"}
    assert set(nf.packed.nest.columns) == {"c", "d", "e", "time"}
    assert set(nf.p2.nest.columns) == {"e", "f"}
    assert (nf["p2.e"] == nf["packed.d"] * 2 + nf.c).all()
    assert (nf["p2.f"] == nf["p2.e"] + nf.b).all()

    # Verify that assignment can be done to nested columns and fields
    # having names which are not valid Python identifiers, and must
    # be quoted with backticks.
    nf = NestedFrame(data={"dog": [1, 2, 3], "good dog": [2, 4, 6]}, index=[0, 1, 2])
    nested = pd.DataFrame(
        data={"n/a": [0, 2, 4, 1, 4, 3, 1, 4, 1], "n/b": [5, 4, 7, 5, 3, 1, 9, 3, 4]},
        index=[0, 0, 0, 1, 1, 1, 2, 2, 2],
    )
    nf = nf.join_nested(nested, "bad dog")
    nfx = nf.eval("`bad dog`.`n/c` = `bad dog`.`n/b` + 2.5")
    # The number of columns at the top should not have changed
    assert len(nfx.columns) == len(nf.columns)
    assert (nfx["bad dog"].nest["n/c"] == nf["bad dog"].nest["n/b"] + 2.5).all()


def test_access_non_existing_column():
    """Test that accessing a non-existing column raises a KeyError"""
    nf = NestedFrame()
    with pytest.raises(KeyError):
        _ = nf["non_existing_column"]


def test_issue193():
    """https://github.com/lincc-frameworks/nested-pandas/issues/193"""
    ndf = generate_data(3, 3)
    ndf.query("nested.flux / nested.t > 0")
    # This failed with numpy 1 with:
    # TypeError: Cannot interpret 'double[pyarrow]' as a data type


def test_issue235():
    """https://github.com/lincc-frameworks/nested-pandas/issues/235"""
    nf = generate_data(3, 10).iloc[:0]
    nf["nested.x"] = []


def test_nest_lists():
    """
    Test that we can take columns with list values and pack them into nested columns.
    """
    # Test that an empty dataframe we still produce a nested column, even if it has no values.
    empty_ndf = NestedFrame({"a": [], "b": [], "c": []})
    empty_ndf = empty_ndf.nest_lists(columns=["b", "c"], name="nested")
    assert len(empty_ndf) == 0
    assert empty_ndf.nested.explode().shape == (0, 2)
    assert empty_ndf.nested.nest.columns == ["b", "c"]
    assert set(empty_ndf.columns) == {"a", "nested"}

    # Test packing empty lists as columns.
    empty_list_ndf = NestedFrame({"a": [1], "b": [[]], "c": [[]]})
    empty_list_ndf = empty_list_ndf.nest_lists(columns=["b", "c"], name="nested")
    assert empty_list_ndf.nested.explode().shape == (0, 2)
    assert empty_list_ndf.nested.nest.columns == ["b", "c"]
    assert set(empty_list_ndf.columns) == {"a", "nested"}

    # Test that we raise an error if the columns are not lists
    with pytest.raises(ValueError):
        empty_list_ndf.nest_lists(columns=["a", "c"], name="nested")

    expected = NestedFrame(
        {
            "a": [1, 2, 3],
            "b": [[1, 2, 3], [4, 5, 6], [7, 8, 9]],
            "c": [[10, 20, 30], [40, 50, 60], [70, 80, 90]],
            "d": ["dog", "cat", "mouse"],
        }
    )
    ndf = expected.copy()

    # Generate our expected dataframe to compare to by packing
    # the lists and dropping the original columns.
    packed_expected = pack_lists(ndf[["b", "c"]], name="nested")
    expected = expected.join(packed_expected, how="left")
    expected.drop(columns=["b", "c"], inplace=True)

    # Test that we can pack the lists into a nested column
    res = ndf.nest_lists(columns=["b", "c"], name="nested")
    assert res.equals(expected)

    # Test that we will not pack in a string column as a list
    # and that we raise an error if we try to do so.
    with pytest.raises(ValueError):
        ndf.nest_lists(columns=["c", "d"], name="nested")


def test_nestlists_nonunique_index():
    """Test that nest_lists works with a non-unique index."""
    nf = generate_data(5, 10)
    nf_lists = nf["a", "b"].join(nf["nested"].nest.to_lists())
    nf_lists.index = [0, 0, 1, 1, 2]
    nf_repacked = nf_lists.nest_lists(["t", "flux", "flux_error", "band"], "nested")

    nf.index = [0, 0, 1, 1, 2]
    assert nf_repacked.equals(nf)


def test_nestlists_preserve_index_name():
    """Test that nest_lists preserves the index name with empty dataframes."""

    # See https://github.com/lincc-frameworks/nested-pandas/issues/409 for context
    nf = generate_data(5, 10, seed=1)
    nf.index.name = "objectid"
    nf = nf.join(nf["nested"].to_lists())
    result = nf.head(0).nest_lists(["t", "flux", "band"], name="nested2").reset_index()
    assert "objectid" in result.columns


def test_delitem_base_and_nested():
    """Test that __delitem__ works for both base and nested columns."""
    base = NestedFrame(data={"a": [1, 2, 3], "b": [2, 4, 6]}, index=[0, 1, 2])
    nested = pd.DataFrame(
        data={"c": [0, 2, 4, 1, 4, 3, 1, 4, 1], "d": [5, 4, 7, 5, 3, 1, 9, 3, 4]},
        index=[0, 0, 0, 1, 1, 1, 2, 2, 2],
    )
    base = base.join_nested(nested, "nested")

    # Delete a nested column
    del base["nested.c"]
    assert "c" not in base["nested"].nest.columns
    # Delete a base column
    del base["a"]
    assert "a" not in base.columns
    # Deleting a missing column should raise KeyError
    with pytest.raises(KeyError):
        del base["not_a_column"]
    with pytest.raises(KeyError):
        del base["nested.not_a_field"]


def test_auto_nest_on_dataframe_assignment():
    """Test that assigning a DataFrame via __setitem__ to a new column auto-nests it."""
    nested_data = {"c": [0, 2, 4, 1, 4, 3, 1, 4, 1], "d": [5, 4, 7, 5, 3, 1, 9, 3, 4]}
    nested_index = [0, 0, 0, 1, 1, 1, 2, 2, 2]
    # Create pandas and nested frames which we will nest to our base layer
    pd_nested = pd.DataFrame(data=nested_data, index=nested_index)
    nf_nested = NestedFrame(data=nested_data, index=nested_index)
    for nested in [pd_nested, nf_nested]:
        # Create a base NestedFrame and assign the nested DataFrame using __setitem__
        base = NestedFrame(data={"a": [1, 2, 3], "b": [2, 4, 6]}, index=[0, 1, 2])
        base["nested"] = nested

        # Validate we added the nested column
        assert "nested" in base.nested_columns

        # The flat representation should match the original DataFrame (ignoring dtype)
        flat = base["nested"].explode()
        assert (flat.values == nested.values).all()
        assert list(flat.columns) == list(nested.columns)
        assert list(flat.index) == list(nested.index)


def test_issue294():
    """https://github.com/lincc-frameworks/nested-pandas/issues/294"""
    nf1 = generate_data(3, 5)
    nf2 = generate_data(4, 6)
    nf = pd.concat([nf1, nf2])
    nf["c"] = range(7)
    # Check if we did concatenation right
    assert nf.shape[0] == 7
    # We need multiple chunk_lens in the nested columns for the test setup
    assert nf.nested.array.list_array.num_chunks == 2
    # And no chunk_lens in the base column
    c_pa_array = pa.array(nf["c"])
    assert isinstance(c_pa_array, pa.Array) or (
        isinstance(c_pa_array, pa.ChunkedArray) and c_pa_array.num_chunks == 1
    )

    # Failed with a ValueError in the original issue
    nf["nested.c"] = nf["c"]
    nf["nested.mag"] = -2.5 * np.log10(nf["nested.flux"])


def test_issue348():
    """https://github.com/lincc-frameworks/nested-pandas/issues/348"""
    new = NestedFrame.from_flat(
        pd.DataFrame({"x": np.array([], dtype=float)}),
        base_columns=[],
        name="new",
    )
    assert isinstance(new, NestedFrame)


def test_issue350():
    """https://github.com/lincc-frameworks/nested-pandas/issues/350"""
    nf = generate_data(3, 2)
    nf = nf.set_index(np.array([100, 100, 101]))
    result = nf.map_rows(lambda flux: {"new.flux": flux}, columns="nested.flux", row_container="args")
    assert len(result) == 3


def test_to_dict_not_recursive():
    """Default to_dict keeps nested values as data frames"""
    nf = NestedFrame({"a": [1, 2], "b": [[1.0, 2.0], [3.0]]}).nest_lists(["b"], "nested")
    result = nf.to_dict(orient="list")
    assert result["a"] == [1, 2]
    assert isinstance(result["nested"][0], pd.DataFrame)
    assert_frame_equal(result["nested"][1], nf["nested"].iloc[1])


def _double_nested_frame():
    inner = NestedFrame({"c": [1, 2, 3], "d": [[10.0], [20.0, 30.0], []]}, index=[0, 0, 1])
    inner = inner.nest_lists(["d"], "deep")
    nf = NestedFrame({"a": [1, 2, 3]}).join_nested(inner, "outer")
    nf.loc[2, "outer"] = None
    return nf


def test_to_dict_recursive_list():
    """recursive=True with orient="list" converts all nesting levels to dicts of lists"""
    nf = _double_nested_frame()
    assert nf.to_dict(orient="list", recursive=True) == {
        "a": [1, 2, 3],
        "outer": [
            {"c": [1, 2], "deep": [{"d": [10.0]}, {"d": [20.0, 30.0]}]},
            {"c": [3], "deep": [{"d": []}]},
            None,
        ],
    }


def test_to_dict_recursive_records():
    """recursive=True with orient="records" converts all nesting levels to lists of records"""
    nf = _double_nested_frame()
    assert nf.to_dict(orient="records", recursive=True) == [
        {"a": 1, "outer": [{"c": 1, "deep": [{"d": 10.0}]}, {"c": 2, "deep": [{"d": 20.0}, {"d": 30.0}]}]},
        {"a": 2, "outer": [{"c": 3, "deep": []}]},
        {"a": 3, "outer": None},
    ]


def test_to_dict_recursive_duplicate_index():
    """Duplicate index doesn't break column assignment"""
    nf = generate_data(3, 2, seed=1).set_index(np.array([5, 5, 6]))
    result = nf.to_dict(orient="list", recursive=True)
    assert result["nested"][2]["t"] == nf["nested"].iloc[2]["t"].tolist()


@pytest.mark.parametrize("orient", ["dict", "series", "tight"])
def test_to_dict_recursive_unsupported_orient(orient):
    """recursive=True supports only orient="list" and "records" """
    nf = generate_data(3, 2, seed=1)
    with pytest.raises(ValueError, match="orient='list' or 'records'"):
        nf.to_dict(orient=orient, recursive=True)


def test_to_dict_recursive_unsupported_into():
    """recursive=True supports only into=dict"""
    nf = generate_data(3, 2, seed=1)
    with pytest.raises(ValueError, match="into=dict"):
        nf.to_dict(orient="list", into=OrderedDict, recursive=True)


def _first_nested_values(nf: NestedFrame, column: str = "nested") -> list:
    """The first value of sub-column "c" of each nested element, or None for a missing element."""
    return [None if element is pd.NA else int(element["c"].iloc[0]) for element in nf[column]]


@pytest.fixture
def frame_with_missing_nested():
    """A NestedFrame with index [10, 11, 12], a base column "a" and a nested column [df(0), NA, df(2)]."""
    base = NestedFrame(data={"a": [1, 2, 3]}, index=[10, 11, 12])
    nested = pd.DataFrame({"c": [0, 0, 2, 2]}, index=[10, 10, 12, 12])
    return base.join_nested(nested, "nested")


@pytest.mark.parametrize(
    "assign,expected",
    [
        (lambda nf, value: nf.loc.__setitem__((11, "nested"), value), [0, 9, 2]),
        (lambda nf, value: nf.iloc.__setitem__((1, 1), value), [0, 9, 2]),
        (lambda nf, value: nf.iloc.__setitem__((1, -1), value), [0, 9, 2]),
        (lambda nf, value: nf.at.__setitem__((11, "nested"), value), [0, 9, 2]),
        (lambda nf, value: nf.loc.__setitem__(([10, 11], "nested"), value), [9, 9, 2]),
        (lambda nf, value: nf.loc.__setitem__((nf["a"] > 1, "nested"), value), [0, 9, 9]),
        (lambda nf, value: nf.loc.__setitem__((slice(None), "nested"), value), [9, 9, 9]),
        (lambda nf, value: nf.iloc.__setitem__((slice(0, 2), 1), value), [9, 9, 2]),
        (lambda nf, value: nf.loc.__setitem__((13, "nested"), value), [0, None, 2, 9]),  # a new row
    ],
)
@pytest.mark.parametrize("as_dict", [False, True])
def test_assign_element_to_nested_cells(frame_with_missing_nested, assign, expected, as_dict):
    """A DataFrame, or a dict, assigned to cells of a nested column is stored as one element in each."""
    nf = frame_with_missing_nested
    value = {"c": [9, 9, 9]} if as_dict else pd.DataFrame({"c": [9, 9, 9]})
    assign(nf, value)
    assert isinstance(nf, NestedFrame)
    assert isinstance(nf["nested"].dtype, NestedDtype)
    assert _first_nested_values(nf) == expected


def test_assign_element_to_no_nested_cells(frame_with_missing_nested):
    """Assigning with a mask that matches no rows, or an empty slice, leaves the frame as it is."""
    nf = frame_with_missing_nested
    nf.loc[nf["a"] > 5, "nested"] = pd.DataFrame({"c": [9]})
    nf.iloc[[], 1] = pd.DataFrame({"c": [9]})
    nf.loc[nf["a"] > 5, "nested"] = None
    series = nf["nested"]
    series[5:7] = pd.DataFrame({"c": [9]})
    series.loc[series.index > 100] = {"c": [9]}
    assert _first_nested_values(nf) == [0, None, 2]


def test_assign_element_to_nested_cells_raises_for_other_columns(frame_with_missing_nested):
    """A DataFrame whose columns are not those of the nested column raises, and changes nothing."""
    nf = frame_with_missing_nested
    with pytest.raises(ValueError, match="its columns must be"):
        nf.loc[11, "nested"] = pd.DataFrame({"other": [1]})
    with pytest.raises(ValueError, match="its columns must be"):
        nf.iloc[1, 1] = pd.DataFrame({"c": [1], "other": [1]})
    assert isinstance(nf["nested"].dtype, NestedDtype)
    assert _first_nested_values(nf) == [0, None, 2]


def test_loc_and_iloc_assignment_of_other_values_is_unchanged(frame_with_missing_nested):
    """Assignments that are not of one element to a nested column go to pandas as they are."""
    nf = frame_with_missing_nested
    nf.loc[11, "a"] = 20
    nf.iloc[2, 0] = 30
    nf.loc[[10, 11], ["a"]] = pd.DataFrame({"a": [7, 8]}, index=[10, 11])  # aligned by pandas
    assert nf["a"].tolist() == [7, 8, 30]

    nf.loc[10, "nested"] = None
    nf.loc[[11, 12], "nested"] = [pd.DataFrame({"c": [5]}), pd.DataFrame({"c": [6]})]
    assert _first_nested_values(nf) == [None, 5, 6]
    assert nf.loc[12, "a"] == 30 and nf.iloc[0, 0] == 7


@pytest.mark.parametrize(
    "operation",
    [
        lambda nf: nf.duplicated(),
        lambda nf: nf.duplicated(subset="nested"),
        lambda nf: nf.drop_duplicates(),
        lambda nf: nf.drop_duplicates(subset="nested"),
        lambda nf: nf.value_counts(),
        lambda nf: nf.groupby("nested").size(),
        lambda nf: nf.merge(nf, on="nested"),
        lambda nf: nf["nested"].value_counts(),
        lambda nf: nf["nested"].duplicated(),
    ],
)
def test_operations_comparing_nested_elements_raise(frame_with_missing_nested, operation):
    """Operations that need to tell equal nested elements apart raise, instead of giving wrong results."""
    with pytest.raises(TypeError, match="not supported for nested columns"):
        operation(frame_with_missing_nested)


def test_operations_comparing_base_columns_still_work(frame_with_missing_nested):
    """Operations keyed on base columns work with a nested column alongside"""
    nf = frame_with_missing_nested
    assert nf.duplicated(subset="a").tolist() == [False, False, False]
    assert len(nf.drop_duplicates(subset="a")) == 3
    assert nf.groupby("a").size().tolist() == [1, 1, 1]
    assert len(nf.merge(nf[["a"]], on="a")) == 3


@pytest.mark.parametrize(
    "assign",
    [
        lambda frame: frame.__setitem__(
            ["a", "b"], np.arange(6.0).reshape(3, 2)
        ),  # one column of values each
        lambda frame: frame.__setitem__(["a", "b"], 0),
        lambda frame: frame.__setitem__(["a", "b"], pd.DataFrame({"a": [7, 8, 9], "b": [0, 0, 0]})),
        lambda frame: frame.__setitem__(["x", "y"], np.arange(6.0).reshape(3, 2)),  # new columns
        lambda frame: frame.__setitem__(["a"], np.zeros((3, 1))),
        lambda frame: frame.__setitem__(np.array([True, False, True]), 0),  # a mask of rows
        lambda frame: frame.__setitem__(slice(0, 2), 0),  # a slice of rows
        lambda frame: frame.__setitem__(
            pd.DataFrame({"a": [True, False, False], "b": [False, False, True]}), 0
        ),
    ],
)
def test_setitem_with_keys_that_are_not_strings(assign):
    """Assigning with a list of columns, a mask or a slice does what pandas does."""
    data = {"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]}
    expected = pd.DataFrame(data)
    assign(expected)

    nf = NestedFrame(data)
    assign(nf)
    assert isinstance(nf, NestedFrame)
    assert_frame_equal(pd.DataFrame(nf), expected)


def test_setitem_with_list_of_columns_does_not_make_tensors():
    """A 2-d array assigned to several columns gives each one a column of it, not a tensor column."""
    nf = NestedFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})
    nf[["a", "b"]] = np.zeros((3, 2))
    assert nf.dtypes.tolist() == [np.float64, np.float64]

    # while a single column name takes it as a stack of one tensor per row
    nf["a"] = np.zeros((3, 2))
    assert nf["a"].tensor_shape == (2,)


def test_setitem_with_list_of_columns_keeps_other_nested_columns():
    """Assigning to a list of base columns leaves a nested column of the frame as it is."""
    nf = generate_data(3, 2, seed=1)
    nested_before = nf["nested"].copy()
    nf[["a", "b"]] = np.zeros((3, 2))
    assert nf["a"].tolist() == [0.0, 0.0, 0.0]
    assert isinstance(nf["nested"].dtype, NestedDtype)
    assert nf["nested"].array.equals(nested_before.array)


chained_assignment_warning = pytest.mark.skipif(
    CHAINED_WARNING_DISABLED, reason="pandas cannot detect chained assignment on this interpreter"
)


def _chained_nested_setitem(nf):
    nf["nested"][11] = pd.DataFrame({"c": [9]})


def _chained_nested_loc(nf):
    nf["nested"].loc[11] = pd.DataFrame({"c": [9]})


def _chained_nested_loc_new_label(nf):
    nf["nested"].loc[13] = pd.DataFrame({"c": [9]})


def _chained_nested_iloc(nf):
    nf["nested"].iloc[1] = pd.DataFrame({"c": [9]})


def _chained_nested_subcolumn(nf):
    nf["nested"]["c"] = [5, 5, 6, 6]


def _chained_base_column(nf):
    nf["a"][11] = 5


def _chained_frame(nf):
    nf[["a", "nested"]]["a"] = 5


@chained_assignment_warning
@pytest.mark.parametrize(
    "assign",
    [
        _chained_nested_setitem,
        _chained_nested_loc,
        _chained_nested_loc_new_label,
        _chained_nested_iloc,
        _chained_nested_subcolumn,
        _chained_base_column,
        _chained_frame,
    ],
)
def test_chained_assignment_warns(frame_with_missing_nested, assign):
    """Assigning into a temporary Series or frame warns, as in pandas, and leaves the frame unchanged."""
    nf = frame_with_missing_nested
    with pytest.warns(pd.errors.ChainedAssignmentError):
        assign(nf)
    assert _first_nested_values(nf) == [0, None, 2]
    assert nf["a"].tolist() == [1, 2, 3]


def test_assignment_to_named_objects_does_not_warn(frame_with_missing_nested):
    """Assigning into a Series or frame that has a name is not chained assignment."""
    nf = frame_with_missing_nested
    with warnings.catch_warnings():
        warnings.simplefilter("error", pd.errors.ChainedAssignmentError)
        series = nf["nested"]
        series[11] = pd.DataFrame({"c": [9]})
        series.loc[12] = pd.DataFrame({"c": [8]})
        series.iloc[0] = pd.DataFrame({"c": [7]})
        series.loc[13] = pd.DataFrame({"c": [6]})
        series["c"] = [1, 2, 3, 4]
        nf["b"] = 1
        nf["nested.d"] = nf["nested.c"] * 2
        nf.loc[11, "nested"] = pd.DataFrame({"c": [5], "d": [5]})
        subset = nf[["a", "nested"]]
        subset["a"] = 5
    assert _first_nested_values(nf) == [0, 5, 2]


def test_to_json_of_nested_columns_uses_table_orient(tmp_path):
    """A frame with nested columns is written in the "table" format, which read_json reads back nested."""
    nf = generate_data(4, 3, seed=1)
    nf.loc[1, "nested"] = None

    for json_text in (nf.to_json(), nf.to_json(orient="table")):
        restored = pd.read_json(StringIO(json_text), orient="table")
        assert restored["nested"].dtype == nf["nested"].dtype
        assert restored["nested"].isna().tolist() == [False, True, False, False]
        assert_frame_equal(restored[["a", "b"]], pd.DataFrame(nf[["a", "b"]]), check_exact=False)
        for restored_element, element in zip(restored["nested"], nf["nested"], strict=True):
            if element is pd.NA:
                assert restored_element is pd.NA
            else:
                # pandas writes floats with 10 digits by default, so compare approximately
                assert_frame_equal(restored_element, element, check_exact=False)

    path = tmp_path / "nested.json"
    nf.to_json(path)
    assert pd.read_json(path, orient="table")["nested"].dtype == nf["nested"].dtype


@pytest.mark.parametrize("orient", ["records", "columns", "index", "split", "values"])
def test_to_json_of_nested_columns_raises_for_other_orients(orient):
    """The other formats do not read back as nested columns, so they are refused."""
    nf = generate_data(4, 3, seed=1)
    with pytest.raises(ValueError, match="orient='table'"):
        nf.to_json(orient=orient)
    with pytest.raises(ValueError, match="orient='table'"):
        nf["nested"].to_json(orient=orient)


def test_to_json_of_nested_series():
    """A nested series is written in the "table" format too."""
    nf = generate_data(4, 3, seed=1)
    restored = pd.read_json(StringIO(nf["nested"].to_json()), orient="table")
    assert restored["nested"].dtype == nf["nested"].dtype
    assert len(restored) == 4


def test_to_json_without_nested_columns_is_unchanged():
    """Frames and series without nested data are written as in pandas, with any orient."""
    nf = generate_data(4, 3, seed=1)
    base = nf[["a", "b"]]
    assert base.to_json() == pd.DataFrame(base).to_json()
    assert base.to_json(orient="records") == pd.DataFrame(base).to_json(orient="records")
    assert nf["a"].to_json(orient="index") == pd.Series(nf["a"]).to_json(orient="index")
