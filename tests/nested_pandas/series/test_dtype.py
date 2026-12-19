import pandas as pd
import pyarrow as pa
import pytest

from nested_pandas.datasets import generate_data
from nested_pandas.nestedframe import NestedFrame
from nested_pandas.series.dtype import NestedDtype
from nested_pandas.series.ext_array import NestedExtensionArray
from nested_pandas.series.nestedseries import NestedSeries


@pytest.mark.parametrize(
    "pyarrow_dtype",
    [
        pa.struct([pa.field("a", pa.list_(pa.int64()))]),
        pa.struct([pa.field("a", pa.list_(pa.int64())), pa.field("b", pa.list_(pa.float64()))]),
        pa.struct(
            [
                pa.field("a", pa.list_(pa.int64())),
                pa.field("b", pa.list_(pa.struct([pa.field("c", pa.int64())]))),
            ]
        ),
    ],
)
def test_from_pyarrow_dtype_struct_list(pyarrow_dtype):
    """Test that we can construct NestedDtype from pyarrow struct type."""
    dtype = NestedDtype(pyarrow_dtype)
    # Inputs with pa.list_ are normalized to pa.large_list internally
    expected_fields = []
    for i in range(pyarrow_dtype.num_fields):
        field = pyarrow_dtype.field(i)
        if pa.types.is_list(field.type):
            expected_fields.append(pa.field(field.name, pa.large_list(field.type.value_type)))
        else:
            expected_fields.append(field)
    assert dtype.pyarrow_dtype == pa.struct(expected_fields)


@pytest.mark.parametrize(
    "pyarrow_dtype",
    [
        pa.list_(pa.struct([pa.field("a", pa.int64())])),
        pa.list_(pa.struct([pa.field("a", pa.int64()), pa.field("b", pa.float64())])),
        pa.list_(
            pa.struct(
                [
                    pa.field("a", pa.list_(pa.int64())),
                    pa.field("b", pa.list_(pa.float64())),
                ]
            )
        ),
    ],
)
def test_from_pyarrow_dtype_list_struct(pyarrow_dtype):
    """Test that we can construct NestedDtype from pyarrow list type."""
    dtype = NestedDtype(pyarrow_dtype)
    # pa.list_ inputs are normalized to pa.large_list
    assert dtype.list_struct_pa_dtype == pa.large_list(pyarrow_dtype.value_type)


@pytest.mark.parametrize(
    "pyarrow_dtype",
    [
        pa.int64(),
        pa.list_(pa.int64()),
        pa.struct([pa.field("a", pa.int64())]),
        pa.struct([pa.field("a", pa.int64()), pa.field("b", pa.float64())]),
        pa.struct([pa.field("a", pa.list_(pa.int64())), pa.field("b", pa.float64())]),
    ],
)
def test_from_pyarrow_dtype_raises(pyarrow_dtype):
    """Test that we raise an error when constructing NestedDtype from invalid pyarrow type."""
    with pytest.raises(ValueError):
        NestedDtype(pyarrow_dtype)


def test_to_pandas_arrow_dtype():
    """Test that NestedDtype.to_pandas_arrow_dtype() returns the correct pyarrow struct type."""
    dtype = NestedDtype.from_columns({"a": pa.int64(), "b": pa.float64()})
    assert dtype.to_pandas_arrow_dtype() == pd.ArrowDtype(
        pa.struct([pa.field("a", pa.large_list(pa.int64())), pa.field("b", pa.large_list(pa.float64()))])
    )


def test_from_pandas_arrow_dtype():
    """Test that we can construct NestedDtype from pandas.ArrowDtype."""
    dtype_from_struct = NestedDtype.from_pandas_arrow_dtype(
        pd.ArrowDtype(pa.struct([pa.field("a", pa.list_(pa.int64()))]))
    )
    assert dtype_from_struct.pyarrow_dtype == pa.struct([pa.field("a", pa.large_list(pa.int64()))])
    dtype_from_list = NestedDtype.from_pandas_arrow_dtype(
        pd.ArrowDtype(pa.list_(pa.struct([pa.field("a", pa.int64())])))
    )
    assert dtype_from_list.pyarrow_dtype == pa.struct([pa.field("a", pa.large_list(pa.int64()))])


def test_init_from_pandas_arrow_dtype():
    """Test that we can construct NestedDtype from pandas.ArrowDtype in __init__."""
    dtype_from_struct = NestedDtype(pd.ArrowDtype(pa.struct([pa.field("a", pa.list_(pa.int64()))])))
    assert dtype_from_struct.pyarrow_dtype == pa.struct([pa.field("a", pa.large_list(pa.int64()))])
    dtype_from_list = NestedDtype(pd.ArrowDtype(pa.list_(pa.struct([pa.field("a", pa.int64())]))))
    assert dtype_from_list.pyarrow_dtype == pa.struct([pa.field("a", pa.large_list(pa.int64()))])


def test_to_pandas_list_struct_arrow_dtype():
    """Test that NestedDtype.to_pandas_arrow_dtype(list_struct=True) returns the correct pyarrow type."""
    dtype = NestedDtype.from_columns({"a": pa.list_(pa.int64()), "b": pa.float64()})
    assert dtype.to_pandas_arrow_dtype(list_struct=True) == pd.ArrowDtype(
        pa.large_list(pa.struct([pa.field("a", pa.list_(pa.int64())), pa.field("b", pa.float64())]))
    )


def test_from_columns():
    """Test NestedDtype.from_columns()."""
    columns = {"a": pa.int64(), "b": pa.float64()}
    dtype = NestedDtype.from_columns(columns)
    assert dtype.pyarrow_dtype == pa.struct(
        [pa.field("a", pa.large_list(pa.int64())), pa.field("b", pa.large_list(pa.float64()))]
    )


def test_init_from_columns():
    """Test NestedDtype.__init__ with columns dict."""
    columns = {"a": pa.int64(), "b": pa.float64()}
    dtype = NestedDtype(columns)
    assert dtype.pyarrow_dtype == pa.struct(
        [pa.field("a", pa.large_list(pa.int64())), pa.field("b", pa.large_list(pa.float64()))]
    )


def test_na_value():
    """Test that NestedDtype.na_value is a singleton instance of NAType."""
    dtype = NestedDtype(pa.struct([pa.field("a", pa.list_(pa.int64()))]))
    assert dtype.na_value is pd.NA


def test_column_dtypes():
    """Test NestedDtype.column_dtypes property"""
    dtype = NestedDtype(
        pa.struct([pa.field("a", pa.list_(pa.int64())), pa.field("b", pa.list_(pa.float64()))])
    )
    assert dtype.column_dtypes == {"a": pa.int64(), "b": pa.float64()}


def test_field_names():
    """Test NestedDtype.field_names property"""
    dtype = NestedDtype(
        pa.struct([pa.field("a", pa.list_(pa.int64())), pa.field("b", pa.list_(pa.float64()))])
    )
    assert list(dtype.column_dtypes.keys()) == ["a", "b"]


@pytest.mark.parametrize(
    "columns",
    [
        {"a": pa.int64(), "b": pa.float64()},
        {"a": pa.int64(), "b": pa.float64(), "c": pa.int64()},
        {"a": pa.string(), "b": pa.float64()},
        # Nested / parametric types are not implemented.
        # {"a": pa.list_(pa.int64()), "b": pa.float64()},
        # {"a": pa.list_(pa.int64()), "b": pa.list_(pa.string())},
        # {"a": pa.struct([pa.field("a", pa.int64())]), "b": pa.list_(pa.int64())},
    ],
)
def test_name_vs_construct_from_string(columns):
    """Test that dtype.name is consistent with dtype.construct_from_string(dtype.name)."""
    dtype = NestedDtype.from_columns(columns)
    assert dtype == NestedDtype.construct_from_string(dtype.name)


def test_name_multiple_nested():
    """Check string representation of a multiple-nested dtype."""
    nf = generate_data(10, 2)
    # Add a column to nest on
    nf = nf.assign(id=[0, 0, 1, 1, 2, 2, 3, 3, 4, 4])
    nf = nf.rename(columns={"nested": "inner"})
    nnf = NestedFrame.from_flat(nf, base_columns=[], on="id", name="outer")
    assert (
        nnf["outer"].dtype.name
        == "nested<a: [double], b: [double], inner: [nested<t: [double], flux: [double], "
        "flux_error: [double], band: [large_string]>]>"
    )


@pytest.mark.parametrize(
    "s",
    [
        "float",  # not a nested type
        "nested(f: [int64])",  # must be <> instead
        "ts<in64>",  # 'ts' was a previous name, now we use 'nested'
        "nested",  # no type specified
        "nested<a: [int64]",  # missed closing bracket
        "nested<>",  # no field specified
        "nested<int64>",  # no field name specified
        "nested<[int64]>",  # no field name specified
        "nested<a:[int64]>",  # separator must be ": " with space
        "nested<a: [int64],b: [float32]>",  # separator must be ", " with space
        "nested<a: int64>",  # missed [] - nested list
        "nested<a: [complex64]>",  # not an arrow type
        "nested<a: [list<item: double>]>",  # complex arrow types are not supported
    ],
)
def test_construct_from_string_raises(s):
    """Test that we raise an error when constructing NestedDtype from invalid string."""
    with pytest.raises(TypeError):
        NestedDtype.construct_from_string(s)


@pytest.mark.parametrize("not_a_string", [0, None, pa.int64(), NestedDtype])
def test_construct_from_string_not_a_string_raises(not_a_string):
    """Test that we raise TypeError, not AttributeError, when the input is not a string."""
    with pytest.raises(TypeError, match="expects a string"):
        NestedDtype.construct_from_string(not_a_string)


def test_common_dtype():
    """Test that the common dtype of equal nested dtypes is that dtype, and None otherwise."""
    dtype = NestedDtype.from_columns({"a": pa.int64()})
    same = NestedDtype.from_columns({"a": pa.int64()})
    other = NestedDtype.from_columns({"a": pa.float64()})
    assert dtype._get_common_dtype([dtype, same]) == dtype
    assert dtype._get_common_dtype([dtype, other]) is None
    assert dtype._get_common_dtype([dtype, pd.ArrowDtype(pa.int64())]) is None


def _nested_series(dtype, index):
    """A two-row series of ``dtype``, each element a two-row dataframe of ones."""
    element = pd.DataFrame(dict.fromkeys(dtype.column_dtypes, [1, 1]))
    return pd.Series([element, element], index=index, dtype=dtype)


@pytest.mark.parametrize(
    "other_columns",
    [
        {"a": pa.float64()},  # another type for the same column
        {"a": pa.int64(), "b": pa.float64()},  # other columns
    ],
)
def test_concat_of_frames_with_different_nested_dtypes_raises(other_columns):
    """Concatenating frames whose nested column has different dtypes raises, rather than giving an
    object column."""
    left = _nested_series(NestedDtype.from_columns({"a": pa.int64()}), [0, 1])
    right = _nested_series(NestedDtype.from_columns(other_columns), [2, 3])
    frames = [NestedFrame({"x": [1, 2], "n": left}), NestedFrame({"x": [3, 4], "n": right})]
    with pytest.raises(TypeError, match="Cannot concatenate nested columns of different dtypes: column 'n'"):
        pd.concat(frames)
    with pytest.raises(TypeError, match="Cannot concatenate nested columns of different dtypes"):
        pd.concat(frames, ignore_index=True)

    # Casting to one dtype first is the way to do it
    if list(other_columns) == ["a"]:
        frames[0]["n"] = frames[0]["n"].astype(right.dtype)
        result = pd.concat(frames)
        assert isinstance(result, NestedFrame)
        assert result["n"].dtype == right.dtype
        assert len(result) == 4


@pytest.mark.parametrize(
    "left_columns,right_columns",
    [
        # the same set of sub-column types, [int, int, float] against [int, float, float]
        (
            {"a": pa.int64(), "b": pa.int64(), "c": pa.float64()},
            {"a": pa.int64(), "b": pa.float64(), "c": pa.float64()},
        ),
        # the same types under other names
        ({"a": pa.int64(), "b": pa.float64()}, {"a": pa.int64(), "z": pa.float64()}),
        # the same names and types in another order
        ({"a": pa.int64(), "b": pa.float64()}, {"b": pa.float64(), "a": pa.int64()}),
        # one more sub-column
        ({"a": pa.int64(), "b": pa.float64()}, {"a": pa.int64(), "b": pa.float64(), "c": pa.float64()}),
    ],
)
def test_concat_compares_names_order_and_types_of_sub_columns(left_columns, right_columns):
    """Nested dtypes are compared as a whole for concatenation: the names, the order and the types of
    their sub-columns. Sharing the same set of sub-column types does not make two of them equal."""
    left = NestedSeries(_nested_series(NestedDtype.from_columns(left_columns), [0, 1]))
    right = NestedSeries(_nested_series(NestedDtype.from_columns(right_columns), [2, 3]))
    assert left.dtype != right.dtype

    with pytest.raises(TypeError, match="Cannot concatenate nested series of different dtypes"):
        pd.concat([left, right])
    with pytest.raises(TypeError, match="Cannot concatenate nested columns of different dtypes"):
        pd.concat([NestedFrame({"n": left}), NestedFrame({"n": right})])

    # The same dtype built twice concatenates
    again = NestedSeries(_nested_series(NestedDtype.from_columns(left_columns), [2, 3]))
    assert pd.concat([left, again]).dtype == left.dtype
    assert pd.concat([NestedFrame({"n": left}), NestedFrame({"n": again})])["n"].dtype == left.dtype


def test_concat_that_keeps_nested_columns_is_unchanged():
    """Concatenation works for one nested dtype, and side by side for different ones."""
    dtype = NestedDtype.from_columns({"a": pa.int64()})
    other_dtype = NestedDtype.from_columns({"a": pa.float64()})
    left, right = _nested_series(dtype, [0, 1]), _nested_series(dtype, [2, 3])
    assert pd.concat([left, right]).dtype == dtype
    assert pd.concat([left, pd.Series([1, 2])]).dtype == object

    result = pd.concat([NestedFrame({"n": left}), NestedFrame({"n": right})])
    assert isinstance(result, NestedFrame) and result["n"].dtype == dtype

    # Columns of the same name next to each other are not concatenated into one
    side_by_side = pd.concat(
        [NestedFrame({"n": left}), NestedFrame({"n": _nested_series(other_dtype, [0, 1])})], axis=1
    )
    assert side_by_side.dtypes.tolist() == [dtype, other_dtype]

    # A frame that lacks the nested column altogether
    result = pd.concat([NestedFrame({"x": [1, 2], "n": left}), NestedFrame({"x": [3]}, index=[2])])
    assert result["n"].dtype == dtype and result["n"].isna().tolist() == [False, False, True]


@pytest.mark.parametrize(
    "other_columns",
    [
        {"a": pa.float64()},  # another type for the same column
        {"a": pa.int64(), "b": pa.float64()},  # other columns
    ],
)
def test_concat_of_series_with_different_nested_dtypes_raises(other_columns):
    """Concatenating nested series of different dtypes raises, rather than giving an object series."""
    left = NestedSeries(_nested_series(NestedDtype.from_columns({"a": pa.int64()}), [0, 1]))
    right = NestedSeries(_nested_series(NestedDtype.from_columns(other_columns), [2, 3]))
    for series in ([left, right], [right, left], [left.copy(), right.iloc[:1]], [left, right, left]):
        with pytest.raises(TypeError, match="Cannot concatenate nested series of different dtypes"):
            pd.concat(series)
    with pytest.raises(TypeError, match="Cannot concatenate nested series of different dtypes"):
        left.combine_first(right)


def test_concat_of_nested_series_that_is_not_refused():
    """Concatenating nested series of one dtype, with other dtypes, or side by side, works as before."""
    dtype = NestedDtype.from_columns({"a": pa.int64()})
    left, right = NestedSeries(_nested_series(dtype, [0, 1])), NestedSeries(_nested_series(dtype, [2, 3]))
    result = pd.concat([left, right])
    assert type(result) is NestedSeries and result.dtype == dtype and len(result) == 4

    with_ints = pd.concat([left, pd.Series([1, 2])])
    assert type(with_ints) is pd.Series and with_ints.dtype == object

    other = NestedSeries(_nested_series(NestedDtype.from_columns({"a": pa.float64()}), [0, 1]))
    side_by_side = pd.concat([left.rename("n1"), other.rename("n2")], axis=1)
    assert side_by_side.dtypes.tolist() == [dtype, other.dtype]


def test_row_of_frame_with_different_nested_dtypes():
    """Taking a row of a frame with nested columns of different dtypes is not a concatenation."""
    first = _nested_series(NestedDtype.from_columns({"a": pa.int64()}), [0, 1])
    second = _nested_series(NestedDtype.from_columns({"t": pa.float64(), "f": pa.float64()}), [0, 1])
    nf = NestedFrame({"n1": first, "n2": second})
    row = nf.iloc[0]
    assert row.dtype == object
    assert list(row["n1"].columns) == ["a"] and list(row["n2"].columns) == ["t", "f"]
    assert nf.loc[1].dtype == object
    assert len(nf.stack()) == 4


def test_construct_array_type():
    """Test that NestedDtype.construct_array_type() returns NestedExtensionArray."""
    assert NestedDtype.construct_array_type() is NestedExtensionArray
