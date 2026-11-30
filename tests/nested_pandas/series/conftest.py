"""Fixtures for the nested series tests, including those pandas' extension test suite expects.

pandas ships a conformance suite for third-party extension arrays in
``pandas.tests.extension.base``. Its tests are driven by fixtures that pandas
defines in its own ``conftest.py`` files, which are not importable, so the ones
the nested suites use are replicated here with the same names and semantics.
"""

import pandas as pd
import pyarrow as pa
import pytest
from pandas.api.types import is_scalar

from nested_pandas import NestedDtype
from nested_pandas.series.ext_array import NestedExtensionArray

# Expected failures in pandas' conformance suite (test_nested_pandas_extension_suite.py) #

PANDAS_FRAME_VALUE = (
    "pandas treats a DataFrame value as a 2-d frame, not a scalar, before the extension array is consulted"
)
NOT_HASHABLE = "nested dataframes cannot be hashed, compared as whole values or ordered, as keys must be"
NO_VIEWS = (
    "an arrow-backed array cannot share buffers with a view (pandas' ArrowExtensionArray xfails this too)"
)
NO_EQ = "== is not implemented for nested arrays, and is elementwise between two nested dataframes"
NA_IS_NONE = "a missing element is converted to None, while NestedDtype.na_value is pd.NA"
NO_JSON = "nested columns do not round-trip through JSON"

XFAIL_STRICT = {
    # Series/DataFrame constructors, __setitem__, loc/iloc, fillna, where and shift inspect a
    # DataFrame value themselves: they align it as a frame, reject it, or take it for a list-like,
    # before our __setitem__ runs. The array-level operations work, see test_ext_array.py.
    "test_series_constructor_scalar_with_index": PANDAS_FRAME_VALUE,
    "test_setitem_scalar": PANDAS_FRAME_VALUE,
    "test_setitem_loc_scalar_mixed": PANDAS_FRAME_VALUE,
    "test_setitem_loc_scalar_single": PANDAS_FRAME_VALUE,
    "test_setitem_loc_scalar_multiple_homogoneous": PANDAS_FRAME_VALUE,
    "test_setitem_iloc_scalar_mixed": PANDAS_FRAME_VALUE,
    "test_setitem_iloc_scalar_single": PANDAS_FRAME_VALUE,
    "test_setitem_iloc_scalar_multiple_homogoneous": PANDAS_FRAME_VALUE,
    "test_setitem_loc_iloc_slice": PANDAS_FRAME_VALUE,
    "test_setitem_mask_broadcast": PANDAS_FRAME_VALUE,
    "test_setitem_with_expansion_row": PANDAS_FRAME_VALUE,
    "test_fillna_series": PANDAS_FRAME_VALUE,
    "test_fillna_frame": PANDAS_FRAME_VALUE,
    "test_fillna_copy_frame": PANDAS_FRAME_VALUE,
    "test_fillna_copy_series": PANDAS_FRAME_VALUE,
    "test_fillna_limit_frame": PANDAS_FRAME_VALUE,
    "test_fillna_limit_series": PANDAS_FRAME_VALUE,
    "test_shift_fill_value": PANDAS_FRAME_VALUE,
    "test_where_series_listlike_other": PANDAS_FRAME_VALUE,
    "test_mask_listlike_other_inplace": PANDAS_FRAME_VALUE,
    # Hash tables, merge keys and sorting
    "test_unique": NOT_HASHABLE,
    "test_loc_setitem_with_expansion_retains_ea_dtype": NOT_HASHABLE,  # pandas 3.1+, calls unique()
    "test_duplicated": NOT_HASHABLE,  # no error from duplicated(): nothing is reported as a duplicate
    "test_value_counts": NOT_HASHABLE,  # no error from value_counts(): elements are counted by identity
    "test_value_counts_with_normalize": NOT_HASHABLE,
    "test_hash_pandas_object": NOT_HASHABLE,
    "test_hash_pandas_object_works": NOT_HASHABLE,
    "test_factorize_empty": NOT_HASHABLE,
    "test_merge_on_extension_array": NOT_HASHABLE,
    "test_merge_on_extension_array_duplicates": NOT_HASHABLE,
    # Elements combined or compared with operators, which are elementwise on DataFrames
    "test_combine_le": NO_EQ,
    "test_combine_add": "+ between nested dataframes aligns their rows, it does not combine two elements",
    "test_contains": NO_EQ,
    "test_json_roundtrip": NO_JSON,
}
"""Suite tests that must fail, by test function name."""

XFAIL_NO_RUN = {
    "test_view": NO_VIEWS,
    "test_ravel": NO_VIEWS,
    "test_transpose": NO_VIEWS,
    "test_setitem_preserves_views": NO_VIEWS,
}
"""Suite tests that are not run at all, as pandas does for its own arrow array."""

XFAIL_FOR_PARAMS = {
    # Broadcasting one nested dataframe to several positions of a Series: pandas takes it for a frame.
    # Series.__setitem__ with a single position and with a sequence of dataframes both work.
    "test_setitem_sequence_broadcasts": [({"box_in_series": True}, PANDAS_FRAME_VALUE)],
    "test_setitem_integer_array": [({"box_in_series": True}, PANDAS_FRAME_VALUE)],
    "test_setitem_mask": [({"box_in_series": True}, PANDAS_FRAME_VALUE)],
    "test_setitem_slice": [({"box_in_series": True}, PANDAS_FRAME_VALUE)],
    "test_setitem_mask_boolean_array_with_na": [({"box_in_series": True}, PANDAS_FRAME_VALUE)],
}
"""Suite tests that must fail only for some parameter values: name -> [(params, reason), ...], where
each entry applies to the tests whose parameters include all of ``params``."""

XFAIL_FOR_IDS = {
    # The indexes that leave positions missing after unstacking. Those are filled with na_value in the
    # object-dtype frame the test compares with, and with None when the nested result is cast to object.
    "test_unstack": [(index, NA_IS_NONE) for index in ("index1", "index2", "index3")],
}
"""Suite tests that must fail only for some parameter ids, for parameters that are not plain values:
name -> [(id, reason), ...], where each entry applies to the tests whose id includes ``id``."""


def pytest_collection_modifyitems(items):
    """Mark the pandas conformance tests that cannot pass for nested columns as xfail.

    Adding markers here rather than overriding the tests keeps their
    parametrization intact.
    """
    for item in items:
        if "test_nested_pandas_extension_suite.py" not in item.nodeid:
            continue
        name = getattr(item, "originalname", None) or item.name
        if name in XFAIL_STRICT:
            item.add_marker(pytest.mark.xfail(reason=XFAIL_STRICT[name], strict=True))
        elif name in XFAIL_NO_RUN:
            item.add_marker(pytest.mark.xfail(reason=XFAIL_NO_RUN[name], run=False))
        elif name in XFAIL_FOR_PARAMS:
            params = getattr(getattr(item, "callspec", None), "params", {})
            for match, reason in XFAIL_FOR_PARAMS[name]:
                if all(params.get(param) == value for param, value in match.items()):
                    item.add_marker(pytest.mark.xfail(reason=reason, strict=True))
        elif name in XFAIL_FOR_IDS:
            ids = item.callspec.id.split("-")
            for param_id, reason in XFAIL_FOR_IDS[name]:
                if param_id in ids:
                    item.add_marker(pytest.mark.xfail(reason=reason, strict=True))


# Fixtures with the names and semantics of pandas/tests/extension/conftest.py #


def nested_df(value: int) -> pd.DataFrame:
    """A distinct nested dataframe for an integer, used to build fixture data."""
    n = value % 3 + 1
    return pd.DataFrame({"a": [value + i for i in range(n)], "b": [value + i / 10 for i in range(n)]})


@pytest.fixture
def dtype():
    """The dtype the pandas suite is run against."""
    return NestedDtype.from_columns({"a": pa.int64(), "b": pa.float64()})


@pytest.fixture
def data(dtype):
    """Length-10 array without missing values, where data[0] != data[1], as the pandas suite expects."""
    return NestedExtensionArray.from_sequence([nested_df(i) for i in range(10)], dtype=dtype)


@pytest.fixture
def data_for_twos(dtype):
    """Length-100 array where every element is 2; only meaningful for numeric dtypes."""
    pytest.skip(f"{dtype} is not a numeric dtype")


@pytest.fixture
def data_missing(dtype):
    """Length-2 array of [missing, valid]."""
    return NestedExtensionArray.from_sequence([None, nested_df(1)], dtype=dtype)


@pytest.fixture(params=["data", "data_missing"])
def all_data(request, data, data_missing):
    """Parametrized fixture giving both ``data`` and ``data_missing``."""
    if request.param == "data":
        return data
    return data_missing


@pytest.fixture
def data_repeated(data):
    """Generator yielding ``data`` repeatedly."""

    def gen(count):
        for _ in range(count):
            yield data

    return gen


@pytest.fixture
def data_for_sorting():
    """Length-3 array with a known ordering; nested dataframes have none."""
    pytest.skip("nested dataframes have no ordering")


@pytest.fixture
def data_missing_for_sorting():
    """Length-3 array with a known ordering and a missing value; nested dataframes have no ordering."""
    pytest.skip("nested dataframes have no ordering")


@pytest.fixture
def na_cmp():
    """Binary operator comparing two NA values.

    Not ``operator.is_``: a missing element is read back as ``None`` while ``NestedDtype.na_value``
    is ``pd.NA``.
    """
    return lambda left, right: is_scalar(left) and is_scalar(right) and pd.isna(left) and pd.isna(right)


@pytest.fixture
def na_value(dtype):
    """The scalar missing value for the dtype."""
    return dtype.na_value


@pytest.fixture
def data_for_grouping():
    """Data for grouping tests; requires hashable values, which nested dataframes are not."""
    pytest.skip("nested dataframes are not hashable, so they cannot be grouped")


@pytest.fixture(params=[True, False])
def box_in_series(request):
    """Whether to box the data in a Series."""
    return request.param


@pytest.fixture(params=[True, False])
def as_frame(request):
    """Whether to convert to a DataFrame."""
    return request.param


@pytest.fixture(params=[True, False])
def as_series(request):
    """Whether to convert to a Series."""
    return request.param


@pytest.fixture(params=[True, False])
def use_numpy(request):
    """Whether to use numpy functions rather than pandas methods."""
    return request.param


@pytest.fixture(params=["ffill", "bfill"])
def fillna_method(request):
    """Method parameter for fillna tests."""
    return request.param


@pytest.fixture(params=[True, False])
def as_array(request):
    """Whether to convert to an ExtensionArray."""
    return request.param


@pytest.fixture
def invalid_scalar(data):
    """A scalar that cannot be held by this extension array."""
    return object.__new__(object)


# Fixtures with the names and semantics of pandas/conftest.py #


@pytest.fixture(params=[True, False])
def skipna(request):
    """Boolean skipna parameter."""
    return request.param


@pytest.fixture(params=[True, False])
def ascending(request):
    """Boolean ascending parameter."""
    return request.param


@pytest.fixture(params=[True, False])
def dropna(request):
    """Boolean dropna parameter."""
    return request.param


@pytest.fixture(params=[None, "ignore"])
def na_action(request):
    """na_action parameter for map."""
    return request.param


@pytest.fixture(params=[None, lambda x: x])
def sort_by_key(request):
    """Key parameter for sort_values."""
    return request.param


@pytest.fixture
def using_nan_is_na() -> bool:
    """Whether pandas treats NaN as missing for nullable dtypes."""
    try:
        return bool(pd.get_option("mode.nan_is_na"))
    except (pd.errors.OptionError, KeyError):
        return True
