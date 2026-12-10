"""Run pandas' extension array conformance suite against NestedExtensionArray.

The suites live in ``pandas.tests.extension.base`` and are driven by the
fixtures in ``conftest.py``. Suites that make no sense for nested columns are
left out entirely: arithmetic, comparison and unary ops, reductions and
accumulations (a nested dataframe is not a numeric scalar), groupby (nested
dataframes are not hashable) and parsing (nested columns are not read from CSV).

Within the included suites, tests whose assertions compare elements with
``==`` are overridden below with the same logic using
``pandas.testing.assert_frame_equal``, because an element is a DataFrame and
``==`` on it is elementwise. Tests that cannot pass for nested columns are
marked xfail from ``conftest.py``, which lists the reasons.
"""

import numpy as np
import pandas as pd
import pandas._testing as tm
import pytest
from pandas.tests.extension import base


def assert_nested_equal(left, right) -> None:
    """Assert two elements (nested dataframes) are equal."""
    tm.assert_frame_equal(left, right)


def assert_nested_not_equal(left, right) -> None:
    """Assert two elements (nested dataframes) differ."""
    assert not left.equals(right)


class TestDtype(base.BaseDtypeTests):
    """The ExtensionDtype interface: name, kind, string construction, equality, registry."""


class TestConstructors(base.BaseConstructorsTests):
    """Constructing Series and DataFrames from the array, dtype strings and scalars."""


class TestGetitem(base.BaseGetitemTests):
    """Indexing, slicing, take and iteration."""

    def test_get(self, data):
        """Series.get with scalar, list and slice keys."""
        s = pd.Series(data, index=[2 * i for i in range(len(data))])
        assert_nested_equal(s.get(4), s.iloc[2])

        result = s.get([4, 6])
        expected = s.iloc[[2, 3]]
        tm.assert_series_equal(result, expected)

        result = s.get(slice(2))
        expected = s.iloc[[0, 1]]
        tm.assert_series_equal(result, expected)

        assert s.get(-1) is None
        assert s.get(s.index.max() + 1) is None

        s = pd.Series(data[:6], index=list("abcdef"))
        assert_nested_equal(s.get("c"), s.iloc[2])

        result = s.get(slice("b", "d"))
        expected = s.iloc[[1, 2, 3]]
        tm.assert_series_equal(result, expected)

        result = s.get("Z")
        assert result is None

        # As of 3.0, getitem with int keys treats them as labels
        assert s.get(4) is None
        assert s.get(-1) is None
        assert s.get(len(s)) is None

        s = pd.Series(data)
        with tm.assert_produces_warning(None):
            s2 = s[::2]
        assert s2.get(1) is None

    def test_take_sequence(self, data):
        """Series positional take with a list."""
        result = pd.Series(data)[[0, 1, 3]]
        assert_nested_equal(result.iloc[0], data[0])
        assert_nested_equal(result.iloc[1], data[1])
        assert_nested_equal(result.iloc[2], data[3])

    def test_take(self, data, na_value, na_cmp):
        """Array take with and without allow_fill."""
        result = data.take([0, -1])
        assert result.dtype == data.dtype
        assert_nested_equal(result[0], data[0])
        assert_nested_equal(result[1], data[-1])

        result = data.take([0, -1], allow_fill=True, fill_value=na_value)
        assert_nested_equal(result[0], data[0])
        assert na_cmp(result[1], na_value)

        with pytest.raises(IndexError, match="out of bounds"):
            data.take([len(data) + 1])

    def test_item(self, data):
        """Series.item on a length-1 Series."""
        s = pd.Series(data)
        result = s[:1].item()
        assert_nested_equal(result, data[0])

        msg = "can only convert an array of size 1 to a Python scalar"
        with pytest.raises(ValueError, match=msg):
            s[:0].item()
        with pytest.raises(ValueError, match=msg):
            s.item()

    # ExtensionArray.item() and its suite tests were added in a pandas 3.0 patch release, so these
    # two overrides are only run where the base suite defines them.
    @pytest.mark.skipif(
        not hasattr(base.BaseGetitemTests, "test_array_item"), reason="ExtensionArray.item not in this pandas"
    )
    def test_array_item(self, data):
        """Array.item on a length-1 array."""
        arr = data[:1]
        assert_nested_equal(arr.item(), data[0])

        msg = "can only convert an array of size 1 to a Python scalar"
        with pytest.raises(ValueError, match=msg):
            data[:2].item()
        with pytest.raises(ValueError, match=msg):
            data[:0].item()

    @pytest.mark.skipif(
        not hasattr(base.BaseGetitemTests, "test_array_item_with_index"),
        reason="ExtensionArray.item not in this pandas",
    )
    def test_array_item_with_index(self, data):
        """Array.item with an index."""
        assert_nested_equal(data.item(0), data[0])
        assert_nested_equal(data.item(-1), data[-1])

        with tm.external_error_raised(IndexError):
            data.item(len(data))

        msg = "index must be an integer"
        with pytest.raises(TypeError, match=msg):
            data.item([0])


class TestSetitem(base.BaseSetitemTests):
    """Assignment with scalars, sequences, masks and indexers."""

    def test_is_immutable(self, data):
        """The array is mutable."""
        assert not data.dtype._is_immutable
        data[0] = data[1]
        assert_nested_equal(data[0], data[1])

    def test_setitem_scalar_series(self, data, box_in_series):
        """Assigning one element to one position."""
        if box_in_series:
            data = pd.Series(data)
        data[0] = data[1]
        assert_nested_equal(data[0], data[1])

    def test_setitem_loc_scalar_mixed(self, data):
        """Assigning one element with loc in a frame of mixed dtypes."""
        df = pd.DataFrame({"A": np.arange(len(data)), "B": data})
        df.loc[0, "B"] = data[1]
        assert_nested_equal(df.loc[0, "B"], data[1])

    def test_setitem_loc_scalar_single(self, data):
        """Assigning one element with loc to a new row of a single-column frame."""
        df = pd.DataFrame({"B": data})
        df.loc[10, "B"] = data[1]
        assert_nested_equal(df.loc[10, "B"], data[1])

    def test_setitem_loc_scalar_multiple_homogoneous(self, data):
        """Assigning one element with loc to a new row of a frame of nested columns."""
        df = pd.DataFrame({"A": data, "B": data})
        df.loc[10, "B"] = data[1]
        assert_nested_equal(df.loc[10, "B"], data[1])

    def test_setitem_sequence(self, data, box_in_series):
        """Assigning a sequence of elements to integer positions."""
        if box_in_series:
            data = pd.Series(data)
        original = data.copy()
        data[[0, 1]] = [data[1], data[0]]
        assert_nested_equal(data[0], original[1])
        assert_nested_equal(data[1], original[0])

    def test_setitem_sequence_broadcasts(self, data, box_in_series):
        """Broadcasting one element to several positions."""
        if box_in_series:
            data = pd.Series(data)
        data[[0, 1]] = data[2]
        assert_nested_equal(data[0], data[2])
        assert_nested_equal(data[1], data[2])

    @pytest.mark.parametrize("as_callable", [True, False])
    @pytest.mark.parametrize("setter", ["loc", None])
    def test_setitem_mask_aligned(self, data, as_callable, setter):
        """Assigning with an aligned boolean Series mask."""
        ser = pd.Series(data)
        mask = np.zeros(len(data), dtype=bool)
        mask[:2] = True

        mask2 = (lambda x: mask) if as_callable else mask
        target = getattr(ser, setter) if setter else ser

        target[mask2] = data[5:7]

        ser[mask2] = data[5:7]
        assert_nested_equal(ser[0], data[5])
        assert_nested_equal(ser[1], data[6])

    def test_setitem_mask_boolean_array_with_na(self, data, box_in_series):
        """Assigning with a nullable boolean mask, where NA counts as False."""
        mask = pd.array(np.zeros(data.shape, dtype="bool"), dtype="boolean")
        mask[:3] = True
        mask[3:5] = pd.NA

        if box_in_series:
            data = pd.Series(data)

        data[mask] = data[0]

        for i in range(3):
            assert_nested_equal(data[i], data[0])

    def test_setitem_2d_values(self, data):
        """Assigning the 2-d object array of a frame's values to rows of the frame."""
        original = data.copy()
        df = pd.DataFrame({"a": data, "b": data})
        df.loc[[0, 1], :] = df.loc[[1, 0], :].values
        for value in df.loc[0, :]:
            assert_nested_equal(value, original[1])
        for value in df.loc[1, :]:
            assert_nested_equal(value, original[0])


class TestInterface(base.BaseInterfaceTests):
    """The ExtensionArray interface: len, ndim, nbytes, isna, copy, array conversion."""

    def test_array_interface(self, data):
        """np.array of the extension array."""
        result = np.array(data)
        assert_nested_equal(result[0], data[0])

        result = np.array(data, dtype=object)
        expected = np.empty(len(data), dtype=object)
        expected[:] = list(data)
        tm.assert_numpy_array_equal(result, expected)

    def test_copy(self, data):
        """copy gives an independent array."""
        assert_nested_not_equal(data[0], data[1])
        result = data.copy()
        data[1] = data[0]
        assert_nested_not_equal(result[1], result[0])

    def test_tolist(self, data):
        """tolist gives the elements."""
        result = data.tolist()
        expected = list(data)
        assert isinstance(result, list)
        assert len(result) == len(expected)
        for left, right in zip(result, expected, strict=True):
            assert_nested_equal(left, right)


class TestMethods(base.BaseMethodsTests):
    """General methods: shift, fillna, unique, factorize, where, insert and friends."""

    def test_map(self, data_missing, na_action):
        """map with the identity gives the same elements."""
        result = data_missing.map(lambda x: x, na_action=na_action)
        if isinstance(result, type(data_missing)):
            # pandas 3.1+ keeps the extension dtype
            tm.assert_extension_array_equal(result, data_missing)
        else:
            # pandas 3.0 gives an object array, which its asserters cannot compare when it holds pd.NA
            # next to DataFrames
            assert isinstance(result, np.ndarray) and result.dtype == object and result.shape == (2,)
            assert result[0] is pd.NA
            assert_nested_equal(result[1], data_missing[1])

    def test_shift_0_periods(self, data):
        """shift(0) returns a copy, not the same object."""
        result = data.shift(0)
        assert_nested_not_equal(data[0], data[1])
        data[0] = data[1]
        assert_nested_not_equal(result[0], result[1])

    def test_where_series(self, data, na_value, as_frame):
        """Series.where with a boolean condition, and with `other`."""
        assert_nested_not_equal(data[0], data[1])
        cls = type(data)
        a, b = data[:2]

        orig = pd.Series(cls._from_sequence([a, a, b, b], dtype=data.dtype))
        ser = orig.copy()
        cond = np.array([True, True, False, False])

        if as_frame:
            ser = ser.to_frame(name="a")
            cond = cond.reshape(-1, 1)

        result = ser.where(cond)
        expected = pd.Series(cls._from_sequence([a, a, na_value, na_value], dtype=data.dtype))

        if as_frame:
            expected = expected.to_frame(name="a")
        tm.assert_equal(result, expected)

        ser.mask(~cond, inplace=True)
        tm.assert_equal(ser, expected)

        # array other
        ser = orig.copy()
        if as_frame:
            ser = ser.to_frame(name="a")
        cond = np.array([True, False, True, True])
        other = cls._from_sequence([a, b, a, b], dtype=data.dtype)
        if as_frame:
            other = pd.DataFrame({"a": other})
            cond = pd.DataFrame({"a": cond})
        result = ser.where(cond, other)
        expected = pd.Series(cls._from_sequence([a, b, b, b], dtype=data.dtype))
        if as_frame:
            expected = expected.to_frame(name="a")
        tm.assert_equal(result, expected)

        ser.mask(~cond, other, inplace=True)
        tm.assert_equal(ser, expected)


class TestMissing(base.BaseMissingTests):
    """Missing value handling: isna, dropna, fillna."""

    def test_fillna_readonly(self, data_missing):
        """fillna on a read-only array gives a filled copy and leaves the array untouched."""
        data = data_missing.copy()
        data._readonly = True

        result = data.fillna(data_missing[1])
        assert_nested_equal(result[0], data_missing[1])
        tm.assert_extension_array_equal(data, data_missing)

        # pandas 3.0 has no _honors_copy_keyword hook, and always expects the copy keyword to be honored
        if getattr(self, "_honors_copy_keyword", lambda data: True)(data_missing):
            with pytest.raises(ValueError, match="Cannot modify read-only array"):
                data.fillna(data_missing[1], copy=False)
            tm.assert_extension_array_equal(data, data_missing)


class TestPrinting(base.BasePrintingTests):
    """repr of arrays, Series and DataFrames."""


class TestReshaping(base.BaseReshapingTests):
    """concat, merge, stack, unstack, transpose and ravel."""


class TestCasting(base.BaseCastingTests):
    """astype to object, string and self."""

    def test_tolist(self, data):
        """Series.tolist gives the elements."""
        result = pd.Series(data).tolist()
        expected = list(data)
        assert len(result) == len(expected)
        for left, right in zip(result, expected, strict=True):
            assert_nested_equal(left, right)


class TestIndex(base.BaseIndexTests):
    """Holding the array in an Index."""
