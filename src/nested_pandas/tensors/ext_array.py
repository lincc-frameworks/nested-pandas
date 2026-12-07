# This code is massively adopted from pandas' ArrowExtensionArray. Pandas license is required for this code:
#
# BSD 3-Clause License
#
# Copyright (c) 2008-2011, AQR Capital Management, LLC, Lambda Foundry, Inc. and PyData Development Team
# All rights reserved.
#
# Copyright (c) 2011-2024, Open source contributors.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice, this
#   list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
#
# * Neither the name of the copyright holder nor the names of its
#   contributors may be used to endorse or promote products derived from
#   this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"""Pandas extension array for fixed-shape tensor columns."""

from __future__ import annotations  # Self in Python 3.10

import operator
from collections.abc import Callable, Iterator, Sequence
from typing import Any, cast

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
from numpy.typing import DTypeLike
from pandas import Index
from pandas._typing import InterpolateOptions
from pandas.api.extensions import no_default
from pandas.api.types import (
    is_bool,
    is_bool_dtype,
    is_complex,
    is_list_like,
    is_number,
    is_numeric_dtype,
    is_scalar,
    pandas_dtype,
)
from pandas.core.arraylike import OpsMixin  # type: ignore[attr-defined]
from pandas.core.arrays import ArrowExtensionArray, ExtensionArray  # type: ignore[attr-defined]
from pandas.core.indexers import (  # type: ignore[attr-defined]
    check_array_indexer,
    unpack_tuple_and_ellipses,
    validate_indices,
)

from nested_pandas.series.utils import replace_with_mask
from nested_pandas.tensors.dtype import TensorDtype

__all__ = ["TensorExtensionArray"]


TENSOR_FORMATTING_MAX_ELEMENTS = 12
"""Tensors with more elements than this show a shape/dtype descriptor instead of their values in reprs"""

MIN_ELEMENTS_PER_PIECE = 2**16
"""Smallest average number of tensor elements per piece for which elementwise operations on chunked
arrays are computed piece by piece. With smaller pieces the overhead of each piece, tens of microseconds,
exceeds the cost of copying the chunks into one block, so they are combined first."""

NUMERIC_AND_BOOLEAN_KINDS = "biuf"
"""Kinds of the numpy dtypes that tensors can be computed with: booleans, integers and floats. Complex
numbers are left out because arrow has no type to store the result in."""

COMPARISON_AND_LOGICAL_UFUNCS = frozenset(
    {
        np.equal,
        np.not_equal,
        np.less,
        np.less_equal,
        np.greater,
        np.greater_equal,
        np.logical_and,
        np.logical_or,
        np.logical_xor,
        np.logical_not,
    }
)
"""Comparison and logical ufuncs, which raise like the comparison and logical operators do"""


def _tensor_descriptor(value: np.ndarray) -> str:
    """Short description of a tensor for reprs, e.g. '[64×64] float32'."""
    return f"[{'×'.join(str(size) for size in value.shape)}] {value.dtype}"


def _format_tensor(value: Any) -> str:
    """Format a single tensor (or missing value) for Series and DataFrame text reprs.

    Small tensors show all their values, larger ones only a shape and dtype
    descriptor. Values are formatted via ``tolist()`` rather than
    ``np.array2string`` so that every row of a column uses the same style,
    with no alignment padding or per-tensor switching to scientific notation.
    """
    if _is_na(value):
        return str(pd.NA)
    if value.size > TENSOR_FORMATTING_MAX_ELEMENTS:
        return _tensor_descriptor(value)
    return str(value.tolist())


def _is_na(value: Any) -> bool:
    """Whether a value represents a missing tensor: a missing scalar such as None or pd.NA, or a null
    pyarrow scalar.

    A tensor is an ndarray, for which ``pd.isna()`` is elementwise, so only scalars are asked.
    """
    if isinstance(value, pa.Scalar):
        return not value.is_valid
    return is_scalar(value) and bool(pd.isna(value))


def _numpy_value_dtype(dtype: TensorDtype) -> np.dtype:
    """Numpy dtype of the tensor elements."""
    return np.dtype(dtype.value_type.to_pandas_dtype())


def _normalize_dtype(dtype: Any) -> TensorDtype | None:
    """Convert the supported dtype spellings to TensorDtype, passing None through."""
    if dtype is None or isinstance(dtype, TensorDtype):
        return dtype
    if isinstance(dtype, pa.FixedShapeTensorType | pd.ArrowDtype):
        return TensorDtype(dtype)
    if isinstance(dtype, str):
        pd_dtype = pandas_dtype(dtype)
        if isinstance(pd_dtype, TensorDtype):
            return pd_dtype
    raise TypeError(
        "Expected TensorDtype, pa.FixedShapeTensorType, pd.ArrowDtype of a tensor type or a tensor dtype "
        f"string, got {dtype!r}"
    )


def _wrap_storage(storage: pa.ChunkedArray, dtype: TensorDtype) -> pa.ChunkedArray:
    """Cast fixed_size_list storage to the dtype's storage type and wrap it as the tensor type."""
    if storage.type != dtype.storage_type:
        if storage.type.list_size != dtype.size:
            raise ValueError(
                f"Cannot convert tensors of {storage.type.list_size} elements to {dtype}, "
                f"which has {dtype.size} elements"
            )
        storage = storage.cast(dtype.storage_type)
    pa_type = dtype.pyarrow_dtype
    chunks = [pa.ExtensionArray.from_storage(pa_type, chunk) for chunk in storage.iterchunks()]
    return pa.chunked_array(chunks, type=pa_type)


def _check_no_missing_elements(array: pa.ChunkedArray, dtype: TensorDtype) -> None:
    """Reject missing elements inside present tensors, unless the tensors are floating point.

    Only arrow input can carry them. Float tensors read them as NaN, but no
    other value type has a missing value, and silently widening to float
    would change the dtype. Elements under missing tensors are ignored,
    since pyarrow leaves nulls there when building from Python lists.
    """
    if pa.types.is_floating(dtype.value_type):
        return
    for chunk in array.iterchunks():
        storage = chunk.storage
        # .values is the whole child array, whose null count arrow caches, so this is free when there
        # are no nulls at all. .flatten() is the elements of the present tensors only, but copies.
        if storage.values.null_count > 0 and storage.flatten().null_count > 0:
            raise ValueError(
                f"Tensors of {dtype} cannot have missing elements, only whole tensors can be missing. "
                "Use a floating point value type to read missing elements as NaN."
            )


def _tensor_scalar_to_numpy(scalar: pa.FixedShapeTensorScalar) -> np.ndarray:
    """Read-only zero-copy numpy view of a valid fixed_shape_tensor scalar.

    ``scalar.value`` is the fixed_size_list storage scalar, whose ``values``
    are a slice of the flat child array. Unlike ``scalar.to_numpy()``, which
    raises for tensors with missing elements, this gives them as NaN. Only
    float tensors can have them, see ``_check_no_missing_elements``.
    """
    return np.asarray(scalar.value.values).reshape(tuple(scalar.type.shape))


def _tensor_to_flat(value: Any, dtype: TensorDtype) -> np.ndarray:
    """Validate a single tensor against the dtype and return its values flattened in C order.

    ``value`` is a ``fixed_shape_tensor`` scalar, its ``fixed_size_list``
    storage scalar, or anything ``np.asarray()`` accepts. The pyarrow scalars
    already hold their values flat, so those are viewed without a copy.
    """
    if isinstance(value, pa.FixedShapeTensorScalar):
        if tuple(value.type.shape) != dtype.shape:
            raise ValueError(f"Expected a tensor of shape {dtype.shape}, got shape {tuple(value.type.shape)}")
        return np.asarray(value.value.values)
    if isinstance(value, pa.FixedSizeListScalar):
        if value.type.list_size != dtype.size:
            raise ValueError(
                f"Expected a tensor of {dtype.size} elements, got a list of {value.type.list_size}"
            )
        return np.asarray(value.values)
    array = np.asarray(value)
    if array.shape != dtype.shape:
        raise ValueError(f"Expected a tensor of shape {dtype.shape}, got shape {array.shape}")
    return np.ascontiguousarray(array).reshape(-1)


class TensorExtensionArray(OpsMixin, ExtensionArray):
    """Pandas extension array for fixed-shape tensors

    Every element is a numpy array of the same shape and element type, stored
    as a pyarrow ``fixed_shape_tensor`` extension array. Scalar access and
    :meth:`to_stack` return read-only numpy views over the arrow buffers
    whenever possible, so no data is copied.

    The arithmetic operators, the unary operators ``-``, ``+`` and ``abs``,
    and numpy ufuncs apply tensor by tensor, with numpy broadcasting against
    the other operand, see :meth:`_arith_method` and :meth:`__array_ufunc__`.
    Comparison and logical operators are not defined and raise ``TypeError``.

    Parameters
    ----------
    values : pyarrow.Array or pyarrow.ChunkedArray
        The array to be wrapped. Either a ``fixed_shape_tensor`` extension
        array, or its ``fixed_size_list`` storage array, in which case
        ``dtype`` is required.
    dtype : TensorDtype, optional
        The dtype of the array. Required when ``values`` is a storage array,
        which is cast to it. For a tensor array it must match ``values.type``
        if given; use :meth:`astype` to cast.

    Raises
    ------
    TypeError
        If ``values`` is not a pyarrow array.
    ValueError
        If ``values`` is neither a tensor nor a fixed_size_list array, if it
        is a fixed_size_list array and ``dtype`` is not given, if it is a
        tensor array and ``dtype`` does not match its type, or if tensors of
        a non-floating value type have missing elements.
    """

    # Constructor and initialized attributes #

    _pa_array: pa.ChunkedArray
    _dtype: TensorDtype

    # Above ExtensionArray (1000) and below Index (2000), so that an operation with another extension array
    # on the left, such as a pandas ArrowExtensionArray of per-row scalars times this array, is deferred to
    # this class instead of failing in the other array's operator, which has no tensor kernels.
    __pandas_priority__ = 1500

    def __init__(self, values: pa.Array | pa.ChunkedArray, *, dtype: TensorDtype | None = None) -> None:
        if isinstance(values, pa.Array):
            values = pa.chunked_array([values])
        if not isinstance(values, pa.ChunkedArray):
            raise TypeError(f"values must be a pyarrow Array or ChunkedArray, got {type(values)}")
        dtype = _normalize_dtype(dtype)

        if isinstance(values.type, pa.FixedShapeTensorType):
            # Rejects non-identity permutations
            values_dtype = TensorDtype(values.type)
            if dtype is None:
                dtype = values_dtype
            elif dtype != values_dtype:
                raise ValueError(
                    f"dtype {dtype} does not match the type of values, {values_dtype}. Use astype() to "
                    "cast, or construct from the fixed_size_list storage array with the dtype."
                )
            # pyarrow compares tensor types with and without an identity permutation equal, but we
            # want the stored array to have exactly the dtype's type, so drop the permutation
            if values.type.permutation is not None:
                values = _wrap_storage(values.cast(values.type.storage_type), dtype)
        elif pa.types.is_fixed_size_list(values.type):
            if dtype is None:
                raise ValueError("dtype is required when constructing from a fixed_size_list storage array")
            values = _wrap_storage(values, dtype)
        else:
            raise ValueError(
                f"values must be a fixed_shape_tensor or fixed_size_list array, got type {values.type}"
            )

        _check_no_missing_elements(values, dtype)
        self._pa_array = values
        self._dtype = dtype

    # End of Constructor and initialized attributes #

    # ExtensionArray overrides #

    @classmethod
    def _from_sequence(cls, scalars, *, dtype=None, copy: bool = False) -> Self:  # type: ignore[name-defined] # noqa: F821
        """Construct a TensorExtensionArray from a sequence of scalars.

        Parameters
        ----------
        scalars : Sequence
            The sequence of scalars: numpy arrays (or anything convertible to
            them) of the tensor shape, None, pd.NA, or pyarrow scalars. A
            numpy array of shape ``(n, *shape)`` is accepted as a stack, and
            a pyarrow or pandas arrow array of the tensor or storage type is
            wrapped directly.
        dtype : TensorDtype, pa.FixedShapeTensorType, pd.ArrowDtype or str, optional
            dtype of the resulting array. Inferred from the first non-missing
            element if not given.
        copy : bool, default False
            Whether to copy a numpy stack, see :meth:`from_stack`. Any other
            input is either converted into new arrow memory or already arrow.
        """
        dtype = _normalize_dtype(dtype)

        if isinstance(scalars, cls):
            if dtype is None or dtype == scalars.dtype:
                return scalars
            return scalars.astype(dtype)
        if isinstance(scalars, ArrowExtensionArray):
            # E.g. Series.astype(TensorDtype) from an ArrowDtype of the tensor or its storage type
            scalars = scalars._pa_array
        if isinstance(scalars, pa.Array | pa.ChunkedArray):
            if pa.types.is_null(scalars.type):
                # An all-missing column of no particular type, e.g. an empty dask meta
                scalars = [None] * len(scalars)
            else:
                return cls(scalars, dtype=dtype)
        if isinstance(scalars, np.ndarray) and scalars.dtype != np.object_ and scalars.ndim >= 2:
            if dtype is not None and scalars.ndim == dtype.ndim:
                # A single tensor (possibly of the wrong shape, which is reported below), e.g. pandas
                # broadcasting a "scalar", rather than a stack of them
                scalars = [scalars]
            else:
                return cls.from_stack(scalars, dtype=dtype, copy=copy)

        scalars = list(scalars)
        mask = np.array([_is_na(value) for value in scalars], dtype=bool)

        if dtype is None:
            first = next((value for value, na in zip(scalars, mask, strict=True) if not na), None)
            if first is None:
                raise ValueError("Cannot infer TensorDtype from a sequence without non-missing values")
            if isinstance(first, pa.FixedShapeTensorScalar):
                first = _tensor_scalar_to_numpy(first)
            first = np.asarray(first)
            dtype = TensorDtype(pa.fixed_shape_tensor(pa.from_numpy_dtype(first.dtype), list(first.shape)))

        np_value_dtype = _numpy_value_dtype(dtype)
        flats = [
            np.zeros(dtype.size, dtype=np_value_dtype) if na else _tensor_to_flat(value, dtype)
            for value, na in zip(scalars, mask, strict=True)
        ]
        values = np.concatenate(flats) if flats else np.empty(0, dtype=np_value_dtype)
        storage = pa.FixedSizeListArray.from_arrays(
            pa.array(values, type=dtype.value_type),
            dtype.size,
            mask=pa.array(mask) if mask.any() else None,
        )
        return cls(storage, dtype=dtype)

    # Tricky to implement but required by things like pd.read_csv
    @classmethod
    def _from_sequence_of_strings(cls, strings, dtype, *, copy: bool = False) -> Self:  # type: ignore[name-defined, misc] # noqa: F821
        return super()._from_sequence_of_strings(strings, dtype=dtype, copy=copy)  # type: ignore[misc]

    # We do not implement it, tensors are not hashable so they cannot be factorized
    @classmethod
    def _from_factorized(cls, values, original):
        return super()._from_factorized(values, original)

    def __getitem__(self, item: ScalarIndexer) -> Self | np.ndarray:  # type: ignore[name-defined, override] # noqa: F821
        item = check_array_indexer(self, item)

        if isinstance(item, np.ndarray):
            if len(item) == 0:
                pa_array = pa.chunked_array([], type=self.dtype.pyarrow_dtype)
            elif item.dtype.kind in "iu":
                pa_array = self._pa_array.take(pa.array(item))
            elif item.dtype.kind == "b":
                pa_array = self._pa_array.filter(pa.array(item))
            else:  # pragma: no cover
                # It should be covered by check_array_indexer above
                raise IndexError("Only integers, slices and integer or boolean arrays are valid indices.")
            return self._wrap_result(pa_array)

        if isinstance(item, tuple):
            item = unpack_tuple_and_ellipses(item)

        if item is Ellipsis:
            item = slice(None)

        if not isinstance(item, int | np.integer | slice):
            raise IndexError(
                "only integers, slices (`:`), ellipsis (`...`), numpy.newaxis (`None`) and integer or "
                "boolean arrays are valid indices"
            )

        scalar_or_array = self._pa_array[item]
        if isinstance(scalar_or_array, pa.Scalar):
            return self._scalar_to_numpy(scalar_or_array)
        # Logically, it must be a pa.ChunkedArray if it is not a scalar
        return self._wrap_result(cast(pa.ChunkedArray, scalar_or_array))

    def _wrap_result(self, pa_array: pa.ChunkedArray) -> Self:  # type: ignore[name-defined] # noqa: F821
        """Wrap a selection from this array, carrying over the dtype and the read-only flag."""
        result = type(self)(pa_array, dtype=self.dtype)
        result._readonly = self._readonly
        return result

    def __setitem__(self, key, value) -> None:
        if self._readonly:
            raise ValueError("Cannot modify read-only array")

        key = check_array_indexer(self, key)

        if isinstance(key, tuple):
            key = unpack_tuple_and_ellipses(key)

        if not isinstance(key, np.ndarray):
            np_mask = np.zeros(len(self), dtype=np.bool_)
            np_mask[key] = True
            key = np_mask

        if len(key) == 0:
            return

        # For integer keys, `value_index` maps each set position (in mask order) to the element
        # of a sequence `value` to take, so that duplicate keys follow numpy: the last one wins.
        value_index: np.ndarray | None = None
        if key.dtype.kind in "iu":
            key = np.where(key < 0, key + len(self), key)
            if key.min() < 0 or key.max() >= len(self):
                raise IndexError("index out of bounds")
            _, last_reversed = np.unique(key[::-1], return_index=True)
            value_index = len(key) - 1 - last_reversed
            np_mask = np.zeros(len(self), dtype=np.bool_)
            np_mask[key] = True
            pa_mask = pa.array(np_mask)
            n_values = len(key)
        elif key.dtype.kind == "b":
            pa_mask = pa.array(key)
            n_values = int(key.sum())
        # Should be covered by check_array_indexer
        else:  # pragma: no cover
            raise IndexError("Only integers, slices and integer or boolean arrays are valid indices.")

        n_set = pc.sum(pa_mask).as_py() or 0

        # When nothing is selected, e.g. by an empty slice or an all-False mask, we still validate
        # the value, but return before pa.repeat() and replace_with_mask(), which need elements.
        if self._is_scalar_value(value):
            # Our replace_with_mask implementation doesn't work with scalars, so broadcast
            scalar = self._scalar_storage(value)
            if n_set == 0:
                return
            value_storage: pa.Array | pa.ChunkedArray = pa.repeat(scalar, n_set)
        else:
            value_storage = type(self)._from_sequence(value, dtype=self.dtype).storage
            if len(value_storage) != n_values:
                raise ValueError(
                    f"Cannot set {n_values} elements from a sequence of length {len(value_storage)}"
                )
            if n_set == 0:
                return
            if value_index is not None:
                value_storage = value_storage.take(value_index)

        # pa.compute.replace_with_mask() and if_else() have no kernels for the extension type,
        # so we work on the fixed_size_list storage and wrap it back.
        storage = replace_with_mask(self.storage, pa_mask, value_storage)
        self._pa_array = _wrap_storage(storage, self.dtype)

    def _where(self, mask: np.ndarray, value: Any) -> Self:  # type: ignore[name-defined] # noqa: F821
        """Analogue to ``np.where(mask, self, value)``, see :meth:`_rows_for_mask` for ``value``."""
        result = self.copy()
        result[~mask] = self._rows_for_mask(value, ~mask)
        return result

    def _putmask(self, mask: np.ndarray, value: Any) -> None:
        """Analogue to ``np.putmask(self, mask, value)``, see :meth:`_rows_for_mask` for ``value``."""
        self[mask] = self._rows_for_mask(value, mask)

    def _rows_for_mask(self, value: Any, mask: np.ndarray) -> Any:
        """The ``value`` of ``_where`` or ``_putmask`` for the rows selected by ``mask``.

        pandas lines a list-like ``value`` up against the rows and takes the
        selected ones. A list of tensors becomes a numpy stack with one more
        dimension than the tensors, and a stack of a single tensor is
        broadcast to every selected row, as pandas does for a length-1 list.
        A single tensor, or a missing value, is used for every selected row.
        """
        if self._is_scalar_value(value) or not is_list_like(value):
            return value
        if isinstance(value, list | tuple):
            value = type(self)._from_sequence(value, dtype=self.dtype)
        if len(value) == 1:
            return value[0]
        if len(value) != len(mask):
            raise ValueError(f"Length of values ({len(value)}) does not match length of index ({len(mask)})")
        return value[mask]

    def __len__(self) -> int:
        return len(self._pa_array)

    def __iter__(self) -> Iterator[np.ndarray | Any]:
        for scalar in self._pa_array:
            yield self._scalar_to_numpy(scalar)

    def to_numpy(
        self,
        dtype: DTypeLike | None = None,
        copy: bool = False,
        na_value: Any = no_default,
    ) -> np.ndarray:
        """Convert the extension array to a numpy object array of tensors.

        Use :meth:`to_stack` to get a single ``(n, *shape)`` numpy array instead.

        Parameters
        ----------
        dtype : None
            This parameter is left for compatibility with the base class
            method, but it is not used. dtype of the returned array is
            always an object.
        copy : bool, default False
            Whether to copy the tensors. If False, the tensors are read-only
            views over the arrow buffers.
        na_value : Any, optional
            The value to use for missing values. If not provided, pd.NA
            will be used.

        Returns
        -------
        np.ndarray
            The numpy array of np.ndarray objects.
        """
        del dtype
        if na_value is no_default:
            na_value = pd.NA

        # Hack with np.empty is the only way to force numpy to create a 1-d array of objects
        result = np.empty(shape=len(self), dtype=object)

        for i, scalar in enumerate(self._pa_array):
            value = self._scalar_to_numpy(scalar, na_value=na_value)
            if copy and isinstance(value, np.ndarray):
                value = value.copy()
            result[i] = value

        return result

    @property
    def dtype(self) -> TensorDtype:
        """ExtensionArray dtype"""
        return self._dtype

    @property
    def nbytes(self) -> int:
        """Number of bytes consumed by the data in memory."""
        return self._pa_array.nbytes

    def isna(self) -> np.ndarray:
        """Boolean NumPy array indicating if each value is missing."""
        # Fast paths adopted from ArrowExtensionArray
        null_count = self._pa_array.null_count
        if null_count == 0:
            return np.zeros(len(self), dtype=bool)
        if null_count == len(self):
            return np.ones(len(self), dtype=bool)

        return self._pa_array.is_null().to_numpy()

    @property
    def _hasna(self) -> bool:
        return self._pa_array.null_count > 0

    def astype(self, dtype, copy: bool = True):
        """Cast to a NumPy array or ExtensionArray with 'dtype'.

        Casting to another TensorDtype casts the storage, so the element type
        may change, and the shape may change as long as the number of
        elements is the same. Casting to pd.ArrowDtype gives an
        ArrowExtensionArray of the tensor type or of any type the storage can
        be cast to.

        Parameters
        ----------
        dtype : dtype or str
            Typecode or data-type to which the array is cast.
        copy : bool, default True
            Whether to copy the data, even if not necessary.

        Returns
        -------
        np.ndarray or ExtensionArray
        """
        dtype = pandas_dtype(dtype)

        if dtype == self.dtype:
            return self.copy() if copy else self

        if isinstance(dtype, TensorDtype):
            return type(self)(self.storage, dtype=dtype)

        if isinstance(dtype, pd.ArrowDtype):
            pa_type = dtype.pyarrow_dtype
            if pa_type == self.dtype.pyarrow_dtype:
                return ArrowExtensionArray(self._pa_array)
            return ArrowExtensionArray(self.storage.cast(pa_type))

        return super().astype(dtype, copy=copy)

    # We do not implement it yet, neither ArrowExtensionArray does for list arrays
    def interpolate(
        self,
        *,
        method: InterpolateOptions,
        axis: int,
        index: Index,
        limit,
        limit_direction,
        limit_area,
        copy: bool,
        **kwargs,
    ) -> Self:  # type: ignore[name-defined] # noqa: F821
        """Interpolate missing values, not implemented yet."""
        return super().interpolate(  # type: ignore[misc]
            method=method,
            axis=axis,
            index=index,
            limit=limit,
            limit_direction=limit_direction,
            limit_area=limit_area,
            copy=copy,
            **kwargs,
        )

    def take(
        self,
        indices,
        *,
        allow_fill: bool = False,
        fill_value: Any = None,
    ) -> Self:  # type: ignore[name-defined] # noqa: F821
        """
        Take elements from an array.

        Parameters
        ----------
        indices : sequence of int or one-dimensional np.ndarray of int
            Indices to be taken.
        allow_fill : bool, default False
            How to handle negative values in `indices`.

            * False: negative values in `indices` indicate positional indices
              from the right (the default). This is similar to
              :func:`numpy.take`.

            * True: negative values in `indices` indicate
              missing values. These values are set to `fill_value`. Any other
              negative values raise a ``ValueError``.

        fill_value : any, optional
            Fill value to use for NA-indices when `allow_fill` is True.
            This may be ``None``, in which case pd.NA is used.

        Returns
        -------
        TensorExtensionArray

        Raises
        ------
        IndexError
            When the indices are out of bounds for the array.
        ValueError
            When `indices` contains negative values other than ``-1``
            and `allow_fill` is True.
        """
        # Massively adopted from ArrowExtensionArray

        indices_array = np.asanyarray(indices)
        if indices_array.dtype.kind not in "iu":
            # E.g. an empty list gives a float array
            indices_array = indices_array.astype(np.int64)

        if len(self) == 0 and (indices_array >= 0).any():
            raise IndexError("cannot do a non-empty take from the empty array")
        if indices_array.size > 0 and indices_array.max() >= len(self):
            raise IndexError("out of bounds value in 'indices'.")

        if allow_fill:
            fill_mask = indices_array < 0
            if not fill_mask.any():
                # Nothing to fill
                return type(self)(self._pa_array.take(pa.array(indices_array)), dtype=self.dtype)
            validate_indices(indices_array, len(self))
            pa_indices = pa.array(indices_array, mask=fill_mask)

            # Null indices give null elements
            storage = self.storage.take(pa_indices)
            if not _is_na(fill_value):
                fill_storage = pa.repeat(self._scalar_storage(fill_value), int(fill_mask.sum()))
                storage = replace_with_mask(storage, pa.array(fill_mask), fill_storage)
            return type(self)(storage, dtype=self.dtype)

        if (indices_array < 0).any():
            if indices_array.min() < -len(self):
                raise IndexError("out of bounds value in 'indices'.")
            # Don't modify in-place
            indices_array = np.copy(indices_array)
            indices_array[indices_array < 0] += len(self)
        return type(self)(self._pa_array.take(pa.array(indices_array)), dtype=self.dtype)

    def copy(self) -> Self:  # type: ignore[name-defined] # noqa: F821
        """Return a copy of the extension array.

        This implementation returns a shallow copy of the extension array,
        because the underlying PyArrow array is immutable.
        """
        return type(self)(self._pa_array, dtype=self.dtype)

    def _formatter(self, boxed: bool = False) -> Callable[[Any], str | None]:
        if boxed:
            return _format_tensor
        return repr

    @classmethod
    def _concat_same_type(cls, to_concat: Sequence[Self]) -> Self:  # type: ignore[name-defined] # noqa: F821
        to_concat = list(to_concat)
        dtype = to_concat[0].dtype
        chunks = [chunk for ext_array in to_concat for chunk in ext_array._pa_array.iterchunks()]
        return cls(pa.chunked_array(chunks, type=dtype.pyarrow_dtype), dtype=dtype)

    def equals(self, other) -> bool:
        """
        Check equality with another TensorExtensionArray.

        Parameters
        ----------
        other : TensorExtensionArray
            The other TensorExtensionArray to compare with.

        Returns
        -------
        bool
            Whether the two arrays have the same dtype and the same values.
        """
        if not isinstance(other, type(self)):
            return False
        return self.dtype == other.dtype and self.storage.equals(other.storage)

    def dropna(self) -> Self:  # type: ignore[name-defined] # noqa: F821
        """Return a new ExtensionArray with missing tensors removed."""
        return type(self)(pc.drop_null(self._pa_array), dtype=self.dtype)

    def shift(self, periods: int = 1, fill_value: Any = None) -> Self:  # type: ignore[name-defined] # noqa: F821
        """Shift values by the desired number, filling with a tensor or with missing values.

        The base class implementation checks ``isna(fill_value)``, which is
        ambiguous for an ndarray fill value, so it is reimplemented here.

        Parameters
        ----------
        periods : int, default 1
            The number of periods to shift. Negative values shift towards the start.
        fill_value : np.ndarray, None or pd.NA, default None
            The tensor to fill the vacated positions with, or missing if None or pd.NA.

        Returns
        -------
        TensorExtensionArray
        """
        if not len(self) or periods == 0:
            return self.copy()

        n_fill = min(abs(periods), len(self))
        fill = type(self)._from_sequence([fill_value] * n_fill, dtype=self.dtype)
        parts = [fill, self[: len(self) - n_fill]] if periods > 0 else [self[n_fill:], fill]
        return self._concat_same_type(parts)

    # End of ExtensionArray overrides #

    # Additional magic methods #

    def __arrow_array__(self, type=None):  # noqa: A002
        """Convert the extension array to a PyArrow array.

        With no ``type`` this is the ``fixed_shape_tensor`` extension array,
        so ``pa.Table.from_pandas`` and Parquet preserve the tensor type.
        """
        if type is None or type == self.dtype.pyarrow_dtype:
            return self._pa_array
        if isinstance(type, pa.FixedShapeTensorType):
            return _wrap_storage(self.storage, TensorDtype(type))
        return self.storage.cast(type)

    def __array__(self, dtype=None, copy=None):
        """Convert the extension array to a numpy object array of tensors."""
        if copy is False:
            # The object array is always newly built, so a no-copy conversion cannot be honored
            raise ValueError("Unable to avoid copy while creating an array as requested.")
        return self.to_numpy(dtype=dtype, copy=bool(copy))

    # Adopted from ArrowExtensionArray
    def __getstate__(self):
        state = self.__dict__.copy()
        combined = self._pa_array.combine_chunks()
        state["_pa_array"] = pa.chunked_array([combined], type=self.dtype.pyarrow_dtype)
        return state

    # End of Additional magic methods #

    # Arithmetic #

    def _prepare_operand(self, other: Any) -> tuple[Any, np.ndarray | None]:
        """Turn the other operand of an elementwise operation into something numpy can broadcast against
        the ``(n, *shape)`` values block, with a mask of the rows it is missing in, or None.

        A TensorExtensionArray operand is returned as it is, without a mask,
        for :meth:`_apply_elementwise` to read its values and its missing
        rows chunk by chunk. A numpy operand with one more dimension than the
        tensors holds one entry per row, and any other operand applies to
        every row.

        ``other`` may be:

        - a TensorExtensionArray of the same length, applied row by row,
          with numpy broadcasting between the tensor shapes;
        - None, pd.NA, NaN or a null pyarrow scalar, which makes every row
          missing;
        - a pyarrow tensor scalar, a single tensor, or any other pyarrow
          scalar, taken as its Python value;
        - any other real number or boolean scalar, applied to every element;
        - a pyarrow array or chunked array, or a pandas extension array such
          as an arrow-backed or nullable array: of a tensor type, applied as
          a TensorExtensionArray, or of a numeric or boolean dtype, one
          scalar per row with its missing values as missing rows, see
          :meth:`_prepare_column_operand`;
        - a numpy array with one more dimension than the tensors, a stack
          of one tensor per row, which must have ``n`` rows;
        - a 1-d numpy array of length ``n`` that is not of the tensor shape,
          one scalar per row, with NaN as missing rows;
        - any other numpy array with at most as many dimensions as the
          tensors, applied to every row with numpy broadcasting from its
          trailing axes, e.g. a single tensor of the tensor shape;
        - an object array, list or tuple of tensors, converted with
          :meth:`from_sequence`.

        The operand is ``NotImplemented`` for any other kind of value, and for
        scalars and arrays that are not real numbers or booleans, such as
        strings, whether numpy, pyarrow or pandas ones, so that these give a
        ``TypeError``.

        Raises
        ------
        ValueError
            If a stack, per-row array or TensorExtensionArray does not have
            ``n`` rows, or if a numpy array cannot broadcast against the tensors.
        """
        if isinstance(other, TensorExtensionArray):
            self._check_length(len(other))
            self._check_broadcast(other.dtype.shape)
            return other, None
        if _is_na(other):
            return np.nan, np.ones(len(self), dtype=bool)
        if isinstance(other, pa.Scalar):
            if isinstance(other.type, pa.FixedShapeTensorType):
                return self._prepare_operand(_tensor_scalar_to_numpy(other))
            return self._prepare_operand(other.as_py())
        if isinstance(other, pa.Array | pa.ChunkedArray):
            other = ArrowExtensionArray(other)
        if isinstance(other, ExtensionArray):
            return self._prepare_column_operand(other)
        if is_scalar(other):
            # Only real numbers and booleans, not e.g. strings, timestamps or complex numbers
            is_real = (is_number(other) and not is_complex(other)) or is_bool(other)
            return (other, None) if is_real else (NotImplemented, None)
        if isinstance(other, list | tuple):
            other = np.asarray(other)
        if not isinstance(other, np.ndarray):
            return NotImplemented, None
        if other.dtype == np.object_:
            if any(isinstance(value, str | bytes) for value in other.flat):
                # Strings held as objects, which is also how pandas passes its string arrays to ufuncs
                return NotImplemented, None
            return self._prepare_operand(type(self)._from_sequence(other, dtype=self.dtype))
        if other.dtype.kind not in NUMERIC_AND_BOOLEAN_KINDS:
            return NotImplemented, None  # e.g. numpy strings ("<U"), bytes, datetimes or complex

        n, ndim = len(self), self.dtype.ndim
        if other.ndim == ndim + 1:
            self._check_length(other.shape[0])
            self._check_broadcast(other.shape[1:])
            return other, None
        if other.ndim == 1 and other.shape != self.dtype.shape and other.shape[0] == n:
            return self._per_row_operand(other, np.isnan(other) if other.dtype.kind == "f" else None)
        if other.ndim <= ndim:
            self._check_broadcast(other.shape)
            return other, None
        raise ValueError(
            f"Cannot broadcast an array of shape {other.shape} against tensors of shape {self.dtype.shape}"
        )

    def _prepare_column_operand(self, other: ExtensionArray) -> tuple[Any, np.ndarray | None]:
        """Prepare a pandas extension array operand, see :meth:`_prepare_operand`.

        An arrow-backed array of a tensor type is applied as a
        TensorExtensionArray. An array of a numeric or boolean dtype with a
        non-object numpy dtype, as pandas' nullable and arrow-backed arrays
        have, is a column, one scalar per row, whose missing values make the
        rows missing. Any other array is ``NotImplemented``.
        """
        dtype = other.dtype
        if (
            isinstance(other, ArrowExtensionArray)
            and isinstance(dtype, pd.ArrowDtype)
            and isinstance(dtype.pyarrow_dtype, pa.FixedShapeTensorType)
        ):
            return self._prepare_operand(type(self)(other.__arrow_array__(), dtype=TensorDtype(dtype)))
        # Only columns of numbers or booleans that numpy holds natively. This leaves out strings and
        # timestamps, which have a numpy dtype but are not numeric, decimals, which are numeric but
        # objects in numpy, and dtypes without a numpy dtype at all, such as pandas' own strings.
        numpy_dtype = getattr(dtype, "numpy_dtype", None)
        is_number_column = is_numeric_dtype(dtype) or is_bool_dtype(dtype)
        if not is_number_column or numpy_dtype is None or numpy_dtype == np.object_:
            return NotImplemented, None
        self._check_length(len(other))
        mask = np.asarray(other.isna(), dtype=bool)
        # Integer and boolean numpy arrays cannot hold a missing value, so to_numpy() needs something to
        # put there. It is only a placeholder: the rows of `mask` are missing in the result whatever
        # is computed for them, and floating-point warnings are off, so dividing by it is harmless.
        placeholder = False if is_bool_dtype(dtype) else 0
        values = other.to_numpy(dtype=numpy_dtype, na_value=placeholder)
        return self._per_row_operand(values, mask)

    def _per_row_operand(
        self, values: np.ndarray, mask: np.ndarray | None
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Shape a column of ``n`` scalars to broadcast one per row, with its mask of missing rows, or None
        if no row is missing."""
        values = values.reshape((len(self), *(1,) * self.dtype.ndim))
        return values, mask if mask is not None and mask.any() else None

    def _check_length(self, length: int) -> None:
        """Raise a ValueError if a per-row operand does not have one entry per row."""
        if length != len(self):
            raise ValueError(f"Lengths must match: {len(self)} != {length}")

    def _check_broadcast(self, shape: tuple[int, ...]) -> None:
        """Raise a ValueError naming both shapes if tensors of ``shape`` cannot broadcast against ours."""
        try:
            np.broadcast_shapes(self.dtype.shape, shape)
        except ValueError:
            raise ValueError(
                f"Cannot broadcast an array of shape {shape} against tensors of shape {self.dtype.shape}"
            ) from None

    def _values_block_of_rank(self, rank: int, piece: pa.Array | None = None) -> np.ndarray:
        """The values block of the array, or of one ``piece`` of it, as tensors of the given rank.

        Tensors of a lower rank get leading axes of length 1, so that numpy
        broadcasting aligns the tensor shapes rather than the row axis when
        operands have tensors of different ranks.
        """
        block = self._values_block() if piece is None else self._chunk_values_block(piece)
        missing_axes = rank - self.dtype.ndim
        if missing_axes > 0:
            padded_shape = (1,) * missing_axes + self.dtype.shape
            block = block.reshape(len(block), *padded_shape)
        return block

    def _aligned_pieces(self, tensors: Sequence[Self]) -> list[tuple[int, int, list[pa.Array]]] | None:  # type: ignore[name-defined] # noqa: F821
        """Cut ``tensors``, arrays of our length, at the union of their chunk boundaries.

        Gives ``(start, stop, pieces)`` for each range of rows between two
        boundaries, with the zero-copy slice of each tensor array for these
        rows. Operating piece by piece avoids combining the chunks, which
        copies them.

        Gives None when there is a single piece, or when the pieces are so
        small that handling them one by one would cost more than combining
        the chunks, see ``MIN_ELEMENTS_PER_PIECE``.
        """
        chunk_ends = [np.cumsum([len(chunk) for chunk in tensor._pa_array.chunks]) for tensor in tensors]
        boundaries = np.unique(np.concatenate(chunk_ends))
        stops = boundaries[boundaries > 0]
        if len(stops) < 2 or len(self) * self.dtype.size < MIN_ELEMENTS_PER_PIECE * len(stops):
            return None
        starts = np.concatenate([[0], stops[:-1]])

        # For each tensor array, the chunk each piece is in and where the piece starts in it
        slices = []
        for tensor, ends in zip(tensors, chunk_ends, strict=True):
            chunk_index = np.searchsorted(ends, starts, side="right")
            chunk_starts = np.concatenate([[0], ends[:-1]])[chunk_index]
            slices.append((tensor._pa_array.chunks, chunk_index.tolist(), (starts - chunk_starts).tolist()))
        return [
            (
                start,
                stop,
                [chunks[index[i]].slice(offset[i], stop - start) for chunks, index, offset in slices],
            )
            for i, (start, stop) in enumerate(zip(starts.tolist(), stops.tolist(), strict=True))
        ]

    def _missing_rows(self, piece: pa.Array | None = None) -> pa.BooleanArray | None:
        """The missing rows of the array, or of one ``piece`` of it, as an arrow mask, or None if no row
        is missing. Arrow reads the mask off the validity bitmap, without the bytes of a numpy mask."""
        if piece is not None:
            return piece.is_null() if piece.null_count > 0 else None
        if self._pa_array.null_count == 0:
            return None
        missing = self._pa_array.is_null()
        return missing.chunk(0) if missing.num_chunks == 1 else missing.combine_chunks()

    def _wrap_elementwise_results(
        self, blocks: Sequence[np.ndarray], missing_rows: Sequence[pa.BooleanArray | None]
    ) -> Self:  # type: ignore[name-defined] # noqa: F821
        """Wrap the numpy results of an elementwise operation, one ``(rows, *result_shape)`` block per
        piece of the array with the arrow mask of its missing rows, as an array of one chunk per piece.

        The value type follows the numpy result, so it may differ from this
        array's: e.g. integer tensors divide to doubles. The element shape is
        the result's, and the dimension names are kept only if it is unchanged.
        The values under missing rows are kept in storage, as pyarrow does.
        """
        first = np.asarray(blocks[0])
        shape = first.shape[1:]
        dim_names = self.dtype.dim_names if shape == self.dtype.shape else None
        dtype = TensorDtype(
            pa.fixed_shape_tensor(
                pa.from_numpy_dtype(first.dtype),
                list(shape),
                dim_names=None if dim_names is None else list(dim_names),
            )
        )
        pa_type = dtype.pyarrow_dtype
        chunks = []
        for block, missing in zip(blocks, missing_rows, strict=True):
            flat = pa.array(np.ascontiguousarray(block).reshape(-1), type=dtype.value_type)
            storage = pa.FixedSizeListArray.from_arrays(flat, dtype.size, mask=missing)
            chunks.append(pa.ExtensionArray.from_storage(pa_type, storage))
        return type(self)(pa.chunked_array(chunks, type=pa_type), dtype=dtype)

    def _apply_elementwise(
        self, func: Callable[..., Any], operands: Sequence[Any], masks: Sequence[np.ndarray] = ()
    ) -> Self | tuple[Self, ...]:  # type: ignore[name-defined] # noqa: F821
        """Call ``func`` on the prepared ``operands``, in which None stands for this array, and wrap its
        result, or each result of a tuple.

        A row is missing in the result if it is missing in any tensor
        operand, or in any of ``masks``, the numpy masks of the other operands.

        Chunked arrays are computed piece by piece on zero-copy views of
        their chunks, see :meth:`_aligned_pieces`, and the result has one
        chunk per piece. Otherwise the result has a single chunk.

        Floating-point warnings are suppressed, so division by zero gives
        inf or nan silently, as pandas does.
        """
        operands = [self if operand is None else operand for operand in operands]
        tensors = [operand for operand in operands if isinstance(operand, TensorExtensionArray)]
        rank = max(tensor.dtype.ndim for tensor in tensors)
        mask = np.any(masks, axis=0) if len(masks) > 0 else None

        def compute(
            start: int, stop: int, pieces: Sequence[pa.Array | None]
        ) -> tuple[tuple[np.ndarray, ...], pa.BooleanArray | None]:
            """The results of ``func`` for the rows from ``start`` to ``stop``, as a tuple of numpy
            blocks, with the arrow mask of the rows missing in them."""
            tensor_pieces = iter(pieces)
            arrays = []
            missing = None if mask is None else pa.array(mask[start:stop])
            for operand in operands:
                if isinstance(operand, TensorExtensionArray):
                    piece = next(tensor_pieces)
                    arrays.append(operand._values_block_of_rank(rank, piece))
                    operand_missing = operand._missing_rows(piece)
                    if operand_missing is not None:
                        missing = operand_missing if missing is None else pc.or_(missing, operand_missing)
                elif isinstance(operand, np.ndarray) and operand.ndim == self.dtype.ndim + 1:
                    arrays.append(operand[start:stop])  # one entry per row
                else:
                    arrays.append(operand)
            results = func(*arrays)
            if not isinstance(results, tuple):
                results = (results,)
            for result in results:
                if np.ndim(result) < 2 or np.shape(result)[0] != stop - start:
                    raise ValueError(
                        f"Expected an elementwise result of shape ({stop - start}, ...), "
                        f"got shape {np.shape(result)}"
                    )
            return results, missing

        aligned_pieces = self._aligned_pieces(tensors) or [(0, len(self), [None] * len(tensors))]
        with np.errstate(all="ignore"):
            per_piece = [compute(start, stop, pieces) for start, stop, pieces in aligned_pieces]
        missing_rows = [missing for _, missing in per_piece]
        # Several outputs come from divmod, or ufuncs such as np.modf
        outputs = tuple(
            self._wrap_elementwise_results(blocks, missing_rows)
            for blocks in zip(*(results for results, _ in per_piece), strict=True)
        )
        return outputs if len(outputs) > 1 else outputs[0]

    def _arith_method(self, other, op):
        """Apply a binary arithmetic operator, or ``divmod``, tensor by tensor.

        See :meth:`_prepare_operand` for the supported ``other`` operands.
        Rows missing in either operand are missing in the result. The values
        follow numpy, including the result dtype.
        """
        right, right_mask = self._prepare_operand(other)
        if right is NotImplemented:
            return NotImplemented
        return self._apply_elementwise(op, [None, right], [] if right_mask is None else [right_mask])

    def _cmp_method(self, other, op):
        """Comparison operators are not defined for tensors and raise ``TypeError``."""
        raise TypeError(
            f"'{op.__name__}' is not supported between tensors: comparison operators are not defined "
            "for TensorExtensionArray"
        )

    def _logical_method(self, other, op):
        """Logical operators are not defined for tensors and raise ``TypeError``."""
        raise TypeError(
            f"'{op.__name__}' is not supported between tensors: logical operators are not defined "
            "for TensorExtensionArray"
        )

    def __neg__(self) -> Self:  # type: ignore[name-defined] # noqa: F821
        return self._apply_elementwise(operator.neg, [None])

    def __pos__(self) -> Self:  # type: ignore[name-defined] # noqa: F821
        return self._apply_elementwise(operator.pos, [None])

    def __abs__(self) -> Self:  # type: ignore[name-defined] # noqa: F821
        return self._apply_elementwise(np.abs, [None])

    def __array_ufunc__(self, ufunc: np.ufunc, method: str, *inputs, **kwargs):
        """Apply an elementwise numpy ufunc, such as ``np.sqrt`` or ``np.minimum``, tensor by tensor.

        Only plain calls are supported, not reductions or other ufunc
        methods, nor the ``out`` argument or a ``where`` mask. The other inputs
        follow :meth:`_prepare_operand`, and rows missing in any input are
        missing in the result. Ufuncs with several outputs, such as
        ``np.modf``, give a tuple of arrays. The comparison and logical
        ufuncs raise ``TypeError``, like the operators.
        """
        if method != "__call__" or kwargs.get("out") is not None or kwargs.get("where", True) is not True:
            return NotImplemented
        if ufunc in COMPARISON_AND_LOGICAL_UFUNCS:
            raise TypeError(
                f"'{ufunc.__name__}' is not supported for tensors: comparison and logical operations are "
                "not defined for TensorExtensionArray"
            )
        operands: list[Any] = []
        masks: list[np.ndarray] = []
        for value in inputs:
            if value is self:
                operands.append(None)
                continue
            operand, mask = self._prepare_operand(value)
            if operand is NotImplemented:
                return NotImplemented
            operands.append(operand)
            if mask is not None:
                masks.append(mask)
        return self._apply_elementwise(lambda *arrays: ufunc(*arrays, **kwargs), operands, masks)

    # End of Arithmetic #

    @staticmethod
    def _scalar_to_numpy(scalar: pa.Scalar, na_value: Any = pd.NA) -> np.ndarray | Any:
        """Convert a tensor scalar to a read-only numpy view, or to na_value if it is null."""
        if not scalar.is_valid:
            return na_value
        return _tensor_scalar_to_numpy(scalar)

    def _is_scalar_value(self, value: Any) -> bool:
        """Whether a value passed to __setitem__ is a single tensor rather than a sequence of them."""
        if _is_na(value) or isinstance(value, pa.Scalar):
            return True
        return isinstance(value, np.ndarray) and value.shape == self.dtype.shape

    def _scalar_storage(self, value: Any) -> pa.Scalar:
        """Convert a single tensor (or missing value) to a fixed_size_list storage scalar."""
        return type(self)._from_sequence([value], dtype=self.dtype).storage[0]

    def _tensor_scalar(self, value: Any) -> pa.FixedShapeTensorScalar:
        """Convert a single tensor (or missing value) to a ``fixed_shape_tensor`` scalar of this dtype,
        the twin of :meth:`_scalar_storage`.

        pandas treats this scalar as opaque and passes it to :meth:`__setitem__`
        untouched, unlike a numpy array, see :meth:`TensorSeries._wrap_tensor_value`.
        The shape is validated here, see :func:`_tensor_to_flat`.
        """
        return type(self)._from_sequence([value], dtype=self.dtype).pa_array[0]

    @property
    def pa_array(self) -> pa.ChunkedArray:
        """Pyarrow chunked array of the ``fixed_shape_tensor`` extension type."""
        return self._pa_array

    @property
    def storage(self) -> pa.ChunkedArray:
        """Pyarrow chunked array of the ``fixed_size_list`` storage type."""
        return self._pa_array.cast(self.dtype.storage_type)

    @property
    def num_chunks(self) -> int:
        """Number of chunks in the underlying pyarrow.ChunkedArray"""
        return self._pa_array.num_chunks

    @classmethod
    def from_sequence(
        cls,
        scalars,
        *,
        dtype: TensorDtype | pa.FixedShapeTensorType | pd.ArrowDtype | str | None = None,
        copy: bool = False,
    ) -> Self:  # type: ignore[name-defined] # noqa: F821
        """Construct a TensorExtensionArray from a sequence of tensors

        Parameters
        ----------
        scalars : Sequence
            The sequence of items: numpy arrays (or anything convertible to
            them) of the tensor shape, None, pd.NA, or pyarrow scalars. A
            numpy array of shape ``(n, *shape)`` is accepted as a stack, see
            :meth:`from_stack`.
        dtype : TensorDtype, pa.FixedShapeTensorType, pd.ArrowDtype or str, optional
            dtype of the resulting array. Inferred from the first non-missing
            element if not given.
        copy : bool, default False
            Whether to copy a numpy stack, which is otherwise wrapped without
            copying, see the warning in :meth:`from_stack`. Any other input
            is either converted into new arrow memory or already arrow.

        Returns
        -------
        TensorExtensionArray
            The constructed extension array.
        """
        return cls._from_sequence(scalars, dtype=dtype, copy=copy)

    @classmethod
    def from_stack(
        cls,
        stack: np.ndarray,
        *,
        dtype: TensorDtype | pa.FixedShapeTensorType | pd.ArrowDtype | str | None = None,
        copy: bool = False,
    ) -> Self:  # type: ignore[name-defined] # noqa: F821
        """Construct a TensorExtensionArray from a numpy array of shape ``(n, *shape)``

        .. warning::

            By default a C-contiguous ``stack`` is wrapped without copying,
            so the array, and any copies and slices of it, alias its memory:
            modifying ``stack`` afterwards modifies them all. Pass
            ``copy=True`` if ``stack`` will be modified later.

        Parameters
        ----------
        stack : np.ndarray
            Array whose first axis enumerates the tensors.
        dtype : TensorDtype, pa.FixedShapeTensorType, pd.ArrowDtype or str, optional
            dtype of the resulting array. Inferred from the numpy dtype and
            ``stack.shape[1:]`` if not given.
        copy : bool, default False
            Whether to copy ``stack``, see the warning above. Layouts other
            than C-contiguous are always copied into C order.

        Returns
        -------
        TensorExtensionArray
            The constructed extension array.
        """
        stack = np.asarray(stack)
        if stack.ndim < 2:
            raise ValueError(f"stack must have shape (n, *shape), at least two dimensions, got {stack.shape}")

        dtype = _normalize_dtype(dtype)
        if dtype is None:
            value_type = pa.from_numpy_dtype(stack.dtype)
            dtype = TensorDtype(pa.fixed_shape_tensor(value_type, list(stack.shape[1:])))
        elif stack.shape[1:] != dtype.shape:
            raise ValueError(f"Expected a stack of tensors of shape {dtype.shape}, got {stack.shape[1:]}")

        stack = np.array(stack, order="C") if copy else np.ascontiguousarray(stack)
        return cls._from_stack_masked(stack, dtype=dtype)

    @classmethod
    def _from_stack_masked(
        cls, stack: np.ndarray, *, dtype: TensorDtype, mask: np.ndarray | None = None
    ) -> Self:  # type: ignore[name-defined] # noqa: F821
        """Wrap a ``(n, *dtype.shape)`` numpy array, marking the rows where ``mask`` is True as missing.

        The values under missing rows are kept in storage, as pyarrow does.
        A C-contiguous ``stack`` of the dtype's value type is wrapped without
        copying.
        """
        flat = np.ascontiguousarray(stack).reshape(-1)
        pa_mask = pa.array(mask) if mask is not None and mask.any() else None
        storage = pa.FixedSizeListArray.from_arrays(
            pa.array(flat, type=dtype.value_type), dtype.size, mask=pa_mask
        )
        return cls(storage, dtype=dtype)

    def to_stack(self, na_value: Any = np.nan) -> np.ndarray:
        """Convert the extension array to a single numpy array of shape ``(n, *shape)``

        Without missing values the result is a read-only zero-copy view over
        the arrow buffers. With missing tensors the data is copied, the result
        dtype is widened as needed to hold ``na_value``, and the missing
        tensors are filled with it. Missing *elements* inside otherwise
        present tensors, which arrow allows for float tensors only, are
        always ``NaN``.

        Parameters
        ----------
        na_value : Any, default np.nan
            Value to fill missing tensors with.

        Returns
        -------
        np.ndarray
            Array of shape ``(len(self), *self.dtype.shape)``.
        """
        stack = self._values_block()
        if not self._hasna:
            return stack

        # The block holds arbitrary values for null tensors, so fill them here
        result_dtype = np.result_type(stack.dtype, np.min_scalar_type(na_value))
        result = np.array(stack, dtype=result_dtype)
        result[self.isna()] = na_value
        return result

    def _values_block(self) -> np.ndarray:
        """Numpy array of shape ``(n, *shape)`` with the values of every tensor.

        A read-only zero-copy view for a single chunk without missing elements.
        Null tensors are present in the block but hold arbitrary values, so
        callers must consult :meth:`isna`. Missing elements inside float
        tensors, the only ones that can have them, become ``NaN``, which copies.
        """
        if len(self) == 0:
            return np.empty((0, *self.dtype.shape), dtype=_numpy_value_dtype(self.dtype))

        # combine_chunks() copies even for a single chunk, so avoid it when we can
        if self._pa_array.num_chunks == 1:
            return self._chunk_values_block(self._pa_array.chunk(0))
        return self._chunk_values_block(self._pa_array.combine_chunks())

    def _chunk_values_block(self, chunk: pa.Array) -> np.ndarray:
        """The values block of one chunk of the array, or of a slice of one, see :meth:`_values_block`."""
        combined = cast(pa.FixedShapeTensorArray, chunk)
        if len(combined) == 0:
            return np.empty((0, *self.dtype.shape), dtype=_numpy_value_dtype(self.dtype))

        # The flat values of exactly our rows: .values ignores a slice offset and .flatten()
        # drops null tensors, so take the window by hand.
        storage = combined.storage
        size = self.dtype.size
        values = storage.values.slice(storage.offset * size, len(storage) * size)
        if pa.types.is_boolean(self.dtype.value_type):
            # to_tensor() rejects boolean tensors, and arrow bit-packs booleans so there is no zero-copy
            # view anyway. Null elements can only be under missing tensors, see _check_no_missing_elements.
            return (
                values.fill_null(False)
                .to_numpy(zero_copy_only=False)
                .reshape(len(storage), *self.dtype.shape)
            )
        if values.null_count == 0:
            # allow_nulls leaves the null tensors undefined instead of rejecting them (pyarrow 26+)
            return combined.to_tensor(allow_nulls=True).to_numpy()

        # to_tensor() ignores the validity bitmap of the elements and would return
        # arbitrary values for them. pyarrow's to_numpy() fills them with NaN instead.
        return values.to_numpy(zero_copy_only=False).reshape(len(storage), *self.dtype.shape)

    @classmethod
    def from_arrow_ext_array(cls, array: ArrowExtensionArray, *, dtype: TensorDtype | None = None) -> Self:  # type: ignore[name-defined] # noqa: F821
        """Create a TensorExtensionArray from pandas' ArrowExtensionArray

        Parameters
        ----------
        array : ArrowExtensionArray
            Array of the tensor type or of its fixed_size_list storage type.
        dtype : TensorDtype, optional
            Required when ``array`` is of the storage type.
        """
        return cls(array._pa_array, dtype=dtype)

    def to_arrow_ext_array(self, storage: bool = False) -> ArrowExtensionArray:
        """Convert the extension array to pandas' ArrowExtensionArray

        Parameters
        ----------
        storage : bool, default False
            If False (default), wrap the ``fixed_shape_tensor`` extension array,
            otherwise wrap its ``fixed_size_list`` storage array.
        """
        return ArrowExtensionArray(self.storage if storage else self._pa_array)
