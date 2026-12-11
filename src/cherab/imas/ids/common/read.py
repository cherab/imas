"""Read numbers, arrays, identifiers and text from IDS component structures.

Required numeric fields raise ValueError with the indexed IDS path.
Use required=False to receive None for a missing numeric field.
Arrays default to one dimension and retain the dtype and storage of the loaded IDS field.

Examples
--------
>>> radius = number(detector, "radius", positive=True)
>>> temperature = array(electrons, "temperature", required=False)
>>> psi = array(profile_2d, "psi", ndim=2)
"""

from __future__ import annotations

from enum import IntEnum
from typing import Any, Literal, TypeVar, overload

import numpy as np
from numpy.typing import NDArray

from imas.ids_primitive import IDSInt0D, IDSNumeric0D, IDSNumericArray, IDSPrimitive, IDSString0D
from imas.ids_structure import IDSStructure

__all__ = [
    "array",
    "identifier",
    "number",
    "path",
    "text",
]

_Identifier = TypeVar("_Identifier", bound=IntEnum)


def path(node: IDSStructure, name: str = "") -> str:
    """Return a diagnostic path containing actual array indices.

    Returns
    -------
    str
        Full IDS path for an error or curation note.
    """
    return "/".join(filter(None, (node._toplevel.metadata.name, node._path, name)))


def _field(
    node: IDSStructure, name: str, kind: type[IDSPrimitive], required: bool
) -> IDSPrimitive | None:
    field = getattr(node, name, None)
    if isinstance(field, kind) and field.has_value:
        # Some backends return an explicitly stored default for a missing scalar.
        if not isinstance(field, IDSNumeric0D) or field.value != field.metadata.data_type.default:
            return field
    if required:
        raise ValueError(f"{path(node, name)}: required value is missing.")
    return None


def text(node: IDSStructure, name: str, *, default: str = "") -> str:
    """Read an IDS string field, returning ``default`` if the field is empty or absent.

    Returns
    -------
    str
        The stored text or the default string.
    """
    value = getattr(node, name, None)
    return str(value) if isinstance(value, IDSString0D) and value.has_value else default


@overload
def number(
    node: IDSStructure, name: str, *, required: Literal[True] = True, positive: bool = False
) -> int | float: ...


@overload
def number(
    node: IDSStructure, name: str, *, required: bool, positive: bool = False
) -> int | float | None: ...


def number(
    node: IDSStructure, name: str, *, required: bool = True, positive: bool = False
) -> int | float | None:
    """Read a finite real scalar in its DD type.

    Returns
    -------
    int or float or None
        An int for INT, a float for FLT, or None for a missing optional field.

    Raises
    ------
    ValueError
        If the required scalar is missing, is complex or non-finite, or fails the positive check.
    """
    value = _field(node, name, IDSNumeric0D, required)
    if value is None:
        return None
    scalar = value.value
    if np.iscomplexobj(scalar):
        raise ValueError(f"{path(node, name)}: expected a real scalar.")
    result = int(scalar) if isinstance(value, IDSInt0D) else float(scalar)
    if not np.isfinite(result):
        raise ValueError(f"{path(node, name)}: expected a finite, non-sentinel value.")
    if positive and result <= 0:
        raise ValueError(f"{path(node, name)}: expected a positive value, got {result}.")
    return result


@overload
def array(
    node: IDSStructure, name: str, *, required: Literal[True] = True, ndim: int = 1
) -> NDArray[Any]: ...


@overload
def array(
    node: IDSStructure, name: str, *, required: bool, ndim: int = 1
) -> NDArray[Any] | None: ...


def array(
    node: IDSStructure, name: str, *, required: bool = True, ndim: int = 1
) -> NDArray[Any] | None:
    """Read a numeric IDS array and reject embedded missing or non-finite entries.

    Returns
    -------
    numpy.ndarray or None
        The loaded ndarray with its original DD dtype (INT, FLT or CPX), or None if absent.
        Use a copy when subsequent in-place changes must be isolated.

    Raises
    ------
    ValueError
        If the required array is missing, its rank differs from ndim, or its entries are invalid.
    """
    value = _field(node, name, IDSNumericArray, required)
    if value is None:
        return None
    result: NDArray[Any] = value.value
    if (
        result.ndim != ndim
        or not np.all(np.isfinite(result))
        or np.any(result == value.metadata.data_type.default)
    ):
        raise ValueError(
            f"{path(node, name)}: expected a finite array of the requested rank without sentinels."
        )
    return result


def identifier(node: IDSStructure, enum: type[_Identifier], *, name: str = "index") -> _Identifier:
    """Read a supported identifier; unknown values never select a default type.

    Parameters
    ----------
    node
        IDS structure containing the integer field.
    enum
        Enumeration of supported identifiers.
    name
        Name of the integer field, defaulting to ``index``.

    Returns
    -------
    IntEnum
        Member of the supplied enumeration.

    Raises
    ------
    NotImplementedError
        If the DD value is not a member of the enumeration.
    """
    index = number(node, name)
    try:
        return enum(int(index))
    except ValueError as exc:
        raise NotImplementedError(
            f"{path(node, name)}: unsupported {enum.__name__} {index}."
        ) from exc
