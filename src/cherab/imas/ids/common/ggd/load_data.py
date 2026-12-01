"""Functions for loading GGD-related data."""

from __future__ import annotations

from typing import Literal

from numpy import float64
from numpy.typing import NDArray

from imas.ids_structure import IDSStructArray, IDSStructure

from ..read import array, number

__all__ = ["get_ggd_subset_data"]


def get_ggd_subset_data(
    ids_struct: IDSStructure,
    name: str,
    grid_subset_index: int,
    field: Literal["values", "coefficients"] = "values",
) -> NDArray[float64] | None:
    """Return ``ids_struct.<name>.<field>`` on the requested GGD subset.

    The list of grid subset indices (GGD subset identifiers) can be seen at
    https://imas-data-dictionary.readthedocs.io/en/latest/generated/identifier/ggd_subset_identifier.html

    Parameters
    ----------
    ids_struct
        The IDS structure containing the GGD data.
        Must contain a field named "grid_subset_index".
    name
        The name of the GGD field to retrieve (e.g., ``"electrons"``).
    grid_subset_index
        The index of the GGD subset to retrieve.
    field
        The field to retrieve from the GGD subset, by default "values".

    Returns
    -------
    `NDArray[numpy.float64]` | None
        If `field` is "values", returns 1D `numpy.ndarray`.
        If `field` is "coefficients", returns 2D `numpy.ndarray`.
        Returns None if the requested GGD subset or field is not present in the IDS structure.

    Raises
    ------
    ValueError
        If `field` is not one of "values" or "coefficients".

    Examples
    --------
    >>> get_ggd_subset_data(ids.ggd[0].electrons, "density", 5)

    >>> get_ggd_subset_data(ids.ggd[0].ion[0], "temperature", 5, field="coefficients")
    """
    if field not in {"values", "coefficients"}:
        raise ValueError(f"Invalid field '{field}', must be 'values' or 'coefficients'")

    subset = find_subset(ids_struct, name, grid_subset_index)
    return (
        array(subset, field, required=False, ndim=2 if field == "coefficients" else 1)
        if subset is not None
        else None
    )


def find_subset(node: IDSStructure, name: str, index: int) -> IDSStructure | None:
    """Locate a field's first entry for a GGD subset.

    Returns
    -------
    IDSStructure or None
        Matching entry if available.
    """
    entries = getattr(node, name, None)
    if isinstance(entries, IDSStructArray):
        for entry in entries:
            if number(entry, "grid_subset_index", required=False) == index:
                return entry
    return None
