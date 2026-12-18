"""Read optical material identifiers and wavelength tables."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import numpy as np
from numpy.typing import NDArray

from imas.ids_structure import IDSStructure

from ..common.read import array, identifier, path, text


class MaterialType(IntEnum):
    """Optical material identifiers."""

    METAL = 1
    DIELECTRIC = 2


@dataclass
class MaterialProperties:
    """Optical material properties whose arrays may share storage with the loaded IDS."""

    type: MaterialType
    """IDS material category, either metal or dielectric."""
    wavelengths: NDArray[np.float64] | None
    """Increasing wavelengths in metres for the material tables, or None without tables."""
    refractive_index: NDArray[np.float64] | None
    """Real refractive index at each wavelength, or None without tables."""
    extinction_coefficient: NDArray[np.float64] | None
    """Extinction coefficient at each wavelength, or None if unspecified."""
    transmission_coefficient: NDArray[np.float64] | None
    """Transmission fraction at each wavelength in the IDS convention, or None if unspecified.

    Conversion to bulk absorption requires a reference path through the material.
    """
    roughness: NDArray[np.float64] | None
    """IDS roughness in [0, 1] at each wavelength, or None if unspecified.

    A value of zero represents a perfectly specular surface.
    """
    name: str = ""
    """Name stored in the IDS material identifier."""
    description: str = ""
    """Description stored in the IDS material identifier."""


def load_material_properties(node: IDSStructure) -> MaterialProperties | None:
    """Read a material_properties structure, returning None if it is empty.

    Returns
    -------
    MaterialProperties or None
        Material identifier and optional wavelength tables, if supplied.

    Raises
    ------
    ValueError
        If a required table is missing or contains invalid values.
    """
    if not node.has_value:
        return None
    kind = identifier(node.type, MaterialType)
    name = text(node.type, "name")
    description = text(node.type, "description")
    fields = (
        "wavelengths",
        "refractive_index",
        "extinction_coefficient",
        "transmission_coefficient",
        "roughness",
    )
    if not any(getattr(node, key).has_value for key in fields):
        return MaterialProperties(kind, None, None, None, None, None, name, description)
    wavelengths = array(node, "wavelengths")
    if np.any(wavelengths <= 0) or np.any(np.diff(wavelengths) <= 0):
        raise ValueError(
            f"{path(node, 'wavelengths')}: expected positive, strictly increasing wavelengths."
        )
    n = array(node, "refractive_index")
    k = array(node, "extinction_coefficient", required=kind == MaterialType.METAL)
    transmission = array(node, "transmission_coefficient", required=kind == MaterialType.DIELECTRIC)
    roughness = array(node, "roughness", required=False)
    for field_name, values, lower, upper in (
        ("refractive_index", n, 0, np.inf),
        ("extinction_coefficient", k, 0, np.inf),
        ("transmission_coefficient", transmission, 0, 1),
        ("roughness", roughness, 0, 1),
    ):
        if values is not None and (np.any(values < lower) or np.any(values > upper)):
            raise ValueError(f"{path(node, field_name)}: values must be in [{lower}, {upper}].")
    if kind == MaterialType.DIELECTRIC and np.any(n <= 0):
        raise ValueError(f"{path(node, 'refractive_index')}: dielectric index must be positive.")
    return MaterialProperties(kind, wavelengths, n, k, transmission, roughness, name, description)
