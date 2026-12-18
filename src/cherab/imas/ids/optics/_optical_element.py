"""Read optical elements and their surface prescriptions."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import numpy as np
from numpy.typing import NDArray
from raysect.core.math import Point3D

from imas.ids_structure import IDSStructure

from ..common._geometry import cartesian_position
from ..common.read import array, identifier, number, path, text
from ._geometry import Geometry, load_geometry
from ._material import MaterialProperties, load_material_properties


class OpticalElementType(IntEnum):
    """Optical components recognised by the IDS."""

    MIRROR = 1
    LENS = 2
    DIAPHRAGM = 3


class CurvatureType(IntEnum):
    """Surface curvature identifiers, including the DIM custom DD extensions."""

    PLANAR = 1
    CYLINDRICAL_X1 = 2
    """Cylindrical surface specified by the signed IDS X1 curvature radius."""
    CYLINDRICAL_X2 = 3
    """Cylindrical surface specified by the signed IDS X2 curvature radius."""
    SPHERICAL = 4
    TOROIDAL = 5
    ELLIPTICAL = 6
    HYPERBOLIC = 7
    PARABOLIC = 8
    """Parabolic surface specified by ``focus_1`` and the geometry reference point."""
    EVEN_ASPHERE = 9
    """Rotational even asphere specified by its vertex radius, conic constant and coefficients."""


@dataclass
class Curvature:
    """Surface type and signed IDS radii, retained without optical sign assumptions."""

    type: CurvatureType
    """IDS curvature type of the surface."""
    x1_radius: float | None
    """Signed IDS X1 curvature radius in metres, including the vertex radius for an even asphere.

    None if the curvature type does not use this radius.
    """
    x2_radius: float | None
    """Signed IDS X2 curvature radius in metres, or None if unused by this curvature type."""
    focus_1: Point3D | None = None
    """First conic focus in global Cartesian metres, or None if unused."""
    focus_2: Point3D | None = None
    """Second focus in global Cartesian metres, or None outside elliptical and hyperbolic surfaces."""
    conic_constant: float | None = None
    """Dimensionless conic constant of an even asphere, or None for other curvature types."""
    coefficients: NDArray[np.float64] | None = None
    """Even-asphere coefficients in metres, from radial power four in ascending even powers.

    The radial coordinate is normalised by one metre. None for other curvature types.
    """


@dataclass
class OpticalElement:
    """One optical element, including both lens surfaces and its optical material."""

    path: str
    """Indexed IDS path of the optical element."""
    type: OpticalElementType
    """IDS component type, such as a mirror, lens or diaphragm."""
    geometry: Geometry
    """Opening geometry and local frame of the element."""
    front_surface: Curvature
    """Curvature prescription of the front optical surface."""
    back_surface: Curvature | None
    """Curvature prescription of the rear lens surface, or None for other element types."""
    thickness: float | None
    """Axial distance between interface reference points in metres, or None if unspecified."""
    material_properties: MaterialProperties | None
    """Material identifier and optional tables, or None if absent from the IDS."""
    name: str = ""
    """Element name stored in the IDS, or an empty string if unspecified."""


def _curvature_radius(node: IDSStructure, name: str) -> float:
    radius = number(node, name)
    if radius == 0:
        raise ValueError(f"{path(node, name)}: curvature radius must be nonzero.")
    return radius


def _curvature(node: IDSStructure) -> Curvature:
    kind = identifier(node.curvature_type, CurvatureType)
    match kind:
        case CurvatureType.ELLIPTICAL | CurvatureType.HYPERBOLIC | CurvatureType.PARABOLIC:
            first = cartesian_position(node.focus_1)
            second = None if kind == CurvatureType.PARABOLIC else cartesian_position(node.focus_2)
            return Curvature(kind, None, None, focus_1=first, focus_2=second)
        case CurvatureType.EVEN_ASPHERE:
            return Curvature(
                kind,
                _curvature_radius(node, "x1_curvature"),
                None,
                conic_constant=number(node, "conic_constant"),
                coefficients=array(node, "coefficients"),
            )
        case CurvatureType.CYLINDRICAL_X1 | CurvatureType.SPHERICAL:
            return Curvature(kind, _curvature_radius(node, "x1_curvature"), None)
        case CurvatureType.CYLINDRICAL_X2:
            return Curvature(kind, None, _curvature_radius(node, "x2_curvature"))
        case CurvatureType.TOROIDAL:
            return Curvature(
                kind,
                _curvature_radius(node, "x1_curvature"),
                _curvature_radius(node, "x2_curvature"),
            )
        case _:
            return Curvature(kind, None, None)


def load_optical_element(node: IDSStructure) -> OpticalElement:
    """Read one optical_element entry, including the rear interface for a lens.

    Returns
    -------
    OpticalElement
        Surface prescriptions, geometry and material for the component.
    """
    kind = identifier(node.type, OpticalElementType)
    front = _curvature(node.front_surface)
    back = _curvature(node.back_surface) if kind == OpticalElementType.LENS else None
    geometry = load_geometry(node.geometry)
    thickness = number(node, "thickness", required=kind == OpticalElementType.LENS, positive=True)
    material = load_material_properties(node.material_properties)
    name = text(node, "name")
    return OpticalElement(path(node), kind, geometry, front, back, thickness, material, name)
