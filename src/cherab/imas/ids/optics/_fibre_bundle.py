"""Read fibre bundle geometry and core positions."""

from __future__ import annotations

from dataclasses import dataclass

from raysect.core.math import Point3D

from imas.ids_structure import IDSStructure

from ..common._geometry import plane_coordinates
from ..common.read import number
from ._geometry import Geometry, _raysect_plane_point, load_geometry


@dataclass
class FibreBundle:
    """Fibre entrance geometry and core centres."""

    geometry: Geometry
    """Entrance opening and local frame of the bundle."""
    fibre_radius: float
    """Common fibre radius in metres."""
    positions: list[Point3D]
    """Core centres in global Cartesian metres, in IDS order."""
    numerical_aperture: float | None = None
    """Common dimensionless numerical aperture, or None if unspecified.

    Equal to the incident refractive index times the sine of the acceptance half-angle.
    """


def load_fibre_bundle(node: IDSStructure) -> FibreBundle:
    """Read the entrance and core centres from a fibre_bundle structure.

    Returns
    -------
    FibreBundle
        Global core centres, core radius and optional numerical aperture.
    """
    geometry = load_geometry(node.geometry)
    radius = number(node, "fibre_radius", positive=True)
    transform = geometry.transform
    x1, x2 = plane_coordinates(node.fibre_positions)
    positions = [
        _raysect_plane_point(u, v).transform(transform) for u, v in zip(x1, x2, strict=True)
    ]
    na = number(node, "numerical_aperture", required=False, positive=True)
    return FibreBundle(geometry, radius, positions, na)
