"""Curate component geometry in a right-handed frame while preserving physical positions."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from itertools import pairwise
from math import pi

from raysect.core.math import AffineMatrix3D, Point3D, Vector3D, rotate_basis, translate

from imas.ids_structure import IDSStructure

from ..common._geometry import cartesian_position, cartesian_vector, plane_coordinates
from ..common.read import identifier, number, path


class GeometryType(IntEnum):
    """Supported IDS surface outlines."""

    OUTLINE = 1
    CIRCULAR = 2
    RECTANGLE = 3


@dataclass
class Geometry:
    """Surface geometry in a right-handed local frame based on the IDS axes ``(-X1, X2, X3)``."""

    path: str
    """Indexed IDS path of this geometry."""
    type: GeometryType
    """Shape of the opening."""
    centre: Point3D
    """IDS reference position and local origin, in global Cartesian metres."""
    basis_x: Vector3D
    """Local x direction as a global unit vector, opposite to IDS X1."""
    basis_y: Vector3D
    """Local y direction as a global unit vector, along IDS X2."""
    basis_z: Vector3D
    """Local z direction as a global unit vector, along IDS X3."""
    surface: float
    """Calculated projected area in square metres, excluding any concentric bore."""
    radius: float | None = None
    """Outer radius of a circular opening in metres, or None for other shapes."""
    x1_width: float | None = None
    """Rectangular width along local x in metres, or None for other shapes."""
    x2_width: float | None = None
    """Rectangular width along local y in metres, or None for other shapes."""
    outline: list[Point3D] | None = None
    """Counter-clockwise vertices in local XY metres with zero z and an implicit closing edge.

    None for circular or rectangular openings.
    """
    reported_surface: float | None = None
    """Area in square metres as stored in the IDS, or None if absent."""
    inner_radius: float | None = None
    """Radius of the concentric bore in metres, or None if unspecified."""

    @property
    def transform(self) -> AffineMatrix3D:
        """Local-to-world transform for points, directions and scene primitives."""
        return translate(*self.centre) * rotate_basis(self.basis_z, self.basis_y)


def _raysect_plane_point(x1: float, x2: float) -> Point3D:
    return Point3D(-x1, x2, 0)


def _read_outline(
    outline: IDSStructure,
    x1_unit_vector: Vector3D,
    x2_unit_vector: Vector3D,
    x3_unit_vector: Vector3D,
) -> tuple[list[Point3D], float]:
    # The DD repeats the first vertex at the end of the outline.
    x1, x2 = plane_coordinates(outline)
    u0, v0 = x1[0], x2[0]
    offsets = (
        x1_unit_vector * (u - u0) + x2_unit_vector * (v - v0) for u, v in zip(x1, x2, strict=True)
    )
    signed_area = sum(a.cross(b).dot(x3_unit_vector) for a, b in pairwise(offsets)) / 2

    points = [_raysect_plane_point(u, v) for u, v in zip(x1[:-1], x2[:-1], strict=True)]
    if signed_area < 0:
        points.reverse()
    return points, abs(signed_area)


def load_geometry(node: IDSStructure) -> Geometry:
    """Read the declared surface geometry, assuming a valid closed outline when supplied.

    Parameters
    ----------
    node
        A detector, aperture, optical-element geometry, or fibre-bundle geometry.

    Returns
    -------
    Geometry
        Surface geometry in a right-handed local frame.

    Raises
    ------
    ValueError
        If the supplied geometry is incomplete or invalid.

    Notes
    -----
    Unsupported geometry types raise ``NotImplementedError``.
    """
    kind = identifier(node, GeometryType, name="geometry_type")
    centre = cartesian_position(node.centre)
    x1_unit_vector = cartesian_vector(node.x1_unit_vector, normalise=True)
    x2_unit_vector = cartesian_vector(node.x2_unit_vector, normalise=True)
    x3_unit_vector = cartesian_vector(node.x3_unit_vector, normalise=True)

    width1 = width2 = outline = None
    radius = number(node, "radius", positive=True) if kind == GeometryType.CIRCULAR else None
    inner_radius = number(node, "inner_radius", required=False)
    if inner_radius is not None and (radius is None or not 0 <= inner_radius < radius):
        raise ValueError(f"{path(node, 'inner_radius')}: expected a bore inside a circle.")

    if radius is not None:
        bore_radius = 0.0 if inner_radius is None else inner_radius
        surface = pi * (radius - bore_radius) * (radius + bore_radius)
    elif kind == GeometryType.RECTANGLE:
        width1 = number(node, "x1_width", positive=True)
        width2 = number(node, "x2_width", positive=True)
        surface = width1 * width2
    else:
        outline, surface = _read_outline(
            node.outline, x1_unit_vector, x2_unit_vector, x3_unit_vector
        )

    return Geometry(
        path=path(node),
        type=kind,
        centre=centre,
        basis_x=-x1_unit_vector,  # To right-handed frame
        basis_y=x2_unit_vector,
        basis_z=x3_unit_vector,
        surface=surface,
        radius=radius,
        x1_width=width1,
        x2_width=width2,
        outline=outline,
        reported_surface=number(node, "surface", required=False, positive=True),
        inner_radius=inner_radius,
    )
