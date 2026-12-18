"""Absorbing enclosure for an optical instrument."""

from __future__ import annotations

from collections.abc import Sequence
from math import prod
from typing import Protocol

from numpy import asarray
from numpy.linalg import eigh
from raysect.core import Node, Primitive
from raysect.core.boundingbox import BoundingBox3D
from raysect.core.math import AffineMatrix3D, Point3D, Vector3D, rotate_basis, translate
from raysect.optical.material import AbsorbingSurface
from raysect.primitive import Box, Subtract

from ...ids.optics import (
    FibreBundle,
    Geometry,
    OpticalElement,
    OpticalElementType,
)
from ._geometry import _FACE_CLEARANCE, _opening

_WALL_CLEARANCE = 1e-3
_WALL_THICKNESS = 2e-3


class _OpticalChannel(Protocol):
    """Geometry used to fit the enclosure and locate its openings."""

    fibre_bundle: FibreBundle | None
    optical_elements: list[OpticalElement]
    apertures: list[Geometry]


def _nominal_exit(bundle: FibreBundle, elements: list[OpticalElement]) -> tuple[Point3D, Vector3D]:
    """Estimate the exit direction from the last element in IDS order.

    Returns
    -------
    tuple[Point3D, Vector3D]
        Exit point and direction in the IDS Cartesian frame.
    """
    entrance = bundle.geometry
    if not elements:
        return entrance.centre, entrance.basis_z

    previous = elements[-2].geometry if len(elements) > 1 else entrance
    last = elements[-1]
    outgoing = previous.centre.vector_to(last.geometry.centre)
    if not outgoing.length:
        outgoing = entrance.basis_z
    if last.type == OpticalElementType.MIRROR:
        normal = last.geometry.basis_z
        outgoing = outgoing - 2 * outgoing.dot(normal) * normal
    return last.geometry.centre, outgoing.normalise()


def _exit_face(centre: Point3D, direction: Vector3D, bounds: BoundingBox3D) -> tuple[int, bool]:
    """Identify the first interior wall reached along the nominal exit direction.

    Returns
    -------
    tuple[int, bool]
        Wall axis index and whether the wall is on the positive side.
    """
    _, axis, positive = min(
        (
            ((bounds.upper if step > 0 else bounds.lower)[axis] - centre[axis]) / step,
            axis,
            step > 0,
        )
        for axis, step in enumerate(direction)
        if step
    )
    return axis, positive


def _fit_housing(
    root: Node,
    channels: Sequence[_OpticalChannel],
    primitives: list[Primitive],
    apertures: list[Geometry],
    exit_centres: list[Point3D],
) -> tuple[AffineMatrix3D, BoundingBox3D]:
    """Compare boxes in the Cartesian frame and the optical train's principal axes.

    Returns
    -------
    tuple[AffineMatrix3D, BoundingBox3D]
        Transform from the selected housing frame to the IDS frame, and the cavity bounds.
    """
    bundles = [bundle for channel in channels if (bundle := channel.fibre_bundle) is not None]
    centres = asarray(
        [tuple(bundle.geometry.centre) for bundle in bundles]
        + [
            tuple(element.geometry.centre)
            for channel in channels
            for element in channel.optical_elements
        ]
    )
    centre = centres.mean(axis=0)
    offsets = centres - centre
    _, axes = eigh(offsets.T @ offsets)
    origin = translate(*centre)
    principal_frame = origin * rotate_basis(Vector3D(*axes[:, 2]), Vector3D(*axes[:, 1]))

    # Attach the section primitives while measuring their bounds, then discard them.
    aperture_node = Node(parent=root)
    for aperture in apertures:
        section = _opening(aperture, -_FACE_CLEARANCE, _FACE_CLEARANCE)
        section.transform = aperture.transform * section.transform
        section.parent = aperture_node
        primitives.append(section)

    initial_transform = root.transform
    root.parent = Node()
    candidates: list[tuple[AffineMatrix3D, BoundingBox3D]] = []
    try:
        for frame in (origin, principal_frame):
            to_housing = frame.inverse()
            root.transform = to_housing
            # Ask each primitive for bounds directly in the candidate frame.
            bounds = BoundingBox3D()
            for primitive in primitives:
                bounds.union(primitive.bounding_box())
            for bundle in bundles:
                bounds.extend(bundle.geometry.centre.transform(to_housing))
                for position in bundle.positions:
                    bounds.extend(position.transform(to_housing), bundle.fibre_radius)
            for point in exit_centres:
                bounds.extend(point.transform(to_housing))
            bounds.pad(_WALL_CLEARANCE)
            candidates.append((frame, bounds))
    finally:
        root.parent = None
        root.transform = initial_transform
        aperture_node.parent = None
    return min(
        candidates,
        key=lambda fit: prod(fit[1].extent(axis) + 2 * _WALL_THICKNESS for axis in range(3)),
    )


def _exit_clearance(
    last: Primitive, exit_frame: AffineMatrix3D, to_housing: AffineMatrix3D, corners: list[Point3D]
) -> Box:
    """Extend the final element's projected bounds along the nominal exit direction.

    Returns
    -------
    Box
        Cutter in the housing frame for clearance where the exit crosses an adjacent wall.
    """
    to_exit = exit_frame.inverse()
    clearance = BoundingBox3D()
    for corner in last.bounding_box().vertices():
        clearance.extend(corner.transform(to_exit))
    clearance.pad(_WALL_CLEARANCE)
    transform = to_housing * exit_frame
    housing_to_exit = transform.inverse()
    clearance.upper.z = (
        max(corner.transform(housing_to_exit).z for corner in corners) + _FACE_CLEARANCE
    )
    return Box(clearance.lower, clearance.upper, transform=transform)


def _build_housing(
    root: Node,
    channels: Sequence[_OpticalChannel],
    optics: Sequence[list[Primitive]],
) -> Subtract:
    """Enclose the optics and fibre cores with a port for each channel.

    Supply a detached root and its primitives grouped in IDS channel order.
    Raysect then reports bounds in the IDS Cartesian frame.

    Returns
    -------
    Subtract
        Housing attached to the instrument root.
    """
    # As in the bolometer housing, the first aperture faces the exterior.
    apertures = [channel.apertures[0] for channel in channels if channel.apertures]
    exits: list[tuple[Point3D, Vector3D, Primitive | None]] = []
    if not apertures:
        for elements, prescription in zip(optics, channels, strict=True):
            bundle = prescription.fibre_bundle
            if bundle is not None:
                centre, direction = _nominal_exit(bundle, prescription.optical_elements)
                exits.append((centre, direction, elements[-1] if elements else None))

    primitives = [element for elements in optics for element in elements]
    to_parent, bounds = _fit_housing(
        root, channels, primitives, apertures, [centre for centre, _, _ in exits]
    )
    to_housing = to_parent.inverse()
    wall = Vector3D(_WALL_THICKNESS, _WALL_THICKNESS, _WALL_THICKNESS)
    inner = Box(bounds.lower, bounds.upper)
    outer = Box(bounds.lower - wall, bounds.upper + wall)
    corners = outer.bounding_box().vertices()
    housing = Subtract(outer, inner)

    for aperture in apertures:
        # Start inside the cavity and extend along IDS +X3 through the wall facing the plasma.
        transform = to_housing * aperture.transform
        to_aperture = transform.inverse()
        end = max(corner.transform(to_aperture).z for corner in corners) + _FACE_CLEARANCE
        opening = _opening(aperture, -_FACE_CLEARANCE, end)
        opening.transform = transform * opening.transform
        housing = Subtract(housing, opening)

    # With no measured aperture, open the nominal exit face and clear its adjacent walls.
    exit_faces: set[tuple[int, bool]] = set()
    for centre, direction, last in exits:
        exit_faces.add(
            _exit_face(centre.transform(to_housing), direction.transform(to_housing), bounds)
        )
        if last is not None:
            exit_frame = translate(*centre) * rotate_basis(direction, direction.orthogonal())
            housing = Subtract(housing, _exit_clearance(last, exit_frame, to_housing, corners))
    for axis, positive in sorted(exit_faces):
        lower, upper = bounds.lower.copy(), bounds.upper.copy()
        if positive:
            upper[axis] = outer.upper[axis] + _FACE_CLEARANCE
        else:
            lower[axis] = outer.lower[axis] - _FACE_CLEARANCE
        housing = Subtract(housing, Box(lower, upper))

    housing.name = f"{root.name}-housing"
    housing.material = AbsorbingSurface()
    housing.transform = to_parent
    housing.parent = root
    return housing
