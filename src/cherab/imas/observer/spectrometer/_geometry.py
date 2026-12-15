"""Raysect primitives for optical elements in spectrometer IDSs."""

from __future__ import annotations

from itertools import pairwise
from math import copysign, hypot, sqrt

from numpy import asarray
from raysect.core import Primitive
from raysect.core.math import (
    AffineMatrix3D,
    Point3D,
    Vector3D,
    rotate_basis,
    translate,
    triangulate2d,
)
from raysect.core.scenegraph._nodebase import _NodeBase
from raysect.optical.material import Material
from raysect.primitive import Box, Cylinder, Intersect, Mesh, Parabola, Sphere, Subtract

from ...ids.spectrometer import (
    CurvatureType,
    Geometry,
    GeometryType,
    OpticalElement,
    OpticalElementType,
)
from ...primitive import Ellipsoid, EvenAsphere, Hyperboloid

# Keep CSG caps away from the single optical face and extend bore cutters through both caps.
_FACE_CLEARANCE = 1e-6
_ORIGIN = Point3D(0, 0, 0)
_X = Vector3D(1, 0, 0)
_Y = Vector3D(0, 1, 0)
_Z = Vector3D(0, 0, 1)


def _axis_rotation(axis: Vector3D) -> AffineMatrix3D:
    up = _Y if abs(axis.y) < 0.9 * axis.length else _X
    return rotate_basis(axis, up)


def _half_widths(geometry: Geometry) -> tuple[float, float]:
    if geometry.x1_width is None or geometry.x2_width is None:
        raise ValueError(f"{geometry.path}: rectangular geometry requires both widths.")
    return geometry.x1_width / 2, geometry.x2_width / 2


def _outline_prism(outline: list[Point3D], z_min: float, z_max: float) -> Primitive:
    xy = [(point.x, point.y) for point in outline]
    count = len(xy)
    edges = [a.vector_to(b) for a, b in pairwise([*outline, outline[0]])]
    if all(a.cross(b).z >= 0 for a, b in pairwise([*edges, edges[0]])):
        # Half-space cuts keep convex caps free of internal triangle edges in CSG.
        xs, ys = zip(*xy, strict=True)
        stock = Box(
            Point3D(min(xs) - _FACE_CLEARANCE, min(ys) - _FACE_CLEARANCE, z_min),
            Point3D(max(xs) + _FACE_CLEARANCE, max(ys) + _FACE_CLEARANCE, z_max),
        )
        reach = 2 * max(hypot(x, y) for x, y in xy) + max(abs(z_min), abs(z_max)) + _FACE_CLEARANCE
        lower, upper = Point3D(-reach, -reach, 0), Point3D(reach, reach, reach)
        for start, edge in zip(outline, edges, strict=True):
            clip = Box(lower, upper, transform=translate(*start) * rotate_basis(_Z.cross(edge), _Z))
            stock = Intersect(stock, clip)
        return stock

    vertices = [(x, y, z) for z in (z_max, z_min) for x, y in xy]
    # Raysect triangulates clockwise, which faces outwards only on the bottom cap.
    triangles = triangulate2d(asarray(xy)).tolist()
    top = [(c, b, a) for a, b, c in triangles]
    bottom = [(a + count, b + count, c + count) for a, b, c in triangles]
    sides = []
    for i in range(count):
        j = (i + 1) % count
        sides.extend(((i, i + count, j + count), (i, j + count, j)))
    return Mesh(vertices, top + bottom + sides, closed=True, smoothing=False)


def _opening(geometry: Geometry, z_min: float, z_max: float) -> Primitive:
    match geometry.type:
        case GeometryType.CIRCULAR if geometry.radius is not None:
            height = z_max - z_min
            cylinder = Cylinder(geometry.radius, height, transform=translate(0, 0, z_min))
            if geometry.inner_radius:
                bore = Cylinder(
                    geometry.inner_radius,
                    height + 2 * _FACE_CLEARANCE,
                    transform=translate(0, 0, z_min - _FACE_CLEARANCE),
                )
                return Subtract(cylinder, bore)
            return cylinder
        case GeometryType.RECTANGLE:
            x, y = _half_widths(geometry)
            return Box(Point3D(-x, -y, z_min), Point3D(x, y, z_max))
        case GeometryType.OUTLINE if geometry.outline is not None:
            return _outline_prism(geometry.outline, z_min, z_max)
        case _:
            raise ValueError(f"{geometry.path}: incomplete opening geometry.")


def _opening_extents(geometry: Geometry) -> tuple[float, float, float]:
    match geometry.type:
        case GeometryType.CIRCULAR if geometry.radius is not None:
            return (geometry.radius,) * 3
        case GeometryType.RECTANGLE:
            x, y = _half_widths(geometry)
            return x, y, hypot(x, y)
        case GeometryType.OUTLINE if geometry.outline is not None:
            return (
                max(abs(point.x) for point in geometry.outline),
                max(abs(point.y) for point in geometry.outline),
                max(hypot(point.x, point.y) for point in geometry.outline),
            )
        case _:
            raise ValueError(f"{geometry.path}: incomplete opening geometry.")


def _round_mirror(element: OpticalElement) -> Primitive:
    geometry = element.geometry
    surface = element.front_surface
    x, y, radial = _opening_extents(geometry)
    match surface.type:
        case CurvatureType.SPHERICAL:
            distance, radius = radial, surface.x1_radius
            cylinder = None
        case CurvatureType.CYLINDRICAL_X1:
            distance, radius = x, surface.x1_radius
            cylinder = _Y, y + _FACE_CLEARANCE
        case _:
            distance, radius = y, surface.x2_radius
            cylinder = _X, x + _FACE_CLEARANCE
    if radius is None or abs(radius) <= distance:
        raise ValueError(f"{element.path}: opening must lie inside the curvature domain.")

    size = abs(radius)
    sag = copysign(distance**2 / (size + sqrt((size - distance) * (size + distance))), radius)
    # Keep only the branch through the front anchor at z = 0.
    z_min = max(radius, sag - _FACE_CLEARANCE) if radius < 0 else -_FACE_CLEARANCE
    z_max = min(radius, sag + _FACE_CLEARANCE) if radius > 0 else _FACE_CLEARANCE
    centre = Point3D(0, 0, radius)
    if cylinder is None:
        support = Sphere(size, transform=translate(*centre))
    else:
        axis, half_length = cylinder
        support = Cylinder(
            size,
            2 * half_length,
            transform=translate(*(centre - axis * half_length)) * rotate_basis(axis, _Z),
        )
    stock = _opening(geometry, z_min, z_max)
    return Intersect(stock, support) if radius < 0 else Subtract(stock, support)


def _parabolic_mirror(element: OpticalElement) -> Primitive:
    geometry = element.geometry
    focus = element.front_surface.focus_1
    if focus is None:
        raise ValueError(f"{element.path}: a parabolic surface requires a focus.")
    offset = focus.transform(geometry.transform.inverse())
    focal_length = abs(offset.z)
    if focal_length == 0:
        raise ValueError(f"{element.path}: the parabolic focus must be displaced along the axis.")
    if hypot(offset.x, offset.y) > 1e-9 * focal_length:
        raise NotImplementedError(f"{element.path}: tilted paraboloid axes are unsupported.")

    radial = _opening_extents(geometry)[2]
    sag = radial**2 / (4 * focal_length)
    height = sag + 2 * _FACE_CLEARANCE
    radius = sqrt(4 * focal_length * height)
    # Raysect's vertex is at +height and its solid opens towards local -z.
    if offset.z < 0:
        support = Parabola(radius, height, transform=translate(0, 0, -height))
        return Intersect(_opening(geometry, -sag - _FACE_CLEARANCE, _FACE_CLEARANCE), support)
    rotation = _axis_rotation(-_Z)
    support = Parabola(radius, height, transform=translate(0, 0, height) * rotation)
    return Subtract(_opening(geometry, -_FACE_CLEARANCE, sag + _FACE_CLEARANCE), support)


def _aspheric_mirror(element: OpticalElement) -> Primitive:
    geometry = element.geometry
    surface = element.front_surface
    radius = surface.x1_radius
    conic = surface.conic_constant
    if radius is None or conic is None:
        raise ValueError(
            f"{element.path}: an even asphere requires a vertex radius and conic constant."
        )
    coefficients = () if surface.coefficients is None else surface.coefficients
    radial = _opening_extents(geometry)[2]
    try:
        support = EvenAsphere(radial, radius, conic, coefficients)
    except ValueError as exc:
        raise ValueError(f"{element.path}: {exc}") from exc

    height = support.height
    if radius < 0:
        support.transform = translate(0, 0, -height)
        return Intersect(_opening(geometry, -height - _FACE_CLEARANCE, _FACE_CLEARANCE), support)

    # Keep the stock cap just inside the cutter to avoid coincident CSG faces.
    stock_top = height - min(1e-9, height / 2)
    support.transform = translate(0, 0, height) * _axis_rotation(-_Z)
    return Subtract(_opening(geometry, -_FACE_CLEARANCE, stock_top), support)


def _focal_mirror(element: OpticalElement) -> Primitive:
    geometry = element.geometry
    surface = element.front_surface
    if surface.focus_1 is None or surface.focus_2 is None:
        raise ValueError(f"{element.path}: a focal conic requires two foci.")

    to_local = geometry.transform.inverse()
    first, second = surface.focus_1.transform(to_local), surface.focus_2.transform(to_local)
    focus_line = first.vector_to(second)
    centre = first + focus_line * 0.5
    focal_half = focus_line.length / 2
    axis = focus_line.normalise() if focal_half else _Z
    d1, d2 = first.distance_to(_ORIGIN), second.distance_to(_ORIGIN)
    hyperbolic = surface.type == CurvatureType.HYPERBOLIC
    a = (abs(d1 - d2) if hyperbolic else d1 + d2) / 2
    b2 = abs(a - focal_half) * (a + focal_half)
    if not (0 < a < focal_half if hyperbolic else a > focal_half):
        raise ValueError(f"{element.path}: foci and anchor define a degenerate focal conic.")

    # The implicit polynomial is |p-C|² + k ((p-C)·axis)² -/+ b².
    # At the IDS anchor p=0 it vanishes. Its z derivative selects the projected branch.
    k = -((focal_half / a) ** 2)
    offset = _ORIGIN.vector_to(centre)
    linear = offset + axis * (k * offset.dot(axis))
    if linear.z == 0:
        raise ValueError(
            f"{element.path}: the focal conic is tangent to the projection at its anchor."
        )
    lateral = hypot(axis.x, axis.y)
    radial = _opening_extents(geometry)[2]
    az = 1 + k * axis.z**2
    l_span = abs(k * axis.z) * lateral * radial
    c_max = (1 + abs(k) * lateral**2) * radial**2 + 2 * radial * hypot(linear.x, linear.y)
    l_min = abs(linear.z) - l_span
    if l_min > 0:
        extent = c_max / l_min
    elif not hyperbolic:
        extent = abs(centre.z) + hypot(a * axis.z, sqrt(b2) * lateral)
    elif az != 0:
        l_max = abs(linear.z) + l_span
        extent = (l_max + hypot(l_max, sqrt(abs(az) * c_max))) / abs(az)
    else:
        raise ValueError(f"{element.path}: the hyperbolic branch has no finite projection bound.")
    extent += _FACE_CLEARANCE
    stock = _opening(geometry, -extent, extent)

    # Cut the stock at the plane where the z derivative vanishes, between the two roots.
    sign = copysign(1, -linear.z)
    branch = Vector3D(k * axis.z * axis.x, k * axis.z * axis.y, az) * sign
    back = -abs(linear.z) / branch.length
    reach = hypot(radial, extent) + _FACE_CLEARANCE
    if back > -reach:
        clip = Box(
            Point3D(-reach, -reach, back),
            Point3D(reach, reach, reach),
            transform=_axis_rotation(branch),
        )
        stock = Intersect(stock, clip)

    if hyperbolic:
        if offset.dot(axis) > 0:
            axis = -axis
        vertex = centre + axis * a
        # Bound the stock along the conic axis so the cap cannot cut the optical face.
        height = lateral * radial + abs(axis.z) * extent + vertex.vector_to(_ORIGIN).dot(axis)
        height = max(height, 0) + _FACE_CLEARANCE
        base = vertex + axis * height
        support = Hyperboloid(
            sqrt(b2) / a * sqrt(height * (2 * a + height)),
            height,
            a,
            transform=translate(*base) * _axis_rotation(-axis),
        )
    else:
        support = Ellipsoid(
            sqrt(b2),
            sqrt(b2),
            a,
            transform=translate(*centre) * _axis_rotation(axis),
        )
    return Intersect(stock, support) if sign > 0 else Subtract(stock, support)


def _build_optical_element(
    element: OpticalElement,
    *,
    material: Material,
    parent: _NodeBase | None = None,
) -> Primitive:
    """Build one optical element in the coordinate frame of a Raysect parent.

    Parameters
    ----------
    element
        Optical element returned by the spectrometer IDS loader.
    material
        Raysect material assigned to the optical element.
    parent
        Optional Raysect parent whose frame is used for the IDS coordinates.

    Returns
    -------
    Primitive
        A clipped mirror interface, planar window or planar annular diaphragm.

    Raises
    ------
    ValueError
        If the optical prescription is missing or inconsistent.
    NotImplementedError
        If the element requires an unsupported optical prescription or diaphragm geometry.
    """
    geometry = element.geometry
    curvature = element.front_surface.type
    match element.type, curvature:
        case OpticalElementType.DIAPHRAGM, _:
            if curvature != CurvatureType.PLANAR or not geometry.inner_radius:
                raise NotImplementedError(
                    f"{element.path}: a diaphragm requires a planar annulus with a specified bore."
                )
            primitive = _opening(geometry, -(element.thickness or _FACE_CLEARANCE), 0)
        case OpticalElementType.LENS, _:
            if element.back_surface is None or element.thickness is None:
                raise ValueError(f"{element.path}: a window requires a rear surface and thickness.")
            if (
                curvature != CurvatureType.PLANAR
                or element.back_surface.type != CurvatureType.PLANAR
            ):
                raise NotImplementedError(f"{element.path}: curved lenses are unsupported.")
            primitive = _opening(geometry, -element.thickness, 0)
        case _, CurvatureType.PLANAR:
            primitive = _opening(geometry, -_FACE_CLEARANCE, 0)
        case (
            _,
            CurvatureType.SPHERICAL | CurvatureType.CYLINDRICAL_X1 | CurvatureType.CYLINDRICAL_X2,
        ):
            primitive = _round_mirror(element)
        case _, CurvatureType.PARABOLIC:
            primitive = _parabolic_mirror(element)
        case _, CurvatureType.EVEN_ASPHERE:
            primitive = _aspheric_mirror(element)
        case _, CurvatureType.ELLIPTICAL | CurvatureType.HYPERBOLIC:
            primitive = _focal_mirror(element)
        case _:
            raise NotImplementedError(
                f"{element.path}: unsupported mirror curvature {curvature.name}."
            )

    # Preserve the local placement of primitives whose origin is at the back cap.
    primitive.transform = geometry.transform * primitive.transform
    primitive.material = material
    primitive.name = element.name or element.path
    primitive.parent = parent
    return primitive
