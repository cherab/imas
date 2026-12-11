"""Triaxial ellipsoid primitive."""

cimport cython
from libc.math cimport fabs, fma, fmax, fmin, hypot, isfinite

from raysect.core cimport (
    AffineMatrix3D,
    BoundingBox3D,
    Intersection,
    Material,
    Normal3D,
    Point3D,
    Primitive,
    Ray,
    Vector3D,
    new_boundingbox3d,
    new_intersection,
    new_normal3d,
    new_point3d,
)
from raysect.core.math.cython cimport solve_quadratic, swap_double

cdef double _SURFACE_OFFSET = 1e-9


cdef double _checked_radius(double value, str parameter) except -1:
    if not isfinite(value) or value <= 0:
        raise ValueError(f"{parameter} must be finite and positive.")
    return value


cdef class Ellipsoid(Primitive):
    """Closed triaxial ellipsoid centred at the local origin.

    Its boundary satisfies ``(x/a)**2 + (y/b)**2 + (z/c)**2 = 1``.

    :param float x_radius: Semi-axis length along local X in metres.
    :param float y_radius: Semi-axis length along local Y in metres.
    :param float z_radius: Semi-axis length along local Z in metres.
    :param _NodeBase or None parent: Parent in the Raysect scene graph.
    :param AffineMatrix3D or None transform: Local-to-parent transform.
    :param Material or None material: Material of the ellipsoid.
    :param str or None name: Name of the scene-graph node.
    :raises ValueError: If any semi-axis length is non-positive or non-finite.
    """

    cdef:
        double _x_radius, _y_radius, _z_radius
        Point3D _cached_origin
        Vector3D _cached_direction
        Ray _cached_ray
        double _exit_distance

    def __init__(
        self,
        double x_radius,
        double y_radius,
        double z_radius,
        *,
        parent=None,
        transform=None,
        material=None,
        name=None,
    ):
        self._x_radius = _checked_radius(x_radius, "x_radius")
        self._y_radius = _checked_radius(y_radius, "y_radius")
        self._z_radius = _checked_radius(z_radius, "z_radius")
        super().__init__(parent=parent, transform=transform, material=material, name=name)

    @property
    def x_radius(self):
        """Semi-axis length along local X in metres.

        :rtype: float
        """
        return self._x_radius

    @x_radius.setter
    def x_radius(self, double value):
        self._x_radius = _checked_radius(value, "x_radius")
        self._radius_changed()

    @property
    def y_radius(self):
        """Semi-axis length along local Y in metres.

        :rtype: float
        """
        return self._y_radius

    @y_radius.setter
    def y_radius(self, double value):
        self._y_radius = _checked_radius(value, "y_radius")
        self._radius_changed()

    @property
    def z_radius(self):
        """Semi-axis length along local Z in metres.

        :rtype: float
        """
        return self._z_radius

    @z_radius.setter
    def z_radius(self, double value):
        self._z_radius = _checked_radius(value, "z_radius")
        self._radius_changed()

    cdef void _radius_changed(self):
        self._cached_ray = None
        self.notify_geometry_change()

    @cython.cdivision(True)
    cpdef Intersection hit(self, Ray ray):
        """Find the first intersection within the ray's distance limit.

        :param Ray ray: Incident ray in world coordinates.
        :returns: The first intersection, or ``None`` if the ray misses.
        :rtype: Intersection or None
        """
        cdef:
            AffineMatrix3D world_to_local = self.to_local()
            Point3D origin = ray.origin.transform(world_to_local)
            Vector3D direction = ray.direction.transform(world_to_local)
            double ox, oy, oz, dx, dy, dz, scale, projection
            double a, b, c, near, far

        self._cached_ray = None

        # Scale to a unit sphere and bound the quadratic's leading coefficient between 1 and 3.
        ox = origin.x / self._x_radius
        oy = origin.y / self._y_radius
        oz = origin.z / self._z_radius
        dx = direction.x / self._x_radius
        dy = direction.y / self._y_radius
        dz = direction.z / self._z_radius
        scale = fmax(fmax(fabs(dx), fabs(dy)), fabs(dz))
        if scale == 0 or not isfinite(scale):
            return None
        dx /= scale
        dy /= scale
        dz /= scale
        a = dx * dx + dy * dy + dz * dz
        # Shift the origin to the closest approach to keep the discriminant well conditioned.
        projection = -(ox * dx + oy * dy + oz * dz) / a
        ox = fma(projection, dx, ox)
        oy = fma(projection, dy, oy)
        oz = fma(projection, dz, oz)
        b = 2 * (ox * dx + oy * dy + oz * dz)
        c = ox * ox + oy * oy + oz * oz - 1
        if c == 0:
            # The factored equation includes the double root at the origin for a tangent ray.
            near = 0
            far = -b / a
        elif not solve_quadratic(a, b, c, &near, &far):
            return None
        if near > far:
            swap_double(&near, &far)
        near = (projection + near) / scale
        far = (projection + far) / scale

        if near < 0:
            near = far
        if not 0 <= near <= ray.max_distance:
            return None
        if near < far <= ray.max_distance:
            self._cached_ray = ray
            self._cached_origin = origin
            self._cached_direction = direction
            self._exit_distance = far
        return self._intersection(ray, origin, direction, near)

    cpdef Intersection next_intersection(self):
        """Return the remaining intersection from the last ray query.

        :returns: The cached exit intersection, or ``None`` if there is none.
        :rtype: Intersection or None
        """
        cdef Ray ray = self._cached_ray
        if ray is None:
            return None
        self._cached_ray = None
        return self._intersection(
            ray, self._cached_origin, self._cached_direction, self._exit_distance,
        )

    @cython.cdivision(True)
    cdef Intersection _intersection(
        self,
        Ray ray,
        Point3D origin,
        Vector3D direction,
        double distance,
    ) noexcept:
        cdef Point3D point, inside, outside
        cdef Normal3D normal
        cdef double nx, ny, nz, fraction
        point = new_point3d(
            fma(distance, direction.x, origin.x),
            fma(distance, direction.y, origin.y),
            fma(distance, direction.z, origin.z),
        )
        normal = new_normal3d(
            (point.x / self._x_radius) / self._x_radius,
            (point.y / self._y_radius) / self._y_radius,
            (point.z / self._z_radius) / self._z_radius,
        ).normalise()
        nx = normal.x * _SURFACE_OFFSET
        ny = normal.y * _SURFACE_OFFSET
        nz = normal.z * _SURFACE_OFFSET
        inside = new_point3d(point.x - nx, point.y - ny, point.z - nz)
        outside = new_point3d(point.x + nx, point.y + ny, point.z + nz)
        if not self._contains_local(inside):
            # A normal offset can leave a sufficiently thin ellipsoid on the other side.
            fraction = fmin(0.5, _SURFACE_OFFSET / hypot(hypot(point.x, point.y), point.z))
            inside = new_point3d(
                point.x * (1 - fraction),
                point.y * (1 - fraction),
                point.z * (1 - fraction),
            )
        return new_intersection(
            ray,
            distance,
            self,
            point,
            inside,
            outside,
            normal,
            direction.dot(normal) > 0,
            self.to_local(),
            self.to_root(),
        )

    @cython.cdivision(True)
    cdef bint _contains_local(self, Point3D point) noexcept:
        cdef double x = point.x / self._x_radius
        cdef double y = point.y / self._y_radius
        cdef double z = point.z / self._z_radius
        return x * x + y * y + z * z <= 1

    cpdef bint contains(self, Point3D p) except -1:
        """Check whether a point is enclosed by the ellipsoid.

        :param Point3D p: Point in world coordinates.
        :returns: ``True`` if the point lies inside or on the surface.
        :rtype: bool
        """
        return self._contains_local(p.transform(self.to_local()))

    cpdef BoundingBox3D bounding_box(self):
        """Return a padded axis-aligned box enclosing the ellipsoid.

        :returns: Bounding box in world coordinates.
        :rtype: BoundingBox3D
        """
        cdef:
            AffineMatrix3D local_to_world = self.to_root()
            BoundingBox3D world_box = BoundingBox3D()
            BoundingBox3D local_box = new_boundingbox3d(
                new_point3d(-self._x_radius, -self._y_radius, -self._z_radius),
                new_point3d(self._x_radius, self._y_radius, self._z_radius),
            )
            Point3D corner

        for corner in local_box.vertices():
            world_box.extend(corner.transform(local_to_world), _SURFACE_OFFSET)
        return world_box

    cpdef object instance(
        self,
        object parent=None,
        AffineMatrix3D transform=None,
        Material material=None,
        str name=None,
    ):
        """Create another ellipsoid with the same semi-axis lengths.

        :param _NodeBase or None parent: Parent in the Raysect scene graph.
        :param AffineMatrix3D or None transform: Local-to-parent transform of the new instance.
        :param Material or None material: Material of the new instance.
        :param str or None name: Name of the new scene-graph node.
        :returns: A new ellipsoid with the same geometry.
        :rtype: Ellipsoid
        """
        return Ellipsoid(
            self._x_radius,
            self._y_radius,
            self._z_radius,
            parent=parent,
            transform=transform,
            material=material,
            name=name,
        )
