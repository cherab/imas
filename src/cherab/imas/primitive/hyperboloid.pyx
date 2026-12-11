"""Capped rotational hyperboloid primitive."""

cimport cython
from libc.float cimport DBL_EPSILON
from libc.math cimport INFINITY, fabs, fma, fmax, fmin, hypot, isfinite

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
    new_ray,
)
from raysect.core.math.cython cimport clamp, swap_double

from ._quadratic cimport ordered_roots

cdef double _SURFACE_OFFSET = 1e-9
cdef double _ROUNDING = 8 * DBL_EPSILON


cdef class Hyperboloid(Primitive):
    r"""Closed rotational segment of one sheet of a two-sheeted hyperboloid.

    The circular base is in the local XY plane at ``z=0``. The vertex is at
    ``z=height``. With :math:`u=h-z`, base radius :math:`R`, and axial semi-axis
    :math:`a`, the curved boundary is

    .. math::

        x^2+y^2 = R^2\frac{u(2a+u)}{h(2a+h)}, \qquad 0\le z\le h.

    :param float radius: Radius of the circular base in metres.
    :param float height: Distance from the base to the vertex in metres.
    :param float axial_semi_axis: Distance from the conic centre to the vertex in metres.
    :param _NodeBase or None parent: Parent in the Raysect scene graph.
    :param AffineMatrix3D or None transform: Local-to-parent transform.
    :param Material or None material: Material of the solid.
    :param str or None name: Name of the scene-graph node.
    :raises ValueError: If the dimensions are non-positive, non-finite, or outside numerical range.
    """

    cdef:
        double _radius, _height, _axial_semi_axis
        double _linear, _quadratic
        BoundingBox3D _bounds
        Ray _cached_ray
        Point3D _cached_origin
        Vector3D _cached_direction
        double _exit_distance
        bint _exit_on_base

    def __init__(
        self,
        double radius,
        double height,
        double axial_semi_axis,
        *,
        parent=None,
        transform=None,
        material=None,
        name=None,
    ):
        self._set_geometry(radius, height, axial_semi_axis)
        super().__init__(parent=parent, transform=transform, material=material, name=name)

    @property
    def radius(self):
        """Radius of the circular base in metres.

        :rtype: float
        """
        return self._radius

    @radius.setter
    def radius(self, double value):
        self._set_geometry(value, self._height, self._axial_semi_axis)
        self.notify_geometry_change()

    @property
    def height(self):
        """Distance from the base to the vertex in metres.

        :rtype: float
        """
        return self._height

    @height.setter
    def height(self, double value):
        self._set_geometry(self._radius, value, self._axial_semi_axis)
        self.notify_geometry_change()

    @property
    def axial_semi_axis(self):
        """Distance from the conic centre to the vertex in metres.

        :rtype: float
        """
        return self._axial_semi_axis

    @axial_semi_axis.setter
    def axial_semi_axis(self, double value):
        self._set_geometry(self._radius, self._height, value)
        self.notify_geometry_change()

    @cython.cdivision(True)
    cdef void _set_geometry(self, double radius, double height, double axial_semi_axis):
        cdef double scale, axial, depth, linear, quadratic
        cdef BoundingBox3D bounds
        if not isfinite(radius) or radius <= 0:
            raise ValueError("radius must be finite and positive.")
        if not isfinite(height) or height <= 0:
            raise ValueError("height must be finite and positive.")
        if not isfinite(axial_semi_axis) or axial_semi_axis <= 0:
            raise ValueError("axial_semi_axis must be finite and positive.")

        # In normalized coordinates the radial square is s * (linear + quadratic * s).
        scale = fmax(height, axial_semi_axis)
        axial, depth = 2 * (axial_semi_axis / scale), height / scale
        if axial < depth:
            linear = axial / (axial + depth)
            quadratic = 1 - linear
        else:
            quadratic = depth / (axial + depth)
            linear = 1 - quadratic
        if linear == 0:
            raise ValueError("The ratio of axial_semi_axis to height exceeds the numerical range.")
        bounds = new_boundingbox3d(
            new_point3d(-radius, -radius, 0),
            new_point3d(radius, radius, height),
        )
        self._radius, self._height, self._axial_semi_axis = radius, height, axial_semi_axis
        self._linear, self._quadratic = linear, quadratic
        self._bounds = bounds
        self._cached_ray = None

    @cython.cdivision(True)
    cpdef Intersection hit(self, Ray ray):
        """Find the first intersection within the ray's distance limit.

        :param Ray ray: Incident ray in world coordinates.
        :returns: The first intersection, or ``None`` if the ray misses.
        :rtype: Intersection or None
        """
        cdef:
            AffineMatrix3D transform = self.to_local()
            Point3D origin = ray.origin.transform(transform)
            Vector3D direction = ray.direction.transform(transform)
            double lo, hi, tolerance
            double near = INFINITY, far = INFINITY, base = INFINITY
            double distance, radius_at_base

        self._cached_ray = None
        if not self._bounds.intersect(new_ray(origin, direction, ray.max_distance), &lo, &hi):
            return None
        lo, hi = fmax(0, lo), fmin(ray.max_distance, hi)
        if lo > hi or not isfinite(lo):
            return None

        tolerance = self._curve_distances(origin, direction, lo, hi, &near, &far)
        if direction.z != 0:
            distance = -origin.z / direction.z
            if 0 <= distance <= ray.max_distance:
                radius_at_base = hypot(
                    fma(distance, direction.x, origin.x),
                    fma(distance, direction.y, origin.y),
                )
                if radius_at_base / self._radius <= 1 + _ROUNDING:
                    base = distance
                    if fabs(near - base) <= tolerance:
                        near = INFINITY
                    if fabs(far - base) <= tolerance:
                        far = INFINITY

        if near > far:
            swap_double(&near, &far)
        if far - near <= tolerance:
            far = INFINITY
        if base < near:
            far, near = near, base
        elif base < far:
            far = base
        if not isfinite(near):
            return None
        if isfinite(far):
            self._cached_ray = ray
            self._cached_origin = origin
            self._cached_direction = direction
            self._exit_distance = far
            self._exit_on_base = far == base
        return self._intersection(ray, origin, direction, near, near == base)

    @cython.cdivision(True)
    cdef double _curve_distances(
        self,
        Point3D origin,
        Vector3D direction,
        double lo,
        double hi,
        double *near,
        double *far,
    ):
        cdef:
            double dx = direction.x / self._radius
            double dy = direction.y / self._radius
            double dz = direction.z / self._height
            double scale = fmax(fmax(fabs(dx), fabs(dy)), fabs(dz))
            double x, y, z, s, a, b, c, stationary, offset = lo
            double radial, axial, radial_term, tolerance, t0, t1
            double linear = self._linear, quadratic = self._quadratic

        if scale == 0 or not isfinite(scale):
            return 0
        dx, dy, dz = dx / scale, dy / scale, dz / scale
        x = fma(lo, direction.x, origin.x) / self._radius
        y = fma(lo, direction.y, origin.y) / self._radius
        z = fma(lo, direction.z, origin.z) / self._height
        s = 1 - z
        a = dx * dx + dy * dy - quadratic * dz * dz
        b = 2 * (x * dx + y * dy) + (linear + 2 * quadratic * s) * dz
        stationary = lo - (b / (2 * a)) / scale if a != 0 else INFINITY
        if lo <= stationary <= hi and isfinite(stationary):
            # Centre the quadratic at its extremum to resolve grazing contacts.
            offset, b = stationary, 0
            x = fma(offset, direction.x, origin.x) / self._radius
            y = fma(offset, direction.y, origin.y) / self._radius
            z = fma(offset, direction.z, origin.z) / self._height
            s = 1 - z

        if z < s:
            # Near the base, use the radial difference from the rim.
            radial = hypot(x, y)
            radial_term = (radial - 1) * (radial + 1)
            axial = z * (linear + quadratic * (2 - z))
        else:
            radial_term = x * x + y * y
            axial = -s * (linear + quadratic * s)
        c = radial_term + axial
        if b == 0 and fabs(c) <= _ROUNDING * (fabs(radial_term) + fabs(axial)):
            c = 0

        tolerance = _ROUNDING * fmax(1 / scale, fmax(fabs(lo), fabs(hi)))
        if ordered_roots(a, b, c, &t0, &t1):
            t0 = offset + t0 / scale
            t1 = offset + t1 / scale
            # The slab excludes the opposite sheet and continues only up to the base.
            if lo - tolerance <= t0 <= hi + tolerance and isfinite(t0):
                near[0] = clamp(t0, lo, hi)
            if lo - tolerance <= t1 <= hi + tolerance and isfinite(t1):
                far[0] = clamp(t1, lo, hi)
        return tolerance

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
            ray,
            self._cached_origin,
            self._cached_direction,
            self._exit_distance,
            self._exit_on_base,
        )

    @cython.cdivision(True)
    cdef Intersection _intersection(
        self,
        Ray ray,
        Point3D origin,
        Vector3D direction,
        double distance,
        bint base,
    ):
        cdef:
            double x = fma(distance, direction.x, origin.x)
            double y = fma(distance, direction.y, origin.y)
            double z = 0 if base else clamp(fma(distance, direction.z, origin.z), 0, self._height)
            double s, scale, step, nx, ny, nz, fraction, mid
            Normal3D normal
            Point3D inside, outside

        if base:
            normal = new_normal3d(0, 0, -1)
        else:
            s = 1 - z / self._height
            scale = fmin(self._radius, self._height)
            normal = new_normal3d(
                (2 * (x / self._radius)) * (scale / self._radius),
                (2 * (y / self._radius)) * (scale / self._radius),
                (self._linear + 2 * self._quadratic * s) * (scale / self._height),
            ).normalise()

        step = fmax(_SURFACE_OFFSET, _ROUNDING * fmax(hypot(x, y), z))
        nx, ny, nz = normal.x * step, normal.y * step, normal.z * step
        inside = new_point3d(x - nx, y - ny, z - nz)
        outside = new_point3d(x + nx, y + ny, z + nz)
        if not self._contains_local(inside):
            # A normal offset at the rim can cross the adjacent face.
            mid = self._height / 2
            fraction = fmin(0.5, step / hypot(hypot(x, y), z - mid))
            inside = new_point3d(x * (1 - fraction), y * (1 - fraction), z + fraction * (mid - z))
        return new_intersection(
            ray,
            distance,
            self,
            new_point3d(x, y, z),
            inside,
            outside,
            normal,
            direction.dot(normal) > 0,
            self.to_local(),
            self.to_root(),
        )

    @cython.cdivision(True)
    cdef bint _contains_local(self, Point3D point) noexcept:
        cdef double x = point.x / self._radius
        cdef double y = point.y / self._radius
        cdef double s = 1 - point.z / self._height
        return (
            0 <= point.z <= self._height
            and x * x + y * y <= s * (self._linear + self._quadratic * s)
        )

    cpdef bint contains(self, Point3D p) except -1:
        """Check whether a point is enclosed by the hyperboloid.

        :param Point3D p: Point in world coordinates.
        :returns: ``True`` if the point lies inside or on the surface.
        :rtype: bool
        """
        return self._contains_local(p.transform(self.to_local()))

    cpdef BoundingBox3D bounding_box(self):
        """Return a padded axis-aligned box enclosing the hyperboloid.

        :returns: Bounding box in world coordinates.
        :rtype: BoundingBox3D
        """
        cdef AffineMatrix3D local_to_world = self.to_root()
        cdef BoundingBox3D world_box = BoundingBox3D()
        cdef Point3D corner
        for corner in self._bounds.vertices():
            world_box.extend(corner.transform(local_to_world), _SURFACE_OFFSET)
        return world_box

    cpdef object instance(
        self,
        object parent=None,
        AffineMatrix3D transform=None,
        Material material=None,
        str name=None,
    ):
        """Create another hyperboloid with the same dimensions.

        :param _NodeBase or None parent: Parent in the Raysect scene graph.
        :param AffineMatrix3D or None transform: Local-to-parent transform of the new instance.
        :param Material or None material: Material of the new instance.
        :param str or None name: Name of the new scene-graph node.
        :returns: A new hyperboloid with the same geometry.
        :rtype: Hyperboloid
        """
        return Hyperboloid(
            self._radius,
            self._height,
            self._axial_semi_axis,
            parent=parent,
            transform=transform,
            material=material,
            name=name,
        )
