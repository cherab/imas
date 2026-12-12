"""Closed rotational even-asphere primitive."""

from array import array
from math import comb, fsum

cimport cython
from libc.float cimport DBL_EPSILON
from libc.math cimport INFINITY, fabs, fma, fmax, fmin, hypot, isfinite, nextafter, sqrt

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

from ._quadratic cimport ordered_roots

cdef double _SURFACE_OFFSET = 1e-9


cdef class _SagProfile:
    cdef:
        double radius, radius_squared, vertex_radius, conic_constant, height
        double scale, radicand, slope_bound, curvature_bound, rounding
        tuple coefficients
        bint conic_only
        const double[::1] power

    def __init__(self, double radius, double vertex_radius, double conic_constant, coefficients):
        cdef double rim_sag, slope, root_min
        if not isfinite(radius) or radius <= 0:
            raise ValueError("radius must be finite and positive.")
        if not isfinite(vertex_radius) or vertex_radius == 0:
            raise ValueError("vertex_radius must be finite and nonzero.")
        if not isfinite(conic_constant):
            raise ValueError("conic_constant must be finite.")
        self.radius = radius
        self.radius_squared = radius * radius
        self.vertex_radius = vertex_radius
        self.conic_constant = conic_constant
        self.coefficients = tuple(float(value) for value in coefficients)
        if not all(isfinite(value) for value in self.coefficients):
            raise ValueError("coefficients must be finite.")
        self.conic_only = not any(self.coefficients)
        self.scale = self.radius_squared / vertex_radius
        self.radicand = (1 + conic_constant) * (radius / vertex_radius)**2
        if self.radius_squared == 0 or not isfinite(self.scale) or not isfinite(self.radicand):
            raise ValueError("The asphere parameters exceed the numerical range.")
        if self.radicand > 1 or (self.radicand == 1 and not self.conic_only):
            raise ValueError("The radius exceeds the supported conic domain.")

        # Express the even powers in q = (r / radius)^2 over the unit interval.
        power = (
            (0.0, 0.0)
            if self.conic_only
            else (
                0.0,
                0.0,
                *(a * self.radius_squared**i for i, a in enumerate(self.coefficients, 2)),
            )
        )
        if not all(isfinite(value) for value in power):
            raise ValueError("The sag coefficients exceed the numerical range.")
        self.power = array("d", power)
        rim_sag = self.sag(1.0, &slope)
        if rim_sag == 0 or not isfinite(rim_sag):
            raise ValueError("The rim sag must be finite and nonzero.")
        if rim_sag < 0:
            self.scale = -self.scale
            power = tuple(-value for value in power)
            self.power = array("d", power)
        self.height = fabs(rim_sag)

        if not self.conic_only:
            # Bernstein control points bound the polynomial and its derivatives on [0, 1].
            degree = len(power) - 1
            values = [
                fsum(power[j] * comb(i, j) / comb(degree, j) for j in range(i + 1))
                for i in range(degree + 1)
            ]
            slopes = [degree * (b - a) for a, b in zip(values, values[1:])]
            curvatures = [(degree - 1) * (b - a) for a, b in zip(slopes, slopes[1:])]
            root_min = sqrt(fmin(1.0, 1 - self.radicand))
            self.slope_bound = fabs(self.scale) / (2 * root_min) + max(map(abs, slopes))
            self.curvature_bound = fabs(self.scale * self.radicand) / (4 * root_min**3) + max(
                map(abs, curvatures)
            )
            self.rounding = 1e-14 * fmax(self.height, fabs(self.scale) + fsum(map(abs, power)))
            if not (isfinite(self.slope_bound) and isfinite(self.curvature_bound)):
                raise ValueError("The sag derivative bounds must be finite.")
            if not self._valid_profile(0.0, 1.0):
                raise ValueError("The surface must stay between the base and vertex planes.")

    @cython.boundscheck(False)
    @cython.wraparound(False)
    @cython.cdivision(True)
    cdef double sag(self, double q, double *slope) noexcept:
        cdef double polynomial = 0, derivative = 0
        cdef double root = sqrt(fmax(0.0, 1 - self.radicand * q))
        cdef Py_ssize_t i
        for i in range(self.power.shape[0] - 1, -1, -1):
            derivative = derivative * q + polynomial
            polynomial = polynomial * q + self.power[i]
        slope[0] = self.scale / (2 * root) + derivative if root else INFINITY
        return self.scale * q / (1 + root) + polynomial

    cdef bint _valid_profile(self, double lo, double hi) noexcept:
        cdef double half = (hi - lo) / 2
        cdef double mid = lo + half
        cdef double slope, rim_gap, span
        cdef double sag = self.sag(mid, &slope)
        if sag < -self.rounding or sag > self.height + self.rounding:
            return False
        rim_gap = self.height - sag
        span = half * (fabs(slope) + self.curvature_bound * half / 2)
        # A monotone interval is bounded by the endpoints already checked by the caller.
        if fabs(slope) > self.curvature_bound * half or (
            sag >= span - self.rounding and rim_gap > span
        ):
            return True
        if half <= 1e-12:
            return mid > 1 - 1e-8 or rim_gap > 0
        return self._valid_profile(lo, mid) and self._valid_profile(mid, hi)


cdef class EvenAsphere(Primitive):
    r"""Rotational solid bounded by an even-asphere profile and a circular base.

    The base is at local ``z=0`` and the vertex is at ``z=height``. The height is
    the magnitude of the rim sag. Sag is oriented towards the base from the vertex.
    The curved surface stays between these planes, meeting the base at its rim.

    For radial distance :math:`r`, vertex radius :math:`R_\mathrm{v}`, and conic constant
    :math:`K`, the signed sag is

    .. math::

        s(r) = \frac{r^2/R_\mathrm{v}}{1+\sqrt{1-(1+K)(r/R_\mathrm{v})^2}}
               + \sum_{i=2}^{\infty} A_{2i}\left(\frac{r}{1\,\mathrm{m}}\right)^{2i}.

    The conic square root must be real throughout the radial domain and strictly
    positive at the rim when any higher-order coefficient is nonzero.

    :param float radius: Radius of the circular base in metres.
    :param float vertex_radius: Signed radius of curvature at the vertex in metres.
    :param float conic_constant: Dimensionless conic constant.
    :param Iterable[float] coefficients: Sag coefficients in metres for powers 4, 6, 8, and so on.
        The radial coordinate is normalised by one metre.
    :param _NodeBase or None parent: Parent in the Raysect scene graph.
    :param AffineMatrix3D or None transform: Local-to-parent transform.
    :param Material or None material: Material of the solid.
    :param str or None name: Name of the scene-graph node.
    :raises ValueError: If the parameters fail to define a finite closed profile.
    """

    cdef:
        _SagProfile _profile
        Ray _ray
        Point3D _origin
        Vector3D _direction
        double _start, _end, _base, _tolerance, _residual_curvature
        double _near, _far

    def __init__(
        self,
        double radius,
        double vertex_radius,
        double conic_constant,
        coefficients=(),
        *,
        parent=None,
        transform=None,
        material=None,
        name=None,
    ):
        self._profile = _SagProfile(radius, vertex_radius, conic_constant, coefficients)
        super().__init__(parent=parent, transform=transform, material=material, name=name)

    @property
    def radius(self):
        """Radius of the circular base in metres.

        :rtype: float
        """
        return self._profile.radius

    @radius.setter
    def radius(self, double value):
        self._set_profile(
            value,
            self._profile.vertex_radius,
            self._profile.conic_constant,
            self._profile.coefficients,
        )

    @property
    def vertex_radius(self):
        """Signed vertex radius in metres.

        :rtype: float
        """
        return self._profile.vertex_radius

    @vertex_radius.setter
    def vertex_radius(self, double value):
        self._set_profile(
            self._profile.radius,
            value,
            self._profile.conic_constant,
            self._profile.coefficients,
        )

    @property
    def conic_constant(self):
        """Dimensionless conic constant of the base profile.

        :rtype: float
        """
        return self._profile.conic_constant

    @conic_constant.setter
    def conic_constant(self, double value):
        self._set_profile(
            self._profile.radius,
            self._profile.vertex_radius,
            value,
            self._profile.coefficients,
        )

    @property
    def coefficients(self):
        """Even-order sag coefficients starting at radial power four.

        :rtype: tuple[float, ...]
        """
        return self._profile.coefficients

    @coefficients.setter
    def coefficients(self, value):
        self._set_profile(
            self._profile.radius,
            self._profile.vertex_radius,
            self._profile.conic_constant,
            value,
        )

    @property
    def height(self):
        """Distance from the base to the vertex in metres.

        :rtype: float
        """
        return self._profile.height

    cdef void _set_profile(self, double radius, double vertex_radius, double conic, coefficients):
        self._profile = _SagProfile(radius, vertex_radius, conic, coefficients)
        self._ray = None
        self.notify_geometry_change()

    @cython.cdivision(True)
    cpdef Intersection hit(self, Ray ray):
        """Find the first intersection within the ray's distance limit.

        :param Ray ray: Incident ray in world coordinates.
        :returns: The first intersection, or ``None`` if the ray misses.
        :rtype: Intersection or None
        """
        cdef:
            AffineMatrix3D transform = self.to_local()
            double lo = 0, hi = ray.max_distance
            double base, top, dz, speed

        self._ray = None
        self._origin = ray.origin.transform(transform)
        self._direction = ray.direction.transform(transform)
        if not self._clip_radius(&lo, &hi):
            return None

        dz = self._direction.z
        self._base = INFINITY
        if dz != 0:
            base = -self._origin.z / dz
            top = (self._profile.height - self._origin.z) / dz
            # Round the clipping bound outwards so the vertex remains in the search interval.
            top = nextafter(top, INFINITY if dz > 0 else -INFINITY)
            if lo <= base <= hi:
                self._base = base
            lo = fmax(lo, fmin(base, top))
            hi = fmin(hi, fmax(base, top))
        elif not 0 <= self._origin.z <= self._profile.height:
            return None
        if lo > hi:
            return None
        speed = fmax(hypot(self._direction.x, self._direction.y), fabs(dz))
        if speed == 0 or not isfinite(speed):
            return None
        self._tolerance = 1e-12 * fmax(self._profile.radius, self._profile.height) / speed
        if self._profile.conic_only:
            self._prepare_conic_roots(lo, hi)
        else:
            self._residual_curvature = (
                2 * (self._direction.x**2 + self._direction.y**2) / self._profile.radius_squared
                * (self._profile.slope_bound + 2 * self._profile.curvature_bound)
            )
        self._start = lo
        self._end = hi
        self._ray = ray
        return self.next_intersection()

    @cython.cdivision(True)
    cdef bint _clip_radius(self, double *lo, double *hi):
        cdef:
            double x = self._origin.x / self._profile.radius
            double y = self._origin.y / self._profile.radius
            double dx = self._direction.x / self._profile.radius
            double dy = self._direction.y / self._profile.radius
            double scale = fmax(fabs(dx), fabs(dy))
            double a, shift, near, far
        if scale == 0:
            return x * x + y * y <= 1
        dx /= scale
        dy /= scale
        a = dx * dx + dy * dy
        shift = -(x * dx + y * dy) / a
        x = fma(shift, dx, x)
        y = fma(shift, dy, y)
        if not ordered_roots(a, 2 * (x * dx + y * dy), x * x + y * y - 1, &near, &far):
            return False
        lo[0] = fmax(lo[0], (shift + near) / scale)
        hi[0] = fmin(hi[0], (shift + far) / scale)
        return lo[0] <= hi[0]

    cpdef Intersection next_intersection(self):
        """Return the next intersection along the last ray queried.

        :returns: The next intersection, or ``None`` if there is none.
        :rtype: Intersection or None
        """
        cdef double distance, limit, tolerance, resume = 0
        cdef bint base
        if self._ray is None or self._start > self._end:
            self._ray = None
            return None

        limit = fmin(self._base, self._end)
        if self._profile.conic_only:
            if self._near < self._start:
                self._near = self._far
            distance = self._near if self._start <= self._near <= limit else INFINITY
        else:
            distance = self._curved_root(limit)
        tolerance = fmax(self._tolerance, fabs(self._start) * 2e-15)
        base = isfinite(self._base) and self._base <= distance + tolerance
        if base:
            distance = self._base
            self._base = INFINITY
        elif not isfinite(distance):
            self._ray = None
            return None
        elif not self._profile.conic_only:
            distance = self._stationary_contact(distance, limit, &resume)
            if resume == self._end and resume != self._base:
                resume = INFINITY
        self._start = fmax(resume, distance + 2 * fmax(tolerance, fabs(distance) * 2e-15))
        return self._intersection(distance, base)

    @cython.cdivision(True)
    cdef void _prepare_conic_roots(self, double lo, double hi) noexcept:
        cdef:
            double dx = self._direction.x, dy = self._direction.y, dz = self._direction.z
            double x = fma(lo, dx, self._origin.x)
            double y = fma(lo, dy, self._origin.y)
            double z = fma(lo, dz, self._origin.z)
            double height = self._profile.height, u = height - z
            double k = 1 + self._profile.conic_constant
            double vertex_radius = fabs(self._profile.vertex_radius)
            double a = dx * dx + dy * dy + k * dz * dz
            double b = 2 * (x * dx + y * dy + (vertex_radius - k * u) * dz)
            double centre = lo - b / (2 * a) if a != 0 else INFINITY
            double offset = lo, radial, axial, radial_term, c, near, far
            double min_t = lo - fmax(self._tolerance, fabs(lo) * 2e-15)
            double max_t = hi + fmax(self._tolerance, fabs(hi) * 2e-15)
        self._near = self._far = INFINITY
        if min_t <= centre <= max_t:
            # Centre the quadratic at its extremum to resolve a grazing contact.
            offset, b = centre, 0
            x = fma(centre, dx, self._origin.x)
            y = fma(centre, dy, self._origin.y)
            z = fma(centre, dz, self._origin.z)
            u = height - z
        # Expand about the nearer plane to keep its zero stable, including a tangent at the rim.
        if z < u:
            radial = hypot(x, y)
            radial_term = (radial - self._profile.radius) * (radial + self._profile.radius)
            axial = z * (2 * (vertex_radius - k * height) + k * z)
        else:
            radial_term = x * x + y * y
            axial = u * (k * u - 2 * vertex_radius)
        c = radial_term + axial
        if b == 0 and fabs(c) <= 8 * DBL_EPSILON * (fabs(radial_term) + fabs(axial)):
            c = 0
        if not ordered_roots(a, b, c, &near, &far):
            return
        # The ray interval cuts away the opposite conic branch.
        near += offset
        far += offset
        if min_t <= near <= max_t:
            self._near = fmin(hi, fmax(lo, near))
        if min_t <= far <= max_t:
            self._far = fmin(hi, fmax(lo, far))
        if not isfinite(self._near):
            self._near = self._far

    cdef double _curved_root(self, double end) noexcept:
        cdef double derivative
        cdef double first = self._residual(self._start, &derivative)
        cdef double last = self._residual(end, &derivative)
        return self._search(self._start, end, first, last)

    cdef double _stationary_contact(self, double distance, double end, double *resume) noexcept:
        cdef double slope, dlo, dhi, lo, hi, mid, step, left, right
        cdef double rounding = self._profile.rounding
        self._residual(distance, &slope)
        if slope * slope > 2 * rounding * self._residual_curvature:
            return distance

        # Collapse roots within rounding error of a stationary point to a single contact.
        step = fmax(2 * self._tolerance, fabs(distance) * 4e-15)
        while True:
            lo, hi = fmax(self._start, distance - step), fmin(end, distance + step)
            left, right = self._residual(lo, &dlo), self._residual(hi, &dhi)
            if dlo == 0 or dhi == 0 or (dlo > 0) != (dhi > 0):
                break
            if (lo == self._start or fabs(left) > rounding) and (
                hi == end or fabs(right) > rounding
            ):
                return distance
            step *= 2

        while hi - lo > self._tolerance and dlo != 0 and dhi != 0:
            mid = lo + (hi - lo) / 2
            if mid == lo or mid == hi:
                break
            self._residual(mid, &slope)
            if (slope > 0) == (dlo > 0) and slope != 0:
                lo, dlo = mid, slope
            else:
                hi, dhi = mid, slope
        mid = lo if dlo == 0 else hi if dhi == 0 else lo + (hi - lo) / 2
        if fabs(self._residual(mid, &slope)) > rounding:
            return distance

        # The same contact may round to zero for a range of representable ray distances.
        resume[0] = fmin(end, mid + step)
        while resume[0] < end and fabs(self._residual(resume[0], &slope)) <= rounding:
            step *= 2
            resume[0] = fmin(end, mid + step)
        return mid

    @cython.cdivision(True)
    cdef double _residual(self, double distance, double *derivative) noexcept:
        cdef double x = fma(distance, self._direction.x, self._origin.x)
        cdef double y = fma(distance, self._direction.y, self._origin.y)
        cdef double q = fmin(1, (x * x + y * y) / self._profile.radius_squared)
        cdef double slope, sag = self._profile.sag(q, &slope)
        derivative[0] = self._direction.z + slope * 2 * (
            x * self._direction.x + y * self._direction.y
        ) / self._profile.radius_squared
        return fma(distance, self._direction.z, self._origin.z) - self._profile.height + sag

    cdef double _search(self, double lo, double hi, double flo, double fhi) noexcept:
        cdef double half = (hi - lo) / 2, mid = lo + half
        cdef double slope, value, root, dlo, dhi
        if half <= self._tolerance or mid == lo or mid == hi:
            if flo == 0 or fhi == 0 or (flo > 0) != (fhi > 0):
                return self._bisect(lo, hi, flo, fhi)
            self._residual(lo, &dlo)
            self._residual(hi, &dhi)
            if (dlo > 0) != (dhi > 0):
                value = self._residual(mid, &slope)
                if fabs(value) <= self._profile.rounding:
                    return mid
            return INFINITY

        value = self._residual(mid, &slope)
        # A Taylor bound excludes intervals without a root and certifies monotone intervals.
        if fabs(value) > half * (fabs(slope) + self._residual_curvature * half / 2):
            return INFINITY
        if fabs(slope) > self._residual_curvature * half:
            return self._bisect(lo, hi, flo, fhi)
        root = self._search(lo, mid, flo, value)
        return root if isfinite(root) else self._search(mid, hi, value, fhi)

    cdef double _bisect(self, double lo, double hi, double flo, double fhi) noexcept:
        cdef double mid, value, derivative
        if flo == 0:
            return lo
        if fhi == 0:
            return hi
        if (flo > 0) == (fhi > 0):
            return INFINITY
        while hi - lo > self._tolerance:
            mid = lo + (hi - lo) / 2
            if mid == lo or mid == hi:
                break
            value = self._residual(mid, &derivative)
            if value == 0:
                return mid
            if (value > 0) == (flo > 0):
                lo = mid
            else:
                hi = mid
        return lo + (hi - lo) / 2

    @cython.cdivision(True)
    cdef Intersection _intersection(self, double distance, bint base):
        cdef:
            double x = fma(distance, self._direction.x, self._origin.x)
            double y = fma(distance, self._direction.y, self._origin.y)
            double z = 0 if base else fma(distance, self._direction.z, self._origin.z)
            double slope, q, nx, ny, nz, fraction, top, step
            Normal3D normal
            Point3D inside, outside
        if base:
            normal = new_normal3d(0, 0, -1)
        elif self._profile.conic_only:
            normal = new_normal3d(
                x,
                y,
                fabs(self._profile.vertex_radius)
                - (1 + self._profile.conic_constant) * (self._profile.height - z),
            ).normalise()
        else:
            q = fmin(1, (x * x + y * y) / self._profile.radius_squared)
            self._profile.sag(q, &slope)
            slope *= 2 / self._profile.radius_squared
            normal = new_normal3d(x * slope, y * slope, 1).normalise()

        nx = normal.x * _SURFACE_OFFSET
        ny = normal.y * _SURFACE_OFFSET
        nz = normal.z * _SURFACE_OFFSET
        outside = new_point3d(x + nx, y + ny, z + nz)
        inside = new_point3d(x - nx, y - ny, z - nz)
        if not self._contains_local(inside):
            # Close to the rim the normal offset can cross the adjacent boundary.
            q = (x * x + y * y) / self._profile.radius_squared
            top = self._profile.height - self._profile.sag(fmin(1, q), &slope)
            fraction = 1.0
            if q >= 1 or top <= 0:
                fraction -= fmin(0.5, _SURFACE_OFFSET / self._profile.radius)
                top = self._profile.height - self._profile.sag(q * fraction**2, &slope)
            step = fmin(_SURFACE_OFFSET, top / 2)
            inside = new_point3d(x * fraction, y * fraction, step if base else top - step)
        return new_intersection(
            self._ray,
            distance,
            self,
            new_point3d(x, y, z),
            inside,
            outside,
            normal,
            self._direction.dot(normal) > 0,
            self.to_local(),
            self.to_root(),
        )

    @cython.cdivision(True)
    cdef bint _contains_local(self, Point3D point) noexcept:
        cdef double q = (point.x**2 + point.y**2) / self._profile.radius_squared
        cdef double slope
        return (
            q <= 1
            and point.z >= 0
            and point.z <= self._profile.height - self._profile.sag(q, &slope)
        )

    cpdef bint contains(self, Point3D p) except -1:
        """Check whether a point is enclosed by the asphere.

        :param Point3D p: Point in world coordinates.
        :returns: ``True`` if the point lies inside or on the surface.
        :rtype: bool
        """
        return self._contains_local(p.transform(self.to_local()))

    cpdef BoundingBox3D bounding_box(self):
        """Return a padded axis-aligned box enclosing the asphere.

        :returns: Bounding box in world coordinates.
        :rtype: BoundingBox3D
        """
        cdef:
            double radius = self._profile.radius
            AffineMatrix3D local_to_world = self.to_root()
            BoundingBox3D world_box = BoundingBox3D()
            BoundingBox3D local_box = new_boundingbox3d(
                new_point3d(-radius, -radius, 0),
                new_point3d(radius, radius, self._profile.height),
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
        """Create another asphere with the same profile parameters.

        :param _NodeBase or None parent: Parent in the Raysect scene graph.
        :param AffineMatrix3D or None transform: Local-to-parent transform of the new instance.
        :param Material or None material: Material of the new instance.
        :param str or None name: Name of the new scene-graph node.
        :returns: A new asphere with the same geometry.
        :rtype: EvenAsphere
        """
        return EvenAsphere(
            self._profile.radius,
            self._profile.vertex_radius,
            self._profile.conic_constant,
            self._profile.coefficients,
            parent=parent,
            transform=transform,
            material=material,
            name=name,
        )
