"""Closed rotational even-asphere primitive."""

from collections.abc import Iterable

from raysect.core.boundingbox import BoundingBox3D
from raysect.core.intersection import Intersection
from raysect.core.material import Material
from raysect.core.math import AffineMatrix3D, Point3D
from raysect.core.ray import Ray
from raysect.core.scenegraph import Primitive
from raysect.core.scenegraph._nodebase import _NodeBase

class EvenAsphere(Primitive):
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

    def __init__(
        self,
        radius: float,
        vertex_radius: float,
        conic_constant: float,
        coefficients: Iterable[float] = (),
        *,
        parent: _NodeBase | None = None,
        transform: AffineMatrix3D | None = None,
        material: Material | None = None,
        name: str | None = None,
    ) -> None: ...
    @property
    def radius(self) -> float:
        """Radius of the circular base in metres.

        :rtype: float
        """

    @radius.setter
    def radius(self, value: float) -> None: ...
    @property
    def vertex_radius(self) -> float:
        """Signed vertex radius in metres.

        :rtype: float
        """

    @vertex_radius.setter
    def vertex_radius(self, value: float) -> None: ...
    @property
    def conic_constant(self) -> float:
        """Dimensionless conic constant of the base profile.

        :rtype: float
        """

    @conic_constant.setter
    def conic_constant(self, value: float) -> None: ...
    @property
    def coefficients(self) -> tuple[float, ...]:
        """Even-order sag coefficients starting at radial power four.

        :rtype: tuple[float, ...]
        """

    @coefficients.setter
    def coefficients(self, value: Iterable[float]) -> None: ...
    @property
    def height(self) -> float:
        """Distance from the base to the vertex in metres.

        :rtype: float
        """

    def hit(self, ray: Ray) -> Intersection | None:
        """Find the first intersection within the ray's distance limit.

        :param Ray ray: Incident ray in world coordinates.
        :returns: The first intersection, or ``None`` if the ray misses.
        :rtype: Intersection or None
        """

    def next_intersection(self) -> Intersection | None:
        """Return the next intersection along the last ray queried.

        :returns: The next intersection, or ``None`` if there is none.
        :rtype: Intersection or None
        """

    def contains(self, p: Point3D) -> bool:
        """Check whether a point is enclosed by the asphere.

        :param Point3D p: Point in world coordinates.
        :returns: ``True`` if the point lies inside or on the surface.
        :rtype: bool
        """

    def bounding_box(self) -> BoundingBox3D:
        """Return a padded axis-aligned box enclosing the asphere.

        :returns: Bounding box in world coordinates.
        :rtype: BoundingBox3D
        """

    def instance(
        self,
        parent: _NodeBase | None = None,
        transform: AffineMatrix3D | None = None,
        material: Material | None = None,
        name: str | None = None,
    ) -> EvenAsphere:
        """Create another asphere with the same profile parameters.

        :param _NodeBase or None parent: Parent in the Raysect scene graph.
        :param AffineMatrix3D or None transform: Local-to-parent transform of the new instance.
        :param Material or None material: Material of the new instance.
        :param str or None name: Name of the new scene-graph node.
        :returns: A new asphere with the same geometry.
        :rtype: EvenAsphere
        """
