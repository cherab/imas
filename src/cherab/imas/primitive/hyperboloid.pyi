"""Capped rotational hyperboloid primitive."""

from raysect.core.boundingbox import BoundingBox3D
from raysect.core.intersection import Intersection
from raysect.core.material import Material
from raysect.core.math import AffineMatrix3D, Point3D
from raysect.core.ray import Ray
from raysect.core.scenegraph import Primitive
from raysect.core.scenegraph._nodebase import _NodeBase

class Hyperboloid(Primitive):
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

    def __init__(
        self,
        radius: float,
        height: float,
        axial_semi_axis: float,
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
    def height(self) -> float:
        """Distance from the base to the vertex in metres.

        :rtype: float
        """

    @height.setter
    def height(self, value: float) -> None: ...
    @property
    def axial_semi_axis(self) -> float:
        """Distance from the conic centre to the vertex in metres.

        :rtype: float
        """

    @axial_semi_axis.setter
    def axial_semi_axis(self, value: float) -> None: ...
    def hit(self, ray: Ray) -> Intersection | None:
        """Find the first intersection within the ray's distance limit.

        :param Ray ray: Incident ray in world coordinates.
        :returns: The first intersection, or ``None`` if the ray misses.
        :rtype: Intersection or None
        """

    def next_intersection(self) -> Intersection | None:
        """Return the remaining intersection from the last ray query.

        :returns: The cached exit intersection, or ``None`` if there is none.
        :rtype: Intersection or None
        """

    def contains(self, p: Point3D) -> bool:
        """Check whether a point is enclosed by the hyperboloid.

        :param Point3D p: Point in world coordinates.
        :returns: ``True`` if the point lies inside or on the surface.
        :rtype: bool
        """

    def bounding_box(self) -> BoundingBox3D:
        """Return a padded axis-aligned box enclosing the hyperboloid.

        :returns: Bounding box in world coordinates.
        :rtype: BoundingBox3D
        """

    def instance(
        self,
        parent: _NodeBase | None = None,
        transform: AffineMatrix3D | None = None,
        material: Material | None = None,
        name: str | None = None,
    ) -> Hyperboloid:
        """Create another hyperboloid with the same dimensions.

        :param _NodeBase or None parent: Parent in the Raysect scene graph.
        :param AffineMatrix3D or None transform: Local-to-parent transform of the new instance.
        :param Material or None material: Material of the new instance.
        :param str or None name: Name of the new scene-graph node.
        :returns: A new hyperboloid with the same geometry.
        :rtype: Hyperboloid
        """
