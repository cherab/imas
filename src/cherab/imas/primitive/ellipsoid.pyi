"""Triaxial ellipsoid primitive."""

from raysect.core.boundingbox import BoundingBox3D
from raysect.core.intersection import Intersection
from raysect.core.material import Material
from raysect.core.math import AffineMatrix3D, Point3D
from raysect.core.ray import Ray
from raysect.core.scenegraph import Primitive
from raysect.core.scenegraph._nodebase import _NodeBase

class Ellipsoid(Primitive):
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

    def __init__(
        self,
        x_radius: float,
        y_radius: float,
        z_radius: float,
        *,
        parent: _NodeBase | None = None,
        transform: AffineMatrix3D | None = None,
        material: Material | None = None,
        name: str | None = None,
    ) -> None: ...
    @property
    def x_radius(self) -> float:
        """Semi-axis length along local X in metres.

        :rtype: float
        """

    @x_radius.setter
    def x_radius(self, value: float) -> None: ...
    @property
    def y_radius(self) -> float:
        """Semi-axis length along local Y in metres.

        :rtype: float
        """

    @y_radius.setter
    def y_radius(self, value: float) -> None: ...
    @property
    def z_radius(self) -> float:
        """Semi-axis length along local Z in metres.

        :rtype: float
        """

    @z_radius.setter
    def z_radius(self, value: float) -> None: ...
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
        """Check whether a point is enclosed by the ellipsoid.

        :param Point3D p: Point in world coordinates.
        :returns: ``True`` if the point lies inside or on the surface.
        :rtype: bool
        """

    def bounding_box(self) -> BoundingBox3D:
        """Return a padded axis-aligned box enclosing the ellipsoid.

        :returns: Bounding box in world coordinates.
        :rtype: BoundingBox3D
        """

    def instance(
        self,
        parent: _NodeBase | None = None,
        transform: AffineMatrix3D | None = None,
        material: Material | None = None,
        name: str | None = None,
    ) -> Ellipsoid:
        """Create another ellipsoid with the same semi-axis lengths.

        :param _NodeBase or None parent: Parent in the Raysect scene graph.
        :param AffineMatrix3D or None transform: Local-to-parent transform of the new instance.
        :param Material or None material: Material of the new instance.
        :param str or None name: Name of the new scene-graph node.
        :returns: A new ellipsoid with the same geometry.
        :rtype: Ellipsoid
        """
