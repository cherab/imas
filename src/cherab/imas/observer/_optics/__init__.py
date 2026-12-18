"""Shared construction of optical components in a Raysect scene."""

from collections.abc import Mapping

from raysect.core import Node, Primitive
from raysect.optical.material import Material

from ...ids.optics import OpticalElement
from ._fibre import _build_fibre_group
from ._geometry import _build_optical_element
from ._housing import _build_housing
from ._material import _material_for_element

__all__ = ["_build_fibre_group", "_build_housing", "_build_optical_elements"]


def _build_optical_elements(
    elements: list[OpticalElement], parent: Node, materials: Mapping[str, Material] | None
) -> list[Primitive]:
    """Build primitives in IDS order, preferring path overrides over name overrides.

    Returns
    -------
    list[Primitive]
        Optical components attached to the supplied parent.
    """
    overrides = materials or {}
    primitives = []
    for element in elements:
        material = overrides.get(element.path, overrides.get(element.name))
        if material is None:
            material = _material_for_element(element)
        primitives.append(_build_optical_element(element, material=material, parent=parent))
    return primitives
