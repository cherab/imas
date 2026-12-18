"""Build Raysect fibre observers from an IDS bundle."""

from math import asin, degrees, isfinite

from raysect.core import Node
from raysect.core.math import rotate_basis, translate
from raysect.optical.observer import FibreOptic

from cherab.tools.observers import FibreOpticGroup

from ...ids.optics import FibreBundle


def _build_fibre_group(
    bundle: FibreBundle,
    parent: Node,
    incident_refractive_index: float,
) -> FibreOpticGroup:
    if not isfinite(incident_refractive_index) or incident_refractive_index <= 0:
        raise ValueError("The incident refractive index must be finite and positive.")
    na = bundle.numerical_aperture
    if na is None:
        raise ValueError(f"{bundle.geometry.path}: fibre bundle numerical aperture is required.")
    if not 0 < na <= incident_refractive_index:
        raise ValueError(
            f"{bundle.geometry.path}: numerical aperture must be positive and at most "
            f"the incident refractive index ({incident_refractive_index})."
        )

    acceptance_angle = degrees(asin(na / incident_refractive_index))
    rotation = rotate_basis(bundle.geometry.basis_z, bundle.geometry.basis_y)
    # CHERAB's runtime class is concrete despite its stub's ABCMeta declaration.
    group = FibreOpticGroup(parent=parent, name="fibre-bundle")  # pyrefly: ignore[direct-abstract-base-instantiation]
    group.observers = [
        FibreOptic(
            acceptance_angle=acceptance_angle,
            radius=bundle.fibre_radius,
            transform=translate(*position) * rotation,
            name=f"fibre-{index}",
        )
        for index, position in enumerate(bundle.positions)
    ]
    return group
