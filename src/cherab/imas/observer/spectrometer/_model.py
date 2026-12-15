"""Build Raysect spectrometer scenes from loaded IDS data."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import asin, degrees, isfinite
from typing import Literal

from raysect.core import Node, Primitive
from raysect.core.math import rotate_basis, translate
from raysect.core.scenegraph._nodebase import _NodeBase
from raysect.optical.material import Material
from raysect.optical.observer import FibreOptic

from cherab.tools.observers import FibreOpticGroup

from ...ids.spectrometer import FibreBundle, SpectrometerChannel, SpectrometerData
from ._geometry import _build_optical_element
from ._housing import _build_housing
from ._material import _material_for_element


@dataclass
class SpectrometerChannelModel:
    """One spectrometer channel in a Raysect scene."""

    data: SpectrometerChannel
    """Loaded IDS data for this channel, including its optical prescriptions."""
    node: Node
    """Scene-graph node for the channel and its components."""
    fibre_optics: FibreOpticGroup
    """CHERAB observer group containing one Raysect observer per core, in IDS order."""
    optical_elements: list[Primitive]
    """Raysect primitives for the channel's optical elements, in IDS order."""


@dataclass
class SpectrometerModel:
    """Raysect scene subtree for a spectrometer."""

    node: Node
    """Root node of the spectrometer subtree."""
    channels: list[SpectrometerChannelModel]
    """Channel models in IDS order."""
    housing: Primitive | None = None
    """Absorbing enclosure when enabled."""


def _build_fibre_group(
    bundle: FibreBundle,
    parent: Node,
    incident_refractive_index: float,
) -> FibreOpticGroup:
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


def _build_spectrometer(
    data: SpectrometerData,
    *,
    parent: _NodeBase | None = None,
    receiver: Literal["auto", "detector", "fibre_bundle"] = "auto",
    incident_refractive_index: float = 1.0,
    materials: Mapping[str, Material] | None = None,
    housing: bool = True,
) -> SpectrometerModel:
    """Build the fibre observers and scene-graph nodes for a spectrometer.

    Parameters
    ----------
    data
        Geometry and channel data returned by the spectrometer IDS loader.
    parent
        Optional Raysect parent. The IDS Cartesian coordinates are expressed in its frame.
    receiver
        Receiver selection applied to each channel. When both receivers are populated,
        select the fibre bundle explicitly. Detector modelling is currently unsupported.
    incident_refractive_index
        Refractive index of the medium at the fibre entrances. Defaults to vacuum.
    materials
        Optional Raysect material overrides keyed by IDS element path or name.
    housing
        Build an absorbing enclosure with openings derived from the IDS.

    Returns
    -------
    SpectrometerModel
        Model with one CHERAB fibre group per channel and one Raysect observer per core.

    Raises
    ------
    ValueError
        If receiver selection fails or the incident index or numerical aperture is invalid.
    NotImplementedError
        If the selected receiver is a detector.
    """
    if not isfinite(incident_refractive_index) or incident_refractive_index <= 0:
        raise ValueError("The incident refractive index must be finite and positive.")

    # Attach the subtree only once every channel has been built successfully.
    root = Node(name="spectrometer")
    overrides = materials or {}
    channels: list[SpectrometerChannelModel] = []
    for channel in data.channels:
        bundle = channel.select_receiver(receiver)
        if not isinstance(bundle, FibreBundle):
            raise NotImplementedError(
                f"channel[{channel.index}]: detector modelling is unsupported."
            )
        node = Node(parent=root, name=channel.name)
        group = _build_fibre_group(bundle, node, incident_refractive_index)
        optical_elements = []
        for element in channel.optical_elements:
            material = overrides.get(element.path, overrides.get(element.name))
            if material is None:
                material = _material_for_element(element)
            optical_elements.append(_build_optical_element(element, material=material, parent=node))
        channels.append(SpectrometerChannelModel(channel, node, group, optical_elements))

    enclosure = _build_housing(channels, root) if housing else None
    root.parent = parent
    return SpectrometerModel(node=root, channels=channels, housing=enclosure)
