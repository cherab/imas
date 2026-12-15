"""Build Raysect spectrometer scenes from loaded IDS data."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from math import asin, degrees, isfinite
from typing import Literal

from raysect.core import Node, Primitive
from raysect.core.math import rotate_basis, translate
from raysect.core.scenegraph._nodebase import _NodeBase
from raysect.optical.material import Material
from raysect.optical.observer import FibreOptic

from cherab.tools.observers import FibreOpticGroup

from ...ids.spectrometer import FibreBundle, SpectrometerData
from ...ids.spectrometer import SpectrometerChannel as ChannelData
from ._geometry import _build_optical_element
from ._housing import _build_housing
from ._material import _material_for_element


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


class SpectrometerChannel(Node):
    """A channel with a fibre observer group and optical primitives in IDS order.

    See `~cherab.imas.observer.load_spectrometer` for example usage.
    """

    def __init__(
        self,
        data: ChannelData,
        *,
        parent: _NodeBase | None = None,
        receiver: Literal["auto", "detector", "fibre_bundle"] = "auto",
        incident_refractive_index: float = 1.0,
        materials: Mapping[str, Material] | None = None,
    ) -> None:
        super().__init__(name=data.name)
        bundle = data.select_receiver(receiver)
        if not isinstance(bundle, FibreBundle):
            raise NotImplementedError(f"channel[{data.index}]: detector modelling is unsupported.")

        self._fibre_optics = _build_fibre_group(bundle, self, incident_refractive_index)
        self._optical_elements: list[Primitive] = []
        overrides = materials or {}
        for element in data.optical_elements:
            material = overrides.get(element.path, overrides.get(element.name))
            if material is None:
                material = _material_for_element(element)
            self._optical_elements.append(
                _build_optical_element(element, material=material, parent=self)
            )
        self.parent = parent

    @property
    def fibre_optics(self) -> FibreOpticGroup:
        """Observer group with one Raysect fibre observer per core, in IDS order."""
        return self._fibre_optics

    @property
    def optical_elements(self) -> list[Primitive]:
        """Optical primitives in IDS order."""
        return self._optical_elements.copy()


class Spectrometer(Node):
    """A spectrometer scene built from the optical prescriptions in an IDS.

    Iterate over the channels in IDS order or select a channel by index or name.
    The input data is only used during construction.

    See `~cherab.imas.observer.load_spectrometer` for example usage.
    """

    def __init__(
        self,
        data: SpectrometerData,
        *,
        parent: _NodeBase | None = None,
        receiver: Literal["auto", "detector", "fibre_bundle"] = "auto",
        incident_refractive_index: float = 1.0,
        materials: Mapping[str, Material] | None = None,
        housing: bool = True,
    ) -> None:
        super().__init__(name="spectrometer")
        self._channels = [
            SpectrometerChannel(
                channel,
                parent=self,
                receiver=receiver,
                incident_refractive_index=incident_refractive_index,
                materials=materials,
            )
            for channel in data.channels
        ]
        # Fit the housing in the IDS frame before attaching the complete instrument.
        self._housing = _build_housing(self, data) if housing else None
        self.parent = parent

    @property
    def housing(self) -> Primitive | None:
        """Absorbing enclosure shared by all channels, or None when disabled."""
        return self._housing

    @property
    def channels(self) -> list[SpectrometerChannel]:
        """Channel nodes in IDS order."""
        return self._channels.copy()

    def __len__(self) -> int:
        return len(self._channels)

    def __iter__(self) -> Iterator[SpectrometerChannel]:
        return iter(self._channels)

    def __getitem__(self, key: int | str) -> SpectrometerChannel:
        if isinstance(key, str):
            for channel in self:
                if channel.name == key:
                    return channel
            raise ValueError(f"Spectrometer channel {key!r} was not found.")
        return self._channels[key]
