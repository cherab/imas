"""Build Raysect spectrometer scenes from loaded IDS data."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Literal

from raysect.core import Node, Primitive
from raysect.core.scenegraph._nodebase import _NodeBase
from raysect.optical.material import Material

from cherab.tools.observers import FibreOpticGroup

from ...ids.optics import FibreBundle
from ...ids.spectrometer import SpectrometerChannel as ChannelData
from ...ids.spectrometer import SpectrometerData
from .._optics import _build_fibre_group, _build_housing, _build_optical_elements


class SpectrometerChannel(Node):
    """A channel with a fibre observer group and optical primitives in IDS order.

    See the :ref:`spectrometer-scene-graph` for the placement of fibres and optics
    and `~cherab.imas.observer.load_spectrometer` for example usage.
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
        self._optical_elements = _build_optical_elements(data.optical_elements, self, materials)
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

    See the :ref:`spectrometer-scene-graph` for the placement of channels and housing
    and `~cherab.imas.observer.load_spectrometer` for example usage.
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
        self._housing = (
            _build_housing(self, data.channels, [channel.optical_elements for channel in self])
            if housing
            else None
        )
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
