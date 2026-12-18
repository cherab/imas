"""Read channels from the spectrometer_visible IDS."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from imas.ids_structure import IDSStructure
from imas.ids_toplevel import IDSToplevel

from ..common.read import number, path, text
from ..optics import (
    FibreBundle,
    Geometry,
    OpticalElement,
    load_fibre_bundle,
    load_geometry,
    load_optical_element,
)


@dataclass
class SpectrometerChannel:
    """A channel's components, with receiver selection separate from extraction."""

    index: int
    """Zero-based channel index in the IDS."""
    name: str
    """IDS channel name, or ``channel-{index}`` if unspecified."""
    object_observed: str
    """IDS label for the object observed by the channel."""
    detector: Geometry | None
    """Detector geometry, or None if absent."""
    fibre_bundle: FibreBundle | None
    """Fibre bundle and core positions, or None if absent."""
    apertures: list[Geometry]
    """Aperture geometries in IDS order."""
    optical_elements: list[OpticalElement]
    """Optical elements in IDS order."""
    etendue: float | None
    """Channel optical étendue in square metres steradians, or None if unspecified."""
    validity: int | None
    """Acquisition validity flag from the IDS, or None if unspecified.

    Zero denotes a valid channel and negative values denote an invalid channel.
    """
    polarizer: Geometry | None
    """Polarizer geometry, or None if absent."""
    polarizer_active: bool
    """Whether the IDS marks the polarizer as active."""

    def select_receiver(
        self, receiver: Literal["auto", "detector", "fibre_bundle"] = "auto"
    ) -> Geometry | FibreBundle:
        """Select an existing receiver; require a choice when both receivers are populated.

        Returns
        -------
        Geometry or FibreBundle
            Selected receiver data without creating an observer.

        Raises
        ------
        ValueError
            If the selection is unknown, ambiguous, or unavailable.
        """
        if receiver not in ("auto", "detector", "fibre_bundle"):
            raise ValueError(f"Unknown receiver selection {receiver!r}.")
        if receiver == "auto":
            if self.detector is not None and self.fibre_bundle is not None:
                raise ValueError(f"channel[{self.index}]: both receivers exist; choose explicitly.")
            receiver = "detector" if self.detector is not None else "fibre_bundle"
        result = self.detector if receiver == "detector" else self.fibre_bundle
        if result is None:
            raise ValueError(f"channel[{self.index}]/{receiver}: selected receiver is missing.")
        return result


@dataclass
class SpectrometerData:
    """Instrument geometry and optical components. Numeric tables may share IDS array storage."""

    channels: list[SpectrometerChannel]
    """Spectrometer channels in IDS order."""


def _channel(node: IDSStructure, index: int) -> SpectrometerChannel:
    detector = load_geometry(node.detector) if node.detector.has_value else None
    bundle = load_fibre_bundle(node.fibre_bundle) if node.fibre_bundle.has_value else None
    if detector is None and bundle is None:
        raise ValueError(f"{path(node)}: detector or fibre_bundle geometry is required.")
    apertures = [load_geometry(aperture) for aperture in node.aperture]
    optics = [load_optical_element(element) for element in node.optical_element]
    active = number(node, "polarizer_active", required=False)
    if active not in (None, 0, 1):
        raise ValueError(f"{path(node, 'polarizer_active')}: expected 0 or 1.")
    polarizer = load_geometry(node.polarizer) if node.polarizer.has_value else None
    if active == 1 and polarizer is None:
        raise ValueError(f"{path(node, 'polarizer')}: active polarizer geometry is missing.")
    validity = number(node, "validity", required=False)
    return SpectrometerChannel(
        index=index,
        name=text(node, "name", default=f"channel-{index}"),
        object_observed=text(node, "object_observed"),
        detector=detector,
        fibre_bundle=bundle,
        apertures=apertures,
        optical_elements=optics,
        etendue=number(node, "etendue", required=False, positive=True),
        validity=int(validity) if validity is not None else None,
        polarizer=polarizer,
        polarizer_active=active == 1,
    )


def load_spectrometer_data(ids: IDSToplevel) -> SpectrometerData:
    """Read the geometry and optical components of a spectrometer IDS.

    This function performs no database query, scene construction, line-of-sight
    calculation, or material approximation. Empty optional structures remain
    None; populated but incomplete structures raise errors. Both receiver
    descriptions are retained when supplied. Unknown identifiers propagate
    ``NotImplementedError`` from the component readers. Use ``channel.select_receiver()``
    to resolve the receiver when building the instrument.

    Parameters
    ----------
    ids
        Loaded ``spectrometer_visible`` IDS.

    Returns
    -------
    SpectrometerData
        Receiver geometry, apertures and optical elements with their material properties.

    Raises
    ------
    ValueError
        If the IDS type is wrong, channels/receivers are absent, or data is invalid.
    """
    if ids.metadata.name != "spectrometer_visible":
        raise ValueError(f"Expected spectrometer_visible, got {ids.metadata.name}.")
    if not len(ids.channel):
        raise ValueError(f"{path(ids, 'channel')}: no channels supplied.")
    return SpectrometerData([_channel(node, index) for index, node in enumerate(ids.channel)])
