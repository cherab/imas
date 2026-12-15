"""Read spectrometer geometry and optical material properties."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from raysect.core.math import Point3D

from imas.ids_structure import IDSStructure
from imas.ids_toplevel import IDSToplevel

from ..common._geometry import cartesian_position, plane_coordinates
from ..common.read import array, identifier, number, path, text
from ._geometry import Geometry, _raysect_plane_point, load_geometry


class OpticalElementType(IntEnum):
    """Optical components recognised by the IDS."""

    MIRROR = 1
    LENS = 2
    DIAPHRAGM = 3


class CurvatureType(IntEnum):
    """Surface curvature identifiers, including the DIM custom DD extensions."""

    PLANAR = 1
    CYLINDRICAL_X1 = 2
    """Cylindrical surface specified by the signed IDS X1 curvature radius."""
    CYLINDRICAL_X2 = 3
    """Cylindrical surface specified by the signed IDS X2 curvature radius."""
    SPHERICAL = 4
    TOROIDAL = 5
    ELLIPTICAL = 6
    HYPERBOLIC = 7
    PARABOLIC = 8
    """Parabolic surface specified by ``focus_1`` and the geometry reference point."""
    EVEN_ASPHERE = 9
    """Rotational even asphere specified by its vertex radius, conic constant and coefficients."""


class MaterialType(IntEnum):
    """Optical material identifiers."""

    METAL = 1
    DIELECTRIC = 2


@dataclass
class Curvature:
    """Surface type and signed IDS radii, retained without optical sign assumptions."""

    type: CurvatureType
    """IDS curvature type of the surface."""
    x1_radius: float | None
    """Signed IDS X1 curvature radius in metres, including the vertex radius for an even asphere.

    None if the curvature type does not use this radius.
    """
    x2_radius: float | None
    """Signed IDS X2 curvature radius in metres, or None if unused by this curvature type."""
    focus_1: Point3D | None = None
    """First conic focus in global Cartesian metres, or None if unused."""
    focus_2: Point3D | None = None
    """Second focus in global Cartesian metres, or None outside elliptical and hyperbolic surfaces."""
    conic_constant: float | None = None
    """Dimensionless conic constant of an even asphere, or None for other curvature types."""
    coefficients: NDArray[np.float64] | None = None
    """Even-asphere coefficients in metres, from radial power four in ascending even powers.

    The radial coordinate is normalised by one metre. None for other curvature types.
    """


@dataclass
class MaterialProperties:
    """Optical material properties whose arrays may share storage with the loaded IDS."""

    type: MaterialType
    """IDS material category, either metal or dielectric."""
    wavelengths: NDArray[np.float64] | None
    """Increasing wavelengths in metres for the material tables, or None without tables."""
    refractive_index: NDArray[np.float64] | None
    """Real refractive index at each wavelength, or None without tables."""
    extinction_coefficient: NDArray[np.float64] | None
    """Extinction coefficient at each wavelength, or None if unspecified."""
    transmission_coefficient: NDArray[np.float64] | None
    """Transmission fraction at each wavelength in the IDS convention, or None if unspecified.

    Conversion to bulk absorption requires a reference path through the material.
    """
    roughness: NDArray[np.float64] | None
    """IDS roughness in [0, 1] at each wavelength, or None if unspecified.

    A value of zero represents a perfectly specular surface.
    """
    name: str = ""
    """Name stored in the IDS material identifier."""
    description: str = ""
    """Description stored in the IDS material identifier."""


@dataclass
class OpticalElement:
    """One optical element, including both lens surfaces and its optical material."""

    path: str
    """Indexed IDS path of the optical element."""
    type: OpticalElementType
    """IDS component type, such as a mirror, lens or diaphragm."""
    geometry: Geometry
    """Opening geometry and local frame of the element."""
    front_surface: Curvature
    """Curvature prescription of the front optical surface."""
    back_surface: Curvature | None
    """Curvature prescription of the rear lens surface, or None for other element types."""
    thickness: float | None
    """Axial distance between interface reference points in metres, or None if unspecified."""
    material_properties: MaterialProperties | None
    """Material identifier and optional tables, or None if absent from the IDS."""
    name: str = ""
    """Element name stored in the IDS, or an empty string if unspecified."""


@dataclass
class FibreBundle:
    """Fibre entrance geometry and core centres."""

    geometry: Geometry
    """Entrance opening and local frame of the bundle."""
    fibre_radius: float
    """Common fibre radius in metres."""
    positions: list[Point3D]
    """Core centres in global Cartesian metres, in IDS order."""
    numerical_aperture: float | None = None
    """Common dimensionless numerical aperture, or None if unspecified.

    Equal to the incident refractive index times the sine of the acceptance half-angle.
    """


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


def _curvature_radius(node: IDSStructure, name: str) -> float:
    radius = number(node, name)
    if radius == 0:
        raise ValueError(f"{path(node, name)}: curvature radius must be nonzero.")
    return radius


def _curvature(node: IDSStructure) -> Curvature:
    kind = identifier(node.curvature_type, CurvatureType)
    match kind:
        case CurvatureType.ELLIPTICAL | CurvatureType.HYPERBOLIC | CurvatureType.PARABOLIC:
            first = cartesian_position(node.focus_1)
            second = None if kind == CurvatureType.PARABOLIC else cartesian_position(node.focus_2)
            return Curvature(kind, None, None, focus_1=first, focus_2=second)
        case CurvatureType.EVEN_ASPHERE:
            return Curvature(
                kind,
                _curvature_radius(node, "x1_curvature"),
                None,
                conic_constant=number(node, "x2_curvature"),
                coefficients=array(node, "coefficients"),
            )
        case CurvatureType.CYLINDRICAL_X1 | CurvatureType.SPHERICAL:
            return Curvature(kind, _curvature_radius(node, "x1_curvature"), None)
        case CurvatureType.CYLINDRICAL_X2:
            return Curvature(kind, None, _curvature_radius(node, "x2_curvature"))
        case CurvatureType.TOROIDAL:
            return Curvature(
                kind,
                _curvature_radius(node, "x1_curvature"),
                _curvature_radius(node, "x2_curvature"),
            )
        case _:
            return Curvature(kind, None, None)


def _materials(node: IDSStructure) -> MaterialProperties | None:
    if not node.has_value:
        return None
    kind = identifier(node.type, MaterialType)
    name = text(node.type, "name")
    description = text(node.type, "description")
    fields = (
        "wavelengths",
        "refractive_index",
        "extinction_coefficient",
        "transmission_coefficient",
        "roughness",
    )
    if not any(getattr(node, key).has_value for key in fields):
        return MaterialProperties(kind, None, None, None, None, None, name, description)
    wavelengths = array(node, "wavelengths")
    if np.any(wavelengths <= 0) or np.any(np.diff(wavelengths) <= 0):
        raise ValueError(
            f"{path(node, 'wavelengths')}: expected positive, strictly increasing wavelengths."
        )
    n = array(node, "refractive_index")
    k = array(node, "extinction_coefficient", required=kind == MaterialType.METAL)
    transmission = array(node, "transmission_coefficient", required=kind == MaterialType.DIELECTRIC)
    roughness = array(node, "roughness", required=False)
    for field_name, values, lower, upper in (
        ("refractive_index", n, 0, np.inf),
        ("extinction_coefficient", k, 0, np.inf),
        ("transmission_coefficient", transmission, 0, 1),
        ("roughness", roughness, 0, 1),
    ):
        if values is not None and (np.any(values < lower) or np.any(values > upper)):
            raise ValueError(f"{path(node, field_name)}: values must be in [{lower}, {upper}].")
    if kind == MaterialType.DIELECTRIC and np.any(n <= 0):
        raise ValueError(f"{path(node, 'refractive_index')}: dielectric index must be positive.")
    return MaterialProperties(kind, wavelengths, n, k, transmission, roughness, name, description)


def _optical_element(node: IDSStructure) -> OpticalElement:
    kind = identifier(node.type, OpticalElementType)
    front = _curvature(node.front_surface)
    back = _curvature(node.back_surface) if kind == OpticalElementType.LENS else None
    geometry = load_geometry(node.geometry)
    thickness = number(node, "thickness", required=kind == OpticalElementType.LENS, positive=True)
    material = _materials(node.material_properties)
    name = text(node, "name")
    return OpticalElement(path(node), kind, geometry, front, back, thickness, material, name)


def _fibre_bundle(node: IDSStructure) -> FibreBundle:
    geometry = load_geometry(node.geometry)
    radius = number(node, "fibre_radius", positive=True)
    transform = geometry.transform
    x1, x2 = plane_coordinates(node.fibre_positions)
    positions = [
        _raysect_plane_point(u, v).transform(transform) for u, v in zip(x1, x2, strict=True)
    ]
    na = number(node, "numerical_aperture", required=False, positive=True)
    return FibreBundle(geometry, radius, positions, na)


def _channel(node: IDSStructure, index: int) -> SpectrometerChannel:
    detector = load_geometry(node.detector) if node.detector.has_value else None
    bundle = _fibre_bundle(node.fibre_bundle) if node.fibre_bundle.has_value else None
    if detector is None and bundle is None:
        raise ValueError(f"{path(node)}: detector or fibre_bundle geometry is required.")
    apertures = [load_geometry(aperture) for aperture in node.aperture]
    optics = [_optical_element(element) for element in node.optical_element]
    active = number(node, "polarizer_active", required=False)
    if active not in (None, 0, 1):
        raise ValueError(f"{path(node, 'polarizer_active')}: expected 0 or 1.")
    polarizer = load_geometry(node.polarizer) if node.polarizer.has_value else None
    if active == 1 and polarizer is None:
        raise ValueError(f"{path(node.polarizer)}: active polarizer geometry is missing.")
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
        Loaded optical spectrometer IDS. Static geometry does not require time data.

    Returns
    -------
    SpectrometerData
        Receiver geometry, apertures and optical elements with their material properties.

    Raises
    ------
    ValueError
        If the IDS type is wrong, channels/receivers are absent, or data is invalid.
    """
    channel_array = getattr(ids, "channel", None)
    if channel_array is None or all(
        child.name != "optical_element" for child in channel_array.metadata
    ):
        raise ValueError(
            f"Expected an optical spectrometer channel schema, got {ids.metadata.name}."
        )
    if not len(channel_array):
        raise ValueError(f"{path(ids, 'channel')}: no channels supplied.")
    return SpectrometerData([_channel(node, index) for index, node in enumerate(channel_array)])
