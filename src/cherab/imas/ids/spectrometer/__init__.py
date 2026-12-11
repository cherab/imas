"""Read optical spectrometer components without constructing a Raysect scene."""

from ._geometry import Geometry, GeometryType, load_geometry
from ._spectrometer import (
    Curvature,
    CurvatureType,
    FibreBundle,
    MaterialProperties,
    MaterialType,
    OpticalElement,
    OpticalElementType,
    SpectrometerChannel,
    SpectrometerData,
    load_spectrometer_data,
)

__all__ = [
    "Curvature",
    "CurvatureType",
    "FibreBundle",
    "Geometry",
    "GeometryType",
    "MaterialProperties",
    "MaterialType",
    "OpticalElement",
    "OpticalElementType",
    "SpectrometerChannel",
    "SpectrometerData",
    "load_geometry",
    "load_spectrometer_data",
]
