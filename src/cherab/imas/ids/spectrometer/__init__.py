"""Read spectrometer channels without constructing a Raysect scene."""

from ._spectrometer import SpectrometerChannel, SpectrometerData, load_spectrometer_data

__all__ = ["SpectrometerChannel", "SpectrometerData", "load_spectrometer_data"]
