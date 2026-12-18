"""Resolve the material of an IDS optical element."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import cast
from warnings import warn

import numpy as np
from numpy.typing import NDArray
from raysect.optical import ConstantSF, InterpolatedSF, SpectralFunction
from raysect.optical.library import metal, schott
from raysect.optical.material import AbsorbingSurface, Conductor, Dielectric, Material

from cherab.core.atomic import lookup_element

from ...ids.optics import MaterialProperties, MaterialType, OpticalElement, OpticalElementType

_GLASS_NAMES = sorted(schott.list(), key=len, reverse=True)


def _resolve_metal(token: str) -> Conductor | None:
    name = token.casefold()
    try:
        element = lookup_element("aluminium" if name == "aluminum" else name)
    except ValueError:
        return None

    class_name = element.name.capitalize()
    if class_name == "Cobalt":
        class_name = "Cobolt"  # Raysect's spelling

    material = getattr(metal, class_name, None)
    if isinstance(material, type) and issubclass(material, Conductor):
        # Library metals supply their own index and extinction spectra.
        return cast(Callable[[], Conductor], material)()
    return None


def _spectrum(wavelengths_nm: NDArray[np.float64], values: NDArray[np.float64]) -> SpectralFunction:
    if wavelengths_nm.size == 1:
        return ConstantSF(float(values[0]))
    return InterpolatedSF(wavelengths_nm, values)


def _tabulated_material(element: OpticalElement, data: MaterialProperties) -> Material | None:
    if data.wavelengths is None or data.refractive_index is None:
        return None

    wavelengths = data.wavelengths * 1e9
    index = _spectrum(wavelengths, data.refractive_index)
    if data.type == MaterialType.METAL:
        if data.extinction_coefficient is None:
            return None
        return Conductor(index, _spectrum(wavelengths, data.extinction_coefficient))

    if data.extinction_coefficient is not None:
        # Convert the imaginary index to Raysect's bulk transmission per metre.
        transmission = np.exp(-4 * np.pi * data.extinction_coefficient / data.wavelengths)
    elif data.transmission_coefficient is not None and element.thickness is not None:
        # The DD gives a fraction without a reference length. Use the nominal axial thickness.
        transmission = data.transmission_coefficient ** (1 / element.thickness)
    else:
        warn(
            f"{element.path}: no absorption path is available; using unit bulk transmission.",
            RuntimeWarning,
            stacklevel=3,
        )
        return Dielectric(index, ConstantSF(1))
    return Dielectric(index, _spectrum(wavelengths, transmission))


def _material_for_element(element: OpticalElement) -> Material:
    if element.type == OpticalElementType.DIAPHRAGM:
        return AbsorbingSurface()

    data = element.material_properties
    if data is not None:
        material = _tabulated_material(element, data)
        if material is not None:
            return material
        label = f"{data.name} {data.description}"
        if data.type == MaterialType.METAL:
            standalone = {data.name.strip().casefold(), data.description.strip().casefold()}
            for token in re.findall(r"\b[A-Za-z]+\b", label):
                name = token.casefold()
                # Require chemical symbol casing in prose to avoid matching words like "be".
                if len(token) <= 2 and token != token.capitalize() and name not in standalone:
                    continue
                material = _resolve_metal(token)
                if material is not None:
                    return material
        else:
            for name in _GLASS_NAMES:
                if re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", label, re.IGNORECASE):
                    return schott(name)

    mirror = element.type == OpticalElementType.MIRROR
    default = "specular aluminium" if mirror else "N-BK7 glass"
    warn(
        f"{element.path} ({element.name or element.type.name}): "
        f"could not resolve the IDS material; using {default}.",
        RuntimeWarning,
        stacklevel=2,
    )
    return metal.Aluminium() if mirror else schott("N-BK7")
