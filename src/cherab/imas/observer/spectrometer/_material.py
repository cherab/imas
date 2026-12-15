"""Resolve the material of an IDS optical element."""

from __future__ import annotations

import re
from warnings import warn

import numpy as np
from numpy.typing import NDArray
from raysect.optical import ConstantSF, InterpolatedSF, SpectralFunction
from raysect.optical.library import metal, schott
from raysect.optical.material import AbsorbingSurface, Conductor, Dielectric, Material

from ...ids.spectrometer import MaterialProperties, MaterialType, OpticalElement, OpticalElementType

_METALS = {
    "al": metal.Aluminium,
    "aluminium": metal.Aluminium,
    "aluminum": metal.Aluminium,
    "ag": metal.Silver,
    "silver": metal.Silver,
    "au": metal.Gold,
    "gold": metal.Gold,
    "be": metal.Beryllium,
    "beryllium": metal.Beryllium,
    "co": metal.Cobolt,
    "cobalt": metal.Cobolt,
    "cu": metal.Copper,
    "copper": metal.Copper,
    "fe": metal.Iron,
    "iron": metal.Iron,
    "hg": metal.Mercury,
    "mercury": metal.Mercury,
    "li": metal.Lithium,
    "lithium": metal.Lithium,
    "mg": metal.Magnesium,
    "magnesium": metal.Magnesium,
    "mn": metal.Manganese,
    "manganese": metal.Manganese,
    "na": metal.Sodium,
    "sodium": metal.Sodium,
    "ni": metal.Nickel,
    "nickel": metal.Nickel,
    "pd": metal.Palladium,
    "palladium": metal.Palladium,
    "pt": metal.Platinum,
    "platinum": metal.Platinum,
    "si": metal.Silicon,
    "silicon": metal.Silicon,
    "ti": metal.Titanium,
    "titanium": metal.Titanium,
    "w": metal.Tungsten,
    "tungsten": metal.Tungsten,
}
_GLASS_NAMES = sorted(schott.list(), key=len, reverse=True)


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
                if name in _METALS and (
                    len(name) > 2 or token == name.capitalize() or name in standalone
                ):
                    return _METALS[name]()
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
