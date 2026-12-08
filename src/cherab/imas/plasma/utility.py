# Copyright 2023 Euratom
# Copyright 2023 United Kingdom Atomic Energy Authority
# Copyright 2023 Centro de Investigaciones Energéticas, Medioambientales y Tecnológicas
#
# Licensed under the EUPL, Version 1.1 or – as soon they will be approved by the
# European Commission - subsequent versions of the EUPL (the "Licence");
# You may not use this work except in compliance with the Licence.
# You may obtain a copy of the Licence at:
#
# https://joinup.ec.europa.eu/software/page/eupl5
#
# Unless required by applicable law or agreed to in writing, software distributed
# under the Licence is distributed on an "AS IS" basis, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied.
#
# See the Licence for the specific language governing permissions and limitations
# under the Licence.
"""Module for common utilities to load profiles."""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

from raysect.core.math import Vector3D
from raysect.core.math.function.float import Function2D, Function3D
from raysect.core.math.function.vector3d import Constant3D as ConstantVector3D
from raysect.core.math.function.vector3d import Function2D as VectorFunction2D
from raysect.core.math.function.vector3d import Function3D as VectorFunction3D

from cherab.core.atomic.elements import Element, Isotope

from .._diagnostics import LoadReport
from ..ids.common.species import ProfileData, SpeciesComposition

__all__ = [
    "ProfileInterpolator",
    "get_entry_reference",
    "warn_unsupported_species",
    "get_subset_name_index",
]


ZERO_VELOCITY = ConstantVector3D(Vector3D(0, 0, 0))


def get_entry_reference(entry: object) -> str:
    """Return a human-readable DBEntry reference.

    Parameters
    ----------
    entry
        DBEntry-like object.

    Returns
    -------
    str
        URI if available, otherwise a fallback string using legacy DBEntry attributes
        in ``key=value`` format.
    """
    uri = getattr(entry, "uri", None)
    if uri:
        return str(uri)

    legacy_attr_names = ("backend_id", "db_name", "pulse", "run", "user_name", "data_version")
    parts = []
    for name in legacy_attr_names:
        if hasattr(entry, name):
            parts.append(f"{name}={getattr(entry, name)!r}")

    if not parts:
        return "<unknown DBEntry>"

    return ", ".join(parts)


@dataclass
class ProfileInterpolator:
    """Dataclass to hold the interpolators for profiles."""

    density: Function2D | Function3D | None = None
    """Interpolating function for the density profile. Prefer ``density_thermal`` if available."""
    density_thermal: Function2D | Function3D | None = None
    """Interpolating function for the thermal density profile."""
    density_fast: Function2D | Function3D | None = None
    """Interpolating function for the fast density profile."""
    temperature: Function2D | Function3D | None = None
    """Interpolating function for the temperature profile."""
    velocity: VectorFunction2D | VectorFunction3D | None = None
    """Interpolating function for the velocity profile."""


def iter_species_profiles(
    composition: SpeciesComposition, report: LoadReport
) -> Iterator[tuple[Element | Isotope, int, ProfileData]]:
    """Find ion and neutral profiles suitable for a Cherab distribution.

    Yields
    ------
    tuple[Element | Isotope, int, ProfileData]
        Element or isotope, charge state, and profile.
    """
    for profile in composition.ion + composition.neutral:
        species = profile.species
        if species is None:
            report.warn_species("Skipped {} species with missing element or charge", species)
            continue
        if species.element is None:
            report.warn_species("Skipped {} species with missing element", species)
            continue
        if profile.density_thermal is not None:
            profile.density = profile.density_thermal
        if profile.density is None:
            report.warn_species("Skipped {} species with missing density", species)
            continue
        if profile.temperature is None:
            report.warn_species("Skipped {} species with missing temperature", species)
            continue
        yield species.element, species.z_min, profile


# TODO: Add molecular species to Cherab Plasma when molecular models are available:
# - represent neutral and charged molecules in Plasma.composition;
# - construct distributions using molecular masses;
# - integrate molecular collision and radiative models.
def warn_unsupported_species(
    composition: SpeciesComposition,
    species_type: Literal["ion_bundle", "molecule", "molecular_bundle"],
    report: LoadReport | None = None,
) -> None:
    """Warn if species of a given type are present in the composition dictionary.

    Parameters
    ----------
    composition
        Instance of the `.SpeciesComposition` dataclass
    species_type
        Type of species to check for (e.g., 'ion_bundle', 'molecule', 'molecular_bundle').
    report
        Report to collect warnings in. If None, print warnings immediately.
    """
    warnings = report if report is not None else LoadReport("Species")
    species_name = species_type.replace("_", " ")
    for profile in getattr(composition, species_type, None) or ():
        warnings.warn_species(f"Skipped {{}} unsupported {species_name}{{plural}}", profile.species)
    if report is None:
        warnings.print_warnings()


def get_subset_name_index(subset_id_dict: dict, grid_subset_id: int | str) -> tuple[str, int]:
    """Get the name and index of a grid subset from its identifier.

    Parameters
    ----------
    subset_id_dict
        Dictionary with grid subset indices.
    grid_subset_id
        Identifier of the grid subset. Either index or name.

    Returns
    -------
    grid_subset_name
        Name of the grid subset.
    grid_subset_index
        Index of the grid subset.

    Raises
    ------
    ValueError
        If the grid subset with the given identifier is not found.
    """
    subset_id = subset_id_dict.copy()
    subset_id.update({value: key for key, value in subset_id.items()})

    try:
        grid_subset_index = int(grid_subset_id)
        grid_subset_name = subset_id[grid_subset_index]
    except ValueError as err1:
        try:
            grid_subset_name = str(grid_subset_id)
            grid_subset_index = subset_id[grid_subset_name]
        except KeyError:
            raise ValueError(f"Unable to find a grid subset with ID {grid_subset_id}.") from err1
    except KeyError as err2:
        raise ValueError(f"Unable to find a grid subset with ID {grid_subset_id}.") from err2

    return grid_subset_name, grid_subset_index
