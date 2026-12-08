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
"""Module to offer the plasma object, blending core with edge profiles."""

from collections.abc import Callable
from dataclasses import fields

import numpy as np
from raysect.core.math import translate
from raysect.core.math.function.float import Function2D, Function3D
from raysect.core.math.function.vector3d import Function2D as VectorFunction2D
from raysect.core.scenegraph._nodebase import _NodeBase
from raysect.primitive import Cylinder, Subtract
from scipy.constants import atomic_mass, electron_mass

from cherab.core import AtomicData, Maxwellian, Plasma, Species
from cherab.core.math import VectorAxisymmetricMapper
from cherab.tools.equilibrium import EFITEquilibrium
from imas.ids_structure import IDSStructure

from .._dbentry import _open_dbentry_for_reading
from .._diagnostics import LoadReport, print_load_summary
from ..ids.common import get_ids_time_slice
from ..ids.common.ggd import load_grid
from ..ids.common.grid_radial import get_psi_norm, load_core_grid
from ..ids.common.species import select_profile_data
from ..ids.core_profiles import load_core_species
from ..ids.edge_profiles import load_edge_species
from ..math.blend import blend_core_edge_functions
from .core import get_core_interpolators, load_core_plasma
from .edge import _get_profile_indices, get_edge_interpolators, load_edge_plasma
from .equilibrium import _extend_equilibrium_magnetic_field, load_equilibrium, load_magnetic_field
from .utility import (
    ZERO_VELOCITY,
    ProfileInterpolator,
    get_entry_reference,
    get_subset_name_index,
    iter_species_profiles,
    warn_unsupported_species,
)

__all__ = ["load_plasma"]


def load_plasma(
    *args,
    time: float = 0,
    occurrence_core: int = 0,
    edge_args: tuple | None = None,
    edge_kwargs: dict | None = None,
    time_edge: float | None = None,
    occurrence_edge: int = 0,
    grid_ggd: IDSStructure | None = None,
    grid_subset_id: int | str = 5,
    equilibrium: EFITEquilibrium | None = None,
    b_field: VectorFunction2D | None = None,
    psi_interpolator: Callable[[float], float] | None = None,
    mask: Function2D | Function3D | None = None,
    time_threshold: float = np.inf,
    split_ion_bundles: bool = True,
    atomic_data: AtomicData | None = None,
    parent: _NodeBase | None = None,
    **kwargs,
) -> Plasma:
    """Load core and edge profiles and create a `~cherab.core.plasma.node.Plasma` object.

    If the ``edge_profiles`` IDS is empty, returns only the core plasma.
    If the ``core_profiles`` IDS is empty, returns only the edge plasma.

    On success, prints the loaded regions, their actual profile times, and any
    species-loading warnings grouped by region and reason to standard output.

    To load the edge plasma from a different IMAS entry, use `edge_args` and `edge_kwargs`
    to pass different arguments to the `~imas.db_entry.DBEntry` constructor.

    The distribution of each species is defined with `~cherab.core.distribution.Maxwellian` using
    its density and temperature profiles, which are mapped to 3D using the provided `equilibrium`.

    The ion bundle species are split into their constituent charge states
    using `.solve_coronal_equilibrium` when `.split_ion_bundles` is True and the necessary atomic
    data is available. Otherwise, ion bundles are ignored with a warning.

    Parameters
    ----------
    *args
        IMAS URI, netCDF path, or legacy positional arguments for the core plasma's
        `~imas.db_entry.DBEntry`. For a URI or path, read mode is selected automatically;
        do not pass ``"r"``.
    time
        Time for the core plasma, by default 0.
    occurrence_core
        Occurrence index of the ``core_profiles`` IDS, by default 0.
    edge_args
        URI, netCDF path, or legacy positional DBEntry arguments for the edge plasma if
        different from the core plasma. Read mode is selected automatically. By default
        None: uses the same source as `*args`.
    edge_kwargs
        Additional DBEntry options for the edge plasma if different from the core plasma.
        By default None: uses the same options as `**kwargs`.
    time_edge
        Time for the edge plasma. If None, uses `~cherab.imas.plasma.load_plasma.time`.
        By default None.
    occurrence_edge
        Occurrence index of the ``edge_profiles`` IDS, by default 0.
    grid_ggd
        Alternative ``grid_ggd`` structure describing the grid. By default None.
    grid_subset_id
        Identifier of the grid subset (index or name). By default 5 (``"Cells"``).
        The list of grid subset identifiers can be seen at
        https://imas-data-dictionary.readthedocs.io/en/latest/generated/identifier/ggd_subset_identifier.html
    equilibrium
        Alternative `~cherab.tools.equilibrium.efit.EFITEquilibrium` used to map core
        profiles. By default None: the equilibrium is read from the same IMAS query as the
        core profiles. Ignored if the core plasma is not available.
    b_field
        Alternative 2D interpolator of the magnetic field vector (Br, Bphi, Bz).
        By default None: the magnetic field is loaded from the ``equilibrium`` IDS.
        If its components are incomplete, the field is derived from the equilibrium and
        linearly extrapolated to cover the edge mesh.
    psi_interpolator
        Alternative ``psi_norm(rho_tor_norm)`` interpolator.
        Used only if ``psi`` is missing in the core grid. By default None.
        Obtained from the ``equilibrium`` IDS.
    mask
        Mask function used for blending: ``(1 - mask) * f_edge + mask * f_core``.
        By default, uses `~cherab.tools.equilibrium.efit.EFITEquilibrium`'s `inside_lcfs`.
    time_threshold
        Maximum allowed difference between the requested time and the nearest
        available time, by default `numpy.inf`.
    split_ion_bundles
        Whether to split ion bundles into their constituent charge states using
        `.solve_coronal_equilibrium`, by default True.
    atomic_data
        Atomic data provider class for this plasma, by default None.
        If None, some species (e.g. ion_bundle) may not be properly loaded.
    parent
        Parent node in the Raysect scene graph, by default None.
        Typically a `~raysect.optical.scenegraph.world.World` instance.
    **kwargs
        Additional `~imas.db_entry.DBEntry` options for the core plasma, such as
        ``dd_version`` or ``xml_path``.

    Returns
    -------
    `~cherab.core.plasma.node.Plasma`
        Plasma object with core and/or edge profiles.

    Raises
    ------
    RuntimeError
        If neither core nor edge profiles are available in the IMAS entry.
    ValueError
        If the provided equilibrium is not an instance of `~cherab.tools.equilibrium.efit.EFITEquilibrium`.
    RuntimeError
        If there are issues with the core or edge profiles (e.g. missing electron profile,
        missing density or temperature profiles, empty grids, etc.) that prevent the plasma from
        being created.
    """
    # -----------------------------------------
    # === Load core/edge profiles from IMAS ===
    # -----------------------------------------
    # The core and edge profiles are loaded separately to allow for the case where one of them is missing.
    # If the edge profiles are missing, the core plasma is still created and returned, and vice versa.

    core_report = LoadReport("Core")
    edge_report = LoadReport("Edge")
    edge_args = edge_args or args
    edge_kwargs = edge_kwargs or kwargs
    if time_edge is None:
        time_edge = time

    # === Core profiles IDS ===
    try:
        with _open_dbentry_for_reading(*args, **kwargs) as entry_core:
            core_profiles_ids = get_ids_time_slice(
                entry_core,
                "core_profiles",
                time=time,
                occurrence=occurrence_core,
                time_threshold=time_threshold,
            )
            core_entry_reference = get_entry_reference(entry_core)
    except RuntimeError as exc:
        core_report.warn(f"Profiles unavailable ({exc})")
        plasma = load_edge_plasma(
            *edge_args,
            time=time_edge,
            occurrence=occurrence_edge,
            grid_ggd=grid_ggd,
            grid_subset_id=grid_subset_id,
            b_field=b_field,
            time_threshold=time_threshold,
            split_ion_bundles=split_ion_bundles,
            atomic_data=atomic_data,
            parent=parent,
            _report=edge_report,
            **edge_kwargs,
        )
        print_load_summary(core_report, edge_report)
        return plasma

    # === Edge profiles IDS ===
    try:
        with _open_dbentry_for_reading(*edge_args, **edge_kwargs) as entry_edge:
            edge_profiles_ids = get_ids_time_slice(
                entry_edge,
                "edge_profiles",
                time=time_edge,
                occurrence=occurrence_edge,
                time_threshold=time_threshold,
            )
            edge_entry_reference = get_entry_reference(entry_edge)
    except RuntimeError as exc:
        edge_report.warn(f"Profiles unavailable ({exc})")
        plasma = load_core_plasma(
            *args,
            time=time,
            occurrence=occurrence_core,
            equilibrium=equilibrium,
            b_field=b_field,
            psi_interpolator=psi_interpolator,
            time_threshold=time_threshold,
            parent=parent,
            split_ion_bundles=split_ion_bundles,
            atomic_data=atomic_data,
            _report=core_report,
            **kwargs,
        )
        print_load_summary(core_report, edge_report)
        return plasma

    if not len(core_profiles_ids.profiles_1d):
        raise RuntimeError("The profiles_1d AOS in core_profiles IDS is empty.")

    if not len(edge_profiles_ids.grid_ggd) and grid_ggd is None:
        raise RuntimeError(
            "The 'grid_ggd' AOS of the edge_profiles IDS is empty "
            + "and an alternative grid_ggd structure is not provided."
        )

    if not len(edge_profiles_ids.ggd):
        raise RuntimeError("The 'ggd' AOS of the edge_profiles IDS is empty.")

    # Load equilibrium data
    if equilibrium is None:
        equilibrium, psi_interp = load_equilibrium(
            *args, time=time, with_psi_interpolator=True, **kwargs
        )
        psi_interpolator = psi_interpolator or psi_interp

    if not isinstance(equilibrium, EFITEquilibrium):
        raise ValueError("Argument equilibrium must be a EFITEquilibrium instance.")

    # If no mask is provided, use the inside_lcfs function of the equilibrium as the default mask.
    mask = mask or equilibrium.inside_lcfs

    # === Core grid, composition and psi_norm ===
    core_grid = load_core_grid(core_profiles_ids.profiles_1d[0].grid)

    composition_core = load_core_species(
        core_profiles_ids.profiles_1d[0],
        split_ion_bundles=split_ion_bundles,
        atomic_data=atomic_data,
        _report=core_report,
    )

    psi_norm = get_psi_norm(
        core_grid.psi,
        equilibrium.psi_axis,
        equilibrium.psi_lcfs,
        core_grid.rho_tor_norm,
        psi_interpolator,
    )

    # === Edge grid and composition ===
    grid_ggd = grid_ggd or edge_profiles_ids.grid_ggd[0]
    needs_external_grid_reference = (
        not len(grid_ggd.space) and len(grid_ggd.path) and "#" in str(grid_ggd.path)
    )
    if needs_external_grid_reference:
        with _open_dbentry_for_reading(*edge_args, **edge_kwargs) as entry:
            grid, subsets, subset_id = load_grid(grid_ggd, with_subsets=True, entry=entry)
    else:
        grid, subsets, subset_id = load_grid(grid_ggd, with_subsets=True)

    try:
        grid_subset_name, grid_subset_index = get_subset_name_index(subset_id, grid_subset_id)

        subset_indices, subset_mask = subsets[grid_subset_name]
        if not np.array_equal(subset_indices, np.arange(grid.num_cell, dtype=int)):
            # To reduce memory usage, create the sub-grid only if needed.
            grid = grid.subset(subset_indices, name=grid_subset_name, valid_data_mask=subset_mask)
    except ValueError:
        edge_report.warn(
            f"Grid subset {grid_subset_id!r} not found. Using profile subset index 5.",
        )
        grid_subset_index = 5  # Default to 'Cells' subset index 5

    if b_field is None:
        try:
            b_field = load_magnetic_field(*args, time=time, **kwargs)
        except RuntimeError:
            b_field = _extend_equilibrium_magnetic_field(equilibrium, grid.mesh_extent)

    composition_edge = load_edge_species(
        edge_profiles_ids.ggd[0],
        grid_subset_index=grid_subset_index,
        split_ion_bundles=split_ion_bundles,
        atomic_data=atomic_data,
        _report=edge_report,
    )
    profile_indices, source_size = _get_profile_indices(grid_ggd, grid_subset_index)
    if profile_indices is not None:
        select_profile_data(composition_edge, profile_indices, source_size)

    # ----------------------------
    # === Create Plasma object ===
    # ----------------------------
    time_core = core_profiles_ids.time[0]
    time_edge = edge_profiles_ids.time[0]
    name = (
        f"IMAS core + edge plasma: core/edge time {time_core}/{time_edge}, "
        f"uri {core_entry_reference} / {edge_entry_reference}."
    )
    plasma = Plasma(parent=parent, name=name)

    # Create plasma geometry
    radius_outer = grid.mesh_extent["rmax"]
    radius_inner = grid.mesh_extent["rmin"]
    height = grid.mesh_extent["zmax"] - grid.mesh_extent["zmin"]
    zmin = grid.mesh_extent["zmin"]
    plasma.geometry = Subtract(Cylinder(radius_outer, height), Cylinder(radius_inner, height))
    plasma.geometry_transform = translate(0, 0, zmin)

    # Add magnetic field
    plasma.b_field = VectorAxisymmetricMapper(b_field)

    # Add atomic data
    if atomic_data is not None:
        plasma.atomic_data = atomic_data

    # ------------------------------------
    # === Define Electron Distribution ===
    # ------------------------------------
    for composition, ids_name in [
        (composition_core, "core_profiles"),
        (composition_edge, "edge_profiles"),
    ]:
        if composition.electron.density_thermal is not None:
            composition.electron.density = composition.electron.density_thermal

        if composition.electron is None:
            raise RuntimeError(f"Electron profile is missing in the {ids_name} IDS.")
        if composition.electron.density is None:
            raise RuntimeError(f"Electron density profile is missing in the {ids_name} IDS.")
        if composition.electron.temperature is None:
            raise RuntimeError(f"Electron temperature profile is missing in the {ids_name} IDS.")

    interp_edge = get_edge_interpolators(grid, composition_edge.electron, b_field, return3d=True)
    interp_core = get_core_interpolators(
        psi_norm,
        composition_core.electron,
        equilibrium,
        return3d=True,
    )

    interp = blend_core_edge_interpolators(interp_core, interp_edge, mask, return3d=True)

    plasma.electron_distribution = Maxwellian(
        interp.density,
        interp.temperature,
        interp.velocity or ZERO_VELOCITY,
        electron_mass,
    )

    # -----------------------------------------------
    # === Define Species Distribution/Composition ===
    # -----------------------------------------------

    # === Ion/Neutral Species ===

    # Validate and prepare the core and edge species profiles
    species_core = {
        (element, charge): profile
        for element, charge, profile in iter_species_profiles(composition_core, core_report)
    }
    species_edge = {
        (element, charge): profile
        for element, charge, profile in iter_species_profiles(composition_edge, edge_report)
    }

    # Blend core and edge species profiles together
    species = {}

    for core_key, core_profile in species_core.items():
        if core_key in species_edge:
            edge_profiles = species_edge[core_key]

            core_interp = get_core_interpolators(
                psi_norm, core_profile, equilibrium, return3d=False
            )
            edge_interp = get_edge_interpolators(grid, edge_profiles, b_field, return3d=False)

            species[core_key] = blend_core_edge_interpolators(
                core_interp, edge_interp, mask, return3d=True
            )
        else:
            species[core_key] = get_core_interpolators(
                psi_norm, core_profile, equilibrium, return3d=True
            )

    for edge_key, edge_profiles in species_edge.items():
        if edge_key not in species_core:
            species[edge_key] = get_edge_interpolators(grid, edge_profiles, b_field, return3d=True)

    # Add the blended species to the plasma composition
    for (element, charge), interp in species.items():
        try:
            plasma.composition.get(element, charge)
            if (element, charge) in species_core:
                core_report.warn_species(
                    "Skipped {} species already defined in the plasma",
                    species_core[element, charge].species,
                )
            if (element, charge) in species_edge:
                edge_report.warn_species(
                    "Skipped {} species already defined in the plasma",
                    species_edge[element, charge].species,
                )
            continue
        except ValueError:
            pass

        distribution = Maxwellian(
            interp.density,
            interp.temperature,
            interp.velocity or ZERO_VELOCITY,
            element.atomic_weight * atomic_mass,
        )

        plasma.composition.add(Species(element, charge, distribution))

    # === Ion Bundle Species ===
    # Ion bundles are split into their constituent charge states at the composition level.
    warn_unsupported_species(composition_core, "ion_bundle", core_report)
    warn_unsupported_species(composition_edge, "ion_bundle", edge_report)

    # === Molecular Species ===
    # TODO: properly support molecular species.
    # For now, just issue a warning if any molecule or molecular_bundle species are present in the composition.
    warn_unsupported_species(composition_core, "molecule", core_report)
    warn_unsupported_species(composition_edge, "molecule", edge_report)
    warn_unsupported_species(composition_core, "molecular_bundle", core_report)
    warn_unsupported_species(composition_edge, "molecular_bundle", edge_report)

    core_report.time = float(time_core)
    edge_report.time = float(time_edge)
    print_load_summary(core_report, edge_report)
    return plasma


def blend_core_edge_interpolators(
    core_interpolators: ProfileInterpolator,
    edge_interpolators: ProfileInterpolator,
    mask: Function2D | Function3D,
    return3d: bool = False,
) -> ProfileInterpolator:
    """Blend together interpolators for the core and edge using the modulating mask function.

    Parameters
    ----------
    core_interpolators
        Instance of `.ProfileInterpolator` with 2D or 3D core profiles interpolators.
    edge_interpolators
        Instance of `.ProfileInterpolator` with 2D or 3D edge profiles interpolators.
    mask
        Mask function used for blending: ``(1 - mask) * f_edge + mask * f_core``.
    return3d
        If True, return the 3D functions for 2D interpolators assuming rotational symmetry,
        by default False.

    Returns
    -------
    ProfileInterpolator
        Instance of `.ProfileInterpolator` with blended interpolators.
    """
    interpolators = ProfileInterpolator()

    for field in fields(core_interpolators):
        core_func = getattr(core_interpolators, field.name, None)
        edge_func = getattr(edge_interpolators, field.name, None)
        setattr(
            interpolators,
            field.name,
            blend_core_edge_functions(core_func, edge_func, mask, return3d),
        )

    return interpolators
