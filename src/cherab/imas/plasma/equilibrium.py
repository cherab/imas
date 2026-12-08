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
"""Module for loading plasma equilibrium and magnetic field from the equilibrium IDS."""

from collections.abc import Mapping
from typing import Literal, overload

import numpy as np
from numpy.typing import NDArray
from raysect.core.math.function.float.function1d import Interpolator1DArray
from raysect.core.math.function.float.function2d import Arg2D, Interpolator2DArray
from raysect.core.math.function.vector3d.function2d import Blend2D as VectorBlend2D
from raysect.core.math.function.vector3d.function2d import FloatToVector3DFunction2D, Function2D

from cherab.core.math import samplevector2d_grid
from cherab.imas.ids.equilibrium.load_equilibrium import Equilibrium2DData
from cherab.tools.equilibrium import EFITEquilibrium

from .._dbentry import _open_dbentry_for_reading
from ..ids.common import get_ids_time_slice
from ..ids.equilibrium import load_equilibrium_data, load_magnetic_field_data

__all__ = ["load_equilibrium", "load_magnetic_field"]


@overload
def load_equilibrium(
    *args,
    time: float = 0,
    occurrence: int = 0,
    time_threshold: float = np.inf,
    with_psi_interpolator: Literal[False] = False,
    **kwargs,
) -> EFITEquilibrium: ...


@overload
def load_equilibrium(
    *args,
    time: float = 0,
    occurrence: int = 0,
    time_threshold: float = np.inf,
    with_psi_interpolator: Literal[True],
    **kwargs,
) -> tuple[EFITEquilibrium, Interpolator1DArray]: ...


def load_equilibrium(
    *args,
    time: float = 0,
    occurrence: int = 0,
    time_threshold: float = np.inf,
    with_psi_interpolator: bool = False,
    **kwargs,
) -> tuple[EFITEquilibrium, Interpolator1DArray] | EFITEquilibrium:
    """Load plasma equilibrium from the equilibrium IDS and create an `EFITEquilibrium` object.

    Parameters
    ----------
    *args
        IMAS URI, netCDF path, or legacy positional arguments for
        `~imas.db_entry.DBEntry`. For a URI or path, read mode is selected automatically;
        do not pass ``"r"``.
    time
        Time for the equilibrium, by default 0.
    occurrence
        Occurrence index of the ``equilibrium`` IDS, by default 0.
    time_threshold
        Maximum allowed difference between the requested time and the nearest available
        time, by default `numpy.inf`.
    with_psi_interpolator
        If True, returns the ``psi_norm(rho_tor_norm)`` interpolator; otherwise, returns only the
        equilibrium object.
    **kwargs
        Additional `~imas.db_entry.DBEntry` options, such as ``dd_version`` or ``xml_path``.

    Returns
    -------
    equilibrium : `~cherab.tools.equilibrium.efit.EFITEquilibrium`
        The plasma equilibrium object.
    psi_interpolator : `~raysect.core.math.function.float.function1d.interpolate.Interpolator1DArray`
        If ``with_psi_interpolator`` is True and ``rho_tor_norm`` is available, returns the
        ``psi_norm(rho_tor_norm)`` interpolator.
        If rho_tor_norm is not available, raise a `RuntimeError`.

    Raises
    ------
    RuntimeError
        If the equilibrium IDS does not have a time slice or if ``rho_tor_norm`` is not available
        when ``with_psi_interpolator`` is True.
    """
    with _open_dbentry_for_reading(*args, **kwargs) as entry:
        equilibrium_ids = get_ids_time_slice(
            entry, "equilibrium", time=time, occurrence=occurrence, time_threshold=time_threshold
        )

    eq_data = load_equilibrium_data(equilibrium_ids)

    cocos_11to3(eq_data)

    eq_data.psi_norm[0] = min(0, eq_data.psi_norm[0])
    eq_data.psi_norm[-1] = max(1.0, eq_data.psi_norm[-1])

    f_profile = np.array([eq_data.psi_norm, eq_data.f])
    q_profile = np.array([eq_data.psi_norm, eq_data.q])
    equilibrium = EFITEquilibrium(
        eq_data.r,
        eq_data.z,
        eq_data.psi_grid,
        eq_data.psi_axis,
        eq_data.psi_lcfs,
        eq_data.magnetic_axis,
        eq_data.x_points,
        eq_data.strike_points,
        f_profile,
        q_profile,
        eq_data.b_vacuum_radius,
        eq_data.b_vacuum_magnitude,
        eq_data.lcfs_polygon,
        None,  # Limiter Polygon
        eq_data.time,
    )

    if not with_psi_interpolator:
        return equilibrium
    else:
        if eq_data.rho_tor_norm is None:
            raise RuntimeError("rho_tor_norm is not available in the equilibrium IDS.")

        psi_interpolator = Interpolator1DArray(
            eq_data.rho_tor_norm,
            eq_data.psi_norm,
            "cubic",
            "none",
            0,
        )

        return equilibrium, psi_interpolator


def load_magnetic_field(
    *args,
    time: float = 0,
    occurrence: int = 0,
    time_threshold: float = np.inf,
    **kwargs,
) -> Function2D:
    """Load the magnetic field from the equilibrium IDS and return an interpolator function.

    Parameters
    ----------
    *args
        IMAS URI, netCDF path, or legacy positional arguments for
        `~imas.db_entry.DBEntry`. For a URI or path, read mode is selected automatically;
        do not pass ``"r"``.
    time
        Time for the equilibrium, by default 0.
    occurrence
        Occurrence index of the ``equilibrium`` IDS, by default 0.
    time_threshold
        Maximum allowed difference between the requested time and the nearest available
        time, by default `numpy.inf`.
    **kwargs
        Additional `~imas.db_entry.DBEntry` options, such as ``dd_version`` or ``xml_path``.

    Returns
    -------
    `~raysect.core.math.function.vector3d.function2d.base.Function2D`
        The magnetic field interpolator.

    Raises
    ------
    RuntimeError
        If the equilibrium IDS does not have a time slice or its magnetic field is incomplete.
    """
    with _open_dbentry_for_reading(*args, **kwargs) as entry:
        equilibrium_ids = get_ids_time_slice(
            entry, "equilibrium", time=time, occurrence=occurrence, time_threshold=time_threshold
        )

    if not len(equilibrium_ids.time_slice):
        raise RuntimeError("Equilibrium IDS does not have a time slice.")

    b_data = load_magnetic_field_data(equilibrium_ids.time_slice[0].profiles_2d)

    extra_range_r = b_data.r[-1] - b_data.r[0]
    extra_range_z = b_data.z[-1] - b_data.z[0]

    return _interpolate_magnetic_field(
        b_data.r,
        b_data.z,
        (b_data.b_field_r, b_data.b_field_phi, b_data.b_field_z),
        extra_range_r,
        extra_range_z,
    )


def _interpolate_magnetic_field(
    r: NDArray[np.float64],
    z: NDArray[np.float64],
    components: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
    extra_range_r: float,
    extra_range_z: float,
) -> Function2D:
    br, bphi, bz = (
        Interpolator2DArray(r, z, values, "cubic", "linear", extra_range_r, extra_range_z)
        for values in components
    )
    return FloatToVector3DFunction2D(br, bphi, bz)


def _extend_equilibrium_magnetic_field(
    equilibrium: EFITEquilibrium, mesh_extent: Mapping[str, float]
) -> Function2D:
    """Use linear extrapolation where the edge mesh extends beyond the equilibrium grid.

    Returns
    -------
    Function2D
        The original EFIT field within the equilibrium grid and its extrapolation beyond it.
    """
    r_min, r_max = equilibrium.r_range
    z_min, z_max = equilibrium.z_range
    extra_range_r = max(0.0, r_min - mesh_extent["rmin"], mesh_extent["rmax"] - r_max)
    extra_range_z = max(0.0, z_min - mesh_extent["zmin"], mesh_extent["zmax"] - z_max)
    if extra_range_r == 0.0 and extra_range_z == 0.0:
        return equilibrium.b_field

    r, z = equilibrium.r_data, equilibrium.z_data
    b = samplevector2d_grid(equilibrium.b_field, r, z)
    extrapolated_field = _interpolate_magnetic_field(
        r, z, (b[:, :, 0], b[:, :, 1], b[:, :, 2]), extra_range_r, extra_range_z
    )

    # Keep the original EFIT field inside the equilibrium grid.
    radius, height = Arg2D("x"), Arg2D("y")
    inside_grid = (radius >= r_min) * (radius <= r_max) * (height >= z_min) * (height <= z_max)
    return VectorBlend2D(extrapolated_field, equilibrium.b_field, inside_grid)


def cocos_11to3(eq_data: Equilibrium2DData) -> None:
    """Convert from COCOS 11 convention used in IMAS to COCOS 3 convention used in EFIT.

    This function modifies the eq_data in place to convert the coordinates
    and other relevant data from the COCOS 11 convention to the COCOS 3 convention.

    Parameters
    ----------
    eq_data
        `Equilibrium2DData` dataclass instance containing equilibrium data to be converted.
    """
    eq_data.psi_grid = -eq_data.psi_grid / (2.0 * np.pi)
    eq_data.psi_axis = -eq_data.psi_axis / (2.0 * np.pi)
    eq_data.psi_lcfs = -eq_data.psi_lcfs / (2.0 * np.pi)
    eq_data.q = -eq_data.q
    if eq_data.phi is not None:
        eq_data.phi = -eq_data.phi
