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
"""Module for loading 2D plasma equilibrium data from the equilibrium IDS."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from raysect.core.math import Point2D

from imas.ids_structure import IDSStructure
from imas.ids_toplevel import IDSToplevel

from ..common.read import array, number
from ._grid import rectangular_grid

__all__ = ["load_equilibrium_data"]


@dataclass
class Equilibrium2DData:
    """Dataclass to hold 2D plasma equilibrium data."""

    r: NDArray[np.float64]
    z: NDArray[np.float64]
    psi_grid: NDArray[np.float64]
    psi_axis: float
    psi_lcfs: float
    magnetic_axis: Point2D
    x_points: list[Point2D]
    strike_points: list[Point2D]
    psi_norm: NDArray[np.float64]
    f: NDArray[np.float64]
    q: NDArray[np.float64]
    phi: NDArray[np.float64] | None
    rho_tor_norm: NDArray[np.float64] | None
    b_vacuum_radius: float
    b_vacuum_magnitude: float
    lcfs_polygon: NDArray[np.float64]
    time: float


def load_equilibrium_data(
    equilibrium_ids: IDSToplevel,
) -> Equilibrium2DData:
    """Load 2D plasma equilibrium data from the equilibrium IDS.

    Parameters
    ----------
    equilibrium_ids
        The time-slice of the equilibrium IDS.

    Returns
    -------
    Equilibrium2DData
        Dataclass instance containing the following attributes:

        :r: ``(N, )`` ndarray with R coordinates of rectangular grid,
        :z: ``(M, )`` ndarray with Z coordinates of rectangular grid,
        :psi_grid: ``(N, M)`` ndarray with psi grid values,
        :psi_axis: The psi value at the magnetic axis,
        :psi_lcfs: The psi value at the LCFS,
        :magnetic_axis: Point2D containing the coordinates of the magnetic axis,
        :x_points: list or tuple of Point2D x-points,
        :strike_points: list or tuple of Point2D strike-points,
        :psi_norm: ``(K, )`` ndarray with the values of psi_norm,
        :f: ``(K, )`` ndarray with the current flux profile on psi_norm,
        :q: ``(K, )`` ndarray with the safety factor (q) profile on psi_norm,
        :phi: ``(K, )`` ndarray with the toroidal flux profile on psi_norm,
        :rho_tor_norm: ``(K, )`` ndarray with the normalised toroidal flux coordinate on psi_norm,
        :b_vacuum_radius: Vacuum B-field reference radius (in meters),
        :b_vacuum_magnitude: Vacuum B-Field magnitude at the reference radius,
        :lcfs_polygon: ``(2, L)`` ndarray of ``[[x0, ...], [y0, ...]]`` vertices specifying the LCFS
            boundary
        :time: The time stamp of the time-slice (in seconds).

    Raises
    ------
    RuntimeError
        If the required data is not available in the IDS.
    """
    if not len(equilibrium_ids.time_slice):
        raise RuntimeError("Equilibrium IDS does not have a time slice.")

    profiles_2d = equilibrium_ids.time_slice[0].profiles_2d

    prof2d, r, z = rectangular_grid(profiles_2d)

    psi_grid = array(prof2d, "psi", ndim=2)
    if psi_grid.shape != (r.size, z.size):
        raise RuntimeError(
            "Unable to read equilibrium: the shape of 'profiles_2d[i].psi' does not match the grid shape."
        )

    profiles_1d = equilibrium_ids.time_slice[0].profiles_1d

    psi1d = array(profiles_1d, "psi")
    global_quantities = equilibrium_ids.time_slice[0].global_quantities
    psi_axis = number(global_quantities, "psi_axis")
    psi_lcfs = number(global_quantities, "psi_boundary")

    psi_norm = (psi1d - psi_axis) / (psi_lcfs - psi_axis)
    psi_norm, index = np.unique(psi_norm, return_index=True)
    f: NDArray[np.float64] = array(profiles_1d, "f")[index]
    q: NDArray[np.float64] = array(profiles_1d, "q")[index]

    # additional 1D profiles
    phi = array(profiles_1d, "phi", required=False)
    rho_tor_norm = array(profiles_1d, "rho_tor_norm", required=False)
    if phi is not None:
        phi = phi[index]
    if rho_tor_norm is not None:
        rho_tor_norm = rho_tor_norm[index]
    axis = global_quantities.magnetic_axis
    magnetic_axis = Point2D(number(axis, "r"), number(axis, "z"))

    boundary = equilibrium_ids.time_slice[0].boundary

    x_points = _boundary_points(boundary, "x_point")
    strike_points = _boundary_points(boundary, "strike_point")
    lcfs_polygon = np.stack((array(boundary.outline, "r"), array(boundary.outline, "z")))

    # exclude the recurring points from the polygon
    if lcfs_polygon.shape[1]:
        _, index = np.unique(lcfs_polygon, return_index=True, axis=1)
        lcfs_polygon = lcfs_polygon[:, np.sort(index)]

    if lcfs_polygon.shape[1] < 3:
        raise RuntimeError(
            "Unable to read equilibrium: boundary.outline contains less than 3 unique points."
        )

    vacuum_field = equilibrium_ids.vacuum_toroidal_field
    b_vacuum_radius = number(vacuum_field, "r0")
    b_vacuum_magnitude = float(array(vacuum_field, "b0")[0])
    time = float(array(equilibrium_ids, "time")[0])

    return Equilibrium2DData(
        r=r,
        z=z,
        psi_grid=psi_grid,
        psi_axis=psi_axis,
        psi_lcfs=psi_lcfs,
        magnetic_axis=magnetic_axis,
        x_points=x_points,
        strike_points=strike_points,
        psi_norm=psi_norm,
        f=f,
        q=q,
        phi=phi,
        rho_tor_norm=rho_tor_norm,
        b_vacuum_radius=b_vacuum_radius,
        b_vacuum_magnitude=b_vacuum_magnitude,
        lcfs_polygon=lcfs_polygon,
        time=time,
    )


def _boundary_points(boundary: IDSStructure, name: str) -> list[Point2D]:
    points = []
    for point in getattr(boundary, name, ()):
        r = number(point, "r", required=False)
        z = number(point, "z", required=False)
        if r is not None and z is not None:
            points.append(Point2D(r, z))
    return points
