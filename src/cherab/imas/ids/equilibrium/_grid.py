"""Rectangular profile grid selection shared by equilibrium and magnetic-field readers."""

import numpy as np
from numpy.typing import NDArray

from imas.ids_struct_array import IDSStructArray
from imas.ids_structure import IDSStructure

from ..common.read import array, number


def rectangular_grid(
    profiles: IDSStructArray,
) -> tuple[IDSStructure, NDArray[np.float64], NDArray[np.float64]]:
    """Select the first rectangular profile and read its coordinate axes.

    Returns
    -------
    tuple
        Selected profile and the R and Z grid coordinates.

    Raises
    ------
    RuntimeError
        If no rectangular profile exists.
    """
    for profile in profiles:
        if number(profile.grid_type, "index", required=False) in (None, 1):
            return profile, array(profile.grid, "dim1"), array(profile.grid, "dim2")
    raise RuntimeError("No rectangular grid found in profiles_2d.")
