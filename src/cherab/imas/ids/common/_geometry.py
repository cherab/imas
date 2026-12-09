"""Read point, vector and plane-coordinate structures shared by optical diagnostics."""

from math import degrees

import numpy as np
from numpy.typing import NDArray
from raysect.core.math import Point3D, Vector3D, from_cylindrical

from imas.ids_structure import IDSStructure

from .read import array, number, path


def cartesian_position(node: IDSStructure) -> Point3D:
    """Convert an IDS cylindrical position to a global Cartesian point.

    Returns
    -------
    Point3D
        Cartesian position in metres.

    Raises
    ------
    ValueError
        If the coordinates are missing, non-finite or have negative radius.
    """
    r, phi, z = (number(node, name) for name in ("r", "phi", "z"))
    if r < 0:
        raise ValueError(f"{path(node, 'r')}: radius cannot be negative.")
    return from_cylindrical(r, z, degrees(phi))


def cartesian_vector(node: IDSStructure) -> Vector3D:
    """Read an IDS vector in Cartesian coordinates.

    Returns
    -------
    Vector3D
        Direction with its original length and orientation.
    """
    return Vector3D(*(number(node, axis) for axis in ("x", "y", "z")))


def plane_coordinates(node: IDSStructure) -> NDArray[np.float64]:
    """Read paired X1 and X2 coordinates.

    Returns
    -------
    numpy.ndarray
        Independent (N, 2) array in IDS order.

    Raises
    ------
    ValueError
        If the arrays have different lengths.
    """
    x1, x2 = array(node, "x1"), array(node, "x2")
    if x1.shape != x2.shape:
        raise ValueError(f"{path(node)}: coordinate lengths differ.")
    return np.column_stack((x1, x2))
