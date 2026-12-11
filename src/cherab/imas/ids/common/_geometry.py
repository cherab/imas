"""Read point, vector and plane-coordinate structures shared by optical diagnostics."""

from math import degrees, isfinite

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


def cartesian_vector(node: IDSStructure, *, normalise: bool = False) -> Vector3D:
    """Read an IDS vector in Cartesian coordinates, optionally with unit length.

    Returns
    -------
    Vector3D
        Cartesian vector with its original orientation.

    Raises
    ------
    ValueError
        If normalisation is requested for a vector with zero or non-finite length.
    """
    vector = Vector3D(*(number(node, axis) for axis in ("x", "y", "z")))
    if not normalise:
        return vector
    length = vector.length
    if length == 0 or not isfinite(length):
        raise ValueError(f"{path(node)}: invalid zero or overflowing vector.")
    return vector / length


def plane_coordinates(node: IDSStructure) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Read paired X1 and X2 coordinates.

    Returns
    -------
    tuple of numpy.ndarray
        X1 and X2 coordinate arrays in IDS order, sharing storage with the IDS.

    Raises
    ------
    ValueError
        If the arrays have different lengths.
    """
    x1, x2 = array(node, "x1"), array(node, "x2")
    if x1.shape != x2.shape:
        raise ValueError(f"{path(node)}: coordinate lengths differ.")
    return x1, x2
