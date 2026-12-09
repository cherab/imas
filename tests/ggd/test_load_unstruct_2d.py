from typing import cast

import numpy as np
import pytest
from imas import DBEntry, IDSFactory

from cherab.imas.ggd import CellData
from cherab.imas.ggd.base_mesh import as_cell_data
from cherab.imas.ids.common import get_ids_time_slice
from cherab.imas.ids.common.ggd import load_grid


def test_cell_data_validation():
    """Cell data accepts one-dimensional float sequences and arrays only."""
    data: CellData = (1.0, 2.0)

    np.testing.assert_array_equal(as_cell_data(data, 2), np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="one-dimensional"):
        as_cell_data(cast(CellData, [[1.0, 2.0]]), 2)
    with pytest.raises(ValueError, match="contain 2 values"):
        as_cell_data(np.array([1.0]), 2)


def test_iter_solps_cells_subset(path_iter_solps: str):
    """The SOLPS ``Cells`` subset maps directly onto the loaded grid cells."""
    with DBEntry(path_iter_solps, "r") as entry:
        ids = get_ids_time_slice(entry, "edge_profiles", time=0)

    grid, subsets, _ = load_grid(ids.grid_ggd[0], with_subsets=True)

    cells, valid_mask = subsets["Cells"]
    subset = grid.subset(cells, name="Cells", valid_data_mask=valid_mask)

    assert len(cells) == grid.num_cell
    assert any(len(cell) == 3 for cell in grid.cells)
    assert subset.num_cell == len(cells)


def test_load_grid_groups_warnings(capsys: pytest.CaptureFixture[str]) -> None:
    grids = IDSFactory(version="4.1.0").edge_profiles().grid_ggd
    grids.resize(1)
    grid_ggd = grids[0]
    grid_ggd.space.resize(1)
    objects = grid_ggd.space[0].objects_per_dimension
    objects.resize(3)

    vertices = objects[0].object
    vertices.resize(6)
    points = [(1.0, 0.0), (2.0, 0.0), (3.0, 0.0), (1.0, 1.0), (2.0, 1.0), (3.0, 1.0)]
    for vertex, point in zip(vertices, points, strict=True):
        vertex.geometry = point

    faces = objects[2].object
    faces.resize(2)
    faces[0].nodes = [1, 2, 5, 4]
    faces[1].nodes = [2, 3, 6, 5]

    grid_ggd.grid_subset.resize(3)
    for subset, name, num_objects in zip(
        grid_ggd.grid_subset,
        ("Cells", "Target", "Guard"),
        (1, 2, 2),
        strict=True,
    ):
        subset.identifier.name = name
        subset.dimension = 3
        subset.element.resize(1)
        subset.element[0].object.resize(num_objects)
        for index, obj in enumerate(subset.element[0].object, start=1):
            obj.index = index

    grid, subsets, _ = load_grid(grid_ggd, with_subsets=True)

    assert grid.num_cell == 2
    assert set(subsets) == {"Cells"}
    assert capsys.readouterr().out.splitlines() == [
        "WARNING  GGD: Could not verify node winding order for 2 cells. Used the input node order.",
        "WARNING  GGD: Skipped 2 grid subsets with elements referencing multiple objects (Guard, Target)",
    ]
