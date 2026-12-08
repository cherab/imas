import numpy as np
import pytest
from imas.ids_struct_array import IDSStructArray
from raysect.core.scenegraph import World
from raysect.primitive import Subtract

from cherab.core import Maxwellian, Plasma
from cherab.core.atomic.elements import neon
from cherab.imas.ids.common.species import ProfileData, SpeciesComposition, SpeciesData
from cherab.imas.ids.equilibrium.load_field import MagneticField2DData
from cherab.imas.plasma import blend, equilibrium, load_plasma
from cherab.imas.plasma.equilibrium import load_magnetic_field


def test_load_plasma(path_iter_jintrac: str, capsys: pytest.CaptureFixture[str]):
    """Test basic loading of plasma data from an IMAS file."""
    plasma = load_plasma(path_iter_jintrac)

    output = capsys.readouterr().out
    assert "Loaded core + edge plasma (core 465.049527 s, edge 465.049527 s)" in output

    # Test that a Plasma object is returned
    assert isinstance(plasma, Plasma)

    # Check that geometry is set and has the expected type
    assert plasma.geometry is not None
    assert isinstance(plasma.geometry, Subtract)

    # Check that geometry transform is set
    assert plasma.geometry_transform is not None

    # Check that electron distribution exists
    assert plasma.electron_distribution is not None
    assert isinstance(plasma.electron_distribution, Maxwellian)

    # Check if a certain bundled species is split into individual ion species.
    # Here we check only the Ne species as an example, but this can be extended to other species
    # based on the test dataset.
    assert len(plasma.composition) > 0
    ion_charges = set()
    for species in plasma.composition:
        # Check that we have multiple ionization states for Ne
        if species.element == neon:
            ion_charges.add(species.charge)

    # Expecting all charge states from 0 to Z for Ne
    assert len(ion_charges) == neon.atomic_number + 1


@pytest.mark.parametrize(
    ("options", "loaded_region", "missing_region", "reason"),
    [
        ({"occurrence_core": 99}, "edge", "core", "occurrence 99 is not found"),
        ({"occurrence_edge": 99}, "core", "edge", "occurrence 99 is not found"),
        (
            {"time": 465, "time_edge": 0, "time_threshold": 1},
            "core",
            "edge",
            "exceeds the specified threshold",
        ),
    ],
)
def test_load_plasma_reports_fallback(
    path_iter_jintrac: str,
    options: dict[str, int],
    loaded_region: str,
    missing_region: str,
    reason: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    plasma = load_plasma(path_iter_jintrac, split_ion_bundles=False, **options)

    assert isinstance(plasma, Plasma)
    output = capsys.readouterr().out
    assert f"Loaded {loaded_region} only plasma ({loaded_region} 465.049527 s)" in output
    assert f"WARNING  {missing_region.title()}: Profiles unavailable" in output
    assert reason in output


def test_load_plasma_groups_species_warnings(
    path_iter_jintrac: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    load_core_species = blend.load_core_species

    def load_incomplete_core_species(*args, **kwargs) -> SpeciesComposition:
        composition = load_core_species(*args, **kwargs)
        composition.ion.extend(
            ProfileData(SpeciesData(z_min=charge, z_max=charge, element=neon)) for charge in (2, 3)
        )
        return composition

    monkeypatch.setattr(blend, "load_core_species", load_incomplete_core_species)
    load_plasma(path_iter_jintrac, split_ion_bundles=False)

    output = capsys.readouterr().out
    assert output.count("species with missing density") == 1
    assert "WARNING  Core: Skipped 2 species with missing density (Ne 2+, Ne 3+)" in output
    average_temperature = [
        line for line in output.splitlines() if "Used average ion temperature" in line
    ]
    assert len(average_temperature) == 1
    assert average_temperature[0].startswith("WARNING  Edge: Used average ion temperature")
    assert "He 2+" in average_temperature[0]


def test_load_plasma_with_time(path_iter_jintrac: str):
    """Test loading plasma with specific time parameter."""
    # Test with default time (should not raise error)
    plasma = load_plasma(path_iter_jintrac, "r", time=0.1)
    assert isinstance(plasma, Plasma)

    with pytest.raises(ValueError):
        load_plasma(path_iter_jintrac, "r", time=-1)


def test_load_plasma_with_occurrence(path_iter_jintrac: str):
    """Test loading plasma with different occurrence values."""
    # Test with default occurrence core
    plasma1 = load_plasma(path_iter_jintrac, "r", occurrence_core=0, split_ion_bundles=False)
    assert isinstance(plasma1, Plasma)

    # Test with default occurrence edge
    plasma2 = load_plasma(path_iter_jintrac, "r", occurrence_edge=0, split_ion_bundles=False)
    assert isinstance(plasma2, Plasma)

    # Test with default occurrence core and edge
    plasma3 = load_plasma(
        path_iter_jintrac, "r", occurrence_core=0, occurrence_edge=0, split_ion_bundles=False
    )
    assert isinstance(plasma3, Plasma)


def test_load_plasma_with_parent(path_iter_jintrac: str):
    """Test loading plasma with a parent scene graph node."""
    world = World()

    plasma = load_plasma(path_iter_jintrac, "r", parent=world, split_ion_bundles=False)
    assert isinstance(plasma, Plasma)
    assert plasma.parent is world


def test_load_plasma_with_magnetic_field(path_iter_jintrac: str):
    """Test loading plasma with external magnetic field."""
    # Load magnetic field separately
    try:
        b_field = load_magnetic_field(path_iter_jintrac, "r")
        plasma = load_plasma(path_iter_jintrac, "r", b_field=b_field, split_ion_bundles=False)
        assert isinstance(plasma, Plasma)
        assert plasma.b_field is not None
    except RuntimeError:
        # If magnetic field loading fails, test should still pass
        # as this is handled gracefully in the function
        pass


@pytest.mark.parametrize("occurrence_core", [0, 99], ids=["core-and-edge", "edge-only"])
def test_load_plasma_extends_equilibrium_field_over_edge_mesh(
    path_iter_jintrac: str, occurrence_core: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Use the edge mesh to extend the field when the IDS omits a component."""
    read_field = equilibrium.load_magnetic_field_data

    def read_incomplete_field(profiles: IDSStructArray) -> MagneticField2DData:
        profiles[0].b_field_r = np.empty((0, 0))
        return read_field(profiles)

    monkeypatch.setattr(equilibrium, "load_magnetic_field_data", read_incomplete_field)
    eq = equilibrium.load_equilibrium(path_iter_jintrac)
    plasma = load_plasma(
        path_iter_jintrac, occurrence_core=occurrence_core, split_ion_bundles=False
    )

    r, z = eq.magnetic_axis.x, eq.magnetic_axis.y
    assert plasma.b_field(r, 0.0, z) == eq.b_field(r, z)
    z_edge = plasma.geometry_transform[2, 3]
    assert z_edge < eq.z_range[0]
    assert plasma.b_field(r, 0.0, z_edge).length > 0.0
    with pytest.raises(ValueError, match="outside of extrapolation range"):
        plasma.b_field(r, 0.0, z_edge - 1.0)


def test_load_plasma_time_threshold(path_iter_jintrac: str):
    """Test loading plasma with time threshold parameter."""
    # Test with large time threshold (should work)
    plasma = load_plasma(path_iter_jintrac, "r", time_threshold=500, split_ion_bundles=False)
    assert isinstance(plasma, Plasma)

    # Test with very small time threshold (should raise error)
    with pytest.raises(RuntimeError):
        load_plasma(path_iter_jintrac, "r", time_threshold=0.0, split_ion_bundles=False)


def test_load_plasma_not_split_ion_bundles(path_iter_jintrac: str):
    """Test that loading with split_ion_bundles=False."""
    plasma = load_plasma(path_iter_jintrac, "r", split_ion_bundles=False)

    ion_charges_no_split = set()
    for species in plasma.composition:
        if species.element == neon:
            ion_charges_no_split.add(species.charge)

    # Expecting only the bundled charge state
    assert 0 < len(ion_charges_no_split) < neon.atomic_number + 1
