import numpy as np
from imas import IDSFactory

from cherab.imas.ids.common.species import ProfileData, SpeciesType
from cherab.imas.ids.core_profiles import load_profiles


def test_load_core_species_preserves_molecular_ion(monkeypatch) -> None:
    profiles = IDSFactory(version="4.1.0").core_profiles().profiles_1d
    profiles.resize(1)
    profile_1d = profiles[0]
    profile_1d.ion.resize(1)
    ion = profile_1d.ion[0]
    ion.element.resize(1)
    ion.element[0].a, ion.element[0].z_n, ion.element[0].atoms_n = 2.0, 1.0, 2
    ion.state.resize(1)
    ion.state[0].z_min = ion.state[0].z_max = 1.0

    def fake_load_core_profiles(_structure, species, backup_species_struct=None):
        return ProfileData(
            species=species,
            density=np.ones(1),
            temperature=np.ones(1),
        )

    monkeypatch.setattr(load_profiles, "load_core_profiles", fake_load_core_profiles)
    monkeypatch.setattr(load_profiles, "_get_profile", lambda *_args, **_kwargs: None)

    composition = load_profiles.load_core_species(profile_1d, split_ion_bundles=False)

    assert len(composition.molecule) == 1
    assert composition.molecule[0].species.species_type is SpeciesType.MOLECULE
    assert composition.molecule[0].species.z_min == 1
