"""The supporting changes the io package depends on.

``fishmol.data`` gained symbol/atomic-number lookups, ``fishmol.utils`` now
owns the single canonical ``Cell``, and ``Atoms`` carries per-frame metadata.
"""

import numpy as np
import pytest

from fishmol import data, utils
from fishmol.atoms import Atom, Atoms, Cell, as_cell


# ── fishmol.data lookups ──────────────────────────────────────────────────────

def test_chemical_symbols_is_indexable_by_atomic_number():
    assert data.chemical_symbols[0] == 'X'
    assert data.chemical_symbols[1] == 'H'
    assert data.chemical_symbols[26] == 'Fe'
    assert data.chemical_symbols[40] == 'Zr'
    assert data.chemical_symbols[118] == 'Og'
    assert len(data.chemical_symbols) == 119


def test_atomic_numbers_is_the_inverse_of_chemical_symbols():
    for z, symbol in enumerate(data.chemical_symbols):
        if z == 0:
            continue
        assert data.atomic_numbers[symbol] == z


def test_lookups_are_derived_from_the_existing_mass_table():
    """No second mass table, so the two cannot drift apart."""
    assert len(data.atomic_masses) == len(data.elements) + 1
    for z, symbol in enumerate(data.chemical_symbols):
        if z:
            assert data.atomic_masses[z] == data.elements[symbol]


@pytest.mark.parametrize('z, expected', [
    (1, 'H'), (26, 'Fe'), (40, 'Zr'), (118, 'Og'),
    (0, 'X'), (119, 'X'), (-1, 'X'), (None, 'X'), ('zzz', 'X'),
])
def test_symbol_from_z(z, expected):
    assert data.symbol_from_z(z) == expected


@pytest.mark.parametrize('mass, expected', [
    (1.00794, 'H'), (1.008, 'H'), (15.9994, 'O'), (55.845, 'Fe'),
    (91.224, 'Zr'), (58.6934, 'Ni'),
])
def test_symbol_from_mass(mass, expected):
    assert data.symbol_from_mass(mass) == expected


def test_symbol_from_mass_refuses_a_bad_match_rather_than_guessing():
    assert data.symbol_from_mass(999.0) == 'X'
    assert data.symbol_from_mass(None) == 'X'


def test_symbol_from_mass_tolerance_is_adjustable():
    # 2.5 u is 1.49 away from H and 1.50 from He, so neither is within the
    # default 0.5 u tolerance.
    assert data.symbol_from_mass(2.5) == 'X'
    assert data.symbol_from_mass(2.5, tol=1.6) == 'H'


# ── The canonical Cell ────────────────────────────────────────────────────────

def test_atoms_and_utils_share_one_cell_class():
    assert Cell is utils.Cell
    assert as_cell is utils.as_cell


def test_cell_none_gives_a_null_lattice_not_an_object_array():
    """Previously this produced ``array(None, dtype=object)``."""
    atoms = Atoms(symbs=['Ar'], pos=[[0.0, 0.0, 0.0]])
    assert atoms.cell.lattice is None
    assert atoms.has_cell is False


def test_has_cell_is_true_once_a_lattice_is_attached():
    atoms = Atoms(symbs=['Ar'], pos=[[0.0, 0.0, 0.0]], cell=np.eye(3) * 5)
    assert atoms.has_cell is True


@pytest.mark.parametrize('value', [
    None,
    Cell(None),
    Cell(np.asarray(None)),          # the legacy 0-d object array
])
def test_as_cell_normalises_every_empty_spelling(value):
    assert as_cell(value).lattice is None


def test_as_cell_accepts_arrays_lists_and_cells():
    expected = np.eye(3) * 5
    for value in (expected, expected.tolist(), Cell(expected)):
        got = as_cell(value)
        assert got.lattice.dtype == np.float64
        assert np.allclose(got.lattice, expected)


def test_coordinate_conversion_without_a_cell_explains_itself():
    atoms = Atoms(symbs=['Ar'], pos=[[0.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match='needs a unit cell'):
        atoms.to_crys()


def test_coordinate_conversion_rejects_a_wrong_shaped_lattice():
    with pytest.raises(ValueError, match=r'\(3, 3\) lattice'):
        utils.xys2cart(np.zeros(3), Cell(np.ones(4)))


def test_mic_dist_accepts_both_a_raw_array_and_a_cell():
    a, b = np.zeros(3), np.array([9.5, 0.0, 0.0])
    lattice = np.eye(3) * 10
    assert utils.mic_dist(a, b, cell=lattice) == pytest.approx(0.5)
    assert utils.mic_dist(a, b, cell=Cell(lattice)) == pytest.approx(0.5)


# ── Atoms.info and metadata propagation ───────────────────────────────────────

def test_info_defaults_to_an_empty_dict():
    atoms = Atoms(symbs=['Ar'], pos=[[0.0, 0.0, 0.0]])
    assert atoms.info == {}


def test_info_is_settable_and_copied():
    source = {'step': 7}
    atoms = Atoms(symbs=['Ar'], pos=[[0.0, 0.0, 0.0]], info=source)
    assert atoms.info == {'step': 7}
    source['step'] = 8
    assert atoms.info['step'] == 7, 'info must not alias the caller dict'
    atoms.info = {'step': 9}
    assert atoms.info == {'step': 9}


@pytest.fixture
def decorated():
    return Atoms(
        symbs=['O', 'H', 'H'],
        pos=np.arange(9.0).reshape(3, 3),
        cell=np.eye(3) * 10,
        pbc=(1, 1, 0),
        forces=np.ones((3, 3)),
        velocities=np.full((3, 3), 0.5),
        energy=-1.5,
        timestamp=7.0,
        info={'step': 3},
    )


def test_selection_by_symbol_keeps_metadata(decorated):
    subset = decorated['H']
    assert len(subset) == 2
    assert subset.energy == -1.5
    assert subset.timestamp == 7.0
    assert subset.info == {'step': 3}
    assert subset.pbc == (True, True, False)
    assert subset.forces.shape == (2, 3)
    assert subset.velocities.shape == (2, 3)


def test_slicing_keeps_metadata(decorated):
    subset = decorated[0:2]
    assert subset.energy == -1.5
    assert subset.timestamp == 7.0
    assert subset.info == {'step': 3}


def test_index_list_selection_keeps_metadata(decorated):
    subset = decorated[[0, 2]]
    assert subset.info == {'step': 3}
    assert np.allclose(subset.pos, decorated.pos[[0, 2]])


def test_basis_conversion_keeps_metadata(decorated):
    for converted in (decorated.to_crys(), decorated.to_crys().to_cart()):
        assert converted.energy == -1.5
        assert converted.timestamp == 7.0
        assert converted.info == {'step': 3}


def test_basis_round_trip_preserves_positions(decorated):
    assert np.allclose(decorated.to_crys().to_cart().pos, decorated.pos)


def test_single_atom_indexing_still_returns_an_atom(decorated):
    atom = decorated[0]
    assert isinstance(atom, Atom)
    assert atom.symb == 'O'
    assert np.allclose(atom.pos, decorated.pos[0])


def test_centre_of_mass_uses_the_shared_mass_table(decorated):
    masses = np.array([data.elements[s] for s in decorated.symbs])
    expected = masses @ decorated.pos / masses.sum()
    assert np.allclose(decorated.calc_com(), expected)


def test_wrap_pos_brings_atoms_into_the_cell():
    atoms = Atoms(symbs=['Ar', 'Ar'], pos=[[12.0, -3.0, 0.5], [1.0, 1.0, 1.0]],
                  cell=np.eye(3) * 10)
    atoms.wrap_pos()
    assert np.allclose(atoms.pos, [[2.0, 7.0, 0.5], [1.0, 1.0, 1.0]])


# ── Mass lookups and their error reporting ────────────────────────────────────

def test_masses_of_returns_masses_in_order():
    assert data.masses_of(['O', 'H', 'H']) == [
        data.elements['O'], data.elements['H'], data.elements['H']]


def test_masses_of_names_the_offending_labels():
    with pytest.raises(KeyError, match='Qq'):
        data.masses_of(['O', 'Qq'])


def test_masses_of_explains_how_to_fix_an_unmapped_lammps_type():
    """`X9` is what the LAMMPS reader emits for an atom type it cannot map."""
    with pytest.raises(KeyError, match='symbol_of_type'):
        data.masses_of(['X9'])
    with pytest.raises(KeyError, match=r"symbol_of_type=\{9: 'Xx'\}"):
        data.masses_of(['X9'])


def test_calc_com_reports_unmapped_symbols_rather_than_a_bare_keyerror():
    atoms = Atoms(symbs=['X9'], pos=[[0.0, 0.0, 0.0]], cell=np.eye(3) * 5)
    with pytest.raises(KeyError, match='placeholders'):
        atoms.calc_com()
