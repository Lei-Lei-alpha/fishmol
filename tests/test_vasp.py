"""VASP XDATCAR, OUTCAR, vasprun.xml and POSCAR.

Where ASE is installed its own parsers are used as the reference, since they
are the de-facto standard for these formats.
"""

import os

import numpy as np
import pytest

import fishmol.io as fio
from fishmol.io.vasp import parse_scaling_factor
from conftest import data


XDATCAR_NVT = data('vasp', 'XDATCAR_nvt')
XDATCAR_NPT = data('vasp', 'XDATCAR_npt')
XDATCAR_CART = data('vasp', 'XDATCAR_cartesian')


# ── XDATCAR ───────────────────────────────────────────────────────────────────

def test_nvt_xdatcar_header_appears_once_and_cell_is_constant():
    frames = fio.read(XDATCAR_NVT)
    assert len(frames) == 3
    assert all(len(f) == 5 for f in frames)
    assert list(map(str, frames[0].symbs)) == ['Sn', 'Sn', 'S', 'S', 'S']
    for frame in frames:
        assert np.allclose(np.diag(frame.cell.lattice), [6.0, 6.5, 7.0])
    assert [f.info['configuration'] for f in frames] == [1, 2, 3]


def test_xdatcar_positions_are_cartesian_by_default():
    """XDATCAR stores fractional coordinates, but most of fishmol reads
    ``Atoms.pos`` directly, so readers hand back Cartesian unless asked."""
    frames = fio.read(XDATCAR_NVT)
    assert frames[0].basis == 'Cartesian'
    assert np.allclose(frames[1].pos[0], [0.06, 0.0, 0.0])


def test_xdatcar_fractional_can_be_requested():
    frames = fio.read(XDATCAR_NVT, basis='crystal')
    assert frames[0].basis == 'Crystal'
    assert np.allclose(frames[1].pos[0], [0.01, 0.0, 0.0])
    assert np.allclose(frames[1].to_cart().pos[0], [0.06, 0.0, 0.0])


def test_npt_xdatcar_cell_varies_per_frame():
    """VASP re-emits the whole header per frame when the cell is free."""
    frames = fio.read(XDATCAR_NPT)
    assert len(frames) == 3
    diagonals = np.array([np.diag(f.cell.lattice) for f in frames])
    assert np.allclose(diagonals[0], [6.0, 6.5, 7.0])
    assert np.allclose(diagonals[1], [6.06, 6.565, 7.07])
    assert np.allclose(diagonals[2], [6.12, 6.63, 7.14])


def test_cartesian_configuration_is_not_silently_truncated():
    """ASE's reader stops after one frame on this file; fishmol must not."""
    frames = fio.read(XDATCAR_CART)
    assert len(frames) == 2
    assert frames[0].basis == 'Cartesian'
    # Scaling factor is 2, so cartesian coordinates scale with it.
    assert np.allclose(np.diag(frames[0].cell.lattice), [6.0, 6.5, 7.0])
    assert np.allclose(frames[1].pos[0], [0.2, 0.0, 0.0])


def test_xdatcar_timestep_sets_timestamps():
    frames = fio.read(XDATCAR_NVT, timestep=2.5)
    assert [f.timestamp for f in frames] == [0.0, 2.5, 5.0]


def test_xdatcar_without_timestep_has_no_timestamp():
    assert fio.read(XDATCAR_NVT, 0).timestamp is None


@pytest.mark.parametrize('index', [0, -1, '::2', slice(1, 3)])
def test_xdatcar_index_selection(index):
    everything = fio.read(XDATCAR_NPT)
    got = fio.read(XDATCAR_NPT, index)
    got = got if isinstance(got, list) else [got]
    expected = (everything[index] if isinstance(index, slice)
                else ([everything[index]] if isinstance(index, int)
                      else everything[::2]))
    assert len(got) == len(expected)
    for a, b in zip(got, expected):
        assert np.allclose(a.pos, b.pos)


def test_xdatcar_without_species_names_is_refused(tmp_path):
    """Guessing here would silently mislabel every atom."""
    path = tmp_path / 'XDATCAR'
    path.write_text(
        'no symbols\n   1\n 5 0 0\n 0 5 0\n 0 0 5\n'
        '   1\nDirect configuration=     1\n  0.0 0.0 0.0\n'
    )
    with pytest.raises(ValueError, match='species'):
        fio.read(str(path))


@pytest.mark.parametrize('line, expected', [
    ('   1.0', [1.0]),
    (' 1.0  ! a comment', [1.0]),
    ('2.0 3.0 4.0', [2.0, 3.0, 4.0]),
])
def test_parse_scaling_factor(line, expected):
    assert parse_scaling_factor(line).tolist() == expected


def test_negative_scaling_factor_is_a_target_volume(tmp_path):
    path = tmp_path / 'XDATCAR'
    path.write_text(
        'Ar\n  -8.0\n 1 0 0\n 0 1 0\n 0 0 1\n   Ar\n    1\n'
        'Direct configuration=     1\n  0.0 0.0 0.0\n'
    )
    frame = fio.read(str(path), 0)
    assert np.allclose(np.diag(frame.cell.lattice), [2.0, 2.0, 2.0])
    assert abs(np.linalg.det(frame.cell.lattice)) == pytest.approx(8.0)


def test_three_component_scaling_factor(tmp_path):
    path = tmp_path / 'XDATCAR'
    path.write_text(
        'Ar\n  2.0 3.0 4.0\n 1 0 0\n 0 1 0\n 0 0 1\n   Ar\n    1\n'
        'Direct configuration=     1\n  0.0 0.0 0.0\n'
    )
    frame = fio.read(str(path), 0)
    assert np.allclose(np.diag(frame.cell.lattice), [2.0, 3.0, 4.0])


def test_xdatcar_round_trip(tmp_path):
    source = fio.read(XDATCAR_NPT)
    path = tmp_path / 'XDATCAR'
    fio.write(str(path), source)
    back = fio.read(str(path))
    assert len(back) == len(source)
    for before, after in zip(source, back):
        assert np.allclose(after.cell.lattice, before.cell.lattice)
        assert np.allclose(after.to_cart().pos, before.to_cart().pos, atol=1e-7)
        assert list(map(str, after.symbs)) == list(map(str, before.symbs))


def test_xdatcar_refuses_changing_composition(tmp_path, water_frames):
    from fishmol.atoms import Atoms
    other = Atoms(symbs=['O', 'O'], pos=np.zeros((2, 3)), cell=np.eye(3) * 10)
    with pytest.raises(ValueError, match='composition'):
        fio.write(str(tmp_path / 'XDATCAR'), [water_frames[0], other])


# ── OUTCAR ────────────────────────────────────────────────────────────────────

def test_outcar_matches_ase(ase_vasp_dir):
    from ase.io import read as ase_read
    path = os.path.join(ase_vasp_dir, 'OUTCAR_example_1')

    mine = fio.read(path)
    theirs = ase_read(path, ':')
    assert len(mine) == len(theirs) == 1

    frame, ref = mine[0], theirs[0]
    assert list(map(str, frame.symbs)) == ref.get_chemical_symbols()
    assert np.allclose(frame.cell.lattice, ref.cell[:])
    assert np.allclose(frame.pos, ref.positions)
    assert np.allclose(frame.forces, ref.get_forces())
    assert frame.energy == pytest.approx(ref.get_potential_energy())
    assert frame.info['free_energy'] == pytest.approx(
        ref.get_potential_energy(force_consistent=True))
    assert np.allclose(frame.info['stress'], ref.get_stress())


def test_outcar_reports_the_expected_values(ase_vasp_dir):
    """Hard-coded so the test still means something without ASE installed."""
    frame = fio.read(os.path.join(ase_vasp_dir, 'OUTCAR_example_1'), 0)
    assert len(frame) == 18
    assert set(map(str, frame.symbs)) == {'Ni'}
    assert frame.info['free_energy'] == pytest.approx(-68.22868532)
    assert frame.energy == pytest.approx(-68.23102426)
    assert np.allclose(np.diag(frame.cell.lattice), 17.93435)
    assert frame.info['efermi'] == pytest.approx(-3.7404)


def test_outcar_without_iterations_is_reported(tmp_path):
    path = tmp_path / 'OUTCAR'
    path.write_text('vasp.6.1.0\n POTCAR:    PAW_PBE Ni 02Aug2007\n')
    with pytest.raises(ValueError, match="no 'Iteration' line"):
        fio.read(str(path))


def test_outcar_without_species_is_reported(tmp_path):
    path = tmp_path / 'OUTCAR'
    path.write_text('vasp\n ions per type =    4\n Iteration 1( 1)\n')
    with pytest.raises(ValueError, match='POTCAR'):
        fio.read(str(path))


def test_glued_fortran_numbers_are_repaired():
    from fishmol.io.vasp import _unglue
    assert _unglue('Local  -25509.33748-27562.06670').split() == [
        'Local', '-25509.33748', '-27562.06670']
    assert _unglue('1.0 2.0') == '1.0 2.0'
    assert _unglue('1.0e-5 2.0') == '1.0e-5 2.0'


# ── vasprun.xml ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize('name', ['vasprun_dfpt.xml', 'vasprun_pstress.xml'])
def test_vasprun_matches_ase(ase_vasp_dir, name):
    from ase.io import read as ase_read
    path = os.path.join(ase_vasp_dir, name)

    mine = fio.read(path, format='vasp-xml')
    theirs = ase_read(path, ':')
    assert len(mine) == len(theirs)

    for frame, ref in zip(mine, theirs):
        assert list(map(str, frame.symbs)) == ref.get_chemical_symbols()
        assert np.allclose(frame.cell.lattice, ref.cell[:])
        assert np.allclose(frame.to_cart().pos, ref.positions, atol=1e-10)
        assert np.allclose(frame.forces, ref.get_forces())
        assert frame.energy == pytest.approx(ref.get_potential_energy())
        assert frame.info['free_energy'] == pytest.approx(
            ref.get_potential_energy(force_consistent=True))
        assert np.allclose(frame.info['stress'], ref.get_stress())


def test_vasprun_pstress_pv_term_is_removed(ase_vasp_dir):
    """vasprun's e_fr_energy is an enthalpy; the PSTRESS PV term must come off."""
    frame = fio.read(os.path.join(ase_vasp_dir, 'vasprun_pstress.xml'), 0,
                     format='vasp-xml')
    assert frame.info['free_energy'] == pytest.approx(-20.246959373169393)
    assert frame.energy == pytest.approx(-20.247200953169394)


def test_vasprun_positions_are_cartesian_by_default(ase_vasp_dir):
    frame = fio.read(os.path.join(ase_vasp_dir, 'vasprun_dfpt.xml'), 0,
                     format='vasp-xml')
    assert frame.basis == 'Cartesian'
    fractional = fio.read(os.path.join(ase_vasp_dir, 'vasprun_dfpt.xml'), 0,
                          format='vasp-xml', basis='crystal')
    assert fractional.basis == 'Crystal'
    assert (fractional.pos <= 1.0).all()
    assert np.allclose(fractional.to_cart().pos, frame.pos)


def test_vasprun_without_atominfo_is_reported(tmp_path):
    path = tmp_path / 'vasprun.xml'
    path.write_text('<modeling><calculation/></modeling>')
    with pytest.raises(ValueError, match='atominfo'):
        fio.read(str(path), format='vasp-xml')


def test_truncated_vasprun_still_yields_completed_steps(ase_vasp_dir, tmp_path):
    source = open(os.path.join(ase_vasp_dir, 'vasprun_dfpt.xml'), 'rb').read()
    cut = source.rfind(b'</calculation>') + len(b'</calculation>')
    path = tmp_path / 'vasprun.xml'
    # Chop off the closing </modeling> and append a half-written step.
    path.write_bytes(source[:cut] + b'\n <calculation>\n  <structure>')
    frames = fio.read(str(path), format='vasp-xml')
    assert len(frames) >= 1


# ── POSCAR / CONTCAR ──────────────────────────────────────────────────────────

def test_poscar_index_out_of_range_raises(ase_vasp_dir):
    """A single-structure format must not quietly ignore the index."""
    path = os.path.join(ase_vasp_dir, 'POSCAR_example_1')
    assert len(fio.read(path, 0, format='vasp-poscar')) == 18
    assert len(fio.read(path, -1, format='vasp-poscar')) == 18
    with pytest.raises(IndexError, match='out of range'):
        fio.read(path, 7, format='vasp-poscar')


@pytest.mark.parametrize('comment, expected', [
    ('Fe2O3', ['Fe', 'O']),
    ('Fe2O3 bulk', ['Fe', 'O']),            # a trailing word must not discard
    ('relaxed Fe2O3', ['Fe', 'O']),         # ...nor a leading one
    ('Pd C O', ['Pd', 'C']),
    ('nothing useful here', None),
])
def test_symbols_from_vasp4_comment(comment, expected):
    from fishmol.io.vasp import _symbols_from_comment
    assert _symbols_from_comment(comment, 2) == expected


def test_poscar_symbols_recovered_from_a_renamed_outcar(ase_vasp_dir):
    """This fixture has its species line deliberately removed."""
    frame = fio.read(os.path.join(ase_vasp_dir, 'POSCAR_example_1'), 0,
                     format='vasp-poscar')
    assert len(frame) == 18
    assert set(map(str, frame.symbs)) == {'Ni'}
    assert frame.basis == 'Cartesian'
    assert np.allclose(frame.pos[1], [16.82152, 15.71963, 17.66895])


def test_poscar_selective_dynamics_marks_frozen_coordinates(tmp_path):
    path = tmp_path / 'POSCAR'
    path.write_text(
        'Si\n 1.0\n 5 0 0\n 0 5 0\n 0 0 5\n  Si\n   2\n'
        'Selective dynamics\nDirect\n'
        ' 0.0 0.0 0.0 F F F\n 0.5 0.5 0.5 T T F\n'
    )
    frame = fio.read(str(path), 0)
    mask = frame.info['selective_dynamics']
    assert mask.shape == (2, 3)
    assert mask[0].tolist() == [True, True, True]      # fully frozen
    assert mask[1].tolist() == [False, False, True]    # z frozen only


def test_poscar_vasp4_symbols_from_the_comment_line(tmp_path):
    path = tmp_path / 'POSCAR'
    path.write_text(
        'Pd C O\n 1.0\n 5 0 0\n 0 5 0\n 0 0 5\n'
        '   1 1 1\nDirect\n 0 0 0\n 0.3 0 0\n 0.6 0 0\n'
    )
    frame = fio.read(str(path), 0)
    assert list(map(str, frame.symbs)) == ['Pd', 'C', 'O']


def test_poscar_velocities_are_already_in_angstrom_per_fs(tmp_path):
    path = tmp_path / 'POSCAR'
    path.write_text(
        'Ar\n 1.0\n 5 0 0\n 0 5 0\n 0 0 5\n  Ar\n   2\nDirect\n'
        ' 0.0 0.0 0.0\n 0.5 0.5 0.5\n'
        '\n 0.1 0.0 0.0\n 0.0 0.2 0.0\n'
    )
    frame = fio.read(str(path), 0)
    assert np.allclose(frame.velocities, [[0.1, 0, 0], [0, 0.2, 0]])


def test_unresolvable_poscar_species_is_reported(tmp_path):
    path = tmp_path / 'POSCAR'
    path.write_text('nothing useful\n 1.0\n 5 0 0\n 0 5 0\n 0 0 5\n'
                    '   1\nDirect\n 0 0 0\n')
    with pytest.raises(ValueError, match='chemical species'):
        fio.read(str(path), 0)


def test_poscar_round_trip_groups_species(tmp_path):
    from fishmol.atoms import Atoms
    frame = Atoms(symbs=['O', 'H', 'O', 'H'],
                  pos=[[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
                  cell=np.eye(3) * 10)
    path = tmp_path / 'POSCAR'
    fio.write(str(path), frame)
    back = fio.read(str(path), 0)
    # Species are grouped, so order changes but composition must not.
    assert list(map(str, back.symbs)) == ['O', 'O', 'H', 'H']
    assert np.allclose(sorted(back.to_cart().pos.sum(axis=1)),
                       sorted(frame.to_cart().pos.sum(axis=1)))


def test_poscar_is_readable_by_ase(tmp_path, water_frames):
    ase_io = pytest.importorskip('ase.io')
    path = tmp_path / 'POSCAR'
    fio.write(str(path), water_frames[0])
    ref = ase_io.read(str(path))
    assert sorted(ref.get_chemical_symbols()) == ['H', 'H', 'O']
    assert np.allclose(ref.cell[:], water_frames[0].cell.lattice)


def test_xdatcar_is_readable_by_ase(tmp_path):
    ase_io = pytest.importorskip('ase.io')
    source = fio.read(XDATCAR_NPT)
    path = tmp_path / 'XDATCAR'
    fio.write(str(path), source)
    refs = ase_io.read(str(path), ':')
    assert len(refs) == len(source)
    for ref, frame in zip(refs, source):
        assert np.allclose(ref.cell[:], frame.cell.lattice)
        assert np.allclose(ref.positions, frame.to_cart().pos, atol=1e-7)
