"""Extended XYZ: the three comment dialects, round-trips and index semantics."""

import numpy as np
import pytest

import fishmol.io as fio
from fishmol.io.extxyz import parse_comment, parse_properties
from conftest import CAGE1_CELL, XYZ_CP2K, XYZ_LEGACY, repo


# ── Comment-line dialects ─────────────────────────────────────────────────────

def test_legacy_fishmol_comment_is_parsed():
    """Regression: fishmol could not read back the cell it wrote itself.

    The old key=value-only parser reduced this line to {'properties': 'frame:'},
    silently dropping the cell, the frame number and the time.
    """
    line = (' Properties = frame: 3, t: 15 fs, '
            'Cell: [[21.2944, 0.0, 0.0], [-4.6030371123, 20.7909480472, 0.0], '
            '[-0.9719093466, -1.2106211379, 15.1054299403]]')
    meta = parse_comment(line)
    assert meta['frame'] == 3
    assert meta['time'] == 15.0
    assert np.allclose(meta['cell'], CAGE1_CELL)


def test_cp2k_comment_is_parsed():
    meta = parse_comment(' i =        2, time =        1.000, '
                         'E =       -17.1587557781')
    assert meta['frame'] == 2
    assert meta['time'] == 1.0
    assert meta['energy'] == pytest.approx(-17.1587557781)


def test_ase_comment_is_parsed():
    meta = parse_comment('Lattice="5 0 0 0 6 0 0 0 7" '
                         'Properties=species:S:1:pos:R:3 energy=-1.25 '
                         'pbc="T T F"')
    assert np.allclose(meta['cell'], np.diag([5.0, 6.0, 7.0]))
    assert meta['energy'] == pytest.approx(-1.25)
    assert meta['pbc'] == (True, True, False)
    assert meta['properties'] == 'species:S:1:pos:R:3'


def test_lattice_is_row_major():
    """Pins the orientation of ``Lattice=``: nine numbers are a1, a2, a3 as rows.

    ASE stores them column-major and transposes on read, which cancels out to
    the same thing; this test exists so that equivalence cannot silently flip.
    """
    meta = parse_comment('Lattice="1 2 3 4 5 6 7 8 9"')
    assert meta['cell'].tolist() == [[1, 2, 3], [4, 5, 6], [7, 8, 9]]


def test_three_number_lattice_is_treated_as_orthogonal():
    meta = parse_comment('cell="10 11 12"')
    assert np.allclose(meta['cell'], np.diag([10.0, 11.0, 12.0]))


@pytest.mark.parametrize('spec, pos, forces, vels', [
    ('species:S:1:pos:R:3', slice(1, 4), None, None),
    ('species:S:1:pos:R:3:forces:R:3', slice(1, 4), slice(4, 7), None),
    ('species:S:1:pos:R:3:velocities:R:3', slice(1, 4), None, slice(4, 7)),
    ('species:S:1:pos:R:3:forces:R:3:velocities:R:3',
     slice(1, 4), slice(4, 7), slice(7, 10)),
    (None, slice(1, 4), None, None),
    ('frame:', slice(1, 4), None, None),       # the legacy leftover
])
def test_parse_properties(spec, pos, forces, vels):
    cols = parse_properties(spec)
    assert cols['species'] == 0
    assert cols['pos'] == pos
    assert cols['forces'] == forces
    assert cols['velocities'] == vels


def test_parse_properties_handles_extra_leading_columns():
    cols = parse_properties('species:S:1:id:I:1:pos:R:3:forces:R:3')
    assert cols['pos'] == slice(2, 5)
    assert cols['forces'] == slice(5, 8)


# ── Reading the committed fixtures ────────────────────────────────────────────

def test_legacy_fixture_now_yields_its_cell_and_times():
    frames = fio.read(XYZ_LEGACY)
    assert len(frames) == 10
    assert len(frames[0]) == 516
    for i, frame in enumerate(frames):
        assert frame.has_cell, 'the legacy cell used to be silently dropped'
        assert np.allclose(frame.cell.lattice, CAGE1_CELL)
        assert frame.timestamp == pytest.approx(5.0 * i)
        assert frame.info['frame'] == i
    assert frames[0].symbs[0] == 'F'
    assert np.allclose(frames[0].pos[0],
                       [12.570631764767498, 17.120267918157882, 5.534358598745988])


def test_cp2k_dialect_fixture_reads_with_a_fallback_cell():
    cell = np.diag([21.2944, 20.79, 15.1])
    frames = fio.read(XYZ_CP2K, '::25', cell=cell)
    assert len(frames) == 5
    assert np.allclose(frames[0].cell.lattice, cell)
    assert frames[0].energy == pytest.approx(-2597.9532179882)
    assert frames[0].timestamp == 0.0
    assert frames[1].timestamp == pytest.approx(125.0)


def test_missing_cell_without_fallback_gives_a_cell_less_frame():
    frame = fio.read(XYZ_CP2K, 0)
    assert not frame.has_cell
    assert frame.pbc == (False, False, False)


def test_truncated_frame_is_reported():
    import tempfile, os
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, 'short.xyz')
        with open(path, 'w') as fh:
            fh.write('3\ncomment\nO 0 0 0\nH 0 0 1\n')
        with pytest.raises(ValueError, match='truncated'):
            fio.read(path)


def test_non_xyz_content_is_reported_clearly():
    import tempfile, os
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, 'bogus.xyz')
        with open(path, 'w') as fh:
            fh.write('this is not an atom count\n')
        with pytest.raises(ValueError, match='atom count'):
            fio.read(path)


# ── Writing ───────────────────────────────────────────────────────────────────

def test_round_trip_preserves_positions_cell_and_time(tmp_path):
    source = fio.read(XYZ_LEGACY)
    path = tmp_path / 'rt.extxyz'
    fio.write(str(path), source, timestep=5)
    back = fio.read(str(path))
    assert len(back) == len(source)
    for before, after in zip(source, back):
        assert np.allclose(before.pos, after.pos, atol=1e-8)
        assert np.allclose(before.cell.lattice, after.cell.lattice, atol=1e-8)
        assert after.timestamp == pytest.approx(before.timestamp)
        assert list(after.symbs) == list(before.symbs)


def test_round_trip_preserves_forces_velocities_and_energy(tmp_path, water_frames):
    path = tmp_path / 'full.extxyz'
    fio.write(str(path), water_frames)
    back = fio.read(str(path))
    for before, after in zip(water_frames, back):
        assert np.allclose(after.forces, before.forces, atol=1e-8)
        assert np.allclose(after.velocities, before.velocities, atol=1e-8)
        assert after.energy == pytest.approx(before.energy)
        assert after.pbc == before.pbc


def test_variable_cell_round_trips_per_frame(tmp_path, water_frames):
    """NPT: every frame must carry its own Lattice=."""
    path = tmp_path / 'npt.extxyz'
    fio.write(str(path), water_frames)
    back = fio.read(str(path))
    diagonals = [np.diag(f.cell.lattice).tolist() for f in back]
    assert diagonals == [[10.0, 11.0, 12.0], [10.0, 11.0, 13.0],
                         [10.0, 11.0, 14.0]]


def test_written_comment_uses_the_ase_dialect(tmp_path, water_frames):
    path = tmp_path / 'one.extxyz'
    fio.write(str(path), water_frames[:1])
    comment = path.read_text().splitlines()[1]
    assert comment.startswith('Lattice="')
    assert 'Properties=species:S:1:pos:R:3:forces:R:3:velocities:R:3' in comment
    assert 'pbc="T T T"' in comment


def test_unit_overrides_apply_to_energy_forces_velocities(tmp_path, water_frames):
    from fishmol.io import units
    path = tmp_path / 'au.extxyz'
    fio.write(str(path), water_frames[:1])
    plain = fio.read(str(path), 0)
    converted = fio.read(str(path), 0, energy_unit='Hartree',
                         force_unit='Hartree/Bohr', velocity_unit='Bohr/au')
    assert converted.energy == pytest.approx(plain.energy * units.HARTREE)
    assert np.allclose(converted.forces, plain.forces * units.HARTREE_BOHR)
    assert np.allclose(converted.velocities,
                       plain.velocities * units.AU_VEL_A_FS)
