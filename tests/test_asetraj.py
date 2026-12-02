"""ASE ``.traj`` support, implemented without importing ASE.

Round-trips are checked in both directions against a real ASE installation
where one is available; the pure-fishmol behaviour is checked regardless.
"""

import os
import struct

import numpy as np
import pytest

import fishmol.io as fio
from fishmol.io.asetraj import (
    ASE_VELOCITY_TO_A_PER_FS,
    InvalidTrajectoryError,
    UlmReader,
    nframes_ase_traj,
)


@pytest.fixture
def ase_images():
    """Four ASE frames with cell, pbc, momenta, energy, forces and stress."""
    ase = pytest.importorskip('ase')
    from ase import Atoms as AseAtoms
    from ase.calculators.singlepoint import SinglePointCalculator

    rng = np.random.default_rng(7)
    images = []
    for i in range(4):
        atoms = AseAtoms(
            'H2O',
            positions=[[0, 0, 0.1 * i], [0, 0.76, -0.48], [0, -0.76, -0.48]],
            cell=np.diag([10.0, 11.0, 12.0 + i]),
            pbc=True,
        )
        atoms.set_momenta(rng.normal(size=(3, 3)))
        atoms.calc = SinglePointCalculator(
            atoms, energy=-14.0 - i, forces=rng.normal(size=(3, 3)),
            stress=np.arange(6.0) / 10.0,
        )
        atoms.info['step'] = i
        images.append(atoms)
    return images


@pytest.fixture
def ase_traj(tmp_path, ase_images):
    import ase.io
    path = tmp_path / 'md.traj'
    ase.io.write(str(path), ase_images)
    return str(path)


# ── Reading what ASE wrote ────────────────────────────────────────────────────

def test_reads_an_ase_written_trajectory(ase_traj, ase_images):
    frames = fio.read(ase_traj)
    assert len(frames) == len(ase_images)
    for frame, ref in zip(frames, ase_images):
        assert list(map(str, frame.symbs)) == ref.get_chemical_symbols()
        assert np.allclose(frame.pos, ref.positions)
        assert np.allclose(frame.cell.lattice, ref.cell[:])
        assert frame.pbc == tuple(bool(p) for p in ref.pbc)
        assert np.allclose(frame.forces, ref.get_forces())
        assert frame.energy == pytest.approx(ref.get_potential_energy())
        assert np.allclose(frame.info['stress'], ref.get_stress())
        assert frame.info['step'] == ref.info['step']


def test_velocities_derive_from_momenta(ase_traj, ase_images):
    """Momenta are mass x velocity; the mass table sets the last few digits."""
    import ase.units
    frame = fio.read(ase_traj, 0)
    ref = ase_images[0]
    expected = ref.get_velocities() * ase.units.fs
    # fishmol's masses differ from ASE's IUPAC-2016 values in the 5th digit.
    assert np.allclose(frame.velocities, expected, rtol=2e-4)
    assert 'masses' in frame.info


def test_frame_count_read_straight_from_the_header(ase_traj):
    assert nframes_ase_traj(ase_traj) == 4


@pytest.mark.parametrize('index', [0, -1, 2, '::2', slice(1, 3), slice(-2, None)])
def test_index_selection(ase_traj, index):
    everything = fio.read(ase_traj)
    got = fio.read(ase_traj, index)
    got = got if isinstance(got, list) else [got]
    expected = (everything[index] if isinstance(index, slice)
                else ([everything[index]] if isinstance(index, int)
                      else everything[::2]))
    assert len(got) == len(expected)
    for a, b in zip(got, expected):
        assert np.allclose(a.pos, b.pos)
        assert a.energy == pytest.approx(b.energy)


def test_sticky_header_is_inherited_by_later_frames(ase_traj):
    """numbers/pbc live only in item 0 unless the composition changes."""
    with open(ase_traj, 'rb') as fd:
        reader = UlmReader(fd)
        assert 'numbers.' in reader.item(0)
        assert 'numbers.' not in reader.item(1)
    # ...yet every frame must still come out with the right species.
    for frame in fio.read(ase_traj):
        assert list(map(str, frame.symbs)) == ['H', 'H', 'O']


def test_changing_composition_mid_trajectory(tmp_path):
    """A re-emitted header must override, not be ignored."""
    ase_io = pytest.importorskip('ase.io')
    from ase import Atoms as AseAtoms
    path = tmp_path / 'grow.traj'
    ase_io.write(str(path), [
        AseAtoms('H2', positions=np.zeros((2, 3)), cell=np.eye(3) * 5, pbc=True),
        AseAtoms('H2O', positions=np.zeros((3, 3)), cell=np.eye(3) * 5, pbc=True),
    ])
    frames = fio.read(str(path))
    assert [len(f) for f in frames] == [2, 3]
    assert list(map(str, frames[1].symbs)) == ['H', 'H', 'O']


def test_frame_without_a_cell(tmp_path):
    ase_io = pytest.importorskip('ase.io')
    from ase import Atoms as AseAtoms
    path = tmp_path / 'mol.traj'
    ase_io.write(str(path), AseAtoms('CO', positions=[[0, 0, 0], [0, 0, 1.1]]))
    frame = fio.read(str(path), 0)
    assert not frame.has_cell
    assert frame.pbc == (False, False, False)
    assert frame.energy is None


def test_timestep_sets_timestamps(ase_traj):
    frames = fio.read(ase_traj, timestep=2.0)
    assert [f.timestamp for f in frames] == [0.0, 2.0, 4.0, 6.0]


# ── Error reporting ───────────────────────────────────────────────────────────

def test_non_ulm_file_is_rejected(tmp_path):
    path = tmp_path / 'bogus.traj'
    path.write_bytes(b'definitely not an ULM file' + b'\x00' * 64)
    with pytest.raises(InvalidTrajectoryError, match='Not an ULM'):
        fio.read(str(path))


def test_ulm_file_with_the_wrong_tag_is_rejected(tmp_path):
    path = tmp_path / 'other.traj'
    path.write_bytes(b'- of Ulm' + b'%-16s' % b'GPAW'
                     + struct.pack('<3q', 3, 0, 48) + b'\x00' * 8)
    with pytest.raises(InvalidTrajectoryError, match='not an ASE trajectory'):
        fio.read(str(path))


def test_truncated_header_is_reported(tmp_path):
    path = tmp_path / 'short.traj'
    path.write_bytes(b'- of Ulm' + b'%-16s' % b'ASE-Trajectory' + b'\x00' * 4)
    with pytest.raises(InvalidTrajectoryError, match='Truncated ULM header'):
        fio.read(str(path))


def test_empty_trajectory_yields_no_frames(tmp_path):
    path = tmp_path / 'empty.traj'
    path.write_bytes(b'- of Ulm' + b'%-16s' % b'ASE-Trajectory'
                     + struct.pack('<3q', 3, 0, 48))
    assert fio.read(str(path)) == []


def test_offsets_table_is_read_from_pos0_not_byte_48(ase_traj):
    """pos0 migrates as a file grows; byte 48 can hold a stale -1."""
    with open(ase_traj, 'rb') as fd:
        reader = UlmReader(fd)
        fd.seek(40)
        (pos0,) = struct.unpack('<q', fd.read(8))
        assert reader.pos0 == pos0
        assert len(reader.offsets) == reader.nitems
        assert all(o > 0 for o in reader.offsets)


# ── Writing ───────────────────────────────────────────────────────────────────

def test_ase_can_read_what_fishmol_writes(tmp_path, ase_traj):
    import ase.io
    import ase.units

    source = fio.read(ase_traj)
    out = tmp_path / 'mine.traj'
    fio.write(str(out), source)

    back = ase.io.read(str(out), ':')
    assert len(back) == len(source)
    for ref, got in zip(source, back):
        assert got.get_chemical_symbols() == list(map(str, ref.symbs))
        assert np.allclose(got.positions, ref.pos)
        assert np.allclose(got.cell[:], ref.cell.lattice)
        assert tuple(bool(p) for p in got.pbc) == ref.pbc
        assert got.get_potential_energy() == pytest.approx(ref.energy)
        assert np.allclose(got.get_forces(), ref.forces)
        assert np.allclose(got.get_stress(), ref.info['stress'])
        # ASE recomputes velocities from momenta with its own mass table,
        # which differs from fishmol's in the 5th digit; momenta themselves
        # round-trip exactly (see test_momenta_round_trip_exactly).
        assert np.allclose(got.get_velocities() * ase.units.fs, ref.velocities,
                           rtol=2e-4)
        assert got.info['step'] == ref.info['step']


def test_momenta_round_trip_exactly(tmp_path):
    """Velocities depend on the mass table, but momenta must be lossless."""
    ase_io = pytest.importorskip('ase.io')
    from ase import Atoms as AseAtoms

    momenta = np.random.default_rng(3).normal(size=(3, 3))
    atoms = AseAtoms('H2O', positions=np.zeros((3, 3)), cell=np.eye(3) * 10,
                     pbc=True)
    atoms.set_momenta(momenta)
    first = tmp_path / 'a.traj'
    ase_io.write(str(first), [atoms])

    frame = fio.read(str(first), 0)
    second = tmp_path / 'b.traj'
    fio.write(str(second), [frame])

    assert np.allclose(ase_io.read(str(second)).get_momenta(), momenta,
                       atol=1e-12)


def test_fishmol_self_round_trip(tmp_path, water_frames):
    path = tmp_path / 'rt.traj'
    fio.write(str(path), water_frames)
    back = fio.read(str(path))
    assert len(back) == len(water_frames)
    for before, after in zip(water_frames, back):
        assert list(map(str, after.symbs)) == list(map(str, before.symbs))
        assert np.allclose(after.pos, before.pos)
        assert np.allclose(after.cell.lattice, before.cell.lattice)
        assert np.allclose(after.forces, before.forces)
        assert np.allclose(after.velocities, before.velocities, rtol=1e-12)
        assert after.energy == pytest.approx(before.energy)
        assert after.timestamp == pytest.approx(before.timestamp)
        assert after.info['step'] == before.info['step']


def test_writing_a_non_element_symbol_is_refused(tmp_path):
    from fishmol.atoms import Atoms
    frame = Atoms(symbs=['X9'], pos=[[0.0, 0.0, 0.0]], cell=np.eye(3) * 5)
    with pytest.raises(ValueError, match='not a chemical element'):
        fio.write(str(tmp_path / 'bad.traj'), [frame])


def test_writing_no_frames_is_refused(tmp_path):
    from fishmol.io.asetraj import write_ase_traj
    with pytest.raises(ValueError, match='no frames'):
        write_ase_traj(str(tmp_path / 'empty.traj'), [])


def test_many_frames_exceed_one_offsets_block(tmp_path):
    """The ULM offsets table grows in blocks of 42; 100 frames spans three."""
    from fishmol.atoms import Atoms
    frames = [Atoms(symbs=['Ar'], pos=[[float(i), 0.0, 0.0]],
                    cell=np.eye(3) * 50) for i in range(100)]
    path = tmp_path / 'many.traj'
    fio.write(str(path), frames)
    assert nframes_ase_traj(str(path)) == 100
    back = fio.read(str(path))
    assert len(back) == 100
    assert np.allclose([f.pos[0, 0] for f in back], np.arange(100.0))


def test_many_frames_are_readable_by_ase(tmp_path):
    ase_io = pytest.importorskip('ase.io')
    from fishmol.atoms import Atoms
    frames = [Atoms(symbs=['Ar'], pos=[[float(i), 0.0, 0.0]],
                    cell=np.eye(3) * 50) for i in range(100)]
    path = tmp_path / 'many.traj'
    fio.write(str(path), frames)
    assert len(ase_io.read(str(path), ':')) == 100


def test_velocity_conversion_factor_matches_ase():
    ase_units = pytest.importorskip('ase.units')
    assert ASE_VELOCITY_TO_A_PER_FS == pytest.approx(ase_units.fs, rel=1e-12)
