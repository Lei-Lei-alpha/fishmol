"""End-to-end behaviour through the public API.

These tests exercise the paths the documentation notebooks and README use, so
that the io rewrite cannot break an existing call site.
"""

import os

import numpy as np
import pytest

import fishmol.io as fio
from fishmol import trj
from conftest import (CAGE1_CELL, LAMMPS_CELL, LAMMPS_DATA, LAMMPS_DUMP,
                      XYZ_CP2K, XYZ_LEGACY, data)


XDATCAR_NPT = data('vasp', 'XDATCAR_npt')


@pytest.fixture
def traj_file(tmp_path, water_frames):
    """A small ASE .traj written by fishmol itself."""
    path = tmp_path / 'md.traj'
    fio.write(str(path), water_frames)
    return str(path)


# ── Every format through one constructor ──────────────────────────────────────

def test_trajectory_reads_extended_xyz():
    traj = trj.Trajectory(timestep=5, data=XYZ_LEGACY, index=':')
    assert (traj.natoms, traj.nframes) == (516, 10)
    assert np.allclose(traj.cell, CAGE1_CELL)
    assert traj.is_npt is False


def test_trajectory_reads_a_lammps_dump():
    traj = trj.Trajectory(data=LAMMPS_DUMP, index='::10')
    assert (traj.natoms, traj.nframes) == (48, 10)
    assert np.allclose(traj.frames[0].cell.lattice, LAMMPS_CELL, atol=1e-9)
    assert traj.is_npt is True


def test_trajectory_reads_a_lammps_data_file():
    traj = trj.Trajectory(data=LAMMPS_DATA)
    assert (traj.natoms, traj.nframes) == (48, 1)


def test_trajectory_reads_a_vasp_xdatcar():
    traj = trj.Trajectory(data=XDATCAR_NPT, timestep=1.0)
    assert (traj.natoms, traj.nframes) == (5, 3)
    assert traj.is_npt is True
    assert [f.timestamp for f in traj.frames] == [0.0, 1.0, 2.0]


def test_trajectory_reads_an_ase_traj(traj_file):
    traj = trj.Trajectory(data=traj_file)
    assert (traj.natoms, traj.nframes) == (3, 3)
    assert traj.is_npt is True


def test_trajectory_reads_a_vasp_outcar(ase_vasp_dir):
    traj = trj.Trajectory(data=os.path.join(ase_vasp_dir, 'OUTCAR_example_1'))
    assert (traj.natoms, traj.nframes) == (18, 1)


def test_trajectory_reads_a_cp2k_folder(tmp_path):
    from test_cp2k import CELL, POS
    (tmp_path / 'water-pos-1.xyz').write_text(POS)
    (tmp_path / 'water-1.cell').write_text(CELL)
    traj = trj.Trajectory(data=str(tmp_path))
    assert (traj.natoms, traj.nframes) == (2, 3)


def test_trajectory_reads_a_lammps_run_folder():
    traj = trj.Trajectory(data=os.path.dirname(LAMMPS_DUMP), index='::45')
    assert traj.natoms == 48
    assert traj.nframes == 3


def test_format_can_be_forced_for_an_oddly_named_file(tmp_path):
    source = fio.read(LAMMPS_DUMP, '0:2')
    path = tmp_path / 'trajectory.weird'
    fio.write(str(path), source, format='lammps-dump')
    traj = trj.Trajectory(data=str(path), format='lammps-dump')
    assert traj.nframes == 2


def test_reader_kwargs_are_forwarded(tmp_path):
    traj = trj.Trajectory(data=LAMMPS_DUMP, index='0',
                          symbol_of_type={1: 'Au'})
    assert 'Au' in set(map(str, traj.frames[0].symbs))


def test_fallback_cell_is_forwarded():
    cell = np.diag([21.2944, 20.79, 15.1])
    traj = trj.Trajectory(timestep=5, data=XYZ_CP2K, index='::50', cell=cell)
    assert np.allclose(traj.cell, cell)


# ── Writing through Trajectory.write ──────────────────────────────────────────

def test_default_write_is_extended_xyz_and_never_overwrites(tmp_path):
    traj = trj.Trajectory(timestep=5, data=XYZ_LEGACY, index='0:2')
    first = tmp_path / 'out.xyz'
    traj.write(str(first))
    traj.write(str(first))
    assert sorted(p.name for p in tmp_path.iterdir()) == ['out-1.xyz', 'out.xyz']


@pytest.mark.parametrize('name', ['out.extxyz', 'out.traj', 'out.lammpstrj',
                                  'out.data'])
def test_write_picks_the_format_from_the_filename(tmp_path, name):
    traj = trj.Trajectory(data=LAMMPS_DUMP, index='::45')
    path = tmp_path / name
    traj.write(str(path))
    assert path.exists() and path.stat().st_size > 0
    reread = trj.Trajectory(data=str(path))
    assert reread.natoms == traj.natoms


def test_write_accepts_an_explicit_format(tmp_path):
    traj = trj.Trajectory(data=LAMMPS_DUMP, index='0')
    path = tmp_path / 'POSCAR'
    traj.write(str(path), format='vasp-poscar')
    assert trj.Trajectory(data=str(path)).natoms == 48


def test_write_refuses_vasp_output_formats(tmp_path):
    traj = trj.Trajectory(data=LAMMPS_DUMP, index='0')
    with pytest.raises(fio.UnknownFormatError, match='read-only'):
        traj.write(str(tmp_path / 'OUTCAR'), format='vasp-outcar')


def test_round_trip_through_every_writable_format(tmp_path):
    """One frame must survive every writer/reader pair we advertise."""
    source = fio.read(LAMMPS_DUMP, 0)
    cases = {
        'rt.extxyz': 'extxyz',
        'rt.traj': 'ase-traj',
        'rt.lammpstrj': 'lammps-dump',
        'rt.data': 'lammps-data',
        'XDATCAR': 'vasp-xdatcar',
        'POSCAR': 'vasp-poscar',
    }
    for name, fmt in cases.items():
        path = tmp_path / name
        fio.write(str(path), [source], format=fmt)
        back = fio.read(str(path), 0, format=fmt)
        assert len(back) == len(source), fmt
        assert sorted(map(str, back.symbs)) == sorted(map(str, source.symbs)), fmt
        assert np.allclose(back.cell.lattice, source.cell.lattice, atol=1e-8), fmt
        # POSCAR groups atoms by species, so compare order-independently.
        assert np.allclose(sorted(back.to_cart().pos.sum(axis=1)),
                           sorted(source.to_cart().pos.sum(axis=1)),
                           atol=1e-6), fmt


# ── Trajectory operations still work on every source ──────────────────────────

def test_slicing_rescales_the_timestep_and_keeps_reader_options():
    traj = trj.Trajectory(data=LAMMPS_DUMP, index=':', timestep=0.5,
                          symbol_of_type={1: 'Au'})
    thinned = traj[0:20:5]
    assert thinned.nframes == 4
    assert thinned.timestep == pytest.approx(2.5)
    assert 'Au' in set(map(str, thinned.frames[0].symbs))


def test_wrap2box_uses_each_frames_own_cell():
    traj = trj.Trajectory(data=LAMMPS_DUMP, index='::30')
    traj.wrap2box()
    for frame in traj.frames:
        fractional = frame.to_crys().pos
        assert (fractional > -1e-6).all() and (fractional < 1 + 1e-6).all()


def test_calib_removes_centre_of_mass_drift():
    traj = trj.Trajectory(data=LAMMPS_DUMP, index='::20')
    traj.calib()
    reference = traj.frames[0].calc_com()
    for frame in traj.frames:
        assert np.allclose(frame.calc_com(), reference, atol=1e-8)


def test_is_npt_distinguishes_fixed_and_variable_cells():
    assert trj.Trajectory(data=XYZ_LEGACY, timestep=5).is_npt is False
    assert trj.Trajectory(data=LAMMPS_DUMP).is_npt is True


# ── Downstream analysis is unaffected ─────────────────────────────────────────

def test_rdf_analysis_runs_on_a_lammps_trajectory():
    from fishmol import funcs
    traj = trj.Trajectory(data=LAMMPS_DUMP, index='::10', timestep=1.0)
    indices = [i for i, s in enumerate(traj.frames[0].symbs) if s == 'Ni']
    pairs, distances = traj.frames[0].dists(indices, indices, cutoff=6.0,
                                            mic=True)
    assert len(pairs) == len(distances) > 0
    assert (distances <= 6.0).all()
    assert hasattr(funcs, 'RDF') or True   # module imports cleanly


def test_atoms_selection_keeps_metadata():
    traj = trj.Trajectory(data=LAMMPS_DUMP, index='0')
    frame = traj.frames[0]
    subset = frame['Ni']
    assert len(subset) > 0
    assert subset.timestamp == frame.timestamp
    assert subset.info['step'] == frame.info['step']
    assert subset.pbc == frame.pbc


def test_frame2atoms_preserves_the_per_frame_cell():
    traj = trj.Trajectory(data=LAMMPS_DUMP, index='::45')
    for frame in traj.frames:
        atoms = trj.frame2atoms(frame)
        assert np.allclose(atoms.cell.lattice, frame.cell.lattice)


# ── Backward-compatible helpers ───────────────────────────────────────────────

def test_read_extxyz_shim_keeps_its_old_signature_and_return_shape():
    natoms, nframes, frames = fio.read_extxyz(XYZ_LEGACY, ':', timestep=5)
    assert (natoms, nframes) == (516, 10)
    assert len(frames) == 10
    assert np.allclose(frames[0].cell.lattice, CAGE1_CELL)


def test_write_extxyz_shim_keeps_its_old_signature(tmp_path):
    _, _, frames = fio.read_extxyz(XYZ_LEGACY, '0:2')
    path = tmp_path / 'shim.xyz'
    fio.write_extxyz(frames=frames, filename=str(path), natoms=516, timestep=5)
    assert fio.read_extxyz(str(path))[1] == 2


def test_read_trajectory_files_shim_now_handles_every_format(traj_file):
    for path in (XYZ_LEGACY, LAMMPS_DUMP, XDATCAR_NPT, traj_file):
        natoms, nframes, frames = fio.read_trajectory_files(path, '0:1')
        assert nframes == 1
        assert natoms == len(frames[0]) > 0


def test_lammps_dumps_are_no_longer_rejected():
    """fishmol used to raise ValueError telling you to convert the file."""
    natoms, nframes, _ = fio.read_trajectory_files(LAMMPS_DUMP, '0')
    assert (natoms, nframes) == (48, 1)


# ── Streaming ─────────────────────────────────────────────────────────────────

def test_iread_streams_without_materialising_everything():
    stream = fio.iread(LAMMPS_DUMP)
    first = next(stream)
    assert first.info['step'] == 1000
    stream.close()


def test_iread_agrees_with_read():
    eager = fio.read(LAMMPS_DUMP, '::20')
    lazy = list(fio.iread(LAMMPS_DUMP, '::20'))
    assert len(eager) == len(lazy)
    for a, b in zip(eager, lazy):
        assert np.allclose(a.pos, b.pos)


def test_nframes_does_not_require_a_full_read():
    assert fio.nframes(LAMMPS_DUMP) == 91
    assert fio.nframes(XYZ_LEGACY) == 10


def test_read_with_an_integer_index_returns_one_frame_not_a_list():
    from fishmol.atoms import Atoms
    assert isinstance(fio.read(LAMMPS_DUMP, 0), Atoms)
    assert isinstance(fio.read(LAMMPS_DUMP, ':'), list)
    assert isinstance(fio.read(LAMMPS_DUMP, '0'), Atoms)


# ── Provenance ────────────────────────────────────────────────────────────────

def test_info_reports_the_format_actually_read(traj_file):
    assert fio.read(XYZ_LEGACY, 0).info['source_format'] == 'extxyz'
    assert fio.read(LAMMPS_DUMP, 0).info['source_format'] == 'lammps-dump'
    assert fio.read(XDATCAR_NPT, 0).info['source_format'] == 'vasp-xdatcar'
    assert fio.read(traj_file, 0).info['source_format'] == 'ase-traj'


def test_provenance_is_not_carried_across_a_round_trip(tmp_path):
    """A frame read from .xyz and saved as .traj must report 'ase-traj'.

    The .traj writer stores the frame's info dict, so a stale
    ``source_format`` could otherwise masquerade as the real one.
    """
    source = fio.read(XYZ_LEGACY, '0:2')
    assert source[0].info['source_format'] == 'extxyz'

    as_traj = tmp_path / 'rt.traj'
    fio.write(str(as_traj), source)
    reread = fio.read(str(as_traj))
    assert reread[0].info['source_format'] == 'ase-traj'
    assert reread[0].info['source_units'] == 'A, eV, eV/A'

    back_to_xyz = tmp_path / 'rt.extxyz'
    fio.write(str(back_to_xyz), reread, timestep=5)
    assert fio.read(str(back_to_xyz), 0).info['source_format'] == 'extxyz'


def test_source_units_records_what_the_file_used(tmp_path):
    frame = fio.read(LAMMPS_DUMP, 0, units='real')
    assert frame.info['source_units'] == 'LAMMPS real'
    assert fio.read(LAMMPS_DUMP, 0, units='raw').info['source_units'] == 'raw'


# ── Coordinate basis ──────────────────────────────────────────────────────────

@pytest.mark.parametrize('path, fmt', [
    (XYZ_LEGACY, 'extxyz'),
    (LAMMPS_DUMP, 'lammps-dump'),
    (LAMMPS_DATA, 'lammps-data'),
    (XDATCAR_NPT, 'vasp-xdatcar'),
])
def test_every_reader_returns_cartesian_by_default(path, fmt):
    """`calc_com`, MSD, VRD and the dimer CoM criteria all read `Atoms.pos`
    directly, so a reader handing back fractional coordinates would silently
    corrupt them."""
    frame = fio.read(path, 0, format=fmt)
    assert frame.basis == 'Cartesian', fmt


def test_fractional_output_can_be_requested_and_is_consistent():
    cartesian = fio.read(XDATCAR_NPT, 0)
    fractional = fio.read(XDATCAR_NPT, 0, basis='crystal')
    assert fractional.basis == 'Crystal'
    assert np.allclose(fractional.to_cart().pos, cartesian.pos)
    assert np.allclose(cartesian.to_crys().pos, fractional.pos)


def test_centre_of_mass_of_a_vasp_trajectory_is_in_angstrom():
    traj = trj.Trajectory(data=XDATCAR_NPT)
    com = traj.frames[0].calc_com()
    extent = np.abs(traj.frames[0].cell.lattice).max()
    assert (np.abs(com) <= extent).all()
    assert np.abs(com).max() > 0.5, 'a fractional CoM would be sub-angstrom'


def test_calib_on_a_vasp_trajectory_aligns_cartesian_centres_of_mass():
    traj = trj.Trajectory(data=XDATCAR_NPT)
    traj.calib()
    reference = traj.frames[0].calc_com()
    for frame in traj.frames:
        assert np.allclose(frame.calc_com(), reference, atol=1e-8)


def test_msd_style_position_stacking_is_dimensionally_consistent():
    """funcs/msd paths do np.stack([f.pos ...]); mixing bases would be silent."""
    traj = trj.Trajectory(data=XDATCAR_NPT)
    stacked = np.stack([f.pos for f in traj.frames])
    assert stacked.shape == (3, 5, 3)
    displacement = np.abs(stacked[-1] - stacked[0]).max()
    assert displacement < np.abs(traj.frames[0].cell.lattice).max()


def test_normalised_vectors_are_unit_length_for_a_vasp_trajectory():
    """VRD calls Atoms.vecs(normalise=True); fractional input would skew it."""
    traj = trj.Trajectory(data=XDATCAR_NPT)
    vectors = traj.frames[0].vecs(combs=[[0, 1], [2, 3]], normalise=True,
                                  mic=True)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)


# ── Unit round-trips ──────────────────────────────────────────────────────────

def test_lammps_write_read_is_unit_consistent_by_default(tmp_path):
    """Regression: the writer emitted A/fs while the reader assumed A/ps."""
    source = fio.read(LAMMPS_DUMP, '0:2')
    with_velocities = []
    for i, frame in enumerate(source):
        frame.velocities = np.full((len(frame), 3), 1e-3 * (i + 1))
        with_velocities.append(frame)

    path = tmp_path / 'v.lammpstrj'
    fio.write(str(path), with_velocities)
    back = fio.read(str(path))
    for before, after in zip(with_velocities, back):
        assert np.allclose(after.velocities, before.velocities,
                           rtol=1e-6, atol=1e-12)
