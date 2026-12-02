"""CP2K runs: sidecar discovery, step-counter alignment and unit conversion."""

import os

import numpy as np
import pytest

import fishmol.io as fio
from fishmol.io import units
from fishmol.io.cp2k import discover, read_cell_file
from conftest import XYZ_CP2K


POS = """\
       2
 i =        0, time =        0.000, E =       -17.1587557781
 O         0.0000000000        0.0000000000        0.1193000000
 H         0.0000000000        0.7632000000       -0.4770000000
       2
 i =       10, time =        5.000, E =       -17.1600000000
 O         0.0100000000        0.0000000000        0.1193000000
 H         0.0000000000        0.7632000000       -0.4770000000
       2
 i =       20, time =       10.000, E =       -17.1700000000
 O         0.0200000000        0.0000000000        0.1193000000
 H         0.0000000000        0.7632000000       -0.4770000000
"""

FRC = """\
       2
 i =        0, time =        0.000, E =       -17.1587557781
 O         0.1000000000        0.0000000000        0.0000000000
 H         0.0000000000        0.2000000000        0.0000000000
       2
 i =       10, time =        5.000, E =       -17.1600000000
 O         0.2000000000        0.0000000000        0.0000000000
 H         0.0000000000        0.2500000000        0.0000000000
       2
 i =       20, time =       10.000, E =       -17.1700000000
 O         0.3000000000        0.0000000000        0.0000000000
 H         0.0000000000        0.4000000000        0.0000000000
"""

#: The same forces printed on a coarser &MOTION%PRINT &EACH stride: steps 0
#: and 20 only, with nothing for step 10.
FRC_SPARSE = """\
       2
 i =        0, time =        0.000, E =       -17.1587557781
 O         0.1000000000        0.0000000000        0.0000000000
 H         0.0000000000        0.2000000000        0.0000000000
       2
 i =       20, time =       10.000, E =       -17.1700000000
 O         0.3000000000        0.0000000000        0.0000000000
 H         0.0000000000        0.4000000000        0.0000000000
"""

VEL = """\
       2
 i =        0, time =        0.000, E =       -17.1587557781
 O         0.0010000000        0.0000000000        0.0000000000
 H         0.0000000000        0.0020000000        0.0000000000
       2
 i =       10, time =        5.000, E =       -17.1600000000
 O         0.0030000000        0.0000000000        0.0000000000
 H         0.0000000000        0.0040000000        0.0000000000
       2
 i =       20, time =       10.000, E =       -17.1700000000
 O         0.0050000000        0.0000000000        0.0000000000
 H         0.0000000000        0.0060000000        0.0000000000
"""

CELL = """\
#   Step   Time [fs]       Ax [Angstrom]       Ay [Angstrom]       Az [Angstrom]       Bx [Angstrom]       By [Angstrom]       Bz [Angstrom]       Cx [Angstrom]       Cy [Angstrom]       Cz [Angstrom]      Volume [Angstrom^3]
         0       0.000      10.0000000000       0.0000000000       0.0000000000       0.0000000000      11.0000000000       0.0000000000       0.0000000000       0.0000000000      12.0000000000     1320.0000000000
        10       5.000      10.1000000000       0.0000000000       0.0000000000       0.0000000000      11.1000000000       0.0000000000       0.0000000000       0.0000000000      12.1000000000     1356.4410000000
        20      10.000      10.2000000000       0.0000000000       0.0000000000       0.0000000000      11.2000000000       0.0000000000       0.0000000000       0.0000000000      12.2000000000     1393.7280000000
"""


@pytest.fixture
def cp2k_run(tmp_path):
    """A complete CP2K run folder: positions, forces, velocities and cell."""
    (tmp_path / 'water-pos-1.xyz').write_text(POS)
    (tmp_path / 'water-frc-1.xyz').write_text(FRC)
    (tmp_path / 'water-vel-1.xyz').write_text(VEL)
    (tmp_path / 'water-1.cell').write_text(CELL)
    return str(tmp_path)


@pytest.fixture
def cp2k_run_sparse(tmp_path):
    """A run whose forces were printed on a coarser &EACH stride."""
    (tmp_path / 'water-pos-1.xyz').write_text(POS)
    (tmp_path / 'water-frc-1.xyz').write_text(FRC_SPARSE)
    (tmp_path / 'water-vel-1.xyz').write_text(VEL)
    (tmp_path / 'water-1.cell').write_text(CELL)
    return str(tmp_path)


# ── Discovery ─────────────────────────────────────────────────────────────────

def test_discover_finds_positions_and_all_sidecars(cp2k_run):
    found = discover(cp2k_run)
    assert os.path.basename(found['path']) == 'water-pos-1.xyz'
    assert os.path.basename(found['cell_path']) == 'water-1.cell'
    assert os.path.basename(found['frc_path']) == 'water-frc-1.xyz'
    assert os.path.basename(found['vel_path']) == 'water-vel-1.xyz'


def test_discover_does_not_mistake_a_sidecar_for_the_positions(tmp_path):
    (tmp_path / 'run-frc-1.xyz').write_text(FRC)
    (tmp_path / 'run-vel-1.xyz').write_text(VEL)
    (tmp_path / 'run-pos-1.xyz').write_text(POS)
    assert os.path.basename(discover(str(tmp_path))['path']) == 'run-pos-1.xyz'


def test_run_folder_is_recognised_by_sniffing(cp2k_run):
    assert fio.sniff_run_folder(cp2k_run)[0] == 'cp2k'
    assert fio.filetype(cp2k_run) == 'cp2k'


def test_reading_a_folder_wires_up_the_sidecars(cp2k_run):
    frames = fio.read(cp2k_run)
    assert len(frames) == 3
    assert frames[0].forces is not None
    assert frames[0].velocities is not None
    assert frames[0].has_cell


def test_missing_positions_file_is_reported(tmp_path):
    (tmp_path / 'stray.cell').write_text(CELL)
    with pytest.raises((FileNotFoundError, fio.UnknownFormatError)):
        fio.read(str(tmp_path), format='cp2k')


# ── .cell files ───────────────────────────────────────────────────────────────

def test_cell_file_columns_are_row_major_lattice_vectors(tmp_path):
    path = tmp_path / 'x.cell'
    path.write_text(CELL)
    by_step, in_order = read_cell_file(str(path))
    assert sorted(by_step) == [0, 10, 20]
    assert np.allclose(by_step[0], np.diag([10.0, 11.0, 12.0]))
    assert np.allclose(by_step[20], np.diag([10.2, 11.2, 12.2]))
    assert len(in_order) == 3


def test_cell_file_with_wrong_column_count_is_reported(tmp_path):
    path = tmp_path / 'bad.cell'
    path.write_text('# header\n0 0.0 10.0 11.0\n')
    with pytest.raises(ValueError, match='expected 12 columns'):
        read_cell_file(str(path))


def test_per_frame_cell_comes_from_the_cell_file(cp2k_run):
    frames = fio.read(cp2k_run)
    diagonals = [np.diag(f.cell.lattice).tolist() for f in frames]
    assert np.allclose(diagonals, [[10.0, 11.0, 12.0],
                                   [10.1, 11.1, 12.1],
                                   [10.2, 11.2, 12.2]])


# ── Step-counter alignment ────────────────────────────────────────────────────

def test_sidecars_are_matched_by_step_not_by_position(cp2k_run_sparse):
    """Forces here exist only for steps 0 and 20, on a coarser &EACH stride.

    Matching by list position would attach the step-20 forces to the step-10
    frame; matching by the ``i =`` counter must not, and a step with no record
    must come back unset rather than carrying a neighbour's data.
    """
    with pytest.warns(UserWarning, match='no record for MD step 10'):
        frames = fio.read(cp2k_run_sparse, units='raw')
    assert [f.info['step'] for f in frames] == [0, 10, 20]
    assert np.allclose(frames[0].forces[0], [0.1, 0.0, 0.0])
    assert frames[1].forces is None, 'step 10 has no force record'
    assert np.allclose(frames[2].forces[0], [0.3, 0.0, 0.0])


def test_sidecar_without_step_counters_falls_back_to_file_order(tmp_path):
    """Positional alignment is correct only when there is nothing better."""
    pos = ''.join(
        '       1\n i = %8d, time = %12.3f, E =  -1.0\n O %f 0.0 0.0\n'
        % (step, step, value)
        for step, value in [(0, 0.0), (1, 1.0)]
    )
    frc = ''.join(
        '       1\n (no step counter)\n O %f 0.0 0.0\n' % value
        for value in [10.0, 11.0]
    )
    (tmp_path / 'r-pos-1.xyz').write_text(pos)
    (tmp_path / 'r-frc-1.xyz').write_text(frc)
    frames = fio.read(str(tmp_path), units='raw')
    assert [f.forces[0, 0] for f in frames] == [10.0, 11.0]


def test_matching_strides_align_one_to_one_without_warning(cp2k_run, recwarn):
    frames = fio.read(cp2k_run, units='raw')
    assert [f.forces[0, 0] for f in frames] == [0.1, 0.2, 0.3]
    assert not [w for w in recwarn if 'no record for MD step' in str(w.message)]


def test_velocities_align_one_to_one(cp2k_run):
    frames = fio.read(cp2k_run, units='raw')
    assert np.allclose([f.velocities[0, 0] for f in frames],
                       [0.001, 0.003, 0.005])


def test_timestamps_come_from_the_time_field(cp2k_run):
    frames = fio.read(cp2k_run)
    assert [f.timestamp for f in frames] == [0.0, 5.0, 10.0]


# ── Unit conversion ───────────────────────────────────────────────────────────

def test_atomic_units_are_converted_by_default(cp2k_run):
    frames = fio.read(cp2k_run)
    assert frames[0].energy == pytest.approx(-17.1587557781 * units.HARTREE)
    assert frames[0].forces[0, 0] == pytest.approx(0.1 * units.HARTREE_BOHR)
    assert frames[0].velocities[0, 0] == pytest.approx(0.001 * units.AU_VEL_A_FS)
    assert frames[0].info['source_units'] == 'A, fs, eV, eV/A, A/fs'


def test_raw_units_reproduce_the_files_own_numbers(cp2k_run):
    frame = fio.read(cp2k_run, 0, units='raw')
    assert frame.energy == pytest.approx(-17.1587557781)
    assert frame.forces[0, 0] == pytest.approx(0.1)
    assert frame.velocities[0, 0] == pytest.approx(0.001)
    assert 'Hartree' in frame.info['source_units']


def test_unit_keywords_can_be_overridden(cp2k_run):
    """Recent CP2K accepts UNIT= on MOTION%PRINT%FORCES / %VELOCITIES."""
    frame = fio.read(cp2k_run, 0, force_unit='eV/Angstrom',
                     velocity_unit='Angstrom/fs', energy_unit='eV')
    assert frame.forces[0, 0] == pytest.approx(0.1)
    assert frame.velocities[0, 0] == pytest.approx(0.001)
    assert frame.energy == pytest.approx(-17.1587557781)


def test_unknown_unit_name_is_reported(cp2k_run):
    with pytest.raises(ValueError, match='Unknown force unit'):
        fio.read(cp2k_run, 0, force_unit='furlongs')


# ── Positions-only runs ───────────────────────────────────────────────────────

def test_positions_file_alone_reads_with_a_fallback_cell():
    cell = np.diag([21.2944, 20.79, 15.1])
    frames = fio.read(XYZ_CP2K, '::25', format='cp2k', cell=cell)
    assert len(frames) == 5
    assert np.allclose(frames[0].cell.lattice, cell)
    assert frames[0].energy == pytest.approx(-2597.9532179882 * units.HARTREE)


@pytest.mark.parametrize('index', [0, -1, '::2', slice(1, 3)])
def test_index_selection(cp2k_run, index):
    everything = fio.read(cp2k_run)
    got = fio.read(cp2k_run, index)
    got = got if isinstance(got, list) else [got]
    expected = (everything[index] if isinstance(index, slice)
                else ([everything[index]] if isinstance(index, int)
                      else everything[::2]))
    assert [f.info['step'] for f in got] == [f.info['step'] for f in expected]


def test_frame_count_without_parsing_coordinates(cp2k_run):
    from fishmol.io.cp2k import nframes_cp2k
    assert nframes_cp2k(cp2k_run) == 3


def test_open_file_object_is_refused_because_sidecars_need_a_path(cp2k_run):
    path = discover(cp2k_run)['path']
    with open(path) as fd:
        with pytest.raises(TypeError, match='needs a path'):
            list(fio.iread(fd, format='cp2k'))
