"""LAMMPS dumps and data files.

The previous fishmol LAMMPS reader was deleted as unreliable, so these tests
pin the specific failure modes that made it so: ``xs/ys/zs`` columns read as
angstrom, triclinic boxes reconstructed wrongly, and atom types mapped to
elements by guesswork.
"""

import numpy as np
import pytest

import fishmol.io as fio
from fishmol.io.lammps import construct_cell, read_symbols_file, type_map
from conftest import LAMMPS_CELL, LAMMPS_DATA, LAMMPS_DUMP, LAMMPS_TYPES


# ── The committed NPT fixture ─────────────────────────────────────────────────

def test_dump_frame_and_atom_counts():
    frames = fio.read(LAMMPS_DUMP)
    assert len(frames) == 91
    assert all(len(f) == 48 for f in frames)


def test_triclinic_cell_matches_the_data_file():
    """The dump's bounding box must invert to the cell in the .data file."""
    frame = fio.read(LAMMPS_DUMP, 0)
    assert np.allclose(frame.cell.lattice, LAMMPS_CELL, atol=1e-9)


def test_symbols_come_from_the_symbols_sidecar():
    frame = fio.read(LAMMPS_DUMP, 0)
    symbols = set(map(str, frame.symbs))
    assert symbols <= set(LAMMPS_TYPES.values())
    assert not any(s.startswith('X') for s in symbols), 'unmapped atom type'


def test_positions_are_id_sorted_and_unscaled():
    frame = fio.read(LAMMPS_DUMP, 0)
    assert np.allclose(frame.pos[0], [1.02729, 3.4926, 6.02879])
    assert frame.basis == 'Cartesian'


def test_timestep_counter_is_reported_verbatim():
    """ITEM: TIMESTEP is a step count; the dump does not record the step size."""
    frames = fio.read(LAMMPS_DUMP, '0:3')
    assert [f.timestamp for f in frames] == [1000, 1100, 1200]
    assert [f.info['step'] for f in frames] == [1000, 1100, 1200]


def test_timestep_means_time_between_stored_frames():
    """Matches ``Trajectory.timestep``, which is documented as frame spacing.

    Conflating it with the MD integration step made ``frame.timestamp``
    disagree with ``traj.timestep`` by the dump stride.
    """
    frames = fio.read(LAMMPS_DUMP, '0:3', timestep=50.0)
    assert [f.timestamp for f in frames] == [0.0, 50.0, 100.0]


def test_md_timestep_converts_the_step_counter():
    """The other reading: fs per integration step."""
    frames = fio.read(LAMMPS_DUMP, '0:3', md_timestep=0.5)
    assert [f.timestamp for f in frames] == [500.0, 550.0, 600.0]


def test_trajectory_timestep_and_timestamps_agree():
    from fishmol import trj
    traj = trj.Trajectory(data=LAMMPS_DUMP, index='0:3', timestep=50.0)
    spacing = traj.frames[1].timestamp - traj.frames[0].timestamp
    assert spacing == pytest.approx(traj.timestep)


def test_npt_cell_varies_between_frames():
    frames = fio.read(LAMMPS_DUMP, '::90')
    assert not np.allclose(frames[0].cell.lattice, frames[-1].cell.lattice)


def test_pbc_read_from_box_flags():
    assert fio.read(LAMMPS_DUMP, 0).pbc == (True, True, True)


def test_reader_is_lazy_about_frames():
    """Reading one frame must not parse the other 90."""
    from fishmol.io.lammps import nframes_lammps_dump
    assert nframes_lammps_dump(LAMMPS_DUMP) == 91
    assert len(fio.read(LAMMPS_DUMP, '0:1')) == 1


@pytest.mark.parametrize('index', [0, -1, 5, '::10', slice(2, 5), slice(-3, None)])
def test_index_selection_agrees_with_full_read(index):
    everything = fio.read(LAMMPS_DUMP)
    selected = fio.read(LAMMPS_DUMP, index)
    expected = (everything[index] if isinstance(index, slice)
                else ([everything[index]] if isinstance(index, int)
                      else everything[::10]))
    selected = selected if isinstance(selected, list) else [selected]
    assert len(selected) == len(expected)
    for a, b in zip(selected, expected):
        assert np.allclose(a.pos, b.pos)


# ── Box reconstruction ────────────────────────────────────────────────────────

def test_construct_cell_orthogonal():
    cell, origin = construct_cell([0, 10, 0, 11, 0, 12], [0, 0, 0])
    assert np.allclose(cell, np.diag([10.0, 11.0, 12.0]))
    assert np.allclose(origin, 0.0)


@pytest.mark.parametrize('tilt', [
    (2.0, 1.0, 0.5),       # all positive
    (-2.0, -1.0, -0.5),    # all negative
    (2.0, -1.0, 0.5),      # mixed signs
    (-2.0, 1.0, -0.5),
])
def test_construct_cell_inverts_lammps_bound_expansion(tilt):
    """Round-trip: expand a known box the way LAMMPS does, then invert it."""
    xy, xz, yz = tilt
    lx, ly, lz = 10.0, 11.0, 12.0
    xlo, ylo, zlo = 1.0, 2.0, 3.0
    bounds = [
        xlo + min(0.0, xy, xz, xy + xz), xlo + lx + max(0.0, xy, xz, xy + xz),
        ylo + min(0.0, yz), ylo + ly + max(0.0, yz),
        zlo, zlo + lz,
    ]
    cell, origin = construct_cell(bounds, tilt)
    assert np.allclose(cell, [[lx, 0, 0], [xy, ly, 0], [xz, yz, lz]])
    assert np.allclose(origin, [xlo, ylo, zlo])


def test_box_origin_is_removed_from_positions(tmp_path):
    path = tmp_path / 'shifted.lammpstrj'
    path.write_text(
        'ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n1\n'
        'ITEM: BOX BOUNDS pp pp pp\n-1.0 9.0\n-2.0 8.0\n0.0 10.0\n'
        'ITEM: ATOMS id element x y z\n1 Si 0.0 0.0 0.0\n'
    )
    frame = fio.read(str(path), 0)
    assert np.allclose(frame.pos[0], [1.0, 2.0, 0.0])


def test_general_triclinic_abc_box(tmp_path):
    """LAMMPS >= patch_17Apr2024 can print the three vectors directly."""
    path = tmp_path / 'abc.lammpstrj'
    path.write_text(
        'ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n1\n'
        'ITEM: BOX BOUNDS abc origin pp pp pp\n'
        '5.0 0.0 0.0 0.0\n1.0 6.0 0.0 0.0\n0.0 0.0 7.0 0.0\n'
        'ITEM: ATOMS id type x y z\n1 1 0.0 0.0 0.0\n'
    )
    frame = fio.read(str(path), 0, symbol_of_type={1: 'Ar'})
    assert np.allclose(frame.cell.lattice,
                       [[5, 0, 0], [1, 6, 0], [0, 0, 7]])


def test_tilt_columns_are_reordered_by_their_header_labels(tmp_path):
    """The header names the tilt factors; a different order must still work."""
    path = tmp_path / 'reordered.lammpstrj'
    path.write_text(
        'ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n1\n'
        'ITEM: BOX BOUNDS yz xz xy pp pp pp\n'
        '0.0 10.0 0.5\n0.0 11.0 0.25\n0.0 12.0 2.0\n'
        'ITEM: ATOMS id type x y z\n1 1 0.0 0.0 0.0\n'
    )
    frame = fio.read(str(path), 0, symbol_of_type={1: 'Ar'})
    # Column order is yz, xz, xy -> tilt must come out as (xy, xz, yz).
    assert frame.cell.lattice[1, 0] == pytest.approx(2.0)     # xy
    assert frame.cell.lattice[2, 0] == pytest.approx(0.25)    # xz
    assert frame.cell.lattice[2, 1] == pytest.approx(0.5)     # yz


# ── Column dispatch: the bug that sank the old reader ─────────────────────────

def _write_dump(path, columns, rows, bounds='0.0 10.0\n0.0 10.0\n0.0 10.0\n'):
    path.write_text(
        'ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n%d\n'
        'ITEM: BOX BOUNDS pp pp pp\n%s'
        'ITEM: ATOMS %s\n%s' % (len(rows), bounds, columns,
                                ''.join(r + '\n' for r in rows))
    )


def test_scaled_coordinates_are_not_mistaken_for_angstrom(tmp_path):
    """Reading xs/ys/zs as angstrom was the old reader's worst failure."""
    path = tmp_path / 'scaled.lammpstrj'
    _write_dump(path, 'id type xs ys zs', ['1 1 0.1 0.2 0.3'])
    frame = fio.read(str(path), 0, symbol_of_type={1: 'Ar'})
    assert frame.basis == 'Cartesian'
    assert np.allclose(frame.pos[0], [1.0, 2.0, 3.0])


def test_scaled_coordinates_can_be_kept_fractional(tmp_path):
    path = tmp_path / 'scaled.lammpstrj'
    _write_dump(path, 'id type xs ys zs', ['1 1 0.1 0.2 0.3'])
    frame = fio.read(str(path), 0, symbol_of_type={1: 'Ar'}, basis='crystal')
    assert frame.basis == 'Crystal'
    assert np.allclose(frame.pos[0], [0.1, 0.2, 0.3])
    assert np.allclose(frame.to_cart().pos[0], [1.0, 2.0, 3.0])


def test_scaled_unwrapped_coordinates(tmp_path):
    path = tmp_path / 'xsu.lammpstrj'
    _write_dump(path, 'id type xsu ysu zsu', ['1 1 1.1 0.2 0.3'])
    frame = fio.read(str(path), 0, symbol_of_type={1: 'Ar'})
    assert frame.basis == 'Cartesian'
    assert np.allclose(frame.pos[0], [11.0, 2.0, 3.0])


def test_centre_of_mass_of_a_scaled_dump_is_in_angstrom(tmp_path):
    """calc_com() reads .pos directly, so a fractional frame would poison it."""
    path = tmp_path / 'com.lammpstrj'
    _write_dump(path, 'id type xs ys zs',
                ['1 1 0.0 0.0 0.0', '2 1 0.5 0.5 0.5'])
    frame = fio.read(str(path), 0, symbol_of_type={1: 'Ar'})
    assert np.allclose(frame.calc_com(), [2.5, 2.5, 2.5])


def test_unwrapped_cartesian_coordinates(tmp_path):
    path = tmp_path / 'xu.lammpstrj'
    _write_dump(path, 'id type xu yu zu', ['1 1 11.0 2.0 3.0'])
    frame = fio.read(str(path), 0, symbol_of_type={1: 'Ar'})
    assert frame.basis == 'Cartesian'
    assert np.allclose(frame.pos[0], [11.0, 2.0, 3.0])


def test_velocities_forces_and_charges_are_read(tmp_path):
    path = tmp_path / 'full.lammpstrj'
    _write_dump(path, 'id type x y z vx vy vz fx fy fz q',
                ['1 1 0 0 0 1.0 0 0 0.1 0 0 -0.5',
                 '2 1 1 1 1 0 2.0 0 0 0.2 0 0.5'])
    frame = fio.read(str(path), 0, symbol_of_type={1: 'Ar'})
    # metal units: velocities are A/ps, so they scale by 1e-3 into A/fs.
    assert np.allclose(frame.velocities, [[1e-3, 0, 0], [0, 2e-3, 0]])
    assert np.allclose(frame.forces, [[0.1, 0, 0], [0, 0.2, 0]])
    assert np.allclose(frame.info['charges'], [-0.5, 0.5])


def test_atoms_are_sorted_by_id(tmp_path):
    path = tmp_path / 'unsorted.lammpstrj'
    _write_dump(path, 'id type x y z',
                ['3 1 3 0 0', '1 2 1 0 0', '2 1 2 0 0'])
    frame = fio.read(str(path), 0, symbol_of_type={1: 'Ar', 2: 'Ne'})
    assert np.allclose(frame.pos[:, 0], [1.0, 2.0, 3.0])
    assert list(map(str, frame.symbs)) == ['Ne', 'Ar', 'Ar']


def test_sort_by_id_can_be_disabled(tmp_path):
    path = tmp_path / 'unsorted2.lammpstrj'
    _write_dump(path, 'id type x y z', ['3 1 3 0 0', '1 1 1 0 0'])
    frame = fio.read(str(path), 0, symbol_of_type={1: 'Ar'}, sort_by_id=False)
    assert np.allclose(frame.pos[:, 0], [3.0, 1.0])


def test_missing_position_columns_are_reported(tmp_path):
    path = tmp_path / 'nopos.lammpstrj'
    _write_dump(path, 'id type vx vy vz', ['1 1 0 0 0'])
    with pytest.raises(ValueError, match='no position columns'):
        fio.read(str(path), 0, symbol_of_type={1: 'Ar'})


def test_missing_species_column_is_reported(tmp_path):
    path = tmp_path / 'nospecies.lammpstrj'
    _write_dump(path, 'id x y z', ['1 0 0 0'])
    with pytest.raises(ValueError, match="no 'element', 'mass' or 'type'"):
        fio.read(str(path), 0)


def test_scaled_coordinates_without_a_box_are_reported(tmp_path):
    path = tmp_path / 'noboxscaled.lammpstrj'
    path.write_text(
        'ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n1\n'
        'ITEM: ATOMS id type xs ys zs\n1 1 0.1 0.2 0.3\n'
    )
    with pytest.raises(ValueError, match='scaled coordinates'):
        fio.read(str(path), 0, symbol_of_type={1: 'Ar'})


# ── Atom type mapping ─────────────────────────────────────────────────────────

def test_symbols_sidecar_is_read():
    mapping = read_symbols_file(
        LAMMPS_DUMP.replace('_npt.lammpstrj', '.symbols'))
    assert mapping == LAMMPS_TYPES


def test_unmappable_type_warns_instead_of_guessing(tmp_path):
    path = tmp_path / 'untyped.lammpstrj'
    _write_dump(path, 'id type x y z', ['1 9 0 0 0'])
    with pytest.warns(UserWarning, match='could not be mapped'):
        frame = fio.read(str(path), 0)
    assert list(map(str, frame.symbs)) == ['X9']


def test_mass_column_resolves_elements(tmp_path):
    path = tmp_path / 'bymass.lammpstrj'
    _write_dump(path, 'id type mass x y z',
                ['1 1 55.845 0 0 0', '2 2 1.00794 1 1 1'])
    frame = fio.read(str(path), 0)
    assert list(map(str, frame.symbs)) == ['Fe', 'H']


def test_element_column_is_used_when_no_mapping_was_given(tmp_path):
    path = tmp_path / 'byelement.lammpstrj'
    _write_dump(path, 'id type element x y z', ['1 1 Au 0 0 0'])
    frame = fio.read(str(path), 0)
    assert list(map(str, frame.symbs)) == ['Au']


@pytest.mark.parametrize('columns, row', [
    ('id type element x y z', '1 1 Du 0 0 0'),
    ('id type mass x y z', '1 1 196.966569 0 0 0'),
])
def test_explicit_mapping_outranks_the_dump_columns(tmp_path, columns, row):
    """Documented priority: symbol_of_type / specorder beat element and mass.

    A dump can carry a nonsense ``element`` label (or a mass from a coarse-
    grained model), which is exactly when the caller overrides it.
    """
    path = tmp_path / 'override.lammpstrj'
    _write_dump(path, columns, [row])
    assert list(map(str, fio.read(str(path), 0,
                                  symbol_of_type={1: 'Fe'}).symbs)) == ['Fe']
    assert list(map(str, fio.read(str(path), 0,
                                  specorder=['Ni']).symbs)) == ['Ni']


def test_specorder_maps_types_in_order(tmp_path):
    path = tmp_path / 'spec.lammpstrj'
    _write_dump(path, 'id type x y z', ['1 2 0 0 0', '2 1 1 1 1'])
    frame = fio.read(str(path), 0, specorder=['Ni', 'Al'])
    assert list(map(str, frame.symbs)) == ['Al', 'Ni']


def test_symbol_of_type_overrides_the_sidecar():
    frame = fio.read(LAMMPS_DUMP, 0, symbol_of_type={1: 'Au'})
    assert 'Au' in set(map(str, frame.symbs))
    assert 'Fe' not in set(map(str, frame.symbs))


def test_masses_sidecar_is_used(tmp_path):
    (tmp_path / 'sys.masses').write_text('# type mass\n1 55.845\n2 1.00794\n')
    path = tmp_path / 'run.lammpstrj'
    _write_dump(path, 'id type x y z', ['1 1 0 0 0', '2 2 1 1 1'])
    frame = fio.read(str(path), 0)
    assert list(map(str, frame.symbs)) == ['Fe', 'H']


def test_log_lammps_mass_commands_are_used(tmp_path):
    (tmp_path / 'log.lammps').write_text(
        'units metal\nmass 1 58.6934\nmass 2 26.9815386  # Al\nrun 10\n')
    path = tmp_path / 'run.lammpstrj'
    _write_dump(path, 'id type x y z', ['1 1 0 0 0', '2 2 1 1 1'])
    frame = fio.read(str(path), 0)
    assert list(map(str, frame.symbs)) == ['Ni', 'Al']


# ── Units ─────────────────────────────────────────────────────────────────────

def test_real_units_convert_energy_scale_forces(tmp_path):
    from fishmol.io import units
    path = tmp_path / 'real.lammpstrj'
    _write_dump(path, 'id type x y z vx vy vz fx fy fz',
                ['1 1 0 0 0 1.0 0 0 1.0 0 0'])
    frame = fio.read(str(path), 0, symbol_of_type={1: 'Ar'}, units='real')
    assert frame.forces[0, 0] == pytest.approx(units.KCAL_PER_MOL)
    assert frame.velocities[0, 0] == pytest.approx(1.0)   # real is already A/fs


def test_raw_units_leave_values_untouched(tmp_path):
    path = tmp_path / 'raw.lammpstrj'
    _write_dump(path, 'id type x y z vx vy vz', ['1 1 0 0 0 1.0 0 0'])
    frame = fio.read(str(path), 0, symbol_of_type={1: 'Ar'}, units='raw')
    assert frame.velocities[0, 0] == pytest.approx(1.0)
    assert frame.info['source_units'] == 'raw'


def test_unknown_units_style_is_reported(tmp_path):
    path = tmp_path / 'u.lammpstrj'
    _write_dump(path, 'id type x y z', ['1 1 0 0 0'])
    with pytest.raises(ValueError, match='Unknown LAMMPS units style'):
        fio.read(str(path), 0, symbol_of_type={1: 'Ar'}, units='parsecs')


# ── Data files ────────────────────────────────────────────────────────────────

def test_data_file_reads_as_one_frame():
    frames = fio.read(LAMMPS_DATA)
    assert len(frames) == 1
    frame = frames[0]
    assert len(frame) == 48
    assert frame.info['atom_style'] == 'atomic'
    assert np.allclose(frame.pos[0],
                       [1.2015336441234044, 3.5147457489971599,
                        5.9840130967414531])


def test_data_file_cell_matches_the_dump():
    frame = fio.read(LAMMPS_DATA, 0)
    assert np.allclose(frame.cell.lattice, LAMMPS_CELL, atol=1e-9)


def test_data_masses_section_resolves_types(tmp_path):
    path = tmp_path / 'with_masses.data'
    path.write_text(
        'comment\n\n2 atoms\n2 atom types\n\n'
        '0.0 10.0 xlo xhi\n0.0 10.0 ylo yhi\n0.0 10.0 zlo zhi\n\n'
        'Masses\n\n1 55.845  # iron\n2 15.9994\n\n'
        'Atoms # atomic\n\n1 1 0.0 0.0 0.0\n2 2 1.0 1.0 1.0\n'
    )
    frame = fio.read(str(path), 0)
    assert list(map(str, frame.symbs)) == ['Fe', 'O']


def test_data_velocities_section_is_read(tmp_path):
    path = tmp_path / 'vel.data'
    path.write_text(
        'comment\n\n2 atoms\n1 atom types\n\n'
        '0.0 10.0 xlo xhi\n0.0 10.0 ylo yhi\n0.0 10.0 zlo zhi\n\n'
        'Masses\n\n1 39.948\n\n'
        'Atoms # atomic\n\n1 1 0.0 0.0 0.0\n2 1 1.0 1.0 1.0\n\n'
        'Velocities\n\n2 0.0 2.0 0.0\n1 1.0 0.0 0.0\n'
    )
    frame = fio.read(str(path), 0)
    assert np.allclose(frame.velocities, [[1e-3, 0, 0], [0, 2e-3, 0]])


def test_charge_atom_style_column_offset(tmp_path):
    path = tmp_path / 'charged.data'
    path.write_text(
        'comment\n\n1 atoms\n1 atom types\n\n'
        '0.0 10.0 xlo xhi\n0.0 10.0 ylo yhi\n0.0 10.0 zlo zhi\n\n'
        'Masses\n\n1 15.9994\n\n'
        'Atoms # charge\n\n1 1 -2.0 1.5 2.5 3.5\n'
    )
    frame = fio.read(str(path), 0)
    assert np.allclose(frame.pos[0], [1.5, 2.5, 3.5])


def test_data_index_out_of_range_raises():
    """A single-structure format must not quietly ignore the index."""
    assert len(fio.read(LAMMPS_DATA, 0)) == 48
    assert len(fio.read(LAMMPS_DATA, -1)) == 48
    with pytest.raises(IndexError, match='out of range'):
        fio.read(LAMMPS_DATA, 7)


def test_unmapped_type_gives_an_actionable_error_from_calc_com(tmp_path):
    """``X9`` is not an element, so mass-weighted maths must explain itself."""
    path = tmp_path / 'untyped.lammpstrj'
    _write_dump(path, 'id type x y z', ['1 9 0 0 0'])
    with pytest.warns(UserWarning, match='could not be mapped'):
        frame = fio.read(str(path), 0)
    with pytest.raises(KeyError, match='symbol_of_type'):
        frame.calc_com()


def test_data_file_without_atoms_section_is_reported(tmp_path):
    path = tmp_path / 'bad.data'
    path.write_text('comment\n\n0 atoms\n')
    with pytest.raises(ValueError, match="no 'Atoms' section"):
        fio.read(str(path), 0, format='lammps-data')


# ── Writing ───────────────────────────────────────────────────────────────────

def test_dump_round_trip(tmp_path):
    source = fio.read(LAMMPS_DUMP, '::30')
    path = tmp_path / 'rt.lammpstrj'
    fio.write(str(path), source)
    back = fio.read(str(path))
    assert len(back) == len(source)
    for before, after in zip(source, back):
        assert list(map(str, after.symbs)) == list(map(str, before.symbs))
        assert np.allclose(after.pos, before.pos, atol=1e-7)
        assert np.allclose(after.cell.lattice, before.cell.lattice, atol=1e-9)
        assert after.info['step'] == before.info['step']


@pytest.mark.parametrize('units', ['metal', 'real', 'electron', 'raw'])
def test_dump_round_trip_is_unit_consistent(tmp_path, water_frames, units):
    """The writer must emit the style the reader will assume.

    Writing canonical A/fs while the reader defaults to ``metal`` (A/ps)
    divided every velocity by 1000.
    """
    path = tmp_path / f'rt_{units}.lammpstrj'
    fio.write(str(path), water_frames, units=units)
    back = fio.read(str(path), units=units)
    for before, after in zip(water_frames, back):
        assert np.allclose(after.pos, before.pos, atol=1e-6)
        assert np.allclose(after.cell.lattice, before.cell.lattice, atol=1e-6)
        assert np.allclose(after.forces, before.forces, rtol=1e-6, atol=1e-9)
        assert np.allclose(after.velocities, before.velocities,
                           rtol=1e-6, atol=1e-12)


@pytest.mark.parametrize('units', ['metal', 'real'])
def test_data_round_trip_is_unit_consistent(tmp_path, water_frames, units):
    path = tmp_path / f'rt_{units}.data'
    fio.write(str(path), water_frames[0], units=units)
    back = fio.read(str(path), 0, units=units)
    assert np.allclose(back.pos, water_frames[0].pos, atol=1e-8)
    assert np.allclose(back.velocities, water_frames[0].velocities,
                       rtol=1e-6, atol=1e-12)


def test_default_dump_round_trip_preserves_velocities(tmp_path, water_frames):
    """Regression for the 1000x velocity loss, with no units= anywhere."""
    path = tmp_path / 'plain.lammpstrj'
    fio.write(str(path), water_frames[:1])
    back = fio.read(str(path), 0)
    assert np.allclose(back.velocities, water_frames[0].velocities,
                       rtol=1e-6, atol=1e-12)


def test_data_round_trip(tmp_path):
    source = fio.read(LAMMPS_DUMP, 0)
    path = tmp_path / 'rt.data'
    fio.write(str(path), source)
    back = fio.read(str(path), 0)
    assert list(map(str, back.symbs)) == list(map(str, source.symbs))
    assert np.allclose(back.pos, source.pos, atol=1e-9)
    assert np.allclose(back.cell.lattice, source.cell.lattice, atol=1e-9)


def test_writing_without_a_cell_is_refused(tmp_path):
    from fishmol.atoms import Atoms
    frame = Atoms(symbs=['Ar'], pos=[[0.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match='no cell'):
        fio.write(str(tmp_path / 'x.lammpstrj'), [frame])


def test_writing_a_rotated_cell_is_refused(tmp_path):
    from fishmol.atoms import Atoms
    frame = Atoms(symbs=['Ar'], pos=[[0.0, 0.0, 0.0]],
                  cell=[[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    with pytest.raises(ValueError, match='not lower triangular'):
        fio.write(str(tmp_path / 'x.lammpstrj'), [frame])
