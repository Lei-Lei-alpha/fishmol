"""Format registry, detection and frame-selection behaviour."""

import os

import pytest

import fishmol.io as fio
from fishmol.io import formats
from conftest import LAMMPS_DATA, LAMMPS_DUMP, XYZ_LEGACY, data


def test_all_builtin_formats_are_registered():
    names = {name for name, _, _, _ in fio.info()}
    assert names == {
        'extxyz', 'cp2k', 'lammps-dump', 'lammps-data',
        'vasp-xdatcar', 'vasp-outcar', 'vasp-xml', 'vasp-poscar',
        'ase-traj',
    }


def test_read_only_formats_are_flagged():
    writable = {name for name, _, _, can_write in fio.info() if can_write}
    assert 'vasp-outcar' not in writable
    assert 'vasp-xml' not in writable
    assert 'cp2k' not in writable
    assert {'extxyz', 'ase-traj', 'lammps-dump', 'lammps-data',
            'vasp-xdatcar', 'vasp-poscar'} <= writable


@pytest.mark.parametrize('path, expected', [
    (XYZ_LEGACY, 'extxyz'),
    (LAMMPS_DUMP, 'lammps-dump'),
    (LAMMPS_DATA, 'lammps-data'),
])
def test_filetype_detects_committed_fixtures(path, expected):
    assert fio.filetype(path) == expected


@pytest.mark.parametrize('name, expected', [
    ('XDATCAR', 'vasp-xdatcar'),
    ('XDATCAR_npt', 'vasp-xdatcar'),
    ('OUTCAR', 'vasp-outcar'),
    ('OUTCAR.run2', 'vasp-outcar'),
    ('vasprun.xml', 'vasp-xml'),
    ('POSCAR', 'vasp-poscar'),
    ('CONTCAR', 'vasp-poscar'),
    ('md.traj', 'ase-traj'),
    ('run.lammpstrj', 'lammps-dump'),
    ('dump.atom', 'lammps-dump'),
    ('traj.xyz', 'extxyz'),
    ('traj.extxyz', 'extxyz'),
])
def test_filetype_by_name_without_reading(name, expected):
    """Extension-less VASP files must be detected from the name alone."""
    assert fio.filetype(name, read=False) == expected


def test_lammps_dump_detected_by_content_despite_odd_name(tmp_path):
    """A dump with an unknown extension is only identifiable by its content."""
    path = tmp_path / 'weird.out'
    path.write_text(
        'ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n1\n'
        'ITEM: BOX BOUNDS pp pp pp\n0 1\n0 1\n0 1\n'
        'ITEM: ATOMS id type x y z\n1 1 0 0 0\n'
    )
    assert fio.filetype(str(path)) == 'lammps-dump'


def test_traj_detected_by_magic_bytes(tmp_path):
    path = tmp_path / 'noext'
    path.write_bytes(b'- of UlmASE-Trajectory  ' + b'\x00' * 32)
    assert fio.filetype(str(path)) == 'ase-traj'


def test_unknown_format_message_lists_known_formats(tmp_path):
    path = tmp_path / 'mystery.qqq'
    path.write_text('not a trajectory\n')
    with pytest.raises(fio.UnknownFormatError, match='known formats'):
        fio.filetype(str(path))


def test_empty_file_is_reported_as_empty(tmp_path):
    path = tmp_path / 'empty.qqq'
    path.write_bytes(b'')
    with pytest.raises(fio.UnknownFormatError, match='Empty file'):
        fio.filetype(str(path))


# ── Frame selection ───────────────────────────────────────────────────────────

@pytest.mark.parametrize('spec, expected', [
    (':', slice(None)),
    ('', slice(None)),
    ('all', slice(None)),
    (None, slice(None)),
    ('-1', -1),
    ('0', 0),
    ('7', 7),
    ('3:10', slice(3, 10)),
    ('3:10:2', slice(3, 10, 2)),
    ('::10', slice(None, None, 10)),
    ('-5:', slice(-5, None)),
])
def test_string2index(spec, expected):
    assert formats.string2index(spec) == expected


@pytest.mark.parametrize('spec', ['a:b', 'x', '1:2:3:4'])
def test_string2index_rejects_nonsense(spec):
    with pytest.raises(ValueError):
        formats.string2index(spec)


def test_as_slice_keeps_negative_one_meaning_last():
    """``slice(-1, 0)`` would be empty, so -1 must become ``slice(-1, None)``."""
    assert formats.as_slice(-1) == slice(-1, None)
    assert formats.as_slice(2) == slice(2, 3)


def test_index2range_rejects_out_of_range_integers():
    with pytest.raises(IndexError, match='out of range'):
        formats.index2range(99, 10)


def test_frame_iterator_builds_only_selected_chunks():
    """The whole point of FrameChunk: unrequested frames are never parsed."""
    built = []

    class Chunk(formats.FrameChunk):
        __slots__ = ('i',)

        def __init__(self, i):
            self.i = i

        def build(self, **kwargs):
            built.append(self.i)
            return self.i

    it = formats.FrameIterator(lambda fd: (Chunk(i) for i in range(1000)))
    assert list(it(None, slice(2, 5))) == [2, 3, 4]
    assert built == [2, 3, 4]

    built.clear()
    assert list(it(None, -1)) == [999]
    assert built == [999]


# ── Extension points ─────────────────────────────────────────────────────────

def test_register_refuses_to_shadow_an_existing_format():
    spec = formats.FormatSpec(name='extxyz', description='clash',
                              module='fishmol.io.extxyz')
    with pytest.raises(ValueError, match='already registered'):
        formats.register(spec)


def test_third_party_format_can_be_registered_and_used(tmp_path, monkeypatch):
    """A plugin needs only a module with iread_<name> plus one register()."""
    import sys
    import types

    from fishmol.atoms import Atoms

    module = types.ModuleType('fake_plugin')

    def iread_fake_fmt(fileobj, index=':', **kwargs):
        yield Atoms(symbs=['He'], pos=[[1.0, 2.0, 3.0]])

    module.iread_fake_fmt = iread_fake_fmt
    monkeypatch.setitem(sys.modules, 'fake_plugin', module)

    spec = formats.FormatSpec(name='fake-fmt', description='test plugin',
                              module='fake_plugin', exts=('.fake',))
    formats.register(spec)
    try:
        path = tmp_path / 'x.fake'
        path.write_text('anything')
        assert fio.filetype(str(path)) == 'fake-fmt'
        frames = fio.read(str(path))
        assert len(frames) == 1
        assert list(frames[0].symbs) == ['He']
    finally:
        formats.registry.pop('fake-fmt', None)


def test_writing_a_read_only_format_explains_why():
    with pytest.raises(fio.UnknownFormatError, match='read-only'):
        formats.get('vasp-outcar').writer()
