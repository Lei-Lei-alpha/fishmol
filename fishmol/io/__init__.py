"""
Extensible trajectory I/O for fishmol.

Reading and writing is dispatched through a small plugin registry, so support
for a new MD format is additive: write one module exposing an ``iread_<name>``
generator, register a :class:`~fishmol.io.formats.FormatSpec`, and
:func:`read` / :func:`write` / :class:`fishmol.trj.Trajectory` pick it up.

Formats shipped with fishmol
----------------------------

=================  ====  =====  =========================================
format name        read  write  typical filenames
=================  ====  =====  =========================================
``extxyz``         yes   yes    ``*.xyz``, ``*.extxyz``
``cp2k``           yes   no     a CP2K run folder, ``*-pos-1.xyz``
``lammps-dump``    yes   yes    ``*.lammpstrj``, ``dump.*``
``lammps-data``    yes   yes    ``*.data``
``vasp-xdatcar``   yes   yes    ``XDATCAR``
``vasp-poscar``    yes   yes    ``POSCAR``, ``CONTCAR``
``vasp-outcar``    yes   no     ``OUTCAR``
``vasp-xml``       yes   no     ``vasprun.xml``
``ase-traj``       yes   yes    ``*.traj``
=================  ====  =====  =========================================

Units
-----

Every reader returns frames in canonical fishmol units --- angstrom,
femtosecond, eV, eV/A, A/fs --- regardless of what the source file used, and
records the original system in ``Atoms.info['source_units']``.  Pass
``units='raw'`` to get the file's own numbers back untouched.  See
:mod:`fishmol.io.units`.

Coordinates
-----------

Readers return **Cartesian** positions by default, even for formats that store
fractional ones (``XDATCAR``, ``vasprun.xml``, ``Direct`` POSCARs, LAMMPS
``xs/ys/zs`` dumps).  Much of fishmol reads ``Atoms.pos`` directly ---
``calc_com``, the MSD and VRD paths, the dimer centre-of-mass criteria --- so a
fractional frame would silently mix bases.  Pass ``basis='crystal'`` to any
reader to keep the fractional coordinates; ``frame.to_crys()`` /
``frame.to_cart()`` convert either way afterwards.

Time
----

``timestep`` means the same thing in every reader: the **time between stored
frames**, in fs, used when the source carries no time of its own.  LAMMPS
dumps record an integration-step *counter* rather than a time, so they also
accept ``md_timestep`` (fs per integration step); without either,
``Atoms.timestamp`` is the raw counter.

Examples
--------
>>> import fishmol.io as fio
>>> frames = fio.read('dump.lammpstrj', '::10')        # doctest: +SKIP
>>> fio.write('out.traj', frames)                      # doctest: +SKIP
>>> for frame in fio.iread('XDATCAR'):                  # doctest: +SKIP
...     ...                                             # streams, never loads all
"""

import glob
import os
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

from fishmol.io import units
# Re-exported so that format plugins can be written against fishmol.io alone.
from fishmol.io.formats import (  # noqa: F401
    FormatSpec,
    FrameChunk,
    FrameIterator,
    UnknownFormatError,
    as_slice,
    get,
    index2range,
    load_entry_points,
    register,
    registry,
    string2index,
    wants_list,
)
from fishmol.io.formats import filetype as _filetype

__all__ = [
    'read', 'iread', 'write', 'filetype', 'info', 'nframes',
    'sniff_run_folder',
    'FormatSpec', 'register', 'registry', 'get', 'UnknownFormatError',
    'string2index', 'units',
    # backward-compatible helpers
    'read_extxyz', 'write_extxyz', 'read_trajectory_files',
]

#: Format modules imported when the registry is first populated.  Each one
#: calls :func:`~fishmol.io.formats.register` at import time.
_BUILTIN_MODULES = (
    'fishmol.io.extxyz',
    'fishmol.io.cp2k',
    'fishmol.io.lammps',
    'fishmol.io.vasp',
    'fishmol.io.asetraj',
)

_loaded = False


def _ensure_formats() -> None:
    """Import the built-in format modules and any third-party plugins once."""
    global _loaded
    if _loaded:
        return
    _loaded = True
    import importlib
    for name in _BUILTIN_MODULES:
        try:
            importlib.import_module(name)
        except ImportError:                       # pragma: no cover
            # A built-in format whose optional dependency is missing simply
            # stays unregistered rather than breaking every other format.
            continue
    load_entry_points()


def info() -> List[Tuple[str, str, bool, bool]]:
    """List the registered formats.

    Returns
    -------
    list of tuple
        ``(name, description, can_read, can_write)``, one per format.

    Examples
    --------
    >>> for name, desc, r, w in info():                 # doctest: +SKIP
    ...     print(f'{name:16s} {"rw"[: 1 + w]:3s} {desc}')
    """
    _ensure_formats()
    out = []
    for spec in registry.values():
        out.append((spec.name, spec.description, True, spec.can_write))
    return out


def filetype(path: Union[str, os.PathLike], read: bool = True) -> str:
    """Guess the trajectory format of *path*.

    Thin wrapper around :func:`fishmol.io.formats.filetype` that makes sure the
    built-in formats are registered first.

    Parameters
    ----------
    path : str or path-like
        File or run-folder path.
    read : bool, optional
        Allow content sniffing.  Pass False for a file that does not exist yet.

    Returns
    -------
    str
        A registered format name.
    """
    _ensure_formats()
    return _filetype(os.fspath(path), read=read)


# ── Run-folder discovery ──────────────────────────────────────────────────────

def sniff_run_folder(path: str) -> Optional[Tuple[str, Dict[str, Any]]]:
    """Identify a simulation output directory and locate its sidecar files.

    Probed in order: CP2K, LAMMPS, VASP.  This is what lets
    ``Trajectory(data="my_run/")`` work without naming any file.

    Parameters
    ----------
    path : str
        Directory to inspect.

    Returns
    -------
    tuple or None
        ``(format_name, kwargs)`` where *kwargs* holds the discovered paths to
        pass to the reader (``'path'`` plus any sidecars), or ``None`` when
        nothing recognisable is found.

    Examples
    --------
    >>> sniff_run_folder('test_lammps')              # doctest: +SKIP
    ('lammps-dump', {'path': 'test_lammps/run_npt.lammpstrj', ...})
    """
    def find(*patterns):
        hits = []
        for pat in patterns:
            hits.extend(sorted(glob.glob(os.path.join(path, pat))))
        return hits

    # -- CP2K: positions file plus optional .cell/.frc/.vel siblings ----------
    pos = find('*-pos-1.xyz', '*-pos-*.xyz', '*pos*.xyz')
    cells = find('*.cell')
    if pos or (cells and find('*.xyz')):
        from fishmol.io.cp2k import discover
        found = discover(path)
        if found is not None:
            return 'cp2k', found

    # -- LAMMPS: a text dump plus optional .data/.symbols/.masses ------------
    dumps = find('*.lammpstrj', '*.dump', 'dump.*', '*.lammpsdump')
    if dumps:
        from fishmol.io.lammps import discover
        return 'lammps-dump', discover(path, dumps[0])

    # -- VASP: XDATCAR preferred (a real trajectory), then OUTCAR, then xml --
    for pattern, fmt in (('*XDATCAR*', 'vasp-xdatcar'),
                         ('*OUTCAR*', 'vasp-outcar'),
                         ('vasprun*.xml', 'vasp-xml'),
                         ('*CONTCAR*', 'vasp-poscar'),
                         ('*POSCAR*', 'vasp-poscar')):
        hits = find(pattern)
        if hits:
            return fmt, {'path': hits[0]}

    # -- plain extended XYZ --------------------------------------------------
    xyz = [f for f in find('*.extxyz', '*.xyz')
           if not f.endswith(('frc-1.xyz', 'vel-1.xyz'))]
    if xyz:
        return 'extxyz', {'path': xyz[0]}

    return None


# ── Public read / write API ───────────────────────────────────────────────────

def _is_path(obj) -> bool:
    """True when *obj* is a filesystem path rather than an open stream."""
    return isinstance(obj, (str, bytes, os.PathLike))


def _resolve(path, format: Optional[str]) -> Tuple[FormatSpec, Dict[str, Any]]:
    """Return the :class:`FormatSpec` for *path* plus discovered sidecar kwargs."""
    _ensure_formats()
    if not _is_path(path):
        # An already-open stream: we can only dispatch if told the format, or
        # if the object carries a usable filename.
        if format is not None:
            return get(format), {}
        name = getattr(path, 'name', None)
        if not _is_path(name):
            raise UnknownFormatError(
                "Reading from an open file object requires format='...', "
                "because the trajectory format cannot be guessed without a "
                "filename."
            )
        return get(_filetype(os.fspath(name), read=False)), {}
    path = os.fspath(path)
    extra: Dict[str, Any] = {}
    if format is None:
        if os.path.isdir(path):
            found = sniff_run_folder(path)
            if found is None:
                raise UnknownFormatError(
                    f"{path!r} is a directory but holds no recognisable CP2K, "
                    "LAMMPS or VASP output."
                )
            format, extra = found
        else:
            format = _filetype(path)
    elif os.path.isdir(path):
        found = sniff_run_folder(path)
        if found is not None and found[0] == format:
            extra = found[1]
    return get(format), extra


def iread(path, index: Union[str, int, slice] = ':',
          format: Optional[str] = None, **kwargs) -> Iterator:
    """Stream the frames of a trajectory, one at a time.

    Frames are parsed on demand, so this is the memory-cheap way to walk a
    large dump.

    Parameters
    ----------
    path : str or path-like
        Trajectory file, or a simulation run directory.
    index : str or int or slice, optional
        Frame selection --- ``':'`` for all (default), ``-1`` for the last,
        ``'100:200:5'`` for a strided range.
    format : str, optional
        Force a format instead of auto-detecting it.  See :func:`info` for the
        available names.
    **kwargs
        Passed to the format reader.  Widely supported: ``cell`` (fallback
        lattice), ``timestep`` (fs), ``units`` (``'auto'`` or ``'raw'``).
        Format-specific ones are documented on each ``iread_*`` function.

    Yields
    ------
    fishmol.atoms.Atoms

    Examples
    --------
    >>> for frame in iread('big.lammpstrj', '::1000'):   # doctest: +SKIP
    ...     print(frame.timestamp)
    """
    spec, extra = _resolve(path, format)
    extra = dict(extra)
    target = extra.pop('path', os.fspath(path) if _is_path(path) else path)
    extra.update(kwargs)
    yield from spec.reader()(target, index, **extra)


def read(path, index: Union[str, int, slice] = ':',
         format: Optional[str] = None, **kwargs):
    """Read a trajectory into memory.

    Parameters
    ----------
    path, index, format, **kwargs
        As for :func:`iread`.

    Returns
    -------
    list of fishmol.atoms.Atoms or fishmol.atoms.Atoms
        A list for slice-like selections (including the default ``':'``), and a
        single frame when *index* is an integer --- matching ASE's convention.

    Examples
    --------
    >>> frames = read('traj.xyz')            # doctest: +SKIP
    >>> last = read('traj.xyz', -1)          # doctest: +SKIP
    """
    frames = list(iread(path, index, format=format, **kwargs))
    if wants_list(index):
        return frames
    if not frames:
        raise IndexError(f"No frame selected by index {index!r} in {path!r}.")
    return frames[0]


def write(path, frames, format: Optional[str] = None, **kwargs) -> None:
    """Write frames to a trajectory file.

    Parameters
    ----------
    path : str or path-like
        Output path.  The format is taken from the name unless *format* is
        given.
    frames : fishmol.atoms.Atoms or iterable of Atoms
        Frame(s) to write.
    format : str, optional
        Force an output format.
    **kwargs
        Passed to the format writer (e.g. ``timestep``, ``precision``,
        ``append``, ``symbol_of_type``).

    Raises
    ------
    UnknownFormatError
        If the format cannot be determined, or is read-only (``vasp-outcar``
        and ``vasp-xml`` are VASP *output* formats and cannot be written).

    Examples
    --------
    >>> write('out.extxyz', frames)                       # doctest: +SKIP
    >>> write('out.traj', frames)                         # doctest: +SKIP
    >>> write('POSCAR', frames[-1], format='vasp-poscar') # doctest: +SKIP
    """
    _ensure_formats()
    from fishmol.atoms import Atoms
    if isinstance(frames, Atoms):
        frames = [frames]
    if _is_path(path):
        path = os.fspath(path)
        if format is None:
            format = _filetype(path, read=os.path.isfile(path))
    elif format is None:
        name = getattr(path, 'name', None)
        if not _is_path(name):
            raise UnknownFormatError(
                "Writing to an open file object requires format='...', "
                "because the output format cannot be guessed without a "
                "filename."
            )
        format = _filetype(os.fspath(name), read=False)
    spec = get(format)
    spec.writer()(path, frames, **kwargs)


# ── Backward-compatible helpers ───────────────────────────────────────────────
#
# These keep the exact signatures and (natoms, nframes, frames) return shape
# that fishmol.trj and the documentation notebooks have always used.

def read_extxyz(path, index: Union[str, int, slice] = ':',
                timestep: Optional[float] = None,
                cell: Any = None, **kwargs) -> Tuple[int, int, list]:
    """Read an extended XYZ trajectory.

    Retained for backward compatibility; :func:`read` is the general entry
    point.

    Parameters
    ----------
    path : str
        Path to the ``.xyz`` / ``.extxyz`` file.
    index : str or int or slice, optional
        Frame selection.
    timestep : float, optional
        Nominal time step between frames in fs, used when the file carries no
        per-frame time.
    cell : array-like, optional
        Fallback ``(3, 3)`` lattice for files without a per-frame cell.

    Returns
    -------
    natoms : int
        Atoms per frame.
    nframes : int
        Number of frames returned.
    frames : list of fishmol.atoms.Atoms
    """
    frames = list(iread(path, index, format='extxyz', timestep=timestep,
                        cell=cell, **kwargs))
    natoms = len(frames[0]) if frames else 0
    return natoms, len(frames), frames


def write_extxyz(frames, filename: str, natoms: Optional[int] = None,
                 timestep: Optional[float] = None, **kwargs) -> None:
    """Write frames to an extended XYZ file, never overwriting an existing one.

    Retained for backward compatibility with :meth:`fishmol.trj.Trajectory.write`.
    If *filename* exists, a ``-1``, ``-2``, ... suffix is appended and the
    chosen name is printed.

    Parameters
    ----------
    frames : list of fishmol.atoms.Atoms
        Frames to write, in order.
    filename : str
        Output path.
    natoms : int, optional
        Ignored; the atom count is taken from each frame.  Accepted so old
        call sites keep working.
    timestep : float, optional
        Used for ``time=`` when a frame has no timestamp.
    """
    from fishmol.io.extxyz import write_extxyz as _write
    filename = unique_path(filename)
    _write(filename, frames, timestep=timestep, **kwargs)


def unique_path(filename: str) -> str:
    """Return *filename*, or the first free ``name-N.ext`` variant.

    Protects existing trajectory files from being silently overwritten; prints
    a notice when a different name is used.
    """
    if not os.path.exists(filename):
        return filename
    base, ext = os.path.splitext(filename)
    counter = 1
    candidate = f'{base}-{counter}{ext}'
    while os.path.exists(candidate):
        counter += 1
        candidate = f'{base}-{counter}{ext}'
    print(f'File already exists — output written to {candidate!r}')
    return candidate


def read_trajectory_files(
    path: str,
    index: Union[str, int, slice] = ':',
    timestep: Optional[float] = None,
    cell: Any = None,
    cell_path: Optional[str] = None,
    frc_path: Optional[str] = None,
    vel_path: Optional[str] = None,
    format: Optional[str] = None,
    **kwargs,
) -> Tuple[int, int, list]:
    """Read a trajectory from a file or a simulation run folder.

    The format is detected automatically, so this accepts extended XYZ, CP2K
    runs, LAMMPS dumps, VASP ``XDATCAR``/``OUTCAR``/``vasprun.xml`` and ASE
    ``.traj`` files, as well as a directory holding any of those.

    Parameters
    ----------
    path : str
        Trajectory file or run directory.
    index : str or int or slice, optional
        Frame selection.
    timestep : float, optional
        Nominal time step between frames in fs, used when the source carries
        no per-frame time.
    cell : array-like, optional
        Fallback ``(3, 3)`` lattice for formats that may omit it.
    cell_path, frc_path, vel_path : str, optional
        Explicit CP2K sidecar paths, overriding folder discovery.
    format : str, optional
        Force a format instead of auto-detecting.
    **kwargs
        Forwarded to the format reader.

    Returns
    -------
    natoms : int
        Atoms in the first returned frame.
    nframes : int
        Number of frames returned.
    frames : list of fishmol.atoms.Atoms
    """
    if cell_path is not None:
        kwargs['cell_path'] = cell_path
    if frc_path is not None:
        kwargs['frc_path'] = frc_path
    if vel_path is not None:
        kwargs['vel_path'] = vel_path

    spec, extra = _resolve(path, format)
    # Only hand sidecar kwargs to readers that accept them.
    if spec.name != 'cp2k':
        for key in ('cell_path', 'frc_path', 'vel_path'):
            kwargs.pop(key, None)

    frames = list(iread(path, index, format=spec.name, timestep=timestep,
                        cell=cell, **kwargs))
    natoms = len(frames[0]) if frames else 0
    return natoms, len(frames), frames


def nframes(path, format: Optional[str] = None) -> int:
    """Count the frames in a trajectory without parsing their coordinates.

    Falls back to a full read for formats that cannot answer cheaply.

    Parameters
    ----------
    path : str or path-like
        Trajectory file or run directory.
    format : str, optional
        Force a format instead of auto-detecting.

    Returns
    -------
    int

    Examples
    --------
    >>> nframes('big.lammpstrj')                 # doctest: +SKIP
    250000
    """
    spec, extra = _resolve(path, format)
    target = dict(extra).get('path', os.fspath(path) if _is_path(path) else path)
    module = spec.load_module()
    counter = getattr(module, 'nframes_' + spec.name.replace('-', '_'), None)
    if counter is not None:
        return counter(target)
    return sum(1 for _ in iread(path, ':', format=spec.name))
