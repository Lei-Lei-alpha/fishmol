"""
LAMMPS text dump and data-file reader/writer.

The previous fishmol LAMMPS reader was removed as unreliable; this one fixes
the three things that made it so:

* **Only ``x y z`` was handled.**  A dump can equally carry ``xs ys zs``
  (fractional), ``xu yu zu`` (unwrapped) or ``xsu ysu zsu``, and silently
  reading fractional coordinates as angstrom produces a plausible-looking but
  completely wrong trajectory.  Columns are now dispatched from the
  ``ITEM: ATOMS`` header, including ``vx vy vz``, ``fx fy fz`` and ``q``.
* **Atom types were mapped to elements by guesswork.**  Types are now resolved
  through an explicit priority chain (see :func:`type_map`), and an
  unresolvable type yields ``X<type>`` *with a warning* rather than a silent
  wrong element.
* **The whole file was split in memory.**  Frames are now indexed by byte
  offset and parsed on demand.

Triclinic boxes
---------------

LAMMPS stores a tilted box as a lower-triangular cell plus a bounding box.
For ``ITEM: BOX BOUNDS xy xz yz ...`` the printed bounds are the *expanded*
ones::

    xlo_bound = xlo + min(0, xy, xz, xy+xz)
    xhi_bound = xhi + max(0, xy, xz, xy+xz)
    ylo_bound = ylo + min(0, yz)
    yhi_bound = yhi + max(0, yz)

:func:`construct_cell` inverts that, giving
``a = (lx, 0, 0)``, ``b = (xy, ly, 0)``, ``c = (xz, yz, lz)`` plus the box
origin.  Because ``fishmol.atoms.Atoms`` has no cell-origin concept, the origin
is subtracted from the positions so fractional coordinates stay correct.  The
general-triclinic ``ITEM: BOX BOUNDS abc ...`` variant (LAMMPS >=
patch_17Apr2024), which prints the three vectors plus an origin directly, is
also handled.

Units
-----

A dump file does not record which ``units`` style the run used, so pass
``units='metal'`` (the default), ``'real'``, ``'si'``, ``'cgs'``,
``'electron'``, ``'nano'`` or ``'lj'``.  ``units='raw'`` disables conversion.
See :mod:`fishmol.io.units`.
"""

import glob
import os
import re
import warnings
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np

from fishmol.io import units as _units
from fishmol.io._build import make_atoms, opener
from fishmol.io.formats import (
    FormatSpec,
    FrameChunk,
    FrameIterator,
    index2range,
    register,
    string2index,
)

#: Position column groups, in the order LAMMPS documents them.  The second
#: element says whether the coordinates are fractional.
_POSITION_COLUMNS = (
    (('x', 'y', 'z'), False),
    (('xu', 'yu', 'zu'), False),
    (('xs', 'ys', 'zs'), True),
    (('xsu', 'ysu', 'zsu'), True),
)

_TILT_LABELS = ('xy', 'xz', 'yz')


# ── Box handling ──────────────────────────────────────────────────────────────

def construct_cell(bounds: Sequence[float],
                   tilt: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    """Convert LAMMPS box bounds and tilt factors into a cell plus origin.

    Parameters
    ----------
    bounds : sequence of 6 float
        ``(xlo, xhi, ylo, yhi, zlo, zhi)`` as printed in the dump --- i.e. the
        *expanded* bounds for a tilted box.
    tilt : sequence of 3 float
        ``(xy, xz, yz)``.  Pass zeros for an orthogonal box.

    Returns
    -------
    cell : ndarray, shape (3, 3)
        Lattice vectors as rows: ``(lx, 0, 0)``, ``(xy, ly, 0)``,
        ``(xz, yz, lz)``.
    origin : ndarray, shape (3,)
        Lower corner of the box, to be subtracted from the positions.

    Examples
    --------
    >>> cell, origin = construct_cell([0, 10, 0, 10, 0, 10], [0, 0, 0])
    >>> cell[0, 0], origin.tolist()
    (10.0, [0.0, 0.0, 0.0])
    """
    xlo, xhi, ylo, yhi, zlo, zhi = (float(v) for v in bounds)
    xy, xz, yz = (float(v) for v in tilt)

    lx = (xhi - xlo) - abs(xy) - abs(xz)
    ly = (yhi - ylo) - abs(yz)
    lz = zhi - zlo

    origin = np.array([
        xlo - min(0.0, xy) - min(0.0, xz),
        ylo - min(0.0, yz),
        zlo,
    ])
    cell = np.array([[lx, 0.0, 0.0],
                     [xy, ly, 0.0],
                     [xz, yz, lz]])
    return cell, origin


def _parse_box(header: str, lines: Sequence[str]
               ) -> Tuple[np.ndarray, np.ndarray, Tuple[bool, bool, bool]]:
    """Parse an ``ITEM: BOX BOUNDS`` header plus its three data lines."""
    labels = header.split()[3:]
    data = [ln.split() for ln in lines]

    pbc_flags = labels[-3:] if len(labels) >= 3 else ['pp', 'pp', 'pp']
    pbc = tuple('p' in flag.lower() for flag in pbc_flags)

    # General triclinic (LAMMPS >= patch_17Apr2024): three vectors + origin.
    if labels and labels[0] == 'abc':
        arr = np.asarray([row[:4] for row in data], dtype=float)
        return arr[:, :3], arr[:, 3], pbc

    arr = np.asarray([row[:3] if len(row) > 2 else row[:2] for row in data],
                     dtype=float)
    bounds = arr[:, :2].reshape(-1)

    if arr.shape[1] > 2:
        tilt = arr[:, 2]
        # The header names the tilt factors; reorder to (xy, xz, yz).
        if all(label in labels for label in _TILT_LABELS):
            order = [labels.index(label) for label in _TILT_LABELS]
            tilt = tilt[order]
    else:
        tilt = np.zeros(3)

    cell, origin = construct_cell(bounds, tilt)
    return cell, origin, pbc


# ── Atom type -> chemical symbol ──────────────────────────────────────────────

def read_symbols_file(path: str) -> Dict[int, str]:
    """Read a fishmol ``.symbols`` sidecar.

    The file lists one atom type per line as ``type symbol [atomic_number]``;
    ``#`` starts a comment.  Either a chemical symbol or an atomic number is
    accepted in the second column::

        # type  symbol  atomic_number
        1     Fe      26
        2     H       1

    Parameters
    ----------
    path : str
        Path to the ``.symbols`` file.

    Returns
    -------
    dict
        Maps LAMMPS atom type (int) to chemical symbol.
    """
    from fishmol.data import atomic_numbers, symbol_from_z
    mapping: Dict[int, str] = {}
    with opener(path, 'r') as fd:
        for line in fd:
            text = line.split('#')[0].strip()
            if not text:
                continue
            parts = text.split()
            if len(parts) < 2:
                continue
            try:
                atype = int(parts[0])
            except ValueError:
                continue
            token = parts[1]
            if token in atomic_numbers:
                mapping[atype] = token
            else:
                try:
                    mapping[atype] = symbol_from_z(int(float(token)))
                except ValueError:
                    continue
    return mapping


def read_masses_file(path: str) -> Dict[int, str]:
    """Read a ``.masses`` sidecar (``type mass`` per line) into type -> symbol.

    Each mass is matched to the nearest standard atomic mass; an atomic number
    in the mass column is also accepted, since both conventions occur.
    """
    from fishmol.data import symbol_from_mass, symbol_from_z
    mapping: Dict[int, str] = {}
    with opener(path, 'r') as fd:
        for line in fd:
            text = line.split('#')[0].strip()
            if not text:
                continue
            parts = text.split()
            if len(parts) < 2:
                continue
            try:
                atype = int(parts[0])
                value = float(parts[1])
            except ValueError:
                continue
            symb = symbol_from_mass(value)
            if symb == 'X' and float(value).is_integer():
                symb = symbol_from_z(int(value))
            if symb != 'X':
                mapping[atype] = symb
    return mapping


def _read_log_masses(path: str) -> Dict[int, str]:
    """Extract ``mass <type> <value>`` commands from a ``log.lammps`` file."""
    from fishmol.data import symbol_from_mass
    mapping: Dict[int, str] = {}
    try:
        with opener(path, 'r') as fd:
            for line in fd:
                text = line.split('#')[0].strip()
                if not text.lower().startswith('mass'):
                    continue
                parts = text.split()
                if len(parts) < 3:
                    continue
                try:
                    atype = int(parts[1])
                    value = float(parts[2])
                except ValueError:
                    continue
                symb = symbol_from_mass(value)
                if symb != 'X':
                    mapping[atype] = symb
    except OSError:
        return {}
    return mapping


def type_map(
    dump_path: Optional[str] = None,
    symbol_of_type: Optional[Dict[int, str]] = None,
    specorder: Optional[Sequence[str]] = None,
    data_path: Optional[str] = None,
    symbols_path: Optional[str] = None,
    masses_path: Optional[str] = None,
    log_path: Optional[str] = None,
) -> Dict[int, str]:
    """Build the LAMMPS atom-type to chemical-symbol mapping.

    Sources are merged in increasing priority, so an explicit argument always
    wins over a discovered file:

    1. ``log.lammps`` ``mass`` commands
    2. the ``Masses`` section of a ``.data`` file
    3. a ``.masses`` sidecar
    4. a ``.symbols`` sidecar
    5. *specorder* --- a list of symbols indexed by ``type - 1``
    6. *symbol_of_type* --- an explicit ``{type: symbol}`` dict

    Parameters
    ----------
    dump_path : str, optional
        Dump file whose directory is searched for the sidecars above.
    symbol_of_type : dict, optional
        Explicit mapping; highest priority.
    specorder : sequence of str, optional
        Symbols in LAMMPS type order, as used by ASE's LAMMPS calculators.
    data_path, symbols_path, masses_path, log_path : str, optional
        Explicit sidecar paths, overriding discovery.

    Returns
    -------
    dict
        Maps atom type to chemical symbol.  May be empty, in which case
        :func:`iread_lammps_dump` falls back to ``X<type>`` labels.

    Examples
    --------
    >>> type_map(dump_path='test_lammps/run.lammpstrj')[1]   # doctest: +SKIP
    'Fe'
    """
    mapping: Dict[int, str] = {}

    folder = None
    if dump_path:
        folder = os.path.dirname(os.path.abspath(dump_path))

    def discover_one(*patterns):
        if folder is None:
            return None
        for pat in patterns:
            hits = sorted(glob.glob(os.path.join(folder, pat)))
            if hits:
                return hits[0]
        return None

    log_path = log_path or discover_one('log.lammps*', 'log.*')
    data_path = data_path or discover_one('*.data', '*.lmp', 'data.*')
    masses_path = masses_path or discover_one('*.masses')
    symbols_path = symbols_path or discover_one('*.symbols')

    if log_path and os.path.exists(log_path):
        mapping.update(_read_log_masses(log_path))
    if data_path and os.path.exists(data_path):
        try:
            mapping.update(read_data_masses(data_path))
        except (OSError, ValueError):
            pass
    if masses_path and os.path.exists(masses_path):
        mapping.update(read_masses_file(masses_path))
    if symbols_path and os.path.exists(symbols_path):
        mapping.update(read_symbols_file(symbols_path))
    if specorder:
        mapping.update({i + 1: str(s) for i, s in enumerate(specorder)})
    if symbol_of_type:
        mapping.update({int(k): str(v) for k, v in symbol_of_type.items()})
    return mapping


# ── Dump reading ──────────────────────────────────────────────────────────────

class _DumpChunk(FrameChunk):
    """One dump frame, remembered by the byte offset of its ``ITEM: TIMESTEP``."""

    __slots__ = ('path', 'offset', 'number')

    def __init__(self, path: str, offset: int, number: int) -> None:
        self.path = path
        self.offset = offset
        self.number = number

    def build(self, **kwargs):
        return _read_frame(self.path, self.offset, self.number, **kwargs)


def _ichunks(path: str) -> Iterator[_DumpChunk]:
    """Yield one chunk per ``ITEM: TIMESTEP`` record, reading only headers."""
    number = 0
    with opener(path, 'r') as fd:
        while True:
            offset = fd.tell()
            line = fd.readline()
            if not line:
                return
            if line.startswith('ITEM: TIMESTEP'):
                yield _DumpChunk(path, offset, number)
                number += 1


def _read_frame(path: str, offset: int, number: int,
                symbol_of_type: Optional[Dict[int, str]] = None,
                specorder: Optional[Sequence[str]] = None,
                data_path: Optional[str] = None,
                symbols_path: Optional[str] = None,
                masses_path: Optional[str] = None,
                log_path: Optional[str] = None,
                units: str = 'metal',
                sort_by_id: bool = True,
                cell: Any = None,
                timestep: Optional[float] = None,
                md_timestep: Optional[float] = None,
                basis: str = 'Cartesian',
                _types: Optional[Dict[int, str]] = None,
                _warned: Optional[set] = None,
                _explicit_types: bool = False,
                **kwargs):
    """Parse the dump frame starting at *offset*."""
    from fishmol.data import symbol_from_mass

    raw = (units == 'raw')
    factors = None if raw else _units.lammps_factors(units)

    types = _types
    if types is None:
        types = type_map(
            dump_path=path, symbol_of_type=symbol_of_type, specorder=specorder,
            data_path=data_path, symbols_path=symbols_path,
            masses_path=masses_path, log_path=log_path,
        )

    md_step = None
    natoms = None
    box_cell = None
    origin = np.zeros(3)
    pbc = (True, True, True)
    colnames: List[str] = []
    rows: List[List[str]] = []

    with opener(path, 'r') as fd:
        fd.seek(offset)
        line = fd.readline()
        if not line.startswith('ITEM: TIMESTEP'):
            raise ValueError(
                f"{path!r}: expected 'ITEM: TIMESTEP' at byte {offset}."
            )
        md_step = int(float(fd.readline().split()[0]))

        while True:
            line = fd.readline()
            if not line:
                break
            if line.startswith('ITEM: NUMBER OF ATOMS'):
                natoms = int(fd.readline().split()[0])
            elif line.startswith('ITEM: TIME'):
                fd.readline()                      # dump-level time, unused
            elif line.startswith('ITEM: BOX BOUNDS'):
                box_lines = [fd.readline() for _ in range(3)]
                box_cell, origin, pbc = _parse_box(line, box_lines)
            elif line.startswith('ITEM: ATOMS'):
                colnames = line.split()[2:]
                if natoms is None:
                    raise ValueError(
                        f"{path!r}: frame {number} has 'ITEM: ATOMS' before "
                        "'ITEM: NUMBER OF ATOMS'."
                    )
                for _ in range(natoms):
                    data_line = fd.readline()
                    if not data_line:
                        raise ValueError(
                            f"{path!r}: frame {number} is truncated (expected "
                            f"{natoms} atom lines)."
                        )
                    rows.append(data_line.split())
                break

    if not colnames:
        raise ValueError(f"{path!r}: frame {number} has no 'ITEM: ATOMS' block.")

    col = {name: i for i, name in enumerate(colnames)}

    if sort_by_id and 'id' in col:
        idc = col['id']
        rows.sort(key=lambda r: int(float(r[idc])))

    # -- positions -----------------------------------------------------------
    pos_cols = None
    fractional = False
    for names, is_frac in _POSITION_COLUMNS:
        if all(n in col for n in names):
            pos_cols = [col[n] for n in names]
            fractional = is_frac
            break
    if pos_cols is None:
        raise ValueError(
            f"{path!r}: frame {number} has no position columns. Expected one "
            f"of x/y/z, xu/yu/zu, xs/ys/zs or xsu/ysu/zsu, got: "
            f"{' '.join(colnames)}."
        )
    positions = np.asarray([[r[c] for c in pos_cols] for r in rows], dtype=float)

    def column_block(*names):
        if not all(n in col for n in names):
            return None
        idx = [col[n] for n in names]
        return np.asarray([[r[c] for c in idx] for r in rows], dtype=float)

    velocities = column_block('vx', 'vy', 'vz')
    forces = column_block('fx', 'fy', 'fz')
    charges = column_block('q')

    # -- symbols -------------------------------------------------------------
    # An explicit symbol_of_type=/specorder= from the caller outranks the
    # dump's own 'element'/'mass' columns; see type_map() for the full order.
    if 'element' in col and not _explicit_types:
        symbols = [r[col['element']] for r in rows]
    elif 'mass' in col and not _explicit_types:
        symbols = [symbol_from_mass(float(r[col['mass']])) for r in rows]
    elif 'type' in col:
        warned = _warned if _warned is not None else set()
        symbols = []
        for r in rows:
            atype = int(float(r[col['type']]))
            symb = types.get(atype)
            if symb is None:
                symb = f'X{atype}'
                if atype not in warned:
                    warned.add(atype)
                    warnings.warn(
                        f"LAMMPS atom type {atype} in {os.path.basename(path)} "
                        f"could not be mapped to an element, so it is labelled "
                        f"{symb!r}. Provide symbol_of_type={{{atype}: 'Xx'}}, a "
                        "specorder=, or a .symbols/.masses/.data sidecar.",
                        stacklevel=2,
                    )
            symbols.append(symb)
    else:
        raise ValueError(
            f"{path!r}: frame {number} has no 'element', 'mass' or 'type' "
            f"column, so atom species cannot be determined. Columns: "
            f"{' '.join(colnames)}."
        )

    # -- cell, origin and units ---------------------------------------------
    lattice = box_cell if box_cell is not None else cell

    if fractional:
        parsed_basis = 'Crystal'
        if lattice is None:
            raise ValueError(
                f"{path!r}: frame {number} stores scaled coordinates "
                "(xs/ys/zs) but the file has no box bounds, so they cannot be "
                "converted. Pass cell=..."
            )
    else:
        parsed_basis = 'Cartesian'
        if box_cell is not None:
            positions = positions - origin

    # ITEM: TIMESTEP is an integer *step counter*, not a time, and a dump file
    # records neither the integration step size nor the dump stride.  The two
    # ways to turn the counter into a time are therefore kept distinct:
    #   timestep=     time between *stored frames* (what Trajectory means)
    #   md_timestep=  time per *integration step* (LAMMPS' own dt)
    if timestep is not None:
        timestamp = number * timestep
    elif md_timestep is not None:
        timestamp = md_step * md_timestep
    else:
        timestamp = md_step

    info: Dict[str, Any] = {'frame': number, 'step': md_step,
                            'lammps_units': 'raw' if raw else units}
    if charges is not None:
        info['charges'] = charges.reshape(-1)

    return make_atoms(
        symbols=symbols,
        positions=positions,
        cell=lattice,
        basis=parsed_basis,
        out_basis=basis,
        pbc=pbc,
        forces=forces,
        velocities=velocities,
        timestamp=timestamp,
        info=info,
        factors=None if raw else {**factors, 'time': 1.0},
        source_format='lammps-dump',
        source_units=('raw' if raw else f'LAMMPS {units}'),
    )


_frames = FrameIterator(_ichunks)


def iread_lammps_dump(fileobj, index: Union[str, int, slice] = ':',
                      **kwargs) -> Iterator:
    """Iterate over the frames of a LAMMPS text dump.

    Parameters
    ----------
    fileobj : str
        Path to the dump file (``*.lammpstrj``, ``dump.*``, ...).
    index : str or int or slice, optional
        Frame selection.
    symbol_of_type : dict, optional
        Explicit ``{atom_type: symbol}`` mapping; highest priority.
    specorder : sequence of str, optional
        Symbols in LAMMPS type order (``specorder[type - 1]``).
    data_path, symbols_path, masses_path, log_path : str, optional
        Explicit sidecar paths.  By default the dump's own directory is
        searched; see :func:`type_map` for the priority order.
    units : str, optional
        The run's LAMMPS ``units`` style --- ``'metal'`` (default), ``'real'``,
        ``'si'``, ``'cgs'``, ``'electron'``, ``'nano'`` or ``'lj'``.  A dump
        file does not record this, so set it if the run was not ``metal``.
        ``units='raw'`` disables all conversion.
    sort_by_id : bool, optional
        Sort atoms by their ``id`` column so frames are mutually consistent.
        Default True.  LAMMPS writes atoms in arbitrary order across frames,
        so turning this off will scramble per-atom time series.
    cell : array-like, optional
        Fallback ``(3, 3)`` lattice for dumps written without box bounds.
    timestep : float, optional
        Integration time step in fs.  When given, ``Atoms.timestamp`` becomes
        ``md_step * timestep``.  Otherwise it is the raw ``ITEM: TIMESTEP``
        counter, because a dump file records the step number but not the step
        size, so the elapsed time cannot be derived from the file alone.

    Yields
    ------
    fishmol.atoms.Atoms
        ``info['step']`` holds the LAMMPS timestep counter and
        ``info['charges']`` the ``q`` column when present.

    Examples
    --------
    >>> frames = list(iread_lammps_dump('run.lammpstrj', '::10'))  # doctest: +SKIP
    >>> frames[0].cell.lattice                                     # doctest: +SKIP
    """
    path = os.fspath(fileobj)
    symbol_of_type = kwargs.pop('symbol_of_type', None)
    specorder = kwargs.pop('specorder', None)
    # Resolve the type map and the warned-types set once per read, so a
    # 10 000-frame dump does not re-glob the directory or repeat warnings.
    shared = {
        '_types': type_map(
            dump_path=path,
            symbol_of_type=symbol_of_type,
            specorder=specorder,
            data_path=kwargs.pop('data_path', None),
            symbols_path=kwargs.pop('symbols_path', None),
            masses_path=kwargs.pop('masses_path', None),
            log_path=kwargs.pop('log_path', None),
        ),
        '_warned': set(),
        '_explicit_types': bool(symbol_of_type or specorder),
    }
    yield from _frames(path, index, **shared, **kwargs)


def nframes_lammps_dump(path: str) -> int:
    """Count the frames in a LAMMPS dump without parsing coordinates."""
    return sum(1 for _ in _ichunks(os.fspath(path)))


def discover(folder: str, dump: Optional[str] = None) -> Dict[str, Any]:
    """Locate a LAMMPS dump and its sidecars inside *folder*.

    Parameters
    ----------
    folder : str
        Directory holding LAMMPS output.
    dump : str, optional
        Dump file to use; otherwise the first match is taken.

    Returns
    -------
    dict
        ``{'path': dump_file}`` plus any of ``'data_path'``,
        ``'symbols_path'``, ``'masses_path'``, ``'log_path'`` that exist.
    """
    def first(*patterns):
        for pat in patterns:
            hits = sorted(glob.glob(os.path.join(folder, pat)))
            if hits:
                return hits[0]
        return None

    if dump is None:
        dump = first('*.lammpstrj', '*.dump', 'dump.*', '*.lammpsdump')
    found: Dict[str, Any] = {'path': dump}
    for key, patterns in (
        ('data_path', ('*.data', '*.lmp', 'data.*')),
        ('symbols_path', ('*.symbols',)),
        ('masses_path', ('*.masses',)),
        ('log_path', ('log.lammps*', 'log.*')),
    ):
        hit = first(*patterns)
        if hit:
            found[key] = hit
    return found


# ── Dump writing ──────────────────────────────────────────────────────────────

def _cell_to_bounds(lattice: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Convert a lower-triangular cell back into LAMMPS bounds and tilts."""
    lx, ly, lz = lattice[0, 0], lattice[1, 1], lattice[2, 2]
    xy, xz, yz = lattice[1, 0], lattice[2, 0], lattice[2, 1]
    lo = np.zeros(3)
    bounds = np.array([
        [lo[0] + min(0.0, xy, xz, xy + xz), lo[0] + lx + max(0.0, xy, xz, xy + xz)],
        [lo[1] + min(0.0, yz), lo[1] + ly + max(0.0, yz)],
        [lo[2], lo[2] + lz],
    ])
    return bounds, np.array([xy, xz, yz])


def write_lammps_dump(fileobj, frames, append: bool = False,
                      specorder: Optional[Sequence[str]] = None,
                      units: str = 'metal', precision: int = 10,
                      **kwargs) -> None:
    """Write frames as a LAMMPS text dump.

    The output carries ``id type element x y z`` (plus ``vx vy vz`` /
    ``fx fy fz`` when the frames have them), so it is readable both by
    :func:`iread_lammps_dump` and by OVITO without a type-mapping sidecar.

    Parameters
    ----------
    fileobj : str or file object
        Output path or open text stream.
    frames : iterable of fishmol.atoms.Atoms
        Frames to write.  A non-lower-triangular cell is rejected, since the
        LAMMPS box convention cannot represent it --- rotate the cell first.
    append : bool, optional
        Append rather than truncate.
    specorder : sequence of str, optional
        Fixes the symbol-to-type numbering.  By default types are assigned in
        order of first appearance across all frames.
    units : str, optional
        LAMMPS ``units`` style to write in --- ``'metal'`` (default),
        ``'real'``, ``'si'``, ``'cgs'``, ``'electron'``, ``'nano'`` or
        ``'lj'``.  The frame's canonical A/fs/eV values are converted into that
        style, so the file is self-consistent for a LAMMPS run; read it back
        with the same ``units=``.  ``units='raw'`` writes the numbers
        unconverted.
    precision : int, optional
        Significant digits per value.  Significant digits rather than decimal
        places, because a fixed number of decimals silently rounds away small
        quantities --- a velocity of 1e-3 A/fs written with 8 decimals keeps
        only 5 significant digits.  The default of 10 round-trips every
        column to better than 1e-9 relative.

    Raises
    ------
    ValueError
        If a frame has no cell, or a cell that is not lower triangular.
    """
    factors = None if units == 'raw' else _units.lammps_factors(units)
    fmt = '%%.%dg' % precision
    frames = list(frames)
    if specorder is None:
        seen: List[str] = []
        for frame in frames:
            for symb in frame.symbs:
                if symb not in seen:
                    seen.append(symb)
        specorder = seen
    type_of = {symb: i + 1 for i, symb in enumerate(specorder)}

    mode = 'a' if append else 'w'
    with opener(fileobj, mode) as fd:
        for i, frame in enumerate(frames):
            lattice = getattr(frame.cell, 'lattice', None)
            if lattice is None:
                raise ValueError(
                    f"Frame {i} has no cell, but a LAMMPS dump must declare "
                    "box bounds. Attach a cell first."
                )
            lattice = np.asarray(lattice, dtype=float)
            upper = abs(lattice[0, 1]) + abs(lattice[0, 2]) + abs(lattice[1, 2])
            if upper > 1e-8 * max(1.0, float(np.abs(lattice).max())):
                raise ValueError(
                    f"Frame {i} has a cell that is not lower triangular, which "
                    "the LAMMPS box convention cannot express:\n"
                    f"{lattice}\nRotate the cell so that a is along x and b "
                    "lies in the xy plane first."
                )
            if factors:
                lattice = lattice / factors.get('length', 1.0)
            bounds, tilt = _cell_to_bounds(lattice)

            step = frame.info.get('step')
            if step is None:
                step = int(frame.timestamp) if frame.timestamp is not None else i

            fd.write('ITEM: TIMESTEP\n%d\n' % step)
            fd.write('ITEM: NUMBER OF ATOMS\n%d\n' % len(frame.symbs))
            pbc = ' '.join('pp' if p else 'ff' for p in frame.pbc)
            fd.write(f'ITEM: BOX BOUNDS xy xz yz {pbc}\n')
            for row, t in zip(bounds, tilt):
                fd.write(f'{row[0]:.10e} {row[1]:.10e} {t:.10e}\n')

            cols = ['id', 'type', 'element', 'x', 'y', 'z']
            if frame.velocities is not None:
                cols += ['vx', 'vy', 'vz']
            if frame.forces is not None:
                cols += ['fx', 'fy', 'fz']
            fd.write('ITEM: ATOMS %s\n' % ' '.join(cols))

            pos = np.asarray(frame.to_cart().pos, dtype=float)
            vel = frame.velocities
            frc = frame.forces
            if factors:
                # Canonical A/fs/eV -> the requested LAMMPS style, so that
                # reading the file back with the same units= is lossless.
                pos = pos / factors.get('length', 1.0)
                if vel is not None:
                    vel = np.asarray(vel, dtype=float) / factors.get('velocity', 1.0)
                if frc is not None:
                    frc = np.asarray(frc, dtype=float) / factors.get('force', 1.0)
            for j, symb in enumerate(frame.symbs):
                parts = [str(j + 1), str(type_of.get(symb, 1)), str(symb)]
                parts += [fmt % v for v in pos[j]]
                if vel is not None:
                    parts += [fmt % v for v in np.asarray(vel)[j]]
                if frc is not None:
                    parts += [fmt % v for v in np.asarray(frc)[j]]
                fd.write(' '.join(parts) + '\n')


# ── Data files ────────────────────────────────────────────────────────────────

_SECTION_RE = re.compile(
    r'^(Atoms|Velocities|Masses|Charges|Bonds|Angles|Dihedrals|Impropers|'
    r'Ellipsoids|Lines|Triangles|Bodies|[A-Za-z]+\s+Coeffs)\b'
)


def _data_sections(lines: Sequence[str]) -> Dict[str, Tuple[str, List[str]]]:
    """Split a LAMMPS data file into ``{section: (comment, body_lines)}``."""
    sections: Dict[str, Tuple[str, List[str]]] = {}
    current: Optional[str] = None
    body: List[str] = []
    comment = ''
    for line in lines:
        match = _SECTION_RE.match(line.strip())
        if match:
            if current is not None:
                sections[current] = (comment, body)
            current = match.group(1)
            rest = line.strip()[len(current):]
            comment = rest.split('#', 1)[1].strip() if '#' in rest else ''
            body = []
            continue
        if current is not None:
            text = line.split('#')[0].strip()
            if text:
                body.append(text)
    if current is not None:
        sections[current] = (comment, body)
    return sections


def read_data_masses(path: str) -> Dict[int, str]:
    """Read the ``Masses`` section of a LAMMPS data file as type -> symbol.

    Returns an empty dict when the file has no ``Masses`` section --- common
    for data files written by ASE with ``atom_style atomic``.
    """
    from fishmol.data import symbol_from_mass
    with opener(path, 'r') as fd:
        lines = fd.read().splitlines()
    sections = _data_sections(lines)
    if 'Masses' not in sections:
        return {}
    mapping: Dict[int, str] = {}
    for row in sections['Masses'][1]:
        parts = row.split()
        if len(parts) < 2:
            continue
        try:
            atype, mass = int(parts[0]), float(parts[1])
        except ValueError:
            continue
        symb = symbol_from_mass(mass)
        if symb != 'X':
            mapping[atype] = symb
    return mapping


def iread_lammps_data(fileobj, index: Union[str, int, slice] = ':',
                      symbol_of_type: Optional[Dict[int, str]] = None,
                      specorder: Optional[Sequence[str]] = None,
                      atom_style: Optional[str] = None,
                      units: str = 'metal',
                      sort_by_id: bool = True,
                      **kwargs) -> Iterator:
    """Read a LAMMPS data file as a single-frame "trajectory".

    Parameters
    ----------
    fileobj : str
        Path to the ``.data`` file.
    index : str or int or slice, optional
        Frame selection.  A data file holds one structure, so only ``0``,
        ``-1`` and slices covering index 0 select anything; anything else
        raises ``IndexError`` rather than quietly returning the single frame.
    symbol_of_type : dict, optional
        Explicit ``{atom_type: symbol}`` mapping.  Needed when the file has no
        ``Masses`` section (ASE writes ``atom_style atomic`` without one).
    specorder : sequence of str, optional
        Symbols in LAMMPS type order.
    atom_style : {'atomic', 'charge', 'full', 'molecular'}, optional
        Column layout of the ``Atoms`` section.  Taken from the ``# style``
        comment after ``Atoms`` when present, else guessed from the column
        count.
    units : str, optional
        LAMMPS units style, or ``'raw'``.
    sort_by_id : bool, optional
        Sort by atom id.  Default True.

    Yields
    ------
    fishmol.atoms.Atoms
        A single frame.

    Examples
    --------
    >>> atoms = next(iread_lammps_data('system.data'))   # doctest: +SKIP
    """
    path = os.fspath(fileobj)
    with opener(path, 'r') as fd:
        lines = fd.read().splitlines()

    box = {'xlo': 0.0, 'xhi': 0.0, 'ylo': 0.0, 'yhi': 0.0, 'zlo': 0.0,
           'zhi': 0.0, 'xy': 0.0, 'xz': 0.0, 'yz': 0.0}
    for line in lines:
        text = line.split('#')[0].strip()
        if not text:
            continue
        parts = text.split()
        if len(parts) >= 4 and parts[2:4] == ['xlo', 'xhi']:
            box['xlo'], box['xhi'] = float(parts[0]), float(parts[1])
        elif len(parts) >= 4 and parts[2:4] == ['ylo', 'yhi']:
            box['ylo'], box['yhi'] = float(parts[0]), float(parts[1])
        elif len(parts) >= 4 and parts[2:4] == ['zlo', 'zhi']:
            box['zlo'], box['zhi'] = float(parts[0]), float(parts[1])
        elif len(parts) >= 6 and parts[3:6] == ['xy', 'xz', 'yz']:
            box['xy'], box['xz'], box['yz'] = (float(parts[0]), float(parts[1]),
                                               float(parts[2]))

    lattice = np.array([
        [box['xhi'] - box['xlo'], 0.0, 0.0],
        [box['xy'], box['yhi'] - box['ylo'], 0.0],
        [box['xz'], box['yz'], box['zhi'] - box['zlo']],
    ])
    origin = np.array([box['xlo'], box['ylo'], box['zlo']])

    sections = _data_sections(lines)
    if 'Atoms' not in sections:
        raise ValueError(f"{path!r} has no 'Atoms' section.")
    style_comment, atom_rows = sections['Atoms']
    if atom_style is None:
        atom_style = style_comment.split()[0] if style_comment else None

    # Column index of x within an Atoms row, per atom_style.
    style_offsets = {'atomic': 2, 'charge': 3, 'molecular': 3, 'full': 4,
                     'sphere': 4, 'bond': 3, 'angle': 3}
    ncols = len(atom_rows[0].split()) if atom_rows else 0
    if atom_style in style_offsets:
        xcol = style_offsets[atom_style]
    elif ncols >= 7:
        xcol = 4                                   # full-like
    else:
        xcol = 2                                   # atomic-like
    if xcol + 3 > ncols:
        xcol = max(0, ncols - 3)

    types = type_map(dump_path=path, symbol_of_type=symbol_of_type,
                     specorder=specorder, data_path=path)

    parsed = []
    for row in atom_rows:
        parts = row.split()
        parsed.append((int(float(parts[0])), int(float(parts[1])),
                       [float(v) for v in parts[xcol:xcol + 3]]))
    if sort_by_id:
        parsed.sort(key=lambda t: t[0])

    ids = [p[0] for p in parsed]
    symbols = []
    for _, atype, _pos in parsed:
        symb = types.get(atype)
        if symb is None:
            symb = f'X{atype}'
            warnings.warn(
                f"LAMMPS atom type {atype} in {os.path.basename(path)} could "
                f"not be mapped to an element, so it is labelled {symb!r}. "
                f"Provide symbol_of_type= or specorder=.",
                stacklevel=2,
            )
        symbols.append(symb)
    positions = np.asarray([p[2] for p in parsed], dtype=float) - origin

    velocities = None
    if 'Velocities' in sections:
        vel_by_id = {}
        for row in sections['Velocities'][1]:
            parts = row.split()
            if len(parts) >= 4:
                vel_by_id[int(float(parts[0]))] = [float(v) for v in parts[1:4]]
        if vel_by_id:
            velocities = np.asarray([vel_by_id.get(i, [0.0, 0.0, 0.0])
                                     for i in ids], dtype=float)

    raw = (units == 'raw')
    factors = None if raw else _units.lammps_factors(units)

    for _ in index2range(string2index(index), 1):
        yield make_atoms(
            symbols=symbols,
            positions=positions,
            cell=lattice,
            pbc=(1, 1, 1),
            velocities=velocities,
            info={'frame': 0, 'atom_style': atom_style or 'unknown',
                  'lammps_units': 'raw' if raw else units},
            factors=None if raw else {**factors, 'time': 1.0},
            source_format='lammps-data',
            source_units=('raw' if raw else f'LAMMPS {units}'),
        )


def write_lammps_data(fileobj, frames, specorder: Optional[Sequence[str]] = None,
                      atom_style: str = 'atomic', units: str = 'metal',
                      precision: int = 10, **kwargs) -> None:
    """Write the first frame of *frames* as a LAMMPS data file.

    Parameters
    ----------
    fileobj : str or file object
        Output path or open text stream.
    frames : fishmol.atoms.Atoms or iterable of Atoms
        Only the first frame is written --- a data file holds one structure.
    specorder : sequence of str, optional
        Fixes the symbol-to-type numbering; default is order of appearance.
    atom_style : {'atomic', 'charge'}, optional
        Column layout of the ``Atoms`` section.
    units : str, optional
        LAMMPS ``units`` style to write in; see :func:`write_lammps_dump`.
        ``units='raw'`` writes the numbers unconverted.
    precision : int, optional
        Significant digits per value (see :func:`write_lammps_dump`).

    Raises
    ------
    ValueError
        If the frame has no cell, or a cell that is not lower triangular.
    """
    from fishmol.data import elements

    factors = None if units == 'raw' else _units.lammps_factors(units)

    frames = list(frames)
    if not frames:
        raise ValueError("write_lammps_data() got no frames to write.")
    frame = frames[0]

    lattice = getattr(frame.cell, 'lattice', None)
    if lattice is None:
        raise ValueError(
            "A LAMMPS data file must declare a box, but this frame has no "
            "cell. Attach a cell first."
        )
    lattice = np.asarray(lattice, dtype=float)
    upper = abs(lattice[0, 1]) + abs(lattice[0, 2]) + abs(lattice[1, 2])
    if upper > 1e-8 * max(1.0, float(np.abs(lattice).max())):
        raise ValueError(
            "This frame's cell is not lower triangular, which the LAMMPS box "
            f"convention cannot express:\n{lattice}\nRotate the cell so that a "
            "is along x and b lies in the xy plane first."
        )

    if specorder is None:
        specorder = []
        for symb in frame.symbs:
            if symb not in specorder:
                specorder.append(symb)
    type_of = {symb: i + 1 for i, symb in enumerate(specorder)}

    fmt = '%%.%dg' % precision
    pos = np.asarray(frame.to_cart().pos, dtype=float)
    vel = frame.velocities
    if factors:
        lattice = lattice / factors.get('length', 1.0)
        pos = pos / factors.get('length', 1.0)
        if vel is not None:
            vel = np.asarray(vel, dtype=float) / factors.get('velocity', 1.0)
        mass_scale = factors.get('mass', 1.0)
    else:
        mass_scale = 1.0

    with opener(fileobj, 'w') as fd:
        fd.write('(written by fishmol)\n\n')
        fd.write('%d atoms\n' % len(frame.symbs))
        fd.write('%d atom types\n\n' % len(specorder))
        fd.write('0.0 %.12g xlo xhi\n' % lattice[0, 0])
        fd.write('0.0 %.12g ylo yhi\n' % lattice[1, 1])
        fd.write('0.0 %.12g zlo zhi\n' % lattice[2, 2])
        fd.write('%.12g %.12g %.12g xy xz yz\n\n'
                 % (lattice[1, 0], lattice[2, 0], lattice[2, 1]))

        fd.write('Masses\n\n')
        for symb in specorder:
            fd.write('%d %.6f # %s\n'
                     % (type_of[symb], elements.get(symb, 1.0) / mass_scale,
                        symb))
        fd.write('\n')

        fd.write(f'Atoms # {atom_style}\n\n')
        for j, symb in enumerate(frame.symbs):
            parts = [str(j + 1), str(type_of[symb])]
            if atom_style == 'charge':
                parts.append('0.0')
            parts += [fmt % v for v in pos[j]]
            fd.write(' '.join(parts) + f' # {symb}\n')

        if vel is not None:
            fd.write('\nVelocities\n\n')
            vel = np.asarray(vel, dtype=float)
            for j in range(len(frame.symbs)):
                fd.write(' '.join([str(j + 1)] + [fmt % v for v in vel[j]])
                         + '\n')


register(FormatSpec(
    name='lammps-dump',
    description='LAMMPS text dump trajectory',
    module='fishmol.io.lammps',
    exts=('.lammpstrj', '.lammpsdump'),
    globs=('dump.*', '*.dump'),
    magic_regex=rb'.*?^ITEM: TIMESTEP\s*$',
    multi=True,
    can_write=True,
))

register(FormatSpec(
    name='lammps-data',
    description='LAMMPS data file (single structure)',
    module='fishmol.io.lammps',
    exts=('.data', '.lmp'),
    globs=('data.*',),
    multi=False,
    can_write=True,
))
