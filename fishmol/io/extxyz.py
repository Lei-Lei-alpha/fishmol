"""
Extended XYZ reader and writer.

Three comment-line dialects are understood, because all three occur in files
fishmol has to read --- including files fishmol itself wrote:

1. **ASE / OVITO standard**::

       Lattice="a1x a1y a1z a2x ... a3z" Properties=species:S:1:pos:R:3 energy=-1.5

   The nine ``Lattice`` numbers are the lattice vectors in row-major order, so
   ``reshape(3, 3)`` gives the vectors as rows.  (ASE stores them column-major
   and then transposes, which cancels out to the same thing --- see
   ``ase/io/extxyz.py``.  :func:`parse_comment` is pinned by a test so this
   cannot silently flip.)

2. **CP2K**::

        i =        0, time =        0.000, E =     -2597.9532179882

   Commas act as separators, ``time`` is in fs and ``E`` is in Hartree.

3. **Legacy fishmol**::

        Properties = frame: 0, t: 0 fs, Cell: [[21.29, 0.0, 0.0], [...], [...]]

   A nested Python list for the cell, parsed with :func:`ast.literal_eval`.
   The previous ``key=value``-only parser silently dropped the cell, the frame
   number and the time from these files.

The writer always emits dialect 1, which both ASE and OVITO read.
"""

import ast
import re
from typing import Any, Dict, Iterator, List, Optional, Union

import numpy as np

from fishmol.io import units as _units
from fishmol.io._build import make_atoms, opener
from fishmol.io.formats import FormatSpec, FrameChunk, FrameIterator, register

#: ``key="quoted value"`` or ``key=bare_value``; commas end a bare value so
#: CP2K's comma-separated records parse correctly.
_KV_RE = re.compile(r'([A-Za-z_]\w*)\s*=\s*(?:"([^"]*)"|\'([^\']*)\'|([^\s,"\']+))')

#: Legacy fishmol ``Cell: [[...], [...], [...]]`` (also accepts ``Cell=``).
_LEGACY_CELL_RE = re.compile(r'\b(?:cell|lattice)\s*[:=]\s*(\[\s*\[.*?\]\s*\])',
                             re.IGNORECASE | re.DOTALL)

#: Legacy fishmol ``frame: 12`` / CP2K ``i = 12``.
_FRAME_RE = re.compile(r'\b(?:frame|i|step)\s*[:=]\s*(-?\d+)', re.IGNORECASE)

#: ``t: 15 fs`` / ``time = 15.0`` with an optional unit suffix.
_TIME_RE = re.compile(
    r'\b(?:time|t)\s*[:=]\s*(-?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)\s*(fs|ps|ns|au)?',
    re.IGNORECASE,
)

_PROPERTIES_RE = re.compile(r'[Pp]roperties\s*=\s*(?:"([^"]*)"|([^\s,"]+))')

#: Aliases accepted for each per-atom column group in ``Properties=``.
_PROP_ALIASES = {
    'species': ('species', 'symbol', 'symbols', 'element', 'elements', 'type'),
    'pos': ('pos', 'positions', 'position'),
    'forces': ('force', 'forces'),
    'velocities': ('vel', 'velo', 'velocity', 'velocities'),
}


def parse_comment(line: str) -> Dict[str, Any]:
    """Parse one extended-XYZ comment line into a metadata dict.

    Handles all three dialects described in the module docstring and returns
    only the keys it could extract.

    Parameters
    ----------
    line : str
        The comment line (the second line of an XYZ frame).

    Returns
    -------
    dict
        Possible keys: ``cell`` (``(3, 3)`` float array), ``frame`` (int),
        ``time`` (float, fs), ``energy`` (float, in the file's own units),
        ``properties`` (the raw ``Properties=`` spec string), ``pbc``
        (3-tuple of bool), plus every other ``key=value`` pair found, with
        lower-cased keys.

    Examples
    --------
    >>> d = parse_comment(' Properties = frame: 2, t: 10 fs, '
    ...                   'Cell: [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]')
    >>> d['frame'], d['time'], d['cell'][0, 0]
    (2, 10.0, 10.0)
    >>> d = parse_comment('Lattice="5 0 0 0 5 0 0 0 5" energy=-1.25')
    >>> d['cell'][1, 1], d['energy']
    (5.0, -1.25)
    """
    out: Dict[str, Any] = {}

    kv = {}
    for m in _KV_RE.finditer(line):
        value = next(g for g in m.groups()[1:] if g is not None)
        kv[m.group(1).lower()] = value

    # Keep the raw Properties= spec; the generic kv scan truncates it at the
    # first comma, which is wrong for the legacy dialect.
    m = _PROPERTIES_RE.search(line)
    if m:
        kv['properties'] = m.group(1) or m.group(2)

    # -- cell ---------------------------------------------------------------
    cell = None
    m = _LEGACY_CELL_RE.search(line)
    if m:
        try:
            cell = np.asarray(ast.literal_eval(m.group(1)), dtype=float)
        except (ValueError, SyntaxError, TypeError):
            cell = None
        if cell is not None and cell.shape != (3, 3):
            cell = None
    if cell is None:
        for key in ('lattice', 'cell'):
            raw = kv.get(key)
            if raw is None:
                continue
            vals = raw.replace(',', ' ').split()
            try:
                arr = np.asarray(vals, dtype=float)
            except ValueError:
                continue
            if arr.size == 9:
                cell = arr.reshape(3, 3)
                break
            if arr.size == 3:
                cell = np.diag(arr)
                break
    if cell is not None:
        out['cell'] = cell

    # -- frame number --------------------------------------------------------
    m = _FRAME_RE.search(line)
    if m:
        out['frame'] = int(m.group(1))

    # -- time, normalised to fs ---------------------------------------------
    m = _TIME_RE.search(line)
    if m:
        value = float(m.group(1))
        unit = (m.group(2) or 'fs').lower()
        try:
            value *= _units.factor('time', unit)
        except ValueError:
            pass
        out['time'] = value

    # -- energy --------------------------------------------------------------
    for key in ('energy', 'e', 'etot', 'total_energy'):
        raw = kv.get(key)
        if raw is None:
            continue
        try:
            out['energy'] = float(raw)
            break
        except ValueError:
            continue

    # -- pbc -----------------------------------------------------------------
    raw = kv.get('pbc')
    if raw is not None:
        flags = [t.strip().upper() in ('T', 'TRUE', '1') for t in raw.replace(',', ' ').split()]
        if len(flags) == 3:
            out['pbc'] = tuple(flags)

    for key, value in kv.items():
        out.setdefault(key, value)
    return out


def parse_properties(spec: Optional[str]) -> Dict[str, Any]:
    """Resolve a ``Properties=`` spec into per-atom column indices.

    Parameters
    ----------
    spec : str or None
        A spec such as ``'species:S:1:pos:R:3:forces:R:3'``.  ``None`` or an
        unparsable value falls back to the universal default
        ``species:S:1:pos:R:3``.

    Returns
    -------
    dict
        ``{'species': int, 'pos': slice, 'forces': slice or None,
        'velocities': slice or None}``.

    Examples
    --------
    >>> cols = parse_properties('species:S:1:pos:R:3:forces:R:3')
    >>> cols['pos'], cols['forces']
    (slice(1, 4, None), slice(4, 7, None))
    >>> parse_properties(None)['forces'] is None
    True
    """
    cols: Dict[str, Any] = {
        'species': 0,
        'pos': slice(1, 4),
        'forces': None,
        'velocities': None,
    }
    if not spec:
        return cols

    parts = str(spec).split(':')
    if len(parts) < 3:
        return cols

    found: Dict[str, Any] = {}
    col = 0
    i = 0
    while i + 2 < len(parts):
        name = parts[i].strip().lower()
        kind = parts[i + 1].strip().upper()
        try:
            n = int(parts[i + 2])
        except ValueError:
            break
        if name in _PROP_ALIASES['species'] and kind == 'S':
            found['species'] = col
        elif name in _PROP_ALIASES['pos'] and n == 3:
            found['pos'] = slice(col, col + 3)
        elif name in _PROP_ALIASES['forces'] and n == 3:
            found['forces'] = slice(col, col + 3)
        elif name in _PROP_ALIASES['velocities'] and n == 3:
            found['velocities'] = slice(col, col + 3)
        col += n
        i += 3

    # Only trust the spec if it actually described the two mandatory groups;
    # a malformed spec (e.g. the legacy 'frame:' leftover) keeps the defaults.
    if 'species' in found and 'pos' in found:
        cols.update(found)
    return cols


# ── Reading ───────────────────────────────────────────────────────────────────

class _XyzChunk(FrameChunk):
    """One XYZ frame, remembered by its byte offset."""

    __slots__ = ('fd', 'offset', 'natoms', 'number')

    def __init__(self, fd, offset: int, natoms: int, number: int) -> None:
        self.fd = fd
        self.offset = offset
        self.natoms = natoms
        self.number = number

    def build(self, **kwargs):
        return _read_frame(self.fd, self.offset, self.natoms, self.number,
                           **kwargs)


def _ichunks(fd) -> Iterator[_XyzChunk]:
    """Yield one :class:`_XyzChunk` per frame, parsing only the count lines."""
    fd.seek(0)
    number = 0
    while True:
        offset = fd.tell()
        line = fd.readline()
        if not line:
            return
        stripped = line.strip()
        if not stripped:
            continue
        try:
            natoms = int(stripped)
        except ValueError:
            raise ValueError(
                f"Expected an atom count at byte {offset} of the XYZ file, "
                f"got {stripped[:60]!r}. Is this really an XYZ file?"
            ) from None
        yield _XyzChunk(fd, offset, natoms, number)
        number += 1
        # Skip the comment line plus natoms coordinate lines.
        fd.seek(offset)
        fd.readline()
        for _ in range(natoms + 1):
            if not fd.readline():
                return


def _read_frame(fd, offset: int, natoms: int, number: int,
                cell: Any = None,
                timestep: Optional[float] = None,
                units: str = 'auto',
                energy_unit: Optional[str] = None,
                force_unit: Optional[str] = None,
                velocity_unit: Optional[str] = None,
                source_format: str = 'extxyz',
                extra_info: Optional[Dict[str, Any]] = None):
    """Parse the frame starting at *offset* and return an ``Atoms``."""
    fd.seek(offset)
    fd.readline()                              # the atom count, already known
    comment = fd.readline().rstrip('\r\n')
    meta = parse_comment(comment)
    cols = parse_properties(meta.get('properties'))

    sym_col = cols['species']
    pos_sl = cols['pos']
    frc_sl = cols['forces']
    vel_sl = cols['velocities']

    symbols: List[str] = []
    positions: List[List[float]] = []
    forces: Optional[List[List[float]]] = [] if frc_sl else None
    velocities: Optional[List[List[float]]] = [] if vel_sl else None

    for _ in range(natoms):
        line = fd.readline()
        if not line:
            raise ValueError(
                f"XYZ frame {number} is truncated: expected {natoms} atom "
                "lines."
            )
        parts = line.split()
        if not parts:
            raise ValueError(f"Blank atom line in XYZ frame {number}.")
        symbols.append(parts[sym_col])
        positions.append([float(v) for v in parts[pos_sl]])
        if forces is not None:
            forces.append([float(v) for v in parts[frc_sl]])
        if velocities is not None:
            velocities.append([float(v) for v in parts[vel_sl]])

    frame_cell = meta.get('cell')
    if frame_cell is None:
        frame_cell = cell

    timestamp = meta.get('time')
    if timestamp is None:
        step = meta.get('frame', number)
        timestamp = (timestep if timestep else 1.0) * step

    energy = meta.get('energy')
    pbc = meta.get('pbc', (1, 1, 1) if frame_cell is not None else (0, 0, 0))

    # Per-quantity unit overrides; extended XYZ carries no unit metadata, so
    # the caller has to say when a file is not already in eV / eV-A / A-fs.
    if units == 'raw':
        if energy is not None:
            energy = float(energy)
    else:
        if energy is not None and energy_unit:
            energy = float(energy) * _units.factor('energy', energy_unit)
        if forces is not None and force_unit:
            forces = np.asarray(forces, dtype=float) * _units.factor('force', force_unit)
        if velocities is not None and velocity_unit:
            velocities = (np.asarray(velocities, dtype=float)
                          * _units.factor('velocity', velocity_unit))

    info: Dict[str, Any] = {'frame': meta.get('frame', number)}
    if extra_info:
        info.update(extra_info)

    return make_atoms(
        symbols=symbols,
        positions=positions,
        cell=frame_cell,
        pbc=pbc,
        forces=forces,
        velocities=velocities,
        energy=energy,
        timestamp=timestamp,
        info=info,
        source_format=source_format,
        source_units=('raw' if units == 'raw' else 'eV, eV/A, A/fs'),
    )


_frames = FrameIterator(_ichunks)


def iread_extxyz(fileobj, index: Union[str, int, slice] = ':', **kwargs) -> Iterator:
    """Iterate over the frames of an extended XYZ file.

    Parameters
    ----------
    fileobj : str or file object
        Path to a ``.xyz``/``.extxyz`` file, or an open text stream.
    index : str or int or slice, optional
        Frame selection: ``':'`` (default) for all frames, ``-1`` for the last,
        ``'::10'`` for every tenth, etc.
    cell : array-like, optional
        Fallback ``(3, 3)`` lattice for files whose comment lines carry no
        cell --- typical for CP2K ``FORMAT XYZ`` NVT output.  A per-frame cell
        in the file always wins.
    timestep : float, optional
        Nominal spacing between frames in fs, used only when the comment line
        has no ``time``/``t`` field.
    units : {'auto', 'raw'}, optional
        ``'raw'`` disables the unit overrides below.
    energy_unit, force_unit, velocity_unit : str, optional
        Units the file uses, when they are not fishmol's (e.g.
        ``force_unit='Hartree/Bohr'`` for a CP2K force file).  Extended XYZ
        has no way to declare units, so this cannot be detected.

    Yields
    ------
    fishmol.atoms.Atoms

    Examples
    --------
    >>> for frame in iread_extxyz('traj.xyz', '::100'):   # doctest: +SKIP
    ...     print(frame.timestamp, frame.cell.lattice[0, 0])
    """
    with opener(fileobj, 'r') as fd:
        yield from _frames(fd, index, **kwargs)


def nframes_extxyz(fileobj) -> int:
    """Count the frames in an extended XYZ file without parsing coordinates."""
    with opener(fileobj, 'r') as fd:
        return sum(1 for _ in _ichunks(fd))


# ── Writing ───────────────────────────────────────────────────────────────────

def format_frame(frame, number: int = 0, timestep: Optional[float] = None,
                 precision: int = 8) -> str:
    """Render one frame as an extended XYZ block (including both header lines).

    Parameters
    ----------
    frame : fishmol.atoms.Atoms
        The frame to render.
    number : int, optional
        Frame number written as ``frame=N``.
    timestep : float, optional
        Used to synthesise ``time=`` when the frame has no timestamp.
    precision : int, optional
        Decimal places for coordinates.

    Returns
    -------
    str
        The complete block, newline-terminated.
    """
    natoms = len(frame.symbs)
    width = precision + 10
    parts = []

    lattice = getattr(frame.cell, 'lattice', None)
    if lattice is not None:
        lattice = np.asarray(lattice, dtype=float)
        if lattice.shape == (3, 3):
            parts.append('Lattice="%s"' % ' '.join(
                f'{v:.{precision}f}' for v in lattice.reshape(-1)))

    props = 'species:S:1:pos:R:3'
    if frame.forces is not None:
        props += ':forces:R:3'
    if frame.velocities is not None:
        props += ':velocities:R:3'
    parts.append(f'Properties={props}')

    pbc = getattr(frame, 'pbc', None)
    if pbc is not None:
        parts.append('pbc="%s"' % ' '.join('T' if p else 'F' for p in pbc))

    parts.append(f'frame={number}')
    ts = frame.timestamp
    if ts is None:
        ts = number * (timestep if timestep else 1.0)
    parts.append(f'time={ts:.3f}')
    if frame.energy is not None:
        parts.append(f'energy={frame.energy:.{precision}f}')

    lines = [str(natoms), ' '.join(parts)]
    pos = np.asarray(frame.pos, dtype=float)
    frc = None if frame.forces is None else np.asarray(frame.forces, dtype=float)
    vel = None if frame.velocities is None else np.asarray(frame.velocities, dtype=float)
    for j in range(natoms):
        row = f'{frame.symbs[j]:<3s}' + ''.join(
            f' {v:>{width}.{precision}f}' for v in pos[j])
        if frc is not None:
            row += ''.join(f' {v:>{width}.{precision}f}' for v in frc[j])
        if vel is not None:
            row += ''.join(f' {v:>{width}.{precision}f}' for v in vel[j])
        lines.append(row)
    return '\n'.join(lines) + '\n'


def write_extxyz(fileobj, frames, timestep: Optional[float] = None,
                 precision: int = 8, append: bool = False, **kwargs) -> None:
    """Write *frames* to an extended XYZ file.

    Every frame's cell is written as ``Lattice=`` so variable-cell (NPT)
    trajectories round-trip through :func:`iread_extxyz` unchanged.

    Parameters
    ----------
    fileobj : str or file object
        Output path or open text stream.
    frames : iterable of fishmol.atoms.Atoms
        Frames to write, in order.
    timestep : float, optional
        Used for ``time=`` when a frame has no timestamp.
    precision : int, optional
        Decimal places for coordinates, forces and velocities.
    append : bool, optional
        Append rather than truncate when *fileobj* is a path.
    """
    mode = 'a' if append else 'w'
    with opener(fileobj, mode) as fd:
        for i, frame in enumerate(frames):
            fd.write(format_frame(frame, number=i, timestep=timestep,
                                  precision=precision))


register(FormatSpec(
    name='extxyz',
    description='Extended XYZ trajectory (ASE/OVITO, CP2K and legacy fishmol)',
    module='fishmol.io.extxyz',
    exts=('.xyz', '.extxyz'),
    multi=True,
    can_write=True,
))
