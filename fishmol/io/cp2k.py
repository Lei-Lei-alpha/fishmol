"""
CP2K molecular-dynamics output reader.

A CP2K ``MOTION`` run scatters one trajectory across several files, all named
after the project:

===========================  =========================================  ==============
file                         contents                                   CP2K units
===========================  =========================================  ==============
``<project>-pos-1.xyz``      positions, plus ``i``/``time``/``E``        A, fs, Hartree
``<project>-frc-1.xyz``      forces, same layout                        Hartree/Bohr
``<project>-vel-1.xyz``      velocities, same layout                    Bohr/a.u.(time)
``<project>-1.cell``         per-frame cell, 12 whitespace columns       A, fs, A^3
===========================  =========================================  ==============

:func:`iread_cp2k` stitches them back together and converts everything into
canonical fishmol units (A, fs, eV, eV/A, A/fs).  Pass ``units='raw'`` to keep
CP2K's own numbers.

Frames are matched **by the ``i =`` step counter**, not by position in the
file, because ``&MOTION%PRINT%FORCES`` and ``%VELOCITIES`` can be printed on a
different ``&EACH`` stride than the positions.  A sidecar that has no entry for
a given step simply leaves that quantity unset.

The ``.cell`` layout is::

    #   Step   Time [fs]   Ax  Ay  Az  Bx  By  Bz  Cx  Cy  Cz   Volume [A^3]
            0       0.000  10.0 0.0 0.0 0.0 10.0 0.0 0.0 0.0 10.0    1000.0

so columns 2-10 are the lattice vectors as rows, already in angstrom --- no
transpose needed.
"""

import glob
import os
import warnings
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

import numpy as np

from fishmol.io import units as _units
from fishmol.io._build import make_atoms, opener
from fishmol.io.extxyz import parse_comment, parse_properties
from fishmol.io.formats import FormatSpec, index2range, register, string2index

#: Default unit of the ``-frc-1.xyz`` columns.
DEFAULT_FORCE_UNIT = 'Hartree/Bohr'
#: Default unit of the ``-vel-1.xyz`` columns.
DEFAULT_VELOCITY_UNIT = 'Bohr/au'
#: Default unit of the ``E =`` field in the comment line.
DEFAULT_ENERGY_UNIT = 'Hartree'

_SOURCE_UNITS = 'A, fs, Hartree, Hartree/Bohr, Bohr/au'


# ── File discovery ────────────────────────────────────────────────────────────

def discover(path: str) -> Optional[Dict[str, str]]:
    """Locate the files of a CP2K run inside directory *path*.

    Parameters
    ----------
    path : str
        Directory holding CP2K output.

    Returns
    -------
    dict or None
        ``{'path': positions_file, 'cell_path': ..., 'frc_path': ...,
        'vel_path': ...}`` with only the keys that were found, or ``None`` when
        no positions file could be identified.

    Examples
    --------
    >>> discover('cp2k_run')                 # doctest: +SKIP
    {'path': 'cp2k_run/water-pos-1.xyz', 'cell_path': 'cp2k_run/water-1.cell'}
    """
    def find(*patterns):
        hits: List[str] = []
        for pat in patterns:
            for hit in sorted(glob.glob(os.path.join(path, pat))):
                if hit not in hits:
                    hits.append(hit)
        return hits

    frc = find('*-frc-*.xyz', '*frc*.xyz')
    vel = find('*-vel-*.xyz', '*vel*.xyz')
    sidecars = set(frc) | set(vel)

    pos = [p for p in find('*-pos-*.xyz', '*pos*.xyz') if p not in sidecars]
    if not pos:
        pos = [p for p in find('*.extxyz', '*.xyz') if p not in sidecars]
    if not pos:
        return None

    found = {'path': pos[0]}
    cells = find('*.cell')
    if cells:
        found['cell_path'] = cells[0]
    if frc:
        found['frc_path'] = frc[0]
    if vel:
        found['vel_path'] = vel[0]
    return found


# ── .cell file ────────────────────────────────────────────────────────────────

def read_cell_file(path: str) -> Tuple[Dict[int, np.ndarray], List[np.ndarray]]:
    """Read a CP2K ``.cell`` file.

    Parameters
    ----------
    path : str
        Path to ``<project>-1.cell``.

    Returns
    -------
    by_step : dict
        Maps the MD step number to its ``(3, 3)`` lattice (rows = vectors, A).
    in_order : list
        The same lattices in file order, for positional fallback when the step
        counters of the positions and cell files do not line up.

    Raises
    ------
    ValueError
        If a data row has neither 12 columns (full CP2K layout) nor 9/3
        columns (bare lattice), so the file is not a CP2K ``.cell`` file.
    """
    by_step: Dict[int, np.ndarray] = {}
    in_order: List[np.ndarray] = []
    with opener(path, 'r') as fd:
        for lineno, line in enumerate(fd, start=1):
            text = line.strip()
            if not text or text.startswith('#') or text.startswith('!'):
                continue
            parts = text.split()
            try:
                if len(parts) >= 11:
                    step = int(float(parts[0]))
                    lattice = np.asarray(parts[2:11], dtype=float).reshape(3, 3)
                elif len(parts) == 9:
                    step = len(in_order)
                    lattice = np.asarray(parts, dtype=float).reshape(3, 3)
                elif len(parts) == 3:
                    step = len(in_order)
                    lattice = np.diag(np.asarray(parts, dtype=float))
                else:
                    raise ValueError(
                        f"{path!r} line {lineno}: expected 12 columns "
                        "(step, time, 9 cell components, volume) but got "
                        f"{len(parts)}."
                    )
            except ValueError as exc:
                if 'expected 12 columns' in str(exc):
                    raise
                raise ValueError(
                    f"{path!r} line {lineno}: could not parse cell numbers "
                    f"from {text[:70]!r}."
                ) from None
            by_step[step] = lattice
            in_order.append(lattice)
    return by_step, in_order


# ── Sidecar xyz indexing ──────────────────────────────────────────────────────

def _index_xyz(path: str) -> Tuple[Dict[int, int], List[int], Dict[int, int]]:
    """Index a CP2K xyz sidecar by step number without parsing coordinates.

    Returns
    -------
    offset_by_step : dict
        Step number -> byte offset of the frame's atom-count line.
    offsets : list
        Byte offsets in file order.
    natoms_by_offset : dict
        Byte offset -> atom count for that frame.
    """
    offset_by_step: Dict[int, int] = {}
    offsets: List[int] = []
    natoms_by_offset: Dict[int, int] = {}
    with opener(path, 'r') as fd:
        while True:
            offset = fd.tell()
            line = fd.readline()
            if not line:
                break
            text = line.strip()
            if not text:
                continue
            try:
                natoms = int(text)
            except ValueError:
                raise ValueError(
                    f"{path!r}: expected an atom count at byte {offset}, got "
                    f"{text[:60]!r}."
                ) from None
            comment = fd.readline()
            meta = parse_comment(comment.rstrip('\r\n'))
            step = meta.get('frame', len(offsets))
            offset_by_step.setdefault(step, offset)
            natoms_by_offset[offset] = natoms
            offsets.append(offset)
            for _ in range(natoms):
                if not fd.readline():
                    break
    return offset_by_step, offsets, natoms_by_offset


def _has_step_counters(path: str) -> bool:
    """True when the first comment line of *path* declares an ``i =`` counter."""
    with opener(path, 'r') as fd:
        while True:
            line = fd.readline()
            if not line:
                return False
            if line.strip():
                break            # this is the atom-count line
        comment = fd.readline()   # ...and this is the comment
    return 'frame' in parse_comment(comment.rstrip('\r\n'))


def _read_vectors(path: str, offset: int, natoms: int) -> np.ndarray:
    """Read the ``(natoms, 3)`` numeric block of the frame at *offset*."""
    with opener(path, 'r') as fd:
        fd.seek(offset)
        fd.readline()                                   # atom count
        comment = fd.readline().rstrip('\r\n')
        cols = parse_properties(parse_comment(comment).get('properties'))
        sl = cols['pos']
        rows = []
        for _ in range(natoms):
            line = fd.readline()
            if not line:
                raise ValueError(f"{path!r}: frame at byte {offset} is truncated.")
            rows.append([float(v) for v in line.split()[sl]])
    return np.asarray(rows, dtype=float)


class _Sidecar:
    """Lazy per-step accessor for a CP2K ``-frc-``/``-vel-`` file.

    Lookup is by MD step counter.  If the sidecar has no record for a step --
    which happens whenever ``&MOTION%PRINT%FORCES`` used a coarser ``&EACH``
    stride than the positions -- the quantity is left unset for that frame and
    a warning is issued once.  Substituting a neighbouring step's data would
    attach the wrong forces to the frame, which is exactly the misalignment
    this class exists to prevent.

    Positional lookup is used only when the sidecar carries no step counters
    at all, in which case frame order is the only alignment available.
    """

    def __init__(self, path: str, scale: float, kind: str) -> None:
        self.path = path
        self.scale = scale
        self.kind = kind
        self.by_step, self.offsets, self.natoms = _index_xyz(path)
        # True when no frame declared an ``i =`` counter, so the step numbers
        # in ``by_step`` are just synthesised positions.
        self.positional_only = not _has_step_counters(path)
        self._warned = False

    def get(self, step: Optional[int], position: int) -> Optional[np.ndarray]:
        """Return the vectors for MD *step*, or ``None`` if there are none."""
        if self.positional_only or step is None:
            if not (0 <= position < len(self.offsets)):
                return None
            offset = self.offsets[position]
        else:
            offset = self.by_step.get(step)
            if offset is None:
                if not self._warned:
                    self._warned = True
                    warnings.warn(
                        f"{os.path.basename(self.path)} has no record for MD "
                        f"step {step}, so {self.kind} are unset for that "
                        "frame (and any other step it is missing). This "
                        "normally means the sidecar was printed on a coarser "
                        "&MOTION%PRINT &EACH stride than the positions.",
                        stacklevel=2,
                    )
                return None
        data = _read_vectors(self.path, offset, self.natoms[offset])
        return data * self.scale if self.scale != 1.0 else data


# ── Reading ───────────────────────────────────────────────────────────────────

def iread_cp2k(
    fileobj,
    index: Union[str, int, slice] = ':',
    cell: Any = None,
    timestep: Optional[float] = None,
    cell_path: Optional[str] = None,
    frc_path: Optional[str] = None,
    vel_path: Optional[str] = None,
    units: str = 'auto',
    energy_unit: str = DEFAULT_ENERGY_UNIT,
    force_unit: str = DEFAULT_FORCE_UNIT,
    velocity_unit: str = DEFAULT_VELOCITY_UNIT,
    **kwargs,
) -> Iterator:
    """Iterate over the frames of a CP2K MD run.

    Parameters
    ----------
    fileobj : str
        Path to the positions file (``<project>-pos-1.xyz``) or to the run
        directory, in which case the sidecars are discovered automatically.
    index : str or int or slice, optional
        Frame selection.
    cell : array-like, optional
        Fallback ``(3, 3)`` lattice, in angstrom.  Needed for NVT runs, whose
        ``FORMAT XYZ`` output carries no cell at all.  A ``.cell`` file or a
        per-frame ``Lattice=`` always wins.
    timestep : float, optional
        Nominal frame spacing in fs, used only when a comment line has no
        ``time`` field.
    cell_path, frc_path, vel_path : str, optional
        Explicit sidecar paths, overriding discovery.
    units : {'auto', 'raw'}, optional
        ``'auto'`` (default) converts energies, forces and velocities into
        fishmol units.  ``'raw'`` returns CP2K's own atomic-unit values.
    energy_unit, force_unit, velocity_unit : str, optional
        Units the files actually use.  Recent CP2K versions accept a ``UNIT``
        keyword on ``&MOTION%PRINT%FORCES``/``%VELOCITIES``, so override these
        if the run did not use the defaults
        (``'Hartree'``, ``'Hartree/Bohr'``, ``'Bohr/au'``).

    Yields
    ------
    fishmol.atoms.Atoms
        With ``forces`` and ``velocities`` filled in where a sidecar supplied
        them, ``energy`` from the ``E =`` field, and ``info['step']`` holding
        the CP2K step counter.

    Examples
    --------
    >>> frames = list(iread_cp2k('cp2k_run'))            # doctest: +SKIP
    >>> frames[0].forces.shape, frames[0].energy         # doctest: +SKIP
    ((96, 3), -1234.5)
    """
    path = os.fspath(fileobj) if isinstance(fileobj, (str, bytes, os.PathLike)) else None
    if path is None:
        raise TypeError(
            "iread_cp2k() needs a path (it has to find the .cell/.frc/.vel "
            "sidecars); got an open file object instead."
        )

    if os.path.isdir(path):
        found = discover(path)
        if found is None:
            raise FileNotFoundError(
                f"No CP2K positions file (*-pos-1.xyz) found in {path!r}."
            )
        path = found['path']
        cell_path = cell_path or found.get('cell_path')
        frc_path = frc_path or found.get('frc_path')
        vel_path = vel_path or found.get('vel_path')
    else:
        folder = os.path.dirname(os.path.abspath(path))
        found = discover(folder) or {}
        cell_path = cell_path or found.get('cell_path')
        frc_path = frc_path or found.get('frc_path')
        vel_path = vel_path or found.get('vel_path')

    raw = (units == 'raw')
    e_scale = 1.0 if raw else _units.factor('energy', energy_unit)
    f_scale = 1.0 if raw else _units.factor('force', force_unit)
    v_scale = 1.0 if raw else _units.factor('velocity', velocity_unit)

    cells_by_step: Dict[int, np.ndarray] = {}
    cells_in_order: List[np.ndarray] = []
    if cell_path:
        cells_by_step, cells_in_order = read_cell_file(cell_path)

    forces = _Sidecar(frc_path, f_scale, 'forces') if frc_path else None
    velocities = (_Sidecar(vel_path, v_scale, 'velocities')
                  if vel_path else None)

    pos_by_step, pos_offsets, pos_natoms = _index_xyz(path)
    selected = index2range(string2index(index), len(pos_offsets))

    with opener(path, 'r') as fd:
        for position in selected:
            offset = pos_offsets[position]
            natoms = pos_natoms[offset]
            fd.seek(offset)
            fd.readline()
            comment = fd.readline().rstrip('\r\n')
            meta = parse_comment(comment)
            cols = parse_properties(meta.get('properties'))
            sym_col, pos_sl = cols['species'], cols['pos']

            symbols: List[str] = []
            coords: List[List[float]] = []
            for _ in range(natoms):
                line = fd.readline()
                if not line:
                    raise ValueError(
                        f"{path!r}: frame {position} is truncated (expected "
                        f"{natoms} atom lines)."
                    )
                parts = line.split()
                symbols.append(parts[sym_col])
                coords.append([float(v) for v in parts[pos_sl]])

            step = meta.get('frame')

            lattice = meta.get('cell')
            if lattice is None and cells_by_step:
                lattice = cells_by_step.get(step)
                if lattice is None and position < len(cells_in_order):
                    lattice = cells_in_order[position]
                if lattice is None and len(cells_in_order) == 1:
                    lattice = cells_in_order[0]
            if lattice is None:
                lattice = cell

            timestamp = meta.get('time')
            if timestamp is None:
                timestamp = (timestep if timestep else 1.0) * (
                    step if step is not None else position)

            energy = meta.get('energy')
            if energy is not None:
                energy = float(energy) * e_scale

            frame_forces = forces.get(step, position) if forces else None
            frame_vels = velocities.get(step, position) if velocities else None

            info: Dict[str, Any] = {'frame': position}
            if step is not None:
                info['step'] = step

            yield make_atoms(
                symbols=symbols,
                positions=coords,
                cell=lattice,
                pbc=(1, 1, 1) if lattice is not None else (0, 0, 0),
                forces=frame_forces,
                velocities=frame_vels,
                energy=energy,
                timestamp=timestamp,
                info=info,
                source_format='cp2k',
                source_units=_SOURCE_UNITS if raw else 'A, fs, eV, eV/A, A/fs',
            )


def nframes_cp2k(path: str) -> int:
    """Count the frames of a CP2K run without parsing coordinates."""
    if os.path.isdir(path):
        found = discover(path)
        if found is None:
            return 0
        path = found['path']
    return len(_index_xyz(path)[1])


register(FormatSpec(
    name='cp2k',
    description='CP2K MD run (-pos-/-frc-/-vel- xyz plus .cell)',
    module='fishmol.io.cp2k',
    globs=('*-pos-1.xyz', '*-pos-*.xyz'),
    multi=True,
    can_write=False,
))
