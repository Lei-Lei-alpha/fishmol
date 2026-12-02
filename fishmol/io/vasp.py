"""
VASP reader and writer.

Four VASP formats carry MD information, and they disagree about almost
everything, so each gets its own parser:

=================  ==============================  =====================
format             file                            coordinates
=================  ==============================  =====================
``vasp-xdatcar``   ``XDATCAR``                     fractional (usually)
``vasp-outcar``    ``OUTCAR``                      cartesian A
``vasp-xml``       ``vasprun.xml``                 fractional
``vasp-poscar``    ``POSCAR`` / ``CONTCAR``        either
=================  ==============================  =====================

In every case the lattice vectors are stored as **rows**, matching fishmol's
own convention, and energies/forces are already in eV and eV/A.

``XDATCAR`` has two layouts in the wild.  Under NVT the 7-line header appears
once and is followed by repeated ``Direct configuration=   N`` blocks; under
NPT (``ISIF > 2``) VASP re-emits the whole header before every frame, so the
cell changes frame to frame.  :func:`iread_vasp_xdatcar` detects which by
looking for ``configuration=`` --- not for the full string
``Direct configuration=``, so that ``Cartesian configuration=`` is handled too
rather than silently truncating the trajectory after one frame.

``OUTCAR`` and ``vasprun.xml`` are VASP *output* and cannot be written.
"""

import os
import re
import xml.etree.ElementTree as ET
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np

from fishmol.io import units as _units
from fishmol.io._build import expand_symbols, make_atoms, opener
from fishmol.io.formats import FormatSpec, index2range, register, string2index

#: ``kB`` (kbar) to eV/A^3, for the OUTCAR/vasprun stress tensors.
_KBAR = _units.KBAR

#: The value of the elementary charge hard-coded in VASP's ``constant.F``,
#: used for the pstress correction so the arithmetic matches VASP's own.
_EVTOJ = 1.60217733e-19

#: Glued Fortran numbers: ``-25509.33748-27562.06670`` needs a space inserted.
_GLUED_RE = re.compile(r'([0-9])-([0-9])')

#: Opens the per-ionic-step position/force block in an OUTCAR.  The real line
#: is ' POSITION                                       TOTAL-FORCE (eV/Angst)'
#: --- note the leading space, so this has to be an ``in``/strip test rather
#: than a ``startswith`` on the raw line.
_POSITION_MARKER = 'TOTAL-FORCE'
#: Marker that closes an OUTCAR ionic step (the energy block follows it).
_ENERGY_MARKER = 'FREE ENERGIE OF THE ION-ELECTRON SYSTEM'


def _unglue(line: str) -> str:
    """Insert a space into glued Fortran numbers so ``float()`` can parse them."""
    if _GLUED_RE.search(line):
        return _GLUED_RE.sub(r'\1 -\2', line)
    return line


# ── POSCAR / CONTCAR ──────────────────────────────────────────────────────────

def parse_scaling_factor(line: str) -> np.ndarray:
    """Parse a POSCAR/XDATCAR scaling-factor line.

    VASP allows one factor, three per-axis factors, or a single negative value
    meaning "scale the cell to this volume".

    Parameters
    ----------
    line : str
        The second line of the file.  Trailing comments are tolerated.

    Returns
    -------
    ndarray
        One or three floats.

    Raises
    ------
    ValueError
        If the line yields neither one nor three numbers, or if any of three
        per-axis factors is non-positive.

    Examples
    --------
    >>> parse_scaling_factor('   1.0  ! comment').tolist()
    [1.0]
    >>> parse_scaling_factor('2.0 3.0 4.0').tolist()
    [2.0, 3.0, 4.0]
    """
    values: List[float] = []
    for token in line.split()[:3]:
        try:
            values.append(float(token))
        except ValueError:
            break
    if len(values) not in (1, 3):
        raise ValueError(
            f"Expected 1 or 3 numbers on the VASP scaling-factor line, got "
            f"{len(values)} from {line.strip()!r}."
        )
    if len(values) == 3 and any(v <= 0 for v in values):
        raise ValueError(
            f"All three VASP per-axis scaling factors must be positive, got "
            f"{values}."
        )
    return np.asarray(values, dtype=float)


def _apply_scale(cell: np.ndarray, scale: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Scale *cell*, resolving a negative (target-volume) factor first."""
    if scale[0] < 0.0:
        scale = np.cbrt(-scale / np.linalg.det(cell))
    return cell * scale, scale


def _potcar_symbols(folder: str, nspecies: int) -> Optional[List[str]]:
    """Recover species symbols from a POTCAR or OUTCAR next to a POSCAR.

    VASP 4 POSCAR files put the symbols on the comment line, and some tools
    omit them entirely; in both cases the pseudopotential files are the only
    reliable source.
    """
    import glob as _glob
    from fishmol.data import atomic_numbers

    candidates_files: List[str] = []
    for pattern in ('POTCAR', 'OUTCAR', '*POTCAR*', '*OUTCAR*'):
        for hit in sorted(_glob.glob(os.path.join(folder, pattern))):
            if os.path.isfile(hit) and hit not in candidates_files:
                candidates_files.append(hit)

    for path in candidates_files:
        titel: List[str] = []
        potcar: List[str] = []
        try:
            with opener(path, 'r') as fd:
                for line in fd:
                    if 'TITEL' in line:
                        parts = line.split()
                        if len(parts) > 3:
                            titel.append(parts[3].split('_')[0].split('.')[0])
                    elif 'POTCAR:' in line:
                        parts = line.split()
                        if len(parts) > 2:
                            potcar.append(parts[2].split('_')[0].split('.')[0])
        except OSError:
            continue
        candidates = titel
        if not candidates and potcar:
            # OUTCAR prints the POTCAR block twice; keep the first half.
            half = sum(divmod(len(potcar), 2))
            candidates = potcar[:half]
        candidates = [c for c in candidates if c in atomic_numbers]
        if len(candidates) == nspecies:
            return candidates
    return None


def _symbols_from_comment(line: str, nspecies: int) -> Optional[List[str]]:
    """Try to read species symbols off a VASP-4 POSCAR comment line."""
    from fishmol.data import atomic_numbers
    found: List[str] = []
    for word in line.split():
        token = re.sub(r'[-_,.=0-9]', '', word)
        if not token:
            continue
        # Greedily split a run-together formula such as 'PdCO'.  A word that
        # is not a formula ('bulk', 'relaxed') is skipped on its own; symbols
        # already collected from earlier words are kept, so a comment line
        # like 'Fe2O3 bulk' still resolves.
        symbols: List[str] = []
        i = 0
        while i < len(token):
            if i + 2 <= len(token) and token[i:i + 2] in atomic_numbers:
                symbols.append(token[i:i + 2])
                i += 2
            elif token[i] in atomic_numbers:
                symbols.append(token[i])
                i += 1
            else:
                symbols = []
                break
        found.extend(symbols)
        if len(found) >= nspecies:
            break
    return found[:nspecies] if len(found) >= nspecies else None


def _read_poscar_structure(fd, source_path: Optional[str] = None):
    """Read the POSCAR/CONTCAR structure block from an open stream."""
    from fishmol.data import atomic_numbers

    comment = fd.readline()
    if not comment:
        raise ValueError("Empty VASP POSCAR/CONTCAR file.")
    scale = parse_scaling_factor(fd.readline())
    cell = np.asarray([fd.readline().split()[:3] for _ in range(3)], dtype=float)
    cell, scale = _apply_scale(cell, scale)

    line = fd.readline().split()
    species: Optional[List[str]] = None
    try:
        counts = [int(tok) for tok in line]
    except ValueError:
        species = line
        counts_line = fd.readline().split()
        # Strip an inline '!'-comment from the counts line.
        cut = next((i for i, tok in enumerate(counts_line) if '!' in tok),
                   len(counts_line))
        counts = [int(tok) for tok in counts_line[:cut]]

    if species is None:
        species = _symbols_from_comment(comment, len(counts))
    if species is None and source_path:
        species = _potcar_symbols(os.path.dirname(os.path.abspath(source_path)),
                                  len(counts))
    if species is None or any(s not in atomic_numbers for s in species):
        from_potcar = None
        if source_path:
            from_potcar = _potcar_symbols(
                os.path.dirname(os.path.abspath(source_path)), len(counts))
        if from_potcar is not None:
            species = from_potcar
        else:
            raise ValueError(
                "Could not determine the chemical species of this "
                "POSCAR/CONTCAR: the file has no VASP-5 symbol line, its "
                "comment line is not a formula, and no POTCAR or OUTCAR was "
                "found alongside it."
            )

    symbols = expand_symbols(species, counts)
    natoms = len(symbols)

    line = fd.readline()
    selective = bool(line.strip()) and line.strip()[0] in 'sS'
    if selective:
        line = fd.readline()
    mode = line.strip()[:1].lower() if line.strip() else 'd'
    cartesian = mode in ('c', 'k')

    coords = np.empty((natoms, 3))
    fixed = np.zeros((natoms, 3), dtype=bool)
    for i in range(natoms):
        parts = fd.readline().split()
        coords[i] = [float(v) for v in parts[:3]]
        if selective and len(parts) >= 6:
            # In VASP, 'F' means the coordinate is *frozen*.
            fixed[i] = [tok.upper().startswith('F') for tok in parts[3:6]]

    if cartesian:
        coords = coords * scale
        basis = 'Cartesian'
    else:
        basis = 'Crystal'

    info: Dict[str, Any] = {'frame': 0}
    if selective:
        info['selective_dynamics'] = fixed
    return symbols, coords, cell, basis, info


def iread_vasp_poscar(fileobj, index: Union[str, int, slice] = ':',
                      basis: str = 'Cartesian', **kwargs) -> Iterator:
    """Read a VASP ``POSCAR``/``CONTCAR`` as a single-frame trajectory.

    Parameters
    ----------
    fileobj : str or file object
        Path to the file, or an open text stream.  A path lets the reader fall
        back to a neighbouring ``POTCAR``/``OUTCAR`` for species names when the
        file itself has none (VASP 4 style).
    index : str or int or slice, optional
        Frame selection.  A POSCAR holds one structure, so only ``0``, ``-1``
        and slices covering index 0 select anything; anything else raises
        ``IndexError`` rather than quietly returning the single frame.
    basis : {'Cartesian', 'Crystal'}, optional
        Coordinate system of the returned frame.  Default ``'Cartesian'``,
        regardless of whether the file used ``Direct`` or ``Cartesian``.

    Yields
    ------
    fishmol.atoms.Atoms
        ``info['selective_dynamics']`` holds the ``(natoms, 3)`` boolean mask
        of *frozen* coordinates when the file used selective dynamics.
        ``velocities`` is filled in when a velocity block follows (VASP writes
        those in A/fs, which is already fishmol's unit).

    Examples
    --------
    >>> atoms = next(iread_vasp_poscar('CONTCAR'))       # doctest: +SKIP
    """
    source = os.fspath(fileobj) if isinstance(
        fileobj, (str, bytes, os.PathLike)) else getattr(fileobj, 'name', None)
    with opener(fileobj, 'r') as fd:
        symbols, coords, cell, parsed_basis, info = _read_poscar_structure(
            fd, source)
        velocities = _read_velocity_block(fd, len(symbols))

    for _ in index2range(string2index(index), 1):
        yield make_atoms(
            symbols=symbols,
            positions=coords,
            cell=cell,
            basis=parsed_basis,
            out_basis=basis,
            pbc=(1, 1, 1),
            velocities=velocities,
            info=info,
            source_format='vasp-poscar',
            source_units='A, eV, A/fs',
        )


def _read_velocity_block(fd, natoms: int) -> Optional[np.ndarray]:
    """Read the optional velocity block that can follow POSCAR coordinates."""
    line = fd.readline()
    if not line.strip():
        line = fd.readline()
    if not line.strip():
        return None
    if line.strip()[0] in 'lL':
        # 'Lattice velocities and vectors': 1 flag + 3 + 3 rows, all unused.
        for _ in range(7):
            fd.readline()
        line = fd.readline()
        if not line.strip():
            line = fd.readline()
    parts = line.split()
    if len(parts) < 3:
        return None
    try:
        rows = [[float(v) for v in parts[:3]]]
    except ValueError:
        return None
    for _ in range(natoms - 1):
        nxt = fd.readline().split()
        if len(nxt) < 3:
            return None
        rows.append([float(v) for v in nxt[:3]])
    return np.asarray(rows, dtype=float)


def write_vasp_poscar(fileobj, frames, label: Optional[str] = None,
                      direct: bool = True, precision: int = 11,
                      **kwargs) -> None:
    """Write the first of *frames* as a VASP 5 ``POSCAR``.

    Atoms are grouped by species, because the POSCAR format expresses
    composition as per-species counts and cannot interleave them.

    Parameters
    ----------
    fileobj : str or file object
        Output path or open text stream.
    frames : fishmol.atoms.Atoms or iterable of Atoms
        Only the first frame is written.
    label : str, optional
        Comment line; defaults to the species list.
    direct : bool, optional
        Write fractional (``Direct``) coordinates.  False writes ``Cartesian``.
    precision : int, optional
        Decimal places for coordinates.

    Raises
    ------
    ValueError
        If the frame has no cell.
    """
    frames = list(frames)
    if not frames:
        raise ValueError("write_vasp_poscar() got no frames to write.")
    frame = frames[0]
    lattice = getattr(frame.cell, 'lattice', None)
    if lattice is None:
        raise ValueError(
            "A POSCAR must declare lattice vectors, but this frame has no "
            "cell. Attach a cell first."
        )
    lattice = np.asarray(lattice, dtype=float)

    species, counts, order = _group_by_species(frame.symbs)
    coords = np.asarray((frame.to_crys() if direct else frame.to_cart()).pos,
                        dtype=float)[order]

    with opener(fileobj, 'w') as fd:
        fd.write((label or ' '.join(species)) + '\n')
        fd.write('   1.00000000000000\n')
        for row in lattice:
            fd.write('  %s\n' % ' '.join('%21.16f' % v for v in row))
        fd.write('  %s\n' % ' '.join('%3s' % s for s in species))
        fd.write('  %s\n' % ' '.join('%3d' % c for c in counts))
        fd.write('Direct\n' if direct else 'Cartesian\n')
        for row in coords:
            fd.write('  %s\n' % ' '.join(f'{v:.{precision}f}' for v in row))


def _group_by_species(symbols) -> Tuple[List[str], List[int], np.ndarray]:
    """Group atom indices by species, preserving first-appearance order."""
    species: List[str] = []
    buckets: Dict[str, List[int]] = {}
    for i, symb in enumerate(symbols):
        key = str(symb)
        if key not in buckets:
            species.append(key)
            buckets[key] = []
        buckets[key].append(i)
    order = np.concatenate([buckets[s] for s in species]) if species else np.array([], int)
    return species, [len(buckets[s]) for s in species], order


# ── XDATCAR ───────────────────────────────────────────────────────────────────

def iread_vasp_xdatcar(fileobj, index: Union[str, int, slice] = ':',
                       timestep: Optional[float] = None,
                       basis: str = 'Cartesian', **kwargs) -> Iterator:
    """Iterate over the frames of a VASP ``XDATCAR``.

    Handles both layouts: the NVT form, where the 7-line header appears once
    and the cell is constant, and the NPT form, where VASP re-emits the header
    before every frame so each frame carries its own cell.  Frame headers are
    recognised by ``configuration=``, so ``Cartesian configuration=`` works as
    well as ``Direct configuration=``.

    Parameters
    ----------
    fileobj : str or file object
        Path to the ``XDATCAR``, or an open text stream.
    index : str or int or slice, optional
        Frame selection.
    timestep : float, optional
        Time between frames in fs; sets ``Atoms.timestamp``.  ``XDATCAR``
        itself records no time, only a configuration counter.
    basis : {'Cartesian', 'Crystal'}, optional
        Coordinate system of the returned frames.  Default ``'Cartesian'``,
        even though ``XDATCAR`` normally stores fractional coordinates.

    Yields
    ------
    fishmol.atoms.Atoms
        ``info['configuration']`` holds the VASP configuration number.

    Raises
    ------
    ValueError
        If the species line is missing --- unlike POSCAR, an ``XDATCAR``
        carries no fallback, and guessing would silently mislabel the atoms.

    Examples
    --------
    >>> frames = list(iread_vasp_xdatcar('XDATCAR', '::10'))   # doctest: +SKIP
    """
    source = os.fspath(fileobj) if isinstance(
        fileobj, (str, bytes, os.PathLike)) else getattr(fileobj, 'name', None)
    with opener(fileobj, 'r') as fd:
        parsed = list(_iter_xdatcar(fd, source))

    for position in index2range(string2index(index), len(parsed)):
        symbols, coords, cell, parsed_basis, config = parsed[position]
        yield make_atoms(
            symbols=symbols,
            positions=coords,
            cell=cell,
            basis=parsed_basis,
            out_basis=basis,
            pbc=(1, 1, 1),
            timestamp=None if timestep is None else position * timestep,
            info={'frame': position, 'configuration': config},
            source_format='vasp-xdatcar',
            source_units='A',
        )


def _iter_xdatcar(fd, source: Optional[str]):
    """Yield ``(symbols, coords, cell, basis, config)`` per XDATCAR frame."""
    from fishmol.data import atomic_numbers

    symbols: Optional[List[str]] = None
    cell: Optional[np.ndarray] = None
    scale = np.ones(1)
    basis = 'Crystal'
    config = 0
    pending: Optional[str] = None

    while True:
        line = pending if pending is not None else fd.readline()
        pending = None
        if not line:
            return
        if not line.strip():
            continue

        if 'configuration=' not in line.lower():
            # A fresh header block: comment, scale, 3 lattice rows, species,
            # counts, then the 'configuration=' line.
            scale = parse_scaling_factor(fd.readline())
            rows = []
            for _ in range(3):
                row = fd.readline().split()[:3]
                if len(row) < 3:
                    return
                rows.append(row)
            cell = np.asarray(rows, dtype=float)
            cell, scale = _apply_scale(cell, scale)

            species_line = fd.readline().split()
            counts_line = fd.readline().split()
            try:
                counts = [int(tok) for tok in counts_line]
            except ValueError:
                raise ValueError(
                    "This XDATCAR has no species-count line where one is "
                    f"expected (got {' '.join(counts_line)!r}). An XDATCAR "
                    "must list the element symbols and their counts; VASP 4 "
                    "style files are not supported because the atoms could "
                    "not be labelled reliably."
                ) from None
            if any(s not in atomic_numbers for s in species_line):
                guessed = _potcar_symbols(
                    os.path.dirname(os.path.abspath(source)), len(counts)
                ) if source else None
                if guessed is None:
                    raise ValueError(
                        "This XDATCAR's species line "
                        f"({' '.join(species_line)!r}) does not list valid "
                        "chemical symbols, and no POTCAR or OUTCAR was found "
                        "alongside it."
                    )
                species_line = guessed
            symbols = expand_symbols(species_line, counts)

            line = fd.readline()
            if not line:
                return

        # Now sitting on a 'XXX configuration=  N' line.
        head = line.strip()
        basis = 'Cartesian' if head.lower().startswith(('c', 'k')) else 'Crystal'
        match = re.search(r'configuration\s*=\s*(-?\d+)', head, re.IGNORECASE)
        config = int(match.group(1)) if match else config + 1

        if symbols is None or cell is None:
            raise ValueError(
                "This XDATCAR starts with a 'configuration=' line, so it has "
                "no header describing the cell and species."
            )

        coords = np.empty((len(symbols), 3))
        complete = True
        for i in range(len(symbols)):
            row = fd.readline()
            if not row.strip():
                complete = False
                break
            parts = row.split()
            if len(parts) < 3:
                # Not a coordinate line: the next header block has started.
                pending = row
                complete = False
                break
            try:
                coords[i] = [float(v) for v in parts[:3]]
            except ValueError:
                pending = row
                complete = False
                break
        if not complete:
            return
        if basis == 'Cartesian':
            coords = coords * scale
        yield list(symbols), coords.copy(), cell.copy(), basis, config


def write_vasp_xdatcar(fileobj, frames, label: Optional[str] = None,
                       precision: int = 8, **kwargs) -> None:
    """Write frames as a VASP ``XDATCAR``.

    The full header is emitted before every frame, which is VASP's own NPT
    layout and is read correctly whether or not the cell actually varies.

    Parameters
    ----------
    fileobj : str or file object
        Output path or open text stream.
    frames : iterable of fishmol.atoms.Atoms
        Frames to write.  All must have the same composition --- an ``XDATCAR``
        declares the species counts per frame but describes one system.
    label : str, optional
        Comment line; defaults to the species list.
    precision : int, optional
        Decimal places for the fractional coordinates.

    Raises
    ------
    ValueError
        If a frame has no cell, or the composition changes between frames.
    """
    frames = list(frames)
    if not frames:
        raise ValueError("write_vasp_xdatcar() got no frames to write.")

    species, counts, order = _group_by_species(frames[0].symbs)
    with opener(fileobj, 'w') as fd:
        for i, frame in enumerate(frames):
            lattice = getattr(frame.cell, 'lattice', None)
            if lattice is None:
                raise ValueError(
                    f"Frame {i} has no cell, but an XDATCAR must declare "
                    "lattice vectors."
                )
            this_species, this_counts, this_order = _group_by_species(frame.symbs)
            if this_species != species or this_counts != counts:
                raise ValueError(
                    f"Frame {i} has composition "
                    f"{dict(zip(this_species, this_counts))}, but frame 0 has "
                    f"{dict(zip(species, counts))}. An XDATCAR describes a "
                    "single system, so the composition must not change."
                )
            fd.write((label or ' '.join(species)) + '\n')
            fd.write('           1\n')
            for row in np.asarray(lattice, dtype=float):
                # VASP's own XDATCAR uses %11.6f, but the readers split on
                # whitespace, so write full double precision instead and keep
                # small tilt components from being rounded away.
                fd.write('  %s\n' % ' '.join('%21.16f' % v for v in row))
            fd.write(' %s\n' % ' '.join('%3s' % s for s in species))
            fd.write(' %s\n' % ' '.join('%3d' % c for c in counts))
            fd.write('Direct configuration=%6d\n' % (i + 1))
            coords = np.asarray(frame.to_crys().pos, dtype=float)[this_order]
            for row in coords:
                fd.write('  %s\n' % ' '.join(f'{v:.{precision}f}' for v in row))


# ── OUTCAR ────────────────────────────────────────────────────────────────────

def _outcar_header(lines: Sequence[str]) -> Tuple[List[str], int]:
    """Extract the per-atom symbol list from an OUTCAR header.

    Species come from the ``POTCAR:`` lines --- of which VASP prints two
    identical halves, so only the first half counts --- combined with the
    ``ions per type =`` counts.
    """
    from fishmol.data import atomic_numbers

    potcar: List[str] = []
    counts: List[int] = []
    for line in lines:
        if 'POTCAR:' in line:
            parts = line.split()
            if len(parts) > 2:
                token = parts[2].split('_')[0].split('/')[0]
                token = re.sub(r'[^A-Za-z]', '', token)
                if token in atomic_numbers:
                    potcar.append(token)
        elif 'ions per type' in line:
            try:
                counts = [int(v) for v in line.split()[4:]]
            except ValueError:
                continue
    if potcar and counts:
        half = sum(divmod(len(potcar), 2))
        species = potcar[:half]
        if len(species) != len(counts) and len(potcar) == len(counts):
            species = potcar
        if len(species) == len(counts):
            return expand_symbols(species, counts), sum(counts)
    if counts:
        raise ValueError(
            "This OUTCAR lists 'ions per type' but no usable 'POTCAR:' lines, "
            "so the chemical species cannot be determined."
        )
    raise ValueError(
        "This OUTCAR has no 'ions per type =' line, so the number of atoms "
        "cannot be determined. Is the file truncated?"
    )


def iread_vasp_outcar(fileobj, index: Union[str, int, slice] = ':',
                      timestep: Optional[float] = None, **kwargs) -> Iterator:
    """Iterate over the ionic steps recorded in a VASP ``OUTCAR``.

    Parameters
    ----------
    fileobj : str or file object
        Path to the ``OUTCAR``, or an open text stream.
    index : str or int or slice, optional
        Frame selection.
    timestep : float, optional
        Time between ionic steps in fs; sets ``Atoms.timestamp``.

    Yields
    ------
    fishmol.atoms.Atoms
        With cartesian positions (A), forces (eV/A), ``energy`` taken from
        ``energy(sigma->0)``, ``info['free_energy']`` from
        ``free  energy   TOTEN``, and ``info['stress']`` as a 6-component
        Voigt vector in eV/A^3 when the run printed one.

    Examples
    --------
    >>> frames = list(iread_vasp_outcar('OUTCAR'))     # doctest: +SKIP
    >>> frames[-1].energy, frames[-1].forces.shape     # doctest: +SKIP
    """
    with opener(fileobj, 'r') as fd:
        lines = fd.read().splitlines()

    start = next((i for i, ln in enumerate(lines) if 'Iteration' in ln), None)
    if start is None:
        raise ValueError(
            "This OUTCAR contains no 'Iteration' line, so it holds no "
            "completed electronic steps. Is the file truncated or still being "
            "written?"
        )
    symbols, natoms = _outcar_header(lines[:start + 1])

    # Split the body into ionic steps, each ending at the energy block.
    steps: List[Tuple[int, int]] = []
    begin = start + 1
    for i in range(begin, len(lines)):
        if _ENERGY_MARKER in lines[i]:
            steps.append((begin, min(i + 5, len(lines))))
            begin = i + 5
    if not steps:
        steps = [(start + 1, len(lines))]

    for position in index2range(string2index(index), len(steps)):
        lo, hi = steps[position]
        frame = _parse_outcar_step(lines[lo:hi], symbols, natoms)
        frame['info']['frame'] = position
        yield make_atoms(
            symbols=symbols,
            positions=frame['positions'],
            cell=frame['cell'],
            pbc=(1, 1, 1),
            forces=frame['forces'],
            energy=frame['energy'],
            timestamp=None if timestep is None else position * timestep,
            info=frame['info'],
            source_format='vasp-outcar',
            source_units='A, eV, eV/A',
        )


def _parse_outcar_step(block: Sequence[str], symbols: Sequence[str],
                       natoms: int) -> Dict[str, Any]:
    """Parse one OUTCAR ionic step. Later hits win, matching VASP's ordering."""
    out: Dict[str, Any] = {
        'positions': None, 'forces': None, 'cell': None, 'energy': None,
        'info': {},
    }
    for i, line in enumerate(block):
        if 'direct lattice vectors' in line:
            rows = []
            for row in block[i + 1:i + 4]:
                parts = _unglue(row).split()
                if len(parts) < 3:
                    rows = []
                    break
                rows.append([float(v) for v in parts[:3]])
            if len(rows) == 3:
                out['cell'] = np.asarray(rows)
        elif _POSITION_MARKER in line and 'POSITION' in line:
            pos = np.empty((natoms, 3))
            frc = np.empty((natoms, 3))
            ok = True
            for j in range(natoms):
                if i + 2 + j >= len(block):
                    ok = False
                    break
                parts = _unglue(block[i + 2 + j]).split()
                if len(parts) < 6:
                    ok = False
                    break
                pos[j] = [float(v) for v in parts[:3]]
                frc[j] = [float(v) for v in parts[3:6]]
            if ok:
                out['positions'], out['forces'] = pos, frc
        elif 'in kB ' in line:
            try:
                raw = [float(v) for v in _unglue(line).split()[2:]]
            except ValueError:
                continue
            if len(raw) == 6:
                # VASP prints XX YY ZZ XY YZ ZX in kbar, with the opposite
                # sign convention; reorder to Voigt (xx, yy, zz, yz, zx, xy).
                arr = -np.asarray(raw)[[0, 1, 2, 4, 5, 3]] * _KBAR
                out['info']['stress'] = arr
        elif _ENERGY_MARKER in line:
            if i + 2 < len(block):
                parts = _unglue(block[i + 2]).split()
                if len(parts) > 4:
                    try:
                        out['info']['free_energy'] = float(parts[4])
                    except ValueError:
                        pass
            if i + 4 < len(block):
                parts = _unglue(block[i + 4]).split()
                if len(parts) > 6:
                    try:
                        out['energy'] = float(parts[6])
                    except ValueError:
                        pass
        elif 'E-fermi :' in line:
            parts = line.split()
            if len(parts) > 2:
                try:
                    out['info']['efermi'] = float(parts[2])
                except ValueError:
                    pass

    if out['positions'] is None:
        raise ValueError(
            "An OUTCAR ionic step has no 'POSITION ... TOTAL-FORCE' block, so "
            "it carries no structure. Is the file truncated?"
        )
    if out['energy'] is None:
        out['energy'] = out['info'].get('free_energy')
    return out


# ── vasprun.xml ───────────────────────────────────────────────────────────────

def _varray(element) -> Optional[np.ndarray]:
    """Convert a ``<varray>`` element into an ``(n, m)`` float array."""
    if element is None:
        return None
    rows = [[float(v) for v in (vec.text or '').split()] for vec in element]
    return np.asarray(rows, dtype=float) if rows else None


def iread_vasp_xml(fileobj, index: Union[str, int, slice] = ':',
                   timestep: Optional[float] = None,
                   basis: str = 'Cartesian', **kwargs) -> Iterator:
    """Iterate over the ionic steps recorded in a VASP ``vasprun.xml``.

    Parameters
    ----------
    fileobj : str or file object
        Path to ``vasprun.xml``, or an open stream.
    index : str or int or slice, optional
        Frame selection.
    timestep : float, optional
        Time between ionic steps in fs; sets ``Atoms.timestamp``.
    basis : {'Cartesian', 'Crystal'}, optional
        Coordinate system of the returned frames.  Default ``'Cartesian'``,
        even though the file stores fractional coordinates.

    Yields
    ------
    fishmol.atoms.Atoms
        Positions are converted from the file's fractional coordinates, forces
        are eV/A, and ``info['stress']`` is Voigt eV/A^3.

    Notes
    -----
    ``calculation/energy/e_fr_energy`` in ``vasprun.xml`` is an **enthalpy**
    that includes the ``PSTRESS`` PV term, unlike the OUTCAR value, so that
    term is subtracted here.  ``energy`` is then recovered from the last
    electronic step's ``e_0_energy - e_fr_energy`` difference, which is how
    ASE works around a long-standing VASP bug in the ionic-level
    ``e_0_energy``.

    A truncated file (an interrupted run) is tolerated: the steps that did
    parse are still yielded.

    Examples
    --------
    >>> frames = list(iread_vasp_xml('vasprun.xml'))    # doctest: +SKIP
    """
    source = os.fspath(fileobj) if isinstance(
        fileobj, (str, bytes, os.PathLike)) else fileobj

    try:
        tree = ET.parse(source)
        root = tree.getroot()
    except ET.ParseError:
        root = _parse_truncated_xml(source)
        if root is None:
            raise ValueError(
                f"{source!r} is not parsable as XML, not even partially. Is it "
                "really a vasprun.xml?"
            ) from None

    species: List[str] = []
    atominfo = root.find("atominfo/array[@name='atoms']/set")
    if atominfo is not None:
        for row in atominfo:
            if len(row):
                species.append((row[0].text or '').strip())
    if not species:
        raise ValueError(
            f"{source!r} has no atominfo/array[@name='atoms'] block, so the "
            "chemical species cannot be determined."
        )

    pstress = 0.0
    for tag in ('i', 'v'):
        node = root.find(f"parameters//{tag}[@name='PSTRESS']")
        if node is not None and node.text:
            try:
                pstress = float(node.text.split()[0])
            except ValueError:
                pstress = 0.0
            break

    steps = root.findall('calculation')
    if not steps:
        structure = root.find("structure[@name='initialpos']")
        steps = [structure] if structure is not None else []
    if not steps:
        raise ValueError(f"{source!r} contains no <calculation> steps.")

    for position in index2range(string2index(index), len(steps)):
        step = steps[position]
        structure = step.find('structure') if step.tag == 'calculation' else step
        if structure is None:
            continue
        cell = _varray(structure.find("crystal/varray[@name='basis']"))
        coords = _varray(structure.find("varray[@name='positions']"))
        if cell is None or coords is None:
            continue
        volume = float(abs(np.linalg.det(cell)))

        forces = _varray(step.find("varray[@name='forces']"))

        info: Dict[str, Any] = {'frame': position}
        stress = _varray(step.find("varray[@name='stress']"))
        if stress is not None and stress.shape == (3, 3):
            info['stress'] = (-stress.reshape(9)[[0, 4, 8, 5, 2, 1]]
                              * 0.1 * _units.GPA)

        energy = free_energy = None
        enode = step.find("energy/i[@name='e_fr_energy']")
        if enode is not None and enode.text:
            free_energy = float(enode.text)
            # e_fr_energy here includes the PSTRESS PV term (kbar * A^3).
            free_energy -= pstress * volume * 1e-22 / _EVTOJ
            scsteps = step.findall('scstep')
            if scsteps:
                last = scsteps[-1]
                e0 = last.find("energy/i[@name='e_0_energy']")
                efr = last.find("energy/i[@name='e_fr_energy']")
                if e0 is not None and efr is not None and e0.text and efr.text:
                    energy = free_energy + (float(e0.text) - float(efr.text))
            if energy is None:
                energy = free_energy
            info['free_energy'] = free_energy

        efermi = step.find("dos/i[@name='efermi']")
        if efermi is not None and efermi.text:
            try:
                info['efermi'] = float(efermi.text)
            except ValueError:
                pass

        yield make_atoms(
            symbols=species,
            positions=coords,
            cell=cell,
            basis='Crystal',
            out_basis=basis,
            pbc=(1, 1, 1),
            forces=forces,
            energy=energy,
            timestamp=None if timestep is None else position * timestep,
            info=info,
            source_format='vasp-xml',
            source_units='A, eV, eV/A',
        )


def _parse_truncated_xml(source):
    """Best-effort parse of a ``vasprun.xml`` from an interrupted run."""
    try:
        with open(source, 'rb') as fh:
            data = fh.read()
    except (OSError, TypeError):
        return None
    # Close the dangling elements by cutting back to the last complete
    # </calculation> and re-closing <modeling>.
    marker = b'</calculation>'
    cut = data.rfind(marker)
    if cut < 0:
        return None
    patched = data[:cut + len(marker)] + b'\n</modeling>\n'
    try:
        return ET.fromstring(patched)
    except ET.ParseError:
        return None


# ── Registration ──────────────────────────────────────────────────────────────

register(FormatSpec(
    name='vasp-xdatcar',
    description='VASP XDATCAR trajectory (NVT and NPT layouts)',
    module='fishmol.io.vasp',
    globs=('*XDATCAR*',),
    multi=True,
    can_write=True,
))

register(FormatSpec(
    name='vasp-outcar',
    description='VASP OUTCAR (read-only; VASP output)',
    module='fishmol.io.vasp',
    globs=('*OUTCAR*',),
    multi=True,
    can_write=False,
))

register(FormatSpec(
    name='vasp-xml',
    description='VASP vasprun.xml (read-only; VASP output)',
    module='fishmol.io.vasp',
    globs=('vasprun*.xml', '*vasprun*.xml'),
    multi=True,
    can_write=False,
))

register(FormatSpec(
    name='vasp-poscar',
    description='VASP POSCAR/CONTCAR (single structure)',
    module='fishmol.io.vasp',
    exts=('.poscar', '.contcar', '.vasp'),
    globs=('*POSCAR*', '*CONTCAR*', '*CENTCAR*'),
    multi=False,
    can_write=True,
))
