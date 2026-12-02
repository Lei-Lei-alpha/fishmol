"""
Internal helpers shared by the :mod:`fishmol.io` format modules.

Nothing here is part of the public API.  The two jobs are:

* :func:`make_atoms` --- build a :class:`fishmol.atoms.Atoms` from the raw
  arrays a parser produced, applying unit conversion and stamping provenance
  into ``Atoms.info``.
* :func:`opener` --- let every ``iread_*`` function accept a path *or* an
  already-open file object, without each one repeating the boilerplate.
"""

import contextlib
import os
from typing import Any, Dict, Iterator, Optional, Sequence

import numpy as np

from fishmol.io import units as _units


#: Basis names fishmol accepts for fractional coordinates.
CRYS_NAMES = ('Crystal', 'Crys', 'Cr', 'S')
#: Basis names fishmol accepts for Cartesian coordinates.
CART_NAMES = ('Cartesian', 'Cart', 'Ca', 'R')


def normalise_basis(name: Optional[str]) -> Optional[str]:
    """Map a basis spelling onto ``'Cartesian'``, ``'Crystal'`` or ``None``.

    ``None`` means "leave the coordinates in whatever basis they were parsed
    in", which is what a reader passes when it must not convert.

    Raises
    ------
    ValueError
        If *name* is neither a Cartesian nor a fractional basis spelling.
    """
    if name is None:
        return None
    key = str(name).strip().lower()
    if key in [n.lower() for n in CART_NAMES] + ['cartesian', 'cart', 'xyz']:
        return 'Cartesian'
    if key in [n.lower() for n in CRYS_NAMES] + ['crystal', 'fractional',
                                                 'frac', 'scaled', 'direct']:
        return 'Crystal'
    raise ValueError(
        f"Unknown basis {name!r}; expected 'Cartesian' (or 'cart'/'xyz') or "
        "'Crystal' (or 'fractional'/'scaled'/'direct')."
    )


def make_atoms(
    symbols: Sequence[str],
    positions: Any,
    cell: Any = None,
    basis: str = 'Cartesian',
    out_basis: Optional[str] = 'Cartesian',
    pbc: Any = (1, 1, 1),
    forces: Any = None,
    velocities: Any = None,
    energy: Optional[float] = None,
    timestamp: Optional[float] = None,
    info: Optional[Dict[str, Any]] = None,
    factors: Optional[Dict[str, float]] = None,
    source_format: Optional[str] = None,
    source_units: Optional[str] = None,
):
    """Build an :class:`~fishmol.atoms.Atoms` frame from parsed arrays.

    Parameters
    ----------
    symbols : sequence of str
        One chemical symbol per atom.
    positions : array-like, shape (natoms, 3)
        Coordinates, in the basis given by *basis*.
    cell : array-like or Cell or None, optional
        Lattice vectors as rows.  ``None`` gives a frame with no cell.
    basis : {'Cartesian', 'Crystal'}, optional
        Coordinate system the parser produced.  ``'Crystal'`` means fractional.
        Fractional input is **not** rescaled by *factors*.
    out_basis : {'Cartesian', 'Crystal', None}, optional
        Coordinate system the returned frame should use.  Default
        ``'Cartesian'``, because most of fishmol (``calc_com``, MSD, VRD,
        dimer centre-of-mass criteria) reads ``Atoms.pos`` directly and would
        otherwise silently mix fractional and Cartesian numbers.  ``None``
        leaves the coordinates in *basis*.
    pbc : sequence of bool, optional
        Periodic boundary conditions.
    forces, velocities : array-like, optional
        Per-atom vectors, shape ``(natoms, 3)``.
    energy : float, optional
        Potential energy of the frame.
    timestamp : float, optional
        Simulation time of the frame.
    info : dict, optional
        Extra per-frame metadata; merged with the provenance keys below.
    factors : dict, optional
        Unit multipliers keyed by quantity (``'length'``, ``'force'``,
        ``'velocity'``, ``'energy'``, ``'time'``), as returned by
        :func:`fishmol.io.units.lammps_factors`.  ``None`` (the default) or an
        empty dict means the values are already in fishmol units.
    source_format : str, optional
        Registry name of the format this frame came from; recorded in
        ``Atoms.info['source_format']``.
    source_units : str, optional
        Human-readable description of the file's own unit system; recorded in
        ``Atoms.info['source_units']``.

    Returns
    -------
    fishmol.atoms.Atoms
    """
    from fishmol.atoms import Atoms
    from fishmol.utils import as_cell

    positions = np.asarray(positions, dtype=float)
    if positions.ndim == 1:
        positions = positions.reshape(1, 3)

    cell_obj = as_cell(cell)
    lattice = cell_obj.lattice

    if factors:
        length = factors.get('length', 1.0)
        if length != 1.0:
            # Fractional coordinates are dimensionless; only the cell scales.
            if basis in ('Crystal', 'Crys', 'Cr', 'S'):
                pass
            else:
                positions = positions * length
            if lattice is not None:
                cell_obj = as_cell(lattice * length)
        forces = _units.convert(forces, 'force', factors)
        velocities = _units.convert(velocities, 'velocity', factors)
        if energy is not None:
            energy = energy * factors.get('energy', 1.0)
        if timestamp is not None:
            timestamp = timestamp * factors.get('time', 1.0)

    # Provenance is written last so that a value inherited from a frame's
    # previous read (e.g. an .extxyz frame later saved as .traj) cannot
    # masquerade as the format we are reading now.
    meta: Dict[str, Any] = dict(info) if info else {}
    if source_format is not None:
        meta['source_format'] = source_format
    if source_units is not None:
        meta['source_units'] = source_units

    basis = normalise_basis(basis) or 'Cartesian'
    out_basis = normalise_basis(out_basis)
    if out_basis is not None and out_basis != basis:
        if cell_obj.lattice is None:
            raise ValueError(
                f"Cannot convert this frame from the {basis} to the "
                f"{out_basis} basis because it has no cell. Pass cell=... or "
                "read with basis='crystal' to keep the fractional "
                "coordinates."
            )
        if out_basis == 'Cartesian':
            positions = np.dot(positions, cell_obj.lattice)
        else:
            positions = np.dot(positions, np.linalg.inv(cell_obj.lattice))
        basis = out_basis

    return Atoms(
        symbs=np.asarray(list(symbols), dtype='<U2'),
        pos=positions,
        cell=cell_obj,
        basis=basis,
        pbc=tuple(bool(p) for p in np.broadcast_to(np.asarray(pbc), (3,))),
        forces=None if forces is None else np.asarray(forces, dtype=float),
        velocities=None if velocities is None else np.asarray(velocities, dtype=float),
        energy=None if energy is None else float(energy),
        timestamp=None if timestamp is None else float(timestamp),
        info=meta,
    )


@contextlib.contextmanager
def opener(fileobj, mode: str = 'r') -> Iterator[Any]:
    """Yield an open file object for *fileobj*, closing it only if we opened it.

    Parameters
    ----------
    fileobj : str or os.PathLike or file object
        Path to open, or an already-open stream to use as-is.
    mode : str, optional
        Mode passed to :func:`open` when *fileobj* is a path.  Text modes get
        ``encoding='utf-8'`` and ``errors='replace'`` so a stray non-UTF-8 byte
        in a comment line cannot abort a long read.

    Yields
    ------
    file object
    """
    if isinstance(fileobj, (str, bytes, os.PathLike)):
        if 'b' in mode:
            handle = open(fileobj, mode)
        else:
            handle = open(fileobj, mode, encoding='utf-8', errors='replace')
        try:
            yield handle
        finally:
            handle.close()
    else:
        yield fileobj


def expand_symbols(species: Sequence[str], counts: Sequence[int]) -> list:
    """Expand per-species symbols and counts into a per-atom symbol list.

    ``expand_symbols(['Sn', 'S'], [4, 6])`` gives four ``'Sn'`` followed by six
    ``'S'``.  Used by the VASP readers; building a formula string such as
    ``'Sn4S6'`` instead would lose the ordering of repeated species blocks and
    cannot express counts above 9.

    Raises
    ------
    ValueError
        If the two sequences have different lengths.
    """
    if len(species) != len(counts):
        raise ValueError(
            f"Got {len(species)} species name(s) but {len(counts)} count(s): "
            f"{list(species)} vs {list(counts)}."
        )
    out = []
    for symb, n in zip(species, counts):
        out.extend([symb] * int(n))
    return out
