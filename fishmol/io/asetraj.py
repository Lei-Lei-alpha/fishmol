"""
ASE ``.traj`` reader and writer --- without depending on ASE.

A ``.traj`` file is an ASE *ULM* container: a tiny binary archive of numbered
"items", each holding a JSON dictionary whose values are either inline or
references to raw ndarray bytes elsewhere in the file.  The layout is fully
documented in ``ase/io/ulm.py`` and reimplemented here so fishmol can read and
write ASE trajectories with nothing but the standard library.

Container layout
----------------

::

    0:    b'- of Ulm'            8-byte magic (legacy files use b'AFFormat')
    8:    b'ASE-Trajectory  '    16-byte tag, space-padded
    24:   version                int64
    32:   nitems                 int64   <- number of valid frames
    40:   pos0                   int64   <- byte offset of the offsets table
    48:   raw ndarray bytes, 8-byte aligned, padded with b'#'
    pos0: offsets[nitems]        int64 each, byte offset of one item
    ...
    <offset>:   n                int64, byte length of this item's JSON
    <offset>+8: JSON blob        n bytes of UTF-8

``pos0`` **moves** as a file grows (the table is resized 1 -> 42 -> 42^2 ...),
so it must always be read from bytes 40:48 rather than assumed to be 48; byte
48 can hold a stale ``-1`` from the initial header.  Likewise only the first
``nitems`` entries of the table are valid --- the rest is zero padding.

Item dictionaries
-----------------

Inside an item's JSON, a key ending in ``'.'`` is a **reference**, not data:

* ``{"positions.": {"ndarray": [[48, 3], "float64", 80]}}`` --- an ndarray of
  the given shape and dtype stored as raw bytes at absolute offset 80.
* ``{"calculator.": {...}}`` --- a nested group (no ``"ndarray"`` key).

``cell``, ``pbc``, ``energy``, ``stress`` and ``info`` are plain inline JSON.

Sticky header
-------------

``numbers``, ``pbc``, ``masses`` and ``constraints`` are written only in item 0
and inherited by later frames, unless the composition changes mid-run --- in
which case they reappear from that item onward and must override the header.

Units
-----

ASE uses angstrom and eV, so positions, cell, energy, forces and stress need no
conversion.  ``momenta`` is mass x velocity in ASE units, which converts to
fishmol's A/fs as ``momenta / masses[:, None] * ase.units.fs``; the factor is
hard-coded here as :data:`ASE_VELOCITY_TO_A_PER_FS`.

The masses used for that division come from :data:`fishmol.data.elements`,
whose values differ from ASE's IUPAC-2016 table in the fifth digit (H is
1.00794 rather than 1.008).  Momenta therefore round-trip **exactly** through
``.traj``, while velocities derived from them agree with ASE's own to about
1e-5 relative --- the reader keeps the masses it used in
``Atoms.info['masses']`` so the writer can invert the conversion without loss.
"""

import json
import os
import struct
from typing import Any, Dict, Iterator, List, Optional, Union

import numpy as np

from fishmol.io._build import make_atoms
from fishmol.io.formats import FormatSpec, index2range, register, string2index

#: Accepted ULM magic prefixes (``b'AFFormat'`` is the pre-version-3 spelling).
MAGIC = (b'- of Ulm', b'AFFormat')
#: The ULM tag that identifies an ASE trajectory.
TAG = 'ASE-Trajectory'
#: ULM container version written by :func:`write_ase_traj`.
ULM_VERSION = 3
#: Trajectory-level format version (distinct from the ULM container version).
TRAJ_VERSION = 1
#: ``ase.__version__`` string recorded in the file.  Kept deliberately low so
#: ASE never raises ``VersionTooOldError`` when reading what fishmol wrote.
ASE_VERSION = '3.22.1'
#: Offsets-table growth factor used by ASE (``ase/io/ulm.py`` ``N1``).
N1 = 42

#: ``ase.units.fs``: one femtosecond in ASE's internal time unit.  ASE momenta
#: are ``mass * velocity`` with velocity in A per ASE-time, so dividing by the
#: masses and multiplying by this gives A/fs.
ASE_VELOCITY_TO_A_PER_FS = 0.09822694788464063

#: Per-atom arrays fishmol knows how to map onto :class:`~fishmol.atoms.Atoms`.
_CALC_SCALARS = ('energy', 'free_energy', 'magmom')


class InvalidTrajectoryError(ValueError):
    """Raised when a file is not a readable ASE ``.traj``."""


class Group(dict):
    """Marks a dict that must be written as a ULM *child group*, not inline.

    In an ULM item, ``{"calculator.": {...}}`` is a nested group while
    ``{"info": {...}}`` is an inline JSON object, and ASE's reader treats the
    two very differently --- a group becomes a sub-``Reader``, so writing
    ``info`` as a group makes ``ase.io.read`` fail.  The contents do not reveal
    which is intended, so :class:`UlmWriter` keys off this type instead.
    """


# ── ULM container ─────────────────────────────────────────────────────────────

class UlmReader:
    """Minimal read-only ULM container reader.

    Parameters
    ----------
    fd : file object
        Stream opened in binary mode and seekable.

    Attributes
    ----------
    tag : str
        The container's tag (``'ASE-Trajectory'`` for a ``.traj``).
    version : int
        ULM container version.
    offsets : list of int
        Byte offset of each item, length ``nitems``.

    Examples
    --------
    >>> with open('md.traj', 'rb') as fd:          # doctest: +SKIP
    ...     r = UlmReader(fd)
    ...     len(r), r.tag
    """

    def __init__(self, fd) -> None:
        self.fd = fd
        fd.seek(0)
        magic = fd.read(8)
        if magic not in MAGIC:
            raise InvalidTrajectoryError(
                f"Not an ULM/ASE file: expected the magic bytes "
                f"{MAGIC[0]!r}, got {magic!r}."
            )
        self.tag = fd.read(16).decode('ascii', errors='replace').rstrip()
        header = fd.read(24)
        if len(header) < 24:
            raise InvalidTrajectoryError(
                "Truncated ULM header: the file ends before byte 48."
            )
        self.version, nitems, pos0 = struct.unpack('<3q', header)
        self.little_endian = True
        if nitems < 0 or pos0 < 0:
            # A big-endian file: the int64s need byteswapping.
            self.version, nitems, pos0 = struct.unpack('>3q', header)
            self.little_endian = False
        self.nitems = int(nitems)
        self.pos0 = int(pos0)

        fd.seek(self.pos0)
        raw = fd.read(8 * self.nitems)
        if len(raw) < 8 * self.nitems:
            raise InvalidTrajectoryError(
                f"Truncated ULM offsets table: expected {self.nitems} entries "
                f"at byte {self.pos0}."
            )
        fmt = ('<' if self.little_endian else '>') + f'{self.nitems}q'
        self.offsets: List[int] = list(struct.unpack(fmt, raw))

    def __len__(self) -> int:
        return self.nitems

    def item(self, i: int) -> Dict[str, Any]:
        """Return the raw JSON dictionary of item *i* (dotted keys intact)."""
        self.fd.seek(self.offsets[i])
        size_bytes = self.fd.read(8)
        if len(size_bytes) < 8:
            raise InvalidTrajectoryError(f"Truncated ULM item {i}.")
        fmt = '<q' if self.little_endian else '>q'
        (size,) = struct.unpack(fmt, size_bytes)
        blob = self.fd.read(size)
        if len(blob) < size:
            raise InvalidTrajectoryError(
                f"Truncated ULM item {i}: expected {size} JSON bytes."
            )
        data = json.loads(blob.decode('utf-8'))
        if isinstance(data, dict):
            data.pop('_little_endian', None)
        return data

    def array(self, node: Dict[str, Any]) -> np.ndarray:
        """Dereference an ``{'ndarray': [shape, dtype, offset]}`` node."""
        shape, dtype_name, offset = node['ndarray']
        dtype = np.dtype(dtype_name)
        count = int(np.prod(shape)) if len(shape) else 1
        self.fd.seek(int(offset))
        raw = self.fd.read(count * dtype.itemsize)
        if len(raw) < count * dtype.itemsize:
            raise InvalidTrajectoryError(
                f"Truncated ndarray at byte {offset}: wanted "
                f"{count * dtype.itemsize} bytes, got {len(raw)}."
            )
        arr = np.frombuffer(raw, dtype=dtype, count=count)
        if not self.little_endian:
            arr = arr.byteswap().view(arr.dtype.newbyteorder())
        return arr.reshape(tuple(int(s) for s in shape))

    def resolve(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Strip dotted keys, loading ndarrays and recursing into groups.

        Parameters
        ----------
        data : dict
            A raw item dictionary from :meth:`item`.

        Returns
        -------
        dict
            The same contents with ``'positions.'`` -> ``'positions'`` (an
            ndarray) and ``'calculator.'`` -> ``'calculator'`` (a nested dict).
        """
        out: Dict[str, Any] = {}
        for key, value in data.items():
            if key.endswith('.') and isinstance(value, dict):
                name = key[:-1]
                if 'ndarray' in value:
                    out[name] = self.array(value)
                else:
                    out[name] = self.resolve(value)
            else:
                out[key] = value
        return out


def _inline_array(value) -> Optional[np.ndarray]:
    """Decode an inline ``{"__ndarray__": [shape, dtype, flat]}`` JSON value."""
    if isinstance(value, dict) and '__ndarray__' in value:
        shape, dtype, flat = value['__ndarray__']
        return np.asarray(flat, dtype=dtype).reshape(tuple(shape))
    return None


# ── Reading ───────────────────────────────────────────────────────────────────

def iread_ase_traj(fileobj, index: Union[str, int, slice] = ':',
                   timestep: Optional[float] = None, **kwargs) -> Iterator:
    """Iterate over the frames of an ASE ``.traj`` file.

    Parameters
    ----------
    fileobj : str or file object
        Path to the ``.traj``, or a seekable binary stream.
    index : str or int or slice, optional
        Frame selection.
    timestep : float, optional
        Time between frames in fs; sets ``Atoms.timestamp``.  ASE trajectories
        record no time of their own unless the writer put one in ``info``, in
        which case that value wins.

    Yields
    ------
    fishmol.atoms.Atoms
        ``velocities`` is derived from ``momenta`` and the masses, ``forces``
        and ``energy`` come from the stored calculator results, and the file's
        own ``info`` dictionary is merged into ``Atoms.info``.

    Raises
    ------
    InvalidTrajectoryError
        If the file is not an ULM container, or its tag is not
        ``'ASE-Trajectory'``.

    Examples
    --------
    >>> frames = list(iread_ase_traj('md.traj', '-10:'))   # doctest: +SKIP
    >>> frames[0].forces.shape                             # doctest: +SKIP
    """
    opened = False
    if isinstance(fileobj, (str, bytes, os.PathLike)):
        fd = open(fileobj, 'rb')
        opened = True
    else:
        fd = fileobj
    try:
        reader = UlmReader(fd)
        if reader.tag != TAG:
            raise InvalidTrajectoryError(
                f"This is an ULM file but its tag is {reader.tag!r}, not "
                f"{TAG!r}, so it is not an ASE trajectory."
            )
        if len(reader) == 0:
            return

        header = reader.resolve(reader.item(0))
        sticky = {
            'numbers': header.get('numbers'),
            'pbc': header.get('pbc', [False, False, False]),
            'masses': header.get('masses'),
        }

        for position in index2range(string2index(index), len(reader)):
            data = reader.resolve(reader.item(position))
            # numbers/pbc/masses live in item 0 unless the composition
            # changed, in which case they reappear and must override.
            if data.get('numbers') is not None:
                sticky['numbers'] = data['numbers']
                sticky['pbc'] = data.get('pbc', sticky['pbc'])
                sticky['masses'] = data.get('masses', sticky['masses'])
            yield _build(data, sticky, position, timestep)
    finally:
        if opened:
            fd.close()


def _build(data: Dict[str, Any], sticky: Dict[str, Any], position: int,
           timestep: Optional[float]):
    """Turn one resolved ULM item into an :class:`~fishmol.atoms.Atoms`."""
    from fishmol.data import atomic_masses, symbol_from_z

    numbers = data.get('numbers', sticky['numbers'])
    if numbers is None:
        raise InvalidTrajectoryError(
            f"Frame {position} has no atomic numbers and neither does the "
            "file header, so the species are unknown."
        )
    numbers = np.asarray(numbers).reshape(-1).astype(int)
    symbols = [symbol_from_z(z) for z in numbers]

    positions = data.get('positions')
    if positions is None:
        raise InvalidTrajectoryError(
            f"Frame {position} of this .traj has no positions."
        )
    positions = np.asarray(positions, dtype=float)

    cell = data.get('cell')
    if cell is not None:
        cell = np.asarray(cell, dtype=float)
        if cell.shape != (3, 3) or not cell.any():
            cell = None

    pbc = data.get('pbc', sticky['pbc'])
    pbc = tuple(bool(p) for p in np.asarray(pbc).reshape(-1)[:3]) or (0, 0, 0)
    if len(pbc) != 3:
        pbc = (0, 0, 0)

    masses = data.get('masses', sticky['masses'])
    if masses is None:
        masses = np.asarray([atomic_masses[z] if z < len(atomic_masses) else 1.0
                             for z in numbers], dtype=float)
    else:
        masses = np.asarray(masses, dtype=float)

    velocities = None
    momenta = data.get('momenta')
    if momenta is not None:
        momenta = np.asarray(momenta, dtype=float)
        safe = np.where(masses > 0, masses, 1.0)[:, None]
        velocities = momenta / safe * ASE_VELOCITY_TO_A_PER_FS

    calc = data.get('calculator') or {}
    forces = calc.get('forces')
    if forces is not None:
        forces = np.asarray(forces, dtype=float)
    energy = calc.get('energy')

    info: Dict[str, Any] = {'frame': position}
    raw_info = data.get('info')
    if isinstance(raw_info, dict):
        for key, value in raw_info.items():
            decoded = _inline_array(value)
            info[key] = value if decoded is None else decoded
    for key in _CALC_SCALARS:
        if key in calc and key != 'energy':
            info[key] = calc[key]
    if 'stress' in calc:
        info['stress'] = np.asarray(calc['stress'], dtype=float)
    if 'tags' in data:
        info['tags'] = np.asarray(data['tags'])
    if calc.get('name'):
        info['calculator'] = calc['name']
    info['masses'] = masses

    timestamp = info.get('time')
    if timestamp is None and timestep is not None:
        timestamp = position * timestep

    return make_atoms(
        symbols=symbols,
        positions=positions,
        cell=cell,
        pbc=pbc,
        forces=forces,
        velocities=velocities,
        energy=energy,
        timestamp=timestamp,
        info=info,
        source_format='ase-traj',
        source_units='A, eV, eV/A',
    )


def nframes_ase_traj(path) -> int:
    """Number of frames in a ``.traj`` file, read straight from its header."""
    with open(path, 'rb') as fd:
        return len(UlmReader(fd))


# ── Writing ───────────────────────────────────────────────────────────────────

class UlmWriter:
    """Minimal ULM container writer.

    The offsets table is pre-sized to ``max(1, nitems)`` rounded up to a
    multiple of :data:`N1`, so no table relocation is ever needed.  ``nitems``
    (byte 32) and ``pos0`` (byte 40) are patched in place at the end, which is
    why the output stream must be seekable.

    Parameters
    ----------
    fd : file object
        Writable, seekable, binary stream.
    nitems : int
        Number of items that will be written.
    tag : str, optional
        Container tag; defaults to ``'ASE-Trajectory'``.
    """

    def __init__(self, fd, nitems: int, tag: str = TAG) -> None:
        self.fd = fd
        self.capacity = max(N1, ((max(1, nitems) + N1 - 1) // N1) * N1)
        self.offsets: List[int] = []
        self.tag = tag
        fd.seek(0)
        fd.write(f'- of Ulm{tag:16}'.encode('ascii'))
        # version, nitems (patched later), pos0 = 48
        fd.write(struct.pack('<3q', ULM_VERSION, 0, 48))
        self.pos0 = 48
        fd.write(b'\x00' * (8 * self.capacity))

    def _align(self) -> int:
        """Pad to the next 8-byte boundary (ASE pads with ``b'#'``)."""
        pos = self.fd.tell()
        rest = pos % 8
        if rest:
            self.fd.write(b'#' * (8 - rest))
            pos += 8 - rest
        return pos

    def write_item(self, payload: Dict[str, Any]) -> None:
        """Write one item; *payload* may contain ndarrays at any depth."""
        data = self._stage(payload)
        offset = self.fd.tell()
        blob = json.dumps(data).encode('utf-8')
        self.fd.write(struct.pack('<q', len(blob)))
        self.fd.write(blob)
        self.offsets.append(offset)

    def _stage(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Write every ndarray in *payload* and return the JSON-able mirror.

        :class:`Group` values become ULM child groups (dotted key); any other
        dict is written inline as plain JSON, matching how ASE stores
        ``calculator`` versus ``info``.
        """
        out: Dict[str, Any] = {}
        for key, value in payload.items():
            if value is None:
                continue
            if isinstance(value, Group):
                out[key + '.'] = self._stage(value)
            elif isinstance(value, dict):
                out[key] = value
            elif isinstance(value, np.ndarray) and value.ndim > 0:
                arr = np.ascontiguousarray(value)
                if arr.dtype.byteorder == '>':
                    arr = arr.astype(arr.dtype.newbyteorder('<'))
                offset = self._align()
                self.fd.write(arr.tobytes())
                out[key + '.'] = {
                    'ndarray': [list(arr.shape), arr.dtype.name, offset]
                }
            elif isinstance(value, np.generic):
                out[key] = value.item()
            else:
                out[key] = value
        return out

    def close(self) -> None:
        """Write the offsets table and patch ``nitems``/``pos0``."""
        n = len(self.offsets)
        self.fd.seek(self.pos0)
        self.fd.write(struct.pack(f'<{n}q', *self.offsets))
        self.fd.seek(32)
        self.fd.write(struct.pack('<q', n))
        self.fd.seek(40)
        self.fd.write(struct.pack('<q', self.pos0))
        self.fd.seek(0, os.SEEK_END)


def write_ase_traj(fileobj, frames, **kwargs) -> None:
    """Write frames to an ASE ``.traj`` file readable by ``ase.io.read``.

    Parameters
    ----------
    fileobj : str or file object
        Output path, or a writable **seekable** binary stream.  The ULM format
        patches two header integers after the data, so a pipe will not work.
    frames : iterable of fishmol.atoms.Atoms
        Frames to write.  ``forces`` and ``energy`` are stored as
        single-point calculator results; ``velocities`` are converted back to
        ASE momenta using each frame's masses.

    Raises
    ------
    ValueError
        If *frames* is empty, or a symbol cannot be mapped to an element.

    Examples
    --------
    >>> write_ase_traj('out.traj', frames)                # doctest: +SKIP
    >>> import ase.io; ase.io.read('out.traj', ':')       # doctest: +SKIP
    """
    from fishmol.data import atomic_masses, atomic_numbers

    frames = list(frames)
    if not frames:
        raise ValueError("write_ase_traj() got no frames to write.")

    opened = False
    if isinstance(fileobj, (str, bytes, os.PathLike)):
        fd = open(fileobj, 'wb+')
        opened = True
    else:
        fd = fileobj

    try:
        writer = UlmWriter(fd, len(frames))
        previous_numbers = None
        previous_pbc = None

        for i, frame in enumerate(frames):
            try:
                numbers = np.asarray([atomic_numbers[str(s)] for s in frame.symbs],
                                     dtype=np.int64)
            except KeyError as exc:
                raise ValueError(
                    f"Frame {i} contains the symbol {exc.args[0]!r}, which is "
                    "not a chemical element, so it cannot be written to a "
                    ".traj file (ASE stores atomic numbers, not labels)."
                ) from None

            lattice = getattr(frame.cell, 'lattice', None)
            cell = (np.asarray(lattice, dtype=float).tolist() if lattice is not None
                    else [[0.0] * 3] * 3)
            pbc = [bool(p) for p in frame.pbc]

            payload: Dict[str, Any] = {}
            first = i == 0
            changed = (previous_numbers is None
                       or not np.array_equal(numbers, previous_numbers)
                       or pbc != previous_pbc)
            if first or changed:
                if first:
                    payload['version'] = TRAJ_VERSION
                    payload['ase_version'] = ASE_VERSION
                payload['pbc'] = pbc
                payload['numbers'] = numbers
            previous_numbers, previous_pbc = numbers, pbc

            payload['positions'] = np.asarray(frame.to_cart().pos, dtype=float)
            payload['cell'] = cell

            masses = frame.info.get('masses')
            if masses is None:
                masses = np.asarray(
                    [atomic_masses[z] if z < len(atomic_masses) else 1.0
                     for z in numbers], dtype=float)
            else:
                masses = np.asarray(masses, dtype=float)

            if frame.velocities is not None:
                payload['momenta'] = (np.asarray(frame.velocities, dtype=float)
                                      / ASE_VELOCITY_TO_A_PER_FS
                                      * masses[:, None])

            calc: Dict[str, Any] = Group()
            if frame.energy is not None:
                calc['energy'] = float(frame.energy)
            if frame.forces is not None:
                calc['forces'] = np.asarray(frame.forces, dtype=float)
            stress = frame.info.get('stress')
            if stress is not None:
                calc['stress'] = np.asarray(stress, dtype=float).reshape(-1).tolist()
            if calc:
                calc['name'] = 'unknown'
                payload['calculator'] = calc

            # 'source_format'/'source_units' describe where the frame was
            # read from, not what this file is, so they must not be stored.
            info = {k: v for k, v in frame.info.items()
                    if k not in ('masses', 'stress', 'tags', 'charges',
                                 'selective_dynamics', 'source_format',
                                 'source_units', 'frame')
                    and _json_safe(v)}
            if frame.timestamp is not None:
                info['time'] = float(frame.timestamp)
            if info:
                payload['info'] = info

            writer.write_item(payload)

        writer.close()
    finally:
        if opened:
            fd.close()


def _json_safe(value) -> bool:
    """True when *value* can go straight into the item's inline JSON."""
    return isinstance(value, (str, int, float, bool, type(None)))


register(FormatSpec(
    name='ase-traj',
    description='ASE trajectory (ULM container)',
    module='fishmol.io.asetraj',
    exts=('.traj',),
    magic=(b'- of UlmASE-Trajectory', b'AFFormatASE-Trajectory'),
    binary=True,
    multi=True,
    can_write=True,
))
