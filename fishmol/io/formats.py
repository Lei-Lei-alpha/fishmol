"""
Format registry and shared plumbing for :mod:`fishmol.io`.

This module holds everything that is *not* specific to one file format:

* :class:`FormatSpec` plus :func:`register` --- the plugin table.  Adding a new
  trajectory format means writing one module with an ``iread_<name>``
  generator and calling :func:`register` once; nothing in ``fishmol`` needs to
  change.
* :func:`filetype` --- name- and content-based format detection.
* :func:`string2index` / :func:`index2range` --- the ``':'``, ``'-1'``,
  ``'3:10:2'`` frame-selection syntax.
* :class:`FrameChunk` / :class:`FrameIterator` --- lazy frame access, so a
  reader can index a multi-gigabyte dump by byte offset and only materialise
  the frames that were actually asked for.

Writing a new format plugin
---------------------------

::

    # mypkg/gromacs.py
    from fishmol.io.formats import FormatSpec, register

    def iread_gromacs_xtc(fileobj, index=':', **kwargs):
        ...
        yield atoms

    register(FormatSpec(
        name='gromacs-xtc',
        description='GROMACS compressed trajectory',
        module='mypkg.gromacs',
        exts=('.xtc',),
        binary=True,
    ))

Third-party packages can skip the explicit :func:`register` call by exposing a
``fishmol.ioformats`` entry point whose value is a :class:`FormatSpec` (or a
list of them); those are picked up automatically on import.
"""

import fnmatch
import importlib
import os
import re
from dataclasses import dataclass
from itertools import islice
from typing import Any, Callable, Dict, Iterator, Optional, Tuple, Union

#: How many bytes :func:`filetype` sniffs when matching ``magic`` patterns.
PEEK_BYTES = 50_000

#: Entry-point group scanned for third-party :class:`FormatSpec` objects.
ENTRY_POINT_GROUP = 'fishmol.ioformats'


class UnknownFormatError(ValueError):
    """Raised when a file's trajectory format cannot be determined."""


# ── The registry ──────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class FormatSpec:
    """Declarative description of one trajectory file format.

    Attributes
    ----------
    name : str
        Registry key, e.g. ``'lammps-dump'``.  Hyphens map to underscores when
        deriving function names, so ``'lammps-dump'`` looks for
        ``iread_lammps_dump`` / ``write_lammps_dump`` in *module*.
    description : str
        One-line human-readable description, shown by :func:`fishmol.io.info`.
    module : str
        Importable module path holding the reader/writer.  Imported lazily, so
        registering a format costs nothing until it is used.
    exts : tuple of str
        Filename extensions, lower-case and including the dot.
    globs : tuple of str
        :mod:`fnmatch` patterns matched against the *basename*.  Needed for
        extension-less VASP files (``OUTCAR``, ``XDATCAR``, ``POSCAR``).
    magic : tuple of bytes
        Byte prefixes identifying the format by content.
    magic_regex : bytes, optional
        Regular expression matched against the first :data:`PEEK_BYTES` bytes
        with ``re.M | re.S``.  Used for LAMMPS dumps, which are only reliably
        identified by their ``ITEM: TIMESTEP`` records.
    binary : bool
        True when the reader needs the file opened in binary mode.
    multi : bool
        True for trajectory formats, False for single-structure formats
        (``POSCAR``, LAMMPS ``.data``).
    can_write : bool
        True when *module* also provides a ``write_<name>`` function.
    """

    name: str
    description: str
    module: str
    exts: Tuple[str, ...] = ()
    globs: Tuple[str, ...] = ()
    magic: Tuple[bytes, ...] = ()
    magic_regex: Optional[bytes] = None
    binary: bool = False
    multi: bool = True
    can_write: bool = False

    # -- function resolution ---------------------------------------------------

    @property
    def _funcname(self) -> str:
        return self.name.replace('-', '_')

    def load_module(self):
        """Import and return the module implementing this format."""
        try:
            return importlib.import_module(self.module)
        except ImportError as exc:
            raise UnknownFormatError(
                f"Format {self.name!r} needs module {self.module!r}, which "
                f"could not be imported: {exc}"
            ) from exc

    def reader(self) -> Callable[..., Iterator]:
        """Return the ``iread_<name>`` generator function for this format."""
        mod = self.load_module()
        func = getattr(mod, 'iread_' + self._funcname, None)
        if func is None:
            raise UnknownFormatError(
                f"{self.module}.iread_{self._funcname}() is missing, so "
                f"format {self.name!r} cannot be read."
            )
        return func

    def writer(self) -> Callable[..., None]:
        """Return the ``write_<name>`` function for this format."""
        mod = self.load_module()
        func = getattr(mod, 'write_' + self._funcname, None)
        if func is None:
            raise UnknownFormatError(
                f"Format {self.name!r} ({self.description}) is read-only; "
                f"{self.module}.write_{self._funcname}() does not exist."
            )
        return func

    # -- detection helpers -----------------------------------------------------

    def match_name(self, basename: str) -> bool:
        """True when *basename* matches one of this format's globs."""
        return any(fnmatch.fnmatch(basename, pat) for pat in self.globs)

    def match_ext(self, ext: str) -> bool:
        """True when *ext* (lower-case, with dot) is one of this format's."""
        return ext in self.exts

    def match_magic(self, data: bytes) -> bool:
        """True when *data* starts with (or matches) this format's magic."""
        if self.magic_regex is not None:
            if re.match(self.magic_regex, data, re.M | re.S):
                return True
        return any(data.startswith(m) for m in self.magic)


#: All known formats, keyed by name.  Insertion order is detection priority.
registry: Dict[str, FormatSpec] = {}


def register(spec: FormatSpec, replace: bool = False) -> FormatSpec:
    """Add *spec* to the registry.

    Parameters
    ----------
    spec : FormatSpec
        The format to register.
    replace : bool, optional
        Allow overwriting an already-registered name.  Default False, which
        raises instead, so two plugins cannot silently shadow each other.

    Returns
    -------
    FormatSpec
        The registered spec, so this can be used as a one-liner.

    Raises
    ------
    ValueError
        If *spec.name* is already registered and *replace* is False.
    """
    if spec.name in registry and not replace:
        raise ValueError(
            f"Format {spec.name!r} is already registered "
            f"({registry[spec.name].description}). Pass replace=True to "
            "override it."
        )
    registry[spec.name] = spec
    return spec


def get(name: str) -> FormatSpec:
    """Look up a registered format by name.

    Raises
    ------
    UnknownFormatError
        If *name* is not registered.
    """
    try:
        return registry[name]
    except KeyError:
        raise UnknownFormatError(
            f"Unknown format {name!r}. Known formats: "
            f"{', '.join(sorted(registry))}."
        ) from None


def load_entry_points() -> None:
    """Register :class:`FormatSpec` objects advertised by installed packages.

    Scans the :data:`ENTRY_POINT_GROUP` entry-point group.  Failures are
    ignored so a broken third-party plugin cannot stop ``fishmol`` importing.
    """
    try:
        from importlib.metadata import entry_points
    except ImportError:         # pragma: no cover - Python < 3.8
        return
    try:
        eps = entry_points()
        selected = (eps.select(group=ENTRY_POINT_GROUP)
                    if hasattr(eps, 'select')
                    else eps.get(ENTRY_POINT_GROUP, []))
    except Exception:           # pragma: no cover - defensive
        return
    for ep in selected:
        try:
            value = ep.load()
            specs = value if isinstance(value, (list, tuple)) else [value]
            for spec in specs:
                if isinstance(spec, FormatSpec):
                    register(spec, replace=True)
        except Exception:       # pragma: no cover - defensive
            continue


# ── Format detection ──────────────────────────────────────────────────────────

def _peek(path: str, nbytes: int = PEEK_BYTES) -> bytes:
    try:
        with open(path, 'rb') as fh:
            return fh.read(nbytes)
    except OSError:
        return b''


def filetype(path: str, read: bool = True) -> str:
    """Guess the trajectory format of *path*.

    Detection order, chosen because the target formats split cleanly into
    name-identified and content-identified ones:

    1. **Directories** --- probed as a simulation run folder
       (see :func:`fishmol.io.sniff_run_folder`).
    2. **Basename globs** --- the only way to spot ``OUTCAR``, ``XDATCAR``,
       ``vasprun.xml`` or ``POSCAR``, which have no meaningful extension.
    3. **Extension**.
    4. **Magic bytes / regex** over the first :data:`PEEK_BYTES` bytes --- the
       only reliable way to spot a LAMMPS text dump, whose extension is
       arbitrary, and an ASE ``.traj``.

    Parameters
    ----------
    path : str
        File or directory path.
    read : bool, optional
        Whether content sniffing is allowed.  Pass False when choosing an
        output format for a file that does not exist yet.

    Returns
    -------
    str
        A registered format name.

    Raises
    ------
    UnknownFormatError
        If no format matches.
    """
    path = os.fspath(path)

    if os.path.isdir(path):
        from fishmol.io import sniff_run_folder
        found = sniff_run_folder(path)
        if found is None:
            raise UnknownFormatError(
                f"{path!r} is a directory but holds no recognisable CP2K, "
                "LAMMPS or VASP output."
            )
        return found[0]

    basename = os.path.basename(path)
    ext = os.path.splitext(basename)[1].lower()

    for spec in registry.values():
        if spec.match_name(basename):
            return spec.name

    for spec in registry.values():
        if spec.match_ext(ext):
            return spec.name

    if read and os.path.isfile(path):
        data = _peek(path)
        if not data:
            raise UnknownFormatError(f"Empty file: {path!r}")
        for spec in registry.values():
            if spec.match_magic(data):
                return spec.name

    raise UnknownFormatError(
        f"Could not determine the trajectory format of {path!r}. Pass "
        "format='...' explicitly; known formats: "
        f"{', '.join(sorted(registry))}."
    )


# ── Frame selection ───────────────────────────────────────────────────────────

def string2index(spec: Union[str, int, slice, None]) -> Union[int, slice]:
    """Convert a frame-selection string to an ``int`` or ``slice``.

    Parameters
    ----------
    spec : str or int or slice or None
        ``':'`` or ``'all'`` or None for every frame, ``'-1'`` for the last,
        ``'3:10:2'`` for a strided range, or an already-built int/slice.

    Returns
    -------
    int or slice

    Examples
    --------
    >>> string2index(':')
    slice(None, None, None)
    >>> string2index('-1')
    -1
    >>> string2index('3:10:2')
    slice(3, 10, 2)
    """
    if spec is None:
        return slice(None)
    if isinstance(spec, slice):
        return spec
    if isinstance(spec, bool):
        raise ValueError(f"Cannot use {spec!r} as a frame index.")
    if isinstance(spec, int):
        return spec
    text = str(spec).strip()
    if text in (':', '', 'all', '::'):
        return slice(None)
    if ':' not in text:
        try:
            return int(text)
        except ValueError:
            raise ValueError(
                f"Cannot parse frame index {spec!r}; expected something like "
                "':', '-1', '10' or '3:10:2'."
            ) from None
    parts = text.split(':')
    if len(parts) > 3:
        raise ValueError(
            f"Cannot parse frame index {spec!r}; a slice takes at most "
            "start:stop:step."
        )
    try:
        bits = [None if p.strip() == '' else int(p) for p in parts]
    except ValueError:
        raise ValueError(
            f"Cannot parse frame index {spec!r}; slice bounds must be integers."
        ) from None
    return slice(*bits)


def index2range(index: Union[int, slice], length: int) -> range:
    """Resolve *index* against a known frame count.

    Parameters
    ----------
    index : int or slice
        Already normalised by :func:`string2index`.
    length : int
        Total number of frames available.

    Returns
    -------
    range
        The frame numbers to read, in order.

    Raises
    ------
    IndexError
        If an integer *index* is out of range.
    """
    if isinstance(index, int) and not isinstance(index, bool):
        n = index if index >= 0 else length + index
        if n < 0 or n >= length:
            raise IndexError(
                f"Frame index {index} is out of range (the file has {length} "
                "frame(s))."
            )
        return range(n, n + 1)
    return range(length)[index]


def as_slice(index: Union[int, slice, str, None]) -> slice:
    """Normalise any frame selection into a :class:`slice`.

    An integer ``n`` becomes ``slice(n, n + 1)``, except that ``-1`` must map
    to ``slice(-1, None)`` so it means "the last frame" rather than an empty
    range.
    """
    index = string2index(index)
    if isinstance(index, slice):
        return index
    return slice(index, (index + 1) or None)


def wants_list(index: Union[int, slice, str, None]) -> bool:
    """True when *index* selects a sequence of frames rather than exactly one."""
    return not isinstance(string2index(index), int)


# ── Lazy frames ───────────────────────────────────────────────────────────────

class FrameChunk:
    """A cheap handle on one frame that has not been parsed yet.

    Format readers build one chunk per frame while scanning the file --- a
    chunk normally stores just a byte offset --- and :class:`FrameIterator`
    calls :meth:`build` only on the chunks the caller actually selected.
    Subclasses must implement :meth:`build`.
    """

    __slots__ = ()

    def build(self, **kwargs):
        """Parse this frame and return a :class:`fishmol.atoms.Atoms`."""
        raise NotImplementedError


class CallableChunk(FrameChunk):
    """A :class:`FrameChunk` wrapping a plain callable.

    Convenience for readers that already have a closure per frame::

        CallableChunk(lambda **kw: parse(fd, offset, **kw))
    """

    __slots__ = ('_func',)

    def __init__(self, func: Callable[..., Any]) -> None:
        self._func = func

    def build(self, **kwargs):
        return self._func(**kwargs)


class FrameIterator:
    """Turn a chunk generator into an indexable, lazy frame generator.

    Parameters
    ----------
    ichunks : callable
        ``ichunks(fileobj)`` yielding :class:`FrameChunk` objects in file
        order.

    Notes
    -----
    Positive slices are served with :func:`itertools.islice`, so only the
    requested prefix of the file is ever touched.  Negative indices need the
    total frame count, so the chunk list is materialised first --- cheap,
    because chunks are just offsets, not parsed frames.
    """

    def __init__(self, ichunks: Callable[..., Iterator[FrameChunk]]) -> None:
        self.ichunks = ichunks

    def __call__(self, fileobj, index=':', **kwargs) -> Iterator:
        sl = as_slice(index)
        for chunk in self.select(fileobj, sl):
            yield chunk.build(**kwargs)

    def select(self, fileobj, sl: slice) -> Iterator[FrameChunk]:
        """Yield just the chunks selected by *sl*."""
        negative = (
            any(v is not None and v < 0 for v in (sl.start, sl.stop))
            or (sl.step is not None and sl.step < 0)
        )
        if not negative:
            return islice(self.ichunks(fileobj), sl.start, sl.stop, sl.step)
        chunks = list(self.ichunks(fileobj))
        return (chunks[i] for i in index2range(sl, len(chunks)))


def count_frames(ichunks: Callable[..., Iterator[FrameChunk]], fileobj) -> int:
    """Number of frames *ichunks* would yield for *fileobj*, without parsing."""
    return sum(1 for _ in ichunks(fileobj))
