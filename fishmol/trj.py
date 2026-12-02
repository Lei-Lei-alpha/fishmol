"""
Trajectory object for MD post-processing.

Trajectories are loaded through :mod:`fishmol.io`, whose format registry
detects the input automatically, so :class:`Trajectory` reads extended XYZ,
CP2K runs, LAMMPS dumps, VASP ``XDATCAR``/``OUTCAR``/``vasprun.xml`` and ASE
``.traj`` files --- or a whole simulation directory --- through the same
constructor.

Every frame carries its own ``.cell``, so NVT (fixed cell) and NPT (variable
cell) trajectories are equally transparent to callers, and every reader returns
canonical fishmol units (angstrom, fs, eV, eV/A, A/fs).
"""

import numpy as np
import warnings
import os
from typing import Any, List, Optional, Sequence, Tuple, Union

from fishmol.atoms import Atoms
from fishmol import io as _io


class Trajectory:
    """An ordered sequence of :class:`~fishmol.atoms.Atoms` frames.

    Parameters
    ----------
    timestep : float
        Nominal time step between consecutive stored frames in **fs**.  This
        is the frame spacing, not the MD integration step; for a LAMMPS dump,
        whose header records a step counter, pass ``md_timestep=`` if you want
        timestamps derived from that counter instead.
    data : str, optional
        Path to a trajectory file or to a simulation run directory.  The
        format is detected automatically --- extended XYZ (``.xyz``,
        ``.extxyz``), CP2K output, LAMMPS dumps (``.lammpstrj``, ``dump.*``)
        and data files, VASP ``XDATCAR``/``OUTCAR``/``vasprun.xml``/``POSCAR``,
        and ASE ``.traj``.  See :func:`fishmol.io.info` for the full list.
        When supplied the file or directory is read immediately; *natoms*,
        *nframes*, and *frames* are derived from it and must not be passed as well.
    natoms : int, optional
        Number of atoms per frame — required when *data* is not given.
    nframes : int, optional
        Number of frames — required when *data* is not given.
    frames : list of :class:`~fishmol.atoms.Atoms`, optional
        Pre-built frame list — required when *data* is not given.
    index : str or int or slice, optional
        Frame selection passed directly to :func:`fishmol.io.read` ---
        ``':'`` (default) reads every frame, ``-1`` only the last,
        ``'::10'`` every tenth.
    cell : array-like of shape (3, 3) or None, optional
        Fallback cell (lattice vectors as rows, in Å) used when the
        trajectory file does not contain ``Lattice=`` fields — typical for
        NVT output from CP2K ``FORMAT XYZ``.  When the file **does** contain
        ``Lattice=`` in every frame (NPT output) this argument can be omitted
        entirely; the per-frame cell is read automatically.
    cell_path : str, optional
        Explicit path to a .cell file (for CP2K folders).
    frc_path : str, optional
        Explicit path to a force file (e.g., frc-1.xyz).
    vel_path : str, optional
        Explicit path to a velocity file (e.g., vel-1.xyz).
    format : str, optional
        Force a specific reader instead of auto-detecting, e.g.
        ``format='lammps-dump'`` for a dump file with an unusual name.
    **read_kwargs
        Extra options forwarded to the format reader, e.g.
        ``units='real'``, ``md_timestep=0.5`` or ``symbol_of_type={1: 'Fe'}``
        for LAMMPS, ``force_unit='eV/Angstrom'`` for a CP2K run that did not
        use atomic units, or ``basis='crystal'`` to keep fractional
        coordinates instead of the default Cartesian.  See the ``iread_*``
        functions in :mod:`fishmol.io`.

    Attributes
    ----------
    timestep : float
    natoms : int
    nframes : int
    frames : list of Atoms

    Examples
    --------
    NVT — cell supplied by caller (file has no ``Lattice=``):

    >>> cell = [[21.29, 0, 0], [-4.60, 20.79, 0], [-0.97, -1.21, 15.11]]
    >>> traj = Trajectory(timestep=5, data="nvt.xyz", cell=cell)

    NPT — cell read automatically from each frame's ``Lattice=``:

    >>> traj = Trajectory(timestep=5, data="npt.xyz")
    >>> traj.frames[0].cell.lattice   # first-frame cell (3,3) array
    >>> traj.frames[-1].cell.lattice  # last-frame cell (different for NPT)
    
    Folder — automatically discover a CP2K, LAMMPS or VASP run:

    >>> traj = Trajectory(data="test_data")  # CP2K folder

    Other formats, all through the same constructor:

    >>> traj = Trajectory(data="run.lammpstrj")          # LAMMPS dump
    >>> traj = Trajectory(data="XDATCAR", timestep=1.0)  # VASP MD
    >>> traj = Trajectory(data="md.traj")                # ASE trajectory

    LAMMPS runs that did not use ``units metal`` need the style named, since
    the dump file does not record it:

    >>> traj = Trajectory(data="run.lammpstrj", units="real")
    """

    def __init__(
        self,
        data: Optional[str] = None,
        natoms: Optional[int] = None,
        nframes: Optional[int] = None,
        frames: Optional[List[Atoms]] = None,
        index: Optional[Union[int, slice, str]] = None,
        timestep: Optional[float] = None,
        cell: Any = None,
        cell_path: Optional[str] = None,
        frc_path: Optional[str] = None,
        vel_path: Optional[str] = None,
        format: Optional[str] = None,
        **read_kwargs: Any,
    ) -> None:
        self.timestep = timestep if timestep is not None else 5.0
        self.data = data
        self.index = index if index is not None else ':'
        self._cell_fallback = cell
        self.format = format
        self._read_kwargs = dict(read_kwargs)

        if self.data is not None:
            # fishmol.io detects the format and wires up any sidecar files.
            self.natoms, self.nframes, self.frames = _io.read_trajectory_files(
                path=self.data,
                index=self.index,
                timestep=self.timestep,
                cell=cell,
                cell_path=cell_path,
                frc_path=frc_path,
                vel_path=vel_path,
                format=format,
                **read_kwargs,
            )
        else:
            self.natoms = natoms
            self.nframes = nframes
            self.frames = frames if frames is not None else []

    # ── cell convenience property ─────────────────────────────────────────────

    @property
    def cell(self) -> Any:
        """Cell of the first frame (backward-compatible convenience accessor).

        For NVT trajectories this is the same for every frame.  For NPT
        trajectories each frame's ``.cell`` may differ; this property returns
        only the first frame's cell as a summary.

        Returns ``None`` when no frames are loaded or the first frame has no
        cell information.
        """
        if self.frames:
            fc = self.frames[0].cell
            if fc is not None:
                return fc.lattice
        return None

    @property
    def is_npt(self) -> bool:
        """True when consecutive frames have detectably different cells."""
        if not self.frames or len(self.frames) < 2:
            return False
        c0 = getattr(self.frames[0].cell, 'lattice', None)
        c1 = getattr(self.frames[-1].cell, 'lattice', None)
        if c0 is None or c1 is None:
            return False
        return not np.allclose(np.asarray(c0), np.asarray(c1))

    # ── sequence protocol ─────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.frames)

    def __iter__(self):
        return iter(self.frames)

    def __getitem__(self, n: Union[int, slice, Sequence[int]]) -> 'Trajectory':
        """Slice or index frames, returning a new Trajectory.

        The effective timestep is multiplied by the slice step so that
        physical time labels remain correct.
        """
        new_timestep = self.timestep

        if isinstance(n, int):
            if n < 0:
                n += self.nframes
            if n < 0 or n >= self.nframes:
                raise IndexError(
                    f"Frame index {n} is out of range (nframes={self.nframes})."
                )
            frames = [self.frames[n]]

        elif isinstance(n, (tuple, list)):
            frames = [self.frames[x] for x in n]

        elif isinstance(n, slice):
            start = n.start or 0
            stop = n.stop if n.stop is not None else self.nframes
            step = n.step or 1
            frames = [self.frames[x] for x in range(start, stop, step)]
            if self.timestep:
                new_timestep = self.timestep * step

        else:
            raise TypeError(f"Invalid index type: {type(n).__name__!r}.")

        return self.__class__(
            timestep=new_timestep,
            natoms=self.natoms,
            nframes=len(frames),
            frames=frames,
            index=n,
            cell=self._cell_fallback,
            format=self.format,
            **self._read_kwargs,
        )

    # ── I/O ──────────────────────────────────────────────────────────────────

    def write(self, filename: Optional[str] = None,
              format: Optional[str] = None, **kwargs: Any) -> None:
        """Write the trajectory out again.

        The output format follows *filename* unless *format* says otherwise,
        so ``traj.write("out.xyz")`` writes extended XYZ (the default),
        ``traj.write("out.traj")`` writes an ASE trajectory, and
        ``traj.write("out.lammpstrj")`` writes a LAMMPS dump.

        For extended XYZ each frame's cell is encoded as ``Lattice=`` in the
        comment line, so NPT trajectories round-trip correctly through
        :func:`fishmol.io.read`.

        Parameters
        ----------
        filename : str, optional
            Output path.  Defaults to ``"trajectory.xyz"``.  For extended XYZ
            an existing file is never overwritten --- a numeric suffix is
            appended instead and the chosen name is printed.
        format : str, optional
            Force an output format; see :func:`fishmol.io.info`.  Note that
            ``vasp-outcar`` and ``vasp-xml`` are VASP *output* formats and
            cannot be written.
        **kwargs
            Forwarded to the format writer, e.g. ``precision=10`` or
            ``specorder=['Fe', 'H']``.

        Examples
        --------
        >>> traj.write()                                  # trajectory.xyz
        >>> traj.write("thinned.extxyz")
        >>> traj.write("for_ase.traj")
        >>> traj.write("POSCAR", format="vasp-poscar")
        """
        if filename is None:
            filename = "trajectory.xyz"
        if format is None and _io.filetype(filename, read=False) == 'extxyz':
            # Preserve the historical never-overwrite behaviour for XYZ.
            _io.write_extxyz(
                frames=self.frames,
                filename=filename,
                natoms=self.natoms,
                timestep=self.timestep,
                **kwargs,
            )
            return
        kwargs.setdefault('timestep', self.timestep)
        _io.write(filename, self.frames, format=format, **kwargs)

    # ── trajectory operations ─────────────────────────────────────────────────

    def calib(
        self,
        save: bool = False,
        filename: Optional[str] = None,
    ) -> 'Trajectory':
        """Remove centre-of-mass drift, aligning all frames to frame 0.

        Parameters
        ----------
        save : bool
            If True, also write the calibrated trajectory to *filename*.
        filename : str, optional
            Output path when *save* is True.  Defaults to the source filename
            with ``_calibrated`` appended before the extension.

        Returns
-------
        self
            Returns ``self`` to allow method chaining.
        """
        if not self.frames: return self
        com_0 = self.frames[0].calc_com()

        if save:
            if filename is None and self.data is not None and not os.path.isdir(self.data):
                base, ext = os.path.splitext(self.data)
                filename = f"{base}_calibrated.xyz"
            elif filename is None:
                filename = "trajectory_calibrated.xyz"

            for frame in self:
                shift = com_0 - frame.calc_com()
                frame.pos = frame.pos + shift

            self.write(filename=filename)
            print(f"Calibrated trajectory written to {filename!r}")
        else:
            for frame in self:
                shift = com_0 - frame.calc_com()
                frame.pos = frame.pos + shift

        return self

    def wrap2box(
        self,
        center: Tuple[float, float, float] = (0.5, 0.5, 0.5),
        pretty_translation: bool = False,
        eps: float = 1e-7,
    ) -> 'Trajectory':
        """Wrap all atomic positions into the primary unit cell.

        For NPT trajectories each frame is wrapped with its own cell.

        Parameters
        ----------
        center : tuple of float
            Fractional centre of the wrapping target box (default: box centre).
        pretty_translation : bool
            If True, translate positions to minimise fractional coordinates
            (useful for visualisation).
        eps : float
            Small shift applied to the wrapping boundary.

        Returns
        -------
        self
        """
        for frame in self.frames:
            frame.wrap_pos(
                center=center,
                pretty_translation=pretty_translation,
                eps=eps,
            )
        return self


# ── Module-level helper ────────────────────────────────────────────────────────

def frame2atoms(
    frame,
    cell=None,
    basis: str = 'Cartesian',
) -> Atoms:
    """Convert a structured-array frame or an existing :class:`~fishmol.atoms.Atoms` to Atoms.

    This helper exists for backward compatibility with analysis code that calls
    ``frame2atoms`` directly.  The *cell* argument is now optional: when omitted
    and *frame* is already an :class:`~fishmol.atoms.Atoms` instance, the
    frame's own per-frame cell is preserved automatically.  This is the correct
    behaviour for NPT trajectories where each frame carries a different cell.

    Parameters
    ----------
    frame : structured ndarray or :class:`~fishmol.atoms.Atoms`
        Either a NumPy structured array with ``'symbol'`` and ``'position'``
        fields (legacy format produced by the old mmap reader) or an
        :class:`~fishmol.atoms.Atoms` object.
    cell : array-like of shape (3, 3) or cell dataobject or None, optional
        Explicit cell override.  When *None* and *frame* is an
        :class:`~fishmol.atoms.Atoms` instance, the frame's existing cell is
        used unchanged.  When *None* and *frame* is a raw structured array,
        the returned :class:`~fishmol.atoms.Atoms` has no cell set.
    basis : str, optional
        Coordinate system of the positions.  Default: ``'Cartesian'``.

    Returns
    -------
    :class:`~fishmol.atoms.Atoms`
        An Atoms object carrying the resolved cell.

    Examples
    --------
    >>> # NPT: each frame has its own cell — no cell argument needed
    >>> atoms = frame2atoms(traj.frames[i])
    >>> atoms.cell.lattice   # correct per-frame cell

    >>> # Legacy: build from a raw structured array
    >>> atoms = frame2atoms(raw_array, cell=my_cell)
    """
    if isinstance(frame, Atoms):
        if cell is not None:
            # Caller explicitly requests a different cell — build a new Atoms
            return Atoms(symbs=frame.symbs, pos=frame.pos, cell=cell, basis=basis)
        # Preserve the frame's own cell (handles NPT correctly)
        return frame

    # Legacy path: numpy structured array with 'symbol' and 'position' fields
    symbs = frame[:]["symbol"]
    pos = frame[:]["position"]
    return Atoms(symbs=symbs, pos=pos, cell=cell, basis=basis)
