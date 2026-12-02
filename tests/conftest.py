"""Shared fixtures for the fishmol test suite."""

import os

import numpy as np
import pytest

#: Repository root, so tests can reach the committed sample trajectories.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')


def repo(*parts):
    """Path to a file committed in the repository."""
    return os.path.join(ROOT, *parts)


def data(*parts):
    """Path to a file under ``tests/data``."""
    return os.path.join(DATA, *parts)


# ── Committed sample trajectories ─────────────────────────────────────────────

#: LAMMPS NPT dump: 91 frames, 48 atoms, triclinic, columns ``id type x y z``.
LAMMPS_DUMP = repo('test_lammps', 'Ti0.1Zr0.9Mn0.9V0.1Fe0.5Ni0.5_npt.lammpstrj')
#: The matching LAMMPS data file (ASE-written, no ``Masses`` section).
LAMMPS_DATA = repo('test_lammps', 'Ti0.1Zr0.9Mn0.9V0.1Fe0.5Ni0.5.data')
#: Extended XYZ in the legacy fishmol comment dialect.
XYZ_LEGACY = repo('docs', 'test', 'cage1-test.xyz')
#: Extended XYZ in CP2K's native comment dialect.
XYZ_CP2K = repo('docs', 'test', 'cage1_test_traj.xyz')

#: Cell of the LAMMPS fixture, read out of ``*.data`` by hand.
LAMMPS_CELL = np.array([
    [9.8933883149609372, 0.0, 0.0],
    [-4.9116672599413009, 8.5504169100992158, 0.0],
    [-0.00033071158019214739, -0.0032133923777716636, 7.9363828800207079],
])

#: Cell of the legacy XYZ fixture, read out of its comment line by hand.
CAGE1_CELL = np.array([
    [21.2944, 0.0, 0.0],
    [-4.6030371123, 20.7909480472, 0.0],
    [-0.9719093466, -1.2106211379, 15.1054299403],
])

#: Element mapping for the LAMMPS fixture's seven atom types.
LAMMPS_TYPES = {1: 'Fe', 2: 'H', 3: 'Mn', 4: 'Ni', 5: 'Ti', 6: 'V', 7: 'Zr'}


@pytest.fixture
def lammps_dump():
    return LAMMPS_DUMP


@pytest.fixture
def xyz_legacy():
    return XYZ_LEGACY


@pytest.fixture
def xyz_cp2k():
    return XYZ_CP2K


@pytest.fixture
def ase_vasp_dir():
    """Directory of ASE's VASP test data, or skip when ASE is not installed."""
    ase = pytest.importorskip('ase')
    path = os.path.join(os.path.dirname(ase.__file__), 'test', 'testdata', 'vasp')
    if not os.path.isdir(path):
        pytest.skip('ASE test data not available in this installation')
    return path


@pytest.fixture
def water_frames():
    """Three synthetic water frames with cell, forces, velocities and energy."""
    from fishmol.atoms import Atoms

    rng = np.random.default_rng(20261202)
    frames = []
    for i in range(3):
        frames.append(Atoms(
            symbs=['O', 'H', 'H'],
            pos=[[0.0, 0.0, 0.1 * i], [0.0, 0.76, -0.48], [0.0, -0.76, -0.48]],
            cell=np.diag([10.0, 11.0, 12.0 + i]),
            pbc=(1, 1, 1),
            forces=rng.normal(size=(3, 3)),
            velocities=rng.normal(size=(3, 3)) * 1e-3,
            energy=-14.0 - i,
            timestamp=5.0 * i,
            info={'step': i},
        ))
    return frames
