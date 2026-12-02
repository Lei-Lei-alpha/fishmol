"""
Unit systems and conversions for :mod:`fishmol.io`.

fishmol stores every frame in one canonical unit system so that analysis code
never has to ask where a trajectory came from:

===============  ==========================
quantity         canonical fishmol unit
===============  ==========================
length           angstrom (A)
time             femtosecond (fs)
energy           electronvolt (eV)
force            eV/A
velocity         A/fs
stress/pressure  eV/A^3
mass             unified atomic mass unit (u)
===============  ==========================

Readers convert into these units by default and record what they started from
in ``Atoms.info['source_units']``.  Passing ``units='raw'`` to a reader skips
all conversion and hands back whatever the file contained --- useful when you
want to compare byte-for-byte against the original output.

The constants below are the CODATA 2014 values, derived exactly as
``ase.units`` derives them, so round-tripping a trajectory through ASE does not
shift numbers in the last digits.
"""

from typing import Dict, Optional

# ── Fundamental conversion constants (CODATA 2014) ────────────────────────────

#: Bohr radius in angstrom.
BOHR = 0.5291772105638411
#: Hartree in eV.
HARTREE = 27.211386024367243
#: Rydberg in eV.
RYDBERG = 0.5 * HARTREE
#: Hartree/Bohr in eV/A (atomic unit of force).
HARTREE_BOHR = HARTREE / BOHR            # 51.422067090480645
#: Hartree/Bohr^3 in eV/A^3 (atomic unit of pressure).
HARTREE_BOHR3 = HARTREE / BOHR ** 3      # 183.6315353072019
#: Atomic unit of time in fs.
AU_TIME_FS = 0.024188843260586776
#: Bohr per atomic time unit in A/fs (atomic unit of velocity).
AU_VEL_A_FS = BOHR / AU_TIME_FS          # 21.876912627156536
#: GPa in eV/A^3.  One kbar (VASP's "kB") is 0.1 GPa.
GPA = 0.006241509125883258
#: kbar in eV/A^3.
KBAR = 0.1 * GPA
#: bar in eV/A^3.
BAR = 1e-4 * GPA
#: kcal/mol in eV.
KCAL_PER_MOL = 0.04336410390059322
#: kJ/mol in eV.  One kcal is exactly 4.184 kJ.
KJ_PER_MOL = KCAL_PER_MOL / 4.184
#: Joule in eV.
JOULE = 6.241509125883258e18
#: Metre in angstrom.
METRE = 1e10
#: Second in femtosecond.
SECOND = 1e15
#: Kilogram in u.
KILOGRAM = 6.0221408585491615e26
#: Electron mass in u.
ELECTRON_MASS = 5.48579909070e-4


# ── LAMMPS unit styles ────────────────────────────────────────────────────────
#
# Factors multiply a value *from* the LAMMPS style *into* canonical fishmol
# units.  See https://docs.lammps.org/units.html.  Only the quantities fishmol
# actually stores are listed; a missing key means "no conversion known", which
# the readers treat as 1.0 after warning.

LAMMPS_UNITS: Dict[str, Dict[str, float]] = {
    # Angstrom, eV, picosecond
    'metal': {
        'length': 1.0,
        'time': 1e3,                              # ps -> fs
        'energy': 1.0,
        'force': 1.0,
        'velocity': 1e-3,                         # A/ps -> A/fs
        'mass': 1.0,
        'pressure': BAR,                          # bar -> eV/A^3
        'charge': 1.0,
    },
    # Angstrom, kcal/mol, femtosecond
    'real': {
        'length': 1.0,
        'time': 1.0,
        'energy': KCAL_PER_MOL,
        'force': KCAL_PER_MOL,
        'velocity': 1.0,                          # already A/fs
        'mass': 1.0,
        'pressure': 101325.0 * 1e-5 * BAR,        # atm -> eV/A^3
        'charge': 1.0,
    },
    # metre, Joule, second
    'si': {
        'length': METRE,
        'time': SECOND,
        'energy': JOULE,
        'force': JOULE / METRE,
        'velocity': METRE / SECOND,
        'mass': KILOGRAM,
        'pressure': JOULE / METRE ** 3,           # Pa -> eV/A^3
        'charge': 6.241509125883258e18,           # C -> e
    },
    # centimetre, erg, second
    'cgs': {
        'length': 1e8,
        'time': SECOND,
        'energy': 1e-7 * JOULE,
        'force': 1e-7 * JOULE / 1e8,              # dyne -> eV/A
        'velocity': 1e8 / SECOND,
        'mass': 1e-3 * KILOGRAM,
        'pressure': 1e-1 * JOULE / METRE ** 3,    # barye -> eV/A^3
        'charge': 2.081943436819e9,               # statcoulomb -> e
    },
    # Bohr, Hartree, femtosecond (positions in Bohr, velocities in Bohr/aut)
    'electron': {
        'length': BOHR,
        'time': 1.0,
        'energy': HARTREE,
        'force': HARTREE / BOHR,
        'velocity': AU_VEL_A_FS,
        'mass': 1.0,
        'pressure': 1e-9 * GPA,                   # Pa -> eV/A^3
        'charge': 1.0,
    },
    # nanometre, attogram, nanosecond.  Energy, force and pressure are the
    # derived combinations LAMMPS documents for this style, not eV/eV-A/Pa:
    #   energy   = attogram*nm^2/ns^2 = 1e-21 J
    #   force    = attogram*nm/ns^2   = 1e-12 N
    #   pressure = attogram/(nm*ns^2) = 1e6 Pa
    'nano': {
        'length': 10.0,
        'time': 1e6,                              # ns -> fs
        'energy': 1e-21 * JOULE,                  # ag*nm^2/ns^2 -> eV
        'force': 1e-12 * JOULE / METRE,           # ag*nm/ns^2 -> eV/A
        'velocity': 10.0 / 1e6,                   # nm/ns -> A/fs
        'mass': 1e-21 * KILOGRAM,
        'pressure': 1e6 * 1e-9 * GPA,             # ag/(nm*ns^2) -> eV/A^3
        'charge': 1.0,
    },
    # LAMMPS "lj" is dimensionless; nothing to convert.
    'lj': {
        'length': 1.0, 'time': 1.0, 'energy': 1.0, 'force': 1.0,
        'velocity': 1.0, 'mass': 1.0, 'pressure': 1.0, 'charge': 1.0,
    },
}


# ── Named single-quantity units, for reader kwargs such as force_unit= ────────

FORCE_UNITS: Dict[str, float] = {
    'ev/angstrom': 1.0, 'ev/a': 1.0,
    'hartree/bohr': HARTREE_BOHR, 'au': HARTREE_BOHR, 'atomic': HARTREE_BOHR,
    'kcal/mol/angstrom': KCAL_PER_MOL, 'kj/mol/angstrom': KJ_PER_MOL,
    'n': JOULE / METRE,
}

VELOCITY_UNITS: Dict[str, float] = {
    'angstrom/fs': 1.0, 'a/fs': 1.0,
    'bohr/au': AU_VEL_A_FS, 'au': AU_VEL_A_FS, 'atomic': AU_VEL_A_FS,
    'angstrom/ps': 1e-3, 'a/ps': 1e-3,
    'm/s': METRE / SECOND,
}

ENERGY_UNITS: Dict[str, float] = {
    'ev': 1.0,
    'hartree': HARTREE, 'ha': HARTREE, 'au': HARTREE, 'atomic': HARTREE,
    'rydberg': RYDBERG, 'ry': RYDBERG,
    'kcal/mol': KCAL_PER_MOL, 'kj/mol': KJ_PER_MOL,
    'j': JOULE,
}

LENGTH_UNITS: Dict[str, float] = {
    'angstrom': 1.0, 'a': 1.0, 'ang': 1.0,
    'bohr': BOHR, 'au': BOHR, 'atomic': BOHR,
    'nm': 10.0, 'pm': 0.01, 'm': METRE,
}

TIME_UNITS: Dict[str, float] = {
    'fs': 1.0, 'ps': 1e3, 'ns': 1e6, 's': SECOND,
    'au': AU_TIME_FS, 'atomic': AU_TIME_FS,
}

_TABLES = {
    'force': FORCE_UNITS,
    'velocity': VELOCITY_UNITS,
    'energy': ENERGY_UNITS,
    'length': LENGTH_UNITS,
    'time': TIME_UNITS,
}


def factor(quantity: str, unit: str) -> float:
    """Return the multiplier converting *unit* of *quantity* to fishmol units.

    Parameters
    ----------
    quantity : {'force', 'velocity', 'energy', 'length', 'time'}
        Which quantity the unit describes.
    unit : str
        Unit name, case- and whitespace-insensitive (e.g. ``'Hartree/Bohr'``).

    Returns
    -------
    float

    Raises
    ------
    ValueError
        If *quantity* or *unit* is unknown.

    Examples
    --------
    >>> factor('force', 'Hartree/Bohr')      # doctest: +ELLIPSIS
    51.42206...
    >>> factor('energy', 'eV')
    1.0
    """
    try:
        table = _TABLES[quantity]
    except KeyError:
        raise ValueError(
            f"Unknown quantity {quantity!r}; expected one of {sorted(_TABLES)}."
        ) from None
    key = str(unit).strip().lower().replace(' ', '')
    try:
        return table[key]
    except KeyError:
        raise ValueError(
            f"Unknown {quantity} unit {unit!r}; expected one of {sorted(table)}."
        ) from None


def lammps_factors(style: str) -> Dict[str, float]:
    """Return the LAMMPS-style conversion table for *style*.

    Parameters
    ----------
    style : str
        A LAMMPS ``units`` style: ``'metal'``, ``'real'``, ``'si'``, ``'cgs'``,
        ``'electron'``, ``'nano'`` or ``'lj'``.

    Returns
    -------
    dict
        Mapping of quantity name to multiplier into fishmol units.

    Raises
    ------
    ValueError
        If *style* is not a recognised LAMMPS units style.
    """
    key = str(style).strip().lower()
    try:
        return LAMMPS_UNITS[key]
    except KeyError:
        raise ValueError(
            f"Unknown LAMMPS units style {style!r}; expected one of "
            f"{sorted(LAMMPS_UNITS)}."
        ) from None


def convert(value, quantity: str, source: Optional[Dict[str, float]]):
    """Scale *value* by the *source* factor for *quantity*, if any.

    Small helper so readers can stay terse:
    ``forces = convert(forces, 'force', factors)``.  A ``None`` *value* passes
    through untouched, as does a missing *source* (used for ``units='raw'``).
    """
    if value is None or not source:
        return value
    f = source.get(quantity)
    if f is None or f == 1.0:
        return value
    return value * f
