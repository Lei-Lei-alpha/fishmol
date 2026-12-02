"""The canonical unit system and its conversion tables.

Where ASE is installed its ``ase.units`` values are the reference, so a
trajectory round-tripped through ASE does not shift in the last digits.
"""

import numpy as np
import pytest

from fishmol.io import units


def test_constants_match_ase():
    ase_units = pytest.importorskip('ase.units')
    pairs = [
        ('BOHR', units.BOHR, ase_units.Bohr),
        ('HARTREE', units.HARTREE, ase_units.Hartree),
        ('RYDBERG', units.RYDBERG, ase_units.Ry),
        ('HARTREE_BOHR', units.HARTREE_BOHR, ase_units.Hartree / ase_units.Bohr),
        ('HARTREE_BOHR3', units.HARTREE_BOHR3,
         ase_units.Hartree / ase_units.Bohr ** 3),
        ('GPA', units.GPA, ase_units.GPa),
        ('BAR', units.BAR, ase_units.bar),
        ('KCAL_PER_MOL', units.KCAL_PER_MOL, ase_units.kcal / ase_units.mol),
        ('KJ_PER_MOL', units.KJ_PER_MOL, ase_units.kJ / ase_units.mol),
        ('JOULE', units.JOULE, ase_units.J),
        ('METRE', units.METRE, ase_units.m),
        ('KILOGRAM', units.KILOGRAM, ase_units.kg),
    ]
    for name, mine, reference in pairs:
        assert mine == pytest.approx(reference, rel=1e-12), name


def test_atomic_time_and_velocity_units():
    ase_units = pytest.importorskip('ase.units')
    assert units.AU_TIME_FS == pytest.approx(ase_units.AUT / ase_units.fs,
                                             rel=1e-12)
    assert units.AU_VEL_A_FS == pytest.approx(units.BOHR / units.AU_TIME_FS,
                                              rel=1e-12)


def test_kbar_is_a_tenth_of_a_gpa():
    assert units.KBAR == pytest.approx(0.1 * units.GPA)


@pytest.mark.parametrize('quantity, unit, expected', [
    ('energy', 'eV', 1.0),
    ('energy', 'Hartree', units.HARTREE),
    ('energy', 'HARTREE', units.HARTREE),       # case-insensitive
    ('energy', ' hartree ', units.HARTREE),     # whitespace-insensitive
    ('energy', 'Ry', units.RYDBERG),
    ('force', 'eV/Angstrom', 1.0),
    ('force', 'Hartree/Bohr', units.HARTREE_BOHR),
    ('force', 'au', units.HARTREE_BOHR),
    ('velocity', 'A/fs', 1.0),
    ('velocity', 'Bohr/au', units.AU_VEL_A_FS),
    ('velocity', 'Angstrom/ps', 1e-3),
    ('length', 'Bohr', units.BOHR),
    ('length', 'nm', 10.0),
    ('time', 'ps', 1e3),
    ('time', 'au', units.AU_TIME_FS),
])
def test_factor_lookup(quantity, unit, expected):
    assert units.factor(quantity, unit) == pytest.approx(expected, rel=1e-12)


def test_factor_rejects_unknown_quantity():
    with pytest.raises(ValueError, match='Unknown quantity'):
        units.factor('luminosity', 'candela')


def test_factor_rejects_unknown_unit_and_lists_the_valid_ones():
    with pytest.raises(ValueError, match='Unknown energy unit'):
        units.factor('energy', 'calories per fortnight')


# ── LAMMPS unit styles ────────────────────────────────────────────────────────

@pytest.mark.parametrize('style', ['metal', 'real', 'si', 'cgs', 'electron',
                                   'nano', 'lj'])
def test_every_lammps_style_defines_the_quantities_readers_use(style):
    table = units.lammps_factors(style)
    for quantity in ('length', 'time', 'energy', 'force', 'velocity', 'mass',
                     'pressure', 'charge'):
        assert quantity in table, (style, quantity)
        assert table[quantity] > 0


def test_metal_style_is_angstrom_ev_picosecond():
    table = units.lammps_factors('metal')
    assert table['length'] == 1.0
    assert table['energy'] == 1.0
    assert table['force'] == 1.0
    assert table['time'] == pytest.approx(1e3)      # ps -> fs
    assert table['velocity'] == pytest.approx(1e-3)  # A/ps -> A/fs


def test_real_style_is_angstrom_kcalmol_femtosecond():
    table = units.lammps_factors('real')
    assert table['length'] == 1.0
    assert table['time'] == 1.0
    assert table['energy'] == pytest.approx(units.KCAL_PER_MOL)
    assert table['velocity'] == 1.0


def test_electron_style_positions_are_in_bohr():
    assert units.lammps_factors('electron')['length'] == pytest.approx(units.BOHR)


def test_lj_style_is_dimensionless():
    assert set(units.lammps_factors('lj').values()) == {1.0}


def test_lammps_style_is_case_insensitive():
    assert units.lammps_factors('METAL') == units.lammps_factors('metal')


def test_unknown_lammps_style_lists_the_valid_ones():
    with pytest.raises(ValueError, match='Unknown LAMMPS units style'):
        units.lammps_factors('parsecs')


# ── convert() ─────────────────────────────────────────────────────────────────

def test_convert_scales_by_the_named_quantity():
    table = units.lammps_factors('metal')
    got = units.convert(np.ones((2, 3)), 'velocity', table)
    assert np.allclose(got, 1e-3)


def test_convert_passes_none_through():
    assert units.convert(None, 'force', units.lammps_factors('real')) is None


def test_convert_without_a_table_is_a_no_op():
    value = np.ones(3)
    assert units.convert(value, 'force', None) is value
    assert units.convert(value, 'force', {}) is value


def test_convert_ignores_quantities_the_table_does_not_mention():
    value = np.ones(3)
    assert units.convert(value, 'luminosity', {'force': 2.0}) is value


# ── LAMMPS style factors re-derived from SI definitions ───────────────────────

def test_nano_style_derives_from_its_si_definitions():
    """LAMMPS `nano` energy/force/pressure are attogram-nm-ns combinations.

    Treating them as eV / eV-A / Pa made forces from a `units nano` run wrong
    by ~1600x, and the pressure wrong by 1e6.
    """
    ag, nm, ns = 1e-21, 1e-9, 1e-9          # kg, m, s
    table = units.lammps_factors('nano')
    assert table['energy'] == pytest.approx(
        ag * nm ** 2 / ns ** 2 * units.JOULE, rel=1e-12)
    assert table['force'] == pytest.approx(
        ag * nm / ns ** 2 * units.JOULE / units.METRE, rel=1e-12)
    assert table['pressure'] == pytest.approx(
        ag / (nm * ns ** 2) * units.JOULE / units.METRE ** 3, rel=1e-12)
    assert table['length'] == pytest.approx(10.0)
    assert table['velocity'] == pytest.approx(1e-5)
    assert table['time'] == pytest.approx(1e6)


@pytest.mark.parametrize('style, pascals', [
    ('si', 1.0),            # Pa
    ('electron', 1.0),      # Pa
    ('nano', 1e6),          # attogram/(nm*ns^2)
    ('metal', 1e5),         # bar
    ('cgs', 0.1),           # barye
    ('real', 101325.0),     # atm
])
def test_pressure_factors_agree_with_their_pascal_equivalent(style, pascals):
    """A sign slip here is invisible until something reads a pressure."""
    expected = pascals * units.JOULE / units.METRE ** 3
    assert units.lammps_factors(style)['pressure'] == pytest.approx(
        expected, rel=1e-9)
