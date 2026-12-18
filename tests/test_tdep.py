import numpy as np

from minitdep.chain import Chain
from minitdep.tdep import (bond_moment, exact_free_energy_per_bond, exact_keff, fit_force_constants,
                           harmonic_free_energy_per_bond, scp_keff, tdep_free_energy_per_bond, upper_free_energy_per_bond)


def test_forces_are_minus_energy_gradient():
    rng = np.random.default_rng(0)
    c = Chain(n=10, k=1.0, beta=1.5, k2=0.3)
    u = 0.3 * rng.standard_normal(10)
    eps = 1e-6
    num = np.array([-(c.energy(u + eps * e) - c.energy(u - eps * e)) / (2 * eps) for e in np.eye(10)])
    assert np.allclose(c.forces(u), num, atol=1e-6)


def test_fit_recovers_harmonic_constants_exactly():
    rng = np.random.default_rng(1)
    c = Chain(n=16, k=1.3, k2=0.2)
    us = rng.standard_normal((50, 16))
    k, r2 = fit_force_constants(us, c.forces(us), shells=3)
    assert np.allclose(k, [1.3, 0.2, 0.0], atol=1e-10) and r2 > 0.999999


def test_harmonic_limits():
    c = Chain(k=2.0, beta=0.0)
    assert np.isclose(exact_keff(c, 0.5), 2.0, rtol=1e-6)
    assert np.isclose(exact_free_energy_per_bond(c, 0.5), harmonic_free_energy_per_bond(2.0, 0.5), rtol=1e-6)


def test_tdep_free_energy_is_a_lower_bound():
    c = Chain(k=1.0, beta=2.0)
    for T in [0.1, 0.5, 1.0]:
        k = exact_keff(c, T)
        assert tdep_free_energy_per_bond(c, T, k) <= exact_free_energy_per_bond(c, T) + 1e-12
        assert scp_keff(c, T) > c.k


def test_md_temperature_and_fit():
    rng = np.random.default_rng(2)
    c = Chain(n=32, k=1.0, beta=1.0)
    us, fs, u, v = c.langevin(np.array([0.5]), 40_000, 0.05, 1.0, rng, sample_every=20, burn=4000)
    k, _ = fit_force_constants(us[:, 0], fs[:, 0], shells=1)
    assert abs(k[0] - exact_keff(c, 0.5)) / exact_keff(c, 0.5) < 0.05


def test_free_energy_bounds():
    chain = Chain(k=1.0, beta=1.0)
    for T in (0.2, 0.5, 1.0, 2.0):
        lower = tdep_free_energy_per_bond(chain, T, exact_keff(chain, T))
        exact = exact_free_energy_per_bond(chain, T)
        k0 = scp_keff(chain, T)
        upper = upper_free_energy_per_bond(chain, T, k0)
        assert lower <= exact <= upper
        for scale in (0.99, 1.01):
            assert upper < upper_free_energy_per_bond(chain, T, scale * k0)


def test_exact_keff_matches_quartic_force_projection():
    chain = Chain(k=1.3, beta=0.8)
    for T in (0.2, 0.5, 1.0, 2.0):
        m2 = bond_moment(chain, T, lambda x: x**2)
        m4 = bond_moment(chain, T, lambda x: x**4)
        expected = chain.k + chain.beta * m4 / m2
        assert np.isclose(exact_keff(chain, T), expected, rtol=1e-9, atol=0)
