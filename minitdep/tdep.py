"""TDEP-style fitting of effective harmonic force constants, and exact classical references.

TDEP (Hellman, Abrikosov & Simak 2011/2013) fits the harmonic model F = -Phi u that best
reproduces forces sampled at temperature T, in the least-squares sense. For a ring with
translation symmetry the model has one parameter per neighbour shell:

    F_i = -sum_s k_s (2 u_i - u_{i+s} - u_{i-s}).

The fitted effective potential also gives a free energy F_TDEP = U0 + F_harm(k_eff) with
U0 = <V - V_eff> evaluated over the true ensemble. By the Gibbs-Bogoliubov inequality
(with the averages taken over the true ensemble) this is a lower bound on the exact free energy.
"""
import numpy as np
from scipy.integrate import quad


def fit_force_constants(us, fs, shells=2):
    """Least-squares fit of k_1..k_shells from samples us, fs of shape (S, n)."""
    cols = [2 * us - np.roll(us, -s, axis=-1) - np.roll(us, s, axis=-1) for s in range(1, shells + 1)]
    X = np.stack([c.ravel() for c in cols], axis=1)
    k, *_ = np.linalg.lstsq(X, -fs.ravel(), rcond=None)
    pred = -(X @ k)
    r2 = 1 - np.sum((fs.ravel() - pred) ** 2) / np.sum(fs.ravel() ** 2)
    return k, float(r2)


def dispersion(q, ks):
    """omega(q) for unit masses with shell force constants ks."""
    w2 = sum(2 * k * (1 - np.cos(s * q)) for s, k in enumerate(ks, start=1))
    return np.sqrt(np.maximum(w2, 0.0))


# -- exact classical single-bond statistics (large-N ring = independent bonds) ------
def bond_partition(chain, T):
    f = lambda x: np.exp(-chain.bond_energy(x) / T)
    L = 12 * np.sqrt(T / chain.k) + 2
    return quad(f, -L, L, limit=200)[0]


def bond_moment(chain, T, g):
    L = 12 * np.sqrt(T / chain.k) + 2
    Z = bond_partition(chain, T)
    return quad(lambda x: g(x) * np.exp(-chain.bond_energy(x) / T), -L, L, limit=200)[0] / Z


def exact_free_energy_per_bond(chain, T):
    """Configurational free energy per bond (kinetic part is the same for any potential)."""
    return -T * np.log(bond_partition(chain, T))


def harmonic_free_energy_per_bond(k, T):
    return -T * np.log(np.sqrt(2 * np.pi * T / k))


def exact_keff(chain, T):
    """The TDEP fit for a nearest-neighbour chain converges to k_eff = <x V'(x)>/<x^2> = T/<x^2>."""
    return T / bond_moment(chain, T, lambda x: x**2)


def scp_keff(chain, T):
    """Self-consistent phonon (Hartree) approximation: k = k0 + 3 beta <x^2>, <x^2> = T / k."""
    return 0.5 * (chain.k + np.sqrt(chain.k**2 + 12 * chain.beta * T))


def tdep_free_energy_per_bond(chain, T, k_eff):
    """U0 + F_harm(k_eff), with U0 = <V(x)> - k_eff/2 <x^2> over the exact ensemble."""
    U0 = bond_moment(chain, T, chain.bond_energy) - 0.5 * k_eff * bond_moment(chain, T, lambda x: x**2)
    return U0 + harmonic_free_energy_per_bond(k_eff, T)


def upper_free_energy_per_bond(chain, T, k0):
    """Gibbs–Bogoliubov bound for a single bond with a harmonic trial spring."""
    if T <= 0 or k0 <= 0:
        raise ValueError("T and k0 must be positive")
    s = T / k0
    correction = 0.5 * (chain.k - k0) * s + 0.75 * chain.beta * s**2
    return harmonic_free_energy_per_bond(k0, T) + correction
