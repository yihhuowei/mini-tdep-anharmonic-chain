"""Classical anharmonic chain: N unit masses on a ring, bond potential

    V(x) = k/2 x^2 + beta/4 x^4,   x = u_{i+1} - u_i   (FPU-beta),

optionally plus a harmonic second-neighbour spring k2. Units: m = k_B = 1.

Molecular dynamics uses the BAOAB Langevin splitting (Leimkuhler & Matthews 2013) for
sampling and plain velocity Verlet for the microcanonical segments used to measure phonon
spectra. A leading batch axis lets many temperatures run in one vectorised loop.
"""
import numpy as np


class Chain:
    def __init__(self, n=64, k=1.0, beta=0.0, k2=0.0):
        self.n, self.k, self.beta, self.k2 = n, k, beta, k2

    def bond_energy(self, x):
        return 0.5 * self.k * x**2 + 0.25 * self.beta * x**4

    def bond_force(self, x):  # dV/dx
        return self.k * x + self.beta * x**3

    def forces(self, u):
        x = np.roll(u, -1, axis=-1) - u          # bond i connects atom i and i+1
        f = self.bond_force(x)
        F = f - np.roll(f, 1, axis=-1)           # atom i: +f_i from bond i, -f_{i-1}
        if self.k2:
            x2 = np.roll(u, -2, axis=-1) - u
            f2 = self.k2 * x2
            F += f2 - np.roll(f2, 2, axis=-1)
        return F

    def energy(self, u):
        x = np.roll(u, -1, axis=-1) - u
        E = self.bond_energy(x).sum(-1)
        if self.k2:
            E += 0.5 * self.k2 * ((np.roll(u, -2, axis=-1) - u) ** 2).sum(-1)
        return E

    # -- dynamics -----------------------------------------------------------------
    def langevin(self, T, steps, dt, gamma, rng, u=None, v=None, sample_every=50, burn=0):
        """BAOAB Langevin dynamics at temperature(s) T (scalar or (B,) array).
        Returns sampled displacements and forces, each (n_samples, B, n)."""
        T = np.atleast_1d(np.asarray(T, float))
        B = len(T)
        u = np.zeros((B, self.n)) if u is None else u
        v = rng.standard_normal((B, self.n)) * np.sqrt(T)[:, None] if v is None else v
        F = self.forces(u)
        c1 = np.exp(-gamma * dt)
        c2 = np.sqrt((1 - c1**2) * T)[:, None]
        us, fs = [], []
        for s in range(steps):
            v += 0.5 * dt * F
            u += 0.5 * dt * v
            v = c1 * v + c2 * rng.standard_normal(v.shape)
            u += 0.5 * dt * v
            F = self.forces(u)
            v += 0.5 * dt * F
            if s >= burn and s % sample_every == 0:
                uc = u - u.mean(axis=1, keepdims=True)  # remove the free translation mode
                us.append(uc.copy())
                fs.append(F.copy())
        return np.array(us), np.array(fs), u, v

    def verlet(self, u, v, steps, dt, record_every=1):
        """Microcanonical trajectory; returns velocities (n_records, B, n)."""
        F = self.forces(u)
        vs = []
        for s in range(steps):
            v = v + 0.5 * dt * F
            u = u + dt * v
            F = self.forces(u)
            v = v + 0.5 * dt * F
            if s % record_every == 0:
                vs.append(v.copy())
        return np.array(vs)
