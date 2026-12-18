"""Compare three nearest-neighbour force fits on identical Langevin samples."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from minitdep.chain import Chain
from minitdep.tdep import fit_force_constants


def compare_fits(u, forces):
    x = np.roll(u, -1, axis=-1) - u
    # Each atom feels the right bond derivative minus the left one.
    linear = (x - np.roll(x, 1, axis=-1)).ravel()
    cubic = x**3
    quartic = (cubic - np.roll(cubic, 1, axis=-1)).ravel()
    y = forces.ravel()
    (keff,), r2 = fit_force_constants(u, forces, shells=1)
    yield "harmonic", keff, 0.0, r2

    design = np.column_stack((linear, quartic))
    k, beta = np.linalg.lstsq(design, y, rcond=None)[0]
    residual = y - design @ [k, beta]
    yield "joint", k, beta, 1 - (residual @ residual) / (y @ y)

    # Freeze the harmonic coefficient and fit only the remaining force.
    residual = y - keff * linear
    beta = (quartic @ residual) / (quartic @ quartic)
    residual -= beta * quartic
    yield "sequential", keff, beta, 1 - (residual @ residual) / (y @ y)


if __name__ == "__main__":
    chain = Chain(64, 1.0, 1.0)
    temperatures = np.array([0.5, 2.0])
    us, fs, _, _ = chain.langevin(temperatures, 20000, 0.05, 0.5,
                                 np.random.default_rng(0), sample_every=20, burn=2000)
    print("  T  fit                 k      beta        R²")
    for i, T in enumerate(temperatures):
        for name, k, beta, r2 in compare_fits(us[:, i], fs[:, i]):
            print(f"{T:3.1f}  {name:10}  {k:9.6f} {beta:9.6f} {r2:9.6f}")
