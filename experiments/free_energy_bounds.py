"""Compare phase crossings from exact and variational single-bond energies."""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minitdep.chain import Chain
from minitdep.tdep import (exact_free_energy_per_bond, exact_keff, scp_keff,
                           tdep_free_energy_per_bond, upper_free_energy_per_bond)

A = Chain(n=64, k=1.0, beta=0.1)
B = Chain(n=64, k=0.5, beta=0.5)
DE = 0.04


def lower(chain, T):
    return tdep_free_energy_per_bond(chain, T, exact_keff(chain, T))


def upper(chain, T):
    return upper_free_energy_per_bond(chain, T, scp_keff(chain, T))


def main():
    temperatures = np.linspace(0.05, 1.6, 311)
    example = Chain(k=1.0, beta=1.0)
    print(f"SCP stiffness at k = beta = T = 1: {scp_keff(example, 1):.6f}")
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    ax.axhline(0, color="#586370", lw=1)
    for name, energy, color, style in [
        ("TDEP (both lower)", lower, "#067867", "--"),
        ("Exact", exact_free_energy_per_bond, "#15345d", "-"),
        ("SCP (both upper)", upper, "#bd5018", "-."),
    ]:
        def delta(T):
            return DE + energy(B, T) - energy(A, T)

        values = np.array([delta(T) for T in temperatures])
        changes = np.flatnonzero(np.diff(np.signbit(values)))
        roots = [brentq(delta, temperatures[i], temperatures[i+1]) for i in changes]
        print(f"{name}: F(1)={energy(example, 1):.6f}, crossings={roots}")
        ax.plot(temperatures, values, style, lw=2, color=color,
                label=f"{name}    " + ", ".join(f"{t:.3f}" for t in roots))
        ax.scatter(roots, np.zeros(len(roots)), s=24, color=color, zorder=3)

    ax.set(xlabel="Temperature T", ylabel=r"$\Delta F = 0.04 + F_B - F_A$ per bond",
           title="Phase B is stable where the free-energy difference is negative",
           xlim=(temperatures[0], temperatures[-1]))
    ax.grid(alpha=0.16)
    ax.legend(title="Per-phase energies and crossing temperatures", frameon=False,
              loc="upper left")
    fig.savefig(ROOT / "figures" / "free_energy_bounds.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
