"""Regenerate every figure and number in the README (a few minutes on a laptop CPU)."""
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from minitdep.chain import Chain
from minitdep.tdep import (dispersion, exact_free_energy_per_bond, exact_keff, fit_force_constants,
                           harmonic_free_energy_per_bond, scp_keff)

N, DT, GAMMA = 64, 0.05, 0.5
T0 = time.time()
OUT = {"n_atoms": N, "dt": DT, "langevin_gamma": GAMMA}


def sample(chain, temps, rng, steps=80_000, burn=8_000, every=20):
    us, fs, u, v = chain.langevin(temps, steps, DT, GAMMA, rng, sample_every=every, burn=burn)
    return us, fs, u, v


def tdep_per_temperature(chain, temps, us, fs, shells=2):
    rows = []
    for b, T in enumerate(temps):
        k, r2 = fit_force_constants(us[:, b], fs[:, b], shells=shells)
        x = np.roll(us[:, b], -1, axis=-1) - us[:, b]
        U0 = chain.bond_energy(x).mean() + 0.5 * chain.k2 * 0 - 0.5 * k[0] * np.mean(x**2)
        rows.append(dict(T=float(T), k_fit=k.tolist(), r2=r2, mean_x2=float(np.mean(x**2)),
                         U0=float(U0), F_tdep=float(U0 + harmonic_free_energy_per_bond(k[0], T)),
                         F_tdep_no_U0=float(harmonic_free_energy_per_bond(k[0], T)),
                         k_exact=float(exact_keff(chain, T)), k_scp=float(scp_keff(chain, T)),
                         F_exact=float(exact_free_energy_per_bond(chain, T)),
                         F_harm=float(harmonic_free_energy_per_bond(chain.k, T))))
    return rows


def sed_peaks(chain, T, rng, n_steps=2**15, every=2):
    """Phonon peaks from the spectral energy density of an NVE run started from an
    equilibrated Langevin state at temperature T."""
    _, _, u, v = chain.langevin(np.array([T]), 20_000, DT, GAMMA, rng, sample_every=10**9)
    vs = chain.verlet(u, v, n_steps, DT, record_every=every)[:, 0]   # (time, n)
    vq = np.fft.fft(vs, axis=1)                                       # spatial FT
    X = np.abs(np.fft.fft(vq * np.hanning(len(vq))[:, None], axis=0)) ** 2
    nt = len(vq)
    spec = X[: nt // 2 + 1].copy()
    spec[1 : nt // 2] += X[nt - 1 : nt // 2 : -1]   # fold +omega and -omega together
    w = 2 * np.pi * np.fft.rfftfreq(nt, d=DT * every)
    q = 2 * np.pi * np.fft.fftfreq(chain.n)
    pos = np.where((q > 0) & (q <= np.pi))[0]
    peaks = [float(w[1 + np.argmax(spec[1:, j])]) for j in pos]
    return q[pos], np.array(peaks), w, spec[:, pos]


def main():
    rng = np.random.default_rng(2026)
    # 1. Effective force constants vs temperature --------------------------------
    fpu = Chain(N, k=1.0, beta=1.0)
    temps = np.array([0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0])
    us, fs, _, _ = sample(fpu, temps, rng)
    rows = tdep_per_temperature(fpu, temps, us, fs)
    OUT["keff_fpu_beta1"] = rows
    print("keff", [(r["T"], round(r["k_fit"][0], 3), round(r["k_exact"], 3), round(r["k_scp"], 3), round(r["k_fit"][1], 4)) for r in rows],
          f"{time.time() - T0:.0f}s")

    # 2. Phonon dispersion measured from MD vs TDEP ------------------------------
    disp = {}
    for T in [0.1, 1.0]:
        q, pk, w, spec = sed_peaks(fpu, T, rng)
        k_fit = [r for r in rows if np.isclose(r["T"], T)][0]["k_fit"]
        disp[T] = dict(q=q.tolist(), md_peaks=pk.tolist(), tdep=dispersion(q, k_fit).tolist(),
                       harmonic=dispersion(q, [fpu.k]).tolist(),
                       rel_err_tdep=float(np.mean(np.abs(pk - dispersion(q, k_fit)) / pk)),
                       rel_err_harmonic=float(np.mean(np.abs(pk - dispersion(q, [fpu.k])) / pk)))
        if T == 1.0:
            sed_plot = (q, w, spec)
        print("sed", T, disp[T]["rel_err_tdep"], disp[T]["rel_err_harmonic"], f"{time.time() - T0:.0f}s")
    OUT["dispersion"] = {str(k): v for k, v in disp.items()}

    # 3. A toy phase competition ---------------------------------------------------
    A = Chain(N, k=1.0, beta=0.1)
    Bp = Chain(N, k=0.5, beta=0.5)
    dE = 0.04  # static energy of phase B above phase A, per bond
    tt = np.linspace(0.05, 1.6, 18)
    usA, fsA, _, _ = sample(A, tt, rng)
    usB, fsB, _, _ = sample(Bp, tt, rng)
    rA, rB = tdep_per_temperature(A, tt, usA, fsA, shells=1), tdep_per_temperature(Bp, tt, usB, fsB, shells=1)
    dF = {
        "exact": np.array([b["F_exact"] - a["F_exact"] for a, b in zip(rA, rB)]) + dE,
        "harmonic (T = 0 force constants)": np.array([b["F_harm"] - a["F_harm"] for a, b in zip(rA, rB)]) + dE,
        "TDEP, F_harm(k_eff) only": np.array([b["F_tdep_no_U0"] - a["F_tdep_no_U0"] for a, b in zip(rA, rB)]) + dE,
        "TDEP, U0 + F_harm(k_eff)": np.array([b["F_tdep"] - a["F_tdep"] for a, b in zip(rA, rB)]) + dE,
    }
    fine = np.linspace(0.05, 1.6, 400)
    exact_fine = np.array([exact_free_energy_per_bond(Bp, T) - exact_free_energy_per_bond(A, T) for T in fine]) + dE

    def crossings(T, y):
        """All sign changes of y(T), by linear interpolation."""
        return [float(T[i] - y[i] * (T[i + 1] - T[i]) / (y[i + 1] - y[i]))
                for i in np.where(np.sign(y[:-1]) != np.sign(y[1:]))[0]]

    g = lambda T: exact_free_energy_per_bond(Bp, T) - exact_free_energy_per_bond(A, T) + dE
    Tc_exact = [brentq(g, a, b) for a, b in zip(fine[:-1], fine[1:]) if np.sign(g(a)) != np.sign(g(b))]
    OUT["phase_competition"] = {
        "A": {"k": A.k, "beta": A.beta}, "B": {"k": Bp.k, "beta": Bp.beta}, "dE_B_minus_A": dE, "T": tt.tolist(),
        "dF": {k: v.tolist() for k, v in dF.items()},
        "transition_temperatures": {"exact (quadrature)": Tc_exact,
                                    **{k: crossings(tt, v) for k, v in dF.items() if k != "exact"}},
        "keff_A": [r["k_fit"][0] for r in rA], "keff_B": [r["k_fit"][0] for r in rB],
    }
    print("Tc", OUT["phase_competition"]["transition_temperatures"], f"{time.time() - T0:.0f}s")
    OUT["runtime_s"] = round(time.time() - T0, 1)
    (ROOT / "results" / "summary.json").write_text(json.dumps(OUT, indent=2))

    # Figures ----------------------------------------------------------------------
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.4))
    Ts = [r["T"] for r in rows]
    ax[0].plot(Ts, [r["k_fit"][0] for r in rows], "o", ms=8, label="TDEP fit to MD forces")
    tt2 = np.linspace(0.02, 2.0, 100)
    ax[0].plot(tt2, [exact_keff(fpu, T) for T in tt2], "k-", label=r"exact: $T/\langle x^2\rangle$")
    ax[0].plot(tt2, [scp_keff(fpu, T) for T in tt2], "--", color="C2", label="self-consistent phonon")
    ax[0].plot(tt2, 1 + 3 * fpu.beta * tt2, ":", color="C3", label=r"1st-order: $k+3\beta T/k$")
    ax[0].axhline(1.0, color="gray", lw=1, label="harmonic")
    ax[0].set(xlabel="temperature T", ylabel=r"effective nearest-neighbour $k_{eff}$", title=r"FPU-$\beta$ chain ($k=1,\ \beta=1$)", ylim=(0.8, 3.2))
    ax[0].legend(fontsize=8)
    q, w, spec = sed_plot
    ax[1].pcolormesh(q, w, np.log10(spec / spec.max(axis=0, keepdims=True) + 1e-8), shading="nearest", cmap="Greys", vmin=-4, vmax=0)
    d1 = disp[1.0]
    ax[1].plot(q, d1["md_peaks"], "o", color="C1", ms=4, label="MD spectral peak")
    ax[1].plot(q, d1["tdep"], "-", color="C0", label="TDEP dispersion")
    ax[1].plot(q, d1["harmonic"], "--", color="C3", label="harmonic dispersion")
    ax[1].set(ylim=(0, 4), xlabel="wavevector q", ylabel=r"$\omega$", title="Phonons at T = 1 (spectral energy density)")
    ax[1].legend(fontsize=8)
    ax[2].plot(fine, exact_fine, "k-", lw=2, label="exact")
    for (k, v), st in zip(list(dF.items())[1:], ["--", ":", "o"]):
        ax[2].plot(tt, v, st, label=k, ms=6)
    ax[2].axhline(0, color="gray", lw=1)
    ax[2].set(xlabel="temperature T", ylabel=r"$F_B-F_A$ per bond", title="Phase B (softer, more anharmonic) vs phase A", ylim=(-0.06, 0.06))
    ax[2].fill_between(fine, -0.06, 0.06, where=exact_fine < 0, color="C2", alpha=0.12, label="B stable (exact)")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "tdep_results.png", dpi=150)
    print(json.dumps(OUT["phase_competition"]["transition_temperatures"], indent=1))


if __name__ == "__main__":
    main()
