# Mini-TDEP: temperature-dependent phonons and phase stability, from scratch

> **AI-assisted self-study reproduction.** The first paragraph below describes my own work at Academia Sinica. The code, figures and the rest of this text were written mostly by AI coding assistants (Claude and Codex) as a learning exercise. It reproduces published results on a small scale and is not independent research.

At Academia Sinica I used TDEP (temperature-dependent effective potentials) as a black box to compute pressure–temperature phase diagrams of IV–VI chalcogenides. This repository rebuilds the core idea on a system small enough that **every TDEP number can be checked against an exact answer**: a classical anharmonic chain with bond potential

$$V(x)=\tfrac{k}{2}x^2+\tfrac{\beta}{4}x^4 .$$

For a long nearest-neighbour chain the bond stretches are independent. Exact classical averages and free energies then reduce to one-dimensional integrals, and every approximation can be scored. Three questions:

1. Does a least-squares fit of a harmonic model to MD forces (the TDEP step) recover the correct temperature-dependent stiffness? How does it compare with self-consistent phonon theory?
2. Does the resulting dispersion match the phonons actually present in the MD?
3. When two phases compete through vibrational free energy, what do harmonic theory, a naive TDEP free energy, and the proper TDEP free energy $U_0+F_{harm}(\Phi_{eff})$ predict?

## Results

![results](figures/tdep_results.png)

### 1. Effective stiffness (left)

Langevin MD (BAOAB, 64 atoms on a ring) at nine temperatures, $k=\beta=1$. Fitting $F=-\Phi u$ with nearest- and next-nearest-neighbour constants gives:

| T | 0.05 | 0.2 | 0.5 | 1.0 | 2.0 |
|---|---|---|---|---|---|
| TDEP fit to MD forces | 1.124 | 1.377 | 1.719 | 2.125 | 2.714 |
| exact, $T/\langle x^2\rangle$ | 1.125 | 1.381 | 1.727 | 2.137 | 2.733 |
| self-consistent phonon | 1.132 | 1.422 | 1.823 | 2.303 | 3.000 |

* TDEP reproduces the exact effective stiffness to better than 1% at every temperature. The fitted second-neighbour constant stays below 0.006 in magnitude, as it should for a nearest-neighbour potential.
* The self-consistent phonon (Hartree) approximation overestimates the stiffening by up to 10% at $T=2$. It assumes Gaussian bond fluctuations, but the real distribution has lighter tails than a Gaussian.
* The fit quality $R^2$ drops from 0.993 to 0.857 as $T$ rises. That is the part of the forces no harmonic model can represent, and the quantity TDEP's third- and fourth-order terms are meant to capture.

#### Nearest-neighbour fits on the same MD samples

[Fit comparison](experiments/quartic_fit.py) with 900 configurations per temperature, seed 0 and $k=\beta=1$. The sequential fit fixes the harmonic coefficient before fitting the residual, and all scores use the full atomic forces.

| $T$ | Fit | $k$ | $\beta$ | $R^2$ |
|---|---|---:|---:|---:|
| 0.5 | Harmonic only | 1.724846 | — | 0.924111 |
| 0.5 | Joint | 1.000000 | 1.000000 | 1.000000 |
| 0.5 | Sequential | 1.724846 | 0.317412 | 0.948199 |
| 2.0 | Harmonic only | 2.743736 | — | 0.854673 |
| 2.0 | Joint | 1.000000 | 1.000000 | 1.000000 |
| 2.0 | Sequential | 2.743736 | 0.296264 | 0.897728 |

### 2. Phonons in the MD (centre)

The spectral energy density of a microcanonical run at $T=1$ shows where the vibrational energy actually sits. Its peaks follow the TDEP dispersion $\omega(q)=2\sqrt{k_{eff}}\,|\sin(q/2)|$ with a **1.4%** mean relative error, against **32%** for the bare harmonic dispersion. At $T=0.1$ the errors are 0.5% and 9.8%.

### 3. Phase competition (right)

Two "phases" with the same mass: A ($k=1,\ \beta=0.1$) and B (softer, $k=0.5$, but more anharmonic, $\beta=0.5$, and 0.04 higher in static energy per bond). B's lower frequencies give it more vibrational entropy, but its stiffness grows faster with temperature.

| method | B is stable for |
|---|---|
| exact (quadrature) | **0.189 < T < 1.052** |
| harmonic, T = 0 force constants | T > 0.115 (never re-enters) |
| TDEP, $F_{harm}(k_{eff})$ only | never |
| TDEP, $U_0 + F_{harm}(k_{eff})$ | **0.185 < T < 1.257** |

* Harmonic theory gets the qualitative answer wrong. The exact result is a **re-entrant** stability window: B wins only at intermediate temperature, then loses again as anharmonic stiffening removes its entropy advantage.
* Leaving out $U_0=\langle V\rangle-\tfrac12 k_{eff}\langle x^2\rangle$ is a real and easy mistake, and it makes the transition disappear completely.
* The full TDEP free energy captures both transitions. The lower one is within 3%; the upper one is too high by 0.2. With averages taken over the true ensemble, $U_0+F_{harm}$ is a Gibbs–Bogoliubov **lower bound** on the true free energy (checked in `tests/test_tdep.py`), and the bound loosens at high temperature. Thermodynamic integration from the effective harmonic model to the true potential would close the gap.

#### Single-bond quadrature (no MD)

![Phase free-energy differences from three per-phase estimates](figures/free_energy_bounds.png)

| Per-phase free energy | Low crossing | High crossing |
|---|---:|---:|
| TDEP lower bound, exact ensemble | 0.180 | 1.265 |
| Exact | 0.189 | 1.052 |
| SCP upper bound, harmonic ensemble | 0.205 | 0.797 |

## Code

```
minitdep/chain.py      anharmonic chain, forces, BAOAB Langevin and velocity-Verlet MD (batched over temperatures)
minitdep/tdep.py       force-constant fitting, dispersion, exact 1D-integral references, SCP, TDEP free energy
experiments/free_energy_bounds.py   single-bond bounds and phase crossings
experiments/run_all.py original MD experiments (~15 s on a laptop)
tests/test_tdep.py     forces = -grad E, exact recovery of harmonic constants, limits, lower bound, MD fit
```

```bash
pip install -r requirements.txt
python -m pytest -q
python experiments/run_all.py
python experiments/free_energy_bounds.py
python experiments/quartic_fit.py
```

## Limitations and next steps

* The system is 1D and classical. Quantum zero-point motion, which matters at low temperature in real materials, would require path-integral MD or the quantum harmonic free energy $\sum_q \tfrac{\hbar\omega_q}{2}+k_BT\ln(1-e^{-\hbar\omega_q/k_BT})$.
* With a symmetric potential the chain has no thermal expansion. Adding a cubic term $\alpha x^3/3$ and running at constant pressure would bring in the quasi-harmonic volume effect, separating "implicit" (volume) from "explicit" (phonon–phonon) anharmonicity as in phonon studies of real crystals.
* Next: fit third-order force constants from the same MD data and compute phonon linewidths, then compare with the width of the spectral peaks in the centre panel.

## References

1. O. Hellman, I. A. Abrikosov, S. I. Simak, *Lattice dynamics of anharmonic solids from first principles*, PRB 84, 180301(R) (2011).
2. O. Hellman, P. Steneteg, I. A. Abrikosov, S. I. Simak, *Temperature dependent effective potential method for accurate free energy calculations of solids*, PRB 87, 104111 (2013).
3. B. Fultz, *Vibrational thermodynamics of materials*, Prog. Mater. Sci. 55, 247–352 (2010).
4. B. Leimkuhler, C. Matthews, *Rational construction of stochastic numerical methods for molecular sampling*, Appl. Math. Res. Express 2013, 34–56.
