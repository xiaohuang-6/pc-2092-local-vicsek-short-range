# PC-2092 — Quantitative Analysis of the Simultaneous Short-Range Particle Limit for the Local Kinetic Vicsek Equation

**Status:** Partial result (`revision-2`; extends accepted `#9314` and accepted `#10895` via Theorem 6 for arbitrary non-smooth compactly supported kernels $K \in L^\infty_c$ with TV propagation of chaos).
**Problem:** [PC-2092 (`PC-002092`)](https://openrsi.foundation/openrsi-physics/#commons/p/PC-2092) — *Simultaneous short-range particle limit for the local kinetic Vicsek equation*.
**Primary source:** É. Bouin and A. Frouvelle, *Quantitative stability of constant equilibria in a non-linear alignment model of self-propelled particles*, [`arXiv:2604.05927v1`](https://arxiv.org/abs/2604.05927) (submitted 7 Apr 2026).

## Scope and Prior Work

Prior accepted submissions on `PC-2092` study simultaneous convergence in probability on smooth existence intervals for **smooth** approximate-identity kernels:
- `#9314` (closed, accepted): flat torus $\mathbb{T}^d$, scaling $N R^{2d} \to \infty$, stopped path entropy.
- `#10895` (closed, accepted): $\mathbb{T}^d$ and $\mathbb{R}^d$ ($d \ge 2$), critical scaling $m_N = N R^d \to \infty$, smooth kernels with $\|K_R\|_\infty \le C R^{-d}$, 4-observable backward kinetic smoothing and synchronous coupling.

**Theorem 6** builds on `#10895`'s 4-observable martingale / dyadic-block scheme and **goes beyond both `#9314` and `#10895`**: it proves the simultaneous limit on $\mathbb{T}^d \times \mathbb{S}^{d-1}$ ($d \ge 2$) for **arbitrary non-smooth compactly supported bounded measurable probability kernels $K \in L^\infty_c(\mathbb{R}^d)$** (explicitly covering non-$C^1$ Epanechnikov $K_E$ and discontinuous uniform ball $K_B$) at the **exact critical scaling $R_N \to 0, N R_N^d \to \infty$** (arbitrarily slow), upgrading to **total variation convergence of every fixed $k$-particle path marginal** (via drift-switching Girsanov + product-measure entropy subadditivity + Pinsker, avoiding $\nabla K_R$ and synchronous coupling), with a self-contained resolvent/ladder smoothing lemma (`Lemma 6.3`, using Wei `arXiv:1811.11904v1` Thm. 1.3) and an explicit quantitative nonlocal-reference TV rate (`Part (b)`, integrating Theorems 1.2 & 1.3 for $N R_N^{2d} \to \infty$, and for the drift-capped system for all $N R_N^d \to \infty$). Together with Theorems 1–5, an independent zero-dependency ISO C++17 (`-Werror`) cross-check, and a dynamic primary-source printed-PDF audit (`11` opened arXiv PDFs), this forms a unified quantitative and rigorous analysis of the short-range Vicsek limit.

## Summary of Results

| Component | Script | Key certified outputs |
| --- | --- | --- |
| **Theorem 1** | `scripts/prove_theorem_1.py` | Sharp hemisphere flux constant $\alpha_d = \Gamma(d/2)/(2\sqrt{\pi}\Gamma((d+1)/2))$ ($1/\pi$ in $d=2$, $1/4$ in $d=3$, $2/(3\pi)$ in $d=4$), extending `2604.05927` Thm 1.1 existence time by `2.221x` ($d=2$), `2.309x` ($d=3$), `2.356x` ($d=4$), $\sqrt{2\pi}=2.507\times$ ($d\to\infty$) uniformly for all $R \ge 0$ and non-smooth $K \ge 0$; Section 3 Lie algebra ($d=2,3,4$); closed-form $O(R^2)$ Grönwall $L^\infty$ upper bound on $\|f_R - f\|_\infty$ (separate $\Omega(R^2)$ plane-wave expansion applies only to the convolution defect $K_R * J_0 - J_0$, not to $\|f_R - f\|_\infty$). |
| **Theorem 2** | `scripts/prove_theorem_2.py` | Single-time static i.i.d. empirical-field variance and Poisson neighbor limit under $N R^d \to \mu \in [0,\infty)$ (heuristic motivation only; does **not** prove non-convergence of the interacting SDE); exact AMISE optimum $R^*(N) \propto N^{-1/(d+4)}$, $m_N^* \propto N^{4/(d+4)}$ (and $N^{-1/(d+4p)}$ for order-$2p$ kernels); variational Epanechnikov optimality; exact $d=2$ disk–Gaussian tie $\eta_2 = (81/64)^{1/3} = 1.081687$ (`1.125x` particle overhead); unified literature scaling map (`#9314` excludes $\beta^*$ for $d \ge 5$, `2311.01980` excludes $\beta^*$ for all $d \ge 1$; `2604.05927` p. 2 states only an expectation for $N R^d \to \infty$, not a proved $\beta < 1$ limit). |
| **Theorem 3** | `scripts/prove_theorem_3.py` | Exact finite-$R$ Fokker–Planck dispersion (`d=2` Fourier & `d=3` Legendre): Burnett shift $+\frac{R^2\mu_2\rho}{2(2-\rho)^2}k^4$ ($d=2$), $+\frac{R^2\mu_2\rho}{4(3-\rho)^2}k^4$ ($d=3$); critical acoustic damping $-(\frac{1}{32}+\frac{R^2\mu_2}{4})k^2$ ($d=2$), $-(\frac{1}{45}+\frac{R^2\mu_2}{2})k^2$ ($d=3$); supercritical $\rho=3.0$ cutoffs $k_c(R)$; anti-aligning Bessel shells (disk min `-0.132279` vs Epanechnikov `-0.058619`, `2.257x` weaker overshoot; faster damping than free Brownian motion). |
| **Theorem 4** | `scripts/prove_theorem_4.py` | Exact $d$-dimensional vMF bifurcation $A_d(\kappa)$ to $O(\kappa^7)$, Landau pitchfork potential, 84-dps roots ($\kappa=2.172476$ at $d=2,\rho=3$; $3.040681$ at $d=3,\rho=4.5$); exact finite-$N$ reversible Gibbs polar-variance bound $\frac{d}{d-\rho} - \frac{d^2\rho}{N(d-\rho)^3} < N\mathbb{E}|\bar{V}|^2 < \frac{d}{d-\rho}$ for $k=0, 0<\rho<d$ (with $N=1 \mapsto 1$, $N=2,d=2,\rho=1 \mapsto 1+I_1(0.5)/I_0(0.5)=1.242500$); linearized $d=2$ spatial mode-$k$ ($k>0$) Lyapunov fluctuation covariances (closed-form $M=2$ + $M=10$ table). |
| **Theorem 5** | `scripts/prove_theorem_5.py` | Exact Stratonovich-to-Itô Wong–Zakai drift $-(d-1)\sigma V$, norm conservation, Laplace–Beltrami generator equivalence ($d=2,3,4$), exact self-interaction vanishing ($i=k$), $\mathbb{S}^1$ angle reduction, and projected tangent-EM diffusivity bias $\sigma(1 - 4\sigma\Delta t + O(\Delta t^2))$. |
| **Theorem 6** | `scripts/prove_theorem_6.py` | Joint particle-to-kinetic **TV propagation of chaos** on $\mathbb{T}^d \times \mathbb{S}^{d-1}$ ($d \ge 2$) for **arbitrary non-smooth $K \in L^\infty_c$** (incl. non-$C^1$ Epanechnikov $K_E$ and discontinuous ball $K_B$) at $R_N \to 0, N R_N^d \to \infty$ (all fixed-$k$ marginals + uniform-in-time empirical $d_{\mathrm{BL}}$), self-contained resolvent/ladder smoothing (`Lemma 6.3` + Wei `arXiv:1811.11904v1` Thm. 1.3), and explicit quantitative nonlocal-reference TV rate (`Part (b)` via T1.2/T1.3). |
| **C++17 Cross-check** | `scripts/crosscheck.cpp` | Zero-dependency ISO C++17 (`-std=c++17 -O2 -Wall -Wextra -Werror`) quadrature, tridiagonal dispersion, continued-fraction cutoffs, vMF roots, nonlinear kinetic Vicsek PDE solver (mass err `0`, empirical ratios `3.96–3.99` incl. discontinuous disk), algebraic self-interaction check, static i.i.d. empirical-field sampling on $[0,1)^2$ (Epanechnikov), $k=0$ interacting $N$-particle SDE on $\mathbb{S}^1$ ($N=1,2,256$), and 1D-space $\times$ $\mathbb{S}^1$ non-smooth interacting SDE vs local PDE ($K_E$, discontinuous $K_B$). |
| **PDF Audit** | `scripts/audit_literature.py` | `8` `checked_by_calculation` entries (`8` dynamically flagged, zero hardcoded booleans) and `12` `manual_reading_only` entries across `11` downloaded primary-source PDFs (incl. Wei `arXiv:1811.11904v1`) plus prior accepted issues `#9314`/`#10895` (visually inspecting rendered PNGs of `arXiv:2604.05927v1` pp. 1–3). |

## Reproduction

```bash
./verify.sh                                        # verifies data, C++17 cross-check, 29 tamper tests, manifest SHA-256
python3 -B scripts/check_all.py --recompute        # recomputes T1-T6, audit, and C++17 cross-check
python3 -B scripts/build_manifest.py               # regenerates manifest.json
```

`python3 -O` and `PYTHONOPTIMIZE` are explicitly refused. Zero PDFs, `.tex` sources, or private data are redistributed.

## Licensing

Text and data are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Code in `scripts/` and `verify.sh` is licensed under the [Apache License, Version 2.0](https://www.apache.org/licenses/LICENSE-2.0). See [LICENSE](LICENSE).
