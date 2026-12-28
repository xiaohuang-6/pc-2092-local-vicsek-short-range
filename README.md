# PC-2092 — Quantitative Analysis of the Simultaneous Short-Range Particle Limit for the Local Kinetic Vicsek Equation

**Status:** Partial result (strictly scoped; disjoint from accepted `#9314` and open `#10895`).
**Problem:** [PC-2092 (`PC-002092`)](https://openrsi.foundation/openrsi-physics/#commons/p/PC-2092) — *Simultaneous short-range particle limit for the local kinetic Vicsek equation*.
**Primary source:** É. Bouin and A. Frouvelle, *Quantitative stability of constant equilibria in a non-linear alignment model of self-propelled particles*, [`arXiv:2604.05927v1`](https://arxiv.org/abs/2604.05927) (submitted 7 Apr 2026).

## Scope and Disjointness

Prior submissions on `PC-2092` study simultaneous convergence in probability on smooth existence intervals for smooth approximate-identity kernels:
- `#9314` (closed, AI-checked): flat torus $\mathbb{T}^d$, scaling $N R^{2d} \to \infty$, stopped path entropy.
- `#10895` (open): $\mathbb{T}^d$ and $\mathbb{R}^d$ ($d \ge 2$), critical scaling $m_N = N R^d \to \infty$, smooth kernels with $\|K_R\|_\infty \le C R^{-d}$, backward kinetic smoothing and synchronous coupling.

This submission is **strictly disjoint** and provides five certified analytical/numerical theorems, an independent zero-dependency ISO C++17 (`-Werror`) PDE + microscopic $N$-particle SDE cross-check, and a dynamic primary-source printed-PDF audit covering **non-smooth compactly supported kernels**, **sharp uniform-in-$R$ $L^\infty$ bounds**, **subcritical $m_N \not\to \infty$ breakdown and optimal AMISE/Epanechnikov scaling**, **finite-$R$ nonlocal Fokker–Planck dispersion and anti-aligning Bessel shells**, **von Mises–Fisher bifurcation and finite-$N$ polar/spatial susceptibility**, and **Stratonovich–Itô discretization bias**.

## Summary of Results

| Component | Script | Key certified outputs |
| --- | --- | --- |
| **Theorem 1** | `scripts/prove_theorem_1.py` | Sharp hemisphere flux constant $\alpha_d = \Gamma(d/2)/(2\sqrt{\pi}\Gamma((d+1)/2))$ ($1/\pi$ in $d=2$, $1/4$ in $d=3$, $2/(3\pi)$ in $d=4$), extending `2604.05927` Thm 1.1 existence time by `2.221x` ($d=2$), `2.309x` ($d=3$), `2.356x` ($d=4$), $\sqrt{2\pi}=2.507\times$ ($d\to\infty$) uniformly for all $R \ge 0$ and non-smooth $K \ge 0$; Section 3 Lie algebra ($d=2,3,4$); closed-form $O(R^2)$ Grönwall $L^\infty$ convergence bound with matching $\Omega(R^2)$ witness. |
| **Theorem 2** | `scripts/prove_theorem_2.py` | Subcritical $N R^d \to \mu \in [0,\infty)$ variance blow-up / Poisson neighbor limit; exact AMISE optimum $R^*(N) \propto N^{-1/(d+4)}$, $m_N^* \propto N^{4/(d+4)}$ (and $N^{-1/(d+4p)}$ for order-$2p$ kernels); variational Epanechnikov optimality; exact $d=2$ disk–Gaussian tie $\eta_2 = (81/64)^{1/3} = 1.081687$ (`1.125x` particle overhead); unified literature scaling map showing `#9314` ($N R^{2d}\to\infty$) excludes $\beta^*$ for $d \ge 5$ and `2311.01980` excludes $\beta^*$ for all $d \ge 1$. |
| **Theorem 3** | `scripts/prove_theorem_3.py` | Exact finite-$R$ Fokker–Planck dispersion (`d=2` Fourier & `d=3` Legendre): Burnett shift $+\frac{R^2\mu_2\rho}{2(2-\rho)^2}k^4$ ($d=2$), $+\frac{R^2\mu_2\rho}{4(3-\rho)^2}k^4$ ($d=3$); critical acoustic damping $-(\frac{1}{32}+\frac{R^2\mu_2}{4})k^2$ ($d=2$), $-(\frac{1}{45}+\frac{R^2\mu_2}{2})k^2$ ($d=3$); supercritical $\rho=3.0$ cutoffs $k_c(R)$; anti-aligning Bessel shells (disk min `-0.132279` vs Epanechnikov `-0.058619`, `2.257x` weaker overshoot; faster damping than free Brownian motion). |
| **Theorem 4** | `scripts/prove_theorem_4.py` | Exact $d$-dimensional vMF bifurcation $A_d(\kappa)$ to $O(\kappa^7)$, Landau pitchfork potential, 80-dps roots ($\kappa=2.172476$ at $d=2,\rho=3$; $3.040681$ at $d=3,\rho=4.5$); exact finite-$N$ polar variance $N\mathbb{E}|\bar{V}|^2 = d/(d-\rho)$ ($\rho<d$) and $d=2$ spatial mode-$k$ Lyapunov covariance (exact 3-mode formula + $M=10$ numerical table). |
| **Theorem 5** | `scripts/prove_theorem_5.py` | Exact Stratonovich-to-Itô Wong–Zakai drift $-(d-1)\sigma V$, norm conservation, Laplace–Beltrami generator equivalence ($d=2,3,4$), exact self-interaction vanishing ($i=k$), $\mathbb{S}^1$ angle reduction, and projected tangent-EM diffusivity bias $\sigma(1 - 4\sigma\Delta t + O(\Delta t^2))$. |
| **C++17 Cross-check** | `scripts/crosscheck.cpp` | Zero-dependency ISO C++17 (`-std=c++17 -O2 -Wall -Wextra -Werror`) quadrature, tridiagonal dispersion, continued-fraction cutoffs, vMF roots, nonlinear kinetic Vicsek PDE solver (mass err `0`, $O(R^2)$ ratio `3.96–3.99` including discontinuous disk!), and microscopic $N$-particle Vicsek SDE simulator. |
| **PDF Audit** | `scripts/audit_literature.py` | `8` `checked_by_calculation` entries (`8` dynamically flagged, zero hardcoded booleans) and `11` `manual_reading_only` entries across `10` downloaded primary-source PDFs plus prior issues `#9314`/`#10895` (visually inspecting rendered PNGs of `arXiv:2604.05927v1` pp. 1–3). |

## Reproduction

```bash
./verify.sh                                        # verifies data, C++17 cross-check, 24 tamper tests, manifest SHA-256
python3 -B scripts/check_all.py --recompute        # recomputes T1-T5, audit, and C++17 cross-check
python3 -B scripts/build_manifest.py               # regenerates manifest.json
```

`python3 -O` and `PYTHONOPTIMIZE` are explicitly refused. Zero PDFs, `.tex` sources, or private data are redistributed.

## Licensing

Text and data are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Code in `scripts/` and `verify.sh` is licensed under the [Apache License, Version 2.0](https://www.apache.org/licenses/LICENSE-2.0). See [LICENSE](LICENSE).
