# Certified Proofs and Derivations — PC-2092

*Simultaneous short-range particle limit for the local kinetic Vicsek equation* (`PC-002092`; primary source: É. Bouin & A. Frouvelle, `arXiv:2604.05927v1`).

**Status:** Strictly scoped **partial result** (`revision-1`). We do **not** re-prove the $m_N = N R^d \to \infty$ convergence theorem for smooth kernels (addressed in open submission `#10895`; `arXiv:2604.05927v1` p. 2 states only an expectation when $N R_N^d \to \infty$, not a proved joint limit) nor the $N R^{2d} \to \infty$ path-entropy limit (accepted in `#9314`), nor do we claim global-in-time existence for arbitrary large initial data (disproved in `PC-747` `#10128` for the 2D local equation).

All symbolic proofs are executed via `SymPy 1.14.0`, numerical bounds are certified with 84-dps `python-flint 0.9.0` (`arb`) and `mpmath 1.4.1` (`iv`), and key results are independently cross-checked in zero-dependency ISO C++17 (`scripts/crosscheck.cpp`, compiled with `-std=c++17 -O2 -Wall -Wextra -Werror`).

---

## Preliminaries: Model and Exact Nondimensionalization

Consider the nonlocal kinetic Vicsek Fokker–Planck equation (`arXiv:2604.05927v1`, Eq. (1.4)) on $\mathbb{R}^d \times \mathbb{S}^{d-1}$ or $\mathbb{T}^d \times \mathbb{S}^{d-1}$ ($d \ge 2$), with normalized spherical Lebesgue measure $\int_{\mathbb{S}^{d-1}} \mathrm{d}v = 1$ and flux $\mathbb{J}[f](t,x) = \int_{\mathbb{S}^{d-1}} v\,f(t,x,v)\,\mathrm{d}v$:

$$\partial_t f + c\,v\cdot\nabla_x f + \nu\,\nabla_v\cdot\big(\nabla_v((K_R *_x \mathbb{J}[f])\cdot v)\,f\big) = \sigma\,\Delta_v f,$$

where $K_R(x) = R^{-d} K(x/R)$ for a nonnegative probability kernel $K \ge 0$, $\int_{\mathbb{R}^d} K(y)\,\mathrm{d}y = 1$. Introducing $\tilde{t} = \sigma t$, $\tilde{x} = (\sigma/c)x$, $\tilde{R} = (\sigma/c)R$, and $\tilde{f} = (\nu/\sigma)f$ multiplies every term by the common prefactor $\sigma^2/\nu$ (`scripts/prove_theorem_1.py`), yielding $c = \nu = \sigma = 1$ with effective mean density $\tilde{\rho} = \nu\rho/\sigma$. The local kinetic Vicsek equation (`2604.05927v1`, Eq. (1.1)) is the formal $R \to 0$ limit with $K_R *_x \mathbb{J}[f]$ replaced by $\mathbb{J}[f]$.

---

## Theorem 1 — Sharp Uniform-in-$R$ $L^\infty$ Cauchy Bound, Lie Algebra, and Non-Smooth $R \to 0$ Stability

**Statement.**
1. *(Sharp spherical flux constants.)* For any measurable $f$ on $\mathbb{S}^{d-1}$ ($d \ge 2$):
   - If $0 \le f \le M$, then $|\mathbb{J}[f]| \le \alpha_d M$, where
     $$\alpha_d = \frac{1}{2}\int_{\mathbb{S}^{d-1}} |v_1|\,\mathrm{d}v = \frac{\Gamma(d/2)}{2\sqrt{\pi}\,\Gamma((d+1)/2)}.$$
     Equality holds strictly for the hemisphere indicator $f(v) = M\,\mathbf{1}_{v\cdot e > 0}$ ($|e|=1$).
   - If $\|f\|_{L^\infty(\mathbb{S}^{d-1})} \le M$ (signed), then $|\mathbb{J}[f]| \le 2\alpha_d M$ (equality for $f = M\operatorname{sgn}(v\cdot e)$).
   - Strictly $2\alpha_d < 1/\sqrt{d}$ for all $d \ge 2$. Relative to the bound $|\mathbb{J}[f]| \le \|f\|_\infty/\sqrt{d}$ (`2604.05927v1`, Eq. (1.11)), the nonnegative bound improves by factor $1/(\alpha_d\sqrt{d})$:
     - $d=2$: $\alpha_2 = 1/\pi \approx 0.318310$, factor $\sqrt{2}\pi/2 = 2.221441\ldots$,
     - $d=3$: $\alpha_3 = 1/4 = 0.25$, factor $4\sqrt{3}/3 = 2.309401\ldots$,
     - $d=4$: $\alpha_4 = 2/(3\pi) \approx 0.212207$, factor $3\pi/4 = 2.356194\ldots$,
     - $d=5$: $\alpha_5 = 3/16 = 0.1875$, factor $16\sqrt{5}/15 = 2.385139\ldots$,
     - $d=6$: $\alpha_6 = 8/(15\pi) \approx 0.169765$, factor $5\sqrt{6}\pi/16 = 2.404781\ldots$,
     - $d \to \infty$: factor $\to \sqrt{2\pi} = 2.506628\ldots$ (signed limit $\sqrt{\pi/2} = 1.253314\ldots$).

2. *(Uniform-in-$R$ $L^\infty$ existence and cone bound.)* Let $K \in L^1(\mathbb{R}^d)$ be **any** nonnegative probability kernel (no continuity or smoothness required, including $K = \delta_0$, the uniform ball indicator $K_B$, and Epanechnikov $K_E$). For any nonnegative $f^0 \in L^\infty$, the nonlocal PDE Eq. (1.4) admits a unique nonnegative weak solution on every $[0, T]$ with
   $$T < T_*(d) := \frac{1}{(d-1)\alpha_d \|f^0\|_\infty},$$
   obeying the $R$-uniform Riccati envelope $\|f_R(t)\|_\infty \le y(t) := \big(\|f^0\|_\infty^{-1} - (d-1)\alpha_d t\big)^{-1}$ and finite-speed cone bound (correcting `2604.05927v1` Eq. (1.5)'s printed radius `B(x, s-t)` to `B(x, t-s)`):
   $$\|f_R(t,x,\cdot)\|_{L^\infty(\mathbb{S})} \le \|f^0\|_{\infty, B(x,t)\times\mathbb{S}} + (d-1)\int_0^t \|K_R *_x \mathbb{J}[f_R](s)\|_{\infty, B(x,t-s)}\|f_R(s)\|_{\infty, B(x,t-s)\times\mathbb{S}}\,\mathrm{d}s.$$

3. *(Deterministic non-smooth $R \to 0$ stability rate.)* Suppose $f$ is a bounded local solution on $[0, T]$ with $G_f := \sup_{s \le T}\big(\|\nabla_v f(s)\|_\infty + (d-1)\|f(s)\|_\infty\big) < \infty$, and let $f_R$ solve Eq. (1.4) with the same initial datum and any nonnegative probability kernel $K$. Writing $\delta_R := \sup_{s \le T}\|K_R *_x \mathbb{J}[f](s) - \mathbb{J}[f](s)\|_\infty$ and $\Lambda_f := 2\alpha_d G_f + (d-1)\sup_{s\le T}\|K_R *_x \mathbb{J}[f_R](s)\|_\infty$,
   $$\|f_R(t) - f(t)\|_\infty \le \delta_R\,\frac{G_f}{\Lambda_f}\big(e^{\Lambda_f t} - 1\big) \qquad (0 \le t \le T).$$
   For symmetric $K$ with coordinate second moment $\mu_2 = \int y_1^2 K(y)\,\mathrm{d}y < \infty$ and $C^2_x$ flux, $\delta_R \le \frac{R^2}{2} d\mu_2 \sup_{s \le T}\|D^2 \mathbb{J}[f](s)\|_{\mathrm{op},\infty}$, giving an **$O(R^2)$ upper bound** on $\|f_R - f\|_\infty$ without any smoothness assumption on $K$ (and $O(R)$ for $W^{1,\infty}$ flux). Separately, on the plane wave $J_0(x) = e_1\cos(k\cdot x)$, $(K_R * J_0 - J_0)(x) = -\frac{\mu_2}{2} R^2 |k|^2 J_0(x) + O(R^4)$, which gives an $\Omega(R^2)$ lower bound **only on the convolution defect $K_R * J_0 - J_0$** (it shows $\delta_R = \Theta(R^2)$ is sharp, and gives **no** lower bound on $\|f_R - f\|_\infty$).

4. *(Section 3 spherical Lie algebra.)* For $d = 2, 3, 4$, `SymPy` explicitly verifies Lemma 3.3(iii)–(iv) of `2604.05927v1`, tangency $\mathsf{A}_{ij}(|v|^2)=0$, Casimir commutation $[\Delta_v, \mathsf{A}_{kl}]=0$, hypoelliptic double-commutator closure $\sum_{i<j}[\mathsf{A}_{ij}, [\mathsf{A}_{ij}, \mathsf{T}]] = -(d-1)\mathsf{T}$, $\Delta_v v_m = -(d-1)v_m$, and equivalence of the condensed alignment term $\frac{1}{d}\mathsf{A}(f\mathsf{U}f)$ (Eq. (3.1)) with $\nabla_v\cdot(P_{v^\perp}\mathbb{J}[f]f)$ modulo $|v|^2 = 1$.

**Proof sketch.**
For (1), fix $e \in \mathbb{S}^{d-1}$ with $\mathbb{J}[f] = |\mathbb{J}[f]|e$. Since $\int_{\mathbb{S}^{d-1}} (v\cdot e)\,\mathrm{d}v = 0$, adding any constant leaves the integral unchanged, so $\int_{\mathbb{S}^{d-1}} (v\cdot e)f\,\mathrm{d}v \le M \int_{v\cdot e > 0} (v\cdot e)\,\mathrm{d}v = \frac{M}{2}\int_{\mathbb{S}^{d-1}} |v_1|\,\mathrm{d}v$. Evaluating the polar Beta integral yields $\alpha_d$. Strict positivity of $\operatorname{Var}(|v_1|) = \frac{1}{d} - (2\alpha_d)^2 > 0$ implies $2\alpha_d < 1/\sqrt{d}$ for all $d \ge 2$, and Stirling's formula gives $1/(\alpha_d\sqrt{d}) \to \sqrt{2\pi}$.
For (2), Young's inequality $\|K_R *_x g\|_\infty \le \|K_R\|_{L^1}\|g\|_\infty = \|g\|_\infty$ preserves the fixed-point map invariance of $\Omega = \{f \ge 0 : \|f(t)\|_\infty \le y(t)\}$, since $M_0\exp\big((d-1)\alpha_d\int_0^t y(s)\,\mathrm{d}s\big) = y(t)$ (verified symbolically in `prove_theorem_1.py`).
For (3), $h = f_R - f$ satisfies $\partial_t h + v\cdot\nabla_x h + \nabla_v\cdot(P_{v^\perp} J_R h) - \Delta_v h = -\nabla_v\cdot(P_{v^\perp}(J_R - J)f)$. Expanding $\nabla_v\cdot(P_{v^\perp} w\,f) = w\cdot\nabla_v f - (d-1)(v\cdot w)f$, applying $|P_{v^\perp} w| \le |w|$ and the maximum principle, and bounding $\|J_R - J\|_\infty \le \|K_R * \mathbb{J}[h]\|_\infty + \delta_R \le 2\alpha_d\|h\|_\infty + \delta_R$ yields the integral Grönwall inequality $u'(t) = \Lambda_f u(t) + \delta_R G_f$, $u(0)=0$, solved exactly by $\delta_R (G_f/\Lambda_f)(e^{\Lambda_f t}-1)$.
For the canonical $d=2, M_0=1, T=0.25, \|\nabla_v f\|_\infty=0.5, \|D^2 J\|_{\mathrm{op}}=1, R=0.1$ benchmark, `results_t1.json` certifies $\|f_R - f\|_\infty \le 7.869\times 10^{-4}$ (Epanechnikov), $1.180\times 10^{-3}$ (uniform disk), and $4.721\times 10^{-3}$ (Gaussian).

**Independent C++17 verification:** Simpson quadrature reproduces $\alpha_2\text{--}\alpha_6$ to `<1e-12`, and the nonlinear spectral kinetic Vicsek PDE solver (`T=0.25`, `f_0 = 1 + 0.25\cos x + 0.20\cos x\cos\theta`) confirms mass error `0.0`, $\max f = 1.434830 \le y(0.25) = 1.639135$, and empirical ratios $\|f_{0.2}-f\|_\infty / \|f_{0.1}-f\|_\infty = 3.9613$ (Gaussian), $3.9948$ (Epanechnikov), and $3.9929$ (discontinuous uniform disk) — numerically consistent with $O(R^2)$ scaling on this test case (not a proof of a lower bound on $\|f_R - f\|_\infty$).

---

## Theorem 2 — Static i.i.d. Empirical-Field Variance, AMISE Optimal Radius $R^*(N)$, Epanechnikov Optimality, and Scaling Map

**Statement.**
1. *(Single-time static i.i.d. empirical-field variance and neighbor-count scaling.)* For i.i.d. particles $(X_i, V_i)_{i=1}^N$ drawn from a fixed smooth phase density $f$ at one time with spatial density $\rho(x) > 0$, the empirical alignment field $J_R^N(x) = \frac{1}{N}\sum_{i=1}^N K_R(x - X_i) V_i$ satisfies
   $$\mathbb{E}\big|J_R^N(x) - K_R * J(x)\big|^2 = \frac{1}{N}\Big[(K_R^2 * \rho)(x) - |K_R * J(x)|^2\Big] = \frac{\|K\|_2^2}{N R^d}\rho(x) + O(N^{-1}) + O\!\left(\frac{R^2}{N R^d}\right).$$
   Thus, for this static i.i.d. snapshot as $N \to \infty$ and $R \to 0$ with $N R^d \to \mu \in [0,\infty)$: if $\mu = 0$ the variance diverges as $(N R^d)^{-1}$; if $\mu \in (0,\infty)$ the variance converges to $\frac{\|K\|_2^2}{\mu}\rho(x) > 0$ and the neighbor count $M_N(x) = \sum_{i=1}^N \mathbf{1}_{|X_i - x| \le R}$ (with $N p_N = \mu \omega_d \rho(x) + o(1)$) converges in law to $\operatorname{Poisson}(\mu\omega_d\rho(x))$ (PGF limit $(1 + \lambda(z-1)/N)^N \to e^{\lambda(z-1)}$ verified symbolically). **Scope caveat:** this single-time calculation provides heuristic motivation for the $N R^d \to \infty$ regime only; it does **not** prove necessity of $N R^d \to \infty$ or failure of convergence for the interacting particle SDE system when $N R^d \not\to \infty$. Note separately that the diagonal term $i = k$ in Eq. (1.3) vanishes identically ($\nabla_{V_k}(V_k\cdot V_k) = P_{V_k^\perp} V_k = 0$).

2. *(Exact AMISE-optimal interaction radius.)* For an isotropic kernel of order $2p$ ($p=1$ for nonnegative kernels with second moment $\mu_2 = \int y_1^2 K(y)\,\mathrm{d}y$) and smooth $J$ with total mass $M = \int \rho(x)\,\mathrm{d}x$,
   $$\mathrm{AMISE}(N, R) = \frac{A}{N R^d} + B R^{4p}, \qquad A = \|K\|_2^2 M,\quad B = \left(\frac{\mu_{2p}}{(2p)!}\right)^2 \|\Delta_x^p J\|_{L^2}^2,$$
   is strictly convex in $R$ and uniquely minimized at
   $$R^*(N) = \left(\frac{d A}{4p B N}\right)^{\frac{1}{d+4p}}, \qquad m_N^* = N (R^*)^d \propto N^{\frac{4p}{d+4p}}, \qquad \mathrm{AMISE}^* \propto N^{-\frac{4p}{d+4p}},$$
   with exact variance-to-bias ratio $4p/d$ at the optimum. For nonnegative kernels ($p=1$), $R^* \propto N^{-1/(d+4)}$ and $m_N^* \propto N^{4/(d+4)}$ (`N^{2/3}` in $d=2$, `N^{4/7}` in $d=3$, `N^{1/2}` in $d=4$).

3. *(Variational Epanechnikov optimality and $d=2$ disk–Gaussian tie.)* Among all nonnegative isotropic probability kernels $K \ge 0$ with $\int K = 1$ and fixed $\mu_2$, $\|K\|_2^2$ is uniquely minimized by the compactly supported parabolic Epanechnikov kernel $K_E(y) = \frac{d+2}{2\omega_d}(1 - |y|^2)_+$. Indeed, scaling $K_E$ to match $\mu_2$,
   $$\int K^2 - \int K_E^2 = \int (K - K_E)^2 + 2 c_E \int (K - K_E)\Big[\big(1 - |y|^2/a^2\big)_+ - \big(1 - |y|^2/a^2\big)\Big] \ge \int (K - K_E)^2 \ge 0,$$
   because $\int (K - K_E) = \int |y|^2(K - K_E) = 0$, $(u)_+ - u = (-u)_+ \ge 0$, and $K \ge 0$ on the region where $K_E = 0$.
   Defining the scale-invariant efficiency ratio $\eta_d(K) = \big(C_{d,K}/C_{d,K_E}\big)^{1/(d+4)}$ with $C_{d,K} = (\|K\|_2^2)^4 (\mu_2^2)^d$ and particle-overhead factor $(C_{d,K}/C_{d,K_E})^{1/4}$ (84-dps `flint.arb` + `mpmath.iv`):

| Kernel | $d=2$: $\eta_2$ (exact power-6 ratio) | $d=2$: $N$-overhead | $d=3$: $\eta_3$ | $d=3$: $N$-overhead | $d=4$: $\eta_4$ | $d=4$: $N$-overhead |
| --- | --- | --- | --- | --- | --- | --- |
| Epanechnikov | `1.000000` (`1`) | `1.000000` | `1.000000` | `1.000000` | `1.000000` | `1.000000` |
| Quartic (biweight) | `1.008316` (`43046721/40960000`) | `1.012500` | `1.010536` | `1.018510` | `1.011929` | `1.024000` |
| Triweight | `1.018958` (`1679616/1500625`) | `1.028571` | `1.024734` | `1.043685` | `1.028689` | `1.058201` |
| Uniform ball | `1.081687` (`6561/4096`) | **`1.125000`** | `1.088271` | `1.159552` | `1.088662` | `1.185185` |
| Gaussian | `1.081687` (`6561/4096`) | **`1.125000`** | `1.119834` | `1.219043` | `1.154701` | `1.333333` |

   Notably, in $d = 2$ the discontinuous uniform disk and $C^\infty$ Gaussian achieve the **identical** efficiency constant $C_{2,K} = 1/(256\pi^4)$, both requiring exactly $9/8 = 1.125\times$ as many particles as Epanechnikov; for $d \ge 3$ the uniform ball strictly outperforms the Gaussian.

4. *(Unified moderate-interaction scaling map, $R_N = N^{-\beta/d}$.)*
   Symbolic inequalities (`prove_theorem_2.py`) establish for all $d \ge 1$:
   $$\frac{d}{2(d+2)} < \beta^* = \frac{d}{d+4} < \frac{d}{d+2} < 1, \qquad \beta^* > \frac{1}{2} \iff d \ge 5.$$
   - `Bolley–Cañizo–Carrillo` (`1102.1325`): Lipschitz coupling requires $R_N \gtrsim (\log N)^{-1/(d+1)}$ ($\beta = 0$).
   - `Diez` (`1908.00293` Eq. (23)): PDMP Vicsek requires $\varepsilon_N \sim (\log\log N)^{-1/d}$ ($\beta = 0$).
   - `Chen–Holzinger–Huo` (`2311.01980` Thm 4): strong $L^1$ relative entropy $\beta < d/(2(d+2))$ **strictly excludes $\beta^*$ for all $d \ge 1$**.
   - Issue `#9314` (`N R^{2d} \to \infty$, $\beta < 1/2$): covers $\beta^*$ for $d=2,3$, hits the boundary at $d=4$ ($\beta^* = 1/2$), and **strictly excludes $\beta^*$ for all $d \ge 5$**.
   - `Oelschläger (1985)` (Euclidean diffusion setting, $\beta < d/(d+2)$, cited in `2311.01980v2` Sec. 1 and `2604.05927v1` [21]) strictly contains $\beta^*$ for all $d \ge 1$.
   - Open prior submission `#10895` addresses the critical moderate regime $\beta < 1$ ($N R^d \to \infty$, containing $\beta^*$ for all $d \ge 1$). By contrast, `arXiv:2604.05927v1` (p. 2) states only an **expectation** (*"we expect that the empirical distribution still converges..."*), not a proved joint limit when $N R_N^d \to \infty$, and is **not** counted as covering $\beta < 1$.

---

## Theorem 3 — Finite-$R$ Fokker–Planck Dispersion, Burnett Shift, and Anti-Aligning Bessel Shells

Linearizing Eq. (1.4) ($c=\nu=\sigma=1$) around $f \equiv \rho$ on spatial Fourier mode $k$ gives an exact complex-symmetric tridiagonal operator in the orthonormal cosine/sine basis ($d=2$) and Legendre basis $\sqrt{2\ell+1}P_\ell(\cos\vartheta)$ ($d=3$), with the alignment term multiplying only the first velocity harmonic by $\widehat{K}(Rk)$:
- $d=2$: $M_{11} = -1 + \frac{\rho}{2}\widehat{K}(Rk)$, $M_{mm} = -m^2$ ($m\ge 2$), $M_{01} = -ik/\sqrt{2}$, $M_{m,m+1} = -ik/2$ ($m\ge 1$).
- $d=3$: $M_{11} = -2 + \frac{2\rho}{3}\widehat{K}(Rk)$, $M_{\ell\ell} = -\ell(\ell+1)$, $M_{\ell,\ell+1} = -ik(\ell+1)/\sqrt{(2\ell+1)(2\ell+3)}$.

**Exact small-$k$ expansions (`SymPy`, verified at truncation $M=3$ and $M=4$):**
- $d=2$ longitudinal ($\rho < 2$):
  $$\lambda_0(k; \rho, R) = -\frac{k^2}{2-\rho} + \left[-\frac{\rho+14}{8(2-\rho)^3} + \frac{\rho\mu_2 R^2}{2(2-\rho)^2}\right]k^4 + O(k^6).$$
- $d=2$ critical ($\rho = 2$): $\lambda_\pm(k) = \pm\frac{i}{\sqrt{2}}k - \left(\frac{1}{32} + \frac{\mu_2 R^2}{4}\right)k^2 + O(k^3)$.
- $d=2$ transverse shear: $\lambda_\perp(k) = -\left(1 - \frac{\rho}{2}\right) - \left[\frac{1}{2(\rho+6)} + \frac{\rho\mu_2 R^2}{4}\right]k^2 + O(k^4)$.
- $d=3$ longitudinal ($\rho < 3$):
  $$\lambda_0(k; \rho, R) = -\frac{k^2}{2(3-\rho)} + \left[-\frac{4\rho+33}{120(3-\rho)^3} + \frac{\rho\mu_2 R^2}{4(3-\rho)^2}\right]k^4 + O(k^6).$$
- $d=3$ critical ($\rho = 3$): $\lambda_\pm(k) = \pm\frac{i}{\sqrt{3}}k - \left(\frac{1}{45} + \frac{\mu_2 R^2}{2}\right)k^2 + O(k^3)$.

The leading subcritical diffusion coefficient $D_{\mathrm{eff}} = \frac{1}{(d-1)(d-\rho)}$ is $R$-independent, while finite $R > 0$ produces an exact $+O(R^2 k^4)$ Burnett shift (weakening effective alignment $\rho\widehat{K}(Rk)$) and directly enhances critical acoustic damping at $O(R^2 k^2)$ and shear damping at $O(R^2 k^2)$.

**Anti-aligning Bessel shells (84-dps `mpmath`):** Unlike the Gaussian ($\widehat{K}_G(\xi) = e^{-\xi^2/2} > 0$), compactly supported kernels turn negative in alternating radial wavenumber shells:
- $d=2$ uniform disk $\frac{2J_1(\xi)}{\xi}$: first zero `3.831706`, minimum **`-0.132279`** at $\xi = 5.135622$ ($j_{2,1}$), second zero `7.015587`.
- $d=2$ Epanechnikov $\frac{8J_2(\xi)}{\xi^2}$: first zero `5.135622`, minimum **`-0.058619`** at $\xi = 6.380162$ (**`2.257x`** weaker overshoot).
- $d=3$ uniform ball $\frac{3j_1(\xi)}{\xi}$: first zero `4.493409`, minimum **`-0.086171`** at $\xi = 5.763459$.
- $d=3$ Epanechnikov $\frac{15j_2(\xi)}{\xi^2}$: first zero `5.763459`, minimum **`-0.041105`** at $\xi = 6.987932$ (**`2.096x`** weaker overshoot).

At $\rho = 2.5, R = 1, k = 5.135622$, the uniform-disk shear eigenvalue is `-3.221058`, damping strictly **faster** than free spherical Brownian motion (`-3.141284`, $\rho=0$). At supercritical $\rho = 3.0$, the exact shear instability cutoff shrinks from $k_c(R=0) = 2.909195$ to `1.489738` (Gaussian), `2.180862` (disk), and `2.355332` (Epanechnikov) at $R=0.5$ (`M=30` vs `M=40` diff `0.0`, C++17 agreement `<1e-10`).

---

## Theorem 4 — $d$-Dimensional vMF Bifurcation, Finite-$N$ $k=0$ Gibbs Polar-Variance Bounds, and Linearized Mode-$k$ Fluctuations

1. *(vMF equilibrium and Landau expansion.)* For $\rho > d$, the spatially homogeneous equilibrium is $M_{\kappa\Omega}(v) = \rho e^{\kappa v\cdot\Omega}/Z_d(\kappa)$ with $\kappa/\rho = A_d(\kappa) := I_{d/2}(\kappa)/I_{d/2-1}(\kappa)$. Solving the exact Riccati ODE $A_d'(\kappa) = 1 - A_d^2 - \frac{d-1}{\kappa}A_d$ in `SymPy` gives
   $$A_d(\kappa) = \frac{\kappa}{d} - \frac{\kappa^3}{d^2(d+2)} + \frac{2\kappa^5}{d^3(d+2)(d+4)} - \frac{(5d+12)\kappa^7}{d^4(d+2)^2(d+4)(d+6)} + O(\kappa^9),$$
   matching the $d=3$ Langevin function $\coth\kappa - 1/\kappa$ through $O(\kappa^7)$. The Landau potential $\mathcal{F}(\kappa) = \frac{\kappa^2}{2\rho} - \ln(Z_d(\kappa)/Z_d(0))$ expands as $-\frac{\varepsilon}{2d(d+\varepsilon)}\kappa^2 + \frac{1}{4d^2(d+2)}\kappa^4 + O(\kappa^6)$ ($\varepsilon = \rho - d$), proving a supercritical pitchfork with $\kappa \sim \sqrt{(d+2)(\rho-d)}$. Certified 84-dps roots: at $\rho = 1.5d$, $\kappa = 2.172476, r = 0.724159$ ($d=2$); $\kappa = 3.040681, r = 0.675707$ ($d=3$); $\kappa = 3.906187, r = 0.651031$ ($d=4$).

2. *(Exact finite-$N$ reversible Gibbs polar-variance bound for $k=0$, and linearized $k>0$ fluctuation covariances.)*
   Linearizing the Itô spherical SDE for $\bar{V} = \frac{1}{N}\sum_{k=1}^N V_k$ below threshold ($0 \le \rho < d$) yields $\mathrm{d}\bar{V} = -\frac{d-1}{d}(d-\rho)\bar{V}\,\mathrm{d}t + \text{noise}$ with quadratic-variation trace $\frac{2(d-1)}{N}\,\mathrm{d}t$, giving the **linearized ($N\to\infty$) fluctuation value** $d/(d-\rho)$. This value is **not** exact at finite $N$ for $\rho > 0$: at $N=1$, $|\bar{V}|^2 = |V_1|^2 \equiv 1$ so $N\mathbb{E}|\bar{V}|^2 = 1$; at $N=2, d=2$, the angle difference $\phi = \theta_1 - \theta_2$ has exact stationary density $\propto \exp((\rho/2)\cos\phi)$, yielding $N\mathbb{E}|\bar{V}|^2 = 1 + I_1(\rho/2)/I_0(\rho/2)$ (`1.242500` at $\rho=1$, rather than $2$).

   To obtain a **rigorous limit with an explicit finite-$N$ error bound** for the spatially homogeneous ($k=0$) interacting SDE $\mathrm{d}V_k = \frac{\rho}{N}\sum_{i=1}^N P_{V_k^\perp} V_i\,\mathrm{d}t + \sqrt{2}\,P_{V_k^\perp}\circ\mathrm{d}B_{t,k}$ on $(\mathbb{S}^{d-1})^N$ ($c=\nu=\sigma=1$):
   - *Reversible Gibbs measure:* $U(V) = -\frac{\rho N}{2}|\bar{V}|^2$ satisfies $-\nabla_{V_k}^{\mathbb{S}} U = \frac{\rho}{N}\sum_{i=1}^N P_{V_k^\perp} V_i$ (the $i=k$ term vanishes since $P_{V_k^\perp} V_k = 0$), so by Theorem 5 and uniform ellipticity on compact $(\mathbb{S}^{d-1})^N$, $\pi_N(\mathrm{d}V) = \mathcal{Z}_N^{-1}\exp(\frac{\rho N}{2}|\bar{V}|^2)\,\mathrm{d}V$ is the unique invariant probability measure. (At $\rho=0$, $V_k$ are i.i.d. uniform, giving $N\mathbb{E}|\bar{V}|^2 = 1$ exactly.)
   - *Hubbard–Stratonovich reduction:* For $0 < \rho < d$, let $G \sim \mathcal{N}(0, (\rho/N)I_d)$ be independent of $V \sim \pi_N$ and set $M = \rho\bar{V} + G$. Integrating out $V_1,\dots,V_N$ yields the exact radial marginal $p_M(m) = \tilde{\mathcal{Z}}_N^{-1}\exp(-N\mathcal{F}(|m|))$ with $\mathcal{F}(s) = \frac{s^2}{2\rho} - \ln\zeta_d(s)$, $\zeta_d(s) = \int_{\mathbb{S}^{d-1}} e^{sv_1}\,\mathrm{d}v = \Gamma(d/2)(s/2)^{1-d/2}I_{d/2-1}(s)$, $\mathcal{F}'(s) = s/\rho - A_d(s)$, and the exact identity $N\mathbb{E}|\bar{V}|^2 = N\mathbb{E}|M|^2/\rho^2 - d/\rho$ for all $N \ge 1$.
   - *Global Riccati comparison:* Let $g(s) = \frac{s}{d} - b s^3$ with $b = \frac{1}{d^2(d+2)}$. Exact algebra (`SymPy`) verifies $\frac{1}{d} - (1 - (s/d)^2 - \frac{d-1}{d}) = \frac{s^2}{d^2} > 0$ for all $s > 0$, and $g'(s) - (1 - g(s)^2 - \frac{d-1}{s}g(s)) = -\frac{s^4(2d(d+2)-s^2)}{d^4(d+2)^2} < 0$ for $0 < s < \sqrt{2d(d+2)}$ (while $g(s) \le 0 < A_d(s)$ for $s \ge \sqrt{d(d+2)}$). Together with $A_d(s) = \frac{s}{d} - b s^3 + \frac{2s^5}{d^3(d+2)(d+4)} + O(s^7)$, a first-crossing contradiction on $A_d'(s) = 1 - A_d(s)^2 - \frac{d-1}{s}A_d(s)$ proves $g(s) < A_d(s) < s/d$ for **all** $s > 0$ and $d \ge 2$.
   - *Integration-by-parts sandwich:* Setting $a = \frac{d-\rho}{d\rho} > 0$, we have $as < \mathcal{F}'(s) < as + bs^3$ for all $s > 0$. Applying $\operatorname{div}(m\,p_M)$ and $\operatorname{div}(|m|^2 m\,p_M)$ gives $\mathbb{E}[s\mathcal{F}'(s)] = d/N$ and $\mathbb{E}[s^3\mathcal{F}'(s)] = \frac{d+2}{N}\mathbb{E}[s^2]$. Hence $N\mathbb{E}[s^2] < d/a$, $\mathbb{E}[s^4] < \frac{d+2}{Na}\mathbb{E}[s^2]$, and $d/N < a\big(1 + \frac{b(d+2)}{Na^2}\big)\mathbb{E}[s^2]$. Substituting $N\mathbb{E}|\bar{V}|^2 = N\mathbb{E}[s^2]/\rho^2 - d/\rho$ yields, for **all $N \ge 1$, $d \ge 2$, and $0 < \rho < d$**,
     $$\frac{d}{d-\rho} - \frac{d^2\rho}{N(d-\rho)^3} < \frac{d}{d-\rho} - \frac{d^2\rho}{(d-\rho)\big(N(d-\rho)^2 + \rho^2\big)} < N\,\mathbb{E}|\bar{V}|^2 < \frac{d}{d-\rho},$$
     proving $\lim_{N\to\infty} N\mathbb{E}|\bar{V}|^2 = d/(d-\rho)$ with an explicit $O(1/N)$ finite-$N$ error bound (verified numerically to 84 dps across $d=2,3,4$ and $N \in [1, 1024]$ in `results_t4.json`, including $d=2, \rho=1$: `1.000000` at $N=1$, `1.242500` at $N=2$, `1.662699` at $N=8$, `1.889687` at $N=32$, `1.984643` at $N=256$, `1.996111` at $N=1024$).

   *Linearized spatial mode-$k$ ($k > 0$) fluctuation variances in $d=2$:* Solving the continuous Lyapunov equation $AC + CA^* + D = 0$ with $D_{mm} = 2m^2/N$ for the **linearized** fluctuating-hydrodynamics (Ornstein–Uhlenbeck) system around $f \equiv \rho$ gives $C = I/N$ at $\rho = 0$ for all $k$, and for truncation $M=2$ with $g = 1 - \frac{\rho}{2}\widehat{K}(Rk)$ yields the closed-form **linearized** density/flux fluctuation expressions
   $$N C_{00} = \frac{gk^2 + 16g + 6k^2 + 64}{16g^2 + 3gk^2 + 64g + 4k^2}, \qquad N C_{11} = \frac{16g + 7k^2 + 64}{16g^2 + 3gk^2 + 64g + 4k^2}.$$
   These $k > 0$ values are stated strictly as **linearized fluctuation values** (not exact finite-$N$ expectations of the nonlinear interacting SDE). At $\rho = 1.5, k = 1.0$ ($M=10$), the linearized $N\mathbb{E}|J_k^N|^2$ drops from `3.444424` (local $R=0$) to `3.280158` (Epanechnikov), `3.204322` (disk), and `2.680581` (Gaussian) at $R=0.5$.

---

## Theorem 5 — Stratonovich–Itô Equivalence and $\mathbb{S}^1$ Discretization Bias

For $d = 2, 3, 4$, `SymPy` polynomial reduction modulo $|V|^2 - 1$ proves for $\mathrm{d}V_k = \frac{\nu}{N}\sum_{i=1}^N K_R(X_i - X_k) P_{V_k^\perp} V_i\,\mathrm{d}t + \sqrt{2\sigma} P_{V_k^\perp} \circ \mathrm{d}B_{t,k}$:
1. Self-interaction $i=k$ vanishes identically ($P_{V^\perp} V = V(1 - |V|^2) = 0$ on $\mathbb{S}^{d-1}$).
2. Alignment drift $P_{V^\perp} W$ is strictly orthogonal to $V$.
3. Wong–Zakai Stratonovich-to-Itô drift equals $-(d-1)\sigma V$.
4. Itô norm drift $2V\cdot c + \operatorname{tr}(aa^T) = 0$ on $\mathbb{S}^{d-1}$, conserving $|V_k| \equiv 1$.
5. The Fokker–Planck generator coincides identically with $\sigma \sum_{i<j}\mathsf{A}_{ij}^2 = \sigma \Delta_{\mathbb{S}^{d-1}}$.
6. In $d=2$, angle-coordinate Euler–Maruyama $\mathrm{d}\theta_k = \frac{\nu}{N}\sum_i K_R(X_i - X_k)\sin(\theta_i - \theta_k)\,\mathrm{d}t + \sqrt{2\sigma}\,\mathrm{d}W_k$ has **exact** diffusivity $\sigma$ for all $\Delta t > 0$, whereas projected tangent-plane Euler–Maruyama incurs radial inflation $\sqrt{1 + 2\sigma\Delta t}$ and effective diffusivity bias $\sigma_{\mathrm{eff}} = \sigma(1 - 4\sigma\Delta t + O(\Delta t^2))$.

**C++17 algebraic, static i.i.d. sampling, and spatially homogeneous ($k=0$) $\mathbb{S}^1$ SDE checks:**
- *Algebraic self-interaction check:* 3-angle $\sin(\theta_0 - \theta_0)$ inclusion vs exclusion difference is bitwise `0.0`.
- *Static i.i.d. empirical-field sampling on $[0,1)^2$ (NOT a particle SDE):* with Epanechnikov kernel (`kind=2`), fixed $m_N = N R^2 = 8$ MSE stays $O(1)$ (`0.04993` at $N=200$ vs `0.05257` at $N=800$); optimal $R^* = 0.45 N^{-1/6}$ MSE decays `0.03886 -> 0.00900` (`ratio 4.317`, theory $8^{2/3}=4.0$).
- *Spatially homogeneous ($k=0$) interacting $N$-particle SDE on $\mathbb{S}^1$ (exact angle-coordinate EM):* at $d=2, \rho=1.0$, $N=1$ yields exact `1.0000` and $N=2$ (`200000` steps) yields `1.2357`, reproducing the exact Gibbs value `1 + I_1(0.5)/I_0(0.5) = 1.242500` (distinct from the linearized $N\to\infty$ limit `2.0`); at $N=256$ across $\rho \in \{0.0, 0.5, 1.0, 1.5\}$, empirical $N\mathbb{E}|\bar{V}|^2$ agrees within Monte Carlo tolerance with both the exact finite-$N$ Gibbs values (`1.0000`, `1.3310`, `1.9846`, `3.8305`) and the $N\to\infty$ limit $2/(2-\rho)$ (`0.956/1.000`, `1.220/1.333`, `1.842/2.000`, `4.157/4.000`).

---

## Primary-Source Printed-PDF Audit (`data/audit_report.json`)

Eight entries are checked dynamically by calculation (`8` flagged; zero hardcoded booleans) and eleven are recorded as `manual_reading_only`:
- **`2604.05927v1` Eq. (1.3) (p. 1 PNG inspected):** Unbound kernel index `X_i - X_j` instead of `X_i - X_k` (`i=k` term vanishes identically).
- **`2604.05927v1` Eq. (1.5) (p. 2 PNG inspected):** Negative cone radius `B(x, s-t)` in both subscripts; Section 2 correctly uses `B(x_0, t_0 - s)`.
- **`2604.05927v1` Thm 1.1 & Eq. (1.11):** Bound $\|f\|_\infty/\sqrt{d}$ is conservative by `2.221x` ($d=2$), `2.309x` ($d=3$), `2.356x` ($d=4$), $\sqrt{2\pi}=2.507\times$ ($d\to\infty$) for nonnegative $f$.
- **`2604.05927v1` Thms 1.2–1.3 (p. 3 PNG inspected):** $d=2$ requires $s > 7/8$, `1/8` above $d/2 - 1/4 = 3/4$.
- **`1908.00293v2` Eq. (23) & Remark 2.3:** At $d=2, T=1, c=1, N=10^{80}$, $\varepsilon_N = (\log\log N)^{-1/2} = 0.438$ yet the bound factor is $\sim 10^{9902} \gg 1$.
- **`2311.01980v2` Thm 4:** $\beta < d/(2(d+2))$ strictly excludes $\beta^* = d/(d+4)$ for all $d \ge 1$.
- **Issue `#9314` (`N R^{2d}\to\infty$):** $\beta < 1/2$ strictly excludes $\beta^*$ for all $d \ge 5$ (boundary at $d=4$).
- **`1102.1325v1` Thms 1–2:** Naive Lipschitz coupling at $d=2, N=10^{12}, R = N^{-1/6}$ yields $\exp(O(N^{1/2})) \sim 10^{434294}$, swamping $N^{-1/2} = 10^{-6}$.
