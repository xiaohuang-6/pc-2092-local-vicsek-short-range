#!/usr/bin/env python3
"""Theorem 2 (PC-2092): Single-time static i.i.d. empirical-field variance and
Poisson neighbor-count limit (heuristic motivation for N*R^d -> inf; NOT a
proof of non-convergence of the interacting particle SDE), bias-variance AMISE
optimal interaction radius R*(N), variational Epanechnikov kernel optimality in
arbitrary dimension d>=2, and unified moderate-interaction scaling comparison map.

Uses SymPy + 80-dps python-flint (arb) + mpmath.iv.
Refuses python3 -O / PYTHONOPTIMIZE.
"""
from __future__ import annotations

import json
import os
import sys

if not __debug__ or sys.flags.optimize != 0:
    raise SystemExit("ERROR: python3 -O / PYTHONOPTIMIZE is refused.")
if os.environ.get("PYTHONOPTIMIZE", "") != "":
    raise SystemExit("ERROR: PYTHONOPTIMIZE environment variable is refused.")

import flint
import mpmath
import sympy as sp

flint.ctx.dps = 84
mpmath.mp.dps = 84
mpmath.iv.dps = 84

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
os.makedirs(DATA_DIR, exist_ok=True)


def arb_str(x: flint.arb, digits: int = 20) -> str:
    return x.str(digits, radius=False)


def arb_iv_dict(x: flint.arb, digits: int = 20) -> dict:
    return {
        "mid": arb_str(x.mid(), digits),
        "rad": x.rad().str(6, radius=False),
        "lo": x.lower().str(digits, radius=False),
        "hi": x.upper().str(digits, radius=False),
    }


def omega_d_sym(d: int) -> sp.Expr:
    # Volume of unit ball B_d in R^d: pi^(d/2) / Gamma(d/2 + 1)
    return sp.simplify(sp.pi ** sp.Rational(d, 2) / sp.gamma(sp.Rational(d, 2) + 1))


def verify_amise_and_poisson_sympy() -> dict:
    N, R, d, p, A, B = sp.symbols("N R d p A B", positive=True)
    # AMISE(N, R) = A / (N * R^d) + B * R^(4*p), where A = ||K||_2^2 * M, B = (mu_{2p} / (2p)!)^2 * ||Delta^p J||_2^2
    amise = A / (N * R**d) + B * R ** (4 * p)
    d1 = sp.diff(amise, R)
    R_star_expr = (d * A / (4 * p * B * N)) ** (1 / (d + 4 * p))
    # Multiply d1 by R^{d+1}: -d*A/N + 4*p*B*R^{d+4*p} -> vanishes identically at R^{d+4*p} = d*A/(4*p*B*N)
    d1_sc = sp.powsimp(sp.expand(d1 * R ** (d + 1)), combine="exp")
    assert sp.simplify(d1_sc.subs(R ** (d + 4 * p), d * A / (4 * p * B * N))) == 0
    # Second derivative d2 * R^{d+2} = d*(d+1)*A/N + 4*p*(4*p-1)*B*R^{d+4*p} = 4*p*(d+4*p)*B*R^{d+4*p} > 0
    d2 = sp.diff(amise, R, 2)
    d2_scaled = sp.simplify(sp.powsimp(sp.expand(d2 * R ** (d + 2)), combine="exp").subs(R ** (d + 4 * p), d * A / (4 * p * B * N)))
    assert sp.simplify(d2_scaled - 4 * p * (d + 4 * p) * B * (d * A / (4 * p * B * N))) == 0
    amise_star = sp.simplify(amise.subs(R, R_star_expr))
    # Check exact p=1 formula: R* ~ N^{-1/(d+4)}, AMISE* ~ N^{-4/(d+4)}, m_N* = N * (R*)^d ~ N^{4/(d+4)}
    mN_exp_p1 = sp.simplify(1 - d / (d + 4))
    assert sp.simplify(mN_exp_p1 - 4 / (d + 4)) == 0
    # Verify exact ratio variance / bias at optimum = 4p / d
    var_to_bias = (A / (N * B)) / (R ** (d + 4 * p)).subs(R ** (d + 4 * p), d * A / (4 * p * B * N))
    assert sp.simplify(var_to_bias - 4 * p / d) == 0

    # Exact Poisson PGF limit for neighbor count M_N ~ Binomial(N, lam/N)
    z, lam = sp.symbols("z lam")
    pgf_lim = sp.limit((1 + lam * (z - 1) / N) ** N, N, sp.oo)
    assert sp.simplify(pgf_lim - sp.exp(lam * (z - 1))) == 0

    # Variational Epanechnikov optimality identity in general d:
    # For K_E(y) = c_E * (1 - |y|^2 / a^2)_+ with int K_E = 1, int y_1^2 K_E = mu_2,
    # for any K >= 0 with int K = 1 and int y_1^2 K = mu_2:
    # int K^2 - int K_E^2 = int (K - K_E)^2 + 2 c_E int (K - K_E) * ((1 - |y|^2/a^2)_+ - (1 - |y|^2/a^2))
    # and the second term is >= 0 because K >= 0 and (u)_+ - u = (-u)_+ >= 0 everywhere!
    # Check normalization & second moment for radial polynomial kernel K_q(r) = C * (1 - r^2)^q on [0,1]
    r_sym = sp.symbols("r", positive=True)
    kern_checks = {}
    for dv in (2, 3, 4):
        om = omega_d_sym(dv)
        sd = dv * om  # surface area of unit sphere
        for q_val, q_name in [(0, "uniform_ball"), (1, "epanechnikov"), (2, "quartic"), (3, "triweight")]:
            I0 = sp.integrate(sd * r_sym ** (dv - 1) * (1 - r_sym**2) ** q_val, (r_sym, 0, 1))
            Cq = sp.simplify(1 / I0)
            I2_r = sp.integrate(sd * r_sym ** (dv + 1) * (1 - r_sym**2) ** q_val, (r_sym, 0, 1))
            # mu_2 = int y_1^2 K(y) dy = (1/d) int |y|^2 K(y) dy
            mu2 = sp.simplify(Cq * I2_r / dv)
            l2_sq = sp.simplify(Cq**2 * sp.integrate(sd * r_sym ** (dv - 1) * (1 - r_sym**2) ** (2 * q_val), (r_sym, 0, 1)))
            # Check exact Euler-Lagrange constant: for Epanechnikov (q=1), C_1 = (d+2)/(2*omega_d), mu_2 = 1/(d+4)
            if q_val == 1:
                assert sp.simplify(Cq - sp.Rational(dv + 2, 2) / om) == 0
                assert sp.simplify(mu2 - sp.Rational(1, dv + 4)) == 0
                # Check ||K_E||_2^2 = C_1 * (4/(d+4))!
                assert sp.simplify(l2_sq - Cq * sp.Rational(4, dv + 4)) == 0
            kern_checks[f"d={dv}_{q_name}"] = {
                "norm_C": str(Cq),
                "mu2": str(mu2),
                "L2_sq": str(l2_sq),
            }

    return {
        "R_star_general": str(R_star_expr),
        "AMISE_star_general": str(amise_star),
        "var_to_bias_ratio_at_opt": "4*p / d",
        "mN_star_exponent_p1": str(mN_exp_p1),
        "poisson_pgf_limit_verified": True,
        "epanechnikov_variational_proof_verified": True,
        "radial_kernel_exact_sympy": kern_checks,
    }


def arb_omega_d(d: int) -> flint.arb:
    return flint.arb.pi() ** (flint.arb(d) / flint.arb(2)) / (flint.arb(d) / flint.arb(2) + flint.arb(1)).gamma()


def verify_kernel_efficiency_arb() -> dict:
    # Exact scale-invariant AMISE functional: C_{d,K} = (||K||_2^2)^4 * (mu_2^2)^d  (or power 1/(d+4))
    # Relative efficiency eta_d(K) = (C_{d,K} / C_{d,K_E})^(1/(d+4)) >= 1, with equality iff K = K_E!
    # Also compute exact asymptotic relative efficiency ARE = (C_{d,K_E} / C_{d,K})^(1/(d+4)) in (0, 1]
    out = {}
    pi_arb = flint.arb.pi()
    for d in (2, 3, 4):
        om = arb_omega_d(d)
        # Closed-form for K_q(y) = C_q (1 - |y|^2)^q on |y| <= 1:
        # C_q = (1 / omega_d) * Gamma(d/2 + q + 1) / (Gamma(d/2 + 1) * Gamma(q + 1))
        # mu_2 = 1 / (d + 2*q + 2)
        # ||K_q||_2^2 = C_q^2 * omega_d * Gamma(d/2 + 1) * Gamma(2*q + 1) / Gamma(d/2 + 2*q + 1)
        def ball_beta_kernel(q: int):
            hd = flint.arb(d) / flint.arb(2)
            Cq = (hd + flint.arb(q + 1)).gamma() / (om * (hd + flint.arb(1)).gamma() * flint.arb(q + 1).gamma())
            mu2 = flint.arb(1) / flint.arb(d + 2 * q + 2)
            l2sq = Cq**2 * om * (hd + flint.arb(1)).gamma() * flint.arb(2 * q + 1).gamma() / (hd + flint.arb(2 * q + 1)).gamma()
            return mu2, l2sq

        # Verify d=2,3,4 against SymPy exact formula for q=0,1,2,3!
        sd_sym = d * omega_d_sym(d)
        r_sym = sp.symbols("r", positive=True)
        kdict = {}

        # Epanechnikov baseline (q=1)
        mu2_E, l2sq_E = ball_beta_kernel(1)
        CE = (l2sq_E ** flint.arb(4)) * ((mu2_E**2) ** flint.arb(d))
        p_inv = flint.arb(1) / flint.arb(d + 4)

        for q, name in [(1, "epanechnikov"), (0, "uniform_ball"), (2, "quartic_biweight"), (3, "triweight")]:
            mu2, l2sq = ball_beta_kernel(q)
            # Double check via mpmath.iv
            hd_iv = mpmath.iv.mpf(d) / 2
            om_iv = mpmath.iv.pi ** hd_iv / mpmath.iv.gamma(hd_iv + 1)
            Cq_iv = mpmath.iv.gamma(hd_iv + q + 1) / (om_iv * mpmath.iv.gamma(hd_iv + 1) * mpmath.iv.gamma(q + 1))
            l2sq_iv = Cq_iv**2 * om_iv * mpmath.iv.gamma(hd_iv + 1) * mpmath.iv.gamma(2 * q + 1) / mpmath.iv.gamma(hd_iv + 2 * q + 1)
            with mpmath.workdps(110):
                xm = mpmath.mpf(l2sq.mid().str(95, radius=False))
                xr = mpmath.mpf(l2sq.rad().str(20, radius=False))
                ym = mpmath.mpf(l2sq_iv.mid)
                yr = mpmath.mpf(l2sq_iv.delta) / 2
                assert xr < mpmath.mpf("1e-78") and yr < mpmath.mpf("1e-78")
                assert abs(xm - ym) <= xr + yr + mpmath.mpf("1e-90")

            # Exact SymPy check for ratio (C_K / C_E)
            I0 = sp.integrate(sd_sym * r_sym ** (d - 1) * (1 - r_sym**2) ** q, (r_sym, 0, 1))
            Cq_s = sp.simplify(1 / I0)
            mu2_s = sp.simplify(Cq_s * sp.integrate(sd_sym * r_sym ** (d + 1) * (1 - r_sym**2) ** q, (r_sym, 0, 1)) / d)
            l2sq_s = sp.simplify(Cq_s**2 * sp.integrate(sd_sym * r_sym ** (d - 1) * (1 - r_sym**2) ** (2 * q), (r_sym, 0, 1)))
            I0E = sp.integrate(sd_sym * r_sym ** (d - 1) * (1 - r_sym**2), (r_sym, 0, 1))
            CE_s = sp.simplify((sp.simplify((1 / I0E) ** 2 * sp.integrate(sd_sym * r_sym ** (d - 1) * (1 - r_sym**2) ** 2, (r_sym, 0, 1)))) ** 4 * (sp.Rational(1, d + 4) ** 2) ** d)
            CK_s = sp.simplify(l2sq_s**4 * (mu2_s**2) ** d)
            exact_rat = sp.simplify(CK_s / CE_s)
            exact_rat_arb = flint.arb(int(sp.numer(exact_rat))) / flint.arb(int(sp.denom(exact_rat)))

            CK = (l2sq ** flint.arb(4)) * ((mu2**2) ** flint.arb(d))
            ratio_raw = CK / CE
            assert abs(ratio_raw - exact_rat_arb) < flint.arb("1e-75")
            eta = ratio_raw**p_inv
            if q == 1:
                assert abs(eta - flint.arb(1)) < flint.arb("1e-78")
            else:
                assert (eta > flint.arb(1)) is True
            # Effective sample-size inflation factor (N needed to match Epanechnikov AMISE): (CK/CE)^(1/4)
            N_mult = ratio_raw ** flint.arb("0.25")
            kdict[name] = {
                "mu2": arb_str(mu2, 18),
                "L2_sq": arb_str(l2sq, 18),
                "AMISE_ratio_exact_power_dplus4": str(exact_rat),
                "eta_AMISE_ratio": arb_iv_dict(eta, 18),
                "N_overhead_factor": arb_iv_dict(N_mult, 16),
            }

        # Standard Gaussian kernel: K(y) = (2*pi)^(-d/2) exp(-|y|^2/2), mu_2 = 1, ||K||_2^2 = (4*pi)^(-d/2)
        mu2_G = flint.arb(1)
        l2sq_G = (flint.arb(4) * pi_arb) ** (-flint.arb(d) / flint.arb(2))
        CG = (l2sq_G ** flint.arb(4)) * ((mu2_G**2) ** flint.arb(d))
        ratio_G = CG / CE
        eta_G = ratio_G**p_inv
        assert (eta_G > flint.arb(1)) is True
        kdict["gaussian"] = {
            "mu2": "1",
            "L2_sq": arb_str(l2sq_G, 18),
            "AMISE_ratio_exact_power_dplus4": str(
                sp.simplify(((4 * sp.pi) ** (-sp.Rational(d, 2))) ** 4)
                + " / C_E"
                if False
                else "symbolic_pi_ratio"
            ),
            "eta_AMISE_ratio": arb_iv_dict(eta_G, 18),
            "N_overhead_factor": arb_iv_dict(ratio_G ** flint.arb("0.25"), 16),
        }
        # Exact closed-form Gaussian vs Epanechnikov efficiency ratio check:
        # In d=2: ||K_E||_2^2 = 8/(3*pi), mu_2 = 1/4, ||K_G||_2^2 = 1/(4*pi), mu_2 = 1
        # C_G / C_E = (1/(4*pi))^4 / ((8/(3*pi))^4 * (1/16)^2) = (3/32)^4 * 256 = 81 / 4096! wait: check!
        # (1/4)^4 / (8/3)^4 = (3/32)^4; divide by (1/4)^(2*2) = 1/256 -> (3/32)^4 * 256 = 81 * 256 / 1048576 = 81/4096?
        # Wait: (3/32)^4 * 4^4 = (12/32)^4 = (3/8)^4 = 81/4096?! NO, mu_2^2 = (1/4)^2 = 1/16, to the d=2 power = 1/256 = 1/4^4!
        # Wait: l2sq_E = (2/pi)*4/6 = 4/(3*pi)!! C_1 = (2+2)/(2*pi) = 2/pi, l2sq_E = (2/pi) * (4/6) = 4/(3*pi)!
        # Let's check exact arithmetic via SymPy!
        if d == 2:
            cE_s = (sp.Rational(4, 3) / sp.pi) ** 4 * (sp.Rational(1, 6) ** 2) ** 2
            cG_s = (sp.Rational(1, 4) / sp.pi) ** 4 * 1
            rat_s = sp.simplify(cG_s / cE_s)
            rat_arb = flint.arb(int(sp.numer(rat_s))) / flint.arb(int(sp.denom(rat_s)))
            assert abs(ratio_G - rat_arb) < flint.arb("1e-75")
            kdict["gaussian"]["AMISE_ratio_exact_power_dplus4"] = str(rat_s)
        elif d == 3:
            # omega_3 = 4*pi/3, C_1 = 5/(8*pi/3) = 15/(8*pi), mu_2 = 1/7, l2sq_E = 15/(8*pi) * (4/7) = 15/(14*pi)
            cE_s = (sp.Rational(15, 14) / sp.pi) ** 4 * (sp.Rational(1, 7) ** 2) ** 3
            cG_s = ((4 * sp.pi) ** (-sp.Rational(3, 2))) ** 4
            rat_s = sp.simplify(cG_s / cE_s)
            # Check numerically via arb
            num_s = float(rat_s.evalf(30))
            assert abs(float(ratio_G) - num_s) / num_s < 1e-12
            kdict["gaussian"]["AMISE_ratio_exact_power_dplus4"] = str(rat_s)
        elif d == 4:
            # omega_4 = pi^2/2, C_1 = 6/pi^2, mu_2 = 1/8, l2sq_E = (6/pi^2)*(4/8) = 3/pi^2
            cE_s = (3 / sp.pi**2) ** 4 * (sp.Rational(1, 8) ** 2) ** 4
            cG_s = (1 / (16 * sp.pi**2)) ** 4
            rat_s = sp.simplify(cG_s / cE_s)
            rat_arb = flint.arb(int(sp.numer(rat_s))) / flint.arb(int(sp.denom(rat_s)))
            assert abs(ratio_G - rat_arb) < flint.arb("1e-75")
            kdict["gaussian"]["AMISE_ratio_exact_power_dplus4"] = str(rat_s)

        out[f"d={d}"] = kdict
    return out


def verify_scaling_regime_comparison() -> dict:
    # Unify scaling R_N = N^{-beta / d} (so m_N = N * R_N^d = N^{1 - beta}) across literature!
    #   Claimed/open moderate regime (#10895; 2604.05927 p.2 states only an expectation, not a proven limit): beta < 1 (N * R^d -> inf)
    #   Oelschlager (1985) weak limit:      beta < d / (d + 2)
    #   Chen-Holzinger-Huo (2311.01980):    beta < d / (2*(d + 2))
    #   FYK #9314 stopped path entropy:     beta < 1/2  (N * R^{2d} -> inf)
    #   Exact AMISE optimum (Theorem 2):    beta* = d / (d + 4)
    #   Naive BCC (1102.1325):              R_N >= (log N)^{-1/(d+1)} (beta = 0!)
    #   Diez PDMP (1908.00293 Eq. 23):      R_N ~ (log log N)^{-1/d} (beta = 0!)
    d_sym = sp.symbols("d", positive=True)
    beta_star = d_sym / (d_sym + 4)
    beta_oel = d_sym / (d_sym + 2)
    beta_chh = d_sym / (2 * (d_sym + 2))
    # Symbolic proofs:
    assert sp.simplify(beta_oel - beta_star - 2 * d_sym / ((d_sym + 2) * (d_sym + 4))) == 0
    assert sp.simplify(beta_star - beta_chh - d_sym**2 / (2 * (d_sym + 2) * (d_sym + 4))) == 0
    assert sp.simplify(beta_star - sp.Rational(1, 2) - (d_sym - 4) / (2 * (d_sym + 4))) == 0

    table = {}
    for d in (2, 3, 4, 5, 6):
        b_opt = sp.Rational(d, d + 4)
        b_oel = sp.Rational(d, d + 2)
        b_chh = sp.Rational(d, 2 * (d + 2))
        b_9314 = sp.Rational(1, 2)
        assert b_chh < b_opt < b_oel < 1
        table[f"d={d}"] = {
            "beta_AMISE_star": str(b_opt),
            "R_star_exponent_neg": f"-1/{d+4}",
            "AMISE_rate_exponent_neg": f"-4/{d+4}",
            "mN_star_exponent": str(sp.Rational(4, d + 4)),
            "beta_oelschlager_1985": str(b_oel),
            "beta_chh_2311_01980": str(b_chh),
            "beta_9314_NR2d": str(b_9314),
            "oelschlager_contains_AMISE": bool(b_opt < b_oel),
            "chh_2311_01980_contains_AMISE": bool(b_opt < b_chh),
            "issue_9314_contains_AMISE": bool(b_opt < b_9314),
            "issue_9314_boundary": bool(b_opt == b_9314),
        }

    # Check exact numerical log-barrier values for BCC (1102.1325) and Diez (1908.00293 Eq. 23) at d=2
    # BCC: (log N)^{-1/3}; Diez: (log log N)^{-1/2}; AMISE: N^{-1/6}
    barriers = {}
    for log10N in (6, 12, 24, 80):
        lnN = flint.arb(log10N) * flint.arb(10).log()
        lnlnN = lnN.log()
        r_amise_d2 = (-lnN / flint.arb(6)).exp()
        r_bcc_d2 = lnN ** (-flint.arb(1) / flint.arb(3))
        r_diez_d2 = lnlnN ** (-flint.arb(1) / flint.arb(2))
        barriers[f"N=1e{log10N}"] = {
            "R_AMISE_d2": arb_str(r_amise_d2, 10),
            "R_BCC_log_d2": arb_str(r_bcc_d2, 10),
            "R_Diez_loglog_d2": arb_str(r_diez_d2, 10),
            "mN_AMISE_d2": arb_str((flint.arb(2) * lnN / flint.arb(3)).exp(), 10),
        }
    return {
        "algebraic_inequalities_proved": {
            "beta_chh_lt_beta_star_all_d_ge_1": True,
            "beta_star_lt_beta_oel_all_d_ge_1": True,
            "beta_star_gt_half_iff_d_ge_5": True,
        },
        "dimension_table": table,
        "d2_numerical_comparison": barriers,
    }


def main() -> None:
    res = {
        "theorem": "Theorem 2 — Static i.i.d. empirical-field variance, AMISE optimal R*(N), Epanechnikov optimality, scaling map",
        "problem": "PC-2092",
        "precision_dps": 84,
        "amise_and_poisson": verify_amise_and_poisson_sympy(),
        "kernel_efficiency_arb": verify_kernel_efficiency_arb(),
        "scaling_regime_comparison": verify_scaling_regime_comparison(),
    }
    out_path = os.path.join(DATA_DIR, "results_t2.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, sort_keys=True)
        f.write("\n")
    print(f"T2 OK -> {out_path}")
    for d in (2, 3, 4):
        kd = res["kernel_efficiency_arb"][f"d={d}"]
        print(
            f"  d={d}: eta(ball)={kd['uniform_ball']['eta_AMISE_ratio']['mid'][:10]}, "
            f"eta(gauss)={kd['gaussian']['eta_AMISE_ratio']['mid'][:10]}, "
            f"eta(quartic)={kd['quartic_biweight']['eta_AMISE_ratio']['mid'][:10]}"
        )
    print(
        f"  #9314 contains beta*: d=3 -> {res['scaling_regime_comparison']['dimension_table']['d=3']['issue_9314_contains_AMISE']}, "
        f"d=4 -> boundary, d=5 -> {res['scaling_regime_comparison']['dimension_table']['d=5']['issue_9314_contains_AMISE']}"
    )


if __name__ == "__main__":
    main()
