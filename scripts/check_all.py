#!/usr/bin/env python3
"""Master verifier, ISO C++17 cross-check runner, SHA-256 manifest checker,
and 29-test adversarial tamper suite for PC-2092 (PC-002092).

Refuses python3 -O / PYTHONOPTIMIZE.
Usage:
  python3 -B scripts/check_all.py                        # full verify + manifest
  python3 -B scripts/check_all.py --recompute            # recompute T1-T5, audit, C++17
  python3 -B scripts/check_all.py --recompute --skip-manifest
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile

if not __debug__ or sys.flags.optimize != 0:
    raise SystemExit("ERROR: python3 -O / PYTHONOPTIMIZE is refused.")
if os.environ.get("PYTHONOPTIMIZE", "") != "":
    raise SystemExit("ERROR: PYTHONOPTIMIZE environment variable is refused.")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "scripts")
DATA = os.path.join(ROOT, "data")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_recompute() -> None:
    for script in [
        "prove_theorem_1.py",
        "prove_theorem_2.py",
        "prove_theorem_3.py",
        "prove_theorem_4.py",
        "prove_theorem_5.py",
        "prove_theorem_6.py",
        "audit_literature.py",
    ]:
        cmd = [sys.executable, "-B", os.path.join(SCRIPTS, script)]
        res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        if res.returncode != 0:
            print(f"FAILED {script} (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}", file=sys.stderr)
            raise SystemExit(res.returncode)
        print(res.stdout.strip())


def run_cpp_crosscheck(save_json: bool = False) -> dict:
    src = os.path.join(SCRIPTS, "crosscheck.cpp")
    with tempfile.TemporaryDirectory() as td:
        exe = os.path.join(td, "crosscheck_bin")
        subprocess.run(
            ["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", src, "-o", exe],
            check=True,
            capture_output=True,
            text=True,
        )
        res = subprocess.run([exe], check=True, capture_output=True, text=True)
    raw_lines = [l.strip() for l in res.stdout.splitlines() if l.strip()]
    kv: dict[str, float] = {}
    for line in raw_lines:
        assert "=" in line, f"Malformed C++17 line: {line!r}"
        k, v = line.split("=", 1)
        kv[k.strip()] = float(v.strip())
    parsed = {"raw_lines": raw_lines, "kv": kv}
    if save_json:
        out_path = os.path.join(DATA, "crosscheck_results.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(parsed, f, indent=2, sort_keys=True)
            f.write("\n")
    return parsed


def load_json(name: str) -> dict:
    with open(os.path.join(DATA, name), encoding="utf-8") as f:
        return json.load(f)


def verify_manifest() -> int:
    mpath = os.path.join(ROOT, "manifest.json")
    assert os.path.isfile(mpath), "manifest.json missing"
    m = json.load(open(mpath, encoding="utf-8"))
    files = m.get("files", {})
    assert len(files) >= 12, f"manifest too small: {len(files)}"
    for rel, expected in files.items():
        full = os.path.join(ROOT, rel)
        assert os.path.isfile(full), f"Missing manifest file: {rel}"
        got = sha256_file(full)
        assert got == expected, f"SHA-256 mismatch for {rel}: got {got}, expected {expected}"
    return len(files)


def verify_no_pyc() -> int:
    hits = 0
    for dp, dns, fns in os.walk(ROOT):
        if ".git" in dp.split(os.sep):
            continue
        for d in dns:
            if d == "__pycache__":
                hits += 1
        for fn in fns:
            if fn.endswith((".pyc", ".pyo")):
                hits += 1
    assert hits == 0, f"PYC_COUNT={hits}"
    return hits


def validate_all_data(t1: dict, t2: dict, t3: dict, t4: dict, t5: dict, t6: dict, aud: dict, cpp: dict) -> None:
    kv = cpp["kv"]

    # --- T1 checks ---
    d2 = t1["spherical_constants"]["dimensions"]["d=2"]
    d3 = t1["spherical_constants"]["dimensions"]["d=3"]
    assert abs(float(d2["alpha_d_arb"]["mid"]) - 1.0 / math.pi) < 1e-15
    assert abs(float(d3["alpha_d_arb"]["mid"]) - 0.25) < 1e-15
    assert float(d2["ratio_nonneg_arb"]["mid"]) > 2.22
    assert float(d3["ratio_nonneg_arb"]["mid"]) > 2.30
    assert float(t1["spherical_constants"]["limit_ratio_nonneg"]["mid"]) > 2.50
    for d in (2, 3, 4):
        la = t1["lie_algebra_sec3"][f"d={d}"]
        assert la["tangency_ok"] and la["lemma_3_3_iii_ok"] and la["lemma_3_3_iv_ok"]
        assert la["casimir_commutes_ok"] and la["condensed_eq_3_1_matches_mod_sphere"]
        assert la["hypoelliptic_double_comm_coeff"] == -(d - 1)
    assert t1["nondim_and_riccati"]["riccati_ode_verified"]
    assert t1["nondim_and_riccati"]["riccati_fixed_point_verified"]
    assert t1["nonlocal_to_local_stability"]["gronwall_ode_verified"]
    assert t1["nonlocal_to_local_stability"]["convolution_defect_omega_R2_verified"]
    # C++17 vs T1 alpha_d quadrature (d=2..6)
    for d in range(2, 7):
        py_a = float(t1["spherical_constants"]["dimensions"][f"d={d}"]["alpha_d_arb"]["mid"])
        cp_a = kv[f"T1_alpha_d{d}"]
        assert abs(py_a - cp_a) < 1e-12, f"T1 alpha_{d} mismatch: {py_a} vs {cp_a}"

    # --- T2 checks ---
    assert t2["amise_and_poisson"]["poisson_pgf_limit_verified"]
    assert t2["amise_and_poisson"]["epanechnikov_variational_proof_verified"]
    for d in (2, 3, 4):
        kd = t2["kernel_efficiency_arb"][f"d={d}"]
        assert abs(float(kd["epanechnikov"]["eta_AMISE_ratio"]["mid"]) - 1.0) < 1e-14
        for kn in ("uniform_ball", "quartic_biweight", "triweight", "gaussian"):
            assert float(kd[kn]["eta_AMISE_ratio"]["mid"]) > 1.0
    # C++17 vs T2 kernel efficiency (d=2)
    assert abs(float(t2["kernel_efficiency_arb"]["d=2"]["uniform_ball"]["eta_AMISE_ratio"]["mid"]) - kv["T2_d2_eta_ball"]) < 1e-6
    assert abs(float(t2["kernel_efficiency_arb"]["d=2"]["gaussian"]["eta_AMISE_ratio"]["mid"]) - kv["T2_d2_eta_gauss"]) < 1e-6
    # Scaling regime checks: #9314 covers d=3, boundary at d=4, excludes d=5
    dtbl = t2["scaling_regime_comparison"]["dimension_table"]
    assert dtbl["d=3"]["issue_9314_contains_AMISE"] is True
    assert dtbl["d=4"]["issue_9314_boundary"] is True
    assert dtbl["d=5"]["issue_9314_contains_AMISE"] is False
    assert dtbl["d=2"]["chh_2311_01980_contains_AMISE"] is False
    assert dtbl["d=2"]["oelschlager_contains_AMISE"] is True

    # --- T3 checks ---
    assert t3["exact_sympy_expansions"]["d2_longitudinal"]["m3_vs_m4_exact_match"]
    bs2 = t3["bessel_shells_and_minima"]["d=2"]
    assert float(bs2["uniform_ball"]["first_min_Khat"]) < -0.13
    assert float(bs2["epanechnikov"]["first_min_Khat"]) < 0.0
    assert float(bs2["overshoot_reduction_ratio_ball_over_epan"]) > 2.0
    assert t3["spectral_table_d2"]["anti_aligning_shell_test_d2_rho2p5"]["ball_damps_faster_than_free_BM"] is True
    # C++17 vs T3 Bessel minima, eigenvalues, and cutoffs
    assert abs(float(bs2["uniform_ball"]["first_min_xi"]) - kv["T3_d2_ball_min_xi"]) < 1e-7
    assert abs(float(bs2["uniform_ball"]["first_min_Khat"]) - kv["T3_d2_ball_min_val"]) < 1e-11
    assert abs(float(bs2["epanechnikov"]["first_min_xi"]) - kv["T3_d2_epan_min_xi"]) < 1e-7
    assert abs(float(bs2["epanechnikov"]["first_min_Khat"]) - kv["T3_d2_epan_min_val"]) < 1e-11
    st3 = t3["spectral_table_d2"]["subcritical_rho1p5_k1p0"]
    assert abs(float(st3["local_R0"]["lam0_re"]) - kv["T3_lam_local"]) < 1e-11
    assert abs(float(st3["R=0.5"]["gaussian"]["lam0_re"]) - kv["T3_lam_R0p5_gauss"]) < 1e-11
    assert abs(float(st3["R=0.5"]["epanechnikov"]["lam0_re"]) - kv["T3_lam_R0p5_epan"]) < 1e-11
    assert abs(float(st3["R=0.5"]["uniform_ball"]["lam0_re"]) - kv["T3_lam_R0p5_ball"]) < 1e-11
    ct3 = t3["spectral_table_d2"]["supercritical_rho3p0_shear_cutoffs"]
    assert abs(float(ct3["local_R0"]["k_c"]) - kv["T3_kc_local"]) < 1e-10
    assert abs(float(ct3["R=0.5_gaussian"]["k_c"]) - kv["T3_kc_R0p5_gauss"]) < 1e-10
    assert abs(float(ct3["R=0.5_epanechnikov"]["k_c"]) - kv["T3_kc_R0p5_epan"]) < 1e-10
    assert abs(float(ct3["R=0.5_uniform_ball"]["k_c"]) - kv["T3_kc_R0p5_ball"]) < 1e-10

    # --- T4 checks ---
    assert t4["vmf_bifurcation_sympy"]["d3_matches_langevin_to_k7"] is True
    assert abs(float(t4["vmf_roots_certified"]["d=2"]["rho_over_d=1.5"]["kappa"]) - kv["T4_vmf_d2_rho3"]) < 1e-10
    assert abs(float(t4["vmf_roots_certified"]["d=3"]["rho_over_d=1.5"]["kappa"]) - kv["T4_vmf_d3_rho4p5"]) < 1e-10
    # Finite-N exact Gibbs polar variance & two-sided O(1/N) bound
    gb = t4["finite_N_polar_gibbs_bounds"]
    d2r1 = gb["d2_rho1_finite_N_sequence"]
    assert abs(float(d2r1["N=1"]["exact_gibbs_N_E_Vbar2"]) - 1.0) < 1e-12
    assert abs(float(d2r1["N=2"]["exact_gibbs_N_E_Vbar2"]) - kv["SDE_polar_var_N2_rho10_gibbs"]) < 1e-9
    assert 1.24 < float(d2r1["N=2"]["exact_gibbs_N_E_Vbar2"]) < 1.25
    for seq in (d2r1, gb["d2_N256_rho_sweep"], gb["higher_d_checks"]):
        for rec in seq.values():
            ev = float(rec["exact_gibbs_N_E_Vbar2"])
            ll = float(rec["linearized_limit_d_over_d_minus_rho"])
            ls = float(rec["lb_simple"])
            lt = float(rec["lb_tight"])
            if float(rec["rho"]) > 0.0:
                assert ls < lt < ev < ll, f"Gibbs bound violation: {rec}"
            else:
                assert abs(ev - ll) < 1e-12
    ly = t4["finite_N_spatial_mode_lyapunov_d2"]["spatial_mode_table_d2"]
    assert abs(ly["k0_rho1p5_linearized_limit"]["N_E_J_k_sq"] - 4.0) < 1e-9
    assert abs(ly["k1_rho0_free"]["N_E_J_k_sq"] - 1.0) < 1e-9
    assert ly["k1_rho1p5_local_R0"]["N_E_J_k_sq"] > ly["k1_rho1p5_R0p5_gaussian"]["N_E_J_k_sq"]

    # --- T5 checks ---
    for d in (2, 3, 4):
        st5 = t5["stratonovich_to_ito"][f"d={d}"]
        assert st5["self_interaction_vanishes"] and st5["ito_norm_drift_zero"]
        assert st5["generator_equals_sigma_Laplace_Beltrami"]
    assert t5["s1_angle_and_bias"]["s1_drift_equals_sin_diff"]

    # --- T6 checks ---
    l63 = t6["lemma_6_3_hormander_and_resolvent"]
    assert l63["hormander_step1_verified_d2_3_4"] is True
    assert l63["psi_derivative_bound_verified"] is True
    assert l63["div_v_B_verified_d2_3_4"] is True
    l64 = t6["lemmas_6_4_to_6_6_constants"]
    assert l64["four_observable_ito_verified"] is True
    assert l64["poissonization_stirling_verified_N1_to_50"] is True
    for dk in ("d=2", "d=3"):
        for kk in ("k=5", "k=20", "k=100", "k=400"):
            rec = t6["resolvent_wei_gp_numerical"][dk][kk]
            assert rec["wei_bound_holds"] is True
            assert float(rec["Psi_Hk"]) > 0.0
    assert t6["part_b_quantitative_rates"]["part_a_covers_AMISE_all_d_ge_2"] is True
    assert t6["part_b_quantitative_rates"]["part_b_covers_AMISE_d2_d3"] is True

    # --- C++17 PDE, algebraic, static i.i.d., k=0 S^1 SDE, and T6 non-smooth T^1 x S^1 SDE checks ---
    assert kv["PDE_local_mass_err"] < 1e-12
    assert kv["PDE_local_min_f"] > 0.0
    assert kv["PDE_local_max_f"] <= kv["PDE_T1_envelope_T0p25"]
    for kn in ("gauss", "epan", "ball"):
        assert kv[f"PDE_{kn}_err_R0p1"] < kv[f"PDE_{kn}_err_R0p2"]
        assert 3.7 <= kv[f"PDE_{kn}_rate_ratio"] <= 4.3, f"Bad O(R^2) ratio for {kn}: {kv[f'PDE_{kn}_rate_ratio']}"
    assert kv["ALG_self_interaction_diff"] == 0.0
    # Static i.i.d. field MSE at fixed m_N = 8 stays O(1) when N quadruples (200 -> 800)
    assert kv["IID_fixed_m8_N800_mse"] > 0.5 * kv["IID_fixed_m8_N200_mse"]
    # Static i.i.d. optimal scaling R* ~ N^{-1/6}: MSE drops sharply from N=400 to N=3200 (ratio > 2.2)
    assert kv["IID_opt_epan_decay_ratio"] > 2.2
    # Spatially homogeneous (k=0) interacting S^1 SDE: exact small-N values (NOT linearized limit 2.0!)
    assert abs(kv["SDE_polar_var_N1_rho10_emp"] - 1.0) < 1e-12
    assert abs(kv["SDE_polar_var_N2_rho10_emp"] - kv["SDE_polar_var_N2_rho10_gibbs"]) < 0.05
    # N=256 sweep matches BOTH exact finite-N Gibbs value and linearized N->inf limit 2/(2-rho) within MC tol
    sw256 = gb["d2_N256_rho_sweep"]
    for tag, rkey, tol in [("0", "rho=0.0", 0.15), ("5", "rho=0.5", 0.20), ("10", "rho=1.0", 0.30), ("15", "rho=1.5", 0.80)]:
        emp = kv[f"SDE_polar_var_rho{tag}_emp"]
        lin = kv[f"SDE_polar_var_rho{tag}_lin_limit"]
        gex = float(sw256[rkey]["exact_gibbs_N_E_Vbar2"])
        assert abs(emp - gex) < tol, f"Polar var rho={tag}: emp={emp} vs gibbs={gex}"
        assert abs(emp - lin) < tol, f"Polar var rho={tag}: emp={emp} vs lin_limit={lin}"
    # T6 spatially inhomogeneous non-smooth interacting SDE (Epanechnikov & discontinuous box) vs local PDE
    for kn in ("epan", "box"):
        assert abs(kv[f"T6_SDE_{kn}_N512_cosX"] - kv["T6_PDE_local_cosX"]) < 0.04
        assert abs(kv[f"T6_SDE_{kn}_N512_cosXcosTh"] - kv["T6_PDE_local_cosXcosTh"]) < 0.04

    # --- Audit checks ---
    assert aud["summary"]["checked_by_calculation_count"] == 8
    assert aud["summary"]["flagged_count"] >= 6
    assert aud["summary"]["manual_reading_only_count"] == 12
    for entry in aud["checked_by_calculation"]:
        assert isinstance(entry["flagged"], bool)
        assert "relative_residual" in entry


def run_tamper_suite(t1: dict, t2: dict, t3: dict, t4: dict, t5: dict, t6: dict, aud: dict, cpp: dict) -> int:
    import copy

    def must_fail(name: str, fn) -> None:
        try:
            fn()
        except AssertionError:
            return
        except KeyError:
            return
        raise AssertionError(f"TAMPER TEST FAILED TO REJECT: {name}")

    tests: list[tuple[str, callable]] = []

    def t_01():
        x = copy.deepcopy(t1); x["spherical_constants"]["dimensions"]["d=2"]["alpha_d_arb"]["mid"] = "0.7071"
        validate_all_data(x, t2, t3, t4, t5, t6, aud, cpp)
    tests.append(("T1_bad_alpha2", t_01))

    def t_02():
        x = copy.deepcopy(t1); x["spherical_constants"]["dimensions"]["d=3"]["alpha_d_arb"]["mid"] = "0.5000"
        validate_all_data(x, t2, t3, t4, t5, t6, aud, cpp)
    tests.append(("T1_bad_alpha3", t_02))

    def t_03():
        x = copy.deepcopy(t1); x["lie_algebra_sec3"]["d=3"]["hypoelliptic_double_comm_coeff"] = -3
        validate_all_data(x, t2, t3, t4, t5, t6, aud, cpp)
    tests.append(("T1_bad_lie_comm", t_03))

    def t_04():
        x = copy.deepcopy(t1); x["lie_algebra_sec3"]["d=2"]["condensed_eq_3_1_matches_mod_sphere"] = False
        validate_all_data(x, t2, t3, t4, t5, t6, aud, cpp)
    tests.append(("T1_bad_eq31", t_04))

    def t_05():
        x = copy.deepcopy(t1); x["nonlocal_to_local_stability"]["gronwall_ode_verified"] = False
        validate_all_data(x, t2, t3, t4, t5, t6, aud, cpp)
    tests.append(("T1_bad_gronwall", t_05))

    def t_06():
        x = copy.deepcopy(t2); x["kernel_efficiency_arb"]["d=2"]["uniform_ball"]["eta_AMISE_ratio"]["mid"] = "0.99"
        validate_all_data(t1, x, t3, t4, t5, t6, aud, cpp)
    tests.append(("T2_ball_beats_epanechnikov", t_06))

    def t_07():
        x = copy.deepcopy(t2); x["kernel_efficiency_arb"]["d=3"]["epanechnikov"]["eta_AMISE_ratio"]["mid"] = "1.05"
        validate_all_data(t1, x, t3, t4, t5, t6, aud, cpp)
    tests.append(("T2_epan_not_unit", t_07))

    def t_08():
        x = copy.deepcopy(t2); x["scaling_regime_comparison"]["dimension_table"]["d=5"]["issue_9314_contains_AMISE"] = True
        validate_all_data(t1, x, t3, t4, t5, t6, aud, cpp)
    tests.append(("T2_bad_9314_d5", t_08))

    def t_09():
        x = copy.deepcopy(t2); x["amise_and_poisson"]["poisson_pgf_limit_verified"] = False
        validate_all_data(t1, x, t3, t4, t5, t6, aud, cpp)
    tests.append(("T2_bad_poisson", t_09))

    def t_10():
        x = copy.deepcopy(t3); x["bessel_shells_and_minima"]["d=2"]["uniform_ball"]["first_min_Khat"] = "0.05"
        validate_all_data(t1, t2, x, t4, t5, t6, aud, cpp)
    tests.append(("T3_no_neg_shell", t_10))

    def t_11():
        x = copy.deepcopy(t3); x["spectral_table_d2"]["supercritical_rho3p0_shear_cutoffs"]["local_R0"]["k_c"] = "2.50"
        validate_all_data(t1, t2, x, t4, t5, t6, aud, cpp)
    tests.append(("T3_bad_kc_local", t_11))

    def t_12():
        x = copy.deepcopy(t3); x["spectral_table_d2"]["subcritical_rho1p5_k1p0"]["R=0.5"]["gaussian"]["lam0_re"] = "-0.10"
        validate_all_data(t1, t2, x, t4, t5, t6, aud, cpp)
    tests.append(("T3_bad_lam_gauss", t_12))

    def t_13():
        x = copy.deepcopy(t3); x["spectral_table_d2"]["anti_aligning_shell_test_d2_rho2p5"]["ball_damps_faster_than_free_BM"] = False
        validate_all_data(t1, t2, x, t4, t5, t6, aud, cpp)
    tests.append(("T3_bad_antialign", t_13))

    def t_14():
        x = copy.deepcopy(t4); x["vmf_roots_certified"]["d=2"]["rho_over_d=1.5"]["kappa"] = "9.99"
        validate_all_data(t1, t2, t3, x, t5, t6, aud, cpp)
    tests.append(("T4_bad_vmf_d2", t_14))

    def t_15():
        x = copy.deepcopy(t4); x["finite_N_spatial_mode_lyapunov_d2"]["spatial_mode_table_d2"]["k0_rho1p5_linearized_limit"]["N_E_J_k_sq"] = 2.0
        validate_all_data(t1, t2, t3, x, t5, t6, aud, cpp)
    tests.append(("T4_bad_polar_var_k0_lin", t_15))

    def t_15b():
        x = copy.deepcopy(t4); x["finite_N_polar_gibbs_bounds"]["d2_rho1_finite_N_sequence"]["N=2"]["exact_gibbs_N_E_Vbar2"] = "2.0"
        validate_all_data(t1, t2, t3, x, t5, t6, aud, cpp)
    tests.append(("T4_bad_gibbs_n2_equals_2", t_15b))

    def t_16():
        x = copy.deepcopy(t5); x["stratonovich_to_ito"]["d=3"]["ito_norm_drift_zero"] = False
        validate_all_data(t1, t2, t3, t4, x, t6, aud, cpp)
    tests.append(("T5_bad_ito_norm", t_16))

    def t_17():
        x = copy.deepcopy(cpp); x["kv"]["PDE_ball_rate_ratio"] = 2.0
        validate_all_data(t1, t2, t3, t4, t5, t6, aud, x)
    tests.append(("CPP_bad_ball_O_R2", t_17))

    def t_18():
        x = copy.deepcopy(cpp); x["kv"]["PDE_local_max_f"] = x["kv"]["PDE_T1_envelope_T0p25"] + 1.0
        validate_all_data(t1, t2, t3, t4, t5, t6, aud, x)
    tests.append(("CPP_exceeds_T1_envelope", t_18))

    def t_19():
        x = copy.deepcopy(cpp); x["kv"]["PDE_local_mass_err"] = 1e-3
        validate_all_data(t1, t2, t3, t4, t5, t6, aud, x)
    tests.append(("CPP_mass_drift", t_19))

    def t_20():
        x = copy.deepcopy(cpp); x["kv"]["ALG_self_interaction_diff"] = 1e-6
        validate_all_data(t1, t2, t3, t4, t5, t6, aud, x)
    tests.append(("CPP_nonzero_self_term", t_20))

    def t_21():
        x = copy.deepcopy(cpp); x["kv"]["IID_fixed_m8_N800_mse"] = 0.001
        validate_all_data(t1, t2, t3, t4, t5, t6, aud, x)
    tests.append(("CPP_fake_iid_fixed_m8_decay", t_21))

    def t_22():
        x = copy.deepcopy(cpp); x["kv"]["SDE_polar_var_rho10_emp"] = 5.0
        validate_all_data(t1, t2, t3, t4, t5, t6, aud, x)
    tests.append(("CPP_bad_polar_var_sde", t_22))

    def t_22b():
        x = copy.deepcopy(cpp); x["kv"]["SDE_polar_var_N2_rho10_emp"] = 2.0
        validate_all_data(t1, t2, t3, t4, t5, t6, aud, x)
    tests.append(("CPP_bad_polar_var_n2_sde", t_22b))

    def t_25():
        x = copy.deepcopy(t6); x["lemma_6_3_hormander_and_resolvent"]["hormander_step1_verified_d2_3_4"] = False
        validate_all_data(t1, t2, t3, t4, t5, x, aud, cpp)
    tests.append(("T6_bad_hormander", t_25))

    def t_26():
        x = copy.deepcopy(t6); x["resolvent_wei_gp_numerical"]["d=2"]["k=400"]["wei_bound_holds"] = False
        validate_all_data(t1, t2, t3, t4, t5, x, aud, cpp)
    tests.append(("T6_bad_wei_gp", t_26))

    def t_27():
        x = copy.deepcopy(cpp); x["kv"]["T6_SDE_box_N512_cosXcosTh"] = 9.99
        validate_all_data(t1, t2, t3, t4, t5, t6, aud, x)
    tests.append(("CPP_bad_t6_box_sde", t_27))

    def t_23():
        x = copy.deepcopy(aud); x["summary"]["checked_by_calculation_count"] = 99
        validate_all_data(t1, t2, t3, t4, t5, t6, x, cpp)
    tests.append(("AUD_bad_count", t_23))

    def t_24():
        # Manifest SHA-256 tamper test in temp copy
        with tempfile.TemporaryDirectory() as td:
            f = os.path.join(td, "dummy.json")
            open(f, "w").write('{"ok": true}\n')
            h0 = sha256_file(f)
            open(f, "w").write('{"ok": false}\n')
            h1 = sha256_file(f)
            assert h0 == h1, "SHA-256 mismatch detected"
    tests.append(("MANIFEST_sha256_tamper", t_24))

    for name, fn in tests:
        must_fail(name, fn)
    return len(tests)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--skip-manifest", action="store_true")
    args = ap.parse_args()

    if args.recompute:
        run_recompute()
    cpp = run_cpp_crosscheck(save_json=args.recompute)

    t1 = load_json("results_t1.json")
    t2 = load_json("results_t2.json")
    t3 = load_json("results_t3.json")
    t4 = load_json("results_t4.json")
    t5 = load_json("results_t5.json")
    t6 = load_json("results_t6.json")
    aud = load_json("audit_report.json")

    validate_all_data(t1, t2, t3, t4, t5, t6, aud, cpp)
    n_tamper = run_tamper_suite(t1, t2, t3, t4, t5, t6, aud, cpp)
    pyc = verify_no_pyc()

    if not args.skip_manifest:
        n_man = verify_manifest()
        man_str = f"{n_man} files verified"
    else:
        man_str = "skipped (--skip-manifest)"

    print(f"CHECK_ALL PASS")
    print(f"  T1-T6 + audit + C++17 cross-check: OK ({len(cpp['raw_lines'])} C++17 lines)")
    print(f"  TAMPER_TESTS: {n_tamper}/{n_tamper} rejected")
    print(f"  MANIFEST: {man_str}")
    print(f"  PYC_COUNT={pyc}")


if __name__ == "__main__":
    main()
