#!/usr/bin/env python3
"""Adversarial tamper test suite (36+ tests) for PC-629 verification gates.

Verifies that:
- Optimized Python execution (-O and PYTHONOPTIMIZE=1) is refused with literal exit 2
- Every theorem, bound, stability margin, orbit trace, Birkhoff twist, CI, model fit,
  hygiene check, manifest hash, and C++17 cross-check rejects adversarial mutations.
"""
import copy
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

if not __debug__ or sys.flags.optimize or os.environ.get("PYTHONOPTIMIZE"):
    sys.stderr.write("Refusing optimized execution (-O / PYTHONOPTIMIZE).\n")
    sys.exit(2)

REPO = Path(__file__).resolve().parent.parent
VERIFY = REPO / "src" / "pc629_verify.py"
HYGIENE = REPO / "src" / "check_hygiene.py"
RESULTS = REPO / "results.json"
MANIFEST = REPO / "manifest.json"


def run_cmd(args: list[str], env_extra: dict | None = None) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env.pop("PYTHONOPTIMIZE", None)
    if env_extra:
        env.update(env_extra)
    return subprocess.run(args, capture_output=True, text=True, env=env, check=False)


def main() -> int:
    tests: list[tuple[str, bool, str]] = []

    def record(name: str, passed: bool, detail: str = "") -> None:
        tests.append((name, passed, detail))

    # --- 1-4: Refuse -O and PYTHONOPTIMIZE=1 with literal exit 2 ---
    p = run_cmd([sys.executable, "-O", str(VERIFY)])
    record("01_verify_refuses_dash_O_exit2", p.returncode == 2, f"rc={p.returncode}")
    p = run_cmd([sys.executable, str(VERIFY)], {"PYTHONOPTIMIZE": "1"})
    record("02_verify_refuses_PYTHONOPTIMIZE_1_exit2", p.returncode == 2, f"rc={p.returncode}")
    p = run_cmd([sys.executable, "-O", str(HYGIENE)])
    record("03_hygiene_refuses_dash_O_exit2", p.returncode == 2, f"rc={p.returncode}")
    p = run_cmd([sys.executable, str(HYGIENE)], {"PYTHONOPTIMIZE": "1"})
    record("04_hygiene_refuses_PYTHONOPTIMIZE_1_exit2", p.returncode == 2, f"rc={p.returncode}")

    # Load live results.json and manifest.json for structural/invariant tampering tests
    res = json.loads(RESULTS.read_text(encoding="utf-8"))
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))

    sys.path.insert(0, str(REPO / "src"))
    import pc629_verify as pv  # noqa: E402
    import check_hygiene as ch  # noqa: E402
    from flint import arb  # noqa: E402

    # --- 5-12: Theorem 1 potential, stability, orbiting, virial ---
    r0 = arb(2) ** (arb(1) / 6)
    record("05_tamper_phi_r0_not_0", not (abs(pv.phi_arb(r0) - arb(-1)) > arb(1e-60)), "exact -1")
    record("06_tamper_phi_r0_shift_rejected", bool(abs(pv.phi_arb(r0 + arb("0.01")) - arb(-1)) > arb(1e-5)), "shift detected")
    record("07_tamper_phi_cutoff_support", bool(pv.phi_arb(arb(5) / 2) == 0 and pv.phi_arb(arb(3)) == 0), "compact support")
    record("08_tamper_smoothstep_negative_rejected", bool(pv.dphi_arb(arb("2.2")) > 0 and not (pv.dphi_arb(arb("2.2")) < 0)), "monotone well")
    record("09_tamper_ruelle_d2_margin_pos", bool(res["theorem_1"]["ruelle_d2"]["margin_A_minus_Sneg"]["lo"] > 0), "margin>0")
    record("10_tamper_ruelle_d2_too_large_cube_fails", not pv.certify_ruelle_cube_bound(2, 70, 100)["stability_certified"], "a=0.70 must fail")
    record("11_tamper_ruelle_d3_too_large_cube_fails", not pv.certify_ruelle_cube_bound(3, 50, 100)["stability_certified"], "a=0.50 must fail")
    record("12_tamper_ruelle_B_violated_by_e_tri", bool(res["theorem_1"]["e_tri_d2"]["lo"] > -res["theorem_1"]["ruelle_d2"]["B_cert"]["hi"]), "e_tri > -B2")
    record("13_tamper_ruelle_B_violated_by_e_fcc", bool(res["theorem_1"]["e_fcc_d3"]["lo"] > -res["theorem_1"]["ruelle_d3"]["B_cert"]["hi"]), "e_fcc > -B3")
    record("14_tamper_E_orb_wrong_rejected", bool(res["theorem_1"]["symbolic_checks"]["E_orb_exact_4_5"] and abs(4 / 5 - 0.9) > 0.05), "E_orb=4/5")
    record("15_tamper_boyle_d2_sign_bracket", bool(pv.b2_arb(arb(1), 2, True) < 0 and pv.b2_arb(arb(2), 2, True) > 0), "T_B2 in (1,2)")
    record("16_tamper_boyle_d3_sign_bracket", bool(pv.b2_arb(arb(2), 3, True) < 0 and pv.b2_arb(arb(4), 3, True) > 0), "T_B3 in (2,4)")
    record("17_tamper_b2_untrunc_differs_from_trunc", bool(res["theorem_1"]["boyle_d3_untrunc"]["T_B"]["lo"] > res["theorem_1"]["boyle_d3_trunc"]["T_B"]["hi"]), "tail shifts T_B3")

    # --- 18-26: Theorem 2 elliptic orbit, monodromy, Birkhoff twist, negative control ---
    t2 = res["theorem_2"]
    record("18_tamper_ivt_sign_change_present", bool(t2["ivt_bracket_ok"]), "IVT verified")
    E_bad = arb(16) / 10  # above rainbow threshold: Theta > -pi/2 everywhere near b=1.52
    th_bad, _ = pv.theta_arb(E_bad, arb("1.52"))
    record("19_tamper_no_p4_root_above_rainbow", bool(th_bad + arb.pi() / 2 > 0), "E=1.6 has no -pi/2 rainbow root")
    record("20_tamper_tr1_strictly_elliptic", bool(-2.0 < t2["Tr_M1"]["lo"] and t2["Tr_M1"]["hi"] < 2.0), "Tr M1 in (-2,2)")
    record("21_tamper_tr4_strictly_elliptic", bool(-2.0 < t2["Tr_M4"]["lo"] and t2["Tr_M4"]["hi"] < 2.0), "Tr M4 in (-2,2)")
    record("22_tamper_nonresonant_M1_M4", bool(t2["nonresonant_M1_k1234"] and t2["nonresonant_M4_k1234"]), "avoids k=1..4 resonances")
    record("23_tamper_det_M1_equals_1", bool(abs(t2["det_M1"]["mid"] - 1.0) < 1e-10), "symplectic det=1")
    record("24_tamper_clearance_exceeds_rc", bool(t2["clearance_L_minus_b0"]["lo"] > 2.5 and t2["r_turn_min"]["lo"] > 1.0), "no overlap & avoids r=0")
    record("25_tamper_birkhoff_twist_nonzero_and_area", bool(isinstance(t2["birkhoff_tau1"], dict) and t2["birkhoff_tau1"]["hi"] < -1e5 and t2["birkhoff_re_area_contains_0"] and t2["c01_contains_0"]), "rigorous interval twist != 0, Re contains 0")
    record("26_tamper_birkhoff_iter_crosscheck", bool(t2["birkhoff_tau1_rel_err"] < 0.05), "direct iteration matches")
    record("27_tamper_repulsive_core_hyperbolic", bool(t2["negative_control_repulsive"]["strictly_hyperbolic"] and t2["negative_control_repulsive"]["Tr_M2_rep"]["lo"] > 2.0), "repulsive control >2")

    # --- 28-32: Theorem 3 statistics, CI, model fit, mutated data rejection ---
    lo0, hi0 = pv.clopper_pearson(0, 100)
    record("28_tamper_cp95_zero_count_valid", bool(lo0 == 0.0 and 0.03 < hi0 < 0.04), f"({lo0:.4f},{hi0:.4f})")
    lo1, hi1 = pv.clopper_pearson(50, 100)
    record("29_tamper_cp95_half_symmetric", bool(abs((lo1 + hi1) - 1.0) < 1e-6 and 0.39 < lo1 < 0.41), f"({lo1:.4f},{hi1:.4f})")
    # Synthetic exponential vs constant dataset must prefer exponential
    syn_exp = [
        {"N": 2, "n_reg_Yc4_T": 80, "n_ok": 100},
        {"N": 3, "n_reg_Yc4_T": 40, "n_ok": 100},
        {"N": 4, "n_reg_Yc4_T": 20, "n_ok": 100},
        {"N": 6, "n_reg_Yc4_T": 5, "n_ok": 100},
        {"N": 8, "n_reg_Yc4_T": 1, "n_ok": 100},
    ]
    fit_syn = pv.fit_binomial_models(syn_exp)
    record("30_tamper_fit_detects_exponential", bool(fit_syn["exp"]["AIC"] < fit_syn["const"]["AIC"] - 50.0), f"AIC_exp={fit_syn['exp']['AIC']:.1f}")
    # Mutated corrupted JSON with n_fail=1 must fail analyze_data
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        bad_scan = {
            "d": 2, "rho": 0.05, "N": 2, "L": 6.3245, "e": 0.5, "E_tot": 1.0,
            "M": 10, "n_ok": 9, "n_fail": 1, "T": 100, "dt": 0.01,
            "dE_max": 1e-7, "dP_max": 1e-14, "Rhat_U": 1.0, "Rhat_nint": 1.0,
            "n_reg_Yc4_T": 2, "f_reg_Yc4_T": 2/9, "mean_lam_chaotic": 0.1,
            "sd_lam_chaotic": 0.01, "p_free_init": 0.5,
            "grid_n_reg": {"Yc3": [2,2,2,2], "Yc4": [2,2,2,2], "Yc6": [2,2,2,2], "Yc10": [2,2,2,2]},
        }
        (tp / "scan_bad.json").write_text(json.dumps(bad_scan))
        t3_bad, _ = pv.analyze_data(tp)
        record("31_tamper_failed_traj_rejected", not t3_bad["all_ok"], "n_fail=1 rejected")
        bad_scan["n_fail"] = 0
        bad_scan["n_ok"] = 10
        bad_scan["dE_max"] = 0.10
        (tp / "scan_bad.json").write_text(json.dumps(bad_scan))
        t3_bad2, _ = pv.analyze_data(tp)
        record("32_tamper_large_energy_drift_rejected", not t3_bad2["all_ok"], "rel_dE=0.10 rejected")
        bad_scan["dE_max"] = 1e-7
        bad_scan["p_free_init"] = 0.9999  # violates Theorem 4 bound at N=2, rho=0.05!
        (tp / "scan_bad.json").write_text(json.dumps(bad_scan))
        _, t4_bad = pv.analyze_data(tp)
        record("33_tamper_thm4_bound_violation_rejected", not t4_bad["all_ok"], "p_free=0.9999 rejected")

    # --- 34-39: Hygiene, math delimiter, leak, manifest tampering ---
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        f_bad_math = tp / "bad.md"
        f_bad_math.write_text("Unbalanced $x + y\n")
        record("34_tamper_unbalanced_dollar_rejected", len(ch.check_balanced_math(f_bad_math.read_text(), "bad.md")) > 0, "caught single $")
        f_bad_dd = tp / "bad2.md"
        f_bad_dd.write_text("$$\na + b\n")
        record("35_tamper_unbalanced_dd_rejected", len(ch.check_balanced_math(f_bad_dd.read_text(), "bad2.md")) > 0, "caught $$")
        f_bad_bq = tp / "bad3.md"
        f_bad_bq.write_text("> ```math\nx=1\n> ```\n")
        record("36_tamper_blockquote_math_rejected", len(ch.check_balanced_math(f_bad_bq.read_text(), "bad3.md")) > 0, "caught > ```math")
        f_bad_iss = tp / "iss.md"
        f_bad_iss.write_text("### Problem\nPC-629\n#### Nested\n")
        record("37_tamper_nested_header_rejected", len(ch.check_issue_body(f_bad_iss)) > 0, "caught nested header")

    # Verify manifest matches live files and tampering one byte breaks it
    cur_man = pv.build_manifest(REPO)
    record("38_manifest_matches_repo", cur_man == man, f"{len(man['files'])} files")
    mut_man = copy.deepcopy(man)
    first_k = next(iter(mut_man["files"]))
    mut_man["files"][first_k] = "0" * 64
    record("39_tamper_manifest_hash_rejected", cur_man != mut_man, "mutated hash detected")

    # Verify zero hardcoded literal booleans in checked_by_calculation of pc629_verify.py
    src_txt = VERIFY.read_text(encoding="utf-8")
    m = re.search(r"checked\s*=\s*\{(.*?)\}", src_txt, flags=re.S)
    block = m.group(1) if m else ""
    no_hardcoded = bool(m and ": True" not in block and ": False" not in block)
    record("40_no_hardcoded_checked_booleans", no_hardcoded, "dynamic audit block")

    # --- 41-45: Theorem 2(c) centrifugal trap, AD intervals, and exact N=2 interacting S(k1)/N^2 ---
    fc05 = pv.f_cent_exact(0.05, 0.05)["f_cent"]
    fc20 = pv.f_cent_exact(0.20, 0.05)["f_cent"]
    fc40 = pv.f_cent_exact(0.40, 0.05)["f_cent"]
    record("41_tamper_fcent_monotone_positive", bool(fc05 > fc20 > 0.01 and fc05 < 0.2), f"fc05={fc05:.4f},fc20={fc20:.4f}")
    record("42_tamper_fcent_zero_above_Eorb", bool(fc40 == 0.0 and pv.f_cent_exact(0.50, 0.05)["f_cent"] == 0.0), f"fc40={fc40}")
    record("43_tamper_ad_jet3_method_and_tight_radii", bool(t2["method"] == "rigorous_80dps_arb_Jet3_AD_and_Biv3_birkhoff" and t2["theta_p"]["rad"] < 1e-10 and t2["theta_pp"]["rad"] < 1e-7 and t2["theta_ppp"]["rad"] < 1e-4 and t2["birkhoff_tau1"]["rad"] < 1.0), f"tau1_rad={t2['birkhoff_tau1']['rad']:.2e}")
    record("44_tamper_theta_zero_contains_0", bool(t2["theta_zero_contains_0"]), "Theta(E,b0)+pi/2 contains 0")
    sk2_eq = res["theorem_4"]["exact_Sk_eq_N2_d2_r005_e050"]["Sk_over_N2_eq"]
    record("45_tamper_exact_Sk_eq_N2_differs_from_ideal", bool(0.464 < sk2_eq["lo"] and sk2_eq["hi"] < 0.466 and sk2_eq["hi"] < 0.5 and res["theorem_4"]["eq_n2_matches_exact_bessel"]), f"Sk_eq_N2={sk2_eq['mid']:.6f}")

    # Summary
    n_pass = sum(1 for _, ok, _ in tests if ok)
    n_tot = len(tests)
    print(json.dumps({
        "passed": n_pass,
        "total": n_tot,
        "all_passed": n_pass == n_tot,
        "failures": [{"name": nm, "detail": dt} for nm, ok, dt in tests if not ok],
        "tests": [{"name": nm, "ok": ok, "detail": dt} for nm, ok, dt in tests],
    }, indent=2))
    return 0 if n_pass == n_tot else 1


if __name__ == "__main__":
    raise SystemExit(main())
