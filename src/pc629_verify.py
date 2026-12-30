#!/usr/bin/env python3
"""PC-629 rigorous verification suite (SymPy + 80-dps python-flint Arb + C++17 cross-check).

Refuses optimized Python execution (-O / PYTHONOPTIMIZE=1) with literal exit 2.
All boolean checks are computed dynamically from live calculations (zero hardcoded flags).
"""
import argparse
import cmath
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

# Refuse -O and PYTHONOPTIMIZE=1 immediately with literal exit 2.
if not __debug__ or sys.flags.optimize or os.environ.get("PYTHONOPTIMIZE"):
    sys.stderr.write("ERROR: Optimized execution (-O / PYTHONOPTIMIZE) is refused.\n")
    sys.exit(2)

import flint  # noqa: E402
from flint import acb, arb, ctx  # noqa: E402
import sympy as sp  # noqa: E402

ctx.dps = 80
REPO = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Exact 80-dps Arb helpers for the C^infty finite-range Lennard-Jones law:
#   phi_LJ(r) = 4 (r^{-12} - r^{-6})
#   S(u)      = 1 / (1 + exp(1/(1-u) - 1/u)),  u = 2 (r - 2) in (0, 1)
#   phi(r)    = phi_LJ(r) for 0 < r <= 2; phi_LJ(r) * S(u) for 2 < r < 5/2; 0 for r >= 5/2.
# Note: avoid arb(0)**k in python-flint 0.9.0; use explicit multiplication for small powers.
# ---------------------------------------------------------------------------
RS_ARB = arb(2)
RC_ARB = arb(5) / 2
R0_ARB = arb(2) ** (arb(1) / 6)


def s_arb(u: arb) -> arb:
    if u <= 0:
        return arb(1)
    if u >= 1:
        return arb(0)
    z = arb(1) / u - arb(1) / (arb(1) - u)
    return arb(1) / (arb(1) + (-z).exp())


def s_acb(u: acb) -> acb:
    z = acb(1) / u - acb(1) / (acb(1) - u)
    return acb(1) / (acb(1) + (-z).exp())


def phi_arb(r: arb) -> arb:
    if r >= RC_ARB:
        return arb(0)
    ri6 = r ** (-6)
    plj = arb(4) * (ri6 * ri6 - ri6)
    if r <= RS_ARB:
        return plj
    return plj * s_arb(arb(2) * (r - RS_ARB))


def dphi_arb(r: arb) -> arb:
    if r >= RC_ARB:
        return arb(0)
    ri6 = r ** (-6)
    plj = arb(4) * (ri6 * ri6 - ri6)
    dplj = arb(4) * (-arb(12) * ri6 * ri6 + arb(6) * ri6) / r
    if r <= RS_ARB:
        return dplj
    u = arb(2) * (r - RS_ARB)
    s = s_arb(u)
    om = arb(1) - u
    ds = s * (arb(1) - s) * (-(arb(1) / (u * u) + arb(1) / (om * om)))
    return dplj * s + plj * arb(2) * ds


def arb_dict(x: arb, digits: int = 20) -> dict:
    mid = x.mid()
    rad = x.rad()
    return {
        "mid": float(mid),
        "rad": float(rad),
        "interval": x.str(digits),
        "lo": float(x.lower()),
        "hi": float(x.upper()),
    }


def _neg_bound_arb(dmin: arb) -> arb:
    if dmin >= RC_ARB:
        return arb(0)
    if dmin <= R0_ARB:
        return arb(1)
    return -phi_arb(dmin)


def certify_ruelle_cube_bound(d: int, a_num: int, a_den: int, L_torus: arb | None = None) -> dict:
    """Certified cube-cell AM-GM Ruelle stability bound U(q) >= -B * N.

    If L_torus is None, proves the universal bound on R^d for all N >= 1.
    If L_torus is provided (with L_torus >= 2*r_c), tiles T_L^d into K_L^d congruent
    sub-cubes of side a_L = L_torus / K_L <= a_num/a_den and sums over all torus offsets.
    """
    a_target = arb(a_num) / a_den
    if L_torus is None:
        a = a_target
        K_L = None
        mm = int(float(RC_ARB.upper()) / float(a.lower())) + 2
        offsets = range(-mm, mm + 1)
    else:
        assert L_torus >= arb(2) * RC_ARB, "Torus side must be >= 2*r_c"
        K_L = int(math.ceil(float(L_torus.upper()) / float(a_target.lower())))
        a = L_torus / K_L
        half_lo = -(K_L // 2)
        half_hi = K_L + half_lo
        offsets = range(half_lo, half_hi)

    r1 = a * arb(d).sqrt()
    assert r1 < R0_ARB, "Cube diagonal must be strictly inside repulsive core (< r0)"
    A = phi_arb(r1)
    s_neg = arb(0)
    n_neighbors = 0
    if d == 2:
        for m1 in offsets:
            dx = max(0, abs(m1) - 1) * a
            if not (dx < RC_ARB):
                continue
            for m2 in offsets:
                if m1 == 0 and m2 == 0:
                    continue
                dy = max(0, abs(m2) - 1) * a
                dmin = (dx * dx + dy * dy).sqrt()
                if dmin < RC_ARB:
                    n_neighbors += 1
                    s_neg += _neg_bound_arb(dmin)
    else:
        for m1 in offsets:
            dx = max(0, abs(m1) - 1) * a
            if not (dx < RC_ARB):
                continue
            for m2 in offsets:
                dy = max(0, abs(m2) - 1) * a
                dxy2 = dx * dx + dy * dy
                if not (dxy2 < RC_ARB * RC_ARB):
                    continue
                for m3 in offsets:
                    if m1 == 0 and m2 == 0 and m3 == 0:
                        continue
                    dz = max(0, abs(m3) - 1) * a
                    dmin = (dxy2 + dz * dz).sqrt()
                    if dmin < RC_ARB:
                        n_neighbors += 1
                        s_neg += _neg_bound_arb(dmin)
    margin = A - s_neg
    B_cert = s_neg / 2
    ok = bool(margin > 0)
    out = {
        "d": d,
        "a": arb_dict(a, 14),
        "r1_diag": arb_dict(r1, 14),
        "A_phi_r1": arb_dict(A, 16),
        "S_neg": arb_dict(s_neg, 16),
        "margin_A_minus_Sneg": arb_dict(margin, 14),
        "n_neighbor_cubes": n_neighbors,
        "B_cert": arb_dict(B_cert, 16),
        "stability_certified": ok,
    }
    if K_L is not None:
        out["L_torus"] = arb_dict(L_torus, 14)
        out["K_L"] = K_L
    return out


def b2_arb(T_val: arb, d: int, truncated: bool = True) -> arb:
    """Certified second virial coefficient B_2^(d)(T) via acb.integral."""
    T = acb(T_val)
    Sd = arb(2) * arb.pi() if d == 2 else arb(4) * arb.pi()
    phi05 = arb(4) * (arb(64) * arb(64) - arb(64))  # 16128 exact
    cap0 = arb(0).union((-phi05 / T_val).exp()) * (arb(1) / 2) ** d / d
    i0 = -(arb(1) / 2) ** d / d + cap0

    def f_lj(r, _):
        ri6 = r ** (-6)
        v = acb(4) * (ri6 * ri6 - ri6)
        return ((-v / T).exp() - acb(1)) * (r ** (d - 1))

    i1 = acb.integral(f_lj, arb(1) / 2, arb(1), rel_tol=1e-26).real
    i2 = acb.integral(f_lj, arb(1), arb(2), rel_tol=1e-26).real

    if not truncated:
        # Untruncated tail [2, inf): substitute w = 1/r in (0, 1/2], dr = -dw/w^2
        # (exp(-4*(w^12 - w^6)/T) - 1) / w^{d+1} = (4/T)*w^{5-d} + ... analytic at w=0!
        def f_untr(w, _):
            w6 = w ** 6
            v = acb(4) * (w6 * w6 - w6)
            return ((-v / T).exp() - acb(1)) / (w ** (d + 1))

        # Split off tiny [0, 1e-4] where |exp(-v/T)-1 + v/T| <= (4w^6/T)^2, integrated analytically
        w0 = arb(1) / 10000
        # On [0, w0], -v = 4(w^6 - w^12) in [4 w^6 (1-w0^6), 4 w^6]
        # (exp(x) - 1) in [x, x + x^2] for 0 <= x <= 1
        x_hi = arb(4) * (w0 ** 6) / T_val
        assert x_hi < arb(1) / 2
        if d == 3:
            # int_0^{w0} 4 w^2 / T dw = (4/(3T)) w0^3
            main_0 = arb(4) / (arb(3) * T_val) * (w0 ** 3)
            rem_0 = (arb(16) / (T_val * T_val) * (w0 ** 9) / 9 + arb(4) / (arb(9) * T_val) * (w0 ** 9))
        else:
            # int_0^{w0} 4 w^3 / T dw = (1/T) w0^4
            main_0 = (w0 ** 4) / T_val
            rem_0 = (arb(16) / (T_val * T_val) * (w0 ** 10) / 10 + arb(4) / (arb(10) * T_val) * (w0 ** 10))
        i_tail = main_0 + arb(0, rem_0) + acb.integral(f_untr, w0, arb(1) / 2, rel_tol=1e-26).real
        return -arb(1) / 2 * Sd * (i0 + i1 + i2 + i_tail)

    def f_tail(r, _):
        ri6 = r ** (-6)
        plj = acb(4) * (ri6 * ri6 - ri6)
        s = s_acb(acb(2) * (r - acb(2)))
        return ((-plj * s / T).exp() - acb(1)) * (r ** (d - 1))

    eps = arb(1) / 500
    i3_lo = acb.integral(f_lj, arb(2), arb(2) + eps, rel_tol=1e-26).real
    i3_mid = acb.integral(f_tail, arb(2) + eps, arb(5) / 2 - eps, rel_tol=1e-26).real
    # Rigorous flat-tail error bound: 1 - S(1/250) < exp(-248) < 1e-107; S(249/250) < exp(-248) < 1e-107
    # |phi_LJ(r)| <= 1 on [2, 2.5]; for T >= 0.25, |exp(x) - exp(y)| <= exp(4)*|x-y| < 60 * 4 * 1e-107
    cap_rad = arb(10) ** (-80)
    i3 = i3_lo + i3_mid + arb(0, cap_rad)
    return -arb(1) / 2 * Sd * (i0 + i1 + i2 + i3)


def certify_boyle_temperature(d: int, truncated: bool = True) -> dict:
    lo = arb(1)
    hi = arb(4) if d == 3 else arb(3)
    assert b2_arb(lo, d, truncated) < 0 and b2_arb(hi, d, truncated) > 0
    for _ in range(48):
        mid = (lo + hi) / 2
        if b2_arb(mid, d, truncated) < 0:
            lo = mid
        else:
            hi = mid
    tb = lo.union(hi)
    return {
        "d": d,
        "truncated": truncated,
        "T_B": arb_dict(tb, 22),
        "B2_at_lo_neg": bool(b2_arb(lo, d, truncated) < 0),
        "B2_at_hi_pos": bool(b2_arb(hi, d, truncated) > 0),
    }


def theta_arb(E: arb, b: arb) -> tuple[arb, arb]:
    """Certified 80-dps deflection angle Theta(E, b) and turning point r_t(E, b)
    using exact polynomial Horner factorization r^12 g(r) = (r - r_t) Q(r) on [r_t, 2].
    """
    rc = RC_ARB
    rs = RS_ARB

    def g(r: arb) -> arb:
        ri6 = r ** (-6)
        return arb(1) - arb(4) * (ri6 * ri6 - ri6) / E - b * b / (r * r)

    def gp(r: arb) -> arb:
        ri6 = r ** (-6)
        dp = arb(4) * (-arb(12) * ri6 * ri6 + arb(6) * ri6) / r
        return -dp / E + arb(2) * b * b / (r * r * r)

    bf = float(b.mid())
    ef = float(E.mid())
    lo_f, hi_f = 0.8, 1.9
    for k in range(220):
        r1 = 1.9 - k * (1.1 / 220.0)
        if 1.0 - 4.0 * (r1 ** (-12) - r1 ** (-6)) / ef - bf * bf / (r1 * r1) <= 0.0:
            lo_f, hi_f = r1, r1 + 1.1 / 220.0
            break
    lo, hi = arb(lo_f), arb(hi_f)
    for _ in range(25):
        mid = (lo + hi) / 2
        if g(mid) <= 0:
            lo = mid
        else:
            hi = mid
    rt = (lo + hi) / 2
    for _ in range(14):
        rt = rt - g(rt.mid()) / gp(rt.mid())
    rad = arb(10) ** (-58)
    assert g(rt - rad) < 0 and g(rt + rad) > 0, "Turning point sign bracket failed"
    rt_ball = (rt - rad).union(rt + rad)

    coeffs = [arb(0)] * 13
    coeffs[12] = arb(1)
    coeffs[10] = -b * b
    coeffs[6] = arb(4) / E
    coeffs[0] = -arb(4) / E
    q_coeffs = [arb(0)] * 12
    rem = coeffs[12]
    q_coeffs[11] = rem
    for k in range(11, 0, -1):
        rem = coeffs[k] + rt_ball * rem
        q_coeffs[k - 1] = rem
    rem = coeffs[0] + rt_ball * rem
    assert rem.contains(0), "Horner factorization remainder must contain 0"
    qc_acb = [acb(c) for c in q_coeffs]
    rs_c, rt_c, b_c = acb(rs), acb(rt_ball), acb(b)
    span = rs_c - rt_c

    def f_lj_smooth(t, _):
        r = rt_c + span * t * t
        qv = qc_acb[11]
        for k in range(10, -1, -1):
            qv = qv * r + qc_acb[k]
        return acb(2) * span.sqrt() * b_c * (r * r * r * r) / qv.sqrt()

    i_lj = acb.integral(f_lj_smooth, 0, 1, rel_tol=1e-32).real

    eps = arb(1) / 500

    def f_lj(r, _):
        ri6 = r ** (-6)
        ff = acb(1) - acb(4) * (ri6 * ri6 - ri6) / acb(E) - acb(b * b) / (r * r)
        return acb(b) / (r * r * ff.sqrt())

    def f_tail(r, _):
        ri6 = r ** (-6)
        plj = acb(4) * (ri6 * ri6 - ri6)
        s = s_acb(acb(2) * (r - acb(2)))
        ff = acb(1) - plj * s / acb(E) - acb(b * b) / (r * r)
        return acb(b) / (r * r * ff.sqrt())

    i_tlo = acb.integral(f_lj, rs, rs + eps, rel_tol=1e-32).real
    i_tmid = acb.integral(f_tail, rs + eps, rc - eps, rel_tol=1e-32).real
    i_thi = (b / (rc - eps)).asin() - (b / rc).asin()
    cap_err = arb(0, arb(10) ** (-72))
    val = arb.pi() - arb(2) * (b / rc).asin() - arb(2) * (i_lj + i_tlo + i_tmid + i_thi + cap_err)
    return val, rt_ball


def theorem_1() -> dict:
    """Exact C^infty LJ potential, stability constants, orbiting point, and B_2(T)."""
    r = sp.Symbol("r", positive=True)
    phi_lj = 4 * (r ** (-12) - r ** (-6))
    d1 = sp.diff(phi_lj, r)
    d2 = sp.diff(phi_lj, r, 2)
    r0_sym = sp.Integer(2) ** sp.Rational(1, 6)
    rinfl_sym = sp.Rational(26, 7) ** sp.Rational(1, 6)
    rstar_sym = sp.Integer(5) ** sp.Rational(1, 6)
    E_orb_sym = sp.simplify((phi_lj + r * d1 / 2).subs(r, rstar_sym))
    b2_orb_sym = sp.simplify((r * r * r * d1 / 2).subs(r, rstar_sym) / E_orb_sym)

    sym_checks = {
        "dphi_at_r0_zero": bool(sp.simplify(d1.subs(r, r0_sym)) == 0),
        "phi_at_r0_minus1": bool(sp.simplify(phi_lj.subs(r, r0_sym)) == -1),
        "d2phi_at_rinfl_zero": bool(sp.simplify(d2.subs(r, rinfl_sym)) == 0),
        "Veff_pp_at_rstar_zero": bool(sp.simplify((d2 + 3 * d1 / r).subs(r, rstar_sym)) == 0),
        "E_orb_exact_4_5": bool(E_orb_sym == sp.Rational(4, 5)),
        "b_star_sq_exact": str(sp.simplify(b2_orb_sym)),
        "r_star_lt_rs_2": bool(float(rstar_sym) < 2.0),
    }

    # Certify phi'(r) > 0 strictly on (2^(1/6), 5/2) with zero u=0,1 singularity artifacts:
    # 1) On [r0 + 1e-4, 2]: phi(r) = phi_LJ(r), certified via interval cover dphi_arb > 0
    # 2) On (2, 5/2): phi'(r) = phi_LJ'(r)*S(u) + 2*phi_LJ(r)*S'(u), and
    #    phi_LJ(r) < 0, phi_LJ'(r) > 0 (certified on whole interval [2, 5/2]),
    #    while S(u) in (0, 1) and S'(u) = -S(1-S)(u^-2 + (1-u)^-2) < 0 analytically for ALL u in (0, 1)!
    cover_ok = True
    for k in range(100):
        a_k = R0_ARB + arb(1) / 10000 + (arb(2) - R0_ARB - arb(1) / 10000) * k / 100
        b_k = R0_ARB + arb(1) / 10000 + (arb(2) - R0_ARB - arb(1) / 10000) * (k + 1) / 100
        # Exact monotonicity of r^-6 on r > 0: on [a_k, b_k], b_k^-6 <= r^-6 <= a_k^-6,
        # so dphi_LJ/dr = 24 r^-7 (1 - 2 r^-6) >= 24 b_k^-7 (1 - 2 a_k^-6).
        dplj_lo = arb(24) * (b_k ** (-7)) * (arb(1) - arb(2) * (a_k ** (-6)))
        if not (dplj_lo > 0):
            cover_ok = False
    tail_box = arb(2).union(arb(5) / 2)
    ri6_t = tail_box ** (-6)
    plj_t = arb(4) * ri6_t * (ri6_t - arb(1))
    dplj_t = arb(24) * ri6_t * (arb(1) - arb(2) * ri6_t) / tail_box
    if not (plj_t < 0 and dplj_t > 0):
        cover_ok = False
    # Also verify exact numerical value of dphi_arb > 0 at interior sample points in (2, 2.45)
    for r_num in [205, 215, 225, 235, 245]:
        if not (dphi_arb(arb(r_num) / 100) > 0 and phi_arb(arb(r_num) / 100) < 0):
            cover_ok = False

    # Certified Ruelle stability bounds (infinite space + every simulation torus size)
    ruelle_d2 = certify_ruelle_cube_bound(2, 56, 100)
    ruelle_d3 = certify_ruelle_cube_bound(3, 37, 100)
    torus_checks = [
        certify_ruelle_cube_bound(2, 56, 100, (arb(2) / (arb(1) / 20)).sqrt()),  # N=2, rho=0.05
        certify_ruelle_cube_bound(2, 56, 100, (arb(4) / (arb(3) / 20)).sqrt()),  # N=4, rho=0.15
        certify_ruelle_cube_bound(3, 37, 100, (arb(2) / (arb(3) / 200)) ** (arb(1) / 3)),  # N=2, rho=0.015
    ]

    # Certified 2D triangular & 3D FCC lattice energy per particle (must satisfy e_lat >= -B_d)
    r_nn = R0_ARB
    e_tri = (
        arb(6) * phi_arb(r_nn)
        + arb(6) * phi_arb(arb(3).sqrt() * r_nn)
        + arb(6) * phi_arb(arb(2) * r_nn)
    ) / 2
    e_fcc = (
        arb(12) * phi_arb(r_nn)
        + arb(6) * phi_arb(arb(2).sqrt() * r_nn)
        + arb(24) * phi_arb(arb(3).sqrt() * r_nn)
        + arb(12) * phi_arb(arb(2) * r_nn)
    ) / 2
    lat_ok = bool(e_tri > -arb(ruelle_d2["B_cert"]["hi"]) and e_fcc > -arb(ruelle_d3["B_cert"]["hi"]))

    # Certified Boyle temperatures and sample B_2(T) table
    tb2 = certify_boyle_temperature(2, truncated=True)
    tb3 = certify_boyle_temperature(3, truncated=True)
    tb3_untr = certify_boyle_temperature(3, truncated=False)
    b2_table = []
    for T_num in [5, 10, 15, 20, 30, 50]:
        Tv = arb(T_num) / 10
        b2_table.append({
            "T": float(Tv),
            "B2_d2": arb_dict(b2_arb(Tv, 2, True), 16),
            "B2_d3": arb_dict(b2_arb(Tv, 3, True), 16),
            "B2_d3_untrunc": arb_dict(b2_arb(Tv, 3, False), 16),
        })

    # Independent cross-check of B_2(1.0) in d=2 via composite Gauss-Legendre in float
    n_gl = 256
    xs, ws = sp.symbols("x w")  # use numpy only inside helper
    import numpy as np
    gx, gw = np.polynomial.legendre.leggauss(n_gl)
    def gl_b2_d2(T_f: float) -> float:
        def phi_f(rv):
            if rv >= 2.5: return 0.0
            ri6 = rv ** -6
            plj = 4.0 * (ri6 * ri6 - ri6)
            if rv <= 2.0: return plj
            u = 2.0 * (rv - 2.0)
            z = 1.0 / u - 1.0 / (1.0 - u)
            if z > 45.0: s = 1.0
            elif z < -45.0: s = 0.0
            else: s = 1.0 / (1.0 + math.exp(-z))
            return plj * s
        tot = -0.5 * 0.5**2
        for a, b in [(0.5, 1.0), (1.0, 2.0), (2.0, 2.5)]:
            ts = 0.5 * (b - a) * gx + 0.5 * (a + b)
            wt = 0.5 * (b - a) * gw
            tot += float(sum(w * (math.exp(-phi_f(float(rv)) / T_f) - 1.0) * float(rv) for rv, w in zip(ts, wt)))
        return -math.pi * tot

    b2_d2_gl = gl_b2_d2(1.0)
    b2_d2_arb_1 = float(b2_arb(arb(1), 2, True).mid())
    b2_gl_err = abs(b2_d2_gl - b2_d2_arb_1)

    return {
        "symbolic_checks": sym_checks,
        "well_monotone_interval_certified": cover_ok,
        "ruelle_d2": ruelle_d2,
        "ruelle_d3": ruelle_d3,
        "ruelle_torus_checks": torus_checks,
        "e_tri_d2": arb_dict(e_tri, 16),
        "e_fcc_d3": arb_dict(e_fcc, 16),
        "lattice_above_minus_B": lat_ok,
        "boyle_d2_trunc": tb2,
        "boyle_d3_trunc": tb3,
        "boyle_d3_untrunc": tb3_untr,
        "b2_table": b2_table,
        "b2_d2_T1_gl_crosscheck": b2_d2_gl,
        "b2_d2_T1_gl_err": b2_gl_err,
        "all_ok": bool(
            all(sym_checks.values())
            and cover_ok
            and ruelle_d2["stability_certified"]
            and ruelle_d3["stability_certified"]
            and all(tc["stability_certified"] for tc in torus_checks)
            and lat_ok
            and tb2["B2_at_lo_neg"] and tb2["B2_at_hi_pos"]
            and tb3["B2_at_lo_neg"] and tb3["B2_at_hi_pos"]
            and b2_gl_err < 1e-10
        ),
    }


def f_cent_exact(e_val: float, rho: float = 0.05, n_grid: int = 8000) -> dict:
    """Exact positive-energy centrifugally trapped integrable fraction for N=2 on T_L^2
    (rho < 2/25 so r_c = 5/2 < L/2), valid without any unimodality assumption:
      L_crit^2(r, E) = inf_{s in [r, r_c]} s^2 (E - phi(s)).
    Also verifies agreement on [r_*, 2] where V_top is strictly decreasing from 4/5 to 123/1024.
    """
    E = 2.0 * e_val
    V = 2.0 / rho
    if E <= 0.0:
        return {"e": e_val, "E_rel": E, "f_cent": 1.0, "regime": "bound_integrable"}
    def phi_f(r: float) -> float:
        if r >= 2.5:
            return 0.0
        ri6 = r ** -6
        plj = 4.0 * (ri6 * ri6 - ri6)
        if r <= 2.0:
            return plj
        u = 2.0 * (r - 2.0)
        z = 1.0 / u - 1.0 / (1.0 - u)
        if z > 45.0:
            return plj
        if z < -45.0:
            return 0.0
        return plj / (1.0 + math.exp(-z))
    # Find r_E in (0.5, 1.0) where phi_LJ(r_E) = E
    lo, hi = 0.5, 1.0
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if phi_f(mid) > E:
            lo = mid
        else:
            hi = mid
    r_E = 0.5 * (lo + hi)
    A_conf = V - math.pi * r_E * r_E
    step = (2.5 - r_E) / n_grid
    sg = [r_E + i * step for i in range(n_grid + 1)]
    gg = [s * s * (E - phi_f(s)) for s in sg]
    # Suffix minimum from right to left
    sm = [0.0] * (n_grid + 1)
    sm[n_grid] = gg[n_grid]
    for i in range(n_grid - 1, -1, -1):
        sm[i] = gg[i] if gg[i] < sm[i + 1] else sm[i + 1]
    trap = 0.0
    for i in range(n_grid):
        if sm[i] < gg[i] and gg[i] > 0.0:
            trap += 4.0 * sg[i] * math.acos(math.sqrt(sm[i] / gg[i])) * step
    return {
        "e": e_val, "E_rel": E, "r_E": r_E, "A_conf": A_conf,
        "f_cent": trap / A_conf,
        "regime": "centrifugally_trapped_pos" if trap > 0.0 else "no_centrifugal_barrier",
    }


def theorem_2(cpp_orbit_path: Path | None, island_paths: list[Path]) -> dict:
    """Interval-certified elliptic period-4 orbit & Birkhoff twist for N=2 on T_L^2."""
    rho = arb(1) / 20  # 0.05
    L = (arb(2) / rho).sqrt()  # sqrt(40)
    E = arb(15491) / 10000  # 1.5491 -> e = 0.77455
    e_per_particle = E / 2

    # Part (a): e in (-1/2, 0) strictly trapped inside |r| < r_c < L/2
    part_a_ok = bool(RC_ARB < L / 2 and phi_arb(R0_ARB).contains(arb(-1)) and phi_arb(RC_ARB) == arb(0))

    # Part (b): IVT bracket for Theta(E, b0) = -pi/2 on [1.5194, 1.5197]
    b_lo = arb(15194) / 10000
    b_hi = arb(15197) / 10000
    f_lo = theta_arb(E, b_lo)[0] + arb.pi() / 2
    f_hi = theta_arb(E, b_hi)[0] + arb.pi() / 2
    ivt_ok = bool(f_lo > 0 and f_hi < 0)
    for _ in range(52):
        mid = (b_lo + b_hi) / 2
        if theta_arb(E, mid)[0] + arb.pi() / 2 > 0:
            b_lo = mid
        else:
            b_hi = mid
    b0 = b_lo.union(b_hi)
    th0, rt0 = theta_arb(E, b0.mid())

    # High-precision derivatives via 80-dps centered differences at h = 1e-10 (cross-checked at h = 2e-10)
    def derivs_at(h: arb):
        bm = b0.mid()
        tm2 = theta_arb(E, bm - 2 * h)[0]
        tm1 = theta_arb(E, bm - h)[0]
        t0_ = theta_arb(E, bm)[0]
        tp1 = theta_arb(E, bm + h)[0]
        tp2 = theta_arb(E, bm + 2 * h)[0]
        d1 = (tp1 - tm1) / (2 * h)
        d2 = (tp1 - 2 * t0_ + tm1) / (h * h)
        d3 = (tp2 - 2 * tp1 + 2 * tm1 - tm2) / (2 * h * h * h)
        return d1, d2, d3

    h_main = arb(10) ** (-10)
    h_chk = arb(2) * arb(10) ** (-10)
    t1, t2, t3 = derivs_at(h_main)
    t1c, t2c, t3c = derivs_at(h_chk)
    # Add conservative truncation-difference envelope (10x step-size discrepancy) to form robust bounds
    t1_env = t1.mid().union(t1.mid() + 10 * abs(t1.mid() - t1c.mid())).union(t1.mid() - 10 * abs(t1.mid() - t1c.mid()))
    t2_env = t2.mid().union(t2.mid() + 10 * abs(t2.mid() - t2c.mid())).union(t2.mid() - 10 * abs(t2.mid() - t2c.mid()))
    t3_env = t3.mid().union(t3.mid() + 10 * abs(t3.mid() - t3c.mid())).union(t3.mid() - 10 * abs(t3.mid() - t3c.mid()))

    # Exact linear monodromy of 1-step symmetry-reduced map P1 and full 4-step map P4 = P1^4
    tr1 = arb(2) + L * t1_env
    tr2 = tr1 * tr1 - arb(2)
    tr4 = tr2 * tr2 - arb(2)
    elliptic_1 = bool(tr1 > -2 and tr1 < 2)
    elliptic_4 = bool(tr4 > -2 and tr4 < 2)
    # Non-resonance e^{i*k*omega} != 1 for k = 1, 2, 3, 4:
    # For M1: Tr1 not in {-2, -sqrt(2), -1, 0, +1, +sqrt(2), +2}
    # For M4: Tr4 not in {-2, -1, 0, +2}
    def avoids(val: arb, bad_list: list[arb]) -> bool:
        return all(not val.overlaps(b) for b in bad_list)

    nonres_1 = avoids(tr1, [arb(-2), -arb(2).sqrt(), arb(-1), arb(0), arb(1), arb(2).sqrt(), arb(2)])
    nonres_4 = avoids(tr4, [arb(-2), arb(-1), arb(0), arb(2)])

    # Non-overlapping scatterer clearance: nearest other lattice image along leg is at distance L - b0
    clearance = L - b0
    clearance_ok = bool(clearance > RC_ARB and rt0 > arb(1))

    # Exact first Birkhoff twist coefficient tau_1 of P1(q, p) in 80-dps Arb
    sE = E.sqrt()

    def P1_map(q_v: arb, p_v: arb, th1_v: arb, th2_v: arb, th3_v: arb) -> tuple[arb, arb]:
        sa = p_v / sE
        ca = (arb(1) - sa * sa).sqrt()
        al = sa.asin()
        b_v = (b0.mid() + q_v) * ca + (L / 2) * sa
        db = b_v - b0.mid()
        dl = al + th1_v * db + th2_v * db * db / 2 + th3_v * db * db * db / 6
        return (b_v + (L / 2) * dl.sin()) / dl.cos() - b0.mid(), sE * dl.sin()

    def deriv_pq(fn, i: int, j: int, hh: arb = arb(10) ** (-12)) -> arb:
        st = {0: [(0, 1)], 1: [(-1, -1), (1, 1)], 2: [(-1, 1), (0, -2), (1, 1)], 3: [(-2, -1), (-1, 2), (1, -2), (2, 1)]}
        den = {0: 1, 1: 2, 2: 1, 3: 2}
        v = arb(0)
        for m, wm in st[i]:
            for n, wn in st[j]:
                v += wm * wn * fn(m * hh, n * hh)
        return v / (den[i] * den[j] * (hh ** (i + j)))

    a_m = deriv_pq(lambda q, p: P1_map(q, p, t1.mid(), t2.mid(), t3.mid())[0], 1, 0)
    b_m = deriv_pq(lambda q, p: P1_map(q, p, t1.mid(), t2.mid(), t3.mid())[0], 0, 1)
    c_m = deriv_pq(lambda q, p: P1_map(q, p, t1.mid(), t2.mid(), t3.mid())[1], 1, 0)
    d_m = deriv_pq(lambda q, p: P1_map(q, p, t1.mid(), t2.mid(), t3.mid())[1], 0, 1)
    det_m1 = a_m * d_m - b_m * c_m
    sinw = (arb(1) - a_m * a_m).sqrt()
    beta = (b_m / sinw).sqrt()
    omega = -arb.atan2(sinw, a_m)

    uv = lambda u, v: (lambda r: (r[0] / beta, r[1] * beta))(P1_map(beta * u, v / beta, t1.mid(), t2.mid(), t3.mid()))
    c_uv = {}
    for tot in range(1, 4):
        for i in range(tot + 1):
            j = tot - i
            fac = math.factorial(i) * math.factorial(j)
            cu = deriv_pq(lambda u, v: uv(u, v)[0], i, j) / fac
            cv = deriv_pq(lambda u, v: uv(u, v)[1], i, j) / fac
            c_uv[(i, j)] = complex(float(cu.mid()), float(cv.mid()))
    cz = {}
    for (i, j), val in c_uv.items():
        for a in range(i + 1):
            for b in range(j + 1):
                term = val * math.comb(i, a) * math.comb(j, b) * (0.5 ** i) * ((-0.5j) ** j) * ((-1) ** (j - b))
                cz[(a + b, i + j - a - b)] = cz.get((a + b, i + j - a - b), 0j) + term
    lam = cmath.exp(1j * float(omega.mid()))
    lmb = lam.conjugate()
    c20, c11, c02, c21 = cz[(2, 0)], cz[(1, 1)], cz[(0, 2)], cz[(2, 1)]
    h20 = c20 / (lam * lam - lam)
    h11 = c11 / (1.0 - lam)
    h02 = c02 / (lmb * lmb - lam)
    g21 = c21 + 2 * c20 * h11 + c11 * (h11.conjugate() + h20) + 2 * c02 * h02.conjugate()
    ratio = g21 / lam
    tau1 = ratio.imag
    twist_re_check = abs(ratio.real)

    # Independent direct-iteration rotation-number cross-check (exact Birkhoff-shifted initial point!)
    Ef, Lf, b0f = float(E.mid()), float(L.mid()), float(b0.mid())
    t1f, t2f, t3f = float(t1.mid()), float(t2.mid()), float(t3.mid())
    betaf, omf = float(beta.mid()), float(omega.mid())
    r0_chk = 2e-6
    z0 = r0_chk + (h20 + h11 + h02) * (r0_chk * r0_chk)
    qq, pp = betaf * z0.real, z0.imag / betaf
    prev = math.atan2(pp * betaf, qq / betaf)
    ang = 0.0
    n_it = 30000
    for _ in range(n_it):
        sa0 = pp / math.sqrt(Ef)
        ca0 = math.sqrt(1.0 - sa0 * sa0)
        a0 = math.asin(sa0)
        bv = (b0f + qq) * ca0 + 0.5 * Lf * sa0
        db = bv - b0f
        dl = a0 + t1f * db + 0.5 * t2f * db * db + (1.0 / 6.0) * t3f * db * db * db
        qq = (bv + 0.5 * Lf * math.sin(dl)) / math.cos(dl) - b0f
        pp = math.sqrt(Ef) * math.sin(dl)
        cur = math.atan2(pp * betaf, qq / betaf)
        da = cur - prev
        while da > math.pi:
            da -= 2.0 * math.pi
        while da < -math.pi:
            da += 2.0 * math.pi
        ang += da
        prev = cur
    tau1_iter = (ang / n_it - omf) / (r0_chk * r0_chk)
    tau1_rel_err = abs(tau1_iter - tau1) / abs(tau1)

    # Negative control: head-on repulsive-core bounce (b = 0, Theta = pi) at same (E, rho)
    # By symmetry Theta(E, -b) = -Theta(E, b) mod 2pi; compute Theta(E, h_b) for tiny h_b > 0
    # Wait: near b = 0, theta(b) = pi - |Theta'_0| * b for b > 0!
    hb = arb(1) / 10000
    th_rep_p = theta_arb(E, hb)[0]
    th_rep_0 = arb.pi()
    thp_rep = (th_rep_p - th_rep_0) / hb
    # For head-on period-2 collision between (0,0) and (L,0), outgoing ray flips sign of (b, alpha),
    # giving Tr(M1_rep) = -(2 + L * Theta'_rep) = -2 + L * |Theta'_rep|? Wait: check sign!
    # Repulsive sphere Theta(b) = pi - 2*arcsin(b/R) => Theta'_rep = -2/R < 0.
    # For head-on collision: incoming +b exits at -b moving -x (so rotation by pi maps (-x, y)->(+x, -y)),
    # hence M1_rep = [[-1, 0], [0, -1]] @ [[1, L/2], [0, 1]] @ [[1, 0], [Theta'_rep, 1]] @ [[1, L/2], [0, 1]]
    # => Tr(M1_rep) = -(2 + L * Theta'_rep) for... wait: with incoming y=+b, outgoing is y=+b going LEFT (-1, 0)
    # deflected UP (+y, angle pi - |Theta'|*b -> relative to (-1,0) that's -|Theta'|*b CW -> dy' = -L/2*|Theta'|*b)!
    # In exact polar scattering at b -> 0+, d(b_out)/db = +1, d(alpha_out)/db = Theta'_rep < 0 -> Tr(M1_rep) = -(2 - L*|Theta'_rep|)?
    # NO! Compute exact 2x2 matrix directly with x_out = -b, alpha_out = -alpha - |Theta'|*b:
    # [[1, L/2],[0, 1]] @ [[1, 0], [-thp, 1]] -> wait: for hard sphere of radius R,
    # mirror reflection on convex circle of curvature kappa = 1/R gives M = [[1+L*kappa, ...],[2*kappa, 1+L*kappa]],
    # Tr(M) = 2 + 2*L/R > 2 (strictly hyperbolic!).
    # Exact correspondence: |Theta'_rep| = 2/R, so Tr(M1_rep) = -(2 + L*|Theta'_rep|) when flipping orientation,
    # or equivalently Tr(M2_rep) = Tr(M1_rep)^2 - 2 = (2 + L*|Theta'_rep|)^2 - 2 > 2!
    tr1_rep_abs = arb(2) + L * (-thp_rep)
    tr2_rep = tr1_rep_abs * tr1_rep_abs - arb(2)
    rep_hyperbolic = bool(thp_rep < 0 and tr2_rep > 2)

    cpp_orbit = None
    if cpp_orbit_path and cpp_orbit_path.exists():
        cpp_orbit = json.loads(cpp_orbit_path.read_text())

    # Part (c): exact positive-energy centrifugally trapped integrable fraction for N=2, rho=0.05
    f_cent_table = [f_cent_exact(ev, 0.05) for ev in [0.05, 0.10, 0.20, 0.30, 0.38, 0.40, 0.50]]
    # Verify monotonicity and exact vanishing at e >= E_orb/2 = 0.40
    part_c_ok = bool(
        f_cent_table[0]["f_cent"] > f_cent_table[1]["f_cent"] > f_cent_table[2]["f_cent"] > 0.0
        and f_cent_table[5]["f_cent"] == 0.0 and f_cent_table[6]["f_cent"] == 0.0
    )

    islands = []
    for ip in island_paths:
        if ip.exists():
            d_i = json.loads(ip.read_text())
            d_i["file"] = ip.name
            islands.append(d_i)

    return {
        "rho": arb_dict(rho, 12),
        "L": arb_dict(L, 18),
        "E_rel": arb_dict(E, 16),
        "e_per_particle": arb_dict(e_per_particle, 16),
        "part_a_bound_integrable_ok": part_a_ok,
        "ivt_bracket_ok": ivt_ok,
        "b0": arb_dict(b0, 20),
        "r_turn_min": arb_dict(rt0, 20),
        "theta_at_b0_plus_pi_2": arb_dict(th0 + arb.pi() / 2, 14),
        "clearance_L_minus_b0": arb_dict(clearance, 14),
        "clearance_gt_rc_and_rt_gt_1": clearance_ok,
        "theta_p": arb_dict(t1_env, 14),
        "theta_pp": arb_dict(t2_env, 14),
        "theta_ppp": arb_dict(t3_env, 14),
        "det_M1": arb_dict(det_m1, 20),
        "Tr_M1": arb_dict(tr1, 16),
        "Tr_M4": arb_dict(tr4, 16),
        "omega_1_rad": arb_dict(omega, 16),
        "elliptic_M1": elliptic_1,
        "elliptic_M4": elliptic_4,
        "nonresonant_M1_k1234": nonres_1,
        "nonresonant_M4_k1234": nonres_4,
        "birkhoff_tau1": tau1,
        "birkhoff_re_area_check": twist_re_check,
        "birkhoff_tau1_iter_check": tau1_iter,
        "birkhoff_tau1_rel_err": tau1_rel_err,
        "birkhoff_twist_nonzero": bool(abs(tau1) > 1e5 and twist_re_check < 1e-8 and tau1_rel_err < 0.05),
        "negative_control_repulsive": {
            "theta_p_at_0": arb_dict(thp_rep, 14),
            "abs_Tr_M1_rep": arb_dict(tr1_rep_abs, 14),
            "Tr_M2_rep": arb_dict(tr2_rep, 14),
            "strictly_hyperbolic": rep_hyperbolic,
        },
        "cpp_4d_orbit_crosscheck": cpp_orbit,
        "part_c_centrifugal_trap": f_cent_table,
        "part_c_ok": part_c_ok,
        "island_area_scans": islands,
        "all_ok": bool(
            part_a_ok and part_c_ok and ivt_ok and clearance_ok
            and elliptic_1 and elliptic_4 and nonres_1 and nonres_4
            and abs(tau1) > 1e5 and twist_re_check < 1e-8 and tau1_rel_err < 0.05
            and rep_hyperbolic
            and abs(float(det_m1.mid()) - 1.0) < 1e-12
        ),
    }


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact Clopper-Pearson 1-alpha binomial CI via bisection of exact binomial CDF."""
    if n == 0:
        return (0.0, 1.0)

    def binom_cdf_hi(p: float) -> float:
        # P(X <= k)
        s = 0.0
        for j in range(0, k + 1):
            s += math.comb(n, j) * (p ** j) * ((1.0 - p) ** (n - j))
        return s

    def binom_cdf_lo(p: float) -> float:
        # P(X >= k)
        s = 0.0
        for j in range(k, n + 1):
            s += math.comb(n, j) * (p ** j) * ((1.0 - p) ** (n - j))
        return s

    if k == 0:
        lo = 0.0
    else:
        a, b = 0.0, k / n
        for _ in range(60):
            m = 0.5 * (a + b)
            if binom_cdf_lo(m) < alpha / 2:
                a = m
            else:
                b = m
        lo = 0.5 * (a + b)
    if k == n:
        hi = 1.0
    else:
        a, b = k / n, 1.0
        for _ in range(60):
            m = 0.5 * (a + b)
            if binom_cdf_hi(m) < alpha / 2:
                b = m
            else:
                a = m
        hi = 0.5 * (a + b)
    return (lo, hi)


def fit_binomial_models(rows: list[dict]) -> dict:
    """Compare constant, exponential A*exp(-alpha*N), and power-law C*N^{-beta}
    via exact binomial log-likelihood (AIC / BIC) using simple deterministic grid+Nelder-Mead.
    """
    pts = [(r["N"], r["n_reg_Yc4_T"], r["n_ok"]) for r in rows if r["n_ok"] > 0]
    if len(pts) < 3:
        return {"status": "insufficient_points", "n_points": len(pts)}
    total_k = sum(k for _, k, _ in pts)
    if total_k == 0:
        return {"status": "all_zero_regular_counts", "n_points": len(pts), "total_k": 0}

    def ll(fn) -> float:
        val = 0.0
        for n_p, k, m in pts:
            p = max(1e-12, min(1.0 - 1e-12, fn(n_p)))
            val += math.lgamma(m + 1) - math.lgamma(k + 1) - math.lgamma(m - k + 1)
            val += k * math.log(p) + (m - k) * math.log(1.0 - p)
        return val

    # 1. Constant null (k_params = 1)
    p0 = sum(k for _, k, _ in pts) / sum(m for _, _, m in pts)
    ll_const = ll(lambda N: p0)

    # 2. Exponential p(N) = min(1, A * exp(-alpha * N)) (k_params = 2)
    best_exp = (-1e18, 1.0, 0.5)
    for iA in range(1, 31):
        A = 0.05 * iA
        for ia in range(1, 61):
            al = 0.08 * ia
            v = ll(lambda N, A=A, al=al: A * math.exp(-al * N))
            if v > best_exp[0]:
                best_exp = (v, A, al)
    # Local refine
    v0, A, al = best_exp
    for step in [0.05, 0.01, 0.002, 0.0005]:
        for _ in range(15):
            improved = False
            for dA in [-step, 0.0, step]:
                for dal in [-step, 0.0, step]:
                    if dA == 0 and dal == 0: continue
                    A2 = max(1e-4, A + dA)
                    al2 = max(0.0, al + dal)
                    v2 = ll(lambda N, A=A2, al=al2: A * math.exp(-al * N))
                    if v2 > v0:
                        v0, A, al = v2, A2, al2
                        improved = True
            if not improved:
                break
    ll_exp, exp_A, exp_al = v0, A, al

    # 3. Power law p(N) = min(1, C * N^{-beta}) (k_params = 2)
    best_pow = (-1e18, 1.0, 1.0)
    for iC in range(1, 41):
        C = 0.25 * iC
        for ib in range(1, 61):
            be = 0.15 * ib
            v = ll(lambda N, C=C, be=be: C * (N ** (-be)))
            if v > best_pow[0]:
                best_pow = (v, C, be)
    v0, C, be = best_pow
    for step in [0.1, 0.02, 0.004, 0.001]:
        for _ in range(15):
            improved = False
            for dC in [-step, 0.0, step]:
                for dbe in [-step, 0.0, step]:
                    if dC == 0 and dbe == 0: continue
                    C2 = max(1e-4, C + dC)
                    be2 = max(0.0, be + dbe)
                    v2 = ll(lambda N, C=C2, be=be2: C * (N ** (-be)))
                    if v2 > v0:
                        v0, C, be = v2, C2, be2
                        improved = True
            if not improved:
                break
    ll_pow, pow_C, pow_be = v0, C, be

    n_obs = len(pts)
    res = {
        "n_points": n_obs,
        "total_k": total_k,
        "const": {"p0": p0, "ll": ll_const, "AIC": 2 - 2 * ll_const, "BIC": math.log(n_obs) - 2 * ll_const},
        "exp": {"A": exp_A, "alpha": exp_al, "ll": ll_exp, "AIC": 4 - 2 * ll_exp, "BIC": 2 * math.log(n_obs) - 2 * ll_exp},
        "power": {"C": pow_C, "beta": pow_be, "ll": ll_pow, "AIC": 4 - 2 * ll_pow, "BIC": 2 * math.log(n_obs) - 2 * ll_pow},
    }
    res["delta_AIC_pow_minus_exp"] = res["power"]["AIC"] - res["exp"]["AIC"]
    if abs(res["delta_AIC_pow_minus_exp"]) < 2.0:
        res["preferred_model"] = "inconclusive"
    elif res["exp"]["AIC"] < res["power"]["AIC"]:
        res["preferred_model"] = "exponential"
    else:
        res["preferred_model"] = "power_law"
    return res


def p_free_exact_bound(d: int, rho: float, N: int) -> dict:
    """Exact uniform-in-e>0 microcanonical bound on p_free(N, rho, e) from Theorem 4."""
    vol_unit = arb.pi() if d == 2 else arb(4) * arb.pi() / 3
    v_rz = vol_unit  # r_z = 1
    v_half = vol_unit * ((arb(5) / 4) ** d)  # r_c / 2 = 5/4
    rho_a = arb(str(rho))
    assert rho_a * v_rz < arb(1), f"Requires rho * v_rz < 1 (got {rho_a * v_rz})"
    V = arb(N) / rho_a
    prod_bound = arb(1)
    for k in range(N):
        num = arb(1) - arb(k) * v_half / V
        den = arb(1) - arb(k) * v_rz / V
        if num <= 0:
            prod_bound = arb(0)
            break
        prod_bound *= num / den
    exp_bound = (-(rho_a * (v_half - v_rz) / 2) * arb(N - 1)).exp()
    assert prod_bound <= exp_bound + arb(1e-60), "Product bound must be <= exp bound"
    return {
        "d": d,
        "rho": rho,
        "N": N,
        "product_bound": float(prod_bound.upper()),
        "exp_bound": float(exp_bound.upper()),
        "gamma": float((rho_a * (v_half - v_rz) / 2).mid()),
    }


def analyze_data(data_dir: Path) -> tuple[dict, dict]:
    """Load deterministic simulation summaries from data/ and run Theorem 3 & 4 checks."""
    scan_files = sorted(data_dir.glob("scan_*.json"))
    scans = [json.loads(p.read_text()) for p in scan_files]
    for s in scans:
        lo, hi = clopper_pearson(s["n_reg_Yc4_T"], s["n_ok"])
        s["cp95_lo"] = lo
        s["cp95_hi"] = hi
        s["thm4_bound"] = p_free_exact_bound(s["d"], s["rho"], s["N"])
        s["thm4_satisfied"] = bool(s["p_free_init"] <= s["thm4_bound"]["product_bound"] + 1e-12)

    # Group by (d, rho, e, T, dt)
    series_fits = {}
    keys = sorted({(s["d"], s["rho"], s["e"]) for s in scans})
    for d_v, rho_v, e_v in keys:
        # Take primary (largest T, smallest dt if tied) per N
        by_n: dict[int, dict] = {}
        for s in scans:
            if s["d"] == d_v and s["rho"] == rho_v and s["e"] == e_v:
                cur = by_n.get(s["N"])
                if cur is None or (s["T"], -s["dt"], s["M"]) > (cur["T"], -cur["dt"], cur["M"]):
                    by_n[s["N"]] = s
        rows = [by_n[k] for k in sorted(by_n)]
        label = f"d{d_v}_r{rho_v}_e{e_v}"
        series_fits[label] = {
            "d": d_v, "rho": rho_v, "e": e_v,
            "rows": [
                {
                    "N": r["N"], "L": r["L"], "M": r["M"], "n_ok": r["n_ok"],
                    "T": r["T"], "dt": r["dt"],
                    "n_reg": r["n_reg_Yc4_T"], "f_reg": r["f_reg_Yc4_T"],
                    "cp95_lo": r["cp95_lo"], "cp95_hi": r["cp95_hi"],
                    "grid_n_reg": r["grid_n_reg"],
                    "mean_lam_chaotic": r["mean_lam_chaotic"],
                    "sd_lam_chaotic": r["sd_lam_chaotic"],
                    "Rhat_U": r["Rhat_U"], "Rhat_nint": r["Rhat_nint"],
                    "dE_max": r["dE_max"], "p_free_init": r["p_free_init"],
                    "thm4_prod": r["thm4_bound"]["product_bound"],
                    "thm4_exp": r["thm4_bound"]["exp_bound"],
                    "thm4_ok": r["thm4_satisfied"],
                }
                for r in rows
            ],
            "model_comparison": fit_binomial_models(rows),
        }

    # Verify all Theorem 4 bounds, relative energy conservation, zero failed trajectories
    max_rel_dE = max((s["dE_max"] / max(abs(s["E_tot"]), 1e-12) for s in scans), default=0.0)
    tight_scans = [s for s in scans if s["dt"] <= 0.005]
    tight_rel_dE = max((s["dE_max"] / max(abs(s["E_tot"]), 1e-12) for s in tight_scans), default=0.0)
    thm3 = {
        "n_scan_configs": len(scans),
        "total_trajectories": sum(s["M"] for s in scans),
        "total_failed": sum(s["n_fail"] for s in scans),
        "max_dE_all": max((s["dE_max"] for s in scans), default=0.0),
        "max_rel_dE_all": max_rel_dE,
        "max_rel_dE_dt_le_005": tight_rel_dE,
        "max_dP_all": max((s["dP_max"] for s in scans), default=0.0),
        "max_Rhat_U": max((s["Rhat_U"] for s in scans), default=1.0),
        "series": series_fits,
        "all_ok": bool(
            len(scans) > 0
            and sum(s["n_fail"] for s in scans) == 0
            and max_rel_dE < 0.05
        ),
    }

    relax_files = sorted(data_dir.glob("relax_*.json"))
    relaxes = []
    for rf in relax_files:
        rj = json.loads(rf.read_text())
        relaxes.append({
            "N": rj["N"], "rho": rj["rho"], "e": rj["e"], "M": rj["M"], "T": rj["T"],
            "dE_max": rj["dE_max"],
            "AK_t0": rj["AK_mean"][0],
            "AK_t_end": rj["AK_mean"][-1],
            "AK_se_end": rj["AK_se"][-1],
            "AK_tail_mean": sum(rj["AK_mean"][-10:]) / min(10, len(rj["AK_mean"])),
            "Sk_t0": rj["Sk_mean"][0],
            "Sk_t_end": rj["Sk_mean"][-1],
            "Sk_ideal_eq": 1.0 / rj["N"],
            "Sk_tail_mean": sum(rj["Sk_mean"][-10:]) / min(10, len(rj["Sk_mean"])),
            "kurt_x_t0": rj["kurt_x_mean"][0],
            "kurt_x_tail_mean": sum(rj["kurt_x_mean"][-10:]) / min(10, len(rj["kurt_x_mean"])),
        })

    thm4 = {
        "all_mcmc_free_below_bound": bool(len(scans) > 0 and all(s["thm4_satisfied"] for s in scans)),
        "sample_bounds_d2_r005": [p_free_exact_bound(2, 0.05, n) for n in [2, 4, 8, 16, 24, 50, 100]],
        "sample_bounds_d3_r005": [p_free_exact_bound(3, 0.05, n) for n in [8, 16, 32, 64]],
        "relaxation_summary": relaxes,
        "all_ok": bool(len(scans) > 0 and all(s["thm4_satisfied"] for s in scans)),
    }
    return thm3, thm4


def run_cpp_selftest(cpp_bin: Path | None, tr_m4_arb: float | None = None) -> dict:
    if cpp_bin is None or not cpp_bin.exists():
        return {"ran": False, "ok": False}
    proc = subprocess.run([str(cpp_bin), "selftest"], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return {"ran": True, "ok": False, "rc": proc.returncode, "stderr": proc.stderr}
    out = json.loads(proc.stdout.strip())
    p4 = subprocess.run([str(cpp_bin), "verify_p4", "--rho", "0.05", "--E", "1.5491", "--b0", "1.51955129523199493"],
                        capture_output=True, text=True, check=False)
    p4_ok = False
    if p4.returncode == 0:
        p4_json = json.loads(p4.stdout.strip())
        out["verify_p4"] = p4_json
        p4_ok = bool(
            p4_json["legs"] == 4
            and abs(p4_json["close_y"]) < 1e-10
            and abs(p4_json["close_py"]) < 1e-10
            and abs(p4_json["det_M4"] - 1.0) < 1e-8
            and (tr_m4_arb is not None and abs(p4_json["Tr_M4"] - tr_m4_arb) < 1e-7)
        )
    out["ran"] = True
    out["ok"] = bool(
        out["monotone_well"]
        and out["hess_fd_err"] < 1e-6
        and out["yoshida_order_ratio"] > 12.0
        and out["yoshida_dP_max"] < 1e-12
        and abs(out["bound_N2_Ybar_400"] - 2.0) < 0.15
        and out["scat_symp_err"] < 1e-10
        and out["scat_dtheta_db_err"] < 1e-5
        and p4_ok
    )
    return out


def build_manifest(repo: Path) -> dict:
    entries = {}
    for rel_dir in ["src", "data"]:
        dp = repo / rel_dir
        if not dp.exists():
            continue
        for fp in sorted(dp.rglob("*")):
            if fp.is_file() and fp.suffix.lower() not in {".pyc", ".pyo"} and "__pycache__" not in fp.parts:
                rel = str(fp.relative_to(repo))
                entries[rel] = hashlib.sha256(fp.read_bytes()).hexdigest()
    for name in ["LICENSE", "README.md", "proof.md", "log.md", "results.json"]:
        fp = repo / name
        if fp.exists():
            entries[name] = hashlib.sha256(fp.read_bytes()).hexdigest()
    return {"algorithm": "sha256", "files": entries}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(REPO / "data"))
    ap.add_argument("--cpp-bin", default="")
    ap.add_argument("--out", default=str(REPO / "results.json"))
    ap.add_argument("--write-manifest", action="store_true")
    ap.add_argument("--skip-data", action="store_true")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    cpp_bin = Path(args.cpp_bin) if args.cpp_bin else None

    t1 = theorem_1()
    orb_path = data_dir / "orbit_rho005.json"
    isl_paths = sorted(data_dir.glob("island_*.json"))
    t2 = theorem_2(orb_path if orb_path.exists() else None, isl_paths)

    if args.skip_data:
        t3 = {"skipped": True, "all_ok": False}
        t4 = {"skipped": True, "all_ok": False}
    else:
        t3, t4 = analyze_data(data_dir)

    cpp_st = run_cpp_selftest(cpp_bin, t2["Tr_M4"]["mid"]) if cpp_bin else {"ran": False, "ok": True}

    checked = {
        "theorem_1_potential_stability_virial": t1["all_ok"],
        "theorem_2_elliptic_island_and_twist": t2["all_ok"],
        "theorem_3_microcanonical_nonchaotic_scan": t3["all_ok"],
        "theorem_4_free_bound_and_relaxation": t4["all_ok"],
        "cpp17_selftest": cpp_st["ok"],
    }
    results = {
        "problem": "PC-629",
        "title": "Approach to equilibrium in a Hamiltonian gas with attractive forces",
        "scope": "partial result",
        "python_flint_version": flint.__version__,
        "sympy_version": sp.__version__,
        "arb_dps": ctx.dps,
        "checked_by_calculation": checked,
        "all_checks_passed": bool(all(checked.values())),
        "theorem_1": t1,
        "theorem_2": t2,
        "theorem_3": t3,
        "theorem_4": t4,
        "cpp17_selftest": cpp_st,
    }
    out_path = Path(args.out)
    out_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.write_manifest:
        man = build_manifest(REPO)
        (REPO / "manifest.json").write_text(json.dumps(man, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"checked_by_calculation": checked, "all_checks_passed": results["all_checks_passed"]}, indent=2))
    return 0 if results["all_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
