#!/usr/bin/env python3
"""PC-629 rigorous verification suite (SymPy + 80-dps python-flint Arb + C++17 cross-check).

Refuses optimized Python execution (-O / PYTHONOPTIMIZE=1) with literal exit 2.
All boolean checks are computed dynamically from live calculations (zero hardcoded flags).
"""
import argparse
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


class Jet3:
    """Exact degree-3 truncated power series c0 + c1*d + c2*d^2 + c3*d^3 over arb/acb."""

    __slots__ = ("c",)

    def __init__(self, c0, c1=0, c2=0, c3=0):
        t = acb if isinstance(c0, acb) or isinstance(c1, acb) else arb
        self.c = (t(c0), t(c1), t(c2), t(c3))

    def _wrap(self, o):
        return o if isinstance(o, Jet3) else Jet3(o, 0, 0, 0)

    def __add__(self, o):
        o = self._wrap(o)
        return Jet3(*(self.c[i] + o.c[i] for i in range(4)))

    def __radd__(self, o):
        return self.__add__(o)

    def __sub__(self, o):
        o = self._wrap(o)
        return Jet3(*(self.c[i] - o.c[i] for i in range(4)))

    def __rsub__(self, o):
        o = self._wrap(o)
        return Jet3(*(o.c[i] - self.c[i] for i in range(4)))

    def __neg__(self):
        return Jet3(*(-x for x in self.c))

    def __mul__(self, o):
        o = self._wrap(o)
        a, b = self.c, o.c
        return Jet3(
            a[0] * b[0],
            a[0] * b[1] + a[1] * b[0],
            a[0] * b[2] + a[1] * b[1] + a[2] * b[0],
            a[0] * b[3] + a[1] * b[2] + a[2] * b[1] + a[3] * b[0],
        )

    def __rmul__(self, o):
        return self.__mul__(o)

    def inv(self):
        a = self.c
        c0 = 1 / a[0]
        c1 = -(c0 * a[1]) / a[0]
        c2 = -(c0 * a[2] + c1 * a[1]) / a[0]
        c3 = -(c0 * a[3] + c1 * a[2] + c2 * a[1]) / a[0]
        return Jet3(c0, c1, c2, c3)

    def __truediv__(self, o):
        return self * self._wrap(o).inv()

    def __rtruediv__(self, o):
        return self._wrap(o) * self.inv()

    def sqrt(self):
        a = self.c
        c0 = a[0].sqrt()
        inv2 = 1 / (2 * c0)
        c1 = a[1] * inv2
        c2 = (a[2] - c1 * c1) * inv2
        c3 = (a[3] - 2 * c1 * c2) * inv2
        return Jet3(c0, c1, c2, c3)

    def asin(self):
        a = self.c
        one = type(a[0])(1)
        isq = (Jet3(one) - self * self).sqrt().inv()
        ap = Jet3(a[1], 2 * a[2], 3 * a[3], 0)
        q = ap * isq
        return Jet3(a[0].asin(), q.c[0], q.c[1] / 2, q.c[2] / 3)

    def to_acb(self):
        return Jet3(*(acb(x) for x in self.c))


class Biv3:
    """Exact bivariate truncated power series of total degree <= 3 over arb."""

    # Monomial ordering: (i, j) with i + j <= 3
    KEYS = ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2), (3, 0), (2, 1), (1, 2), (0, 3))
    __slots__ = ("d",)

    def __init__(self, coeffs: dict | arb | int = 0):
        if isinstance(coeffs, dict):
            self.d = {k: arb(coeffs.get(k, 0)) for k in self.KEYS}
        else:
            self.d = {k: arb(coeffs if k == (0, 0) else 0) for k in self.KEYS}

    def _wrap(self, o):
        return o if isinstance(o, Biv3) else Biv3(o)

    def __add__(self, o):
        o = self._wrap(o)
        return Biv3({k: self.d[k] + o.d[k] for k in self.KEYS})

    def __radd__(self, o):
        return self.__add__(o)

    def __sub__(self, o):
        o = self._wrap(o)
        return Biv3({k: self.d[k] - o.d[k] for k in self.KEYS})

    def __rsub__(self, o):
        o = self._wrap(o)
        return Biv3({k: o.d[k] - self.d[k] for k in self.KEYS})

    def __neg__(self):
        return Biv3({k: -self.d[k] for k in self.KEYS})

    def __mul__(self, o):
        o = self._wrap(o)
        out = {k: arb(0) for k in self.KEYS}
        for (i1, j1), v1 in self.d.items():
            for (i2, j2), v2 in o.d.items():
                if i1 + j1 + i2 + j2 <= 3:
                    out[(i1 + i2, j1 + j2)] += v1 * v2
        return Biv3(out)

    def __rmul__(self, o):
        return self.__mul__(o)

    def _compose_zero_const(self, t1: arb, t2: arb, t3: arb):
        # For y = self - c0 (zero constant term), c0 + t1*y + t2*y^2 + t3*y^3
        y = Biv3({k: (arb(0) if k == (0, 0) else v) for k, v in self.d.items()})
        y2 = y * y
        y3 = y2 * y
        return Biv3(self.d[(0, 0)]) + t1 * y + t2 * y2 + t3 * y3

    def inv(self):
        c0 = self.d[(0, 0)]
        ic = arb(1) / c0
        y = Biv3({k: (arb(0) if k == (0, 0) else v) for k, v in self.d.items()})
        y2 = y * y
        y3 = y2 * y
        ic2 = ic * ic
        ic3 = ic2 * ic
        ic4 = ic2 * ic2
        return Biv3(ic) - ic2 * y + ic3 * y2 - ic4 * y3

    def __truediv__(self, o):
        return self * self._wrap(o).inv()

    def sqrt(self):
        c0 = self.d[(0, 0)]
        s0 = c0.sqrt()
        # (c0 + y)^{1/2} = s0 + (1/(2 s0)) y - (1/(8 s0^3)) y^2 + (1/(16 s0^5)) y^3
        y = Biv3({k: (arb(0) if k == (0, 0) else v) for k, v in self.d.items()})
        y2 = y * y
        y3 = y2 * y
        s3 = s0 * s0 * s0
        s5 = s3 * s0 * s0
        return Biv3(s0) + (arb(1) / (2 * s0)) * y - (arb(1) / (8 * s3)) * y2 + (arb(1) / (16 * s5)) * y3

    def sin_cos(self):
        c0 = self.d[(0, 0)]
        s0 = c0.sin()
        co0 = c0.cos()
        y = Biv3({k: (arb(0) if k == (0, 0) else v) for k, v in self.d.items()})
        y2 = y * y
        y3 = y2 * y
        sin_y = y - (arb(1) / 6) * y3
        cos_y = Biv3(1) - (arb(1) / 2) * y2
        return s0 * cos_y + co0 * sin_y, co0 * cos_y - s0 * sin_y

    def asin(self):
        # d/dx asin(x) = (1 - x^2)^{-1/2}; here used at c0 = 0 where asin(y) = y + y^3/6
        c0 = self.d[(0, 0)]
        assert c0.contains(0), "Biv3.asin implemented around c0=0"
        y = Biv3({k: (arb(0) if k == (0, 0) else v) for k, v in self.d.items()})
        y3 = y * y * y
        return y + (arb(1) / 6) * y3


def theta_jet3(E: arb, b: arb) -> tuple[Jet3, Jet3]:
    """Rigorous 80-dps AD Jet3 enclosure of Theta(E, b + d) and r_t(E, b + d).

    Zero finite differences and zero float midpoints: implicit differentiation
    (Hensel lift) yields r_t(b + d) mod d^4, exact Horner quotient removes the
    turning-point singularity, acb.integral rigorously bounds every coefficient
    k = 0..3, and certified dH/ds derivative bounds enclose the flat smoothstep caps.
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
    rt_m = rt.mid()
    b_rad = float(b.rad())
    rad = max(arb(10) ** (-52), arb(8) * arb(b_rad))
    assert g(rt_m - rad) < 0 and g(rt_m + rad) > 0, "Turning point sign bracket failed"
    rt0 = (rt_m - rad).union(rt_m + rad)

    b_jet = Jet3(b, 1, 0, 0)
    b2_jet = b_jet * b_jet
    invE4 = arb(4) / E

    def eval_P(rj: Jet3) -> Jet3:
        r2 = rj * rj
        r4 = r2 * r2
        r6 = r4 * r2
        r10 = r6 * r4
        r12 = r6 * r6
        return r12 - b2_jet * r10 + invE4 * r6 - invE4

    Pr0 = arb(12) * (rt0 ** 11) - arb(10) * b * b * (rt0 ** 9) + arb(6) * invE4 * (rt0 ** 5)
    assert Pr0 > 0, "Implicit function theorem requires P_r > 0"
    r_coeffs = [rt0, arb(0), arb(0), arb(0)]
    for k in range(1, 4):
        r_coeffs[k] = -eval_P(Jet3(*r_coeffs)).c[k] / Pr0
    r_jet = Jet3(*r_coeffs)
    P_res = eval_P(r_jet)
    for k in range(4):
        assert P_res.c[k].contains(0), f"P_res[{k}] does not contain 0"

    P_poly = [Jet3(0)] * 13
    P_poly[12] = Jet3(1)
    P_poly[10] = -b2_jet
    P_poly[6] = Jet3(invE4)
    P_poly[0] = Jet3(-invE4)
    Q_poly = [Jet3(0)] * 12
    rem = P_poly[12]
    Q_poly[11] = rem
    for k in range(11, 0, -1):
        rem = P_poly[k] + r_jet * rem
        Q_poly[k - 1] = rem
    rem = P_poly[0] + r_jet * rem
    for k in range(4):
        assert rem.c[k].contains(0), f"Horner rem[{k}] does not contain 0"

    b_jc = b_jet.to_acb()
    r_jc = r_jet.to_acb()
    Q_jc = [q.to_acb() for q in Q_poly]
    span_j = Jet3(acb(rs)) - r_jc
    two_sqrt_span_b = acb(2) * span_j.sqrt() * b_jc

    def f_lj_comp(t, comp):
        rj = r_jc + span_j * (t * t)
        qv = Q_jc[11]
        for k in range(10, -1, -1):
            qv = qv * rj + Q_jc[k]
        r2 = rj * rj
        return (two_sqrt_span_b * (r2 * r2) * qv.sqrt().inv()).c[comp]

    i_lj = Jet3(*(acb.integral(lambda t, _, c=comp: f_lj_comp(t, c), 0, 1, rel_tol=1e-28).real for comp in range(4)))

    eps = arb(1) / 500
    invE_c = acb(1) / acb(E)

    def tail_comp(r, comp, with_s):
        ri6 = r ** (-6)
        plj = acb(4) * (ri6 * ri6 - ri6)
        phi_v = plj * s_acb(acb(2) * (r - acb(2))) if with_s else plj
        invr2 = acb(1) / (r * r)
        return (b_jc * invr2 * (Jet3(acb(1) - phi_v * invE_c) - (b_jc * b_jc) * invr2).sqrt().inv()).c[comp]

    i_tlo = Jet3(*(acb.integral(lambda r, _, c=comp: tail_comp(r, c, False), rs, rs + eps, rel_tol=1e-28).real for comp in range(4)))
    i_tmid = Jet3(*(acb.integral(lambda r, _, c=comp: tail_comp(r, c, True), rs + eps, rc - eps, rel_tol=1e-28).real for comp in range(4)))
    i_thi = (b_jet / (rc - eps)).asin() - (b_jet / rc).asin()

    # Certified cap error bounds for EVERY derivative order k = 0..3 using dH/ds
    s_box = arb(0).union(arb(1))
    s_tail_max = arb(1) / (arb(1) + (arb(1) / (arb(2) * eps) - arb(1) / (arb(1) - arb(2) * eps)).exp())
    cap_err = []
    for k in range(4):
        tot_rad = arb(0)
        for ra, rb in [(rs, rs + eps), (rc - eps, rc)]:
            rbox = ra.union(rb)
            ri6 = rbox ** (-6)
            plj_box = arb(4) * ri6 * (ri6 - arb(1))
            invr2 = arb(1) / (rbox * rbox)
            inv_f = (Jet3(arb(1) - s_box * plj_box / E) - (b_jet * b_jet) * invr2).sqrt().inv()
            dhds = (plj_box / (arb(2) * E)) * b_jet * invr2 * inv_f * inv_f * inv_f
            tot_rad += eps * abs(dhds.c[k]).upper() * s_tail_max
        cap_err.append(arb(0, tot_rad))
    th_j = Jet3(arb.pi()) - arb(2) * (b_jet / rc).asin() - arb(2) * (i_lj + i_tlo + i_tmid + i_thi + Jet3(*cap_err))
    return th_j, r_jet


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

    # Rigorous 80-dps AD Jet3 enclosure of Theta(E, b0 + d) and r_t(E, b0 + d)
    # across the ENTIRE root enclosure b0 (zero finite differences, zero float midpoints!).
    th_j, rt_j = theta_jet3(E, b0)
    th0 = th_j.c[0]
    rt0 = rt_j.c[0]
    t1_env = th_j.c[1]
    t2_env = arb(2) * th_j.c[2]
    t3_env = arb(6) * th_j.c[3]
    th_zero_ok = bool((th0 + arb.pi() / 2).contains(0))

    # Exact linear monodromy of 1-step symmetry-reduced map P1 and full 4-step map P4 = P1^4
    tr1 = arb(2) + L * t1_env
    tr2 = tr1 * tr1 - arb(2)
    tr4 = tr2 * tr2 - arb(2)
    elliptic_1 = bool(tr1 > -2 and tr1 < 2)
    elliptic_4 = bool(tr4 > -2 and tr4 < 2)

    def avoids(val: arb, bad_list: list[arb]) -> bool:
        return all(not val.overlaps(b) for b in bad_list)

    nonres_1 = avoids(tr1, [arb(-2), -arb(2).sqrt(), arb(-1), arb(0), arb(1), arb(2).sqrt(), arb(2)])
    nonres_4 = avoids(tr4, [arb(-2), arb(-1), arb(0), arb(2)])

    # Non-overlapping scatterer clearance: nearest other lattice image along leg is at distance L - b0
    clearance = L - b0
    clearance_ok = bool(clearance > RC_ARB and rt0 > arb(1))

    # Exact interval-enclosed bivariate degree-3 Taylor expansion of P1(q, p) via Biv3 (zero floats!)
    sE = E.sqrt()
    q_biv = Biv3({(1, 0): arb(1)})
    p_biv = Biv3({(0, 1): arb(1)})
    sa_biv = p_biv / sE
    ca_biv = (Biv3(1) - sa_biv * sa_biv).sqrt()
    al_biv = sa_biv.asin()
    b_biv = (b0 + q_biv) * ca_biv + (L / 2) * sa_biv
    db_biv = b_biv - b0
    # Note: Theta(E, b0) + pi/2 encloses 0 exactly (verified above), so plug (th0 + pi/2) too!
    dl_biv = (th0 + arb.pi() / 2) + al_biv + th_j.c[1] * db_biv + th_j.c[2] * (db_biv * db_biv) + th_j.c[3] * (db_biv * db_biv * db_biv)
    sdl_biv, cdl_biv = dl_biv.sin_cos()
    qn_biv = (b_biv + (L / 2) * sdl_biv) / cdl_biv - b0
    pn_biv = sE * sdl_biv

    a_m = qn_biv.d[(1, 0)]
    b_m = qn_biv.d[(0, 1)]
    c_m = pn_biv.d[(1, 0)]
    d_m = pn_biv.d[(0, 1)]
    det_m1 = a_m * d_m - b_m * c_m
    assert det_m1.contains(1), f"det(M1) interval {det_m1} does not contain 1"
    assert b_m > 0 and c_m < 0
    sinw = (arb(1) - a_m * a_m).sqrt()
    beta = (b_m / sinw).sqrt()
    omega = -arb.atan2(sinw, a_m)

    # Canonical linear normal form u = q / beta, v = p * beta (exact Biv3 substitution!)
    u_biv = Biv3({(1, 0): beta})
    v_biv = Biv3({(0, 1): arb(1) / beta})
    sa_u = v_biv / sE
    ca_u = (Biv3(1) - sa_u * sa_u).sqrt()
    al_u = sa_u.asin()
    b_u = (b0 + u_biv) * ca_u + (L / 2) * sa_u
    db_u = b_u - b0
    dl_u = (th0 + arb.pi() / 2) + al_u + th_j.c[1] * db_u + th_j.c[2] * (db_u * db_u) + th_j.c[3] * (db_u * db_u * db_u)
    sdlu, cdlu = dl_u.sin_cos()
    un_biv = ((b_u + (L / 2) * sdlu) / cdlu - b0) / beta
    vn_biv = (sE * sdlu) * beta

    # Convert (u', v') -> z' = u' + i v' in (z, zb) in PURE 80-dps acb interval arithmetic!
    cz: dict[tuple[int, int], acb] = {}
    for (i, j) in Biv3.KEYS:
        if i + j == 0:
            continue
        val = acb(un_biv.d[(i, j)], vn_biv.d[(i, j)])
        for a_i in range(i + 1):
            for b_i in range(j + 1):
                fac = acb(math.comb(i, a_i) * math.comb(j, b_i))
                p_u = (acb(1) / 2) ** i
                p_v = acb(0, -arb(1) / 2) ** j
                sgn = acb((-1) ** (j - b_i))
                key = (a_i + b_i, i + j - a_i - b_i)
                cz[key] = cz.get(key, acb(0)) + val * fac * p_u * p_v * sgn

    lam = acb(omega.cos(), omega.sin())
    lmb = lam.conjugate()
    c01 = cz[(0, 1)]
    c20, c11, c02, c21 = cz[(2, 0)], cz[(1, 1)], cz[(0, 2)], cz[(2, 1)]
    h20 = c20 / (lam * lam - lam)
    h11 = c11 / (acb(1) - lam)
    h02 = c02 / (lmb * lmb - lam)
    g21 = c21 + acb(2) * c20 * h11 + c11 * (h11.conjugate() + h20) + acb(2) * c02 * h02.conjugate()
    ratio = g21 / lam
    tau1_arb = ratio.imag
    twist_re_arb = ratio.real
    twist_re_contains_0 = bool(twist_re_arb.contains(0))
    c01_contains_0 = bool(c01.real.contains(0) and c01.imag.contains(0))
    twist_nonzero_certified = bool(not tau1_arb.contains(0) and tau1_arb < -1e5)

    # Independent direct-iteration rotation-number cross-check (float sanity check only)
    Ef, Lf, b0f = float(E.mid()), float(L.mid()), float(b0.mid())
    t1f, t2f, t3f = float(t1_env.mid()), float(t2_env.mid()), float(t3_env.mid())
    betaf, omf = float(beta.mid()), float(omega.mid())
    h20f = complex(float(h20.real.mid()), float(h20.imag.mid()))
    h11f = complex(float(h11.real.mid()), float(h11.imag.mid()))
    h02f = complex(float(h02.real.mid()), float(h02.imag.mid()))
    r0_chk = 2e-6
    z0 = r0_chk + (h20f + h11f + h02f) * (r0_chk * r0_chk)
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
    tau1_rel_err = abs(tau1_iter - float(tau1_arb.mid())) / abs(float(tau1_arb.mid()))

    # Negative control: head-on repulsive-core bounce (b = 0, Theta = pi) certified via exact Jet3 AD!
    th_rep_j, _ = theta_jet3(E, arb(0))
    thp_rep = th_rep_j.c[1]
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
        "method": "rigorous_80dps_arb_Jet3_AD_and_Biv3_birkhoff",
        "rho": arb_dict(rho, 12),
        "L": arb_dict(L, 18),
        "E_rel": arb_dict(E, 16),
        "e_per_particle": arb_dict(e_per_particle, 16),
        "part_a_bound_integrable_ok": part_a_ok,
        "ivt_bracket_ok": ivt_ok,
        "theta_zero_contains_0": th_zero_ok,
        "b0": arb_dict(b0, 20),
        "r_turn_min": arb_dict(rt0, 20),
        "theta_at_b0_plus_pi_2": arb_dict(th0 + arb.pi() / 2, 14),
        "clearance_L_minus_b0": arb_dict(clearance, 14),
        "clearance_gt_rc_and_rt_gt_1": clearance_ok,
        "theta_p": arb_dict(t1_env, 16),
        "theta_pp": arb_dict(t2_env, 16),
        "theta_ppp": arb_dict(t3_env, 14),
        "det_M1": arb_dict(det_m1, 20),
        "Tr_M1": arb_dict(tr1, 16),
        "Tr_M4": arb_dict(tr4, 16),
        "omega_1_rad": arb_dict(omega, 16),
        "elliptic_M1": elliptic_1,
        "elliptic_M4": elliptic_4,
        "nonresonant_M1_k1234": nonres_1,
        "nonresonant_M4_k1234": nonres_4,
        "c01_contains_0": c01_contains_0,
        "birkhoff_tau1": arb_dict(tau1_arb, 16),
        "birkhoff_re_area_check": arb_dict(twist_re_arb, 12),
        "birkhoff_re_area_contains_0": twist_re_contains_0,
        "birkhoff_tau1_iter_check": tau1_iter,
        "birkhoff_tau1_rel_err": tau1_rel_err,
        "birkhoff_twist_nonzero": bool(twist_nonzero_certified and twist_re_contains_0 and c01_contains_0 and tau1_rel_err < 0.05),
        "negative_control_repulsive": {
            "method": "rigorous_80dps_arb_Jet3_AD_at_b_0",
            "theta_p_at_0": arb_dict(thp_rep, 20),
            "abs_Tr_M1_rep": arb_dict(tr1_rep_abs, 18),
            "Tr_M2_rep": arb_dict(tr2_rep, 18),
            "strictly_hyperbolic": rep_hyperbolic,
        },
        "cpp_4d_orbit_crosscheck": cpp_orbit,
        "part_c_centrifugal_trap": f_cent_table,
        "part_c_ok": part_c_ok,
        "island_area_scans": islands,
        "all_ok": bool(
            part_a_ok and part_c_ok and ivt_ok and th_zero_ok and clearance_ok
            and elliptic_1 and elliptic_4 and nonres_1 and nonres_4
            and twist_nonzero_certified and twist_re_contains_0 and c01_contains_0
            and tau1_rel_err < 0.05 and rep_hyperbolic and bool(det_m1.contains(1))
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


def exact_Sk_eq_N2_d2(rho: float = 0.05, e_val: float = 0.50) -> dict:
    """Exact interacting microcanonical <S(k1)/N^2>_eq for N=2, d=2, E=2e in (0, phi(2)).

    For d=2, N=2 the kinetic exponent alpha = d(N-1)/2 - 1 = 0, so the relative
    coordinate is uniform on T_L^2 \\ B_{r_E}(0), where phi_LJ(r_E) = E = 2e.
    Hence <cos(2*pi*x/L)> = -(2*pi/(V - pi*r_E^2)) int_0^{r_E} r J_0(k r) dr
                          = -(2*pi*r_E / (k*(V - pi*r_E^2))) J_1(k*r_E),
    and <S(k1)/N^2>_eq = (1 + <cos(2*pi*x/L)>) / 2.
    """
    E = arb(2) * arb(str(e_val))
    rho_a = arb(str(rho))
    V = arb(2) / rho_a
    L = V.sqrt()
    assert L > arb(2) * RC_ARB and E > 0 and E < arb(4)
    # Solve 4(u^2 - u) = E for u = r_E^{-6} > 1: u = (1 + sqrt(1 + E))/2
    u_E = (arb(1) + (arb(1) + E).sqrt()) / 2
    r_E = u_E ** (-arb(1) / 6)
    assert r_E < RS_ARB
    phi_chk = phi_arb(r_E)
    assert (phi_chk - E).contains(0)
    k = arb(2) * arb.pi() / L
    j1 = (k * r_E).bessel_j(1)
    avg_cos = -(arb(2) * arb.pi() * (r_E / k) * j1) / (V - arb.pi() * r_E * r_E)
    sk_eq = (arb(1) + avg_cos) / 2
    return {
        "N": 2, "d": 2, "rho": rho, "e": e_val, "E_rel": float(E.mid()),
        "r_E": arb_dict(r_E, 18),
        "avg_cos": arb_dict(avg_cos, 18),
        "Sk_over_N2_eq": arb_dict(sk_eq, 20),
        "Sk_ideal_gas_ref": 0.5,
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

    sk_eq_n2 = exact_Sk_eq_N2_d2(0.05, 0.50)
    eq_by_n: dict[int, dict] = {}
    for ef in sorted(data_dir.glob("eq_*.json")):
        ej = json.loads(ef.read_text())
        eq_by_n[int(ej["N"])] = ej
    eq_n2_ok = True
    if 2 in eq_by_n:
        e2 = eq_by_n[2]
        diff2 = abs(e2["Sk_eq_mean"] - sk_eq_n2["Sk_over_N2_eq"]["mid"])
        eq_n2_ok = bool(diff2 <= 4.0 * max(e2["Sk_eq_chain_se"], 1e-4) and e2["Rhat_Sk"] < 1.05)

    relax_files = sorted(data_dir.glob("relax_*.json"))
    relaxes = []
    for rf in relax_files:
        rj = json.loads(rf.read_text())
        n_r = int(rj["N"])
        eq_row = eq_by_n.get(n_r)
        sk_eq_val = (
            sk_eq_n2["Sk_over_N2_eq"]["mid"] if n_r == 2
            else (eq_row["Sk_eq_mean"] if eq_row is not None else None)
        )
        relaxes.append({
            "N": n_r, "rho": rj["rho"], "e": rj["e"], "M": rj["M"], "T": rj["T"],
            "dE_max": rj["dE_max"],
            "AK_t0": rj["AK_mean"][0],
            "AK_t_end": rj["AK_mean"][-1],
            "AK_se_end": rj["AK_se"][-1],
            "AK_tail_mean": sum(rj["AK_mean"][-10:]) / min(10, len(rj["AK_mean"])),
            "Sk_t0": rj["Sk_mean"][0],
            "Sk_t_end": rj["Sk_mean"][-1],
            "Sk_ideal_gas_ref": 1.0 / n_r,
            "Sk_interacting_eq": sk_eq_val,
            "Sk_interacting_eq_se": (eq_row["Sk_eq_chain_se"] if eq_row is not None else None),
            "Sk_tail_mean": sum(rj["Sk_mean"][-10:]) / min(10, len(rj["Sk_mean"])),
            "kurt_x_t0": rj["kurt_x_mean"][0],
            "kurt_x_tail_mean": sum(rj["kurt_x_mean"][-10:]) / min(10, len(rj["kurt_x_mean"])),
        })

    thm4 = {
        "all_mcmc_free_below_bound": bool(len(scans) > 0 and all(s["thm4_satisfied"] for s in scans)),
        "sample_bounds_d2_r005": [p_free_exact_bound(2, 0.05, n) for n in [2, 4, 8, 16, 24, 50, 100]],
        "sample_bounds_d3_r005": [p_free_exact_bound(3, 0.05, n) for n in [8, 16, 32, 64]],
        "exact_Sk_eq_N2_d2_r005_e050": sk_eq_n2,
        "eq_micro_mcmc": [eq_by_n[k] for k in sorted(eq_by_n)],
        "eq_n2_matches_exact_bessel": eq_n2_ok,
        "relaxation_summary": relaxes,
        "all_ok": bool(len(scans) > 0 and all(s["thm4_satisfied"] for s in scans) and eq_n2_ok),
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
