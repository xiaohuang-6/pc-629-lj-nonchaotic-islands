// pc629_md.cpp -- Zero-dependency ISO C++17 symplectic MD, exact Hessian
// variational equations (MEGNO + Benettin MLE), exact microcanonical MCMC
// sampler, N=2 periodic-orbit finder / Poincare scan, and interacting
// bulk-relaxation simulator for PC-629 (C^infty finite-range Lennard-Jones gas).
//
// Compile: g++ -std=c++17 -O2 -Wall -Wextra -Werror pc629_md.cpp -o pc629_md
// (or -O3 for production Slurm sweeps; same IEEE-754 arithmetic)
//
// Potential (reduced units sigma = epsilon = m = 1):
//   phi_LJ(r) = 4 (r^{-12} - r^{-6})
//   S(u)      = 1 / (1 + exp(1/(1-u) - 1/u))   for u in (0, 1), C^infty smoothstep
//   phi(r)    = phi_LJ(r)                      for 0 < r <= r_s = 2.0
//             = phi_LJ(r) * S((r - r_s)/(r_c - r_s))  for r_s < r < r_c = 2.5
//             = 0                              for r >= r_c = 2.5
// Strictly C^infty(R^d \ {0}), compactly supported on [0, 2.5], exact LJ on (0, 2],
// strictly negative and strictly increasing on (2^(1/6), 2.5) (no spurious barrier),
// satisfies Ruelle stability and OpenAI (2026) Assumption 2.1.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr double kPi = 3.1415926535897932384626433832795;
constexpr double kRs = 2.0;
constexpr double kRc = 2.5;
constexpr double kRc2 = kRc * kRc;
constexpr double kInvW = 1.0 / (kRc - kRs);  // 2.0

// 4th-order Yoshida (1990) symplectic integrator coefficients
constexpr double kCbrt2 = 1.2599210498948731647672106072782;
constexpr double kY1 = 1.0 / (2.0 - kCbrt2);
constexpr double kY0 = -kCbrt2 * kY1;
constexpr std::array<double, 4> kYoshC = {0.5 * kY1, 0.5 * (kY0 + kY1), 0.5 * (kY0 + kY1), 0.5 * kY1};
constexpr std::array<double, 3> kYoshD = {kY1, kY0, kY1};

struct PotVal {
    double v;    // phi(r)
    double dv;   // phi'(r)
    double d2v;  // phi''(r)
};

inline void smoothstep_inf(double u, double& s, double& ds, double& d2s) {
    if (u <= 0.0) { s = 1.0; ds = 0.0; d2s = 0.0; return; }
    if (u >= 1.0) { s = 0.0; ds = 0.0; d2s = 0.0; return; }
    const double om = 1.0 - u;
    const double z = 1.0 / u - 1.0 / om;  // +inf at u=0, -inf at u=1
    if (z > 45.0) { s = 1.0; ds = 0.0; d2s = 0.0; return; }
    if (z < -45.0) { s = 0.0; ds = 0.0; d2s = 0.0; return; }
    const double ez = std::exp(-z);
    if (z >= 0.0) {
        s = 1.0 / (1.0 + ez);
    } else {
        const double ep = std::exp(z);
        s = ep / (1.0 + ep);
    }
    const double s1ms = s * (1.0 - s);
    const double u2 = u * u;
    const double om2 = om * om;
    const double gz = -(1.0 / u2 + 1.0 / om2);       // dz/du < 0
    const double g2z = 2.0 / (u2 * u) - 2.0 / (om2 * om);  // d2z/du2
    ds = s1ms * gz;
    d2s = ds * (1.0 - 2.0 * s) * gz + s1ms * g2z;
}

inline PotVal eval_pot(double r2) {
    if (r2 >= kRc2) return {0.0, 0.0, 0.0};
    const double r = std::sqrt(r2);
    const double invr = 1.0 / r;
    const double invr2 = 1.0 / r2;
    const double invr6 = invr2 * invr2 * invr2;
    const double invr12 = invr6 * invr6;
    const double vl = 4.0 * (invr12 - invr6);
    const double dvl = 4.0 * (-12.0 * invr12 + 6.0 * invr6) * invr;
    const double d2vl = 4.0 * (156.0 * invr12 - 42.0 * invr6) * invr2;
    if (r <= kRs) return {vl, dvl, d2vl};
    const double u = (r - kRs) * kInvW;
    double s = 0.0, ds = 0.0, d2s = 0.0;
    smoothstep_inf(u, s, ds, d2s);
    const double sr = ds * kInvW;
    const double s2r = d2s * kInvW * kInvW;
    return {
        vl * s,
        dvl * s + vl * sr,
        d2vl * s + 2.0 * dvl * sr + vl * s2r
    };
}

// Fast value-only potential for MCMC
inline double eval_pot_v(double r2) {
    if (r2 >= kRc2) return 0.0;
    const double invr2 = 1.0 / r2;
    const double invr6 = invr2 * invr2 * invr2;
    const double vl = 4.0 * (invr6 * invr6 - invr6);
    if (r2 <= kRs * kRs) return vl;
    const double r = std::sqrt(r2);
    const double u = (r - kRs) * kInvW;
    if (u <= 0.0) return vl;
    if (u >= 1.0) return 0.0;
    const double z = 1.0 / u - 1.0 / (1.0 - u);
    if (z > 45.0) return vl;
    if (z < -45.0) return 0.0;
    const double s = (z >= 0.0) ? (1.0 / (1.0 + std::exp(-z)))
                                : (std::exp(z) / (1.0 + std::exp(z)));
    return vl * s;
}

inline double min_image(double dx, double L, double invL) {
    return dx - L * std::rint(dx * invL);
}

inline double wrap_pos(double x, double L) {
    double r = std::fmod(x, L);
    if (r < 0.0) r += L;
    return r;
}

struct SystemState {
    int d = 2;
    int N = 2;
    double L = 1.0;
    double invL = 1.0;
    std::vector<double> q;   // N * d
    std::vector<double> p;   // N * d
    std::vector<double> dq;  // N * d
    std::vector<double> dp;  // N * d
    std::vector<double> f;   // N * d
    std::vector<double> df;  // N * d
    double U = 0.0;
    bool hard_overlap = false;

    void resize(int dim, int n, double boxL) {
        d = dim; N = n; L = boxL; invL = 1.0 / boxL;
        q.assign(N * d, 0.0);
        p.assign(N * d, 0.0);
        dq.assign(N * d, 0.0);
        dp.assign(N * d, 0.0);
        f.assign(N * d, 0.0);
        df.assign(N * d, 0.0);
        U = 0.0;
        hard_overlap = false;
    }

    double kinetic() const {
        double K = 0.0;
        for (double pi : p) K += pi * pi;
        return 0.5 * K;
    }

    double total_energy() const { return kinetic() + U; }

    double momentum_norm() const {
        double s2 = 0.0;
        for (int a = 0; a < d; ++a) {
            double pa = 0.0;
            for (int i = 0; i < N; ++i) pa += p[i * d + a];
            s2 += pa * pa;
        }
        return std::sqrt(s2);
    }

    void compute_forces_and_tangent(bool with_tangent) {
        std::fill(f.begin(), f.end(), 0.0);
        if (with_tangent) std::fill(df.begin(), df.end(), 0.0);
        U = 0.0;
        hard_overlap = false;
        double dr[3], ddr[3];
        for (int i = 0; i < N; ++i) {
            const int io = i * d;
            for (int j = i + 1; j < N; ++j) {
                const int jo = j * d;
                double r2 = 0.0;
                for (int a = 0; a < d; ++a) {
                    dr[a] = min_image(q[io + a] - q[jo + a], L, invL);
                    r2 += dr[a] * dr[a];
                }
                if (r2 >= kRc2) continue;
                if (r2 < 1e-12) { hard_overlap = true; return; }
                const PotVal pv = eval_pot(r2);
                U += pv.v;
                const double r = std::sqrt(r2);
                const double invr = 1.0 / r;
                const double A = pv.dv * invr;  // phi'(r)/r
                for (int a = 0; a < d; ++a) {
                    const double fa = -A * dr[a];
                    f[io + a] += fa;
                    f[jo + a] -= fa;
                }
                if (with_tangent) {
                    const double B = (pv.d2v - A) / r2;
                    double rdotdr = 0.0;
                    for (int a = 0; a < d; ++a) {
                        ddr[a] = dq[io + a] - dq[jo + a];
                        rdotdr += dr[a] * ddr[a];
                    }
                    for (int a = 0; a < d; ++a) {
                        const double dfa = -(A * ddr[a] + B * rdotdr * dr[a]);
                        df[io + a] += dfa;
                        df[jo + a] -= dfa;
                    }
                }
            }
        }
    }

    double compute_U_only() const {
        double u = 0.0;
        for (int i = 0; i < N; ++i) {
            const int io = i * d;
            for (int j = i + 1; j < N; ++j) {
                const int jo = j * d;
                double r2 = 0.0;
                for (int a = 0; a < d; ++a) {
                    const double dx = min_image(q[io + a] - q[jo + a], L, invL);
                    r2 += dx * dx;
                }
                if (r2 >= kRc2) continue;
                if (r2 < 0.04) return 1e300;  // phi(0.2) > 9.7e8, unreachable at e <= 10
                u += eval_pot_v(r2);
            }
        }
        return u;
    }

    double compute_particle_U(int i, const double* qi) const {
        double u = 0.0;
        for (int j = 0; j < N; ++j) {
            if (j == i) continue;
            const int jo = j * d;
            double r2 = 0.0;
            for (int a = 0; a < d; ++a) {
                const double dx = min_image(qi[a] - q[jo + a], L, invL);
                r2 += dx * dx;
            }
            if (r2 >= kRc2) continue;
            if (r2 < 0.04) return 1e300;
            u += eval_pot_v(r2);
        }
        return u;
    }

    void count_pairs(int& n_int, int& n_bound) const {
        n_int = 0; n_bound = 0;
        for (int i = 0; i < N; ++i) {
            const int io = i * d;
            for (int j = i + 1; j < N; ++j) {
                const int jo = j * d;
                double r2 = 0.0, vrel2 = 0.0;
                for (int a = 0; a < d; ++a) {
                    const double dx = min_image(q[io + a] - q[jo + a], L, invL);
                    const double dv = p[io + a] - p[jo + a];
                    r2 += dx * dx;
                    vrel2 += dv * dv;
                }
                if (r2 < kRc2) {
                    ++n_int;
                    const double v = eval_pot_v(r2);
                    if (0.25 * vrel2 + v < 0.0) ++n_bound;  // reduced mass mu = 1/2
                }
            }
        }
    }

    void yoshida_step(double dt, bool with_tangent) {
        // Position-Verlet / Kick-Drift-Kick 4th-order Yoshida:
        //   c0 K, d0 D, c1 K, d1 D, c2 K, d2 D, c3 K
        // Wait: caller must have up-to-date f (and df) before the step if using D-K-D.
        // Here we use Kick-Drift-Kick? Actually D-K-D with 3 kicks is cheaper:
        //   Drift(c0*dt), Kick(d0*dt), Drift(c1*dt), Kick(d1*dt), Drift(c2*dt), Kick(d2*dt), Drift(c3*dt)
        const int sz = N * d;
        for (int k = 0; k < 3; ++k) {
            const double cd = kYoshC[k] * dt;
            for (int m = 0; m < sz; ++m) q[m] += cd * p[m];
            if (with_tangent) {
                for (int m = 0; m < sz; ++m) dq[m] += cd * dp[m];
            }
            compute_forces_and_tangent(with_tangent);
            if (hard_overlap) return;
            const double ck = kYoshD[k] * dt;
            for (int m = 0; m < sz; ++m) p[m] += ck * f[m];
            if (with_tangent) {
                for (int m = 0; m < sz; ++m) dp[m] += ck * df[m];
            }
        }
        const double cd = kYoshC[3] * dt;
        for (int m = 0; m < sz; ++m) q[m] += cd * p[m];
        if (with_tangent) {
            for (int m = 0; m < sz; ++m) dq[m] += cd * dp[m];
        }
        for (int m = 0; m < sz; ++m) q[m] = wrap_pos(q[m], L);
    }

    double tangent_norm() const {
        double s2 = 0.0;
        for (double x : dq) s2 += x * x;
        for (double x : dp) s2 += x * x;
        return std::sqrt(s2);
    }

    void project_tangent_zero_cm() {
        for (int a = 0; a < d; ++a) {
            double sq = 0.0, sp = 0.0;
            for (int i = 0; i < N; ++i) {
                sq += dq[i * d + a];
                sp += dp[i * d + a];
            }
            sq /= N; sp /= N;
            for (int i = 0; i < N; ++i) {
                dq[i * d + a] -= sq;
                dp[i * d + a] -= sp;
            }
        }
    }

    void normalize_tangent(double nrm) {
        if (nrm <= 0.0) return;
        const double inv = 1.0 / nrm;
        for (double& x : dq) x *= inv;
        for (double& x : dp) x *= inv;
    }

    void init_random_tangent(std::mt19937_64& rng) {
        std::normal_distribution<double> nd(0.0, 1.0);
        const int sz = N * d;
        for (int m = 0; m < sz; ++m) { dq[m] = nd(rng); dp[m] = nd(rng); }
        project_tangent_zero_cm();
        // Project orthogonal to grad H = (-f, p) so we stay inside the energy surface
        compute_forces_and_tangent(false);
        double gh2 = 0.0, dot = 0.0;
        for (int m = 0; m < sz; ++m) {
            const double gx = -f[m];
            const double gp = p[m];
            gh2 += gx * gx + gp * gp;
            dot += gx * dq[m] + gp * dp[m];
        }
        if (gh2 > 1e-20) {
            const double alpha = dot / gh2;
            for (int m = 0; m < sz; ++m) {
                dq[m] -= alpha * (-f[m]);
                dp[m] -= alpha * p[m];
            }
        }
        project_tangent_zero_cm();
        normalize_tangent(tangent_norm());
    }

    void sample_momenta_exact(double K, std::mt19937_64& rng) {
        std::normal_distribution<double> nd(0.0, 1.0);
        const int sz = N * d;
        for (int m = 0; m < sz; ++m) p[m] = nd(rng);
        for (int a = 0; a < d; ++a) {
            double mean = 0.0;
            for (int i = 0; i < N; ++i) mean += p[i * d + a];
            mean /= N;
            for (int i = 0; i < N; ++i) p[i * d + a] -= mean;
        }
        double cur = kinetic();
        const double sc = std::sqrt(K / cur);
        for (int m = 0; m < sz; ++m) p[m] *= sc;
    }
};

// Initialize valid low-overlap configuration on a jittered grid
void init_lattice_config(SystemState& st, double E_tot, std::mt19937_64& rng) {
    const int d = st.d, N = st.N;
    const double L = st.L;
    int side = 1;
    while (std::pow(side, d) < N) ++side;
    const double h = L / side;
    std::uniform_real_distribution<double> u01(-0.08 * h, 0.08 * h);
    int idx = 0;
    for (int i = 0; i < N; ++i) {
        int tmp = idx++;
        for (int a = 0; a < d; ++a) {
            int c = tmp % side;
            tmp /= side;
            st.q[i * d + a] = wrap_pos((c + 0.5) * h + u01(rng), L);
        }
    }
    double U = st.compute_U_only();
    for (int trial = 0; trial < 2000 && U >= E_tot; ++trial) {
        for (int m = 0; m < N * d; ++m) st.q[m] = std::uniform_real_distribution<double>(0.0, L)(rng);
        U = st.compute_U_only();
    }
    if (U >= E_tot) {
        // Guaranteed separated lattice fallback
        idx = 0;
        for (int i = 0; i < N; ++i) {
            int tmp = idx++;
            for (int a = 0; a < d; ++a) {
                int c = tmp % side;
                tmp /= side;
                st.q[i * d + a] = (c + 0.5) * h;
            }
        }
        U = st.compute_U_only();
    }
    st.U = U;
}

// One MCMC sweep on exact microcanonical configuration marginal:
//   pi(q) propto (E_tot - U(q))^{alpha} * 1_{U(q) < E_tot}
// where alpha = d*(N-1)/2 - 1.
int mcmc_sweep(SystemState& st, double E_tot, double alpha, double step_loc,
               double p_global, std::mt19937_64& rng, double& U_cur) {
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::normal_distribution<double> nd(0.0, 1.0);
    int acc = 0;
    double qnew[3], qold[3];
    for (int k = 0; k < st.N; ++k) {
        const int i = static_cast<int>(u01(rng) * st.N);
        const int io = i * st.d;
        for (int a = 0; a < st.d; ++a) qold[a] = st.q[io + a];
        const double ui_old = st.compute_particle_U(i, qold);
        if (u01(rng) < p_global) {
            for (int a = 0; a < st.d; ++a) qnew[a] = u01(rng) * st.L;
        } else {
            for (int a = 0; a < st.d; ++a) qnew[a] = wrap_pos(qold[a] + step_loc * nd(rng), st.L);
        }
        const double ui_new = st.compute_particle_U(i, qnew);
        if (ui_new > 1e200) continue;
        const double U_prop = U_cur - ui_old + ui_new;
        if (U_prop >= E_tot) continue;
        const double K_old = E_tot - U_cur;
        const double K_new = E_tot - U_prop;
        const double log_acc = alpha * std::log(K_new / K_old);
        if (log_acc >= 0.0 || std::log(u01(rng)) < log_acc) {
            for (int a = 0; a < st.d; ++a) st.q[io + a] = qnew[a];
            U_cur = U_prop;
            ++acc;
        }
    }
    return acc;
}

struct TrajResult {
    std::array<double, 4> Ybar{};
    std::array<double, 4> lam{};
    double dE_max = 0.0;
    double dP_max = 0.0;
    double U0_per_N = 0.0;
    int n_int0 = 0;
    int n_bound0 = 0;
    bool failed = false;
};

TrajResult integrate_megno(SystemState st, double T, double dt, double E_tot) {
    TrajResult res;
    const int nsteps = static_cast<int>(std::llround(T / dt));
    const std::array<int, 4> ckpts = {nsteps / 8, nsteps / 4, nsteps / 2, nsteps};
    int ci = 0;
    st.compute_forces_and_tangent(false);
    res.U0_per_N = st.U / st.N;
    st.count_pairs(res.n_int0, res.n_bound0);
    const double E0 = st.total_energy();
    double sum_g = 0.0;
    double sum_tg = 0.0;
    double sum_Y = 0.0;
    int reorth = 0;
    for (int step = 1; step <= nsteps; ++step) {
        st.yoshida_step(dt, true);
        if (st.hard_overlap) { res.failed = true; return res; }
        const double nrm = st.tangent_norm();
        if (!std::isfinite(nrm) || nrm <= 0.0) { res.failed = true; return res; }
        const double g = std::log(nrm);
        const double t_mid = (step - 0.5) * dt;
        const double t_now = step * dt;
        sum_g += g;
        sum_tg += t_mid * g;
        const double Y = (2.0 / t_now) * sum_tg;
        sum_Y += Y;
        st.normalize_tangent(nrm);
        if (++reorth >= 200) {
            st.project_tangent_zero_cm();
            st.normalize_tangent(st.tangent_norm());
            reorth = 0;
        }
        if (step % 500 == 0 || step == nsteps) {
            st.compute_forces_and_tangent(false);
            const double dE = std::fabs(st.total_energy() - E0);
            if (dE > res.dE_max) res.dE_max = dE;
            const double dP = st.momentum_norm();
            if (dP > res.dP_max) res.dP_max = dP;
        }
        if (ci < 4 && step == ckpts[ci]) {
            res.Ybar[ci] = sum_Y / step;
            res.lam[ci] = sum_g / t_now;
            ++ci;
        }
    }
    if (std::fabs(E0 - E_tot) > 1e-8 * (1.0 + std::fabs(E_tot))) res.failed = true;
    return res;
}

double wilson_lo(int k, int n, double z = 1.959963984540054) {
    if (n == 0) return 0.0;
    const double p = static_cast<double>(k) / n;
    const double z2 = z * z;
    const double denom = 1.0 + z2 / n;
    const double ctr = p + z2 / (2.0 * n);
    const double rad = z * std::sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n));
    return std::max(0.0, (ctr - rad) / denom);
}

double wilson_hi(int k, int n, double z = 1.959963984540054) {
    if (n == 0) return 1.0;
    const double p = static_cast<double>(k) / n;
    const double z2 = z * z;
    const double denom = 1.0 + z2 / n;
    const double ctr = p + z2 / (2.0 * n);
    const double rad = z * std::sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n));
    return std::min(1.0, (ctr + rad) / denom);
}

// ---------------------------------------------------------------------------
// 2D relative-coordinate (mu = 1/2) scattering integrator for N=2 orbit check
//   H_rel(x, y, px, py) = px^2 + py^2 + phi(sqrt(x^2 + y^2)) = E
//   x' = 2 px,  y' = 2 py,  px' = -dphi/dr * x/r,  py' = -dphi/dr * y/r
// ---------------------------------------------------------------------------
struct RelState {
    double x, y, px, py;
    // 4x4 variational matrix stored row-major: cols are initial (dx, dy, dpx, dpy)
    std::array<double, 16> M;
};

inline void rel_accel_hess(double x, double y, double& fx, double& fy,
                           double& hxx, double& hxy, double& hyy) {
    const double r2 = x * x + y * y;
    if (r2 >= kRc2) {
        fx = fy = hxx = hxy = hyy = 0.0;
        return;
    }
    const PotVal pv = eval_pot(r2);
    const double r = std::sqrt(r2);
    const double A = pv.dv / r;
    const double B = (pv.d2v - A) / r2;
    fx = -A * x;
    fy = -A * y;
    hxx = -(A + B * x * x);
    hxy = -(B * x * y);
    hyy = -(A + B * y * y);
}

void rel_yoshida_step(RelState& s, double dt) {
    for (int k = 0; k < 3; ++k) {
        const double cd = 2.0 * kYoshC[k] * dt;
        s.x += cd * s.px;
        s.y += cd * s.py;
        for (int c = 0; c < 4; ++c) {
            s.M[0 * 4 + c] += cd * s.M[2 * 4 + c];
            s.M[1 * 4 + c] += cd * s.M[3 * 4 + c];
        }
        double fx, fy, hxx, hxy, hyy;
        rel_accel_hess(s.x, s.y, fx, fy, hxx, hxy, hyy);
        const double ck = kYoshD[k] * dt;
        s.px += ck * fx;
        s.py += ck * fy;
        for (int c = 0; c < 4; ++c) {
            const double dx = s.M[0 * 4 + c];
            const double dy = s.M[1 * 4 + c];
            s.M[2 * 4 + c] += ck * (hxx * dx + hxy * dy);
            s.M[3 * 4 + c] += ck * (hxy * dx + hyy * dy);
        }
    }
    const double cd = 2.0 * kYoshC[3] * dt;
    s.x += cd * s.px;
    s.y += cd * s.py;
    for (int c = 0; c < 4; ++c) {
        s.M[0 * 4 + c] += cd * s.M[2 * 4 + c];
        s.M[1 * 4 + c] += cd * s.M[3 * 4 + c];
    }
}

// Integrate single scattering event starting at (-sqrt(rc^2 - b^2), b) moving +x
// until exiting |r| = rc; returns deflection angle Theta and exact 2x2 reduced
// asymptotic Poincare map in (db, dalpha) plus full 4x4 check.
struct ScatResult {
    double theta = 0.0;
    double th_err = 0.0;
    double dE = 0.0;
    double symp_err = 0.0;
    double dtheta_db = 0.0;
    double dbout_db = 0.0;
    double dbout_da = 0.0;
    double daout_da = 0.0;
    double t_scat = 0.0;
    double r_min = 1e9;
};

ScatResult integrate_scattering_2d(double E, double b, double dt = 1e-4) {
    ScatResult out;
    const double x0 = -std::sqrt(kRc2 - b * b);
    const double p0 = std::sqrt(E);
    RelState s{x0, b, p0, 0.0, {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1}};
    double t = 0.0;
    double rmin = kRc;
    const double dt_max = 100.0;
    while (t < dt_max) {
        rel_yoshida_step(s, dt);
        t += dt;
        const double r = std::hypot(s.x, s.y);
        if (r < rmin) rmin = r;
        if (r >= kRc && t > 1e-3 && (s.x * s.px + s.y * s.py) > 0.0) break;
    }
    // Backtrack exactly to r = rc by linear free flight? It is already free outside rc!
    const double E_end = s.px * s.px + s.py * s.py;
    out.dE = std::fabs(E_end - E);
    out.t_scat = t;
    out.r_min = rmin;
    const double theta = std::atan2(s.py, s.px);
    out.theta = theta;
    // Check symplecticity M^T J M = J
    auto J = [](int a, int b_) -> double {
        if (a + 2 == b_) return 1.0;
        if (b_ + 2 == a) return -1.0;
        return 0.0;
    };
    double serr = 0.0;
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            double v = 0.0;
            for (int r = 0; r < 4; ++r)
                for (int c = 0; c < 4; ++c)
                    v += s.M[r * 4 + i] * J(r, c) * s.M[c * 4 + j];
            serr = std::max(serr, std::fabs(v - J(i, j)));
        }
    }
    out.symp_err = serr;
    // Asymptotic outgoing signed impact parameter and angle for initial variations:
    //   delta_b_in:     (dx, dy, dpx, dpy) = (0, 1, 0, 0)
    //   delta_alpha_in: (dx, dy, dpx, dpy) = (b, x0, 0, p0) [rotate incoming ray about origin]
    // Outgoing asymptotic ray: x(s) = s cos(theta) - b_out sin(theta), y(s) = s sin(theta) + b_out cos(theta)
    // Wait: b_out = -x sin(theta) + y cos(theta)  (check: at theta=0, b_out = y = b; at theta=-pi/2, b_out = x = +b!)
    // Exact differential:
    //   d(theta) = (-sin(theta) * dpx + cos(theta) * dpy) / p0
    //   d(b_out) = -sin(theta) * dx + cos(theta) * dy - (x cos(theta) + y sin(theta)) * d(theta)
    const double ct = std::cos(theta), st = std::sin(theta);
    const double s_out = s.x * ct + s.y * st;
    auto map_col = [&](double v0, double v1, double v2, double v3, double& db_o, double& da_o) {
        double dx = 0, dy = 0, dpx = 0, dpy = 0;
        const std::array<double, 4> v = {v0, v1, v2, v3};
        for (int c = 0; c < 4; ++c) {
            dx  += s.M[0 * 4 + c] * v[c];
            dy  += s.M[1 * 4 + c] * v[c];
            dpx += s.M[2 * 4 + c] * v[c];
            dpy += s.M[3 * 4 + c] * v[c];
        }
        da_o = (-st * dpx + ct * dpy) / p0;
        db_o = -st * dx + ct * dy - s_out * da_o;
    };
    map_col(0.0, 1.0, 0.0, 0.0, out.dbout_db, out.dtheta_db);
    // Pure rotation around origin at fixed b=b_in: delta(x,y) = (-y, x) = (-b, x0), delta(px,py) = (0, p0)
    map_col(-b, x0, 0.0, p0, out.dbout_da, out.daout_da);
    return out;
}

int cmd_selftest() {
    std::cout << std::setprecision(12);
    // 1. Potential continuity at r=2 and r=2.5
    double max_disc = 0.0;
    for (double r0 : {2.0, 2.5}) {
        double eps = 1e-6;
        PotVal m = eval_pot((r0 - eps) * (r0 - eps));
        PotVal p = eval_pot((r0 + eps) * (r0 + eps));
        max_disc = std::max(max_disc, std::fabs(p.v - m.v));
        max_disc = std::max(max_disc, std::fabs(p.dv - m.dv));
        max_disc = std::max(max_disc, std::fabs(p.d2v - m.d2v));
    }
    // Check strict monotonicity on (2^(1/6), 2.45] and nonnegativity on (2.45, 2.5)
    bool mono = true;
    for (int i = 1; i < 1000; ++i) {
        double r = 1.13 + (2.45 - 1.13) * i / 1000.0;
        if (eval_pot(r * r).dv <= 0.0) mono = false;
    }
    for (int i = 0; i < 200; ++i) {
        double r = 2.45 + (2.5 - 2.45) * i / 200.0;
        if (eval_pot(r * r).dv < 0.0 || eval_pot(r * r).v > 0.0) mono = false;
    }
    // 2. Analytic force & Hessian vs finite differences
    double h_err = 0.0;
    for (double r : {0.95, 1.3, 1.8, 2.05, 2.25, 2.45}) {
        double h = 1e-6;
        PotVal pv = eval_pot(r * r);
        double fdn = (eval_pot((r + h) * (r + h)).v - eval_pot((r - h) * (r - h)).v) / (2.0 * h);
        double hdn = (eval_pot((r + h) * (r + h)).dv - eval_pot((r - h) * (r - h)).dv) / (2.0 * h);
        h_err = std::max(h_err, std::fabs(pv.dv - fdn));
        h_err = std::max(h_err, std::fabs(pv.d2v - hdn));
    }
    // 3. Yoshida 4th-order energy scaling on smooth eccentric bound N=2 orbit
    SystemState sy;
    sy.resize(2, 2, 10.0);
    sy.q = {5.0, 5.0, 6.2, 5.0};
    sy.compute_forces_and_tangent(false);
    double Ky = -0.3 - sy.U;
    double py_init = std::sqrt(Ky);
    sy.p = {0.0, py_init * 0.7, 0.0, -py_init * 0.7};
    double E_y = sy.total_energy();
    std::mt19937_64 rng(42);
    sy.init_random_tangent(rng);
    auto r1 = integrate_megno(sy, 20.0, 0.02, E_y);
    auto r2 = integrate_megno(sy, 20.0, 0.01, E_y);
    double order_ratio = r1.dE_max / std::max(r2.dE_max, 1e-18);

    // 4. Bound integrable pair (N=2, E=-0.3) -> MEGNO Ybar -> 2.0
    auto rb = integrate_megno(sy, 400.0, 0.005, E_y);

    // 5. Scattering symplecticity & analytical Jacobian check
    auto sc = integrate_scattering_2d(1.5, 1.55, 1e-4);
    auto scp = integrate_scattering_2d(1.5, 1.55 + 1e-6, 1e-4);
    auto scm = integrate_scattering_2d(1.5, 1.55 - 1e-6, 1e-4);
    double fd_thp = (scp.theta - scm.theta) / 2e-6;
    double thp_err = std::fabs(sc.dtheta_db - fd_thp);

    std::cout << "{"
              << "\"pot_disc_1e6\":" << max_disc
              << ",\"monotone_well\":" << (mono ? "true" : "false")
              << ",\"hess_fd_err\":" << h_err
              << ",\"yoshida_dE_dt01\":" << r1.dE_max
              << ",\"yoshida_dE_dt005\":" << r2.dE_max
              << ",\"yoshida_order_ratio\":" << order_ratio
              << ",\"yoshida_dP_max\":" << r2.dP_max
              << ",\"bound_N2_Ybar_400\":" << rb.Ybar[3]
              << ",\"bound_N2_lam_400\":" << rb.lam[3]
              << ",\"scat_symp_err\":" << sc.symp_err
              << ",\"scat_dE\":" << sc.dE
              << ",\"scat_dtheta_db_var\":" << sc.dtheta_db
              << ",\"scat_dtheta_db_fd\":" << fd_thp
              << ",\"scat_dtheta_db_err\":" << thp_err
              << ",\"scat_dbout_db\":" << sc.dbout_db
              << ",\"scat_dbout_da\":" << sc.dbout_da
              << ",\"scat_daout_da\":" << sc.daout_da
              << "}\n";
    return (mono && h_err < 1e-6 && sc.symp_err < 1e-10 && thp_err < 1e-5) ? 0 : 1;
}

// Find exact rainbow periodic-4 (Theta = -pi/2) and periodic-2 (Theta = -pi) orbits
// on T_L^2 at rho = 0.05 (L = sqrt(40)) using exact 4D symplectic integration!
int cmd_find_orbit(const std::string& out_path, double rho) {
    const double L = std::sqrt(2.0 / rho);
    std::ofstream ofs(out_path);
    ofs << std::setprecision(15);
    ofs << "{\n  \"rho\": " << rho << ", \"L\": " << L << ",\n  \"scan_p4\": [\n";
    bool first = true;
    // Scan E around the -pi/2 rainbow threshold [1.45, 1.56]
    for (double E = 1.48; E <= 1.565 + 1e-9; E += 0.005) {
        // Find minimum of Theta(E, b) over b in [1.45, 1.62]
        double b_min = 1.53, th_min = 1e9;
        for (double b = 1.46; b <= 1.62; b += 0.002) {
            double th = integrate_scattering_2d(E, b, 5e-4).theta;
            if (th < th_min) { th_min = th; b_min = b; }
        }
        // Refine minimum
        double lo = b_min - 0.004, hi = b_min + 0.004;
        for (int it = 0; it < 20; ++it) {
            double m1 = lo + (hi - lo) / 3.0;
            double m2 = hi - (hi - lo) / 3.0;
            if (integrate_scattering_2d(E, m1, 2e-4).theta < integrate_scattering_2d(E, m2, 2e-4).theta) hi = m2;
            else lo = m1;
        }
        b_min = 0.5 * (lo + hi);
        auto sm = integrate_scattering_2d(E, b_min, 1e-4);
        if (!first) ofs << ",\n";
        first = false;
        ofs << "    {\"E\":" << E << ",\"b_rain\":" << b_min
            << ",\"theta_rain\":" << sm.theta
            << ",\"theta_rain_deg\":" << sm.theta * 180.0 / kPi;
        // If th_min < -pi/2, solve both roots Theta = -pi/2
        if (sm.theta < -0.5 * kPi) {
            double roots_b[2] = {0, 0}, roots_thp[2] = {0, 0}, roots_tr1[2] = {0, 0};
            double roots_tr4[2] = {0, 0};
            for (int side = 0; side < 2; ++side) {
                double a = (side == 0) ? 1.42 : b_min;
                double c = (side == 0) ? b_min : 1.72;
                double fa = integrate_scattering_2d(E, a, 2e-4).theta + 0.5 * kPi;
                for (int it = 0; it < 40; ++it) {
                    double mid = 0.5 * (a + c);
                    double fm = integrate_scattering_2d(E, mid, 1e-4).theta + 0.5 * kPi;
                    if (fa * fm <= 0.0) c = mid;
                    else { a = mid; fa = fm; }
                }
                double br = 0.5 * (a + c);
                auto sr = integrate_scattering_2d(E, br, 1e-4);
                roots_b[side] = br;
                roots_thp[side] = sr.dtheta_db;
                // Exact 1-step transfer matrix in (db, da) between consecutive scatterers
                // Free flight L along straight leg: (db, da) -> (db + L*da, da)
                // Scattering: (db, da) -> (db, da + Theta'*db)  [verify orientation!]
                // For CW diamond: incoming (1,0) at y=+b deflects to (0,-1) at x=+b.
                // Shift +db: outgoing line x = b+db, relative to (0,-L) moving down (0,-1),
                // perpendicular offset to RIGHT of ray is +(b+db) -> sign = +1!
                // Angle +da: outgoing ray tilts CCW by +da -> hits y=-L at x = b + L*da -> sign = +1!
                // So M1 = [[1, 0], [Theta', 1]] * [[1, L], [0, 1]] => Tr(M1) = 2 + L*Theta'
                // Wait: verify sign by integrating the FULL 4-leg orbit directly!
                roots_tr1[side] = 2.0 + L * sr.dtheta_db;
                double tr1 = roots_tr1[side];
                double tr2 = tr1 * tr1 - 2.0;
                roots_tr4[side] = tr2 * tr2 - 2.0;
            }
            ofs << ",\"b_lo\":" << roots_b[0] << ",\"thp_lo\":" << roots_thp[0]
                << ",\"tr1_lo\":" << roots_tr1[0] << ",\"tr4_lo\":" << roots_tr4[0]
                << ",\"b_hi\":" << roots_b[1] << ",\"thp_hi\":" << roots_thp[1]
                << ",\"tr1_hi\":" << roots_tr1[1] << ",\"tr4_hi\":" << roots_tr4[1];
        }
        ofs << "}";
    }
    ofs << "\n  ],\n";

    // Now scan full 4-leg trajectory around the best elliptic period-4 orbit!
    // Use the exact value where Theta_rain is just below -pi/2 so Tr(M1) in (-2, 2)
    double E_lo = 1.50, E_hi = 1.56;
    for (int it = 0; it < 30; ++it) {
        double Em = 0.5 * (E_lo + E_hi);
        double thm = 1e9;
        for (double b = 1.49; b <= 1.58; b += 0.002) {
            double th = integrate_scattering_2d(Em, b, 2e-4).theta;
            if (th < thm) thm = th;
        }
        if (thm < -0.5 * kPi) E_lo = Em;
        else E_hi = Em;
    }
    double E_rain = E_lo;
    ofs << "  \"E_rain_p4_approx\": " << E_rain << ",\n  \"elliptic_candidates\": [\n";
    first = true;
    for (int k = 1; k <= 12; ++k) {
        double E = E_rain - 0.0001 * k * k;
        // Find rainbow min
        double bm = 1.53, thm = 1e9;
        for (double b = 1.49; b <= 1.57; b += 0.001) {
            double th = integrate_scattering_2d(E, b, 2e-4).theta;
            if (th < thm) { thm = th; bm = b; }
        }
        if (thm >= -0.5 * kPi) continue;
        // Solve left root (where Theta' < 0!)
        double a = 1.44, c = bm;
        double fa = integrate_scattering_2d(E, a, 2e-4).theta + 0.5 * kPi;
        for (int it = 0; it < 45; ++it) {
            double mid = 0.5 * (a + c);
            double fm = integrate_scattering_2d(E, mid, 5e-5).theta + 0.5 * kPi;
            if (fa * fm <= 0.0) c = mid;
            else { a = mid; fa = fm; }
        }
        double b0 = 0.5 * (a + c);
        auto s0 = integrate_scattering_2d(E, b0, 5e-5);
        // Verify FULL 4-leg trajectory in periodic torus T_L^2!
        SystemState st;
        st.resize(2, 2, L);
        // Particle 1 - Particle 2 = r = (-L/2, b0) (put p2 at (0,0), p1 at (L/2, b0))
        // Start relative pos at (-L/2, b0), p_rel = (sqrt(E), 0), so p1 = (+sqrt(E)/2, 0), p2 = (-sqrt(E)/2, 0)
        // Wait: in RelState with mu=1/2, dr/dt = 2 p_rel, so v_rel = 2 sqrt(E), v1 = +sqrt(E), v2 = -sqrt(E)!
        const double p0 = std::sqrt(E);
        RelState rs{-0.5 * L, b0, p0, 0.0, {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1}};
        // Integrate on torus T_L^2 with minimum image around nearest lattice point
        double t = 0.0, dt = 5e-5;
        int legs = 0;
        // Track exact Poincare map via 4 crossings:
        // Leg 1: (0,0) turns (+1,0)->(0,-1), exits to (0,-L) crossing y=-L/2
        // Actually wrap (x,y) into [-L/2, L/2)^2 after each leg crossing, rotate (x,y,px,py) by +pi/2!
        // Simpler: integrate on unbounded lattice L*Z^2 using minimum image to nearest integer multiple of L!
        auto min_img_L = [&](double z) { return z - L * std::rint(z / L); };
        double dE4 = 0.0;
        while (legs < 4 && t < 50.0) {
            for (int kk = 0; kk < 3; ++kk) {
                const double cd = 2.0 * kYoshC[kk] * dt;
                rs.x += cd * rs.px; rs.y += cd * rs.py;
                for (int cc = 0; cc < 4; ++cc) {
                    rs.M[0 * 4 + cc] += cd * rs.M[2 * 4 + cc];
                    rs.M[1 * 4 + cc] += cd * rs.M[3 * 4 + cc];
                }
                double fx, fy, hxx, hxy, hyy;
                rel_accel_hess(min_img_L(rs.x), min_img_L(rs.y), fx, fy, hxx, hxy, hyy);
                const double ck = kYoshD[kk] * dt;
                rs.px += ck * fx; rs.py += ck * fy;
                for (int cc = 0; cc < 4; ++cc) {
                    const double dx = rs.M[0 * 4 + cc];
                    const double dy = rs.M[1 * 4 + cc];
                    rs.M[2 * 4 + cc] += ck * (hxx * dx + hxy * dy);
                    rs.M[3 * 4 + cc] += ck * (hxy * dx + hyy * dy);
                }
            }
            const double cd = 2.0 * kYoshC[3] * dt;
            rs.x += cd * rs.px; rs.y += cd * rs.py;
            for (int cc = 0; cc < 4; ++cc) {
                rs.M[0 * 4 + cc] += cd * rs.M[2 * 4 + cc];
                rs.M[1 * 4 + cc] += cd * rs.M[3 * 4 + cc];
            }
            t += dt;
            if (rs.x >= -0.5 * L && rs.y <= -0.5 * L && legs == 0) ++legs;
            if (legs == 1 && rs.x <= -0.5 * L && rs.y <= -0.5 * L) ++legs;
            if (legs == 2 && rs.x <= -0.5 * L && rs.y >= -0.5 * L) ++legs;
            if (legs == 3 && rs.x >= -0.5 * L && rs.px > 0.0) { ++legs; break; }
        }
        // Backtrack exact crossing x = -L/2
        const double s_back = (rs.x - (-0.5 * L)) / (2.0 * rs.px);
        rs.x -= 2.0 * rs.px * s_back;
        rs.y -= 2.0 * rs.py * s_back;
        t -= s_back;
        for (int cc = 0; cc < 4; ++cc) {
            rs.M[0 * 4 + cc] -= 2.0 * s_back * rs.M[2 * 4 + cc];
            rs.M[1 * 4 + cc] -= 2.0 * s_back * rs.M[3 * 4 + cc];
        }
        // Return map on section x = -L/2 in (y, py) at fixed energy E (px = sqrt(E - py^2)):
        //   vary y (col 1) and py (col 3) with dx = 0, dpx = 0 (at py=0, dpx/dpy = 0!).
        // Subtract flow vector (2*px, 2*py, 0, 0) * (dx_out / (2*px)) to project onto x = -L/2!
        auto proj = [&](int col, double& dy_o, double& dpy_o) {
            const double dxo = rs.M[0 * 4 + col];
            const double dyo = rs.M[1 * 4 + col];
            const double dpyo = rs.M[3 * 4 + col];
            const double dtc = -dxo / (2.0 * rs.px);
            dy_o = dyo + 2.0 * rs.py * dtc;
            dpy_o = dpyo;
        };
        double a11, a21, a12, a22;
        proj(1, a11, a21);
        proj(3, a12, a22);
        const double tr4_4d = a11 + a22;
        const double det4_4d = a11 * a22 - a12 * a21;
        dE4 = std::fabs(rs.px * rs.px + rs.py * rs.py - E);
        const double close_err = std::hypot(rs.y - b0, rs.py);
        // Formula check
        const double tr1 = 2.0 + L * s0.dtheta_db;
        const double tr2 = tr1 * tr1 - 2.0;
        const double tr4_f = tr2 * tr2 - 2.0;
        if (!first) ofs << ",\n";
        first = false;
        ofs << "    {\"E\":" << E << ",\"b0\":" << b0 << ",\"T4\":" << t
            << ",\"thp\":" << s0.dtheta_db << ",\"tr1_formula\":" << tr1
            << ",\"tr4_formula\":" << tr4_f
            << ",\"tr4_full4d\":" << tr4_4d << ",\"det4_full4d\":" << det4_4d
            << ",\"close_err\":" << close_err << ",\"dE4\":" << dE4 << "}";
    }
    ofs << "\n  ]\n}\n";
    return 0;
}

// Measure elliptic island area around (E, b0) on section x = -L/2 by tracking MEGNO
int cmd_island_area(double rho, double E, double b0, double db_max, double dpy_max,
                    int grid_n, double T, double dt, const std::string& out_path) {
    const double L = std::sqrt(2.0 / rho);
    auto min_img_L = [&](double z) { return z - L * std::rint(z / L); };
    int n_reg = 0, n_tot = 0;
    std::ofstream ofs(out_path);
    ofs << std::setprecision(10);
    ofs << "b,py,Ybar,lam,dE\n";
    for (int iy = 0; iy < grid_n; ++iy) {
        const double b = b0 + db_max * (-1.0 + 2.0 * iy / (grid_n - 1));
        for (int ip = 0; ip < grid_n; ++ip) {
            const double py0 = dpy_max * (-1.0 + 2.0 * ip / (grid_n - 1));
            const double px0 = std::sqrt(E - py0 * py0);
            RelState rs{-0.5 * L, b, px0, py0, {0,0,0,0, 1,0,0,0, 0,0,0,0, 0,1,0,0}};
            // single normalized tangent vector in cols 0 (dy=1) and 1 (dpy=1) -> just use col 0 = (0, 1, 0, -0)
            rs.M = {0,0,0,0, 0.70710678,0,0,0, 0,0,0,0, 0.70710678,0,0,0};
            const int nsteps = static_cast<int>(std::llround(T / dt));
            double sum_g = 0.0, sum_tg = 0.0, sum_Y = 0.0, dEmax = 0.0;
            for (int step = 1; step <= nsteps; ++step) {
                for (int kk = 0; kk < 3; ++kk) {
                    const double cd = 2.0 * kYoshC[kk] * dt;
                    rs.x += cd * rs.px; rs.y += cd * rs.py;
                    rs.M[0] += cd * rs.M[8]; rs.M[4] += cd * rs.M[12];
                    double fx, fy, hxx, hxy, hyy;
                    rel_accel_hess(min_img_L(rs.x), min_img_L(rs.y), fx, fy, hxx, hxy, hyy);
                    const double ck = kYoshD[kk] * dt;
                    rs.px += ck * fx; rs.py += ck * fy;
                    const double dx = rs.M[0], dy = rs.M[4];
                    rs.M[8]  += ck * (hxx * dx + hxy * dy);
                    rs.M[12] += ck * (hxy * dx + hyy * dy);
                }
                const double cd = 2.0 * kYoshC[3] * dt;
                rs.x += cd * rs.px; rs.y += cd * rs.py;
                rs.M[0] += cd * rs.M[8]; rs.M[4] += cd * rs.M[12];
                const double nrm = std::sqrt(rs.M[0]*rs.M[0] + rs.M[4]*rs.M[4] + rs.M[8]*rs.M[8] + rs.M[12]*rs.M[12]);
                const double g = std::log(nrm);
                const double inv = 1.0 / nrm;
                rs.M[0] *= inv; rs.M[4] *= inv; rs.M[8] *= inv; rs.M[12] *= inv;
                sum_g += g;
                sum_tg += (step - 0.5) * dt * g;
                sum_Y += (2.0 / (step * dt)) * sum_tg;
                if (step % 2000 == 0 || step == nsteps) {
                    const double rx = min_img_L(rs.x), ry = min_img_L(rs.y);
                    const double v = eval_pot_v(rx * rx + ry * ry);
                    dEmax = std::max(dEmax, std::fabs(rs.px * rs.px + rs.py * rs.py + v - E));
                }
            }
            const double Ybar = sum_Y / nsteps;
            const double lam = sum_g / (nsteps * dt);
            ofs << b << "," << py0 << "," << Ybar << "," << lam << "," << dEmax << "\n";
            ++n_tot;
            if (Ybar < 3.0) ++n_reg;
        }
    }
    const double box_area = (2.0 * db_max) * (2.0 * dpy_max);
    // Total Poincare section phase-space area on x = -L/2: y in [-L/2, L/2], py in [-sqrt(E), sqrt(E)]
    const double sec_area = L * (2.0 * std::sqrt(E));
    const double est_area = box_area * static_cast<double>(n_reg) / n_tot;
    // Period-4 visits 4 distinct symmetric images (or 1 symmetry class -> x2 chirality for CW+CCW!)
    std::cout << "{\"n_reg\":" << n_reg << ",\"n_tot\":" << n_tot
              << ",\"box_area\":" << box_area << ",\"sec_area\":" << sec_area
              << ",\"single_island_area_est\":" << est_area
              << ",\"single_island_sec_frac\":" << est_area / sec_area << "}\n";
    return 0;
}

int cmd_scan_micro(int d, double rho, int N, double e, int M, double T, double dt,
                   int burn, int thin, uint64_t seed, int n_chains,
                   const std::string& out_json, const std::string& out_csv) {
    const double L = std::pow(static_cast<double>(N) / rho, 1.0 / d);
    const double E_tot = e * N;
    const double alpha = 0.5 * d * (N - 1) - 1.0;

    if (L <= 2.0 * kRc) {
        std::cerr << "Error: L=" << L << " <= 2*rc=" << 2.0 * kRc << "\n";
        return 2;
    }

    const int per_chain = M / n_chains;
    const int M_tot = per_chain * n_chains;
    std::vector<TrajResult> results;
    results.reserve(M_tot);

    // Gelman-Rubin diagnostics on U/N and n_int/N
    std::vector<double> ch_mean_U(n_chains, 0.0), ch_var_U(n_chains, 0.0);
    std::vector<double> ch_mean_P(n_chains, 0.0), ch_var_P(n_chains, 0.0);
    double sum_acc = 0.0, sum_prop = 0.0;
    int n_free_init = 0;

    for (int c = 0; c < n_chains; ++c) {
        std::mt19937_64 rng(seed + 1000003ULL * static_cast<uint64_t>(c + 1));
        SystemState st;
        st.resize(d, N, L);
        init_lattice_config(st, E_tot, rng);
        double U_cur = st.compute_U_only();
        double step_loc = 0.35;
        // Burn-in with step-size adaptation
        for (int b = 0; b < burn; ++b) {
            int acc = mcmc_sweep(st, E_tot, alpha, step_loc, 0.20, rng, U_cur);
            if (b < burn / 2 && (b + 1) % 25 == 0) {
                double ar = static_cast<double>(acc) / N;
                if (ar > 0.55) step_loc = std::min(0.45 * L, step_loc * 1.15);
                else if (ar < 0.25) step_loc = std::max(0.02, step_loc * 0.85);
            }
        }
        std::vector<double> u_vals, p_vals;
        u_vals.reserve(per_chain);
        p_vals.reserve(per_chain);
        for (int s = 0; s < per_chain; ++s) {
            for (int t = 0; t < thin; ++t) {
                sum_acc += mcmc_sweep(st, E_tot, alpha, step_loc, 0.20, rng, U_cur);
                sum_prop += N;
            }
            const double U_exact = st.compute_U_only();
            const double K = E_tot - U_exact;
            st.sample_momenta_exact(K, rng);
            st.init_random_tangent(rng);
            TrajResult tr = integrate_megno(st, T, dt, E_tot);
            results.push_back(tr);
            u_vals.push_back(tr.U0_per_N);
            p_vals.push_back(static_cast<double>(tr.n_int0) / N);
            if (tr.n_int0 == 0) ++n_free_init;
        }
        double mu = 0.0, mp = 0.0;
        for (int s = 0; s < per_chain; ++s) { mu += u_vals[s]; mp += p_vals[s]; }
        mu /= per_chain; mp /= per_chain;
        double vu = 0.0, vp = 0.0;
        for (int s = 0; s < per_chain; ++s) {
            vu += (u_vals[s] - mu) * (u_vals[s] - mu);
            vp += (p_vals[s] - mp) * (p_vals[s] - mp);
        }
        if (per_chain > 1) { vu /= (per_chain - 1); vp /= (per_chain - 1); }
        ch_mean_U[c] = mu; ch_var_U[c] = vu;
        ch_mean_P[c] = mp; ch_var_P[c] = vp;
    }

    auto gelman_rubin = [&](const std::vector<double>& cm, const std::vector<double>& cv) -> double {
        if (n_chains < 2 || per_chain < 2) return 1.0;
        double W = 0.0, gm = 0.0;
        for (int c = 0; c < n_chains; ++c) { W += cv[c]; gm += cm[c]; }
        W /= n_chains; gm /= n_chains;
        double B = 0.0;
        for (int c = 0; c < n_chains; ++c) B += (cm[c] - gm) * (cm[c] - gm);
        B *= static_cast<double>(per_chain) / (n_chains - 1);
        if (W <= 1e-18) return 1.0;
        const double var_hat = ((per_chain - 1.0) / per_chain) * W + B / per_chain;
        return std::sqrt(var_hat / W);
    };

    const double Rhat_U = gelman_rubin(ch_mean_U, ch_var_U);
    const double Rhat_P = gelman_rubin(ch_mean_P, ch_var_P);

    int n_fail = 0;
    double dE_max_all = 0.0, dP_max_all = 0.0;
    double sum_U0 = 0.0, sum_nint = 0.0, sum_nbnd = 0.0;
    // Regular counts at Yc = {3, 4, 6, 10} for T/8, T/4, T/2, T
    const std::array<double, 4> Yc_list = {3.0, 4.0, 6.0, 10.0};
    int n_reg[4][4] = {};
    // Chaotic mean MLE at T (using Yc = 4.0)
    double sum_lam_ch = 0.0, sum_lam2_ch = 0.0;
    int n_ch = 0;
    double sum_lam_all = 0.0;

    std::ofstream csv;
    if (!out_csv.empty()) {
        csv.open(out_csv);
        csv << std::setprecision(10)
            << "traj,Y_T8,Y_T4,Y_T2,Y_T,lam_T8,lam_T4,lam_T2,lam_T,dE_max,dP_max,U0_per_N,n_int0,n_bound0,failed\n";
    }
    int n_ok = 0;
    for (int i = 0; i < M_tot; ++i) {
        const auto& r = results[i];
        if (!out_csv.empty()) {
            csv << i << "," << r.Ybar[0] << "," << r.Ybar[1] << "," << r.Ybar[2] << "," << r.Ybar[3]
                << "," << r.lam[0] << "," << r.lam[1] << "," << r.lam[2] << "," << r.lam[3]
                << "," << r.dE_max << "," << r.dP_max << "," << r.U0_per_N
                << "," << r.n_int0 << "," << r.n_bound0 << "," << (r.failed ? 1 : 0) << "\n";
        }
        if (r.failed) { ++n_fail; continue; }
        ++n_ok;
        dE_max_all = std::max(dE_max_all, r.dE_max);
        dP_max_all = std::max(dP_max_all, r.dP_max);
        sum_U0 += r.U0_per_N;
        sum_nint += r.n_int0;
        sum_nbnd += r.n_bound0;
        sum_lam_all += r.lam[3];
        for (int yi = 0; yi < 4; ++yi)
            for (int ti = 0; ti < 4; ++ti)
                if (r.Ybar[ti] < Yc_list[yi]) ++n_reg[yi][ti];
        if (r.Ybar[3] >= 4.0) {
            sum_lam_ch += r.lam[3];
            sum_lam2_ch += r.lam[3] * r.lam[3];
            ++n_ch;
        }
    }
    double mean_lam_ch = (n_ch > 0) ? (sum_lam_ch / n_ch) : 0.0;
    double sd_lam_ch = (n_ch > 1) ? std::sqrt(std::max(0.0, sum_lam2_ch / n_ch - mean_lam_ch * mean_lam_ch)) : 0.0;

    std::ofstream ofs(out_json);
    ofs << std::setprecision(12);
    ofs << "{\n"
        << "  \"d\": " << d << ", \"rho\": " << rho << ", \"N\": " << N
        << ", \"L\": " << L << ", \"e\": " << e << ", \"E_tot\": " << E_tot
        << ", \"M\": " << M_tot << ", \"n_ok\": " << n_ok << ", \"n_fail\": " << n_fail
        << ", \"T\": " << T << ", \"dt\": " << dt
        << ", \"burn\": " << burn << ", \"thin\": " << thin
        << ", \"n_chains\": " << n_chains << ", \"seed\": " << seed
        << ", \"mcmc_acc_rate\": " << (sum_prop > 0 ? sum_acc / sum_prop : 0.0)
        << ", \"Rhat_U\": " << Rhat_U << ", \"Rhat_nint\": " << Rhat_P
        << ", \"dE_max\": " << dE_max_all << ", \"dP_max\": " << dP_max_all
        << ", \"mean_U0_per_N\": " << (n_ok > 0 ? sum_U0 / n_ok : 0.0)
        << ", \"mean_nint0\": " << (n_ok > 0 ? sum_nint / n_ok : 0.0)
        << ", \"mean_nbound0\": " << (n_ok > 0 ? sum_nbnd / n_ok : 0.0)
        << ", \"p_free_init\": " << (M_tot > 0 ? static_cast<double>(n_free_init) / M_tot : 0.0)
        << ", \"mean_lam_all\": " << (n_ok > 0 ? sum_lam_all / n_ok : 0.0)
        << ", \"mean_lam_chaotic\": " << mean_lam_ch
        << ", \"sd_lam_chaotic\": " << sd_lam_ch
        << ", \"n_reg_Yc4_T\": " << n_reg[1][3]
        << ", \"f_reg_Yc4_T\": " << (n_ok > 0 ? static_cast<double>(n_reg[1][3]) / n_ok : 0.0)
        << ", \"ci95_lo_Yc4_T\": " << wilson_lo(n_reg[1][3], n_ok)
        << ", \"ci95_hi_Yc4_T\": " << wilson_hi(n_reg[1][3], n_ok)
        << ", \"grid_n_reg\": {";
    for (int yi = 0; yi < 4; ++yi) {
        if (yi) ofs << ",";
        ofs << "\"Yc" << static_cast<int>(Yc_list[yi]) << "\":["
            << n_reg[yi][0] << "," << n_reg[yi][1] << "," << n_reg[yi][2] << "," << n_reg[yi][3] << "]";
    }
    ofs << "}\n}\n";
    std::cout << "DONE d=" << d << " rho=" << rho << " N=" << N << " e=" << e
              << " f_reg(Yc=4)=" << (n_ok > 0 ? static_cast<double>(n_reg[1][3]) / n_ok : 0.0)
              << " (" << n_reg[1][3] << "/" << n_ok << ") lam_ch=" << mean_lam_ch
              << " dE=" << dE_max_all << " Rhat_U=" << Rhat_U << "\n";
    return (n_fail == 0) ? 0 : 1;
}

// Interacting bulk-biased relaxation simulation at fixed (d=2, rho, N, e):
//   Starts with velocity-anisotropic momenta (90% of K in x-direction, exact P=0, exact E=e*N)
//   and exact MCMC-sampled configuration from pi(q) on the left half (or full box),
//   measuring mean A_K(t) = <(px^2 - py^2)/(px^2 + py^2)>,
//   mean S(k1, t)/N = (1/N^2) |sum_j exp(2*pi*i*x_j/L)|^2,
//   and mean velocity kurtosis kappa_x(t) = <(sum px^4 / N) / (sum px^2 / N)^2>
//   vs time t.
int cmd_relax_bulk(double rho, int N, double e, int M, double T, double dt,
                   double dt_sample, uint64_t seed, const std::string& out_json) {
    const int d = 2;
    const double L = std::sqrt(static_cast<double>(N) / rho);
    const double E_tot = e * N;
    const double alpha = 0.5 * d * (N - 1) - 1.0;
    const int nsteps = static_cast<int>(std::llround(T / dt));
    const int every = std::max(1, static_cast<int>(std::llround(dt_sample / dt)));
    const int n_snap = nsteps / every + 1;

    std::vector<double> sum_AK(n_snap, 0.0), sum_Sk(n_snap, 0.0), sum_kap(n_snap, 0.0);
    std::vector<double> sum_AK2(n_snap, 0.0), sum_Sk2(n_snap, 0.0);
    double dE_max = 0.0;
    int n_ok = 0;

    std::mt19937_64 rng(seed);
    for (int m = 0; m < M; ++m) {
        SystemState st;
        st.resize(d, N, L);
        // Place particles inside x in [0, L/2) on a jittered sub-lattice, then run 100 MCMC sweeps
        // restricted to x in [0, L/2) to thermalize local spacing while preserving bulk density contrast!
        int side = 1;
        while (side * side < N) ++side;
        double hx = (0.48 * L) / side, hy = L / side;
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        for (int i = 0; i < N; ++i) {
            st.q[i * 2 + 0] = 0.01 * L + ((i % side) + 0.5) * hx;
            st.q[i * 2 + 1] = ((i / side) + 0.5) * hy;
        }
        double U_cur = st.compute_U_only();
        // If too tight, fall back to full box with velocity anisotropy only
        bool spatial_bias = (U_cur < E_tot);
        if (!spatial_bias) {
            init_lattice_config(st, E_tot, rng);
            U_cur = st.compute_U_only();
        }
        std::normal_distribution<double> nd(0.0, 1.0);
        for (int sw = 0; sw < 120; ++sw) {
            for (int k = 0; k < N; ++k) {
                int i = static_cast<int>(u01(rng) * N);
                double qo[2] = {st.q[2*i], st.q[2*i+1]};
                double ui_old = st.compute_particle_U(i, qo);
                double qn[2] = {wrap_pos(qo[0] + 0.25 * nd(rng), L), wrap_pos(qo[1] + 0.25 * nd(rng), L)};
                if (spatial_bias && qn[0] >= 0.5 * L) continue;
                double ui_new = st.compute_particle_U(i, qn);
                if (ui_new > 1e200) continue;
                double Up = U_cur - ui_old + ui_new;
                if (Up >= E_tot) continue;
                if (alpha * std::log((E_tot - Up) / (E_tot - U_cur)) >= std::min(0.0, std::log(u01(rng)))) {
                    st.q[2*i] = qn[0]; st.q[2*i+1] = qn[1]; U_cur = Up;
                }
            }
        }
        // Velocity-anisotropic momentum: 90% of K in x, 10% in y, exact P=0, exact K = E_tot - U
        const double K_tot = E_tot - st.compute_U_only();
        double sx = 0.0, sy = 0.0;
        for (int i = 0; i < N; ++i) { st.p[2*i] = nd(rng); st.p[2*i+1] = nd(rng); sx += st.p[2*i]; sy += st.p[2*i+1]; }
        sx /= N; sy /= N;
        double kx = 0.0, ky = 0.0;
        for (int i = 0; i < N; ++i) {
            st.p[2*i] -= sx; st.p[2*i+1] -= sy;
            kx += st.p[2*i] * st.p[2*i];
            ky += st.p[2*i+1] * st.p[2*i+1];
        }
        const double scx = std::sqrt(2.0 * 0.90 * K_tot / kx);
        const double scy = std::sqrt(2.0 * 0.10 * K_tot / ky);
        for (int i = 0; i < N; ++i) { st.p[2*i] *= scx; st.p[2*i+1] *= scy; }
        st.compute_forces_and_tangent(false);
        const double E0 = st.total_energy();

        auto record = [&](int si) {
            double kxv = 0.0, kyv = 0.0, p4x = 0.0, re = 0.0, im = 0.0;
            for (int i = 0; i < N; ++i) {
                double px = st.p[2*i], py = st.p[2*i+1];
                kxv += px * px; kyv += py * py;
                p4x += px * px * px * px;
                double ang = 2.0 * kPi * st.q[2*i] / L;
                re += std::cos(ang); im += std::sin(ang);
            }
            const double ak = (kxv - kyv) / (kxv + kyv);
            const double sk = (re * re + im * im) / (static_cast<double>(N) * N);
            const double m2x = kxv / N;
            const double kap = (p4x / N) / (m2x * m2x);
            sum_AK[si] += ak; sum_AK2[si] += ak * ak;
            sum_Sk[si] += sk; sum_Sk2[si] += sk * sk;
            sum_kap[si] += kap;
        };
        record(0);
        bool ok = true;
        for (int step = 1; step <= nsteps; ++step) {
            st.yoshida_step(dt, false);
            if (st.hard_overlap) { ok = false; break; }
            if (step % every == 0) {
                record(step / every);
                st.compute_forces_and_tangent(false);
                dE_max = std::max(dE_max, std::fabs(st.total_energy() - E0));
            }
        }
        if (ok) ++n_ok;
    }
    std::ofstream ofs(out_json);
    ofs << std::setprecision(10);
    ofs << "{\n  \"rho\":" << rho << ",\"N\":" << N << ",\"L\":" << L
        << ",\"e\":" << e << ",\"M\":" << n_ok << ",\"T\":" << T
        << ",\"dt\":" << dt << ",\"dE_max\":" << dE_max
        << ",\"t\":[";
    for (int i = 0; i < n_snap; ++i) ofs << (i ? "," : "") << (i * every * dt);
    ofs << "],\n  \"AK_mean\":[";
    for (int i = 0; i < n_snap; ++i) ofs << (i ? "," : "") << sum_AK[i] / n_ok;
    ofs << "],\n  \"AK_se\":[";
    for (int i = 0; i < n_snap; ++i) {
        double mu = sum_AK[i] / n_ok;
        double v = std::max(0.0, sum_AK2[i] / n_ok - mu * mu);
        ofs << (i ? "," : "") << std::sqrt(v / n_ok);
    }
    ofs << "],\n  \"Sk_mean\":[";
    for (int i = 0; i < n_snap; ++i) ofs << (i ? "," : "") << sum_Sk[i] / n_ok;
    ofs << "],\n  \"Sk_se\":[";
    for (int i = 0; i < n_snap; ++i) {
        double mu = sum_Sk[i] / n_ok;
        double v = std::max(0.0, sum_Sk2[i] / n_ok - mu * mu);
        ofs << (i ? "," : "") << std::sqrt(v / n_ok);
    }
    ofs << "],\n  \"kurt_x_mean\":[";
    for (int i = 0; i < n_snap; ++i) ofs << (i ? "," : "") << sum_kap[i] / n_ok;
    ofs << "]\n}\n";
    return 0;
}

// Exact 4D ODE cross-check of the certified elliptic period-4 orbit
// (rho = 0.05, E_rel = 1.5491, b0 = 1.51955129523199493). Runs in <0.1 s.
int cmd_verify_p4(double rho, double E, double b0) {
    const double L = std::sqrt(2.0 / rho);
    const double p0 = std::sqrt(E);
    RelState rs{-0.5 * L, b0, p0, 0.0, {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1}};
    auto min_img_L = [&](double z) { return z - L * std::rint(z / L); };
    const double dt = 2e-5;
    double t = 0.0;
    int legs = 0;
    while (legs < 4 && t < 40.0) {
        for (int kk = 0; kk < 3; ++kk) {
            const double cd = 2.0 * kYoshC[kk] * dt;
            rs.x += cd * rs.px;
            rs.y += cd * rs.py;
            for (int cc = 0; cc < 4; ++cc) {
                rs.M[0 * 4 + cc] += cd * rs.M[2 * 4 + cc];
                rs.M[1 * 4 + cc] += cd * rs.M[3 * 4 + cc];
            }
            double fx, fy, hxx, hxy, hyy;
            rel_accel_hess(min_img_L(rs.x), min_img_L(rs.y), fx, fy, hxx, hxy, hyy);
            const double ck = kYoshD[kk] * dt;
            rs.px += ck * fx;
            rs.py += ck * fy;
            for (int cc = 0; cc < 4; ++cc) {
                const double dx = rs.M[0 * 4 + cc];
                const double dy = rs.M[1 * 4 + cc];
                rs.M[2 * 4 + cc] += ck * (hxx * dx + hxy * dy);
                rs.M[3 * 4 + cc] += ck * (hxy * dx + hyy * dy);
            }
        }
        const double cd = 2.0 * kYoshC[3] * dt;
        rs.x += cd * rs.px;
        rs.y += cd * rs.py;
        for (int cc = 0; cc < 4; ++cc) {
            rs.M[0 * 4 + cc] += cd * rs.M[2 * 4 + cc];
            rs.M[1 * 4 + cc] += cd * rs.M[3 * 4 + cc];
        }
        t += dt;
        if (legs == 0 && rs.y <= -0.5 * L && rs.x > -0.5 * L) legs = 1;
        else if (legs == 1 && rs.x <= -0.5 * L && rs.y < -0.5 * L) legs = 2;
        else if (legs == 2 && rs.y >= -0.5 * L && rs.x < -0.5 * L) legs = 3;
        else if (legs == 3 && rs.x >= -0.5 * L && rs.px > 0.0) { legs = 4; break; }
    }
    const double s_back = (rs.x - (-0.5 * L)) / (2.0 * rs.px);
    rs.x -= 2.0 * rs.px * s_back;
    rs.y -= 2.0 * rs.py * s_back;
    t -= s_back;
    for (int cc = 0; cc < 4; ++cc) {
        rs.M[0 * 4 + cc] -= 2.0 * s_back * rs.M[2 * 4 + cc];
        rs.M[1 * 4 + cc] -= 2.0 * s_back * rs.M[3 * 4 + cc];
    }
    auto proj = [&](int col, double& dy_o, double& dpy_o) {
        const double dtc = -rs.M[0 * 4 + col] / (2.0 * rs.px);
        dy_o = rs.M[1 * 4 + col] + 2.0 * rs.py * dtc;
        dpy_o = rs.M[3 * 4 + col];
    };
    double a11, a21, a12, a22;
    proj(1, a11, a21);
    proj(3, a12, a22);
    const double tr4 = a11 + a22;
    const double det4 = a11 * a22 - a12 * a21;
    const double close_y = rs.y - b0;
    const double close_py = rs.py;
    const double dE = std::fabs(rs.px * rs.px + rs.py * rs.py - E);
    std::cout << std::setprecision(15)
              << "{\"legs\":" << legs << ",\"T4\":" << t
              << ",\"close_y\":" << close_y << ",\"close_py\":" << close_py
              << ",\"Tr_M4\":" << tr4 << ",\"det_M4\":" << det4
              << ",\"dE\":" << dE << "}\n";
    return (legs == 4 && std::fabs(close_y) < 1e-10 && std::fabs(close_py) < 1e-10
            && std::fabs(det4 - 1.0) < 1e-8 && dE < 1e-10) ? 0 : 1;
}

// Exact multi-chain microcanonical MCMC equilibrium estimator for S(k1)/N^2, U/N, p_free.
int cmd_eq_micro(int d, double rho, int N, double e, int n_chains, int samples_per_chain,
                 int burn, int thin, uint64_t seed, const std::string& out_json) {
    const double L = std::pow(static_cast<double>(N) / rho, 1.0 / d);
    const double E_tot = e * N;
    const double alpha = 0.5 * d * (N - 1) - 1.0;
    if (L <= 2.0 * kRc) {
        std::cerr << "Error: L=" << L << " <= 2*rc\n";
        return 2;
    }
    const int M_tot = n_chains * samples_per_chain;
    std::vector<double> ch_mSk(n_chains, 0.0), ch_vSk(n_chains, 0.0);
    std::vector<double> ch_mU(n_chains, 0.0), ch_vU(n_chains, 0.0);
    double sum_Sk = 0.0, sum_U = 0.0, sum_acc = 0.0, sum_prop = 0.0;
    int n_free = 0;

    for (int c = 0; c < n_chains; ++c) {
        std::mt19937_64 rng(seed + 1000033ULL * static_cast<uint64_t>(c + 1));
        SystemState st;
        st.resize(d, N, L);
        init_lattice_config(st, E_tot, rng);
        double U_cur = st.compute_U_only();
        double step_loc = 0.40;
        for (int b = 0; b < burn; ++b) {
            int acc = mcmc_sweep(st, E_tot, alpha, step_loc, 0.25, rng, U_cur);
            if (b < burn / 2 && (b + 1) % 50 == 0) {
                double ar = static_cast<double>(acc) / N;
                if (ar > 0.55) step_loc = std::min(0.45 * L, step_loc * 1.15);
                else if (ar < 0.25) step_loc = std::max(0.02, step_loc * 0.85);
            }
        }
        double s1 = 0.0, s2 = 0.0, u1 = 0.0, u2 = 0.0;
        for (int s = 0; s < samples_per_chain; ++s) {
            for (int t = 0; t < thin; ++t) {
                sum_acc += mcmc_sweep(st, E_tot, alpha, step_loc, 0.25, rng, U_cur);
                sum_prop += N;
            }
            double re = 0.0, im = 0.0;
            for (int i = 0; i < N; ++i) {
                double ang = 2.0 * kPi * st.q[i * d] / L;
                re += std::cos(ang);
                im += std::sin(ang);
            }
            const double sk = (re * re + im * im) / (static_cast<double>(N) * N);
            const double un = st.compute_U_only() / N;
            int n_int = 0, n_bnd = 0;
            st.count_pairs(n_int, n_bnd);
            if (n_int == 0) ++n_free;
            s1 += sk; s2 += sk * sk;
            u1 += un; u2 += un * un;
        }
        double ms = s1 / samples_per_chain;
        double mu = u1 / samples_per_chain;
        double vs = (s2 / samples_per_chain - ms * ms) * samples_per_chain / std::max(1, samples_per_chain - 1);
        double vu = (u2 / samples_per_chain - mu * mu) * samples_per_chain / std::max(1, samples_per_chain - 1);
        ch_mSk[c] = ms; ch_vSk[c] = std::max(0.0, vs);
        ch_mU[c] = mu; ch_vU[c] = std::max(0.0, vu);
        sum_Sk += s1; sum_U += u1;
    }

    auto calc_rhat = [&](const std::vector<double>& cm, const std::vector<double>& cv) -> double {
        double W = 0.0, gm = 0.0;
        for (int c = 0; c < n_chains; ++c) { W += cv[c]; gm += cm[c]; }
        W /= n_chains; gm /= n_chains;
        double B = 0.0;
        for (int c = 0; c < n_chains; ++c) B += (cm[c] - gm) * (cm[c] - gm);
        B *= static_cast<double>(samples_per_chain) / std::max(1, n_chains - 1);
        if (W <= 1e-18) return 1.0;
        double var_hat = ((samples_per_chain - 1.0) / samples_per_chain) * W + B / samples_per_chain;
        return std::sqrt(var_hat / W);
    };
    auto chain_se = [&](const std::vector<double>& cm) -> double {
        double gm = 0.0;
        for (double x : cm) gm += x;
        gm /= n_chains;
        double v = 0.0;
        for (double x : cm) v += (x - gm) * (x - gm);
        return std::sqrt(v / std::max(1, n_chains * (n_chains - 1)));
    };

    std::ofstream ofs(out_json);
    ofs << std::setprecision(12);
    ofs << "{\n  \"d\":" << d << ",\"rho\":" << rho << ",\"N\":" << N << ",\"L\":" << L
        << ",\"e\":" << e << ",\"n_chains\":" << n_chains
        << ",\"samples_per_chain\":" << samples_per_chain
        << ",\"M_total\":" << M_tot << ",\"burn\":" << burn << ",\"thin\":" << thin
        << ",\"seed\":" << seed
        << ",\"mcmc_acc_rate\":" << (sum_prop > 0 ? sum_acc / sum_prop : 0.0)
        << ",\"Sk_eq_mean\":" << sum_Sk / M_tot
        << ",\"Sk_eq_chain_se\":" << chain_se(ch_mSk)
        << ",\"Rhat_Sk\":" << calc_rhat(ch_mSk, ch_vSk)
        << ",\"U_per_N_eq_mean\":" << sum_U / M_tot
        << ",\"U_per_N_eq_chain_se\":" << chain_se(ch_mU)
        << ",\"Rhat_U\":" << calc_rhat(ch_mU, ch_vU)
        << ",\"p_free_eq\":" << static_cast<double>(n_free) / M_tot
        << ",\"Sk_ideal_1_over_N\":" << 1.0 / N
        << "\n}\n";
    std::cout << "EQ d=" << d << " rho=" << rho << " N=" << N << " e=" << e
              << " Sk_eq=" << sum_Sk / M_tot << "+/-" << chain_se(ch_mSk)
              << " Rhat_Sk=" << calc_rhat(ch_mSk, ch_vSk)
              << " U/N=" << sum_U / M_tot << " p_free=" << static_cast<double>(n_free) / M_tot << "\n";
    return 0;
}

std::string get_arg(int argc, char** argv, const std::string& key, const std::string& def = "") {
    for (int i = 2; i < argc - 1; ++i) {
        if (key == argv[i]) return argv[i + 1];
    }
    return def;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: pc629_md <selftest|find_orbit|island_area|scan_micro|relax_bulk> [opts]\n";
        return 2;
    }
    const std::string cmd = argv[1];
    if (cmd == "selftest") return cmd_selftest();
    if (cmd == "verify_p4") {
        double rho = std::stod(get_arg(argc, argv, "--rho", "0.05"));
        double E = std::stod(get_arg(argc, argv, "--E", "1.5491"));
        double b0 = std::stod(get_arg(argc, argv, "--b0", "1.51955129523199493"));
        return cmd_verify_p4(rho, E, b0);
    }
    if (cmd == "find_orbit") {
        double rho = std::stod(get_arg(argc, argv, "--rho", "0.05"));
        std::string out = get_arg(argc, argv, "--out", "orbit.json");
        return cmd_find_orbit(out, rho);
    }
    if (cmd == "island_area") {
        double rho = std::stod(get_arg(argc, argv, "--rho", "0.05"));
        double E = std::stod(get_arg(argc, argv, "--E", "1.54"));
        double b0 = std::stod(get_arg(argc, argv, "--b0", "1.53"));
        double db = std::stod(get_arg(argc, argv, "--db", "0.02"));
        double dpy = std::stod(get_arg(argc, argv, "--dpy", "0.02"));
        int g = std::stoi(get_arg(argc, argv, "--grid", "41"));
        double T = std::stod(get_arg(argc, argv, "--T", "600"));
        double dt = std::stod(get_arg(argc, argv, "--dt", "0.002"));
        std::string out = get_arg(argc, argv, "--out", "island.csv");
        return cmd_island_area(rho, E, b0, db, dpy, g, T, dt, out);
    }
    if (cmd == "scan_micro") {
        int d = std::stoi(get_arg(argc, argv, "--dim", "2"));
        double rho = std::stod(get_arg(argc, argv, "--rho", "0.05"));
        int N = std::stoi(get_arg(argc, argv, "--N", "4"));
        double e = std::stod(get_arg(argc, argv, "--e", "0.5"));
        int M = std::stoi(get_arg(argc, argv, "--M", "200"));
        double T = std::stod(get_arg(argc, argv, "--T", "2000"));
        double dt = std::stod(get_arg(argc, argv, "--dt", "0.01"));
        int burn = std::stoi(get_arg(argc, argv, "--burn", "1000"));
        int thin = std::stoi(get_arg(argc, argv, "--thin", "50"));
        uint64_t seed = std::stoull(get_arg(argc, argv, "--seed", "12345"));
        int chains = std::stoi(get_arg(argc, argv, "--chains", "4"));
        std::string out_json = get_arg(argc, argv, "--out", "scan.json");
        std::string out_csv = get_arg(argc, argv, "--csv", "");
        return cmd_scan_micro(d, rho, N, e, M, T, dt, burn, thin, seed, chains, out_json, out_csv);
    }
    if (cmd == "relax_bulk") {
        double rho = std::stod(get_arg(argc, argv, "--rho", "0.05"));
        int N = std::stoi(get_arg(argc, argv, "--N", "8"));
        double e = std::stod(get_arg(argc, argv, "--e", "0.5"));
        int M = std::stoi(get_arg(argc, argv, "--M", "200"));
        double T = std::stod(get_arg(argc, argv, "--T", "100"));
        double dt = std::stod(get_arg(argc, argv, "--dt", "0.005"));
        double dts = std::stod(get_arg(argc, argv, "--dts", "2.0"));
        uint64_t seed = std::stoull(get_arg(argc, argv, "--seed", "629"));
        std::string out_json = get_arg(argc, argv, "--out", "relax.json");
        return cmd_relax_bulk(rho, N, e, M, T, dt, dts, seed, out_json);
    }
    if (cmd == "eq_micro") {
        int d = std::stoi(get_arg(argc, argv, "--dim", "2"));
        double rho = std::stod(get_arg(argc, argv, "--rho", "0.05"));
        int N = std::stoi(get_arg(argc, argv, "--N", "2"));
        double e = std::stod(get_arg(argc, argv, "--e", "0.5"));
        int chains = std::stoi(get_arg(argc, argv, "--chains", "8"));
        int spc = std::stoi(get_arg(argc, argv, "--samples", "50000"));
        int burn = std::stoi(get_arg(argc, argv, "--burn", "4000"));
        int thin = std::stoi(get_arg(argc, argv, "--thin", "4"));
        uint64_t seed = std::stoull(get_arg(argc, argv, "--seed", "1629"));
        std::string out_json = get_arg(argc, argv, "--out", "eq.json");
        return cmd_eq_micro(d, rho, N, e, chains, spc, burn, thin, seed, out_json);
    }
    std::cerr << "Unknown command: " << cmd << "\n";
    return 2;
}
