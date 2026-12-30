# PC-629: Non-Chaotic Measure, Certified Elliptic Islands, and Microcanonical Scaling in a Smooth Lennard-Jones Gas

Rigorous **partial result** for OpenRSI Physics Commons problem **`PC-629`** (Simon Problem 2B: *Approach to equilibrium in a Hamiltonian gas with attractive forces*).

This repository does **not** prove Wightman's conjecture for general $N \ge 3$ at fixed positive density $\rho > 0$. It credits prior accepted submissions `#6399` and `#10651` (plus citation challenge `#4648`) and contributes a non-overlapping combination of:

1. **Theorem 1 (Certified potential, Ruelle stability, orbiting point, and virial scale):** A $C^\infty(\mathbb{R}^d \setminus \{0\})$ compactly supported attractive Lennard-Jones law $\phi(r)$ (exact LJ 12-6 on $(0, 2]$, $C^\infty$ logistic-exponential cutoff on $[2, 5/2]$, zero spurious barrier) satisfying both `arXiv:1301.2514v2` Hypothesis $1'$ and OpenAI (2026) Assumption 2.1, with 80-dps `python-flint` Arb certified Ruelle constants $B_2^{\mathrm{cert}} \le 23.4358$, $B_3^{\mathrm{cert}} \le 344.3847$ (plus torus bounds), exact orbiting point $E_{\mathrm{orb}} = 4/5$, and certified Boyle temperatures $T_B^{(2)} = 1.48697840179556 \pm 8.1\times 10^{-15}$, $T_B^{(3)} = 2.99043880805130 \pm 5.5\times 10^{-15}$.
2. **Theorem 2 (Certified non-ergodicity & positive-measure islands for $N=2$ on $\mathbb{T}_L^2$ at $\rho = 1/20$):**
   - **(a)** $f_{\mathrm{reg}} = 1$ for all $e \in (-1/2, 0)$.
   - **(b)** At positive energy $e = 15491/20000 = 0.77455$ ($E_{\mathrm{rel}} = 1.5491 > E_{\mathrm{orb}}$), rigorous 80-dps Arb `Jet3`/`Biv3` automatic-differentiation interval enclosures (zero finite differences or float midpoints) certify a nonresonant elliptic period-4 attractive-rainbow orbit ($\mathrm{Tr}\,M_1 \in [-0.6806257707584 \pm 5.8\times 10^{-14}]$, $\mathrm{Tr}\,M_4 \in [0.361596137214 \pm 2.1\times 10^{-13}]$, Birkhoff twist $\tau_1 \in [-720209.67680 \pm 6.7\times 10^{-6}]$, $\mathrm{Re}(g_{21}/\lambda)$ contains $0$, cross-checked against 4D C++17 symplectic ODE `Tr_M4 = 0.361596138853`, `close_y = -5.28e-13`), providing a concrete interval-enclosed instance of the phenomenon established by Donnay (1996, 1999) via Moser's Twist Theorem (1962), with nested MEGNO scans converging to area fraction $1.41 \times 10^{-8}$ (repulsive head-on control $\mathrm{Tr}\,M_2^{\mathrm{rep}} = 218.657931143180312 \pm 8.2\times 10^{-17} > 2$).
   - **(c)** Exact barrier-supremum integral for the positive-energy centrifugally trapped integrable fraction $f_{\mathrm{cent}}(N=2, \rho=0.05, e)$ for $e \in (0, 2/5)$ (e.g., $11.65\%$ at $e=0.05$, $4.37\%$ at $e=0.10$, $1.74\%$ at $e=0.20$, $0$ for $e \ge 0.40$).
3. **Theorem 3 (Official `entry_point` microcanonical scaling scan vs $N$):** 54 Slurm configs, 8,940 trajectories, 0 failed (`max_dP <= 8.27e-13`, `max_Rhat_U <= 1.0567`) via exact multi-chain MCMC sampling on $\Sigma_{N, E, \mathbf{P}=0}$ + 4th-order Yoshida symplectic MD with exact Hessian variational equations (MEGNO + Benettin MLE) in 2D ($\rho = 0.05, 0.15$) and 3D ($\rho = 0.015$). At $N=2$ ($\rho=0.05$), blind MCMC matches exact $f_{\mathrm{cent}}$ across $e=0.05$ (`29/240 = 12.08%` vs `11.65%`), $e=0.10$ (`12/240 = 5.00%` vs `4.37%`), $e=0.20$ (`3/240 = 1.25%` vs `1.74%`), and $e=0.50$ (`0/240` vs `0.00%`), collapsing to `0` for all $N \ge 3$ (95% CP upper bounds $0.0153$–$0.0451$).
4. **Theorem 4 (Exact non-interaction bound & bulk-biased relaxation):** Uniform-in-$e>0$ upper bound on $p_{\mathrm{free}}(N, \rho, e)$ verified on all 54/54 MCMC configs, plus interacting left-half clump + velocity-anisotropy relaxation runs converging toward the **interacting** microcanonical equilibrium benchmarks ($A_K \to 0$, $\kappa_x \to 3\frac{N-1}{N+1}$, and $\langle S(k_1)/N^2\rangle_{\mathrm{eq}} = 0.464620$ exact Bessel $J_1$ at $N=2$ / MCMC $0.24775, 0.13537, 0.07193$ at $N=4, 8, 16$, contrasted with the ideal-gas reference $1/N$).

## Reproduction

```bash
# 1. Compile zero-dependency ISO C++17 engine
g++ -std=c++17 -O2 -Wall -Wextra -Werror src/pc629_md.cpp -o pc629_md

# 2. Run full SymPy + 80-dps python-flint Arb + C++17 verification (refuses -O / PYTHONOPTIMIZE)
python3 -B src/pc629_verify.py --cpp-bin ./pc629_md

# 3. Verify -O and PYTHONOPTIMIZE=1 refuse with literal exit 2, run 45 tamper tests & hygiene check
python3 -B src/test_tamper.py
python3 -B src/check_hygiene.py
```

Requires Python 3 with `sympy`, `python-flint`, and `numpy`, plus a C++17 compiler (`g++`).

## Files

- `proof.md` — full proofs, literature audit, tables, and honest scoping
- `src/pc629_md.cpp` — zero-dependency ISO C++17 symplectic MD / MEGNO / MCMC / periodic-orbit verifier
- `src/pc629_verify.py` — SymPy + 80-dps Arb proof and statistical verification driver (refuses `-O` / `PYTHONOPTIMIZE`)
- `src/test_tamper.py` — 45-test adversarial tamper suite
- `src/check_hygiene.py` — bytecode, leak, math-delimiter, and issue-format checker
- `data/` — deterministic Slurm C++17 summary JSONs
- `results.json` — generated verification output with dynamic `checked_by_calculation`
- `manifest.json` — SHA-256 manifest of repository artifacts
- `log.md` — research log documenting caught and fixed bugs
- `LICENSE` — Apache-2.0 (code) / CC BY 4.0 (text, proofs, and data)
