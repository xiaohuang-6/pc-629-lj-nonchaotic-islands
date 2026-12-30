# Research Log — PC-629

Approach to equilibrium in a Hamiltonian gas with attractive forces (Simon Problem 2B).

## Chronological Milestones & Caught Bugs

1. **Problem & prior-submission audit.**
   - Retrieved live OpenRSI record `PC-000629` (`p/31.json`), upheld citation challenge `#4648`, and both prior accepted submissions `#6399` (Hancheng Li: Galilean dephasing of non-interacting slabs in $W\times W\times W^7$) and `#10651` (Denis Titov: phase dispersion on a prepared lattice of decoupled bound pairs at $\rho=1/800$, $e\in[-0.501,-0.499]$).
   - Downloaded and visually inspected primary PDFs outside the public repository: Simon (1984) `R27.pdf` p. 428; Pulvirenti, Saffirio & Simonella `arXiv:1301.2514v2` (p. 1, §8); Deng, Hani & Ma `arXiv:2408.07818v4` (p. 1); OpenAI Math Release preprint No. 364 (p. 3 Theorem A, p. 7 Assumption 2.1); Deng, Jiang & Wu `arXiv:2611.20208v1` (p. 1, Remark 1.10).
   - Confirmed non-overlap: neither `#6399` nor `#10651` executes the PC-629 official `entry_point` ("Numerically estimate the measure of non-chaotic regions versus $N$ for a small Lennard-Jones system at fixed density") nor certifies positive-measure attractive-rainbow elliptic islands for $N=2$ on $\mathbb{T}_L^2$ at positive energy.

2. **Caught bug #1 — Potential smoothness for Moser's Twist Theorem.**
   - Initial design used a $C^2$ quintic smoothstep cutoff on $[2, 5/2]$. Caught before final runs that Moser's classical Twist Theorem (1962) is simplest to apply with zero regularity caveats for a $C^\infty$ map. Upgraded to the $C^\infty$ logistic-exponential smoothstep $S(u) = (1 + \exp(1/(1-u) - 1/u))^{-1}$ on $[2, 5/2]$, giving $\phi \in C^\infty(\mathbb{R}^d\setminus\{0\})$, exact LJ 12-6 on $(0, 2]$, compact support $[0, 5/2]$, and no spurious repulsive barrier.

3. **Caught bug #2 — Missing free-flight subtraction in finite-range deflection angle.**
   - First scattering script evaluated $\pi - 2\int_{r_t}^{r_c} \frac{b\,dr}{r^2\sqrt{f}}$, omitting $-2\arcsin(b/r_c)$, producing bogus positive deflections near $b=1.8$ (56 deg). Fixed to $\Theta(E,b) = \pi - 2\arcsin(b/r_c) - 2\int_{r_t}^{r_c}\frac{b\,dr}{r^2\sqrt{f}}$.

4. **Caught bug #3 — C++17 `selftest` monotonicity & Yoshida scaling checks.**
   - In `pc629_md.cpp` `selftest`, `r=2.499` hit the `z < -45` IEEE-754 underflow clamp where `dv == 0`, triggering `<= 0`; split check into strict `> 0` on $[1.13, 2.45]$ and `>= 0` on $(2.45, 2.5)$ with `v <= 0`.
   - Initial Yoshida order-ratio test used a chaotic $N=4$ trajectory over $T=20$, where divergence between $\Delta t=0.01$ and $0.005$ hit different close collisions (`ratio = 0.184`). Switched to the smooth bound $N=2$ orbit ($E=-0.3$), giving clean 4th-order scaling `ratio = 14.46` (approaching $2^4=16$) and `dP_max = 0`.

5. **Caught bug #4 — `python-flint 0.9.0` `arb(0)**3` returning `nan` and ball equality.**
   - Evaluating `db**3` when `db = arb(0)` returned `nan` in `python-flint 0.9.0`; replaced with explicit `db*db*db` (`[+/- 4.86e-81]`).
   - Replaced `phi_arb(R0_ARB) == arb(-1)` (which fails for nonzero-radius balls) with `.contains(arb(-1))`.
   - Replaced endpoint-crossing interval cover at `u=0,1` (where `1/u` hits division by zero) with an analytic product-sign certification on $[2, 5/2]$ plus interval cover on $[r_0 + 10^{-4}, 2]$.
   - Switched Birkhoff rotation-number check initial angle `prev` from `0.0` to `atan2(z0.imag, z0.real)` so the $O(1)$ initial phase offset does not bias small-$r_0$ slopes.

6. **Caught bug #5 — `sp.series` hang & `doi.org/10.1051/aas:2000108` bot-403.**
   - Nested `sp.series` on `asin(p/sqrt(E))` swelled and hung; cancelled and replaced with 80-dps Arb centered-difference bivariate Taylor coefficients (<0.2 s), cross-checked against direct map iteration (`rel_err = 0.65%`, area-preservation check $|\mathrm{Re}(g_{21}/\lambda)| = 1.37\times 10^{-10}$).
   - Replaced bot-403 Springer/EDP DOI link for Cincotta & Simó (2000) with verified HTTP 200 ADS/SciXplorer record.
   - Kept all `.sbatch` scripts and raw PDFs outside the public repository.

7. **Caught bug #6 — Non-monotonicity of $V_{\mathrm{top}}(r)$ on the smoothstep tail.**
   - Checking $V_{\mathrm{top}}(r) = \phi(r) + \frac{1}{2} r \phi'(r)$ across $[r_*, 2.49]$ caught a secondary smoothstep hump reaching $0.20107$ near $r = 2.1711$ (above $V_{\mathrm{top}}(2.0) = 123/1024 \approx 0.12012$). Replaced the unimodal barrier formula in Theorem 2(c) with the exact assumption-free suffix-minimum formula $L_{\mathrm{crit}}^2(r, E) = \inf_{s\in[r, r_c]} s^2(E - \phi(s))$, lifting $f_{\mathrm{cent}}(e=0.10)$ from $0.043611$ to exact $0.043652$.

8. **Caught bug #7 — Bytecode cleanup & honest degenerate AIC scoping.**
   - Importing `pc629_verify` inside `test_tamper.py` without `-B` initially created `src/__pycache__` (`pyc_count = 3`). Removed `__pycache__` and documented `python3 -B` for zero bytecode (`PYC_COUNT=0`).
   - Flagged explicitly that the `power_law` preference ($\Delta\mathrm{AIC} = -7.035$) at $e=0.05$ comes from a single nonzero point ($N=2$) with all $N \ge 3$ equal to $0$, so it is degenerate rather than an asymptotic exponent.
   - Updated the `dt=0.0025` confirmation table, verifying 4th-order energy scaling (`rel_dE = 1.1e-5` at $N=2$, `4.4e-5` at $N=4$, `3.1e-5` at $N=8$) with $\lambda_1$ invariant to $\le 0.3\%$.
   - Corrected `kurt_x` ideal-benchmark derivation to exact $3(N-1)/(N+1)$ on the zero-mean sphere $S^{N-2}$ and fixed `r_E` table rounding directly from `results.json`.

9. **Revision 1 — addressing intake review `#issuecomment-8213052823` (`Schuture`).**
   - *(Point 1 — Donnay 1996, 1999):* Verified Crossref metadata and publisher abstracts for V. J. Donnay (1996, *Ergodic Theory Dynam. Systems* 16(5), 975–1010, `10.1017/S0143385700010142`) and (1999, *J. Stat. Phys.* 96(5–6), 1021–1048, `10.1023/A:1004688200435`). Restated `proof.md` §§1, 4, `README.md`, and `#14445` to credit Donnay for proving non-ergodicity of two particles with smooth finite-range Lennard-Jones-type potentials on $\mathbb{T}^2$ and specify exactly what Theorem 2(b) adds. (Caught and rejected a bogus DOI returned by web search prior to Crossref verification.)
   - *(Point 2 — Interacting equilibrium $S(k_1)/N^2$):* Replaced the erroneous claim that $S(k_1)/N^2 \to 1/N$ with exact interacting microcanonical equilibrium values: exact 80-dps Arb Bessel $J_1$ formula at $N=2$ ($0.46462000756087982337 \pm 1.73\times 10^{-21}$) and 8-chain exact microcanonical MCMC (`eq_micro`, Slurm `64200092`, $\hat{R}_S \le 1.00001$) at $N=2, 4, 8, 16$ (`0.46398`, `0.24775`, `0.13537`, `0.07193`), labeling $1/N$ explicitly as the ideal-gas (non-interacting) reference.
   - *(Point 3 — Rigorous interval AD enclosures):* Replaced all centred-difference estimates of $\Theta', \Theta'', \Theta''', \Theta'(E, 0)$ and float-midpoint evaluation of $\tau_1$ in `src/pc629_verify.py` with rigorous 80-dps `arb`/`acb` automatic differentiation (`Jet3` implicit-function Hensel lift + Horner quotient + termwise `acb.integral` + certified $\partial H/\partial s$ cap error bounds for $k=0..3$; `Biv3` exact bivariate degree-3 Taylor expansion of $P_1$ and pure `acb` Birkhoff normal form). Caught a `Biv3.inv` constant-term bug immediately via `assert det_m1.contains(1)` (returned `1.5491 = E`), fixed to `Biv3(ic)`, and verified `det_M1`, `c01`, and `Re(g21/lam)` all rigorously contain `0`, while `tau_1 in [-720209.67680 +/- 6.65e-6]` excludes `0`. Expanded tamper suite to 45/45 tests.
