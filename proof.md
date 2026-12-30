# Non-Chaotic Measure, Certified Attractive-Rainbow Elliptic Islands, and Microcanonical Scaling in a Smooth Finite-Range Lennard-Jones Gas

**Problem:** OpenRSI Physics Commons `PC-629` (Simon Problem 2B — *Approach to equilibrium in a Hamiltonian gas with attractive forces*)  
**Scope:** Strictly a **partial result**. Does **not** prove Wightman's conjecture that the dominant ergodic component has relative Liouville measure tending to $1$ as $V \to \infty$ at fixed positive density $\rho > 0$ for general $N \ge 3$.

---

## 1. Literature Audit and Relationship to Prior Submissions

1. **Problem origin and kinetic-limit boundary.** Simon (1984, Problem 2B, p. 428) asked whether a large classical system with forces that are attractive at suitable distances has a dominant ergodic component whose measure tends to $1$ in the thermodynamic limit at fixed density, or admits an alternative rigorous mechanism for approach to equilibrium without finite-volume ergodicity. Rigorous derivations of the Boltzmann equation hold only in the vanishing-density **Boltzmann–Grad scaling** ($N \varepsilon^{d-1} \sim 1$, $\rho \to 0$):
   - Pulvirenti, Saffirio & Simonella (2014, `arXiv:1301.2514v2`, §8, Hypothesis $1'$) extend short-time validity to stable finite-range radial potentials allowing attraction (including truncated Lennard-Jones).
   - Deng, Hani & Ma (2024/2026, `arXiv:2408.07818v4`) prove long-time hard-sphere validity on the lifespan of a regular Boltzmann solution.
   - OpenAI Math Release preprint No. 364 (23 Sep 2026, Theorem A, p. 3; Assumption 2.1, p. 7) extends regular-lifespan $L^1$ convergence of fixed-order factorial marginals in $d=3$ to stable finite-range radial potentials allowing attraction, without an explicit convergence rate.
   - Deng, Jiang & Wu (15 Nov 2026, `arXiv:2611.20208v1`, Remark 1.10) prove long-time validity with an explicit rate $\varepsilon^\theta$ uniformly for $s \le |\log\varepsilon|$ in all $d \ge 2$ for short-range **repulsive** potentials, explicitly contrasting their molecule/box cutting method against OpenAI preprint No. 364.
   None of these results address fixed positive density $\rho > 0$.

2. **Prior accepted `PC-629` submissions (credited, not duplicated).**
   - **`#6399` (Hancheng Li, AI-checked, Grade B):** In elongated $W \times W \times W^7$ boxes at $\rho=1$, $e \in [2,3]$, proves an equilibrium shear bound $O(W^{-3/4})$ on transverse density harmonics $A_k$ and dynamical dephasing $\mathbb{E}|A_k(t)|^2 \le 2/W + \min(1, 4/(|k|^2 t^2))$ for $t \le W^{5/4}$ via free Galilean translation of independently boosted non-interacting slabs.
   - **`#10651` (Denis Titov, AI-checked, Grade B):** On a specially prepared lattice of bound pairs in periodic squares at $\rho = 1/800$, $e \in [-0.501,-0.499]$, splits the dynamics into a linear wave of pair centres plus independent bound-pair orbits with separately conserved energies, proving $O(N^{-1/4}+t^{-1})$ RMS deviation on selected velocity/force readings while lattice order persists ($|N^{-1}\sum_j \exp(2\pi i q_{j,1}/40)| > 0.96$).
   - **`#4648` (Ruogu Li, upheld citation challenge):** Added the direct URL and theorem locator for Theorem A in `PC-000629` `settled[3]`.

3. **Prior results on smooth two-particle systems and textbook references (credited, not claimed as new).**
   - **V. J. Donnay (1996)**, *Elliptic islands in generalized Sinai billiards*, *Ergodic Theory and Dynamical Systems* 16(5), 975–1010 (`10.1017/S0143385700010142`), proves non-ergodicity for generalized Sinai billiards and applies this to smooth finite-range potentials (repelling and Lennard-Jones-type) on the two-torus by constructing elliptic periodic orbits with nonzero first Birkhoff invariant (checked with Mathematica).
   - **V. J. Donnay (1999)**, *Non-ergodicity of Two Particles Interacting via a Smooth Potential*, *Journal of Statistical Physics* 96(5–6), 1021–1048 (`10.1023/A:1004688200435`), examines two point particles interacting via a smooth finite-range Lennard-Jones-type potential on $\mathbb{T}^2$ and exhibits situations possessing a stable elliptic periodic orbit, proving non-ergodicity (contrasting with two-particle hard-disk systems).
   - Ruelle's cell-decomposition stability criterion (Ruelle 1969, *Statistical Mechanics: Rigorous Results*, §3.2).
   - The Lennard-Jones 12-6 orbiting threshold $r_* = 5^{1/6}\sigma$, $E_{\mathrm{orb}} = \frac{4}{5}\epsilon$, $b_* = 3\cdot 5^{-1/3}\sigma$ (Hirschfelder, Curtiss & Bird 1954).
   - Elliptic islands in smooth approximations to dispersing billiards (Rom-Kedar & Turaev 1999, *Physica D* 130, 187–210).
   - Moser's Twist Theorem (1962) and Birkhoff normal form for area-preserving twist maps.
   - The MEGNO chaos indicator (Cincotta & Simó 2000, *A&AS* 147, 205–228), Yoshida's 4th-order symplectic integrator (1990), and Posch & Hoover's (1988, *Phys. Rev. A* 38, 473) Lyapunov study of Lennard-Jones fluids.

4. **What this submission adds.**
   Neither `#6399` nor `#10651` executes the official `PC-629` `entry_point` (*"Numerically estimate the measure of non-chaotic regions versus $N$ for a small Lennard-Jones system at fixed density"*). For $N = 2$ on $\mathbb{T}^2$, Donnay (1996, 1999) **already proved** non-ergodicity via elliptic periodic orbits for smooth finite-range Lennard-Jones-type potentials; we **do not** claim priority for that existence statement. What Theorem 2(b) adds to Donnay (1996, 1999) is a concrete, self-contained, reproducible realization on the **same fixed $C^\infty$ potential $\phi(r)$** used across our $N = 2\text{--}24$ scaling scan (at $\rho = 1/20$, $e = 15491/20000 = 0.77455$, without tuning the potential to engineer an island), featuring: (i) rigorous 80-dps `python-flint` Arb automatic-differentiation (`Jet3` / `Biv3`) interval enclosures for $\Theta, \Theta', \Theta'', \Theta''', r_t, DP_1, \mathrm{Tr}\,M_1, \mathrm{Tr}\,M_4$, and the first Birkhoff twist coefficient $\tau_1$ (no finite differences or float midpoints); (ii) an independent 4D ISO C++17 symplectic ODE closure and monodromy cross-check; (iii) a repulsive-core hyperbolic negative control at the same $(E, \rho)$; and (iv) nested MEGNO area measurements converging to Poincaré-section fraction $1.41 \times 10^{-8}$, explaining quantitatively why blind Monte Carlo ($M \le 240$) misses such islands above $E_{\mathrm{orb}}$.

---

## 2. Model Definition

In reduced units $\sigma = \epsilon = m = 1$, consider $N$ identical classical particles on the periodic torus $\mathbb{T}_L^d = [0, L)^d$ ($d \in \{2, 3\}$) at fixed number density $\rho = N / L^d$ with $L > 2 r_c = 5$ (exact minimum-image interaction, zero self-image overlap), Hamiltonian
$$H(q, p) = \frac{1}{2}\sum_{i=1}^N |p_i|^2 + \sum_{1 \le i < j \le N} \phi\big(d_{\mathbb{T}}(q_i, q_j)\big), \qquad \sum_{i=1}^N p_i = 0, \qquad H = E_{\mathrm{tot}} = e N,$$
and radial pair potential
$$\phi_{\mathrm{LJ}}(r) = 4(r^{-12} - r^{-6}), \qquad S(u) = \frac{1}{1 + \exp\!\left(\frac{1}{1-u} - \frac{1}{u}\right)} \quad (u \in (0,1)),$$
$$\phi(r) = \begin{cases} \phi_{\mathrm{LJ}}(r), & 0 < r \le r_s = 2, \\ \phi_{\mathrm{LJ}}(r)\,S\!\big(2(r - 2)\big), & 2 < r < r_c = \tfrac{5}{2}, \\ 0, & r \ge \tfrac{5}{2}. \end{cases}$$

---

## 3. Theorem 1 — Regularity, Certified Ruelle Stability, Orbiting Point, and Virial Scale

**Statement.** For the potential $\phi(r)$ defined above:
1. *(Regularity and monotone attractive well.)* $\phi \in C^\infty(\mathbb{R}^d \setminus \{0\})$, $\phi(r) = 0$ for $r \ge 5/2$, $\phi(r) \sim 4 r^{-12} \to +\infty$ as $r \to 0^+$, exact zero at $r_z = 1$, global minimum $\phi(r_0) = -1$ at $r_0 = 2^{1/6}$, inflection point $r_{\mathrm{infl}} = (26/7)^{1/6}$, and $\phi'(r) > 0$ strictly on $(2^{1/6}, 5/2)$ (no spurious repulsive barrier). In particular, $\phi$ satisfies Hypothesis $1'$ of `arXiv:1301.2514v2` (§8) and Assumption 2.1 of OpenAI preprint No. 364 (p. 7).
2. *(Certified Ruelle stability.)* For every $N \ge 1$ and all configurations $q_1, \dots, q_N \in \mathbb{R}^d$,
   $$\sum_{1 \le i < j \le N} \phi(|q_i - q_j|) \ge -B_d N,$$
   with certified 80-dps Arb constants $B_2^{\mathrm{cert}} \le 23.43571485298494$ ($a = 14/25$) and $B_3^{\mathrm{cert}} \le 344.3846954304224$ ($a = 37/100$). On the periodic tori used below, the corresponding certified bounds are $B_{\mathbb{T}}(2, \sqrt{40}) \le 25.3137$, $B_{\mathbb{T}}(2, \sqrt{80/3}) \le 25.7235$, and $B_{\mathbb{T}}(3, (400/3)^{1/3}) \le 354.0093$.
3. *(Exact orbiting point — credited to Hirschfelder–Curtiss–Bird 1954 for LJ 12-6.)* Because $r_* = 5^{1/6} \approx 1.30766 < r_s = 2$, $\phi$ shares the exact two-body orbiting point $E_{\mathrm{orb}} = 4/5$, $b_*^2 = 9\cdot 5^{1/3}/5$ ($b_* \approx 1.75441$).
4. *(Certified second virial coefficient and Boyle temperatures.)* For $B_2^{(d)}(T) = -\frac{1}{2}\int_{\mathbb{R}^d}(e^{-\phi(|r|)/T}-1)\,dr$, certified 80-dps Arb integration (`acb.integral`) yields Boyle temperatures
   $$T_B^{(2)} \in [1.486978401795561,\; 1.486978401795568], \qquad T_B^{(3)} \in [2.990438808051295,\; 2.990438808051305],$$
   compared to untruncated 3D LJ 12-6 $T_B^{(3,\mathrm{LJ})} \in [3.417928023049107,\; 3.417928023049118]$.

**Proof.**
- *(1)* Since $S(u) = \sigma(u^{-1} - (1-u)^{-1})$ has all derivatives vanishing as $u \to 0^+$ and $u \to 1^-$, all derivatives of $\phi$ match at $r=2$ and $r=5/2$. On $(2^{1/6}, 2]$, $\phi'(r) = 24 r^{-7}(1 - 2 r^{-6}) > 0$ (verified symbolically and via a 100-interval monotonic lower-bound cover on $[r_0 + 10^{-4}, 2]$). On $(2, 5/2)$, $\phi'(r) = \phi_{\mathrm{LJ}}'(r) S(u) + 2\phi_{\mathrm{LJ}}(r) S'(u) > 0$ because $\phi_{\mathrm{LJ}} < 0$, $\phi_{\mathrm{LJ}}' > 0$ (certified on $[2, 5/2]$), $S \in (0, 1)$, and $S'(u) = -S(1-S)(u^{-2} + (1-u)^{-2}) < 0$.
- *(2)* Partition $\mathbb{R}^d$ into disjoint half-open cubes $Q_\alpha$ of side $a$ with diagonal $r_1 = a\sqrt{d} < r_0 = 2^{1/6}$. Let $n_\alpha = \#\{i : q_i \in Q_\alpha\}$. Inside each cube, every pair has $r_{ij} \le r_1 < r_0$, so $\phi(r_{ij}) \ge A := \phi(r_1)$. Between distinct cubes $Q_\alpha, Q_\beta$ with minimum Euclidean separation $d_{\min}(\beta - \alpha) = \big(\sum_{j=1}^d \max(0, |\beta_j - \alpha_j| - 1)^2 a^2\big)^{1/2} < r_c$, monotonicity of $\phi$ on $[r_0, r_c)$ and $\phi \ge -1$ on $(0, r_0]$ give $\phi(r_{ij}) \ge -w(\beta - \alpha)$, where $w(m) = 1$ if $d_{\min}(m) \le r_0$, $w(m) = -\phi(d_{\min}(m))$ if $r_0 < d_{\min}(m) < r_c$, and $0$ otherwise. Using $w(-m) = w(m)$ and AM-GM $n_\alpha n_\beta \le (n_\alpha^2 + n_\beta^2)/2$,
  $$U(q) \ge \sum_\alpha \frac{A}{2} n_\alpha(n_\alpha - 1) - \frac{1}{2}\sum_{\alpha \ne \beta} w(\beta - \alpha)\,\frac{n_\alpha^2 + n_\beta^2}{2} = \sum_\alpha \left[\frac{A - S_{\mathrm{neg}}}{2} n_\alpha^2 - \frac{A}{2} n_\alpha\right],$$
  where $S_{\mathrm{neg}} = \sum_{m \ne 0} w(m)$. Whenever $A \ge S_{\mathrm{neg}}$, every integer $n_\alpha \ge 0$ satisfies $n_\alpha^2 \ge n_\alpha$, hence $U(q) \ge -\frac{1}{2} S_{\mathrm{neg}} \sum_\alpha n_\alpha = -B_d N$ with $B_d = S_{\mathrm{neg}}/2$. Arb certifies:
  - $d=2, a=14/25$: $r_1 \approx 0.79196$, $A \approx 49.49663$, $S_{\mathrm{neg}} \approx 46.87143$, margin $+2.62520 > 0$, $100$ neighbour cubes, $B_2^{\mathrm{cert}} \approx 23.43571$ (check: 2D triangular lattice energy per particle $e_{\mathrm{tri}} \approx -3.26650 > -B_2^{\mathrm{cert}}$).
  - $d=3, a=37/100$: $r_1 \approx 0.64086$, $A \approx 775.77063$, $S_{\mathrm{neg}} \approx 688.76939$, margin $+87.00124 > 0$, $2342$ neighbour cubes, $B_3^{\mathrm{cert}} \approx 344.38470$ (check: 3D FCC lattice energy per particle $e_{\mathrm{FCC}} \approx -7.67235 > -B_3^{\mathrm{cert}}$).
  On $\mathbb{T}_L^d$ ($L \ge 2 r_c$), partitioning into $K_L^d$ sub-cubes of side $a_L = L / \lceil L/a \rceil \le a$ gives the identical proof over $m \in (\mathbb{Z}/K_L\mathbb{Z})^d \setminus \{0\}$.
- *(3)* Verified symbolically in SymPy (`d2 + 3*d1/r = 0` at $r_* = 5^{1/6}$, $E_{\mathrm{orb}} = 4/5$, $b_*^2 = 9\cdot 5^{1/3}/5$).
- *(4)* Split $[0, 5/2]$ at $0.5, 1, 2$ and evaluate each analytic piece with `acb.integral` (`rel_tol = 1e-26`). On $[0, 0.5]$, $\phi(r) \ge \phi(0.5) = 16128$ yields a certified tail ball. On $[2, 2+\varepsilon]$ and $[5/2-\varepsilon, 5/2]$ ($\varepsilon = 1/500$), $1 - S(1/250) < e^{-248}$ and $S(249/250) < e^{-248}$. Independent 256-node composite Gauss-Legendre agrees with $B_2^{(2)}(1.0) = -0.948676$ to $1.89 \times 10^{-15}$. $\square$

| $T$ | $B_2^{(2)}(T)$ | $B_2^{(3)}(T)$ (truncated) | $B_2^{(3,\mathrm{LJ})}(T)$ (untruncated) |
| ---: | ---: | ---: | ---: |
| 0.5 | $-5.735121$ | $-16.765632$ | $-18.263556$ |
| 1.0 | $-0.948676$ | $-4.571614$ | $-5.315745$ |
| 1.5 | $+0.014913$ | $-2.020097$ | $-2.515124$ |
| 2.0 | $+0.412830$ | $-0.943622$ | $-1.314495$ |
| 3.0 | $+0.755478$ | $+0.005640$ | $-0.241345$ |
| 5.0 | $+0.979864$ | $+0.657723$ | $+0.509657$ |

---

## 4. Theorem 2 — Exact Non-Ergodicity & Certified Positive-Measure Islands for $N = 2$ on $\mathbb{T}_L^2$

In the centre-of-mass frame ($\mathbf{P} = 0$, reduced mass $\mu = 1/2$), $N = 2$ particles on $\mathbb{T}_L^2$ at fixed density $\rho = 2/L^2 < 2/25 = 0.08$ ($r_c = 5/2 < L/2$) obey the 2-DOF Hamiltonian $H_{\mathrm{rel}}(\mathbf{r}, \mathbf{p}) = |\mathbf{p}|^2 + \phi(d_{\mathbb{T}}(\mathbf{r}, 0)) = E = 2e$ — a smooth periodic Lorentz gas with a repulsive core and attractive well.

*Prior-work attribution:* Non-ergodicity of two particles interacting via a smooth finite-range Lennard-Jones-type potential on $\mathbb{T}^2$ via elliptic periodic orbits was already established by Donnay (1996, *Ergodic Theory Dynam. Systems* 16, 975–1010; 1999, *J. Stat. Phys.* 96, 1021–1048). Theorem 2(b) does not claim priority for that phenomenon; it supplies an explicit, fully interval-enclosed instance on the fixed potential $\phi(r)$ of our $N = 2\text{--}24$ study (via rigorous 80-dps Arb `Jet3`/`Biv3` automatic differentiation with no finite differences or float midpoints), cross-checked by 4D C++17 ODE integration, contrasted with a hyperbolic repulsive-core bounce at the same $(E, \rho)$, and endowed with a direct converged island-area estimate.

**Statement (three distinct non-ergodic regimes at $\rho = 1/20$, $L = \sqrt{40}$).**
- **(a) Negative energy ($e \in (-1/2, 0)$):** Every trajectory satisfies $\phi(d_{\mathbb{T}}(\mathbf{r}, 0)) \le E < 0$, stays strictly inside $|\mathbf{r}| < 5/2 < L/2$ without crossing the torus boundary, conserves relative angular momentum $L_z$, and is completely integrable ($f_{\mathrm{reg}} = 1$).
- **(b) Positive energy above the orbiting threshold ($e = 15491/20000 = 0.77455$, $E = 15491/10000 = 1.5491 > E_{\mathrm{orb}} = 4/5$):** There exists a symmetric clockwise period-4 periodic orbit of the relative flow deflecting by $\Theta(E, b_0) = -\pi/2$ at four adjacent lattice images $(0,0)\to(0,-L)\to(-L,-L)\to(-L,0)\to(0,0)$ with rigorous 80-dps `python-flint` Arb (`Jet3` / `Biv3` automatic differentiation) enclosures:
  - impact parameter $b_0 \in [1.5195512952319949256 \pm 3.92\times 10^{-20}]$, $\Theta(E, b_0) + \pi/2 \in [\pm 1.40\times 10^{-17}]$ (contains $0$), turning radius $r_{\min} \in [1.225729834278666377 \pm 5.61\times 10^{-19}] > 1 > 0$, scatterer clearance $L - b_0 = 4.805004 \pm 3.6\times 10^{-14} > r_c = 2.5$;
  - derivatives $\Theta'(E, b_0) \in [-0.4238441495070 \pm 4.97\times 10^{-14}]$, $\Theta''(E, b_0) \in [348.40781057995 \pm 7.44\times 10^{-12}]$, $\Theta'''(E, b_0) \in [6919.2084346 \pm 4.32\times 10^{-8}]$;
  - symmetry-reduced 1-step canonical Poincaré map $P_1(y, p_y)$ on $x = -L/2$ having $\det DP_1 \in [1.000000000000 \pm 5.20\times 10^{-14}]$ (contains $1$), $\mathrm{Tr}\,M_1 \in [-0.6806257707584 \pm 5.81\times 10^{-14}] \subset (-2, 2)$, and $\mathrm{Tr}\,M_4 \in [0.361596137214 \pm 2.10\times 10^{-13}] \subset (-2, 2)$, strictly avoiding all resonances $e^{ik\omega} = 1$ for $k = 1, 2, 3, 4$ on both $M_1$ and $M_4$;
  - first Birkhoff twist coefficient $\tau_1 = \mathrm{Im}(g_{21}/\lambda) \in [-720209.67680 \pm 6.65\times 10^{-6}]$ (strictly bounded away from $0$; antilinear coefficient $c_{01}$ contains $0$; area-preservation check $\mathrm{Re}(g_{21}/\lambda) \in [\pm 2.30\times 10^{-6}]$ contains $0$; independent direct-iteration rotation-number sanity check $\tau_1^{\mathrm{iter}} = -7.15535\times 10^5$, relative discrepancy $0.65\%$).
  Since $P_1$ is $C^\infty$ near $(b_0, 0)$ (as $r_{\min} > 1$), Moser's Twist Theorem (1962) implies a positive-2D-measure Cantor family of invariant curves around $(b_0, 0)$, hence a **strictly positive 3D Liouville-measure non-ergodic invariant island** on $\Sigma_{N=2, E, \mathbf{P}=0}$. Direct 4D ISO C++17 symplectic ODE integration (`verify_p4`, $\Delta t = 2\times 10^{-5}$) closes in $T_4 = 12.6064977044$ with `close_y = -5.28e-13`, `close_py = -6.40e-14`, `det_M4 = 1.00000000001254`, `dE = 2.76e-13`, and `Tr_M4 = 0.361596138852571` (agreeing with Arb to $1.6\times 10^{-9}$).
  - *Negative control (repulsive core, rigorous `Jet3` AD at $b=0$):* At the exact same $(E, \rho)$, the head-on repulsive-core bounce ($b = 0$, $\Theta = \pi$) has $\Theta'(E, 0) \in [-2.0324842807397472965 \pm 3.78\times 10^{-20}] < 0$, giving $|\mathrm{Tr}\,M_1^{\mathrm{rep}}| \in [14.8545592712533990 \pm 9.73\times 10^{-18}] > 2$ and $\mathrm{Tr}\,M_2^{\mathrm{rep}} \in [218.657931143180312 \pm 8.16\times 10^{-17}] > 2$ (strictly hyperbolic). Thus the attractive well's rainbow minimum ($\Theta'(E, b_R) = 0$, near $E_{\mathrm{rain}}^{(4)} \approx 1.54922$) creates the elliptic island.
  - *Direct island area measurement (Slurm `64172499`):* Two nested MEGNO grid scans ($35\times 35 = 1225$ points each) converge to $2.2\%$ across a $6\times$ zoom in box area:
    - coarse (`box_area = 9.6e-6`, $T = 1200$): $28/1225$ regular $\implies$ area $2.194 \times 10^{-7}$ (section fraction $1.394 \times 10^{-8}$);
    - fine (`box_area = 1.6e-6`, $T = 2000$): $172/1225$ regular $\implies$ area $2.247 \times 10^{-7}$ (section fraction $1.427 \times 10^{-8}$).
    *(Remark: a second attractive-rainbow family of period-2 orbits, $\Theta = -\pi$, crosses its rainbow threshold near $E_{\mathrm{rain}}^{(2)} \approx 1.01405$, i.e. $e \approx 0.507$.)*
- **(c) Positive energy below the orbiting threshold ($e \in (0, 2/5)$, i.e. $0 < E < E_{\mathrm{orb}} = 4/5$):** Without assuming unimodality of the effective potential $V_{\mathrm{eff}}(r; L) = \phi(r) + L^2/r^2$ on the smoothstep tail (note: $V_{\mathrm{top}}(r) = \phi(r) + \frac{1}{2} r \phi'(r)$ is strictly decreasing from $4/5$ to $123/1024 \approx 0.12012$ on $[r_*, 2]$, and has a secondary smoothstep peak $\approx 0.20107$ near $r = 2.1711$), a state $(r, \mathbf{p})$ with $r \in [r_E, r_c)$ is permanently trapped inside $r < r_c$ whenever $\sup_{s \in [r, r_c]} V_{\mathrm{eff}}(s; L) > E$, equivalently
  $$L^2 > L_{\mathrm{crit}}^2(r, E) := \inf_{s \in [r,\,r_c]} s^2\big(E - \phi(s)\big).$$
  Integrating the angular fraction $\frac{2}{\pi}\arccos\!\big(\sqrt{L_{\mathrm{crit}}^2 / (r^2(E-\phi(r)))}\big)$ over the exact 2D microcanonical configuration area $V - \pi r_E^2$ gives the exact trapped integrable fraction:

| $e$ | $E_{\mathrm{rel}} = 2e$ | $r_E$ | Exact $f_{\mathrm{cent}}(N=2, \rho=0.05, e)$ |
| ---: | ---: | ---: | ---: |
| 0.05 | 0.10 | 0.99599 | **0.116508** |
| 0.10 | 0.20 | 0.99226 | **0.043652** |
| 0.20 | 0.40 | 0.98550 | **0.017353** |
| 0.30 | 0.60 | 0.97948 | **0.005786** |
| 0.38 | 0.76 | 0.97510 | **0.000711** |
| 0.40 | 0.80 | 0.97406 | **0.000000** |
| 0.50 | 1.00 | 0.96912 | **0.000000** |

**Proof of (b).** Since $\phi(r) \equiv 0$ for $r \ge 5/2$ and $L - b_0 > 5/2$, the exact one-leg scattering deflection angle is
$$\Theta(E, b) = \pi - 2\arcsin(b/r_c) - 2\int_{r_t(E,b)}^{r_c} \frac{b\,dr}{r^2\sqrt{1 - \phi(r)/E - b^2/r^2}}.$$
On $[r_t, 2]$, $\phi = \phi_{\mathrm{LJ}}$, so $r^{12}(1 - \phi(r)/E - b^2/r^2) = (r - r_t) Q(r)$ factors exactly via Horner division (remainder interval verified to contain $0$), removing the endpoint singularity under $r = r_t + (2 - r_t) t^2$. On $[2, 5/2]$, `acb.integral` handles the smoothstep tail with analytic caps of width $1/500$ ($|S_{\mathrm{err}}| < e^{-248}$). Sign change across $[1.5194, 1.5197]$ proves existence of $b_0$ by the IVT. For the canonical section $x = -L/2$ in $(y, p_y = \sqrt{E}\sin\alpha)$,
$$b = y\cos\alpha + \tfrac{L}{2}\sin\alpha, \quad \delta = \alpha + \Theta(E, b) + \tfrac{\pi}{2}, \quad y' = \frac{b + \frac{L}{2}\sin\delta}{\cos\delta}, \quad p_y' = \sqrt{E}\sin\delta.$$
Exact Jacobian multiplication gives $\det DP_1 \equiv 1$ and $\mathrm{Tr}\,M_1 = 2 + L\Theta'(E, b_0)$, $\mathrm{Tr}\,M_4 = (\mathrm{Tr}\,M_1^2 - 2)^2 - 2$. In `src/pc629_verify.py`, we replace all finite differences and float midpoints by rigorous degree-3 truncated power-series automatic differentiation over 80-dps `arb`/`acb` intervals (`Jet3` for $\Theta(E, b_0 + \delta)$ via implicit-function Hensel lifting of $P(r_t, b) = 0$ mod $\delta^4$, exact Horner quotient division, termwise `acb.integral` under the integral sign, and certified $\partial H/\partial s$ cap error bounds at every order $k = 0,1,2,3$; `Biv3` for the bivariate degree-3 Taylor jet of $P_1(q, p)$ and exact `acb` evaluation of $c_{jk}, h_{jk}, g_{21}$, and $\tau_1 = \mathrm{Im}(g_{21}/\lambda)$). All polynomial remainders, $\det DP_1 - 1$, $c_{01}$, and $\mathrm{Re}(g_{21}/\lambda)$ rigorously enclose $0$, while $\tau_1 \in [-720209.67680 \pm 6.65\times 10^{-6}]$ excludes $0$. *(Note: `f_cent` in part (c) is high-precision numerical quadrature on the exact suffix-minimum integral with `n_grid = 8000`.)* $\square$

---

## 5. Theorem 3 — Microcanonical Measure of Non-Chaotic Regions vs $N$ (Official `entry_point`)

We sample the exact microcanonical energy surface $\Sigma_{N, E, \mathbf{P}=0}$ via multi-chain Metropolis–Hastings MCMC on the exact induced configuration density $\pi(q) \propto (E_{\mathrm{tot}} - U(q))^{\frac{d(N-1)}{2}-1}\mathbf{1}_{U(q) < E_{\mathrm{tot}}}$ (4 independent chains, local Gaussian + global torus-jump moves, $\hat{R}_U \le 1.057$), draw momenta uniformly on the constrained kinetic sphere $\{\sum p_i = 0, \frac{1}{2}\sum|p_i|^2 = E_{\mathrm{tot}} - U(q)\}$, and propagate $(\mathbf{q}, \mathbf{p}, \delta\mathbf{q}, \delta\mathbf{p})$ with a 4th-order Yoshida symplectic integrator and exact analytical Hessian variational equations (zero-warning ISO C++17, `dP_max <= 8.27e-13`, `0` failed trajectories). A trajectory is flagged regular if its time-averaged MEGNO satisfies $\bar{Y}(T) < 4$ (with sensitivity checks at $Y_c \in \{3, 6, 10\}$ and checkpoints $T/8, T/4, T/2, T$).

**Summary of Slurm production runs (`64171949`, `64172499`, `64173704`; 54 configs, 8,940 trajectories, 0 failed, `max_dP <= 8.27e-13`, `max_Rhat_U <= 1.0567`):**

### Sub-orbiting regime ($0 < e < E_{\mathrm{orb}}/2 = 0.40$; 2D, $\rho = 0.05$, $T = 2000$)

The blind microcanonical MCMC+MEGNO counts match the exact analytical Theorem 2(c) centrifugal-trap fraction at $N = 2$ across all three energies, with identical counts across every threshold $Y_c \in \{3, 4, 6, 10\}$ (clean bimodal gap between $\bar{Y} \approx 2$ and chaotic $\bar{Y} \gg 10$), and collapse immediately to $0$ once a third particle breaks angular-momentum conservation:

| $e$ | Exact $f_{\mathrm{cent}}(N{=}2)$ | $N{=}2$ $k/M$ ($f_{\mathrm{reg}}$, CP95) | $N{=}3$ $k/M$ (CP95 hi) | $N{=}4$ $k/M$ (CP95 hi) | $N{=}6$ $k/M$ (CP95 hi) | $N{=}8$ $k/M$ (CP95 hi) | $\lambda_1$: $N{=}2\to 3\to 4\to 6\to 8$ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 0.05 | 0.1165 | 29/240 (0.1208, [0.0824, 0.1689]) | 0/240 (0.0153) | 0/240 (0.0153) | 0/200 (0.0183) | 0/160 (0.0228) | $0.2568 \to 0.3551 \to 0.5596 \to 0.8453 \to 1.0380$ |
| 0.10 | 0.0437 | 12/240 (0.0500, [0.0261, 0.0857]) | 0/240 (0.0153) | 0/240 (0.0153) | 0/200 (0.0183) | 0/160 (0.0228) | $0.3693 \to 0.3929 \to 0.5426 \to 0.7944 \to 0.9765$ |
| 0.20 | 0.0174 | 3/240 (0.0125, [0.0026, 0.0361]) | 0/240 (0.0153) | 0/240 (0.0153) | 0/120 (0.0303) | 0/120 (0.0303) | $0.5119 \to 0.4820 \to 0.5656 \to 0.7451 \to 0.8899$ |

- *Honest note on AIC/BIC scaling fits:* In the $e=0.05$ series, the automated binomial likelihood comparison prefers `power_law` over `exponential` ($\Delta\mathrm{AIC} = -7.035$, vs `inconclusive` at $e=0.10$ with $-1.938$ and $e=0.20$ with $-0.239$). Because **only $N=2$ has nonzero regular counts** while all $N \ge 3$ vanish identically, a two-parameter curve fit ($C N^{-\beta}$ or $A e^{-\alpha N}$) is structurally degenerate and **does not establish an asymptotic power-law or exponential decay exponent**. The physically meaningful finding is the sharp discontinuous collapse of the macroscopic $N=2$ centrifugal-trap measure from $12.1\%$ ($e=0.05$), $5.0\%$ ($e=0.10$), and $1.25\%$ ($e=0.20$) to $\le 1.53\%$ (95% CP) at $N=3$, accompanied at $e=0.05$ by a $4.0\times$ surge in $\lambda_1$ ($0.2568 \to 1.0380$) as pair binding releases kinetic energy to spectators.
- *Unbiased orbit check:* At $e=0.20$, $\Delta t=0.01$ (`traj 49`), $\bar{Y}(250, 500, 1000, 2000) = (1.9555, 1.9745, 1.9856, 1.9918) \to 2$, $\lambda_1(T) = (0.0259, 0.0148, 0.0079, 0.0044) \sim (\ln T)/T$, `U0/N = -0.2485`, `n_int0 = 1`, `n_bound0 = 0` — a direct positive-energy centrifugally trapped integrable orbit.

### Above-orbiting regime ($e \ge E_{\mathrm{orb}}/2 = 0.40$)

- **2D, $\rho = 0.05$, $e = 0.50$ ($T < T_B^{(2)} = 1.487$; $T = 4000, \Delta t = 0.005$ for $N\in\{2,3,4,6\}$; $T = 2000, \Delta t = 0.0025$ for $N=8$; $T = 2000, \Delta t = 0.01$ for $N\in\{5,12,16,24\}$):**
  - $0$ regular trajectories detected at every $N \in \{2, 3, 4, 5, 6, 8, 12, 16, 24\}$ (95% CP upper bounds: $0.0153$ for $M=240$, $0.0183$ for $M=200$, $0.0228$ for $M=160$, $0.0303$ for $M=120$, $0.0451$ for $M=80$).
  - Mean chaotic MLE dips from $N=2$ to $N=3$ and then grows monotonically: $0.7542\ (2) \to 0.6793\ (3) \to 0.7044\ (4) \to 0.7460\ (5) \to 0.7850\ (6) \to 0.8592\ (8) \to 0.9656\ (12) \to 1.0373\ (16) \to 1.1449\ (24)$.
  - Three-level $\Delta t$-convergence check at $e=0.50$ ($T=2000$):
    - $N=2$: $\Delta t = 0.01 \to 0.005 \to 0.0025$ reduces $\max\Delta E/E_{\mathrm{tot}}$ from $3.1\times 10^{-3} \to 1.8\times 10^{-4} \to 1.1\times 10^{-5}$ ($17\times$, $16.4\times$, matching 4th-order $2^4=16$), while $\lambda_1 = 0.7556 \to 0.7542 \to 0.7535$.
    - $N=4$: $\Delta t = 0.01 \to 0.005 \to 0.0025$ reduces $\max\Delta E/E_{\mathrm{tot}}$ from $6.1\times 10^{-3} \to 6.0\times 10^{-4} \to 4.4\times 10^{-5}$, while $\lambda_1 = 0.7033 \to 0.7044 \to 0.7044$.
    - $N=8$: $\Delta t = 0.01 \to 0.0025$ reduces $\max\Delta E/E_{\mathrm{tot}}$ from $3.8\times 10^{-3} \to 3.1\times 10^{-5}$, while $\lambda_1 = 0.8574 \to 0.8592$.
- **2D, $\rho = 0.05$, $e = 1.50$ ($\approx T_B^{(2)}$) & $e = 3.00$ ($> T_B^{(2)}$, $\Delta t = 0.005$):**
  - $0$ regular trajectories across all tested $N$ ($N=2,3,4,6,8$ at $e=1.50$; $N=2,3,4,6,8,12$ at $e=3.00$).
  - Same $N=3$ dip and monotonic growth of $\lambda_1(N)$: $e=1.50$: $1.0935 \to 1.0016 \to 1.0076 \to 1.0548 \to 1.0991$; $e=3.00$: $1.3748 \to 1.2861 \to 1.2929 \to 1.3465 \to 1.3949 \to 1.4638$.
- **2D, $\rho = 0.15$, $e = 0.50$ ($N=4,6,8,12$, $M=120$):** $0/120$ each; $\lambda_1(N)$ rises from $1.4490$ to $1.7331$ (roughly $2\times$ higher than $\rho=0.05$).
- **3D, $\rho = 0.015$, $e = 0.50$ ($N=2,3,4,6,8$, $M=100$):** $0/100$ each; $\lambda_1(N)$ increases monotonically from $0.6208\ (N=2)$ to $0.8461\ (N=8)$.

*(Note on energy conservation: worst-case $\max \Delta E / E_{\mathrm{tot}} = 1.99\times 10^{-2}$ across $\Delta t = 0.01$ runs, $4.60\times 10^{-3}$ across $\Delta t \le 0.005$ runs, and $\le 4.4\times 10^{-5}$ at $\Delta t = 0.0025$, leaving $\lambda_1$ unchanged to $\le 0.3\%$.)*

---

## 6. Theorem 4 — Exact Microcanonical Non-Interaction Bound & Interacting Bulk Relaxation

**Theorem 4 (Exact upper bound on free initial states).** Let $v_R = \operatorname{Vol}(B_R(0)) \subset \mathbb{R}^d$, $r_z = 1$, $r_c/2 = 5/4$. For every $N \ge 1$, every energy per particle $e > 0$, and every density $\rho = N/V$ with $L \ge 2 r_c$ and $\rho v_{r_z} < 1$ (i.e., $\rho < 1/\pi \approx 0.3183$ in 2D; $\rho < 3/(4\pi) \approx 0.2387$ in 3D), the microcanonical probability $p_{\mathrm{free}}(N, \rho, e)$ that no two particles interact ($d_{\mathbb{T}}(q_i, q_j) \ge r_c$ for all $i < j$) satisfies
$$p_{\mathrm{free}}(N, \rho, e) \le \prod_{k=0}^{N-1} \frac{\big(1 - k v_{r_c/2}/V\big)_+}{1 - k v_{r_z}/V} \le \exp\!\left(-\frac{\rho\,(v_{r_c/2} - v_{r_z})}{2}\,(N - 1)\right).$$

**Proof.** On $V_0 = \{q : \min_{i<j} r_{ij} \ge r_c\}$, $U(q) = 0$, so its microcanonical weight is $E_{\mathrm{tot}}^\alpha V_0$ ($\alpha = d(N-1)/2 - 1$). On $V_{\mathrm{safe}} = \{q : \min_{i<j} r_{ij} \ge r_z\}$, every pair satisfies $\phi(r_{ij}) \le 0$, hence $U(q) \le 0$ and $(E_{\mathrm{tot}} - U(q))^\alpha \ge E_{\mathrm{tot}}^\alpha$. Thus $p_{\mathrm{free}} \le V_0 / V_{\mathrm{safe}}$ uniformly in $e > 0$. For any $(q_1,\dots,q_k) \in V_0(k)$, the open balls $B_{r_c/2}(q_j)$ are pairwise disjoint on $\mathbb{T}_L^d$ and excluded for $q_{k+1}$, giving $V_0(k+1) \le (V - k v_{r_c/2})_+ V_0(k)$. Conversely, by subadditivity, $V_{\mathrm{safe}}(k+1) \ge (V - k v_{r_z}) V_{\mathrm{safe}}(k)$. Induction yields the product bound; the exponential bound follows from $\ln\frac{1-a}{1-b} = -\int_b^a \frac{dt}{1-t} \le -(a-b)$ for $0 \le b < a < 1$. $\square$

Every single one of our 54 MCMC runs satisfies Theorem 4 strictly (e.g., at 2D $\rho = 0.05$: $N=2$: $p_{\mathrm{free}} \in [0.521, 0.617] \le 0.952$; $N=4$: $[0.025, 0.221] \le 0.860$; $N=8$: $[0.000, 0.017] \le 0.701$; $N=12$: $0.000 \le 0.572$).

**Interacting bulk-biased relaxation diagnostics (`relax_bulk`, 2D, $\rho = 0.05$, $e = 0.50$, $T = 120$, $\Delta t = 0.005$):**
Starting from a left-half spatial clump with velocity anisotropy $A_K(0) = \langle(p_x^2-p_y^2)/(p_x^2+p_y^2)\rangle = +0.800$ (90% of kinetic energy in $x$, exact $\mathbf{P}=0$), the full interacting Hamiltonian drives all three translation-invariant bulk observables toward their **interacting** microcanonical equilibrium values (late-time average over $t \in [102, 120]$). Crucially, with interactions, $\langle S(k_1)/N^2\rangle_{\mathrm{eq}}$ does **not** equal the ideal-gas (non-interacting) reference $1/N$:
- For $N = 2, d = 2, \rho = 0.05, e = 0.50$ ($E = 1.0$), the kinetic exponent $\alpha = d(N-1)/2 - 1 = 0$ makes the relative position uniform on $\mathbb{T}_L^2 \setminus B_{r_E}(0)$ with $r_E = ((1+\sqrt{2})/2)^{-1/6} \approx 0.969116$. Evaluating $\langle\cos(2\pi x/L)\rangle = -\frac{2\pi r_E}{k(V-\pi r_E^2)} J_1(k r_E)$ in 80-dps Arb gives the exact interacting equilibrium value $\langle S(k_1)/N^2\rangle_{\mathrm{eq}} \in [0.46462000756087982337 \pm 1.73\times 10^{-21}]$ (below the ideal-gas reference $1/2$ due to repulsive-core exclusion).
- For $N = 2, 4, 8, 16$, independent 8-chain exact microcanonical MCMC (`pc629_eq`, Slurm `64200092`, $\hat{R}_S \le 1.00001$) determines the interacting equilibrium $\langle S(k_1)/N^2\rangle_{\mathrm{eq}}$ (cross-checking $N=2$: $0.46398 \pm 0.00027$ vs exact $0.46462$, $2.4\sigma$). At $N = 8$ and $16$, attractive pair/cluster correlations lift $\langle S(k_1)/N^2\rangle_{\mathrm{eq}}$ **above** the ideal-gas reference $1/N$ by $+8.3\%$ and $+15.1\%$, matching the measured relaxation tails:

| $N$ | $M$ | $A_K(0) \to \langle A_K\rangle_{\mathrm{tail}}$ (SE end) | $S(k_1,0)/N^2 \to \langle S(k_1)/N^2\rangle_{\mathrm{tail}}$ | Interacting $\langle S(k_1)/N^2\rangle_{\mathrm{eq}}$ (SE) | Ideal-gas ref $1/N$ | $\kappa_x(0) \to \langle \kappa_x\rangle_{\mathrm{tail}}$ ($3\frac{N-1}{N+1}$) | $\max|\Delta E|$ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 400 | $+0.800 \to -0.019$ ($0.035$) | $0.664 \to 0.456$ | $0.464620$ exact (`0.46398` ± `0.00027` MCMC) | $0.5000$ | $1.00 \to 1.00$ ($1.00$) | $1.8\times 10^{-4}$ |
| 4 | 400 | $+0.800 \to +0.001$ ($0.026$) | $0.552 \to 0.250$ | $0.24775$ ± $0.00012$ (MCMC) | $0.2500$ | $1.78 \to 1.80$ ($1.80$) | $5.1\times 10^{-4}$ |
| 8 | 300 | $+0.800 \to +0.009$ ($0.021$) | $0.506 \to 0.136$ | $0.13537$ ± $0.00021$ (MCMC) | $0.1250$ | $2.34 \to 2.34$ ($2.33$) | $2.2\times 10^{-3}$ |
| 16 | 200 | $+0.800 \to -0.003$ ($0.017$) | $0.443 \to 0.069$ | $0.07193$ ± $0.00016$ (MCMC) | $0.0625$ | $2.60 \to 2.64$ ($2.65$) | $1.6\times 10^{-3}$ |

*(Exact finite-$N$ microcanonical kurtosis identity: for $p_{i,x} = z_i - \bar{z}$ projected onto $\{\sum p_{i,x} = 0\}$ and normalized on the sphere $S^{N-2}$, $\mathbb{E}[\frac{1}{N}\sum p_{i,x}^4 / (\frac{1}{N}\sum p_{i,x}^2)^2] = 3\frac{N-1}{N+1}$. These finite-$N$, finite-time empirical decays are consistent with rapid interacting thermalization, not a rigorous proof of infinite-volume approach to equilibrium.)*

---

## 7. Honest Scoping and Open Questions

- This is strictly a **partial result** on `PC-629`.
- Finite-time MEGNO/MLE sampling at $M \le 240$ and $T \le 4000$ **cannot rule out** exponentially small KAM islands (as directly demonstrated by our Theorem 2(b) island of Poincaré-section fraction $1.4 \times 10^{-8}$!) or ultra-slow Arnold diffusion on Nekhoroshev timescales.
- Theorem 4 rules out permanently non-interacting configurations in the initial measure as $N \to \infty$, **not** interacting KAM tori.
- Proving $\lim_{V\to\infty} \mu_{\mathrm{erg}}(N, \rho, e) = 1$ (or an alternative rigorous equilibration theorem for generic bulk deviations) for $N \ge 3$ at fixed positive density $\rho > 0$ remains completely **open**.
