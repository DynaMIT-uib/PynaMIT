# Inductive gap model: review of the validation effort and plan forward

*4 December 2026.* This reviews the dipole pilot (Sep–Oct), the IGRF effort (13 Oct – 4 Dec) and the state of the repository, and proposes how to proceed.

References use `file:line` with these abbreviations, all under `docs/source/`:

| Key | File |
|---|---|
| `gv` | `gap_validation.rst` |
| `gh` | `gap_validation_history.rst` |
| `br` | `boundary_response.rst` |
| `nm` | `numerical_model.rst` |
| `iv` | `igrf_validation.rst` |
| `ip` | `igrf_validation_plan.rst` |
| `cc` | `igrf_closed_current_validation.rst` |

Statements marked *(analysis)* are mine and are not in the record.

---

## 0. Bottom line

1. **Nothing in the record shows that the continuum model is incoherent.**
   - For the instantaneous inductive response (the current "switch" gate), a short argument of mine combined with a construction already in the record indicates that a consistent continuum solution exists (§4.1).
   - What remains open there is whether the discretization converges, not whether the formulation is consistent.
   - The dynamic problem has additional, specific risk points (§4.1, §4.2).

2. **The switch residual is a 0.2 % cancellation error, and the gate has lost its tolerance.**
   - On 32 held-out 250 km circuits, the poloidal and toroidal flux rates are 4.257 and 4.254 V RMS. Their signed sum is 9.16 mV RMS (cc:900-903).
   - Since 25 Nov the closed-circuit residual has dropped from volts to millivolts: 3.67–5.06 V RMS on four withheld loops then (ip:750-752), about 9 mV RMS on 32 circuits now (cc:15-22). The circuit sets differ, so only the order of magnitude is comparable.
   - The dipole pilot's contract allows 0.1 % of the larger physical side (gv:400-437), which would put the budget near 4 mV.
   - The record now requires exact cancellation. No finite computation can satisfy that.

3. **The recent experiments cannot show convergence, by construction.**
   - Since the native solves of 26 Nov, every switch solve has used 2–304 hand-selected "patterns" carved out of a native space of 5,845 currents.
   - These reduced spaces leave 58–93 % of each test circuit's squared magnetic norm unrepresented; the native basis leaves at most 1.9 % (cc:76-92).
   - Your two plots show five *fixed* reduced trials re-solved at increasing field degree. Each curve approaches its own non-zero Galerkin limit. That is the expected behaviour and says nothing about the model.
   - As far as the record shows, the native space has not been re-solved since the magnetic-field corrections.

4. **Held-out circuit voltages should not be expected to decrease monotonically, even for a correct model.**
   - What *is* monotone under nested refinement is the switch magnetic energy, which increases toward its limit from below.
   - An electric (dual) solve gives a monotone upper bound and a guaranteed, computable bound on every circuit voltage.
   - The gap between the two either closes (consistent, converging discretization) or plateaus (a demonstrable defect). That makes the question decidable (§5, Phase 4).

5. **A physics caveat, now decided** *(analysis, §4.2a)*. The model keeps field-line inductance but drops gap inertia. Both are first-order corrections in frequency to electrostatic mapping, so slow evolution does not make the dropped term smaller than the kept one. Decision D1 (§8): keep the inertia-free gap, and report ε as a validity diagnostic.

6. **The repository needs a freeze.**
   - The last commit is from 10 Sep. Since then: 76 modified tracked files, 306 untracked paths, ~320 GB of validation artefacts, 415 driver scripts in one directory, ~2,000 untracked test functions and ~3 MB of append-only records.
   - Tracked code already imports two untracked modules.

**Recommendation.** Keep the model, the independent observers and the evidence standards; change the strategy:

1. Freeze and consolidate.
2. Calibrate the switch test on a dipole using the same code.
3. Add an independent electric (dual) solve.
4. Solve the IGRF switch in full, nested native spaces with the corrected magnetic field.
5. Pre-declare tolerances, a failure criterion and a time box.

Steady and dynamic trajectories come after the switch gate.

---

## 1. The model on one page

**Domain.**
- The gap runs from a thin-sheet ionosphere at $R_I = 6500$ km to an upper sphere at $R_M = 9567.15$ km (≈ 1.50 $R_E$), where MAGE supplies the incoming drive.
- The background $\mathbf B_0$ is fixed and potential: an axial dipole in the pilot; IGRF for epoch 2020, truncated at degree 13, in the IGRF benchmark.

**Assumptions.**
- Linear perturbation $\mathbf b$ about $\mathbf B_0$.
- Magnetoquasistatic: no displacement current, but Faraday induction is kept.
- No plasma inertia or pressure in the gap, so the perturbation current is field-aligned (force-free).
- Ideal gap: $\mathbf E\cdot\mathbf B_0=0$.
- Thin-sheet ionosphere; no ground induction.

**Gap equations** (away from explicit sheets):

$$\nabla\cdot\mathbf b=0,\qquad \nabla\times\mathbf b=\mu_0\alpha\mathbf B_0,\qquad \mathbf B_0\cdot\nabla\alpha=0,\qquad \mathbf E\cdot\mathbf B_0=0,\qquad \partial_t\mathbf b=-\nabla\times\mathbf E .$$

- $\alpha$ is constant on each connected field-line segment. A closed line is one segment; an upper-connected line has separate northern and southern segments.
- $\mathbf E$ is not a state variable; it follows from ideality and Faraday.

**Ionosphere.**
- $\mathbf K=\hat{\mathbf r}\times(\mathbf b^+-\mathbf b^-)/\mu_0$ and $\mathbf E_I=R\,\mathbf K+\mathbf E_{\rm wind}$, with $R$ the Pedersen + Hall resistance.
- The field below is potential and regular, and $\partial_t b_r=-\mathrm{curl}_S\mathbf E_t$.

**Upper sphere: the boundary condition you asked about.** The present implementation uses a local Alfvén-impedance, one-way condition:

$$\mathbf E_{M,t}=Z\,\mathbf g+\mathbf d,\qquad \mathbf g=-\hat{\mathbf r}\times\mathbf b/\mu_0,\qquad \mathbf d=\mathbf E_{{\rm MAGE},t}-Z\,\mathbf g_{\rm MAGE}.$$

- The incoming characteristic is taken from MAGE. The PynaMIT correction can therefore only radiate outward and does not change the MAGE trajectory.
- $Z=\mu_0 v_A\,[I_t-\mathbf t\mathbf t^T/(1+C)]$ is the full tangential impedance, with $c=\hat{\mathbf B}_0\cdot\mathbf n$, $C=|c|$ and $\mathbf t=\hat{\mathbf B}_0-c\,\mathbf n$ (br:810-833). Its eigenvalue along $\mathbf t$ is $\mu_0v_AC$, so it is degenerate at grazing.
- $b_r(R_M)$ is not clamped; it evolves by Faraday.
- Ideality fixes $E_n$ wherever $C\neq0$. At grazing, the drive must satisfy $\mathbf t\cdot\mathbf d=O(C)$ (br:288-298, 803-808; iv:7368-7389).
- **Adopted change (D1), now specified in `docs/source/upper_boundary.rst`.** This "two-channel" boundary replaces the full tangential impedance above. Both channels use only quantities on $R_M$:
  - **Potential channel (Gauss split).** MAGE's external field coefficients are prescribed. PynaMIT's internal field decays with radius above $R_M$ and is stored.
  - **Current channel (Alfvén conductance).** The incoming characteristic $j_r+\nabla_S\cdot(\Sigma_A\nabla_S\Phi)$ is prescribed from MAGE, with $\Sigma_A=(C^2I_t+\mathbf t\mathbf t^T)/(\mu_0v_AC)$. PynaMIT's outgoing part is radiated.

**Coupling to MAGE: who is responsible for what.**
- **The rule.** MAGE supplies what comes down; PynaMIT decides what goes up.
- **MAGE's side.** MAGE owns everything above $R_M$: plasma dynamics, field-line connectivity, and wave propagation and reflection in the magnetosphere. Seen from below, it enters only as:
  - its boundary state on $R_M$ ($\mathbf E_t$ and $\mathbf b$);
  - its local Alfvén speed there. Use MAGE's own value, including its Boris correction, so that the incoming/outgoing split matches MAGE's waves.
- **PynaMIT's side.** PynaMIT owns everything below $R_M$: the inductive gap and the ionosphere of Laundal et al. (2025), with the ribbon flux of their Eq. 27 kept.
- **What PynaMIT's departure from MAGE's boundary state may do.** It may only leave or be stored, in the way an unperturbed magnetosphere above $R_M$ would carry or store it. Nothing comes back.
  - Circuit picture: MAGE acts as a source with an internal Alfvén impedance, and PynaMIT is the load.
  - Prescribing MAGE's FAC instead (the paper's current approach) would treat the magnetosphere as an ideal current source. Prescribing MAGE's potential would treat it as an ideal voltage source. Either choice would hand part of the ionospheric response to MAGE.
- **One-way coupling (now).** MAGE runs unchanged, with its own ionosphere solver; nothing is sent back. MAGE's upgoing signal (its own ionospheric reflection) is replaced, inside PynaMIT, by PynaMIT's reflection.
- **Two-way coupling (later).** At each synchronization, PynaMIT's tangential electric field on $R_M$ (or, equivalently, its outgoing signal) replaces MAGE's ionospheric boundary condition.
  - MAGE then carries, stores and eventually returns the departure itself, so the local radiation and storage stand-ins drop out.
  - PynaMIT's equations do not change.
  - On MAGE's side, the inner boundary must accept a tangential electric field with a rotational (inductive) part, not only a potential.
- **Pinned down (4 December) in `docs/source/upper_boundary.rst`:**
  1. **The stored/radiated split.** It uses a Gauss split for the potential channel and the Alfvén conductance tensor for the current channel. On inclined fields, the outgoing shear wave's poloidal trace is left to MAGE, because it belongs to currents above $R_M$.
  2. **MAGE data rules.**
     - Subtract MAGE's own background.
     - Use only the gradient part of MAGE's $\mathbf E_t$.
     - Band-limit the data to MAGE's resolved degree.
     - Apply no grazing projection: the weak form needs no derivative of MAGE's potential.
     - Report the mismatch diagnostics.
  3. **Timing.**
     - Read every MAGE sample and hold all MAGE data constant between samples. A jump in the external field is absorbed by a pre-shielded imposed field, like the paper's shielding current, so the dynamic state stays continuous. No rate of change is needed.
     - Integrate each interval exactly.
     - Hold $v_A$ fixed per run.
     - Start from equilibrium.

**Separating surfaces.**
- Field lines whose apex lies on $R_M$ separate closed lines from upper-connected lines. Their footprint is near 34.5° magnetic latitude for this $R_M$.
- Field-aligned sheet currents are allowed there, with $\mathbf n\cdot[\mathbf b]=0$, $\mathbf n\times[\mathbf b]=\mu_0\mathbf K_{\rm sheet}$ and $\mathbf n\times[\mathbf E]=0$ (iv:7426-7437).

**Weak form and discretization.** For every admissible test field $\mathbf v$ (the field of field-aligned test currents),

$$(\mathbf v,\partial_t\mathbf b)_H=-\int_I\mathbf K_v\cdot\mathbf E_I\,dS-\int_M\mathbf g_v\cdot\mathbf E_M\,dS .$$

- The volume work vanishes because $\mathbf E\perp\mathbf B_0$ and the test current is parallel to $\mathbf B_0$.
- Finite form: $H\dot x=-Dx-f(t)$.
  - $H$ is the magnetic energy: the gap plus the region below, with all cross terms.
  - $D$ is the boundary work, non-symmetric through the Hall term.
  - $f$ is the drive.
- The steady problem $Dx=-f$ does not involve $H$.
- The coordinates are FAC amplitudes on field-line labels (apex height × apex longitude), sheet amplitudes, and the lower and upper magnetic potentials.

**What validation has to show.**
- That discrete solutions converge to fields satisfying all of the above.
- That those fields come with an ideal $\mathbf E$ matching both endpoint laws, including at the grazing line, the separatrix footprints and the magnetic equator.
- Ribbon induction transports a seed defect ($\dot{\mathbf b}+\nabla\times\mathbf E=\lambda\mathbf B_0$, $\mathbf B_0\cdot\nabla\lambda=0$) but cannot remove one (gv:364-386). The endpoint laws and the magnetic reconstruction therefore have to be checked together.

**The switch test.**
- Switch on a curl-free upper gradient $\nabla_S\Phi$. At that instant the magnetic state is continuous, so $\delta\mathbf E_I=0$ and both normal rates are zero.
- The rate then solves $H\,\delta\dot x=-\delta f$, with $\delta f_v\propto\int_M\Phi\,j_{r,v}\,dS$. Only upper-connected currents are driven directly, and the ionospheric loads do not enter.
- Every circuit built from two closed field lines plus ionospheric arcs must carry zero voltage: its poloidal and toroidal flux rates must cancel.
- The test isolates $H$ and needs no time integration. It is a good gate, provided it has a tolerance.

---

## 2. What the evidence establishes

| Result | Evidence | Within the model? |
|---|---|---|
| Steady IGRF problem closes | Over 30 fixed ribbons the maximum defect is 0.71 µV, or 2.84e-8 of the path-voltage scale. Checked against an independent field-line-constant voltage reference, with 206,249 unknowns (iv:6259-6286). | Yes. This is the strongest IGRF result. It tests $D$ only. |
| Dipole pilot (one m=6 sector, two loads) converges on its observables | P5 passed: worst change 0.089 % against a 0.5 % budget. P6 restart passed. Under joint refinement the footprint E-jump falls 4.4e-11 → 1.2e-11 → 3.8e-12 → 1.8e-12 V/m (gv:129-158, 194-207). | Yes. Never formally accepted: P2–P4 and P7 are partial (gv:85-128, 159-167). |
| Independent observers are trustworthy | A known ideal curl is reproduced to 0.008 mV RMS on 16 paths (cc:253-271). Traced circuits and smooth current tests agree to 0.27 mV RMS on the solved rate (cc:28-34). | Yes |
| Switch, upper-connected circuits | Passed on 25 Nov at three field degrees and two observers; all groups below 0.58 % (ip:747-749, 790-793). | Yes |
| Switch, closed circuits | 3.67–5.06 V RMS on four withheld loops on 25 Nov. Then 63 → 48 → 26 → 17 → 9.2 mV at 169–202 patterns on 16 fixed sites (ip:750-752; cc:94-98). Now 8.5–11 mV on 32 circuits (cc:15-22). | The drop from volts to millivolts is real, but the circuit sets differ and it is not a convergence sequence. |
| Magnetic-field defects found and fixed | The 14-panel radial poloidal space held only 9 % of the Green-field energy of a smooth closed FAC (cc:852-866). Also fixed: an under-integrated lowest radial interval, toroidal order too low for compact pairs, integration across FAC knots, and assembly that squared before summing. | Yes. These are representation and quadrature fixes; no regularization was introduced. |
| Dynamics (17–18 Nov) in a reduced temporal basis | With 32 temporal directions the worst ribbon defect is 62.8 mV at t = 0 and 0.13 mV at 20 s (ip:1052-1056). | Limited by the temporal truncation; pausing it was correct. |

Codex's standards of evidence were high throughout. It kept signed values, used independent observers, preserved failures, never relaxed a threshold and never fitted corrections. The tools built under those standards are worth keeping.

---

## 3. Why the switch gate is not converging

**3.1 There is no tolerance.** The last explicit voltage gate was the 1 % gate of 25 Nov (ip:857-871), and it is no longer applied. The closed-circuit target is now exact cancellation. A held-out Galerkin residual is never zero at finite resolution, so the gate cannot pass as written.

**3.2 The trial spaces are tiny reduced spaces.**
- Since the native solves of 26 Nov, every solve has used 2–304 patterns, chosen from residuals using the old magnetic inverse (cc:1363-1377).
- These spaces leave 58–93 % of each test circuit's squared magnetic norm unrepresented; the native basis leaves at most 1.9 % (cc:76-92).
- Releasing a source before the trial can represent its induced response produces the large jumps:
  - three finer apex-height FACs took the RMS from 9.17 to 183.55 mV (cc:54-58);
  - three closed FACs took a 500 km circuit from +2.1 to +511 mV (cc:1325-1331).
- The bounds computed afterwards are correct. For example, the exact solution in the 304-pattern space must leave ≥ 13.17 mV (cc:36-43). But such bounds only show that a particular reduced space is insufficient.

**3.3 With a fixed reduced trial, field refinement converges to a non-zero limit.** This is what your two plots show.
- Five fixed trials were re-solved at poloidal degree 64–128. The last two increments shrink, 0.74 then 0.36 mV (cc:1044-1077). Each curve is settling near its own Galerkin limit, roughly 10–18 mV.
- That limit is non-zero by construction: five patterns cannot satisfy 32 independent circuits.
- The dip near degree 80 is a cancellation between field-truncation error and trial-space error.
- The same mechanism explains why the exact 304-pattern solution got *worse* after the magnetic-work repair: 8.35 mV with the old work (cc:424-436) became at least 13.17 mV with the corrected degree-96 rule (cc:36-43). A more accurate $H$ exposes the trial deficiency.

**3.4 The field error was as large as the residual, and has not been re-measured.**
- A *represented* circuit has its current as a trial direction, so it reads exactly zero in the solve's own field.
- On the last native solve, such a circuit read 11.8 mV in the independent field: a 9.5 mV poloidal plus 2.3 mV toroidal reconstruction difference (cc:8436-8452). That was before the Green-field repair.
- Until represented controls read well below the tolerance, held-out circuits cannot separate trial-space error from field error.

**3.5 The circuits sit on the singular layer.**
- The matched circuits extend over apex radii 1.213–1.487 $R_E$ (cc:6185-6190). The separatrix is at apex 1.502 $R_E$.
- In dipole terms, their footprints come within about 50 km of the separatrix footprint, which is where the sheets and logarithmic traces sit.
- This is also where the model is least physical (§4.2c).
- Slow convergence is expected there, and there are no bulk circuits to compare against.

**3.6 The yardsticks moved.** Between phases:
- circuit sets went 3 → 8 → 12 → 16 → 32;
- the metric changed from the maximum over 81 drives, to a fixed drive, to RMS;
- field rules and observers changed.

Numbers from different phases are not comparable.

**3.7 There is no independent solution of the inductive problem.** The steady problem was settled by comparison with an independent voltage solution. The switch has only one solver plus independent observers.

**Why held-out voltages need not fall monotonically** *(analysis)*. With exact $H$ and nested trial spaces $S_N$, the Galerkin rate $b_N$ is the energy projection of the true rate $b^*$. So $\|b_N\|$ increases and $\|b^*-b_N\|$ decreases monotonically. For a closed circuit with current field $b_c$,

$$V_c(b_N)=\langle (I-\Pi_N)\,b_c,\;b_N-b^*\rangle,\qquad |V_c|\le\|(I-\Pi_N)\,b_c\|\;\|b_N-b^*\| .$$

The bound is a product of two monotone factors, but $V_c$ itself is not monotone. Convergence should therefore be judged on energies, dual-norm residuals and these bounds, and circuit voltages should be reported against their bounds.

---

## 4. Is the model lacking?

### 4.1 Mathematical coherence: no inconsistency found; for the switch, a consistent solution exists

**Arguments already in the record.**
- The equation count is square: one α per segment matches one endpoint mismatch, and the normal traces match normal Faraday (br:4646-4666).
- An energy identity gives uniqueness, and existence holds in the energy space under the stated assumptions (br:4494-4567).
- An exact manufactured example with sheets and logarithmic traces exists (iv:7628-7682).
- The steady IGRF problem closes at the µV level.
- Interface jumps decrease under refinement in the dipole pilot.

**A short argument for the switch** *(analysis; checked by an independent review)*. Take the admissible currents to be all field-aligned current distributions of finite magnetic energy, sheets included.

1. Let $D_0=\{-\nabla\times\mathbf e:\ \mathbf e\cdot\mathbf B_0=0 \text{ in the gap},\ \mathbf n\times\mathbf e=0\text{ on both spheres}\}$. Integration by parts shows that a solenoidal field with zero normal traces is orthogonal to $D_0$ exactly when its current in the open gap is field-aligned.
2. Let $D$ be the affine set of curls of ideal fields carrying the switch traces: $\mathbf n\times\mathbf E=0$ on $R_I$, and tangential trace $+\nabla_S\Phi$ on $R_M$ (the sign convention of cc:311-312).
3. The minimum-energy element of $D$:
   - is force-free;
   - has zero normal traces;
   - gives zero voltage on every finite-footprint closed circuit;
   - satisfies the magnetic weak problem, so it *is* the unique switch solution.
4. This element exists as soon as $D$ contains one finite-energy field. The record already built one, the linear radial lift in cc:177-197, and it reports that the imposed gradient is grazing-compatible (iv:293-295).

**Hypotheses** under which this holds:
- **(a) The discrete current family must be able to approximate every element of $D_0^\perp$.** This includes separatrix sheets whose northern and southern halves carry different currents and close through a line current on the grazing curve. Such unpaired grazing sheets are generic; compare br:7019-7095.
- **(b) The drive must be compatible at grazing.** A necessary condition is $\int_M|\mathbf t\cdot\nabla_S\Phi|^2/|c|\,dS<\infty$. A generic smooth $\Phi$ gives a logarithmically divergent energy.

Under (a) and (b), the 8–11 mV residual is approximation error: trial space, $H$ or observers. It is not a property of the continuum problem. The record's axisymmetric "boundary-first induction" check (br:7019-7056) is a special case of the same construction.

**Still open, and relevant for dynamics.** All four items concern the traces that the boundary laws produce from an evolving state. The switch avoids them, so the dynamic gate needs its own trace tests.
1. Reconstruction of an ideal E through the grazing junction with Hall coupling is unproven (br:4666-4673, 4726-4729).
2. Drive compatibility at grazing, $\mathbf t\cdot\mathbf d=O(C)$. Generic MAGE data violate it; the dipole pilot modified its input fit to satisfy it (gv:304-316; br:803-808). The model needs a stated rule for incompatible data.
3. Footprint compatibility after conductance changes. A change of the Hall/Pedersen ratio leaves the old equilibrium outside the classical domain (gh:418-437; br:9690-9693). The pilot sidestepped this by starting each load from its own equilibrium rather than resolving it.
4. The lower scalar equation is degenerate at the magnetic equator (iv:7364-7366).

### 4.2 Physical consistency: concerns that need a decision

**(a) Inductance versus the neglected inertia** *(analysis; to be checked in Phase 2)*.

Treat a field line as a transmission line. Seen from the ionosphere, its low-frequency input impedance is

$$Z_{\rm in}(p)\approx Z_L+p\Big[\mu_0\ell-Z_L^2\!\int\!\frac{ds}{\mu_0 v_A^2}\Big]+O(p^2),$$

where $Z_L$ is the far-end load: $\mu_0v_{A,M}$ for upper-connected lines, and the conjugate $1/\Sigma_P$ for closed lines. The model keeps the first bracket term (field-line inductance) and drops the second (polarization current, i.e. inertia). Their ratio is

$$\epsilon=\langle (v_{A,M}/v_A)^2\rangle\ \text{(upper-connected)},\qquad \epsilon=\langle(\Sigma_A/\Sigma_P)^2\rangle,\ \ \Sigma_A=1/\mu_0v_A\ \text{(closed)},$$

and it does not shrink as the evolution slows.
- For a uniform gap with $v_A=v_{A,M}$, the exact first-order term vanishes, so the retained inductance is entirely error.
- At first order, the model beats electrostatic mapping only if $\epsilon<1/2$. For $\epsilon>1$ the true first-order term has the opposite sign.
- **3-D generalization.** By the reactance theorem, the first-order term is proportional to $W_B-W_E$. Here $W_B$ is the magnetic energy and $W_E=\tfrac12\int\rho|\mathbf E_\perp|^2/B_0^2\,dV$ is the polarization (E×B kinetic) energy. So $\epsilon=W_E/W_B$, computable from the model's own quasi-static solution plus a density model. This accounts for finite perpendicular wavenumber, closure currents and Hall loads.
- Rough guesses, not computed: with F-region $v_A$ of a few hundred km/s inside the gap and $v_{A,M}\approx1000$ km/s in the benchmark, $\epsilon\sim0.1$–1 on upper-connected lines. On closed lines it is small for dayside $\Sigma_P$ and of order one at night.
- The record calls the regime "unquantified" (gv:256-260). This argument says slow evolution is not sufficient on its own; $\epsilon\ll1$ is also needed.

**(b) The impedance also acts on the potential field** *(analysis)*.
- For a uniform isotropic $Z$ in steady state with a curl-free drive, the upper law forces the tangential poloidal field at $R_M$ to zero. That is a μ→∞-type image.
- Relative to decaying continuation, the poloidal transfer then changes by factors 0.86, 0.91 and 0.95 for ℓ = 1, 2 and 3. By the same calculation, the record's fixed-normal clamp gives 1.457, 1.169 and 1.072.
- The actual $Z$ is anisotropic and degenerate at grazing, so these factors are indicative only.
- The record notes that the compressional sector is not properly handled (nm:1058-1090; br:2267-2269).

**(c) The separatrix is an artefact of the computational boundary.**
- The sheet sits on the last field line inside $R_M$, not on a physical boundary (br:5151-5154).
- Independent absorbers at both ends of a short exterior connector are the wrong limit there; conjugate transmission would be consistent (br:2631-2657; nm:915-922).
- Validation effort concentrated next to the separatrix therefore buys little physical value.

**(d) Abrupt changes produce singular initial layers.**
- Without inertia, abrupt load or drive changes produce singular initial layers at the footprints.
- In the dipole pilot the dynamic jump converged much more slowly than the equilibrium jump (gh:9501-9503 versus gh:7501).
- Inertia would smooth this over the Alfvén transit time.

### 4.3 Did the numerical improvements stay within the model?

**Yes, for:**
- representation, quadrature and assembly fixes;
- explicit admissible current families: sheets, logarithmic profiles, charge-balanced periodic families and grazing-trace currents;
- the analytic radial Green field.

**Correctly rejected:** steady-only interface restrictions and preconditioner-only matrices (iv:7703-7715).

**Scope choices to write into the model statement as conditions**, rather than leave implicit:
- the grazing-constrained drive;
- own-equilibrium starts in place of load switches;
- the single m=6 sector in the dipole pilot;
- the fixed benchmark upper load (ρ = 2e-18 kg m⁻³, Boris speed 10⁶ m/s);
- time-independent loads and zero wind in the IGRF benchmark.

---

## 5. Plan

**Working rules for every phase.**
- State the decision an experiment informs, and its pass/fail criteria, before running it.
- Use only nested refinements, with all coupled resolutions scaled together.
- Freeze observables before solving.
- Track monotone quantities and computable bounds.
- Give every gate an independent method.
- Keep records short: one table and one paragraph per experiment.

### Phase 0 — Freeze and snapshot (≈ 1 day)

1. ~~Confirm that no Codex job is running.~~ Confirmed 4 December.
2. ~~Fix `.gitignore` before staging anything.~~ Done 4 December. Under `docs/validation`, only text sources and records (`.py`, `.rst`, `.sh`, `.txt`, `.md`) and the data-removal record are versioned. All data stays on disk, outside Git. The doc-linked evidence files are therefore not in Git; they stay on disk and are handled in the deeper data cut.
3. ~~Commit a WIP snapshot.~~ Done 4 December: commit `dd01e034` on branch `wip/inductive-gap-2026-12-04`, 1,055 files and about 20 MB of text, with no data.
4. Separate the production refactor from the experiment support (still to do).
   - Tracked code imports the untracked `simulation/electrodynamics/interhemispheric.py` and `workflows/mage/plasma.py`. Commit them together with the refactor.
   - Eleven production regression baselines changed. For example, the coefficient norm in `test_2d_igrf_pfac_hc_wind_grid` rose by 22 %.
5. Apply the main-path actions in D5 (§8):
   1. Run the HEAD-versus-working-tree comparison natively, using the commands from the audit, to confirm that the uncoupled path is unchanged.
   2. Keep change C, and revert or gate change D.
   3. Restore the λ > 0 weighting.
   4. Make the coupling flags explicit.
   5. Put the published coupled formulation back as the default until the new one has shown that it is more accurate.
6. ~~Remove the unneeded validation data in the D3 manifest.~~ Done 4 December: 133.5 GB removed, all doc links verified.
7. ~~Park the dipole pilot with a one-page note.~~ Done: see "Dipole pilot: parked" in `docs/source/inductive_gap_status.rst`.

### Phase 1 — Consolidate the model and the acceptance contract (≈ 2–3 days)

1. ~~Write the model specification.~~ Done 4 December: `docs/source/inductive_gap_model.rst`. It covers the equations, assumptions, physical meaning, energy, discrete form, validity diagnostics, test definitions and the acceptance contract. The dual (electric) test still has to be written out for the adopted boundary.
2. ~~Write the status page.~~ Done: `docs/source/inductive_gap_status.rst`, with the gate table, the dipole-pilot note and the native next actions.
3. ~~Separate the records from the model.~~ Done, by restructuring the table of contents rather than moving files.
   - The main contents now list the production documentation, then a separate "Inductive gap model" section (model, upper boundary, status).
   - The records sit in an "Archive: validation records" section, unchanged except for a short pointer note on each entry page.
   - Cross-references and download links keep working.
4. ~~Adopt the contract in §6.~~ Done: it is part of the model specification.
5. **The adopted upper boundary is specified** in `docs/source/upper_boundary.rst` (D1). Link it from the model specification, and implement the eight verification checks listed there.
   - Re-derive the switch test and the Phase 4 dual problem with this boundary. $H$ gains the exterior storage energy, and the upper normal trace joins the switch trial space instead of having a forced zero rate. The zero-voltage requirement on closed circuits is unchanged, because both of their ends lie on the ionosphere.
   - Phase 3 then calibrates the new boundary on the dipole, where the radial and dipole versions in the record serve as references.

### Phase 2 — Validity diagnostics (≈ 1–2 days; in parallel)

The gap stays inertia-free (D1). This phase quantifies where that assumption holds; it does not decide the model.
- Compute $\epsilon_{\rm gap}=W_E/W_B$ on the existing steady IGRF solution, using plausible day and night density models.
- Tabulate the exterior slowness $p/(v_AK)$ for the time and length scales of intended applications.
- **Optional:** the 1-D comparison of electrostatic mapping, the inertia-free gap and a cold-MHD gap along representative field lines.
- *Status, 7 December 2026:* the 1-D comparison is done (`experiments/gap/transmission_line.py`; status page). The inductive gap improves on electrostatic mapping on closed lines by day and for currents driven from MAGE, not for ionospheric drives on upper-connected lines. The per-line ratios eps_drive and eps_far replace W_E/W_B as the primary diagnostic. The 3-D maps on IGRF remain.

### Phase 3 — Calibrate on a dipole using the IGRF code path (≈ 1 week)

1. Run the IGRF machinery with an axial dipole, then a tilted dipole, using the same tracer, current families and observers.
   - The switch does not involve the ionospheric loads.
   - For an axial dipole, longitude orders therefore decouple, so a single-m switch can be refined cheaply in apex height.
2. Use a nested ladder: 12/24/48/96 apex cells, with field degree scaled to match and the Green radial poloidal field.
3. Freeze the held-out circuits before solving, in three families by distance from the separatrix footprint, plus represented controls:
   - bulk: more than 500 km away;
   - near: 100–500 km;
   - adjacent: less than 100 km.
4. Report convergence rates for:
   - the switch energy;
   - the all-equation residual in the native dual norm;
   - held-out voltages, per family;
   - represented-control error.

   These rates become the expectations for IGRF.
5. If this does not converge, the shared machinery has a defect. Fix it before going on to IGRF.
6. **Separatrix test, with the adopted upper boundary.** Solve with and without the separatrix sheet coordinates, logarithmic profiles and grazing-trace currents.
   - If the sheet amplitudes vanish, or the solution converges without them, remove that machinery from the model and the code.
   - Removing it would also remove the footprint compatibility problem under conductance changes.
   - This is the largest simplification still available, so run it first.
   - *Status, 7 December 2026:* answered for the instantaneous rate. The exact axisymmetric switch (`experiments/gap/axisymmetric_switch.py`) has a separatrix sheet whenever the drive is curved at the grazing circle, so the sheet coordinates stay. The test now checks that the sheet amplitude converges to the exact rate (923 A/s per kV for a cos^2 drive).

### Phase 4 — Independent electric (dual) switch solve (≈ 1–2 weeks; design during Phase 3)

*Status, 7 December 2026:* specified in `docs/source/inductive_gap_model.rst` ("Electric (dual) solve"). The discretization there uses $\mathbf E=\mathbf B_0\times\mathbf u$ with the drift in the existing spherical-harmonic representation, instead of the label components below, which remain an analysis device.

1. **Formulation.** Minimize $\int|\nabla\times\mathbf E|^2\,dV$ over ideal fields written in field-line labels, $\mathbf E=e_1\nabla q^1+e_2\nabla q^2$, with the switch traces imposed.
   - Take $q^1$ as the apex label, so the separatrix is a surface of constant $q^1$.
   - Tangential continuity across it then requires only $e_2$ to be continuous.
   - $e_1$ multiplies the normal direction and must be allowed to jump. It does jump in the switch solution: in br:7033-7047 it is zero on closed lines and nonzero on cap lines.
   - Forcing $e_1$ to be continuous would exclude the true solution and fake a "formulation failure".

   In these coordinates

   $$\nabla\times\mathbf E=(\partial_{q^1}e_2-\partial_{q^2}e_1)\,\nabla q^1\times\nabla q^2+\partial_se_1\,\nabla s\times\nabla q^1+\partial_se_2\,\nabla s\times\nabla q^2 .$$

   - Line-constant $e_i$ with a nonzero first term give a compressional rate.
   - The along-line variation $\partial_se_i$ is the shear (FAC) part of the inductive departure from potential mapping.

   This is "Faraday mapping across the gap" written down directly.

2. **Hypercircle identity.** For any primal rate $b_h$ with field-aligned current, and any dual field with $-\nabla\times\mathbf E_h$ exactly in $D$:

   $$\|b_h-b^*\|^2+\|\nabla\times\mathbf E_h+b^*\|^2=\|b_h+\nabla\times\mathbf E_h\|^2 .$$

   - **Energies.** If $b_h$ is the Galerkin solution, the squared gap is simply the dual energy minus the primal energy. No cross-representation volume integral is needed, but errors in $H$ enter directly.
   - **Monotonicity.** With nested spaces, an exact $H$ and an exactly represented trace lift, the primal energy increases and the dual energy decreases monotonically.
   - **Circuit bound.** With Galerkin orthogonality, every closed circuit satisfies $|V_c(b_h)|\le\|(I-\Pi_h)\,b_c\|\;\|b_h+\nabla\times\mathbf E_h\|$. Without it, use $\|b_c\|$ in place of $\|(I-\Pi_h)b_c\|$. The dual field itself gives exactly zero on every closed circuit.
   - **Refinement indicator.** The cellwise integrand of the gap (which mixes primal and dual error) shows where to refine. That replaces residual-greedy pattern selection.
   - **Accuracy.** Represented controls check that the primal field is accurately reconstructed.

3. **Discretization.**
   - Use B-splines in $(q^1,q^2,s)$. The separatrix is a coordinate surface (apex $=R_M$), so the mesh aligns with it.
   - The result is a sparse SPD system of 10⁵–10⁶ unknowns.
   - Verify on the dipole first.
   - The existing degree-12 lift in `ideal_switch_energy.py` gave an upper bound twice the primal energy (cc:193-197). It is the right idea but far too coarse.

4. **Decision.**
   - **The gap closes under joint refinement.** The switch is validated with a guaranteed bound.
   - **The primal and dual energies converge to different limits.** First rule out an over-constrained or inexact dual space. What remains means the admissible current space (or the formulation) is incomplete. The dual solution then localizes the defect, which is the "reproducible counterexample" asked for by the plan's completion rule (ip:4421-4424).

### Phase 5 — IGRF switch in full, nested native spaces (≈ 1–2 weeks)

1. **Rebuild $H$ for the full native space** (5,845 currents + 15 FACs) with the corrected field:
   - analytic radial Green poloidal field;
   - knot-aligned radial rule;
   - toroidal field on at least 96–128 intervals, at an order no lower than the current order.

   Estimate time and memory first. My rough count is 10¹⁴–10¹⁵ operations at degree 96–128, provided the source coefficients are streamed by harmonic block. That is hours of compute, against weeks of reduced-basis work. The 5,860² dense system is about 270 MB, so a direct Cholesky solve is fine.

   Run natively on this Mac (D2): one BLAS/OpenMP thread per process, with parallel processes over harmonic blocks or shells.

   Confirm that the family can represent unpaired separatrix half-sheets that close through the grazing curve (hypothesis (a) in §4.1).
2. **Check represented controls first.** Several represented circuits must read below 0.4 mV (0.01 % of S) in the independent observer before any held-out circuit is interpreted.
3. **Ladder.**
   - 12/24/48 apex cells × longitude order 40/80/160.
   - Field degree and toroidal mesh scaled with them.
   - The top level, about 15–25k currents, is still direct-solvable. Its assembly may need a workstation.
4. **Observables.**
   - Keep the existing 32 circuits, and add the bulk/near/adjacent families, all frozen before solving.
   - Use one metric: signed voltages on the fixed drive, plus the maximum over the three-drive span.
5. **Report per level:**
   - switch energy;
   - native dual-norm residual;
   - held-out voltages against their bounds;
   - represented-control error;
   - the hypercircle gap, once Phase 4 is ready;
   - fitted convergence rates.
6. **Stop rule.**
   - Pass when the bulk and near families are within 0.1 % S, with uncertainty within 0.01 % S, and their rates are consistent with the dipole calibration.
   - Report the adjacent family separately, with its rate.
   - A plateau goes to the Phase 4 decision.

### Phase 6 — Steady state and one dynamic trajectory (after Phase 5 passes)

1. Re-verify the steady state on the final spaces. It needs only $D$ and is already at the µV level.
2. Test the traces the boundary laws produce. A "lower switch" (a step in the lower electric field or load) exercises the footprint and equatorial compatibility that the upper switch avoids.
3. At each sampled state, the rate problem is a switch-type problem with traces given by the boundary laws. Apply the primal/dual check at a few states.
4. Integrate with the full $H$. If a temporal basis is used instead, report the full-ODE residual.
5. On one saved trajectory, check independently:
   - ribbons;
   - both boundaries;
   - sheet and volume currents;
   - the full magnetic energy, including cross terms.
6. Then make the scientific plots.

### Phase 7 — Code and data consolidation (interleaved with the above)

**Data.**
- `docs/validation` holds about 320 GB:
  - The IT directory is about 255 GiB. It contains 4,368 top-level npz files, of which only about 636 (~1 GB) are linked from the docs, plus about 486 `*.parts` directories (~111 GB) and temp-named directories.
  - There is a further 37.6 GB `igrf_interface_potential_audit_2026-10-14`.
- The ignored root `simulation/` adds about 20–30 GB.
- First pass, done 4 December: 133.5 GB removed (D3), including regenerable scratch (`build/`, `__pycache__`, caches and LaTeX auxiliary files).
- Second pass, after Phase 1 has archived the old records: keep only directly linked evidence plus the inputs that Phases 3–5 reuse, and remove the rest after your confirmation.

**Code.**
- The IGRF stack is one closed import graph: 415 drivers, 118 untracked `scripts/tools` files, `experiments/igrf` and 164 untracked tests, stitched together by hard-coded `sys.path` inserts.
- `src/pynamit` imports none of it. That clean boundary is worth keeping.
- Build one `experiments/gap/` package with a single command-line entry point, covering:
  - geometry;
  - current families;
  - poloidal and toroidal field reconstruction;
  - $H$ and $D$ assembly;
  - switch, steady and dynamic solves;
  - observers;
  - the dual solver.
- Port only what Phases 3–5 use. Archive the rest alongside its data; old checkpoints are replayed with their own archived code.
- Do not port these, which the adopted model no longer uses:
  - the full tangential impedance and the independent upper potential coordinates;
  - the reference/correction formulation with its reference residual. PynaMIT evolves the total field with MAGE's incoming data;
  - the reduced-pattern machinery;
  - steady-only and preconditioner-only constructs;
  - the separatrix sheet machinery, if the Phase 3 test allows.
- On the gap path, closed field lines carry the paper's interhemispheric constraints automatically: current continuity, and an inductive version of the electric-field mapping. No separate constraint operator is needed there.

**Tests.**
- Keep identity and manufactured tests for the consolidated modules, under a marker (e.g. `-m gap`) so the production suite stays fast.
- Retire tests of removed drivers. There are 2,028 untracked test functions today.

---

## 6. Acceptance contract (adopt before Phase 3)

- **Scale per circuit family.** $S$ is the RMS over the family's circuits of the larger of the poloidal and toroidal flux-rate contributions, on the fixed drive. It is about 4.26 V for the present 32 circuits.
- **Residual.**
  - RMS ≤ 0.1 % S per family;
  - worst circuit ≤ 0.3 % S;
  - observer and quadrature uncertainty ≤ 0.01 % S.

  These match the dipole contract (gv:417-437).
- **Convergence evidence.**
  - At least three nested levels.
  - Switch energy monotone, with geometrically shrinking increments.
  - Voltages inside their computed bounds.
  - A consistent fitted rate.
- **Formulation-failure criterion.** Call a formulation failure if, over two consecutive levels:
  - the energy has converged;
  - represented-control errors are below 10 % of the residual;
  - the held-out residual (or the hypercircle gap) plateaus above budget.

  Then stop refining, report it, and reopen the interface and boundary equations, using the dual solution to localize the defect.
- **Time box.** If Phases 3–5 have not reached pass or fail within about six weeks of starting Phase 3, stop and reassess.

---

## 7. Stop doing

- Three-pattern increments chosen from residuals, and attainable-space bounds for reduced spaces.
- Field sweeps with a fixed reduced trial.
- New circuit sets, drives or metrics in the middle of a ladder.
- Pages of prose per increment, and a new driver script per experiment.
- Writing "a limitation of the current span, not of continuum Faraday" without a convergence sequence to support it. Write "undetermined" instead.

---

## 8. Decisions (recorded 4 December)

**D1. The gap stays inertia-free.** This keeps the extension close to the Laundal et al. (2025) model, whose gap is already force-free and inertia-free (its §3.2).
- **Upper boundary: keep the incoming characteristic from MAGE.** The impedance $Z$ and drive $\mathbf d$ describe the exterior, where MAGE has inertia, so an inertia-free gap can be terminated by them. This is the standard picture of an ionosphere loaded by the Alfvén conductance, with the gap's ribbon inductance (the paper's Eq. 27 term) added in series. For the FAC sector, the present law already reduces to the scalar Alfvén conductance in the slow limit.
- **Adopted (4 December): store the potential part, radiate the current part.** This changes the response, not the characteristic. The present law applies the normal-incidence (high-frequency) impedance to the full tangential field, so it also "radiates" the compressional, normal-field sector. The adopted law instead stores that sector.
  - **Storage.** The correction's normal field on $R_M$ is continued outward as a current-free potential field that decays with *radius*: scalar potential ∝ $(R_M/r)^{\ell+1}$, field ∝ $r^{-(\ell+2)}$. It follows $b_r(R_M,t)$ instantaneously, with no time constant, and its magnetic energy is added to $H$. This mirrors the paper's potential field below the ionosphere.
  - **Radiation.** The current-carrying sector keeps the non-returning Alfvén radiation.
  - **No model of the region above.** Both parts use only quantities on $R_M$: the normal field there, the local field direction and $v_A$. No field-line geometry, connectivity or history above $R_M$ is modelled. Storing the current part as well would need exactly that, which is why it stays radiated.
  - **Specified (4 December) in `docs/source/upper_boundary.rst`** as a two-channel boundary:
    - a Gauss split for the potential field;
    - an Alfvén conductance tensor for the field-aligned current.

    Its radial limit is PynaMIT's existing two-state radial model. The record's rank-one law (br:2136-2205) has the same current response. It additionally keeps the inclined shear wave's poloidal trace, which belongs to currents above $R_M$; the standard leaves that trace to MAGE, so it is not counted twice in two-way coupling.
  - It removes the steady μ→∞ lid on the large-scale poloidal field at $R_M$ (§4.2b). Per the paper (§5.2), that field carries high-latitude FAC effects to low latitudes.
  - It changes $H$ (exterior magnetic energy, and how the current fields continue above $R_M$), so it is fixed in Phase 1, before the Phase 5 rebuild.
- **Validity diagnostics, reported but not gates:** gap inertia $\epsilon_{\rm gap}=W_E/W_B$ (§4.2a), and exterior slowness $p/(v_AK)$ for the storage response (br:2186-2202). The spherical exterior version is at br:2421 onward.
- **Adding inertia later would not conflict with the thin-sheet ionosphere.** A height-integrated conducting sheet is the standard lower boundary for inertial Alfvén-wave models, with the same jump conditions. Its cost lies elsewhere:
  - a gap density profile;
  - Alfvén transit and resonator timescales to resolve;
  - losing α constant along field lines.

**D2. Compute runs on this Mac.**
- The Mac is Apple Silicon. The record's thread-oversubscription note suggests about 14 cores.
- Heavy runs must execute natively in the `pynamit-new` environment. The shell available to me here is a 4-core, 3 GB Linux sandbox without the project environment.
- Use process-level parallelism with `OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=VECLIB_MAXIMUM_THREADS=1`. Concurrent multi-threaded OpenBLAS calls gave corrupted matrix products in this environment (relative error 1.76 in `native-blas-concurrency-threads4.json`).

**D3. Unneeded validation data: first pass done (4 December).**
- **Deleted:** 7,636 entries, 133.5 GB (about 118 GB freed on disk).
  - None was linked from the docs, none was an input of a linked result up to four levels deep, and none was modified on 4 December.
  - The full list is in `docs/validation/deleted_2026-12-04.tsv.gz`.
- **Verified afterwards:**
  - all 1,282 doc-linked targets still exist;
  - all 26,901 kept files are present.
- **Remaining:** `docs/validation` holds 197.7 GB in 26,852 files; `simulation/` holds 18.3 GB.
- **Deeper cut, agreed in principle.** After Phase 1 archives the old records, prepare a second manifest for confirmation. It keeps only directly linked evidence plus the inputs Phases 3–5 reuse: traced geometry, native current definitions, the frozen circuits and the steady solution.

**D4. The dipole pilot is not closed as validated.**
- P1, P5 and P6 pass. P2–P4 and P7 remain partial, including the interior separator, the southern endpoint defect and the independent energy comparison.
- Park it as "partially validated; superseded by Phases 3–4". Those phases address its open interface and energy questions more directly.

**D5. Main-path changes need strong reasons.** Audit of the uncommitted changes, from reading the code; tests could not run in the sandbox.
- All 11 changed regression baselines are interhemispherically coupled runs; their coefficient norms moved by −12 % to +31 %. The 4 uncoupled regression tests are unchanged.
- Causes:
  - **A. Coupled electric-field matching reformulated** as a full 3-D vector norm on a new quadrature, which no longer divides by $B_r$ at the dip equator. Documented.
  - **B. Low-latitude current-continuity right-hand side set to zero.** This departs from the paper's Eq. C29. Documented.
  - **C. IGRF apex base vectors re-orthogonalized** to the field model. A consistency fix.
  - **D. Q_eff wind fit changed.** Q_eff no longer reproduces direct wind forcing: the two baselines agreed to 1e-14 at HEAD and now differ by 0.18 %. No stated reason.
- Silent changes:
  - MAGE input packages now run coupled by default, with the coupling latitude derived from $R_I/R_M$ instead of 35°.
  - The regularized $j_r$ fit lost its row weights when λ > 0.
  - `electric_field_from_weighted_winds` now returns three components.
- Recommended actions (Phase 0):
  - keep C, with an orthogonality test;
  - revert D, or make it opt-in with an equivalence test;
  - restore HEAD's λ > 0 weighting;
  - make the coupling flags explicit.
  - For A and B: restore the published formulation as the default and keep the new one selectable, until a comparison against the independent reference solutions (`tests/test_interhemispheric.py`) shows the new one is more accurate, especially near the dip equator. Then switch the default with documented evidence and new baselines.

**D6. Architecture and representation frozen (7 December).** After the review of the minimal specification and the dipole load comparison (`docs/inductive_gap_review_2026-12-07.md`):
- Frozen: the physics, the magnetic weak IVP integrated in linkage, the two-channel upper boundary, and the hybrid representation (fields in spherical harmonics, FAC amplitudes and the upper load on ionospheric footprints, the electric dual as E = B0 × u).
- Reopen only on concrete mathematical or numerical evidence.
- Next: implementation and the verification sequence V1–V7 (status page, "Next actions").

---

## Suggested goal text for the next agent session

> Work on branch `wip/inductive-gap-2026-12-04`, in the `pynamit-new` environment. Use one BLAS/OpenMP thread per process and parallelize across processes. The model is `docs/source/inductive_gap_model.rst`, with the upper boundary in `docs/source/upper_boundary.rst`; do not change either without asking. Follow the "Next actions" in `docs/source/inductive_gap_status.rst`, in order, and update that page as gates change.
>
> 1. **Production path (D5).**
>    - Run the HEAD-versus-branch comparison of the 11 changed and 4 uncoupled regression tests.
>    - Then apply the listed actions.
>    - Do not change any regression baseline without a documented physical reason and an independent test.
> 2. **Upper boundary.** Implement the adopted boundary in one consolidated `experiments/gap` package, and pass checks 1–4 and 7 of `upper_boundary.rst`.
> 3. **Dipole calibration and separatrix test.** Use a nested ladder of full native current spaces with frozen bulk/near/adjacent loop families.
> 4. **Dual solve.** Write the electric (dual) switch problem for the adopted boundary and report the primal–dual energy gap.
> 5. **IGRF ladder.** Solve the IGRF switch in at least three nested full native spaces with the corrected magnetic field. Report:
>    - switch energies;
>    - represented-loop errors;
>    - held-out loop voltages with their computed bounds;
>    - fitted rates.
>
> Do not use reduced pattern spaces or residual-selected increments. Stop at pass, at the formulation-failure criterion of the acceptance contract, or at the time box, and report. Keep each experiment's record to one table and one paragraph on the status page. Do not add files under `docs/validation/igrf_interface_transmission_2026-10-24/`.
