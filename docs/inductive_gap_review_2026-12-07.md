# Review of the inductive-gap minimal specification

*7 December 2026.* Review of `inductive_gap_minimal_specification_2026-12-07_boundary.md` against the companion verification prompt. The revised specification is `docs/inductive_gap_minimal_specification_2026-12-07.md`. Scripts are in `experiments/gap/`, results in `experiments/gap/results/`.

## Verdict

The architecture holds, and I found no internal inconsistency. It consists of the magnetic weak IVP in circuit form, integrated in magnetic linkage, with the two-channel passive upper boundary and the load written in field-line labels. Every formula I re-derived is correct. The observer unit tests and both local grazing controls pass.

Four points needed correction or sharpening:

1. **The local counterexample does not carry over to the global problem as stated.** The global problem prescribes a regular trace on R_I, and every gap field line reaches R_I. A curl-free ideal gradient is constant along field lines, so a singular one would be singular at the footprints, which the R_I trace excludes. An incompatible upper trace must then be carried by field-aligned variation of the electric field. That costs logarithmically divergent magnetic-rate energy, as the exact axisymmetric switch shows. The magnetic-rate energy therefore does detect incompatibility globally, but only logarithmically. The electric L2 monitor stays useful as a redundant check on the dual.
2. **There are two admissibility levels.** The instantaneous rate allows the rotational trace to cancel the gradient trace at grazing. The steady state has no rotational trace, so the gradient datum itself must be compatible. Production needs the second, stricter level.
3. **Separatrix sheets are required,** not merely admissible. The exact axisymmetric switch has a sheet in its rate whenever the drive is curved at the grazing curve.
4. **Prediction.** For compatible data the weak solution should satisfy the total-trace grazing condition by itself. The observer is then a test, never a constraint. A persistent residual would locate a defect.

The decisive tests, the operator-level observer and the m = 1, 2 primal–dual runs, need the adopted boundary implemented. That is the next step; nothing in this review requires changing the physics.

## What was verified

| Item | Method | Result |
|---|---|---|
| Gauss relation for beta at R_M | derivation (decaying self-potential, regular external potential) | correct |
| F modal weight R_M^3 (2l+1)/(mu0 l(l+1)) | derivation: inside 1/l, outside 1/(l+1) | correct; equals the adopted f^ext after e_radial = -l e_potential |
| Poynting identity at R_M | derivation by surface Helmholtz split | correct |
| Weak equation and discrete operators | comparison with the adopted weak form | identical, with g_M = Phi_ref - R_A j_ref |
| Linkage IVP and jump rule | algebra | equivalent to the adopted pre-shielded state (y_pre = H^-1 p); energy identities correct |
| Determinacy at R_M | count of traces and relations | exactly determined: interior fixes b_n and j_M; boundary relations fix beta, Phi_M, Psi_M |
| Label form of the Alfvén load | derivation; dipole stiffness sqrt(1+3x^2)/(1-x^2) | correct; label-space energy of the positive control equals its surface energy (0.171573) |
| Observer unit tests | 4 bases (orthonormal, Schmidt, complex, randomly rescaled) × radii 1 and R_M × 4 inputs; Gram-matrix projection; equatorial derivative from coefficients and, independently, spectrally | max error 1.3e-14; physical derivative × R 1.7e-9; reconstructed fields 4e-15; mean 4e-16 |
| Appendix A.1 and A.2 | finite differences of the potentials | all claims reproduced (A.5 table of the revised specification) |
| Exact strip reference A.3 | adaptive quadrature in Cartesian coordinates | bad 2.3e-7, good 1.4e-12 relative to the formulas |
| Discrete label space | P1 in the signed label | negative trace: +0.490130 per halving (predicted 0.490129); positive trace: exact, mesh-independent |
| Exact axisymmetric switch | 1-D integral against volume quadrature | 1e-11; incompatible drive grows 5.31333e5 J s^-2 per decade as predicted |

## Changes made in the revised specification

1. Section 5 and Appendix B.1–B.2: the global structure (point 1 above), with the derivation sketches.
2. Section 5: the two admissibility levels, (a) rate and (b) steady/production.
3. Section 5: the prediction of automatic total-trace compatibility, and how to read a persistent observer residual.
4. Section 2 and Appendix B.3: separatrix sheets required; exact references with numbers.
5. Section 4: in flux coordinates the whole upper boundary is regular (load, current pairing, branch gluing). A basis continuous across the glue and piecewise smooth in labels is automatically compatible.
6. Section 1: why the rotational part of the reference electric field is not used.
7. Section 1: per-line validity ratios for the omitted gap inertia, with the one-dimensional result.
8. Acceptance: verification errors are measured against the inductive correction, not the total response.
9. Notation: R_ion for the ionospheric resistance (R_I is a radius); r for the magnetic rate (p is linkage).
10. Appendix A: the local field is oblique, unlike the dipole; the A.2 growth rate; A.5 verification record; a total-trace version of acceptance item 4.

## Remaining holes, ranked

1. **(High) The adopted boundary is not implemented.** The operator-level tests of the prompt (observer on q = N solve_H(s - D y), jump impulse, m = 1, 2) cannot run yet. Next: implement on a dipole, one azimuthal mode at a time, in `experiments/gap`.
2. **(High) Completeness and conditioning of the current basis** near the separatrix and grazing curve. This means per-domain label bases (closed band, northern and southern caps), sheet functions and nesting. Untested; the m = 0 references test it first.
3. **(High) Accuracy of H.** This is the dense all-space energy with the decaying continuation and all cross terms, and it is the main computational risk. Only the exact references and the dual check it independently.
4. **(Medium-high) Grazing incompatibility of real reference data.** On the IGRF grazing curve the geometry is oblique, so reference potentials that vary along the curve are generically incompatible. Each drive entry stays finite, but under refinement the energy of the response grows like log(1/h). A policy is needed. Recommended: project only within a fixed band around the curve, of the width of the reference model's resolution there, and report the projection and the a_A diagnostic. The lasting fix is a common background field.
5. **(Medium) Prediction B.1 and admissibility level (a) for m ≥ 1** rest on derivation sketches. The m = 1, 2 tests decide them.
6. **(Medium) Physical validity.** Gap inertia matters for ionospheric drives on upper-connected lines (eps_drive = 0.3–37 in the one-dimensional study). The exterior poloidal feedback of outgoing FACs in oblique geometry is unquantified. Both are model limits, not numerical errors.
7. **(Low-medium)** Coercivity of D near the dip equator (projected resistance), and with it the existence of steady states.
8. **(Low)** Rigorous orthogonality/density (the dual set as a translate of the orthogonal complement of A) beyond the gauge sketch, and continuum well-posedness.

## Acceptance criteria for declaring the model verified

- **V1 Unit checks.** Observer tests at 1e-12 (passed). Gauss round trip for single internal and external harmonics. Poynting identity by independent surface quadrature at 1e-10 relative for smooth fields. F weight by independent quadrature.
- **V2 Local controls.** Appendix A passed (A.5). The production label-space load reproduces the A.5 numbers.
- **V3 Exact references.** Axisymmetric dipole switch, cap and cos^2 drives. Primal energies rise monotonically to U within 0.1 %, and the sheet rate is within 1 %.
- **V4 Non-axisymmetric switch and external jumps** (dipole, m = 1, 2; revised and approved 8 December, see the end of this review):
  - a certified energy bracket of at most 0.2 % for compatible analytical drives, with the rate-norm bound;
  - finite dual bounds and reported gaps for incompatible stress tests;
  - nested primal and dual convergence, with no prescribed law;
  - mode-wise certified grazing-observer bounds and near-grazing trace comparisons;
  - bounded electric L2 norms and H(curl)-conforming duals;
  - external jumps verified independently, including the integrated impulse;
  - separate controls for quadrature, conditioning and harmonic truncation, and extrapolation reported apart from certified figures.
- **V5 Loops.** Ribbon voltages lie within their computed bounds; represented loops are zero to 1e-10 relative.
- **V6 Trajectories.** Time-step convergence; energy identity at 1e-8 relative per step; the jump identity for Delta U.
- **V7 IGRF.** V4–V6 repeated with the oblique grazing curve, under the acceptance contract of `docs/source/inductive_gap_model.rst`.
- **V8 Physical validity,** reported separately. Per-line eps maps for day and night; all errors measured against the inductive correction.

The model counts as verified when V1–V7 pass. V8 says where it is physically accurate. Passing the local controls is necessary evidence, not a proof of global well-posedness. Passivity is not accuracy.

## Addendum: representation

Feedback on this review asked to keep two things apart: parametrizing field-aligned currents by field-line labels, which is necessary, and adopting field-line coordinates as the general representation of the gap, which should not be assumed. The specification now states a hybrid. The governing physics and the magnetic IVP are unchanged.

- **Magnetic fields** (H, F, sheets): the existing spherical-harmonic operators.
- **FAC amplitudes:** functions on the ionospheric footprints, mapped by the existing tracing.
- **Upper load:** its own basis, chosen by measurement (below).
- **Electric dual:** E = B0 × u, with the drift in the existing representation. It is automatically ideal and, for bounded u, grazing compatible. This replaces the label components e1 grad q1 + e2 grad q2, which remain only an analysis device.
- No general three-dimensional field-line coordinate system is introduced. Field-line operations are limited to the existing mapping: footprints, crossings, the mapping's Jacobian at R_M, and the closed/upper classification.

**Upper load on a dipole** (`experiments/gap/upper_load_dipole.py`; m = 0, 1, 2; FAC sources with and without load flux across the grazing circle; exact reference for m = 0):

- **Plain spherical harmonics are inadmissible.** The l = 1, m = 0 stiffness entry grows by 21.70 per decade of a grazing cutoff. The Galerkin energy drifts as the quadrature is refined instead of converging.
- **Constrained harmonics** (partial_theta phi = 0 on the grazing circle; one condition per order) are admissible and complete. Without load flux across grazing they converge spectrally. With it, the load potential has an x|x| kink at grazing, and the energy error falls as L^-2: 2.6e-4 at L = 128.
- **Constrained harmonics plus one kink function** x|x|(1-x^2)^(m/2) per order reach 1e-7 to 1e-9 at 16–33 unknowns. A second kink function adds little and pushes the condition number past 1e9.
- **Footprint polynomials per cap**, glued at the rim, converge spectrally for every source: 1e-6 at 16–17 unknowns per order, condition number 4e3–3e4.
- **Cross-check.** For symmetric sources, constrained harmonics of degree 2N and footprint polynomials of degree N span the same solution space and agree to 1e-13.

**Recommendation:**

- Use the footprint pull-back in production. The FAC amplitudes already live on the footprints, so the current pairing needs no quadrature on R_M. It also carries over to IGRF unchanged. The constrained-harmonic route would need the grazing condition along a curve that is not a coordinate line.
- On a dipole, keep constrained harmonics with one kink function as an independent check of the load assembly.

**Qualifications accepted with the representation** (second round of feedback):

- *Load flux is not plasma current crossing the separatrix.* The load's surface current, like the closure sheet, belongs to the reduced exterior stand-in and may redistribute current between the northern and southern branches of R_M. Inside the gap the current stays field-aligned, j = alpha B0. For m = 0 on a dipole, the load flux across the grazing circle equals the north–south imbalance of the upper-connected currents. The documents now say "load flux across the grazing circle" instead of "net current crossing".
- *Electric dual.* The map u -> u + f B0 is a nullspace, to be removed by a penalty on (u·B0)^2 or a minimum-norm solve. Pointwise ideality does not establish completeness, so the dual must converge to the exact references, including the separatrix-sheet case, before its bounds are used.
- *IGRF.* The footprint load carries over mathematically. Its conditioning and convergence must be re-established for a general grazing curve, coupled modes, numerical mapping derivatives, irregular footprint domains and branch gluing.

**Implementation, stage A** (`experiments/gap/dipole_reference.py`). This is an independent numpy implementation of the frozen model on a dipole, one azimuthal order at a time. It computes the switch rate with:

- footprint FAC bases, separatrix half-sheets and ionospheric equivalent currents;
- the toroidal energy through the exact per-shell inverse surface Laplacian;
- the poloidal energy through the radial Green function.

Both energy parts were checked independently: the toroidal part against harmonic sums (the difference falls 4× per doubling of degree), the poloidal part against dense quadrature.

- **V3 passed** for m = 0, against the exact references above.
- **The FAC cap basis needs the rim-singular family alpha ~ 1/tau,** where tau is the crossing cosine on R_M. The exact rate has it, and without it the sheet amplitude stalls at a few per cent.
- **The upper load should use polynomials in tau on each branch, not in the label t.** The currents above are finite at grazing, and for them t-polynomials converge only as N^-3, while tau-polynomials with a rim condition converge spectrally. This refines, not reverses, the footprint choice.
- **Grazing for m = 1, 2 is still open.** For compatible drives the total trace at the grazing circle falls only slowly with refinement. For zero-mean incompatible drives the energy keeps growing slowly. Prediction B.1 and admissibility level (a) are not confirmed at the reachable resolution. The next steps are a rim-graded cap basis and the dual. Neither result is yet evidence against the architecture, but this is where concrete evidence could arise.

**Stage A, second round: explicit electric lift and a primal–dual bracket** (`experiments/gap/explicit_lift.py`). The lift proposed in review is admissible. It establishes finite instantaneous energy for smooth zero-mean incompatible m = 1 drives on a dipole, so admissibility level (a) holds for them.

- With an optimized separable dual, every primal energy stays below every bound, so the comparison shows no conformity defect.
- The compatible curved drive is bracketed to 1.6 %. The incompatible drives are still 30 % apart.
- Singular cap functions raise the incompatible primal energy by about 40 % towards the bound. The primal approximation next to the rim is therefore the weak side, not the formulation.
- The pointwise grazing trace converges much more slowly than the energy, as expected without a trace estimate.
- Next: a geometrically graded cap basis and a dual with separatrix-jump functions.

**Decision, 7 December 2026: the physics, the linkage IVP and the representation are frozen.** Reopen them only on concrete mathematical or numerical evidence. The work now moves to implementation and the verification sequence V1–V7, which asks whether the actual magnetic basis, energy matrix and boundary operators together reproduce the intended evolution.

**Stage A, third round: graded primal and jump-capable dual** (`experiments/gap/dipole_reference_hp.py`, `experiments/gap/electric_dual.py`; minimal specification, Appendix B.5). Both were built as the reviewer asked: nested local spaces, one quadrature rule per ladder, H(curl)-conforming jumps, the electric L2 norm monitored, and the grazing trace kept apart from the energy.

- **Compatible curved drive: 6.3350e5 <= U <= 6.3425e5 J s^-2** (0.12 %; guaranteed rate-norm error at most 3.4 %). This meets the 1 % intermediate target.
- **Incompatible drives: brackets of 22–27 %** (rate-norm bounds 47–52 %). The dual is sharp within the fit; the magnetic primal is slow.
- **Logarithmic law.** For every drive, the primal energy and the total trace at the grazing circle both decay like 1/(log(1/tau_min) + c0), with c0 ≈ 10.5. The same constant D/C^2 = 0.235 J s^-2 V^-2 ties the energy deficit to the residual trace for every drive. Geometric grading therefore cannot close the incompatible bracket: 1 % would need log(1/tau_min) ≈ 400–470.
- **Trace.** The primal's residual is a nearly uniform offset near grazing, not a boundary layer. Extrapolated point by point, the primal trace matches the dual's ideal trace to 1.8–2.4 V rms (incompatible) and 0.06–0.08 V (compatible) over |x| <= 0.05–0.3. Prediction B.1 and level (a) hold for these drives.
- **No change to the frozen model is indicated.** The slow side is the magnetic approximation at grazing, not the formulation, and the dual is consistent with it everywhere.

**Proposed amendment of V4** (for decision; superseded by the approved revision below). As written, V4 requires the primal–dual gap to shrink geometrically to 0.1 % and the observer to fall at least as fast as the energy error. On the dipole reference the first part is unattainable for any polynomial magnetic basis, and the second holds only in the sense that both decay at the same logarithmic rate. Proposed instead:

- compatible drives: a guaranteed bracket of 0.2 % (met here at 0.12 %), with monotone primal and dual sequences;
- every drive: the energy and the grazing trace follow one law in log(1/tau_min) with a common c0, and the extrapolated trace matches the dual's ideal trace over neighbourhoods of grazing (here to 0.01 % and 0.25 % of the drive amplitude);
- incompatible zero-mean drives: finite, stable dual bounds and the same law; the bracket is reported, not required to close;
- the dual's electric L2 norm stays bounded.

**Stage A, fourth round (8 December 2026): the observer bound, the approved V4 and corrected figures** (`experiments/gap/grazing_observer_bound.py`; minimal specification, Appendices B.5–B.6).

- **The review's observer estimate is correct.** For a fixed azimuthal order m, |G q| <= C_m ||r||_H with C_m^2 = mu0 R_M m^2 sum_l |Y_lm(pi/2)|^2/(l^2 (l+1)). C_m is the norm of the observer's Riesz representer, an exterior potential field.
  - Values: C_1 = 0.8764 and C_2 = 0.8415 V s J^-1/2 for complex amplitudes.
  - With real-field energies, as reported here, the constant is sqrt(2) C_m: 1.2394 and 1.1901.
  - C_m decreases only slowly with m, towards about 0.80, so the mode-wise bounds do not sum to a three-dimensional bound.
- **A sharper constant.** The distance delta_h of the representer from the primal space replaces C_m on both sides, by Galerkin orthogonality and by the orthogonality of r - d to the primal closure. With the hypercircle identity this confines the exact trace t* to (t* - t_h)^2 + (t* - t_d)^2 <= 2 delta^2 (U_D - U_P), plus a consistency check. delta_h/C is 0.82–0.86: the representer stays a finite distance from the magnetic closure (normal-trace theorem), so the gain is modest.
- **Certified results** (K = 10; all numerical controls at least ten times below the figures):

  | m | Drive | Energy bracket | Rate-norm bound | t* certified in |
  |---|---|---|---|---|
  | 1 | compatible | 0.079 % | 2.8 % | [-17.9, 28.4] V |
  | 2 | compatible | 0.050 % | 2.2 % | [-10.7, 18.1] V |
  | 1 | incompatible (sym., asym.) | 31 %, 25 % | 56 %, 50 % | [-900, 568] V |
  | 2 | incompatible (sym., asym.) | 22 %, 18 % | 47 %, 42 % | [-683, 404] V |

  The compatible brackets meet the 0.2 % milestone with room to spare. The new dual family that made this possible is bubbles b grad phi that vanish on the separatrix and let b kink there; they bring the compatible duals to within 1e-5 of the primal extrapolation.
- **Extrapolated, reported separately.** The total trace at the grazing circle extrapolates to -5.7 V and -0.3 V (incompatible, m = 1, 2) and to +0.18 V and +0.01 V (compatible). The extrapolated incompatible m = 1 energy exceeds the dual bound by 0.2 %, which is impossible, so the law overshoots at that level. These figures are indicative only.
- **Deficit against residual, normalized.** The energy deficit is quadratic and the trace linear, so a fixed relation must read D = kappa C^2.
  - It holds with kappa = 0.2352 (m = 1) and 0.2348 J s^-2 V^-2 (m = 2) for every drive and for every mixture compatible + lambda × symmetric tested, to five digits. Amplitude scaling leaves D/C^2 unchanged.
  - The mixture with C = 0 converges to 2e-9 at the third mesh level.
  - The logarithmic convergence therefore lives in one mode of the magnetic space, excited in proportion to the grazing-trace amplitude.
  - The statement that no polynomial magnetic basis can close the incompatible brackets is withdrawn. What is supported is that these graded spaces converge in this way.
- **Numerical controls, as the review asked.**
  - *Harmonic truncation.* Checking it found a cancellation in the high-degree radial integral (fixed; it had made l_max >= 120 indefinite and moved l_max = 80 results by at most 5e-7). It also exposed the conditioning limit at K = 11–12, where incompatible energies move by up to 5e-4. Certified values therefore use K = 10, where l_max = 160 against 200 changes U by at most 2e-6.
  - *Dual quadrature.* At 10 nodes per piece the degree-24 separable family was 7e-5 low, so the previous dual bounds were up to 2e-4 low. 14 nodes converge to 1e-9.
  - *Regularity.* The outermost cap jump functions had a hidden logarithmically divergent energy at the pole. They now vanish like sin^4 there; no quoted bound changed.
- **Corrected figures** (previous → now): m = 1 dual bounds 6.3425e5 → 6.33955e5 (compatible) and 2.1345e6 → 2.13495e6 (symmetric). The certified primal moves to K = 10: 6.3350e5 → 6.33453e5 and 1.6790e6 → 1.63046e6. The extrapolated grazing traces had been quoted to 2 V. They are only good to several volts.

**V4, as revised and approved (8 December 2026).** Non-axisymmetric switches and external jumps on the dipole, m = 1, 2:

- compatible analytical drives: a certified energy bracket of at most 0.2 % as the initial milestone, with the rate-norm bound reported. Final production accuracy is set by the rate norm and the observables that matter;
- incompatible stress tests: finite admissible dual bounds and conforming primal approximations, with the remaining gap reported but not required to close;
- convergence under nested refinement for primal and dual, without prescribing a convergence law;
- rigorous mode-wise grazing-observer bounds, with the actual residual and near-grazing trace comparisons reported;
- bounded electric L2 norms and H(curl)-conforming dual fields;
- independent verification of non-axisymmetric external magnetic jumps, including the integrated electric impulse;
- separate controls for quadrature, conditioning and harmonic truncation;
- extrapolated quantities reported apart from certified ones.

Status against V4: the switch items are met for m = 1, 2 on the dipole reference. External jumps: see the next round.

**Stage A, fifth round (8 December 2026): external magnetic jumps** (`experiments/gap/external_jump.py`; minimal specification, Appendix B.7). The V4 switch results were accepted, and the projection formulation of the jump was set out in review. It is implemented as stated.

- **Formulation checked.** The all-space continuation h of the external field is the field of a sheet on R_M. Integration by parts gives (v, h)_H = f^ext_v with its factor (2l+1)/(l+1), so linkage continuity is db = -P_A h and the total jump is w = (I - P_A) h. The impulse dual minimizes 1/2 ||h - d||^2. It reuses the switch dual's families with homogeneous data and needs only d's normal trace on R_M for the linear term.
- **Axisymmetric reference: exact.** Only the ionospheric sheet shields for m = 0, so U* = (R_I/R_M)^(2l+1) (1/2)||h||^2. The production normalization reproduces it to 1e-15.
- **Linkage continuity: frozen flux** at R_I to 3e-11, degree by degree.
- **Orthogonality of d:** to 1e-9 against the analytic equivalent-current fields, by volume quadrature. (h, d) by quadrature agrees with the surface formula to 2e-10, and dual Pythagoras holds to 2e-12.
- **Normalization and double counting.** Phase rotation and amplitude scaling are invariant to 2e-11. Doubled shielding violates the bracket by a factor of 3–4. An interior-only pairing leaves a gap that cannot close (0.25–0.36 of U_D). The unshifted objective returns the useless 1/2 ||h||^2.
- **Brackets.** Harmonics with l - m odd (G(h) = 0 by symmetry) have certified shielded energies to 6e-9 (m = 1, l = 2) and 8e-7 (m = 2, l = 3). Harmonics that load the grazing observer have brackets of 19–24 %; grazing-compatible mixtures have 1.7–2.1 %.
- **One slow mode, whatever the forcing.** Every jump that loads the observer follows the observed law with D/C^2 = 0.23516 (m = 1) and 0.23477 (m = 2), and with the same c0, matching the switches to five or six digits. This answers the open question in review: within the forcing tested, the rank-one structure persists across forcing classes. It is preserved as the case for a later single per-order enrichment, which is not pursued now.
- **Observer of the total jump** (volt-seconds): certified intervals contain zero. They are ±10.5 V s and ±113 V s for the symmetric harmonics, and about ±1e5 V s otherwise, against an external observer of 2e5–3e5 V s.
- **Scope.** The instantaneous jump is the perfect-conductor limit of the linkage update applied at each held-input sample. It is a benchmark of F, H and the shielding jump, not a claim that arbitrarily rapid forcing is physical.

Status against V4: the switch and external-jump items are met for m = 1, 2 on the dipole reference as structural verification. High-accuracy general magnetic shielding remains a production milestone (sixth round).

**Stage A, sixth round (8 December 2026): trajectories (V6)** (`experiments/gap/trajectory.py`; minimal specification, Appendix B.8). The jump results were accepted as verification of the projection formulation, the forcing operator and the shielding mechanism. Because ordinary external harmonics excite the slow mode, resolving it is now treated as a production milestone, to be investigated after V6.

- **Operators.** The dipole reference now has the full finite system:
  - ionospheric closure with PynaMIT's Pedersen–Hall resistance (curl-free closure of the field-aligned functions, divergence-free equivalent currents);
  - the tensor Alfvén load in the footprint basis;
  - characteristic, wind (potential and rotational) and external driving.
  
  The Pedersen part and the load are Hermitian positive definite, and the Hall part anti-Hermitian.
- **Identities on one trajectory.** Mixed forcing, a nonzero initial state, Hall conductance and three external jumps. The energy identity holds to 4e-13 on every smooth interval, with and without Hall. The jump identity holds to 8e-16, linkage continuity to 1e-16, and the Hall term's work is 9e-12 of the dissipation.
- **Linkage against direct integration.** Integrating p = H y + F e and integrating H y' = s - D y - F e' with explicit shielding jumps converge to the same trajectory: 8e-13 with continuous inputs, 3e-13 with held inputs. Radau IIA converges at order 5 to the exact solution.
- **Held inputs** are first order in the sample interval (0.117 at 4 s down to 0.0071 at 0.25 s), as specified.
- **A production lesson** (corrected in the seventh round). In the raw coordinates both forms stall at 5e-4 to 3e-3 for every step size. H's diagonal spans 14 orders of magnitude, and its Jacobi-scaled condition number is 3e8 (thin bands next to the separatrix). In energy-orthonormal coordinates z = L^H y they reach 3e-12. *Correction:* the stall came from forming H^-1 and the stage inverses explicitly, not from the raw coordinates. In mass-matrix form the raw coordinates are as accurate as z at production resolution, and orthonormalization is not a production requirement.
- **Space against time.** On nested spaces the general trajectory's energies differ by 2.5–13 % between K = 6 and 8, throughout the run. With observer-free forcing (characteristic pattern even in cos(theta), external degree m+1, no winds) the levels agree to 1e-13. Time integration contributes 1e-12. An accurately integrated trajectory is therefore exactly as accurate as the slow mode allows, which supports resolving it before IGRF.

**Status and open items.**

- *Passed on the dipole reference:* V3; V4 structural (switches and jumps, m = 1, 2); V6.
- *Production milestones:* resolve the slow grazing mode, and then certify shielding and trajectories to the accuracy required. The plan is the minimal conforming enrichment, preceded by the Gram-matrix test the review proposed: the spectrum of (rho_i, rho_j)_H over primal–dual residuals of independent forcings, including compatible ionospheric driving where feasible.
- *Outstanding verification:* the direct numerical check of the dual's orthogonality to the field-aligned basis fields. It needs the primal fields at arbitrary points and is not yet done.
- *Next stages:* V5 loops and V7 IGRF, the latter in the native environment.

**Seventh round (8 December 2026): the published mapping, and what transfers to production.** V6 was accepted. The reviewer asked for an independent assessment of the published interhemispheric mapping (Kalle's question), a separation of production from verification machinery, and the Gram-matrix test with at most one enrichment experiment.

*The published mapping* (`experiments/gap/published_mapping_faraday.py`, numpy only, independent of the gap model). Laundal et al. (2025), section 3.2.1, write Faraday's law for a loop of two closed field lines and two conjugate ionospheric arcs (their Eq. 27), and obtain Eq. (29), the potential-like mapping, by assuming that the induction-related deformation is negligible (Eq. 28 to 29).

- *Exact.* With E·B0 = 0 on the field lines, the arc voltages sum to -dPhi/dt, Phi the flux through the field-line ribbon. Mapping the full E with the apex relations makes them sum to zero for every loop. The mapping is therefore Faraday-consistent exactly when the flux through every closed-field-line ribbon is constant. The correction depends on the magnetic field throughout the gap, so no pointwise rule between conjugate electric fields can supply it.
- *Not the FAC mapping.* Current continuity along closed lines is exact in a force-free gap, and the gap model keeps it. Only the assumption dPhi/dt = 0 is dropped.
- *Symmetry (demonstrated).* On a dipole the mapping at a common height means E_theta antisymmetric and E_phi symmetric about the equator, so it forces d(b_r)/dt in the coupled band to be antisymmetric. Every potential field built from such a change has zero flux through every closed ribbon (1e-16 relative, m = 1, 2, 3). Hemispherically symmetric conditions and m = 0 therefore hide the inconsistency, as far as the induced field is concerned.
- *Counterexample (demonstrated).* No field-aligned current anywhere, winds chosen so that E = 0 throughout the coupled band (|lat| < 50 deg, the published default), and an m = 1 induced field changing at a peak 10 nT/min in the northern cap only. This satisfies all of the published equations, including both interhemispheric constraints, and the gap field is exactly the potential field of the cap change. The flux through closed ribbons changes at 1–22 V for meridional ribbons and up to 52 V for L-shell half-rings near the coupling latitude: up to 8 % of the cap's own inductive voltage (630 V). The model's EMF around them is zero. Numerical controls: harmonic truncation 3e-8, a closed-volume divergence check 4e-7, residual radial field in the band 2e-5 of the cap peak.
- *Expected, not demonstrated.* Realistic runs (asymmetric conductance or FACs, IGRF, where the conjugate map is not a reflection) violate it by amounts of this order, scaling with the hemispherically asymmetric part of the induced change near the coupling latitude; the gap field of the FACs adds a further neglected term. Not yet quantified in a published-model run: none is stored, and this sandbox lacks the runtime dependencies. Recipe: take d(induced_Br)/dt from a dipole run, continue it as a potential field, and evaluate ribbon fluxes with `dipole_ribbon_quadrature` and `ribbon_flux_operator`, or with this script.

*Production against verification machinery.*

| Item | Production | Verification only |
|---|---|---|
| Physics, linkage IVP, hybrid representation | yes | |
| Footprint load with polynomials in tau, separatrix sheets, equivalent currents | yes | |
| H, F, D assembly; linear solves with H and with H + h a D | yes | |
| Basis normalization (diagonal scaling) | yes | |
| Geometric grading towards the separatrix (K = 6–12) | no | primal reference |
| Electric dual, jump functions, bubbles, observer bounds | no | certification |
| Energy-orthonormal coordinates (Cholesky) | no | strongly graded reference only |
| Matrix exponential with closed-form input responses | optional | exact reference |
| Explicit inverses of H or of stage matrices | never | never |

*Measurements* (`experiments/gap/production_checks.py`; minimal specification, B.9; m = 1 and 2, finest level K = 10).

- **Conditioning does not transfer.** The Jacobi-scaled condition number of H is 3e3 at K = 1 (one polynomial interval per cap, the production-like case) and 3e4 at K = 2, rising tenfold per graded level to 2e12 at K = 10. At K = 1–2, Radau IIA in mass-matrix form in the raw coordinates agrees with the exact solution to 1e-10, like the orthonormal form. At K = 8 the raw mass-matrix form reaches 4e-5 and the explicit-inverse form fails (error 1.0).
- **Input sampling.** Linear interpolation of the inputs between samples is second order: 0.5 % at 4 s sampling and 0.03 % at 1 s, against 12 % and 2.8 % when the samples are held.
- **The slow mode does transfer.** It belongs to the model's continuum solution, not to the reference basis. Against level 10 at K = 1: compatible switch 2.3–2.7 %, winds that load the observer 2.4–7.4 %, external harmonics with l - m even 41–50 %, incompatible switches 43–53 % (energy norm). Forcing that does not load the observer is converged to 5e-6 at K = 1.
- **Gram test (instantaneous responses).** For 13 independent forcings per order (three switches, six winds, four external harmonics) the Gram matrix of the H-normalized increments to level 10 is rank one to 6e-11, and its dominant direction is (I - P_K) g, g the observer representer, to 1e-5. Every observer-loading increment lies along it to 1e-5. The reviewer's interpretation holds. Primal increments were used rather than primal–dual residuals, because the latter would mix in the dual's own error.
- **Enrichment.** V_K + g_G, g_G the Galerkin representer on level G (one adjoint solve; a combination of level-G functions, so conforming in both the energy and the dissipation-form domain; it uses no forcing), reproduces level G for every forcing to 2e-5, at K = 1 plus one function (103 against 200 functions for G = 8). It cannot exceed level G, and the levels themselves converge only logarithmically.
- **Trajectories need a second function.** One decay mode of D v = lambda H v slows with every level, 0.0035, 0.0025, 0.0019, 0.0016 s^-1 at K = 4, 6, 8, 10 (about 0.018/(log(1/tau_min) + 2.1)), and lives next to the separatrix; no positive limit is visible. With g_8 alone, K = 1 matches level 8 up to 30 s but is 56–60 % off in energy at 59 s. With g_8 and the level-8 slow mode it matches level 8 throughout (104 against 200 functions), in energy and in the ionospheric current in every latitude band.
- **Effect on observables.** In the reference, 7–43 % of the ionospheric sheet current (squared) lies within 3 degrees of the separatrix footprint. At K = 1 the sheet current differs from level 10 by 9–47 % away from that band up to 30 s and by 81–88 % at 59 s; inside the band by 61–99 %. Even K = 8 differs from level 10 by 29–52 % inside the band.

*Assessment.*

1. Production needs no orthonormalization and no exponential: an L-stable implicit method of order at least two in mass-matrix form, linear solves, and linearly interpolated inputs.
2. The difficulty that transfers is physical in origin: a current layer at the separatrix whose energy and decay time grow slowly as it is resolved. With a sharp upper boundary tangent to the separatrix field lines this is what the frozen model predicts, and no polynomial refinement reaches its limit in practice. For observer-loading forcing with m ≥ 1, production results near the separatrix footprint are resolution-dependent at the tens-of-per-cent level. For m = 0 the observer vanishes and the references converge (B.3, B.7).
3. Enrichment works exactly as diagnosed (two functions per azimuthal order on a dipole), but it only transfers the accuracy of an offline fine level, and on IGRF the number of such functions would grow with the azimuthal resolution along the grazing curve. It is not a straightforward improvement, and I would not add it now.
4. The next decision is scientific, not numerical: whether the separatrix layer is physical. It is set by the sharp, tangent interface, and in reality its thickness would be limited by effects outside the model (MAGE's resolution at R_M, finite Alfvén travel time). Until that is decided, run production at a stated resolution near the separatrix and report the two-level difference there as an uncertainty.

*Unchanged:* the direct FAC orthogonality check remains outstanding; spatial, time-integration and input-sampling errors are reported separately; the physical architecture is unchanged.

**Eighth round (8 December 2026): is the separatrix layer physical?** The simple production route (no Cholesky, no enrichment) was accepted. The question was whether the slowly converging layer is a physical prediction or an artefact of the sharp upper boundary and its change of connectivity (`experiments/gap/separatrix_layer.py`; minimal specification, B.10; m = 1 and 2 alike unless stated).

*Mechanism.*

- The layer is set by the grazing observer: the electric field along B0 on the curve where field lines touch R_M. Ideality requires it to vanish there. While the gap responds, the exterior is frozen (prescribed potential, frozen load response, prescribed external field), so the gap alone must cancel that field, with currents on the lines that approach the curve. The field is a point value of the surface Faraday potential on R_M, whose kernel is logarithmic, and the gap's currents approach the field that measures it only logarithmically (B.5, B.6, B.9). Hence one mode per azimuthal order, energy and trace converging like 1/(log(1/tau_min) + c0), and a decay rate of about 0.018/(log(1/tau_min) + 2.1) s^-1, consistent with an inductance that grows like the logarithm while the dissipation stays finite.
- *Not the change of connectivity.* Tying the northern and southern segments of lines that cross R_M within tau_c of grazing into one circuit (a short connector; tau_c = 0.043, 0.12, 0.35) leaves the convergence, the rank-one structure and the decay rates unchanged (errors to two digits, rates to four). The trajectories change by at most 0.3 % away from the separatrix band for tau_c ≤ 0.12, and 3.4 % for tau_c = 0.35.
- *Not the gap equations as such.* For m = 0 the observer vanishes and there is no slow mode. Steady states D y = s carry no inductance and converge spectrally even inside the separatrix band: at most 1.5 % at K = 1, below 1e-4 at K = 4.
- *A property of a sharp interface.* Any closed coupling surface around the Earth has a tangency curve, because the zero net flux makes B0·n change sign. The same constraint arises wherever the exterior fields are frozen during the gap's response.

*Physical status.* The interface problem has three mathematical singularities at the separatrix: the separatrix sheet (finite), the field-aligned current proportional to 1/tau at the footprint (integrable), and, for m ≥ 1, the logarithmic layer, whose decay mode loses its damping in the continuum limit. In a complete MHD description nothing marks the field line that touches an arbitrary coupling sphere. The plasma just above it, on exterior loops whose Alfvén transit time vanishes at the tangency, takes part in the cancellation, so no concentration is expected there. The layer sits at the footprint of whichever R_M is chosen: 27.6, 34.4 and 44.4 degrees for 1.3, 1.5 and 2.0 R_E. A persistent current on an arbitrary L-shell is not physical, so refining towards the continuum limit is not a goal.

*Consequences away from the separatrix.* K = 1 (production-like) against K = 10; ground radial field b_r(R_I) and ionospheric electric field; error RMS in each band relative to the global RMS of the reference.

- Steady states: at most 1.5 %.
- Field-aligned-current driving by MAGE (compatible characteristic), periodic at 10 s to 6 h and transient: at most 3 % in the ground field and 2 % in E.
- Winds: at most 7 % and 10 %.
- m = 0: unaffected.
- External field changes with m ≥ 1 and l - m even: material at periods from 10 s to about an hour. With an isolated external field, whose exterior carries an electric field along B0 at the tangency, 64–175 % in the ground field and 14–74 % in E. With a potential that cancels the external field's own electric field along B0 there (not, as stated here originally, the potential an ideal exterior carries; see the ninth round): 13–31 % and 6–21 % at periods up to 10 min, and at most 2 % at 1 h and longer.
- Within 5 degrees of the separatrix footprint the response is dominated by the interface; 31–61 % of the squared response lies there.

*Sensitivity to R_M* (m = 1; winds on R_I and a uniform external field, physically identical for every R_M). The layer's share of the uniform-field shielding response grows with R_M: K = 1 against K = 10 differs by 39, 46 and 53 % in energy norm for 1.3, 1.5 and 2.0 R_E, and the slow decay rate at K = 10 is 0.0019, 0.0016 and 0.0011 s^-1. At the finest level, moving R_M from 1.5 to 1.3 or 2.0 R_E changes the ground field of PynaMIT's currents away from all footprints by 5–16 % and the ionospheric electric field by 11–38 %.

*Assessment.* The layer is an artefact of coupling an ideal gap to frozen exterior fields across a surface that touches the field. Its current is localized. Its consequences are limited for steady, current-driven, wind-driven and m = 0 responses, and material only for inductive responses to m ≥ 1 external field changes at periods of seconds to about an hour. No simpler formulation removes it: the short connector changes nothing, the load does not enter the instantaneous problem, and refinement converges to an unphysical limit. Removing it would need the exterior to respond at the tangency within the gap's step, i.e. tighter two-way coupling, which is outside the present scope.

*Decision.* Keep the formulation and proceed to production.

1. Do not grade towards the separatrix: one polynomial interval in tau per cap, so that the layer is represented at a fixed scale comparable to MAGE's resolution at R_M.
2. *(Withdrawn in the ninth round.)* Extend MAGE data rule 4 to the total exterior electric field along B0 on the grazing curve (the gradient part and the external field's rotational part), correcting the gradient part within MAGE's resolution band. An ideal exterior satisfies this, and it reduces the loading two- to threefold.
3. Document the limitation: responses within about 5 degrees of the separatrix footprint are interface-dominated, and inductive responses to m ≥ 1 external field changes at periods of seconds to an hour carry a representation uncertainty of 10–30 % away from it.

*Outstanding:* the direct FAC orthogonality check, V5 loops and V7 IGRF.

**Ninth round (8 December 2026): the reviewer's critique of the eighth round.** The three production rules were not accepted as proposed. Requested: the consistency of the extended data rule for continuous forcing, jumps and steady states; physically consistent combined forcing with jointly constructed inputs; the resolution sensitivity of the total response against that of the inductive correction; resolution sensitivity against physical error, with an extended-domain reference if feasible; a small, physically justified boundary correction if one exists, otherwise documentation and production at a stated resolution; the outstanding direct checks; preparation for IGRF (minimal specification, B.11–B.14).

*The data rule (B.11).*

- *Steady states.* An ideal exterior gives t·grad_S Phi = 0 at the tangency, so rule 4 (compatibility of the background) is consistent.
- *Continuous forcing.* Ideality constrains three traces along B0: the gradient part, the external field's rotational part and the rotational field of the currents below R_M as the exterior sees it. The boundary imports the first two and computes the third. The extended rule cancelled the first two against each other, which presumes the third vanishes. It is withdrawn, and so is the eighth round's statement that the balancing potential is what an ideal exterior carries.
- *Jumps.* The reviewer is right that a bounded potential carries no impulse. In the ideal limit the exterior potential does carry one: Psi = int Phi dt = -int b·Delta A ds along each line from its footprint (frozen flux on R_I). The remedy is in the data: take e and Phi jointly, and Phi with its full time integral (new data rule 5).
- *Consistency.* With exact jointly constructed data, an extended ideal solution satisfies the reduced weak equation (Mie gauge: the tangential A is rotational on spheres and pairs to zero with the curl-free sheets). The two-channel boundary is internally consistent; its accuracy rests on the exterior data.

*Extended-domain reference (B.12; m = 1, external jump; boundary at 2.5 R_E driving the reduced model at 1.5 R_E).*

- Jointly constructed data: the ionospheric electric field agrees to 0.2 and 0.1 % at K = 1, and 0.8 and 1.8 % at K = 4, on lines closed in both models and on lines reaching 2.5 R_E.
- Magnetic data only: 22–124 %. Far field only: 2–172 %. Rule 4 applied to the transient potential: 9–38 %.
- Between the two footprints the reference itself is not converged (2–10 % depending on its own closed-band resolution); field-aligned currents are not used as evidence.
- The finest reduced levels (K = 10) fail with these data: they resolve the tangency, where the constructed potential is accurate only to about 5e-4.

*Total against inductive response (B.13; m = 1, 2; K = 1 against K = 10).* All resolution sensitivity is in the inductive part. For the external drivers, E is entirely inductive: up to 74 % for isolated external fields and up to 21 % with the balancing potential; for the compatible drivers at most 10 %. The ground field's inductive part is resolved at 10–30 s and least resolved at an hour, where it is small: at most 6 % of the total for compatible drivers. At the instant of a jump the ground field is unchanged at every level. For rapid disturbances the dominant uncertainty is the exterior data, not the resolution.

*Boundary correction (item 5).*

- Rule 4 applied to transient data is harmful.
- A potential localized at the grazing circle that cancels the discrete grazing trace helps at coarse levels (5–16 %). It is worse than jointly constructed data and fails at fine levels: a convergence device, not adopted.
- The short connector changes nothing (eighth round).
- Moving R_M moves the layer and changes the far field by 5–38 %.
- No simple boundary correction is physically justified. The justified change is the data rule 5, which needs no new variables, tracing or machinery.

*Direct checks (B.14).* Volume-quadrature energies reproduce H to 2.5e-8. The jump dual is orthogonal to the field-aligned basis fields to at most 3e-6 (Cauchy–Schwarz relative). V5 line and loop voltages hold for switches and jumps. At production resolution, the jump violates ideality along upper lines by up to 1.4 % near the tangency. Passed.

*Decision.* Proceed to production with one polynomial interval per cap, stated with every result as part of the approximation; rule 4 for the background only; rule 5 for transient data. Documented limitations:

- inductive m ≥ 1 responses are resolution-sensitive (B.13);
- within about 5 degrees of the footprint the response is interface-dominated;
- for rapid disturbances the fidelity is bounded by the exterior data, above all the potential impulse.

*Open.* Finite ramps with jointly evolving data in the time domain; the reference's own limit between the footprints; m = 2 for the extended reference; whether the layer disappears in full MHD (expected, untested). V7 IGRF in the native environment, checklist in `docs/source/inductive_gap_status.rst`.
