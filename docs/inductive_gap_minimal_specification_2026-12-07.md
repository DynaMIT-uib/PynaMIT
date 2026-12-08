# Inductive gap — minimal model and production IVP

Proposed streamlined specification, 5 December 2026; grazing-admissibility addendum, 6 December 2026; explicit boundary and representation clarification, 7 December 2026; **revised after independent review, 7 December 2026** (`docs/inductive_gap_review_2026-12-07.md`, which lists every change), with a hybrid representation and a measured choice of upper-load basis. **The physics, the linkage IVP and the representation are frozen as of 7 December 2026;** reopen them only on concrete mathematical or numerical evidence. Based on the adopted gap specification (`docs/source/inductive_gap_model.rst`, `docs/source/upper_boundary.rst`) and the weak-IVP audit. No additional exterior physics is introduced. This is a specification, not a code change: the adopted upper boundary is not yet implemented.

Notation: R_I and R_M are radii; R_ion is the projected ionospheric Pedersen/Hall resistance operator; p is magnetic linkage; r is the instantaneous magnetic rate.

## 1. Physics and inputs

Fix the geometry and a smooth, nonvanishing, divergence-free, current-free background B0. In the gap, use linear magnetoquasistatics:

- div b_total = 0;
- curl b_total = mu0 alpha B0, with alpha constant along each connected field-line segment;
- E · B0 = 0;
- partial_t b_total = -curl E.

Include field-aligned separatrix sheet currents and Maxwell interface conditions. The self-field is potential below the ionosphere and in its mathematical exterior continuation. This continuation is not a solution of exterior MHD.

Write b_total = b + h(e), where b is the self-field and h(e) is a prescribed external potential field inside the upper sphere. For energy pairings, extend h by the decaying potential field matching its normal trace outside that sphere. The auxiliary closure of h is not part of the self-current state.

At the ionosphere, E_I = R_ion K + E_wind, with K the sheet current from the magnetic jump. At the upper sphere, prescribe one incoming potential datum g_M and use Phi_M = g_M + R_A j_M, where Phi_M determines the surface-gradient part of E_t and j_M is the outward radial current. Leave the rotational part to Faraday's law. If a reference model supplies Phi_ref and j_ref, take g_M = Phi_ref - R_A j_ref with consistent signs and gauges. The magnetic channel supplies e. Neither MAGE nor any exterior field-line tracing is required by the solver.

The rotational part of a reference model's tangential electric field is not used. By Faraday's law it carries the rate of change of the normal magnetic field. The external part of that rate is already supplied through e, and the self part is computed. Using the reference rotational field as well would prescribe the same rate twice, and would import the reference model's induction from currents that PynaMIT represents itself.

### Explicit boundary traces (same boundary conditions, not additional constraints)

Use the radially outward normal n on both spheres, the physical surface gradient grad_S and Laplacian Delta_S (including the radius factors), and define magnetic scalar potentials by b = -grad V.

- At R_I: b_total,n is continuous, K = n × (b_total^+ - b_total^-)/mu0, div_S K = -j_I, and E_t is continuous with E_I = R_ion K + E_wind. The perturbation below R_I is potential and regular at the centre. At the separatrix, impose normal magnetic continuity and tangential electric continuity in the appropriate weak sense; a tangential magnetic jump represents the field-aligned sheet current.
- At R_M: decompose the gap-side total tangential magnetic field as b_total,t = -grad_S beta + n × grad_S V_T, and the electric trace as E_t = -grad_S Phi_M + n × grad_S Psi_M. Let e_lm be the prescribed external radial magnetic field at R_M (not the scalar-potential coefficient). The magnetic channel is precisely

      beta_lm = R_M/(l+1) b_total,n,lm
                - R_M (2l+1)/(l(l+1)) e_lm,  l >= 1.

  This follows from the decaying self-potential r^(-l-1) and regular external potential r^l, with b_total,n continuous into the auxiliary continuation. It does not prescribe b_total,n, nor does it set V_T to zero on the gap side. Ampere gives mu0 j_M = Delta_S V_T. The auxiliary upper closure K_M is the gradient sheet satisfying div_S K_M = j_M; it is a mathematical representation, not an assertion about physical current paths in the magnetosphere. The auxiliary external-field continuation is likewise not physical exterior MHD.
- The electric channel is Phi_M = g_M + R_A j_M, with -Delta_S Psi_M = partial_t b_total,n on smooth intervals. The rotational trace is not independently imposed. At a magnetic jump apply the integrated Faraday law to the total field change instead of evaluating a finite rate at the jump. The reconstructed total trace must satisfy ideality, including at grazing (Section 5).

For regular fields, integration over the upper sphere gives the exact perturbation Poynting-work identity

    P_M = (1/mu0) integral_S (E × b_total)·n dS
        = <Phi_M,j_M> + (1/mu0)<beta,partial_t b_total,n>.

For singular traces use the appropriate weak pairings when defined. In the homogeneous exterior (e=g_M=0), the first term is the nonnegative Alfvén load power; the second is the time derivative of the decaying self-field's exterior magnetic energy, U_ext = <b_n,mathcal_M b_n>/(2 mu0), where mathcal_M has modal weights R_M/(l+1). This separates radiation from magnetic storage without asserting exact physical separation of exterior MHD modes. The two channels are coupled through the interior magnetic evolution. With forcing, use the weak-IVP self-field energy identity in Section 3, not the homogeneous power formula alone.

On the full sphere, normal magnetic flux and net radial current vanish for the globally divergence-free magnetic and current systems, respectively. Surface scalar potentials have arbitrary additive constants; fix the mean-free gauge. No l=0 inverse-Laplacian or monopole degree of freedom is used.

The two upper channels constitute a passive reduced boundary. They omit exterior return waves and the magnetic feedback of changes in exterior FACs, which need not vanish at low frequency for oblique fields. Test the influence of that omission separately, using the existing external-field input.

Gap plasma inertia is also omitted. Its importance is measured per field line by two ratios, with Sigma_A,rms the RMS Alfvén conductance 1/(mu0 v_A) along the line:

- eps_drive = (Sigma_A,rms/Sigma_far)^2, for the current at the end where a drive enters. The inductive correction improves on electrostatic mapping there only if eps_drive < 1/2.
- eps_far = Sigma_A,rms^2/(Sigma_near Sigma_far), for the current at the far end. The inductive correction always improves on electrostatic mapping to first order there.

A one-dimensional estimate (`experiments/gap/transmission_line.py`) finds the inductive gap a controlled improvement on closed lines by day and for currents driven from the upper boundary, but not for ionospheric drives on upper-connected lines.

## 2. One governing weak equation

Let A0 be the magnetic current core: gap FACs and separatrix sheets, their ionospheric closure plus equivalent currents, and a curl-free upper mathematical closure sheet. Use outward radial normals, div_S K_I = -j_I and div_S K_M = j_M. Build the associated globally divergence-free magnetic fields; include all magnetic cross terms. Let (v,b)_H = mu0^(-1) integral over all space of v·b dV.

For every magnetic test field v in A0, impose

    (v, partial_t [b+h(e)])_H
      + <K_v, R_ion K + E_wind>_I
      + <j_M,v, g_M + R_A j_M>_M = 0.

Use weak pairings for singular currents. This equation is the production weak model. Each basis current is a circuit: the equation states that the rate of change of its flux linkage plus its boundary voltages vanishes. It is obtained from Faraday's law; the gap work vanishes by ideality, so the electric field never appears in the gap, and only the boundary work remains. Do not impose additional current-mapping, ribbon-voltage or surface-Faraday equations on the same unknowns. Exact equivalence to a strong ideal electric reconstruction still requires the compatibility/completeness checks below.

The separatrix sheets are required, not optional. The exact axisymmetric dipole switch (Appendix B) has a sheet in its rate whenever the drive is curved at the grazing curve.

## 3. Discrete IVP

For a fixed independent magnetic basis b_i, write b = sum_i y_i b_i. Assemble, for a real basis (use adjoints for complex coefficients),

    H_ij = (b_i,b_j)_H
    F_ik = (b_i,h_k)_H
    D_ij = <K_i,R_ion K_j> + <j_i,R_A j_j>
    s_i  = -<K_i,E_wind> - <j_i,g_M>.

Use the external radial-field SH coefficient convention if constructing F from the upper trace. For orthonormal unit-sphere harmonics its modal weight is R_M^3 (2l+1)/(mu0 l(l+1)), l>=1, multiplying conj(b_i,r,lm) e_lm. Other normalizations require conversion. For nonorthonormal harmonics use the actual harmonic inner-product Gram matrix in pairings (or transform to an orthonormal basis). The modal eigenvalues of -Delta_S are l(l+1)/R^2 in every normalization. Physical fields, power, and observer values must be invariant under consistent changes of basis; individual matrix entries and coefficients need not be.

The complete semidiscrete equation is

    d/dt(H y + F e) = s - D y.

Integrate magnetic linkage p = H y + F e:

    y = solve(H, p - F e)
    p' = s - D y
    p(t0) = H y0 + F e(t0).

This is an ordinary IVP with the same dimension as y. It needs no differentiation of e, DAE solver, or additional dynamic state. At a jump of e, p is continuous, so H Delta y = -F Delta e. Do not separately apply another shielding jump. Split integration at input discontinuities. Interpolate sampled inputs linearly between samples (second order; holding them is first order, B.9), and keep jumps only where the data jump. Integrate with an L-stable implicit method of order at least two in mass-matrix form, i.e. with linear solves in H + h a D, or with the exponential propagator including its piecewise-linear input terms. Never form inverses of H or of stage matrices explicitly. At production resolution no orthonormalization of the basis is needed (B.9). Equivalently, integrate H y' = s - D y on each interval and apply Delta y = -solve(H, F Delta e) at input jumps; the states are identical. Reconstruct the physical fields as needed. Steady state, when it exists, solves D y = s. Do not assume D invertible.

**Representation (hybrid).** Different quantities need not share a basis or coordinates, and no general three-dimensional field-line coordinate system is introduced.

- Magnetic fields, H and F: the existing spherical-harmonic operators.
- FAC amplitudes: functions on the ionospheric footprints (closed band, northern and southern caps, separatrix sheets), mapped along field lines by the existing tracing. This field-line parametrization is unavoidable, because alpha is constant along each segment. Production uses one polynomial interval in tau per cap and does not grade towards the separatrix. The structure there is an interface artefact whose continuum limit is not physical (B.10), but this resolution is part of the approximation, not a converged or inherently correct representation: refining it changes inductive responses to m ≥ 1 external field changes (B.13). State the resolution with every production result.
- Upper load: Section 4.
- Electric dual (verification only): Section 5.

For fixed geometry, precompute H, F, the current-trace operators and boundary pairing matrices. Factor H if affordable; otherwise use a controlled linear solve. Update material coefficients when needed. The unforced energy U = y^T H y/2 obeys

    U' = -y^T (D_P + D_A) y <= 0.

For continuous forcing add y^T s - y^T F e'. Across an external-field jump use Delta U = -(y_plus+y_minus)^T F Delta e/2. These are self-field energy identities, not the actual exterior MHD energy.

## 4. Upper load without a grazing cutoff

Keep the existing inclination-dependent tensor. With c = bhat·n and a = bhat - c n, the load is the variational inverse of

    a_A(phi,psi) = integral_S Sigma_A [ |c| grad_S phi·grad_S psi
                        + (a·grad_S phi)(a·grad_S psi)/|c| ] dS,

on connected, mean-free finite-energy potentials. Solve a_A(phi,psi) = <j_M,psi>; R_A j_M = phi. Use compatible driving g_M in the same energy space (Section 5, admissibility level b). Compatibility concerns the total electric field along B0 on the grazing curve. In steady states this is a·grad_S g_M = 0. For time-varying data the total also contains the rotational field of the currents below R_M, which the reduced model computes itself, so transient data are not corrected (B.11). Document any projection of incompatible background data.

Simpler implementation: extend each surface basis potential constantly along its gap field-line segment, denoting the local extension by P. Then exactly

    a_A(phi,psi) = integral_S Sigma_A |c| grad P_phi·grad P_psi dS.

Use the existing field-line labels for these basis gradients, or integrate after pullback to the upper-connected ionospheric footprints via |B_n,M| dS_M = |B_n,I| dS_I. The pulled-back weight is Sigma_A |B_n,I|/|B_M|, multiplying |grad P|^2 evaluated at the upper crossing. This avoids explicit division by c under a regular fold and nondegenerate footpoint map. It does not introduce new exterior geometry. The two upper branches must share their potential trace at the grazing curve; no separate branch gauges. Use ordinary charts where apex labels degenerate (e.g. poles). Include distributional j_M through weak pairings. This is an exact change of representation of the adopted load, not a different boundary condition.

**Choice of load basis.** The load has its own basis; it need not share one with the fields. Plain surface spherical harmonics are inadmissible: any function with a·grad_S phi ≠ 0 on the grazing curve has a divergent stiffness entry.

- *Footprint pull-back (production).* For Euler-type labels, |B_n| dS_M = dq1 dq2, so

      a_A(phi,psi) = integral (Sigma_A/|B|) grad P_phi·grad P_psi dq1 dq2,
      <j_M,psi>   = integral alpha P_psi dq1 dq2.

  Both are regular integrals over the upper-connected footprint caps, glued at the separatrix footprint. With FAC amplitudes on the same footprints, the current pairing needs no quadrature on R_M. Incompatible data can enter only through g_M, and show up as energy growth under refinement (Appendix A.5).

  On each cap, use polynomials in tau, the cosine of the line's crossing of R_M (equivalently the square root of the label t), and impose d phi/d tau = 0 at the rim for finite load energy. The exact switch rate gives upper currents that stay finite at grazing (FAC amplitudes ~ 1/tau, Appendix B.3). For such currents, polynomials in the label t converge only algebraically, while polynomials in tau converge spectrally.
- *Constrained spherical harmonics (dipole).* Impose partial_theta phi = 0 on the grazing circle, one linear condition per azimuthal order. This is admissible and complete. When the load carries flux across the grazing circle, its potential has a kink there (proportional to x|x|), and the energy error falls only as L^-2. One kink function x|x|(1-x^2)^(m/2) per order restores fast convergence. For IGRF this route would need the condition along a grazing curve that is not a coordinate line.

*Load flux is not plasma current crossing the separatrix.* The load's surface current Sigma_A grad_S phi, like the closure sheet K_M, belongs to the reduced exterior stand-in. It may carry current across the grazing curve, redistributing it between the northern and southern branches of R_M. Inside the gap the current stays field-aligned, j = alpha B0, and none crosses the separatrix. For m = 0 on a dipole, the load flux across the grazing circle equals the upper current through the northern branch: the north–south imbalance of the upper-connected currents.

Measured on a dipole (`experiments/gap/upper_load_dipole.py`, m = 0, 1, 2, exact reference for m = 0), 10^-6 in the load energy needs per azimuthal order:

| Basis | Currents vanishing at grazing | Currents finite at grazing |
|---|---|---|
| Constrained harmonics | 15–16 without load flux; over 128 with it (L^-2) | over 128 (L^-2) |
| Constrained harmonics and one kink function | 16–33 | about 64 (L^-4) |
| Footprint caps, polynomials in the label t | 16–17 (spectral) | 46–64 (N^-3) |
| Footprint caps, polynomials in tau, rim condition | 14–30 (spectral) | 14–30 (spectral) |
| Footprint caps, piecewise linear | over 1000 (1e-4 at 127–511) | not run |

Condition numbers stay below 1e8 at these sizes. Use the footprint pull-back with polynomials in tau in production. On a dipole, keep constrained harmonics with one kink function as an independent check: for sources symmetric about the grazing circle, constrained harmonics and footprint polynomials in t span the same solution space at matched size and agree to 1e-13.

On IGRF the footprint formulation carries over, but its conditioning and convergence must be re-established. Compared with the dipole, the grazing curve is general, azimuthal modes couple, the mapping derivatives are numerical, the footprint domains are irregular, and the branches are glued along a general curve.

For example, in a dipole let x=cos(theta), q=R_M/(1-x^2), and use signed label lambda=sgn(x)(q/R_M-1). The axisymmetric dimensionless load stiffness in lambda is sqrt(1+3x^2)/(1-x^2), finite at grazing. This is the existing apex-height label with a branch sign, rather than a separate special coordinate.

Assemble the load stiffness L_A and current pairing J in the chosen potential basis. Then D_A = J^T solve(L_A,J), or apply this factorization matrix-free. Gauge-fix L_A. Check regularity of the actual geometry/bases before relying on this construction; it does not guarantee compatibility of arbitrary total electric traces.

## 5. Verification, not extra equations

Keep the electric variational problem as an independent frozen-data reference, for compatible data admitting square-integrable ideal electric fields with square-integrable curl (H(curl) in the bounded gap). Impose the required tangential traces and Maxwell interface conditions in their appropriate weak sense. A finite curl norm alone is insufficient locally: a singular electrostatic gradient can have zero curl but infinite electric L2 norm. This is an admissibility requirement for regular electric reconstruction, not an additional term in the magnetic energy, a new evolution equation, or a claim that every weak magnetic IVP state has such a reconstruction. A conforming magnetic rate r_h and electric-derived rate d_h give the hypercircle bound ||r-r_h||_H <= ||r_h-d_h||_H for the exact weak energy-space rate r. A general weak IVP derivative need only lie in the dual of the dissipation form domain. Do not assume the dual infimum equals the primal without a density/orthogonality result. The full ideal electric reconstruction is not yet established for general non-axisymmetric grazing geometry.

For the dual, parametrize ideal fields as E = B0 × u, with the drift u in the existing spherical-harmonic and radial representation. Then E·B0 = 0 holds exactly, without loss of generality (u = E × B0/|B0|^2 represents any ideal field), and a bounded drift gives B0,t·E_t = O(B0,n) at grazing automatically. A separatrix sheet corresponds to a jump of the drift across the separatrix surface; add jump functions using the existing closed/upper classification of field lines. Field-line components (Appendix B.2) are an analysis device, not a discretization.

- The map u -> u + f B0 leaves E unchanged. Remove this parallel nullspace with a penalty on the integral of (u·B0)^2, which does not change E, or with a minimum-norm solve; report the conditioning.
- Pointwise ideality does not establish completeness: the discrete dual space must approximate every admissible ideal field, including the nonsmooth fields of separatrix sheets, while meeting the traces exactly. Verify this by convergence to the exact references of Appendix B.3, with and without the jump functions.

**Global structure.** Unlike the local controls, the global problem prescribes the regular trace E_t = E_I on R_I, and every gap field line reaches R_I. An ideal curl-free gradient is constant along field lines, so a singular one would be singular at the footprints, which the R_I trace excludes. An incompatible total upper trace must then be carried by field-aligned variation of the electric field, which costs logarithmically divergent magnetic-rate energy (Appendix B.2). In the global problem the magnetic-rate energy therefore does detect grazing incompatibility, but only logarithmically, so it is easy to miss at moderate resolution. Monitor the electric L2 norm of the dual as a redundant check.

**Admissibility levels.**

- (a) Instantaneous rate. The total trace must satisfy B0,t·E_t = 0 on the grazing curve, and the rotational part may cancel the gradient part there. In a dipole this cancellation is possible exactly when the azimuthal mean of the along-field derivative of the gradient datum vanishes on the grazing circle (analysis in Appendix B.2; to be confirmed by the m = 1, 2 tests).
- (b) Steady state and long-time evolution. There is no rotational part, so the gradient datum itself must be compatible: a·grad_S g_M = 0 on the grazing curve, i.e. g_M in the energy space of a_A. This is the production requirement.

**Prediction to test.** For compatible data and regular states, the continuum weak rate satisfies the total-trace condition without imposing it (Appendix B.1). The grazing observer should therefore converge to zero under refinement. A persistent residual signals an assembly error, a nonconforming space or a closure defect.

*Status (dipole reference, m = 1, 2; `experiments/gap/dipole_reference_hp.py`, `electric_dual.py`, `grazing_observer_bound.py`; Appendix B.5–B.6). Certified means: conforming primal and dual spaces, with every numerical control (quadrature, harmonic truncation, roundoff) at least ten times below the quoted figure.*

- **Level (a) holds for smooth zero-mean incompatible m = 1, 2 drives on a dipole.** The explicit lift (Appendix B.4) and the duals of B.5 bound the exact switch energy above, whatever the magnetic discretization.
- **Compatible curved drives: certified energy brackets of 0.079 % (m = 1) and 0.050 % (m = 2).** The guaranteed rate-norm errors are at most 2.8 % and 2.2 %.
- **Incompatible drives: certified brackets of 18–31 %.** The duals appear sharp. The tested magnetic primal spaces converge slowly: energy and grazing trace both follow 1/(log(1/tau_min) + c0), and this is an observed law for these spaces, not a theorem.
- **The slow convergence is carried by one mode.** Its amplitude is a linear functional C(f) of the drive, and the energy deficit is 0.235 C(f)^2/(log(1/tau_min) + c0) for every drive and mixture tested. The mixture with C = 0 converges to 2e-9 at the third mesh level.
- **Grazing observer.** For a fixed azimuthal order the observer is bounded in the all-space energy norm (B.6). The exact total trace at the grazing circle is certified to lie in [-17.9, 28.4] V (m = 1) and [-10.7, 18.1] V (m = 2) for the 1 kV compatible drives. For the incompatible drives the certified intervals (about ±800 V) carry no information. Extrapolation, reported separately, puts the trace within a few volts of zero for every drive, as prediction B.1 and level (a) require.
- **External magnetic jumps** (B.7, `experiments/gap/external_jump.py`). The shielding response is verified as the orthogonal projection of the external field onto the magnetic space, with a dual that minimizes 1/2 ||h - d||^2.
  - The axisymmetric reference is exact.
  - Frozen flux at R_I holds to 3e-11.
  - Harmonics with l - m odd give certified shielded energies to 1e-6 or better.
  - Harmonics that load the grazing observer excite the same slow mode as the switches, with the same constant 0.235 and the same c0, so their brackets are 19–24 %.
- **Trajectories (V6, B.8, `experiments/gap/trajectory.py`).** With the full operators (ionospheric Pedersen and Hall closure, tensor Alfvén load, characteristic, wind and external driving):
  - the semidiscrete energy identities hold to 4e-13, linkage is continuous at jumps, and linkage integration equals direct integration with explicit shielding jumps to 1e-12;
  - time integration converges at the method's order, and held inputs are first order in the sample interval;
  - the trajectory's accuracy is set by space, not time. Forcing that loads the grazing observer carries the slow mode (level differences of 3–13 %); observer-free forcing agrees across levels to 1e-13.
  - Integration must not form inverses explicitly. With explicit inverses the raw coordinates stall at 1e-3 (Jacobi-scaled condition number 3e8); in mass-matrix form they are as accurate as energy-orthonormal coordinates at production resolution (B.9).
- **Production relevance (B.9).** The near-separatrix conditioning stays in the strongly graded reference (scaled condition number 3e3–3e4 at production-like resolution). The slow mode transfers: against the finest level, production-like spaces err by 2–7 % for compatible switches and observer-loading winds and by 41–53 % for external harmonics with l - m even and incompatible switches; observer-free forcing is converged. The increments are rank one along the observer representer (Gram test, 13 forcings per order). Trajectories add one slowly decaying near-separatrix mode. Enrichment with these two functions reproduces a fine level at production cost but cannot exceed it; it is not adopted.
- **The separatrix layer is an interface artefact (B.10).** It is forced by ideality at the curve where field lines touch R_M while the exterior is frozen. It does not depend on the change of connectivity (a short connector changes nothing), it is absent for m = 0, and it does not affect steady states. Away from the footprint, refining from K = 1 to K = 10 changes current- and wind-driven responses by at most 10 %. For isolated m ≥ 1 external field changes, the data most sensitive to the tangency, the ionospheric electric field changes by up to 74 % and the ground field by up to 120 % of its inductive part (B.13). These are resolution differences, not bounds on the modelling error. Against an extended-domain reference with jointly constructed exterior data, the coarse levels reproduce the ionospheric electric field after an external jump to within 2 % away from both footprints, whereas omitting the exterior potential impulse costs 20–120 % (B.12). Production keeps the formulation at one interval per cap, applies data rule 4 to the background only, passes transient exterior data jointly and unchanged (B.11), and documents the limitation.
- **A growth test cannot decide finiteness.** Over any practical range the magnetic energy creeps up almost linearly in log(1/h), even when it is bounded. Decide with the dual bound.

Acceptance checks:

1. current closure, energy and shielding jumps;
2. steady mapping and the exact axisymmetric switch references (Appendix B.3);
3. non-axisymmetric switch and nested primal/dual/ribbon convergence;
4. total upper tangential electric trace compatibility at grazing, including the rotational part reconstructed from Faraday, after the observer unit tests pass (`experiments/gap/grazing_checks.py`);
5. independent time-step/trajectory convergence;
6. the local negative/positive grazing controls in Appendix A and independent monitoring of the reconstructed electric L2 norm.

Measure verification errors against the inductive correction itself (the difference between the inductive and the electrostatic response), not against the total response. Do not certify electric regularity from a small primal/dual magnetic-rate gap alone. Check for null or redundant magnetic modes, and if a dual gap plateaus distinguish assembly error, nonconforming spaces and incompleteness before changing the physics. Assess gap inertia and boundary-model sensitivity separately from numerical errors.

Continuum well-posedness is conditional on the fixed geometry, closable dissipative traces and uniformly bounded/coercive material forms on the graph space described in the detailed IVP audit. Strong-form equivalence, arbitrary nonsmooth electric lifts and production-code verification are still open. Keep those analyses in the technical appendix rather than enlarge the production model.

## Appendix A. Local grazing-admissibility benchmark (required verification)

This test isolates the fold geometry. It is independent of the production magnetic basis and requires no exterior model. Use nondimensional local Cartesian coordinates, with the gap z < 0 and upper boundary z = 0. The test concerns electric admissibility, not a full solution of the global coupled IVP with arbitrary lower-boundary data.

The local background is oblique: at the grazing line the field direction makes 45 degrees with the line. In a dipole the field is perpendicular to the grazing circle. In the oblique case, a potential that varies along the grazing curve is incompatible unless its derivative across the curve (within the sphere) compensates; this is the generic situation for reference data on the IGRF grazing curve.

### A.1 Elementary analytic controls

Use the local divergence-free background B0 = (1, 1, -x), with invariants

    eta = y - x,
    q   = z + x^2/2.

Indeed, B0·grad eta = B0·grad q = 0. The grazing line is x = z = 0; q = 0 is the separatrix. In the part of the gap with q > 0, the two branches have top crossings x = +/-sqrt(2q).

**Negative control.** Prescribe the smooth upper potential phi_top = y. The field-line-constant extensions on the two branches are

    phi_bad = eta +/- sqrt(2q).

They agree at q = 0 (extend by eta on q <= 0 for this local test), and E_bad = -grad phi_bad satisfies E_bad·B0 = 0. But |E_bad,z| = 1/sqrt(2q), and the volume L2 norm squared diverges logarithmically as q -> 0 from the upper-connected side. The gradient is locally integrable and curl E_bad = 0 distributionally; it is not in H(curl) because E_bad is not in L2.

**Positive control.** Prescribe phi_top = y - x + x^2/2. The extension phi_good = eta + q is smooth, matches the two traces, is ideal, and has bounded E_good = -grad phi_good and zero curl.

The exact gradient fields in the positive-x branch are

    E_bad  = (1 - x/sqrt(2q), -1, -1/sqrt(2q)),
    E_good = (1 - x, -1, -1).

Both controls have zero magnetic rate. A curl-only objective therefore cannot distinguish them locally. Do not add an electric-energy term to the governing magnetic IVP just to detect this: use the admissible function space and an independent regularity diagnostic. (Globally, the regular R_I trace excludes the curl-free singular gradient; see Section 5 and Appendix B.)

The singular part of the Alfvén surface form at z = 0 is proportional near x = 0 to

    integral |(partial_x + partial_y) phi_top|^2 / |x| dx dy.

The negative control has numerator 1 and logarithmically divergent load energy; the positive control has numerator x^2 and finite load energy. Matching branch traces alone does not enforce this condition.

### A.2 Current-free version (primary test for the PynaMIT assumptions)

The elementary field has nonzero curl and is only a kinematic control. For a locally potential, divergence-free, nonvanishing background use instead

    B0  = (1 - z, 1, -x),
    q   = z - z^2/2 + x^2/2,
    eta = y - artanh(x/(1-z)).

Restrict to a compact local chart with |x/(1-z)| < 1 and sufficiently small |x| and |z|. Direct differentiation gives div B0 = curl B0 = 0 and B0·grad eta = B0·grad q = 0. At the upper surface q = x^2/2. The negative and positive controls are now

    phi_bad,top  = y,
    phi_bad      = eta +/- artanh(sqrt(2q))   (q > 0),
    phi_good,top = y - artanh(x) + x^2/2,
    phi_good     = eta + q.

Use eta for the negative control on q <= 0 locally. The two negative branches again agree at q = 0 but have a q^(-1/2) normal-field singularity. The volume Jacobian dz/dq = 1/(1-z) is bounded and nonzero in the chart, so the squared L2 norm has the same logarithmic divergence. The positive control is bounded on compact subcharts. On the top surface the field B0 is identical to that in A.1, and the directional derivative for the positive trace is x - x^2/(1-x^2) = O(x); its weighted load energy is finite. Use this version to test admissibility without violating the current-free background assumption.

### A.3 An exact refinement reference

For A.1 on the positive-x branch, integrate over a fixed observation strip 1/4 <= x <= 1/2, 0 <= eta <= 1, delta <= q <= Q = 0.01. This strip lies below z = 0 and approaches the separatrix as delta decreases; dx dy dz = dx d eta dq. Define

    A = integral_(1/4)^(1/2) dx,
    B = integral_(1/4)^(1/2) x dx,
    C = integral_(1/4)^(1/2) (1+x^2) dx,
    G = integral_(1/4)^(1/2) ((x-1)^2+2) dx.

Then the exact squared norms on the strip are

    N_bad(delta)  = 2 A (Q-delta) - 2 B [sqrt(2Q)-sqrt(2delta)]
                    + (C/2) log(Q/delta),
    N_good(delta) = G (Q-delta).

The bad norm squared increases by C log(10)/2 per decade asymptotically; the good norm squared tends to G Q. These are nondimensional electric norms, not magnetic-rate energy or physical MHD energy. For an actual numerical implementation use resolved quadrature and distinguish the geometric cutoff delta from the discretization length h; the same logarithmic scaling in h is not guaranteed for every mesh parametrization.

For A.2 on the same strip (with the Jacobian), the bad norm squared grows asymptotically by (log(10)/2) integral_(1/4)^(1/2) (1+2x^2)/sqrt(1+x^2) dx per decade.

### A.4 Acceptance criteria

1. Reproduce the two local analytic controls, including the current-free version. Verify branch matching, ideality and zero distributional curl; demonstrate the contrasting volume L2 behavior under refinement and the contrasting weighted surface energies.
2. Demonstrate that the incompatible negative trace is not silently treated as finite-energy admissible by the numerical Alfvén/dual spaces. If it is projected onto an admissible finite-dimensional space, record the projection, residual and energy growth; do not claim convergence to the incompatible prescribed trace in the energy space. The regular control must converge without an arbitrary |c| cutoff.
3. In inductive tests, enforce/check the *total* electric trace, not only the gradient part. For smooth compatible traces require B0,t·E_t = O(B0,n) near grazing, hence B0,t·E_t = 0 on the curve. In weak/nonsmooth cases assess finite-energy liftability rather than rely on a pointwise condition. A regular trace at the curve alone is not a proof of H(curl) admissibility throughout the gap.
4. For non-axisymmetric dipole m=1 and m=2, include characteristic switches and non-axisymmetric external magnetic jumps. Reconstruct the rotational trace from Faraday's law. For a smooth admissible gradient trace, the dipole condition is partial_phi Psi_M = 0 on the grazing circle, with -Delta_S Psi_M = partial_t b_total,n. For a gradient datum with nonzero along-field derivative but zero azimuthal mean on the grazing circle, test the total trace, partial_theta Phi_M + partial_phi Psi_M = 0. At magnetic input jumps test the integrated electric impulse separately; the finite-rate check applies on the held-input intervals.
5. Monitor the volume electric L2 norm in the gap (with controlled integration and fixed physical normalization), alongside the magnetic-rate hypercircle gap, ribbon residuals, grazing trace and observable convergence. A small magnetic-rate error is not evidence of electric L2 regularity. Check convergence to a regular solution, or explicitly identify a nonunique curl-free component, an incompatible trace, a nonconforming discretization or a failure of strong reconstruction. Do not confuse a gauge choice for scalar potentials with a change of the physical E field.

Passing these controls is necessary evidence for a regular reconstruction, not a global existence or density theorem. The weak magnetic IVP remains the production formulation. The local counterexample does not by itself establish that the global weak IVP is inconsistent; it demonstrates why its equivalence to regular ideal electrodynamics must be verified independently.

### A.5 Verification record (7 December 2026)

`experiments/gap/grazing_checks.py`, results in `experiments/gap/results/grazing_checks_2026-12-07.json`. Gradients are finite differences of the potentials, not the closed-form fields.

| Check | A.1 | A.2 |
|---|---|---|
| B0·grad q, B0·grad eta (max) | 2e-12, 1e-11 | 2e-12, 6e-11 |
| div B0; curl B0 | 0; (0, 1, 0) | 0; 0 |
| Ideality, max \|E·B0\|/(\|E\|\|B0\|), bad / good | 2e-8 / 3e-10 | 4e-9 / 8e-10 |
| Top traces reproduced (max error) | 6e-17 | 6e-17 |
| Branch difference at q = 1e-8 | 2.8e-4 | 2.8e-4 |
| Strip norm, bad, against the exact formula | 2.3e-7 relative | — |
| Strip norm, good, against the exact formula | 1.4e-12 relative | — |
| Bad growth per decade, last decade (predicted) | 0.3296 (0.3298) | 0.3465 (0.3469) |
| Good strip norm, delta = 1e-7 | 0.0059895 (G Q = 0.0059896) | 0.0046269, converged |
| Weighted surface energy, bad, growth per decade | 3.256 = 2 log(10)/sqrt(2) | 3.256 |
| Weighted surface energy, good | 0.171573, converged | 0.202538, converged |

Discrete label space: piecewise-linear functions in the signed label lambda = sgn(x) x^2/2. The interpolant (which is the energy projection for cellwise-constant weights) of the negative trace has energy growing by 0.490130 per halving of h (predicted log(2)/sqrt(2) = 0.490129). The positive trace is represented with energy 0.171573, equal to the weighted surface energy above, which checks the change of representation of Section 4.

## Appendix B. Global grazing structure and an exact reference

### B.1 Compatible data give a compatible total trace (derivation sketch)

Let r be the weak rate, with finite energy. Write r = -curl E' with any regular E', then fix the gauge by integrating along field lines from R_I: E = E' + grad phi, with phi = phi_I at the footprint and B0·grad phi = -E'·B0. The weak equation tested with thin upper-connected circuits gives the upper gradient trace pointwise on every non-grazing crossing.

Near the grazing curve, a field line just outside the separatrix crosses R_M at distance x_c = sqrt(2q) from the curve. Evaluate phi at the crossing in two ways:

- by integration from the footprint: a regular function of q, plus a term linear in x_c that comes from the moving end point of the integral and is proportional to E'·bhat at the grazing point;
- from the prescribed upper trace: phi_M(x_c) = phi_M(0) + x_c times the derivative of phi_M across the curve, plus higher order.

Matching the coefficients of x_c = sqrt(2q) gives B0,t·E_t = 0 at grazing, for the total trace E_t = E'_t + grad_S phi. This uses regular data, a locally continuous E' and a regular footprint map; it is a sketch, not a theorem.

### B.2 Cost of an incompatible trace

Write the ideal field as E = e1 grad q1 + e2 grad q2 with field-line labels (q1, q2). Ideality on R_M gives B0,t·E_t = -c E_r, so a trace with B0,t·E_t = gamma ≠ 0 at grazing makes e1 ~ gamma/|c| at the crossings. Along each upper-connected line e1 must reach its regular R_I value. The resulting field-aligned derivative contributes |partial_s e1|^2 ~ gamma^2/q to the magnetic-rate energy density, and the integral over q diverges logarithmically.

A rotational part with B0,t·E_t = 0 removes this divergence. It leaves e2 with a sqrt(q) dependence on the labels near the crossings. A lift of that part that decays over a distance proportional to q^beta along the line, with 0 < beta < 2, has finite energy. Hence admissibility level (a) of Section 5.

### B.3 Exact axisymmetric dipole switch

For a dipole and an axisymmetric step in the gradient datum, every upper-connected flux shell is a coaxial line. Faraday's law on the meridional loop between neighbouring upper-connected lines gives the rate of the current the shell encloses; closed shells get no rate, and the minimum-energy electric field gives the same rate line by line. With theta the colatitude of a line's crossing of R_M (northern hemisphere) and theta_I that of its footprint,

    rho partial_t b_phi = e_M/(cos theta_I - cos theta),
    e_M = partial_theta delta g sin^3(theta)/(2 R_M cos theta),
    U = (pi/(2 mu0 R_M)) integral_0^(pi/2) (partial_theta delta g)^2 sin^3(theta)
        / (cos theta (cos theta_I - cos theta)) d theta,

where U = (2 mu0)^(-1) integral |partial_t b|^2 dV. Reference values, northern hemisphere, `experiments/gap/axisymmetric_switch.py`:

- Gaussian cap of 1 kV at 30 degrees colatitude, width 8 degrees: U = 3.74767e6 J s^-2. The one-dimensional integral and a volume quadrature agree to 1e-11. No sheet.
- delta g = 1 kV cos^2(theta) (compatible, curved at grazing): U = 5.15655e5 J s^-2, with a separatrix sheet whose current grows at 923 A/s.
- delta g = 1 kV cos(theta) (incompatible): U grows by 5.31333e5 J s^-2 per decade of the grazing cutoff, exactly as predicted from the integrand.

Primal energies must rise monotonically to the first two values under nested refinement, and the separatrix sheet amplitude must converge to the stated rate.

Next to the separatrix, the exact rate's FAC amplitude on the upper side behaves like 1/tau, because the segment length factor is cos(theta_I) - tau. A primal cap basis must contain this family.

- With polynomials in t alone, the sheet rate is still 4 % off at degree 20.
- With polynomials in t plus one function (1-t)^(m/2)/tau, the stage A reference (`experiments/gap/dipole_reference.py`, m = 0) gives:
  - cos^2 drive: U to 8e-10 and the sheet rate to 0.006 % (922.96 A/s against 923.02);
  - cap drive: U to 6e-7.
- Primal energies rise monotonically in both cases.

### B.4 Explicit electric lift for zero-mean incompatible drives (dipole)

For a pure characteristic switch at fixed magnetic state, take a smooth gradient increment Phi whose theta-derivative on the grazing circle has zero azimuthal mean. Then:

1. Choose a smooth periodic Psi with d_phi Psi = -d_theta Phi on the equator. The total trace E_t = -grad_S Phi + n × grad_S Psi is then grazing compatible.
2. Recover E_r = -(sin theta/(2 cos theta)) E_theta from ideality. It is regular, because E_theta vanishes on the equator.
3. Extend into the gap componentwise by a radial factor f(r) with f(R_I) = 0 and f(R_M) = 1. This stays ideal at every radius, because the dipole field direction does not depend on r.

The result is an admissible dual field: E_t = 0 on R_I, the prescribed gradient part on R_M, and finite L2 and curl norms. Its energy, including the decaying exterior field, bounds the exact switch energy from above.

Verification (`experiments/gap/explicit_lift.py`; Phi = V0 F(theta) cos(phi), V0 = 1 kV):

- **Admissibility.** Ideality holds to 1e-16. The trace's gradient and rotational parts match grad Phi and n × grad Psi to finite-difference accuracy (1e-5). E_theta vanishes on the equator, and the field is single-valued at the poles.
- **Closed form.** For the review's example, F = cos(theta) sin(theta) and Psi = V0 sin(theta) sin(phi), the hand-derived gap energy agrees with quadrature to 6e-12.

Real-field switch energies in J/s²: upper bounds from the lift with an optimized radial profile, and from an optimized separable dual (degrees up to 24), against the stage A primal (tau cap basis, degree 64):

| Drive F(theta) | Primal | Separable dual | Lift |
|---|---|---|---|
| cos sin (incompatible) | 1.444e6 | 2.135e6 | 2.437e6 |
| cos (1+cos) sin (incompatible) | 1.828e6 | 2.528e6 | 2.932e6 |
| cos^2 (1+cos) sin (compatible) | 6.334e5 | 6.434e5 | 7.834e5 |

Every primal energy lies below every bound. The lift establishes an instantaneous admissible response, not a compatible steady state, for an individually incompatible gradient datum. B.5 sharpens both columns.

### B.5 Graded primal, jump-capable dual and the logarithmic law (dipole, m = 1, 2)

`experiments/gap/dipole_reference_hp.py`, `electric_dual.py` and `grazing_observer_bound.py`. Results are in `experiments/gap/results/dipole_reference_hp_2026-12-07.json`, `electric_dual_2026-12-07.json` and `grazing_observer_bound_2026-12-08.json`. The m = 1 drives are those of B.4. The m = 2 drives are the same polynomials in cos(theta) times sin^2(theta).

**Primal.** Same model and operators as stage A, with one change: the cap amplitudes. On each cap the current per unit tau is a polynomial of degree p on every interval of the geometric mesh 0 < 0.35^(K-1) < ... < 0.35 < 1, so the innermost interval carries the 1/tau family of B.3.

- *Nested, one rule.* Every coarser space is obtained by exact restriction from the finest (K = 12, p = 6). All spaces are therefore integrated by the same rule, and the energies rise exactly monotonically. Shells are split at every mesh crossing. The radial rule is broken at the same crossing cosines and further split so that rho^l varies by at most e^3 across a piece for l <= l_max.
- *Quadrature.* A finer rule changes U by 2e-7.
- *Harmonic truncation* (equivalent currents and poloidal energy to l_max). Checking it found one defect and one limit:
  - *Defect, fixed.* The inner radial integral of rho^l f over r' < r had been formed as the total minus a cumulative integral. That loses all precision for large l and made the energy matrix indefinite for l_max >= 120. At l_max = 80 it had changed the energies by at most 5e-7.
  - *Limit.* At K = 12 the incompatible energies move by up to 5e-4 between l_max = 80, 120, 160 and 200, and not monotonically. This is the conditioning limit below, not truncation.
  
  At K <= 10, U changes between l_max = 160 and 200 by at most 2e-6 (incompatible) and 1e-8 (compatible), and the grazing trace by at most 0.01 V. From l_max = 120 to 160 the largest change is 2e-5.
- *Conditioning.* The smallest Jacobi-scaled eigenvalue falls like tau_min^2, because thin bands next to the separatrix carry almost the half-sheet's field. These near-null directions are the separatrix structure itself: dropping them removes 3 % of the incompatible energy. At K = 11–12 their energies are not resolved to better than 5e-4 of U. Certified values therefore use K = 10, where roundoff probes give at most 3e-6.
- *V3 (m = 0).* cos^2 drive to 8e-10, sheet rate 923.02 A/s. Without the half-sheets the graded caps recover the sheet as a limit: 8e-5 at one level, 9e-10 at eight. Cap drive to 8e-10 once the outer interval has degree 28.

**Dual.** On a dipole every ideal field is

    E = A grad L + B grad phi,

because grad L and grad phi span the plane normal to B0. The form has no parallel nullspace. With x = cos theta, r = L(1-x^2), s = sin theta and A, B proportional to exp(i m phi):

    (curl E)_r     = (i m A - B_L) 2x/(r s^4) - B_x/r^2,
    (curl E)_theta = (i m A - B_L)/(r s^3),
    (curl E)_phi   = A_x/(r s).

This was checked against finite differences to 1e-9.

- *H(curl) conformity.* E is in H(curl) when A is continuous along field lines and B is continuous in the meridional plane. A may jump across any surface L = const, in particular across the separatrix. The jump of E is then normal to the separatrix, tangential E stays continuous, and curl E has no sheet. B must not jump, but it may kink.
- *Dual space.* Three families:
  - The separable family of B.4 (degrees up to 24, radial degree 16), which carries all boundary data.
  - Jump functions h grad L, with h zero on R_I and R_M. h is a Legendre polynomial in the label, on geometric meshes, independent on each cap and in the closed region, times a polynomial along the line. On the caps h ~ sin^4 at the pole. An earlier sin^3 factor gave the outermost cap functions a logarithmically divergent energy at the pole that the quadrature had hidden; at the quoted digits it changed no bound.
  - Bubbles b grad phi, with b zero on R_I, R_M and the separatrix: polynomials in tau^2 (caps) or kappa^2 = 1 - L/R_M (closed region) times a polynomial along the line. Being zero on the separatrix, they are continuous across it and let b kink there.
  
  None of these functions changes a trace, so every combination is admissible. The label form is used for verification only, as in Section 5.
- *Behaviour.* The bounds fall monotonically under every enrichment, and the electric L2 norm changes by less than 3 %, so the enrichment does not exploit near-null directions.
  - For the compatible drives the jump functions lower the m = 1 bound from 6.4337e5 to 6.3428e5, and the bubbles lower it further to 6.33955e5. Label refinement beyond two elements per region changes the bounds by less than 1e-6: the dual needs the jump and the kink, not grading towards the separatrix.
  - Quadrature needs 14 nodes per piece for the degree-24 separable family. At 10 nodes its energy was 7e-5 low, so the bounds of the previous revision of this appendix were up to 2e-4 low. With 14 or more nodes the bounds change by less than 1e-9.

**Certified brackets** (real-field J s^-2; primal at K = 10, p = 6, l_max = 160; best dual):

| m | Drive | Primal | Dual | (U_D - U_P)/U_P | Rate-norm bound |
|---|---|---|---|---|---|
| 1 | compatible, curved | 6.33453e5 | 6.33955e5 | 0.079 % | 2.8 % |
| 1 | incompatible, symmetric | 1.63046e6 | 2.13495e6 | 31 % | 56 % |
| 1 | incompatible, asymmetric | 2.01423e6 | 2.51872e6 | 25 % | 50 % |
| 2 | compatible, curved | 4.65963e5 | 4.66194e5 | 0.050 % | 2.2 % |
| 2 | incompatible, symmetric | 1.51779e6 | 1.84625e6 | 22 % | 47 % |
| 2 | incompatible, asymmetric | 1.82474e6 | 2.15320e6 | 18 % | 42 % |

The K = 12 primal energies are higher (6.33500e5 for m = 1, compatible) but conditioning-limited for the incompatible drives, so they are not used.

**Observed law** (extrapolation; not certified). With ell = log(1/tau_min), over K = 3–10, the primal energy and the total trace at the grazing circle follow

    U_P(ell) = U* - D/(ell + c0),    t0(ell) = C/(ell + c0),

with c0 = 10.55 and 10.39 (m = 1, energy and trace) and 8.75 and 8.62 (m = 2). The residuals are 1e-4 of U and 0.14 V. A power law fits six to seven times worse.

- *Extrapolated energies.* For the compatible drives the fits give U* within 1e-5 of the dual bound. For the incompatible drives they give U* 0.2 % above the bound for m = 1 (impossible, so the law overshoots at that level) and 0.03 % below it for m = 2.
- *Reach of these spaces.* Extrapolating the law, a guaranteed 1 % bracket for the incompatible drives would need ell + c0 >= 100 D/U*, i.e. ell ≈ 270–470 with these spaces. This is an extrapolation for this family of spaces, not a statement about every polynomial magnetic representation.

**One slow mode.** Energy deficits are quadratic in the drive and trace residuals linear, so a fixed relation must read D = kappa C^2.

- It holds with kappa = 0.2352 J s^-2 V^-2 (m = 1) and 0.2348 (m = 2) for every drive. It also holds for every mixture compatible + lambda × symmetric tested (lambda = -1, -0.1, 0, 0.1, 1), to five digits.
- For lambda = 0.0315, where C = 0, D falls to 3e-5 of the compatible drive's value, and U changes by 2e-9 between K = 3 and K = 10.
- So the logarithmic convergence lives in a single mode of the magnetic space, excited in proportion to C(f). Scaling the amplitude changes nothing, since D/C^2 is scale-free.
- An enrichment carrying this one mode would remove the law for all drives. Its shape is not known in closed form, and it is not needed for production (Section 5, level (b)).

**Trace near grazing** (t = d_theta Phi + d_phi Psi_M / sin theta at phi = 0, on 1 kV drives). The certified bounds are in B.6.

- *Pointwise observer.* At K = 10, t0 = -331.5 V (m = 1) and -278.9 V (m = 2) for the incompatible drives, and 10.45 V and 7.37 V for the compatible ones. The dual's trace vanishes there by construction.
- *Neighbourhoods |x| <= 0.05, 0.1, 0.3.* The primal residual is a nearly uniform offset, not a boundary layer: at K = 10 its rms difference from the dual's ideal trace is 319–331 V and 251–279 V (incompatible), and 10.1–10.5 V and 6.6–7.4 V (compatible).
- *Extrapolated.* Per-point extrapolation reduces the difference to 6.5–7.2 V and 3.3–5.1 V (incompatible) and 0.21–0.23 V and 0.10–0.14 V (compatible). At the grazing circle it gives -5.7 V and -0.3 V (incompatible) and +0.18 V and +0.01 V (compatible). These figures move by several volts when the data change slightly (l_max = 80 instead of 160 gave +3.1 V for m = 1), so they are indicative.

**Consequences.**

1. Prediction B.1 holds for the compatible drives within the certified intervals of B.6 and, by extrapolation, to a fraction of a volt. Level (a) holds for the zero-mean incompatible drives.
2. At the grazing circle the dual is the sharp reference. A magnetic energy that creeps up almost linearly in log(1/h) is not evidence of infinite energy; the dual bound decides.
3. In production, a magnetic discretization of these kinds resolves the instantaneous response to incompatible data poorly near grazing: tens of per cent in energy at practical separatrix resolution. For compatible data the deficit is about 1000 times smaller (D = 1.0e4 against 1.0e7 J s^-2, m = 1). This adds an accuracy reason to data rule 4 of `docs/source/upper_boundary.rst`.

### B.6 Mode-wise bound on the grazing observer (dipole)

For a fixed azimuthal order m, write the radial magnetic rate on R_M as q = sum_l q_l Y_lm, with orthonormal complex harmonics. The grazing observer is

    G q = d_phi (-Delta_S)^(-1) q |_(theta = pi/2) = i m R_M^2 sum_l q_l Y_lm(pi/2, phi) / (l (l+1)),

the rotational part of the total trace. The decaying continuation contributes ||r||^2_H,ext = (R_M^3/mu0) sum_l |q_l|^2/(l+1) to the squared all-space norm. Cauchy–Schwarz gives

    |G q| <= C_m ||r||_H,ext <= C_m ||r||_H,    C_m^2 = mu0 R_M m^2 sum_l |Y_lm(pi/2, phi)|^2 / (l^2 (l+1)).

This derivation is from the review of 8 December 2026 and was checked here.

- *The constant.* C_m is the norm of the Riesz representer g of G: zero below R_M and a decaying potential field above it. Only l - m even contributes, and |Y_lm(pi/2)|^2 tends to 1/pi^2, so the series converges like sum l^-3.
- *Values.* C_1 = 0.8764 and C_2 = 0.8415 V s J^-1/2, for complex amplitudes of exp(i m phi). C_m decreases slowly towards about 0.80 (C_8 = 0.7987); the addition-theorem bound grows like sqrt(m). Because C_m does not decay, the mode-wise bound does not sum to a bound for general three-dimensional fields, consistent with the earlier caution.
- *Normalization.* A complex amplitude carries twice the energy of its real field Re(v exp(i m phi)), and the real observer at phi = 0 is Re(G v). With real-field energies, as used throughout, the constant is C_real = sqrt(2) C_m: 1.2394 (m = 1) and 1.1901 (m = 2).

**Certified observer bounds.** Let r_h be the Galerkin primal, d an admissible dual and dU = U_D - U_P (real-field energies).

- *The review's bound:* |t* - t_h| <= C_real sqrt(2 dU), and the same for t* - t_d, because ||r - r_h|| and ||r - d|| are both at most ||d - r_h|| = sqrt(2 dU).
- *Sharpened.* With g_h the projection of g onto the primal space (one extra Galerkin solve, with the observer as the load):
  - |G(r - r_h)| <= delta_h ||r - r_h||, with delta_h = ||g - g_h||, by Galerkin orthogonality;
  - |G(r - d)| <= delta_h ||r - d||, because r - d is orthogonal to the closure of the primal space.
  
  The hypercircle identity ||r - r_h||^2 + ||r - d||^2 = 2 dU then gives (t* - t_h)^2 + (t* - t_d)^2 <= 2 delta^2 dU. This is an interval about the midpoint of half-width sqrt(delta^2 dU - (t_h - t_d)^2/4), and it requires the check |t_h - t_d| <= 2 delta sqrt(dU).
- *The sharpening is modest.* delta_h/C_real is 0.86 (m = 1) and 0.82 (m = 2) at K = 10, and it decreases only slowly with K. The representer's source is a sheet on R_M, and by the normal-trace theorem a field with vanishing gap energy cannot carry a nonzero normal trace there. So g keeps a finite distance from the closure of the magnetic space.

**Results** (K = 10, best dual, 1 kV drives; t* is the exact total trace at the grazing circle):

| m | Drive | t_h | t_d | Review's bound, t* in | Sharpened, t* in |
|---|---|---|---|---|---|
| 1 | compatible | 10.45 V | 0 | [-22.0, 32.5] V | [-17.9, 28.4] V |
| 2 | compatible | 7.37 V | 0 | [-14.0, 21.4] V | [-10.7, 18.1] V |
| 1 | incompatible | -331.5 V | 0 | [-1030, 699] V | [-900, 568] V |
| 2 | incompatible | -278.9 V | 0 | [-807, 528] V | [-683, 404] V |

The consistency check holds in every case. For the compatible drives the exact grazing residual is certified to within 2–3 % of the drive amplitude. Tighter certification needs a tighter energy bracket, because the bound scales with sqrt(dU). It does not establish compatibility while the gap is open, and it applies to one azimuthal order at a time.

### B.7 External magnetic jumps: shielding as an orthogonal projection (dipole)

`experiments/gap/external_jump.py`; results in `experiments/gap/results/external_jump_2026-12-08.json`. Formulation from the review of 8 December 2026, checked here.

**External field.** Inside R_M, MAGE's field is a potential field. Per harmonic, chi_ext = R_M e_l (r/R_M)^l Y_l and b_r(R_M) = -l e_l, with Y_l orthonormal and e_l in tesla. Its all-space continuation h is the field of a sheet on R_M: interior potential inside, decaying potential outside, with the same normal component. For every admissible v, integration by parts gives (v, h)_H = f^ext_v, including the factor (2l+1)/(l+1) of `docs/source/upper_boundary.rst`. So h is the field that F pairs with.

**Projection.** Linkage continuity, H dy = -F de, reads (v, db + h)_H = 0 for all v in A. Hence:

- the self-field jump is db = -P_A h;
- the total jump is w = (I - P_A) h, orthogonal to A;
- the shielding energy is U* = 1/2 ||P_A h||^2, and the jump from rest stores exactly this energy.

The model shields precisely the part of the external change that its admissible currents can represent.

**Dual.** The integrated electric impulse is ideal, has zero tangential trace on R_I and zero gradient part on R_M, keeps its rotational part free, and is H(curl)-conforming. Its total increment d (zero below R_I, decaying above R_M) is orthogonal to A. Then

    U_P = 1/2 ||P_Ah h||^2 <= U* <= U_D = min 1/2 ||h - d||^2,    2 (U_D - U_P) = ||d - w_h||^2,  w_h = h - P_Ah h.

- The objective is the shifted one: minimizing 1/2 ||d||^2 with homogeneous data gives d = 0 and the useless bound 1/2 ||h||^2.
- (h, d)_H involves only d's normal trace on R_M, so the switch dual's families carry over with homogeneous data and a linear term.
- The grazing condition for the total jump is G(w) = 0, built into the dual.

**Checks** (fields of 10 nT; energies in joules; observer in volt-seconds):

- *Axisymmetric reference.* For m = 0, field-aligned currents carry only toroidal field, so only the ionospheric sheet shields, and U* = (R_I/R_M)^(2l+1) (1/2)||h||^2 exactly: shielded fractions 0.3136, 0.1448, 0.0668 and 0.0142 for l = 1, 2, 3, 5. The production normalization of F, the equivalent-current self-energy and their poloidal trace reproduce it to 1e-15.
- *Frozen flux (linkage continuity).* The total normal jump on R_I vanishes to 3e-11 of the external one, degree by degree, so the total field below R_I vanishes too.
- *Orthogonality of the dual.* By volume quadrature, the pairing of d with the analytic equivalent-current fields vanishes to 1e-9 relative. The pairing (h, d) matches its surface formula to 2e-10. Dual Pythagoras, 1/2||h||^2 = 1/2||h - d||^2 + 1/2||d||^2, holds to 2e-12.
- *Invariance.* Rotating a harmonic from the sin(m phi) to the cos(m phi) form, or scaling its amplitude, changes the energies by at most 2e-11 beyond the scale.
- *Negative controls.*
  - Doubled shielding gives 3.2–4.0 times U_D, violating the bracket.
  - An interior-only pairing (without (2l+1)/(l+1)) gives 0.25–0.36 of U_D, a gap that cannot close.
  - The unshifted objective returns 1/2 ||h||^2.
  
  The bracket therefore detects both errors.
- *Ladders.* The primal energies rise monotonically under nested refinement.

**Certified shielded fractions** U/(1/2 ||h||^2) (primal K = 10, l_max = 160; best dual of B.5 with homogeneous data):

| m | Field | Lower | Upper | Bracket | Grazing observer t* certified in |
|---|---|---|---|---|---|
| 1 | l = 1 | 0.7471 | 0.9231 | 24 % | [-1.22e5, 7.68e4] V s |
| 1 | l = 2 | 0.15000 | 0.15000 | 6e-9 | [-10.5, 10.5] V s |
| 1 | l = 3 | 0.1192 | 0.1415 | 19 % | [-5.1e4, 8.1e4] V s |
| 1 | l = 1, 3 with G(h) = 0 | 0.0890 | 0.0908 | 2.1 % | [-3.3e4, 5.2e4] V s |
| 1 | l = 1, 2, 3 | 0.550 | 0.685 | 25 % | [-1.46e5, 9.2e4] V s |
| 2 | l = 2 | 0.688 | 0.842 | 22 % | [-1.59e5, 9.4e4] V s |
| 2 | l = 3 | 0.09528 | 0.09528 | 8e-7 | [-113, 113] V s |
| 2 | l = 4 | 0.127 | 0.157 | 24 % | [-6.1e4, 1.03e5] V s |
| 2 | l = 2, 4 with G(h) = 0 | 0.0622 | 0.0633 | 1.7 % | [-2.3e4, 3.9e4] V s |
| 2 | l = 2, 3, 4 | 0.585 | 0.723 | 24 % | [-1.90e5, 1.12e5] V s |

For scale, the external field's own observer is 2e5–3e5 V s for l = m. The field-aligned currents more than double the ionospheric sheet's shielding for l = m: the m = 1, l = 1 fraction is at least 0.747, against 0.314 for the sheet alone.

**The slow mode is the switches' mode.**

- Harmonics with l - m odd have G(h) = 0 by symmetry. They never excite the mode: their energies are converged at the first mesh level, and their brackets are 1e-6 or better.
- Every other field follows the observed law of B.5 with c0 = 10.55 and 10.39 (m = 1) and 8.75 and 8.62 (m = 2), and with D/C^2 = 0.23516 (m = 1) and 0.23477 (m = 2) J s^-2 V^-2. These equal the switch values to five or six digits.
- The slow convergence is therefore one mode of the magnetic space per azimuthal order, whatever the forcing. A single enrichment function per order would remove it for switches and jumps alike. It is not pursued now.
- G(h) = 0 by cancellation (the mixtures above) reduces the mode's amplitude only 2.4–4 times. The bulk shielding response still loads the observer at finite resolution, so those brackets stay at 1.7–2.1 %.

**Scope.** The instantaneous jump is the perfect-conductor limit of the linkage update. It is applied at every held-input sample (`docs/source/upper_boundary.rst`, "Time handling"). It verifies F, H and the shielding jump. It does not assert that arbitrarily rapid magnetospheric forcing is physical: below the Alfvén transit time the inertia-free gap fails (validity diagnostics).

### B.8 Trajectories on the dipole reference (V6)

`experiments/gap/trajectory.py`; results in `experiments/gap/results/trajectory_2026-12-08.json`. One azimuthal order (m = 1), K = 6, p = 6, l_max = 80, with complex amplitudes.

**Operators of the finite system** d/dt(H y + F e) = s - D y:

- *H and F:* as in B.5 and B.7.
- *Ionosphere.* D_ion,ij = int_{R_I} conj(K_i) . R K_j dS. Here K_i is the sheet current of each state function: the curl-free closure grad_S chi with -Delta_S chi = j_r(R_I) for a field-aligned function (the same inverse Laplacian as the toroidal energy), or the divergence-free sheet of an equivalent current. R is PynaMIT's resistance, eta_P (I - b b^T) + eta_H (. x b) (`ionospheric_closure.perpendicular_resistance_tensor`), with Sigma_P = 5 S and Sigma_H = 8 S. Its Pedersen part is Hermitian positive definite and its Hall part anti-Hermitian.
- *Alfven load.* D_A = J^H a_A^-1 J. a_A is the tensor load on R_M in the footprint basis (tau polynomials per branch, glued, rim condition), with v_A = 1000 km/s. J pairs the upper currents (caps and half-sheets) with it.
- *Drives:* the characteristic drive (1 kV pattern, held part plus a 60 s oscillation); potential (300 V) and rotational winds on R_I; a smooth external field (80 s) in degrees 1 and 2 of 10 nT; three external jumps at 10, 25 and 40 s; and a nonzero initial state.
- *Spectrum:* time constants from 0.84 s to 377 s, with oscillatory parts from Hall.

**Integration.**

- *Exact:* z = L^H y with H = L L^H (Jacobi-scaled Cholesky), matrix exponential for the homogeneous part, and closed-form responses to the exponential input terms. Jumps are applied explicitly.
- *Generic:* the 3-stage Radau IIA method (order 5, L-stable). The linkage form integrates L^-1 p with p = H y + F e and needs no derivative of e. The direct form integrates H y' = s - D y - F e' with explicit jumps H dy = -F de.

**Results** (all on the same trajectory):

| Check | Result |
|---|---|
| Energy identity dU/dt = Re(y^H s) - y^H D_sym y - Re(y^H F e') on each smooth interval, with and without Hall | 4.3e-13 |
| Jump identity Delta U = -Re((1/2)(y+ + y-)^H F Delta e), three jumps | 8e-16 |
| Linkage p continuous at every jump | 1e-16 |
| Work of the Hall term, relative to dissipation | 9e-12 |
| Radau, h = 2.5, 1.25, 0.625, 0.3125 s, against the exact solution | 4.3e-8, 1.4e-9, 4.6e-11, 3e-12 (order 5) |
| Linkage form against direct form with explicit jumps (continuous inputs) | 8e-13 at h = 0.3125 s |
| The same with held inputs (0.5 s samples) | 3e-13 |
| Held against continuous inputs, dt = 4 ... 0.25 s | 0.117, 0.059, 0.029, 0.014, 0.0071 (first order) |

**Explicit inverses, not coordinates** (corrected 8 December, B.9). Integrating y (or p) in the raw basis with H^-1 and the Radau stage inverse formed explicitly stalls at 4.9e-4 (direct) and 2.5e-3 (linkage) for every step size. The diagonal of H spans 14 orders of magnitude, and the Jacobi-scaled condition number is 3e8, because thin bands next to the separatrix nearly duplicate the half-sheet. In energy-orthonormal coordinates z = L^H y the same equations converge to 3e-12. The stall comes from the explicit inverses: in mass-matrix form (linear solves only) the raw coordinates are as accurate as z at production resolution, so orthonormalization is not a production requirement.

**Space against time.** The same exact trajectory was computed on nested spaces K = 4, 6, 8 (restrictions of one assembly):

- *General forcing* (degrees 1 and 2, winds): the energies differ from K = 8 by 2.5–13 % at K = 6 and 6–33 % at K = 4 at the observation times. The differences persist through the run.
- *Observer-free forcing:* a characteristic pattern even in cos(theta) and the external degree 2 only, neither of which loads the grazing observer. The levels agree to 1e-13 throughout.

The error of an accurately integrated trajectory is therefore the slow grazing mode of B.5 and B.7, carried by every forcing component that loads the observer. Time integration contributes 1e-12 and the held-input approximation a separately controllable first-order term. This is why resolving the slow mode is now a production milestone (review, sixth round).

### B.9 What transfers to production (dipole, m = 1, 2)

`experiments/gap/production_checks.py`; results in `experiments/gap/results/production_checks_2026-12-08.json`. Finest level K = 10 (p = 6, l_max = 80); K = 1 is one polynomial interval per cap, the production-like case.

**Conditioning.** Jacobi-scaled condition number of H (m = 1; m = 2 is slightly lower):

| K | 1 | 2 | 4 | 6 | 8 | 10 |
|---|---|---|---|---|---|---|
| condition number | 3.7e3 | 3.4e4 | 3.3e6 | 3.0e8 | 2.5e10 | 2.0e12 |

The raw condition number is dominated by basis scaling and is meaningless; diagonal scaling removes it.

**Time integration** (m = 1, V6 forcing, error at 60 s against the exact solution, Radau IIA with h = 0.3125 s):

| Form | K = 1 | K = 2 | K = 8 |
|---|---|---|---|
| Energy-orthonormal coordinates | 2.1e-12 | 1.9e-12 | 6.5e-12 |
| Raw coordinates, mass-matrix form (linear solves only) | 4.8e-11 | 1.3e-10 | 4.4e-5 |
| Raw coordinates, explicit inverses (V6 variant) | 8.5e-12 | 2.4e-10 | 1.0 |

Backward Euler in mass-matrix form is first order (1e-2 at h = 0.25 s).

**Input sampling** (K = 2, smooth forcing, exact propagation): holding the samples gives 0.116, 0.057, 0.028, 0.014 at sample intervals of 4, 2, 1, 0.5 s; linear interpolation between samples gives 5.0e-3, 1.3e-3, 3.1e-4, 7.8e-5 (second order).

**Spatial error at production resolution** (energy norm, K = 1 against K = 10): compatible switch 2.3–2.7 %; observer-loading winds 2.4–7.4 %; external harmonics with l - m even 41–50 %; incompatible switches 43–53 %. Forcing that does not load the observer: below 5e-6.

**Gram test.** Thirteen independent forcings per order (three switches, potential and rotational winds of degrees m+1..m+3, external harmonics of degrees m..m+3). The Gram matrix of the H-normalized increments r_R - r_K (R = 10) is rank one to 6e-11 at K = 1 and 5e-13 at K = 4. Its dominant direction is z = (I - P_K) g_R to 1e-5, g_R the Galerkin representer of the grazing observer, and every observer-loading increment lies along z to 1e-5. Primal increments are used rather than primal–dual residuals, which would include the dual's own error.

**Enrichment.** V_K + span{g_G}, with g_G the representer on level G (one adjoint solve; a combination of level-G functions, hence conforming in the energy space and in the dissipation-form domain; it uses no forcing), reproduces the level-G response for every forcing to 2e-5, for K = 1, 2, 4 and G = 6, 8. It cannot be more accurate than level G.

**Trajectories.** One decay mode of D_sym v = lambda H v slows with every level: 0.0048 (K = 1, 2, not yet present), 0.0035, 0.0025, 0.0019, 0.0016 s^-1 at K = 4, 6, 8, 10 (m = 1; m = 2 alike), about 0.018/(log(1/tau_min) + 2.1). It lives next to the separatrix. Energy against level 10:

| Space (functions) | 5 s | 12 s | 30 s | 59 s |
|---|---|---|---|---|
| K = 1 (102) | 0.23 | 0.23 | 0.12 | 0.53 |
| K = 8 (200) | 0.033 | 0.032 | 0.019 | 0.086 |
| K = 1 + g_8 (103) | 0.037 | 0.028 | 0.015 | 0.56 |
| K = 1 + g_8 + slow mode of level 8 (104) | 0.033 | 0.032 | 0.019 | 0.086 |

The two-function enrichment matches level 8 also in the ionospheric sheet current, in every latitude band.

**Observables.** In the level-10 trajectory 7–43 % of the squared ionospheric sheet current lies within 3 degrees of the separatrix footprint. At K = 1 the sheet current differs from level 10 by 9–47 % away from that band up to 30 s (81–88 % at 59 s), and by 61–99 % inside it. K = 8 still differs by 29–52 % inside the band.

**Conclusions.**

- The near-separatrix conditioning is a property of the strongly graded reference. At production resolution use linear solves in mass-matrix form, with no orthonormalization and no explicit inverses.
- Interpolate sampled inputs linearly (first-order hold); keep jumps only where the data jump.
- The slow mode is a property of the model's continuum solution: a current layer at the separatrix whose energy and decay time grow slowly as it is resolved. It transfers to any polynomial production space for observer-loading forcing with m ≥ 1 (the observer is proportional to m).
- On a dipole it occupies two directions per azimuthal order (one static, one dynamic), which a fine offline level can supply. That only transfers the offline level's accuracy, and the levels converge logarithmically; on IGRF the number of directions would grow with the azimuthal resolution along the grazing curve. Not adopted.
- Whether the layer is physical is answered in B.10: it is not, and its consequences are limited except for inductive responses to m ≥ 1 external field changes.

### B.10 The separatrix layer: mechanism, physical status, consequences (dipole, m = 1, 2)

`experiments/gap/separatrix_layer.py`; results in `experiments/gap/results/separatrix_layer_2026-12-08.json`. Finest level K = 10; K = 1 is production-like.

**Mechanism.** The layer answers the grazing observer: the electric field along B0 on the curve where field lines touch R_M, which ideality requires to vanish. While the gap responds, the exterior is frozen (prescribed potential, frozen load response, prescribed external field), so the gap alone must cancel that field, with currents on the lines that approach the curve. The field is a point value of the surface Faraday potential on R_M (logarithmic kernel), and the gap's currents approach the field that measures it only logarithmically (B.5, B.6, B.9).

| Test | Result |
|---|---|
| Short connector: northern and southern segments of lines crossing R_M within tau_c of grazing tied into one circuit, tau_c = 0.043, 0.12, 0.35 | convergence, rank-one structure and decay rates unchanged (errors to two digits, rates to four); trajectories change by at most 0.3 % away from the separatrix band for tau_c ≤ 0.12, 3.4 % for 0.35 |
| m = 0 | no observer, no slow mode |
| Steady states D y = s (no inductance), compatible characteristic and winds | converged everywhere, including the separatrix band: at most 1.5 % at K = 1, below 1e-4 at K = 4 |
| Slowest decay rate, K = 4, 6, 8, 10 | 0.0035, 0.0025, 0.0019, 0.0016 s^-1, about 0.018/(log(1/tau_min) + 2.1) |

So the layer is caused neither by the change of connectivity nor by the gap equations as such. It is caused by the frozen exterior at a surface that touches the field. Any closed coupling surface has such a tangency curve, because the zero net flux makes B0·n change sign.

**Physical status.** The interface problem has three mathematical singularities at the separatrix: the sheet (finite), the field-aligned current proportional to 1/tau at the footprint (integrable), and, for m ≥ 1, the logarithmic layer, whose decay mode loses its damping in the continuum limit. In a complete MHD description nothing marks the field line that touches an arbitrary coupling sphere. The exterior loops there have vanishing Alfvén transit time, and their plasma takes part in the cancellation. The layer moves with R_M (footprints at 27.6, 34.4 and 44.4 degrees for 1.3, 1.5 and 2.0 R_E). It is not a physical current structure, and its continuum limit is not a target.

**Consequences away from the separatrix footprint** (K = 1 against K = 10; band RMS relative to the global RMS of the reference; periodic responses at 10 s to 6 h, and transients). These are differences between two resolutions of the same boundary model, not bounds on its physical modelling error; B.12 compares with an extended domain, and B.13 relates them to the inductive part of the response.

| Driver | Ground b_r(R_I) | Ionospheric E |
|---|---|---|
| Steady states | ≤ 1.5 % | ≤ 1.5 % |
| MAGE field-aligned current (compatible characteristic) | ≤ 3 % | ≤ 2 % |
| Winds | ≤ 7 % | ≤ 10 % |
| m = 0 | unaffected | unaffected |
| External field, m ≥ 1, l - m even, isolated, 10 s to 1 h | 64–175 % | 14–74 % |
| The same with the balancing exterior potential, 10 s to 10 min | 13–31 % | 6–21 % |
| The same, 1 h and longer | ≤ 2 % | ≤ 2 % |

The balancing potential cancels the external field's rotational electric field along B0 at the tangency. It reduces the loading of the layer two- to threefold (energy-norm difference at K = 1 from 46 to 24 % for m = 1, from 48 to 17 % for m = 2). It is an example of an accompanying exterior potential, not the one an ideal exterior carries: that one also balances the field of the currents below R_M (B.11, corrected 8 December). Within 5 degrees of the footprint 31–61 % of the squared response lies in the interface structure.

**Position of R_M** (m = 1, winds and a uniform external field). The layer's share of the shielding response grows with R_M (K = 1 against K = 10: 39, 46, 53 % for 1.3, 1.5, 2.0 R_E), and its decay rate at K = 10 falls (0.0019, 0.0016, 0.0011 s^-1). At the finest level, moving R_M from 1.5 to 1.3 or 2.0 R_E changes the far-field ground field of PynaMIT's currents by 5–16 % and the ionospheric electric field by 11–38 %.

**Decision.**

- Keep the formulation; no additional physics or machinery.
- In production, do not grade towards the separatrix: one polynomial interval in tau per cap.
- Apply MAGE data rule 4 (`docs/source/upper_boundary.rst`) to the background part of g_M only. Pass transient exterior data unchanged and jointly with the magnetic data (B.11; the extension of rule 4 to the total exterior field, proposed here on 8 December, is withdrawn).
- Document the limitation. Responses within about 5 degrees of the separatrix footprint are interface-dominated. Away from it, steady, current-driven, wind-driven and m = 0 responses are robust. Inductive responses to m ≥ 1 external field changes are resolution-sensitive (B.13) and depend strongly on the exterior potential data (B.12). The stated resolution (one interval per cap) is part of the approximation.
- A real fix would let the exterior respond at the tangency within the gap's step (tighter two-way coupling); that is outside the present scope.

### B.11 MAGE data and the two-channel boundary (consistency)

The boundary imports two parts of the exterior state on R_M: the external field e (Gauss split of the exterior perturbation field) and the characteristic g_M, built from Phi, the surface-gradient part of the exterior E_t, and j_M. It does not import the rotational part of E_t; it computes it from Faraday's law, from e and from its own currents. Write the exterior's ideality on the tangency curve, where B0 is tangential to R_M, as

    t·grad_S Phi + t·E_rot,ext + t·E_rot,int = 0,

where E_rot,int is the exterior model's view of the rotational field of the currents below R_M.

- *Steady states.* Both rotational parts vanish, so t·grad_S Phi = 0: an ideal steady exterior gives compatible g_M. Data rule 4 (compatibility of the background, within the resolution band) is consistent with this. It corrects only the mismatch between MAGE's field and IGRF.
- *Continuous forcing.* The reduced model takes the first two terms from the data and computes the third itself. If the exterior's view of the internal field equals the reduced model's, as in exact two-way coupling, the reduced total trace vanishes without any correction. A correction that cancels only the first two terms, as proposed in B.10 on 8 December, presumes that the third vanishes. It is withdrawn.
- *Jumps.* A bounded potential carries no impulse, while the rotational field of a jump does. In the ideal limit the exterior potential has an impulse: with frozen flux on R_I and no impulse in the ionospheric field, Psi = int Phi dt = -int b·Delta A ds along each line from its footprint to R_M. An exterior model sampled at finite cadence carries this as a large potential during the ramp. It must enter with its full time integral (interval averages, not point samples).
- *Consistency.* Let the exterior be the same ideal, inertia-free model continued above R_M (B.12). In the Mie gauge, A = T r + curl(P r), so the tangential A is rotational on spheres and pairs to zero with the curl-free sheets K_M and K_I. The linkage form (v, w)_H = int j_v·A_w then gives: the extended solution, restricted below R_M, satisfies the reduced weak equation with the data (e, Psi) taken from it. The two-channel boundary is therefore internally consistent; its accuracy rests on the exterior data. Derivation sketch, checked numerically in B.12.

### B.12 Extended-domain reference with jointly constructed data (dipole, m = 1, external jump)

`experiments/gap/extended_reference.py`, with `primal_fields.py`; results in `experiments/gap/results/extended_reference_2026-12-08.json`.

- *Extended model.* The frozen model with its upper boundary at R_M2 = 2.5 R_E (separatrix footprint 50.3 degrees), driven by a jump of a uniform external field (l = m = 1, sources beyond R_M2). It is regularized at its own separatrix (no sheet, cap amplitude zero there). Between R_X = 1.5 R_E and R_M2 its exterior is ideal and inertia-free, and nothing marks the lines that touch R_X.
- *Reduced model.* The frozen model with its boundary at R_X (footprint 34.5 degrees), driven by data constructed from the extended solution: e at R_X (far field plus the extended currents above R_X, Gauss split), and Psi on R_X from the line integrals of B.11. On lines closed below R_X, the same integrals vanish to 5e-4; the fitted Psi matches its northern and southern values at the grazing circle to 5e-4.
- *Comparison.* Ionospheric electric field and field-aligned current on a common grid, in bands at least 3 degrees from both footprints, band RMS relative to the reference.

| Data for the reduced model | K | E below 31.5° | E 37.5–47.3° | E above 53.3° |
|---|---|---|---|---|
| Jointly constructed (e, Psi) | 1 | 0.2 % | 2.2 % | 0.1 % |
| Jointly constructed (e, Psi) | 4 | 0.8 % | 3.1 % | 1.8 % |
| Magnetic only (e, Psi = 0) | 1–10 | 22–31 % | 119–122 % | 105–124 % |
| Far field only (isolated harmonic) | 1–10 | 2–24 % | 143–172 % | 23–62 % |
| Joint, rule 4 applied to Psi | 1–4 | 9–14 % | 29–38 % | 18–30 % |
| Joint, rule 4 plus a localized potential cancelling the discrete grazing trace | 1–4 | 5 % | 13–16 % | 9–11 % |

- *Consistency confirmed* on lines that are closed in both models and on lines that reach R_M2: with jointly constructed data the coarse levels agree with the extended domain to 0.1–2 %.
- *The exterior potential impulse is essential.* Without it, errors are 20–120 %, larger than any resolution effect. Correcting it towards compatibility (rule 4) degrades the agreement by more than an order of magnitude.
- *Limits of the reference.* Between the footprints the extended model's own closed band ends at its own separatrix. Its global polynomial basis there is not converged: with 6 closed-band functions instead of 16 (and 8 instead of 6 cap levels) the middle column reads 7.5–10 %, and the field-aligned current below 31.5° changes from 0.3 % to 12 % while the reduced model is unchanged to three digits between 6 and 16 functions. Field-aligned currents are therefore not used as evidence (above 53.3° they agree to 5.5 % in both configurations).
- *The finest levels fail with these data* (K = 10: 280–720 % in E). They resolve the tangency, where the constructed Psi is accurate only to about 5e-4, and the localized correction fails there in the same way. The finest levels need exterior potentials that are exact at the tangency; real data never are. This is not a reason to call the coarse level correct, but it is one more reason not to target the continuum limit.
- *Not covered:* finite ramps in the time domain with jointly evolving data, and m = 2. The jump is the high-frequency limit and the steady state the low-frequency one (B.10, B.13).

### B.13 Resolution sensitivity against the total and the inductive response (dipole, m = 1, 2)

`separatrix_layer.inductive_share`; periodic responses as in B.10. The inductive part is the response minus its quasi-static limit for the same forcing amplitude: the steady state for the characteristic and winds, the external field alone for external drivers (E has no quasi-static part there). Band RMS of the K = 1 (K = 8) difference from K = 10, away from the footprint, relative to the global RMS of the reference's total or inductive part; m = 1 and 2 alike.

| Driver | Periods | Ground b_r: inductive/total | Ground b_r: difference/inductive | E: difference/total |
|---|---|---|---|---|
| Compatible characteristic, potential wind | 10–30 s | 3–50 | ≤ 0.5 % | ≤ 2 % |
| | 2–10 min | 0.2–1.4 | 16–23 % (2–3 %) | ≤ 10 % (≤ 1 %) |
| | 1 h | 0.04–0.07 | 68–82 % (16–19 %) | ≤ 2 % |
| External field alone | 10–30 s | 5–10 | 13–14 % (1 %) | 50–68 % (7–9 %) |
| | 2–10 min | 1.9–3.1 | 84–92 % (12 %) | 71–74 % (11 %) |
| | 1 h | 0.6–0.7 | 110–119 % (26–27 %) | 14–16 % (3–4 %) |
| External field with the balancing potential (B.10) | 10–30 s | 1.7–6 | 8–10 % (1 %) | 10–18 % (1–2 %) |
| | 2–10 min | 0.5–1.2 | 22–29 % (3–4 %) | 19–21 % (3 %) |
| | 1 h | 0.1 | 17–21 % (4–5 %) | 1–2 % |

- All resolution sensitivity is in the inductive part; steady parts converge (B.10).
- For external drivers E is entirely inductive, so its sensitivity is that of the inductive correction.
- The ground field's inductive part is resolved at 10–30 s. At an hour it is small (4–7 % of the total for the compatible drivers, 10–11 % with the balancing potential), and K = 1 misses 68–82 % of it (17–21 %); the effect on the total is at most 6 % (2 %).
- At the instant of a jump the ground field is unchanged at every level (frozen flux, B.7). The sensitivity enters as the induced currents decay.
- Isolated external fields make the inductive part resolution-dominated at 2 min to 1 h. B.12 shows such data are physically wrong by more than that: the dominant uncertainty for rapid disturbances is the exterior data, not the resolution.

### B.14 Direct checks: field-aligned orthogonality and loop voltages (dipole, m = 1, 2)

`experiments/gap/direct_checks.py`, with the point evaluation of basis fields and vector potentials in `primal_fields.py`; results in `experiments/gap/results/direct_checks_2026-12-08.json`.

- *Point fields.* Fields and vector potentials of every basis current at arbitrary points, independent of the assembly. Volume-quadrature energies reproduce the assembled H to 6.5e-11 (K = 4, l_max = 40) and 2.5e-8 (K = 6 and 8, l_max = 80); 7.8e-8 for m = 2.
- *Orthogonality of the jump dual to the field-aligned basis fields* (B.7), pointwise by volume quadrature, relative to the Cauchy–Schwarz bound: at most 3.1e-7 and 5.4e-8 (m = 1, external degrees 1 and 2), 2.8e-6 and 7.1e-7 (m = 2, degrees 2 and 3); medians over the field-aligned functions 4e-10 to 6e-8. Passed.
- *V5 line and loop voltages.* Integrals of b·Delta A along dipole lines: for a switch, they vanish on closed lines and equal the switch potential at the crossing on upper lines; for a jump, the integrals of the total Delta A vanish everywhere. Relative to the switch amplitude, or to the largest external-field integral for jumps, m = 1 and 2 alike:

| Level | Switch, closed | Switch, upper | Jump, closed | Jump, upper |
|---|---|---|---|---|
| K = 1 | ≤ 7e-8 | ≤ 4.7e-4 | ≤ 1.3e-6 | ≤ 1.4e-2 |
| K = 4 | ≤ 1.5e-7 | ≤ 1.1e-5 | ≤ 3.1e-6 | ≤ 3e-4 |
| K = 8 | ≤ 5.1e-6 | ≤ 2.6e-6 | ≤ 1.5e-4 | ≤ 7.4e-5 |

  Upper-line residuals fall with refinement. The growth of closed-line residuals with K is roundoff from cancelling large coefficients; it does not change with the line quadrature (40, 80, 160 nodes). Passed. At production resolution, the jump response violates ideality along upper lines by up to 1.4 % near the tangency.
