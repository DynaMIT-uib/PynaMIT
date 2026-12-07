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

This is an ordinary IVP with the same dimension as y. It needs no differentiation of e, DAE solver, or additional dynamic state. At a jump of e, p is continuous, so H Delta y = -F Delta e. Do not separately apply another shielding jump. Split integration at input discontinuities. On a held-input interval use a Krylov exponential action for the affine constant-coefficient IVP; backward Euler is a simple energy-stable reference. Equivalently, integrate H y' = s - D y on each held interval with the existing exponential propagator and apply Delta y = -solve(H, F Delta e) at input jumps; the states are identical. Reconstruct the physical fields as needed. Steady state, when it exists, solves D y = s. Do not assume D invertible.

**Representation (hybrid).** Different quantities need not share a basis or coordinates, and no general three-dimensional field-line coordinate system is introduced.

- Magnetic fields, H and F: the existing spherical-harmonic operators.
- FAC amplitudes: functions on the ionospheric footprints (closed band, northern and southern caps, separatrix sheets), mapped along field lines by the existing tracing. This field-line parametrization is unavoidable, because alpha is constant along each segment.
- Upper load: Section 4.
- Electric dual (verification only): Section 5.

For fixed geometry, precompute H, F, the current-trace operators and boundary pairing matrices. Factor H if affordable; otherwise use a controlled linear solve. Update material coefficients when needed. The unforced energy U = y^T H y/2 obeys

    U' = -y^T (D_P + D_A) y <= 0.

For continuous forcing add y^T s - y^T F e'. Across an external-field jump use Delta U = -(y_plus+y_minus)^T F Delta e/2. These are self-field energy identities, not the actual exterior MHD energy.

## 4. Upper load without a grazing cutoff

Keep the existing inclination-dependent tensor. With c = bhat·n and a = bhat - c n, the load is the variational inverse of

    a_A(phi,psi) = integral_S Sigma_A [ |c| grad_S phi·grad_S psi
                        + (a·grad_S phi)(a·grad_S psi)/|c| ] dS,

on connected, mean-free finite-energy potentials. Solve a_A(phi,psi) = <j_M,psi>; R_A j_M = phi. Use compatible driving g_M in the same energy space (Section 5, admissibility level b). Document any projection of incompatible external data.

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

*Status (dipole reference, m = 1; `experiments/gap/dipole_reference_hp.py`, `experiments/gap/electric_dual.py`, `experiments/gap/explicit_lift.py`; Appendix B.5):*

- **Level (a) holds for smooth zero-mean incompatible m = 1 drives on a dipole.** The explicit lift (Appendix B.4) and the sharper dual of B.5 bound the exact switch energy above, whatever the magnetic discretization.
- **Compatible curved drive: bracketed to 0.12 %,** so the guaranteed rate-norm error is at most 3.4 %.
- **Incompatible drives: the dual is sharp, the magnetic primal is slow.** The guaranteed brackets are 22–27 %. The primal energy approaches the dual bound only like 1/(log(1/tau_min) + c0), with c0 ≈ 10.5.
- **The prediction holds in the limit.** Extrapolated, the primal's total trace vanishes at the grazing circle and matches the dual's ideal trace over finite neighbourhoods of it. At any finite resolution a nearly uniform offset remains, decaying at the same logarithmic rate.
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

### B.5 Graded primal, jump-capable dual and the logarithmic law (dipole, m = 1)

`experiments/gap/dipole_reference_hp.py` and `experiments/gap/electric_dual.py`; results in `experiments/gap/results/dipole_reference_hp_2026-12-07.json` and `electric_dual_2026-12-07.json`. Same drives and units as B.4.

**Primal.** Same model and operators as stage A, with one change: the cap amplitudes. On each cap the current per unit tau is a polynomial of degree p on every interval of the geometric mesh 0 < 0.35^(K-1) < ... < 0.35 < 1, so the innermost interval carries the 1/tau family of B.3.

- *Nested, one rule.* Every coarser space is obtained by exact restriction from the finest (K = 12, p = 6). All spaces are therefore integrated by the same rule, and the energies rise exactly monotonically. Shells are split at every mesh crossing, and the radial rule is broken at the same crossing cosines. A finer rule changes U by 3e-7.
- *Conditioning.* The smallest Jacobi-scaled eigenvalue falls like tau_min^2, because thin bands next to the separatrix carry almost the half-sheet's field. A roundoff probe (relative perturbation 1e-15 of the scaled matrix) changes U by at most 2e-6 up to K = 10 and by 1.5e-4 at K = 12. Both are below the increments per level, which are at least 1 %.
- *V3 (m = 0).* cos^2 drive to 8e-10, sheet rate 923.02 A/s. Without the half-sheets the graded caps recover the sheet as a limit: 8e-5 at one level, 9e-10 at eight. Cap drive to 8e-10 once the outer interval has degree 28.

**Dual.** On a dipole every ideal field is

    E = A grad L + B grad phi,

because grad L and grad phi span the plane normal to B0. The form has no parallel nullspace. With x = cos theta, r = L(1-x^2), s = sin theta and A, B proportional to exp(i m phi):

    (curl E)_r     = (i m A - B_L) 2x/(r s^4) - B_x/r^2,
    (curl E)_theta = (i m A - B_L)/(r s^3),
    (curl E)_phi   = A_x/(r s).

This was checked against finite differences to 1e-9.

- *H(curl) conformity.* E is in H(curl) when A is continuous along field lines and B is continuous in the meridional plane. A may jump across any surface L = const, in particular across the separatrix. The jump of E is then normal to the separatrix, tangential E stays continuous, and curl E has no sheet. B must not jump.
- *Dual space.* The separable family of B.4 (degrees up to 24), which carries all boundary data, plus jump functions h grad L. Here h vanishes on R_I and R_M. It is a Legendre polynomial in the label on geometric meshes, independent on each cap and in the closed region, times a polynomial along the line. These functions change no trace, so every combination is admissible. The label form is used for verification only, as in Section 5.
- *Behaviour.* The bounds fall monotonically under every enrichment. The electric L2 norm changes by less than 3 % across all spaces (3.49e6, 4.02e6 and 2.50e6 V m^(1/2) for the three drives at the largest), so the enrichment is genuine and does not exploit near-null directions. The jump functions lower the compatible bound from 6.431e5 to 6.343e5. Refining the label mesh beyond two elements per region changes the bounds by less than 1e-6: the dual needs the jump, not grading towards the separatrix. A finer rule changes the bounds by 2e-6.

**Brackets** (J s^-2; primal K = 12, p = 6; dual at degree 24 with jumps):

| Drive F(theta) | Primal | Dual | (U_D - U_P)/U_P | Rate-norm bound sqrt((U_D - U_P)/U_P) |
|---|---|---|---|---|
| cos^2 (1+cos) sin (compatible) | 6.3350e5 | 6.3425e5 | 0.12 % | 3.4 % |
| cos sin (incompatible) | 1.6790e6 | 2.1345e6 | 27 % | 52 % |
| cos (1+cos) sin (incompatible) | 2.0627e6 | 2.5186e6 | 22 % | 47 % |

**Logarithmic law.** With ell = log(1/tau_min), the primal energy and the total trace at the grazing circle obey

    U_P(ell) = U* - D/(ell + c0),    t0(ell) = C/(ell + c0),    c0 ≈ 10.5,

for all three drives and at degrees 4 and 6. The fits over K = 3–10 have residuals of 1e-4 of U and 0.12 V in t0. A power law fits six times worse.

- D/C^2 = 0.235 J s^-2 V^-2 for every drive. Hence U* - U_P ≈ 0.235 (ell + c0) t0^2: the primal's own trace residual estimates its energy deficit.
- Free fits give U* = 6.3396e5 for the compatible drive, inside the bracket. For the incompatible drives they give 2.140e6 and 2.524e6, 0.2 % above the dual bounds. A fit with U* held at the dual bound (plus a second-order term) is as good: residual 74 against 98 J s^-2. The dual bounds are therefore sharp within the fit.
- A guaranteed 1 % bracket from this primal would need ell + c0 >= 100 D/U*, i.e. ell ≈ 400–470 (tau_min below 1e-170). It is out of reach for any polynomial magnetic basis.
- Interpretation: the magnetic space supplies the rotational trace at grazing only through current concentrated at the separatrix, and each e-fold of separatrix resolution adds a fixed amount of it. The electric dual imposes the trace directly. This is a reading of the numbers, not a proof.

**Trace near grazing** (kept separate from the energy; t = d_theta Phi + d_phi Psi_M / sin theta at phi = 0, on 1 kV drives):

- *Pointwise observer.* At K = 12, t0 = -299.6 V for the incompatible drives and 9.45 V for the compatible one, following C/(ell + c0) with C = -6580 V and 207 V. Extrapolated per point: +3.1 V and -0.10 V. The dual's trace vanishes there by construction.
- *Neighbourhoods |x| <= 0.05, 0.1, 0.3.* At K = 12, the rms difference from the dual's ideal trace is 299, 298 and 288 V (incompatible) and 9.4, 9.4 and 9.1 V (compatible). It is a nearly uniform offset, not a boundary layer. After per-point extrapolation it falls to 2.4, 1.9 and 1.8 V, and to 0.08, 0.06 and 0.06 V.

**Consequences.**

1. Prediction B.1 holds in the limit for the compatible drive, and level (a) for the zero-mean incompatible drives.
2. At the grazing circle the dual is the sharp reference. A magnetic energy that creeps up almost linearly in log(1/h) is not evidence of infinite energy; the dual bound decides.
3. In production, a magnetic discretization resolves the instantaneous response to incompatible data poorly near grazing: tens of per cent in energy at practical separatrix resolution. For compatible data the deficit is about 1000 times smaller (D = 1.0e4 against 1.0e7 J s^-2 here). This adds an accuracy reason to data rule 4 of `docs/source/upper_boundary.rst`.
