# Angular resolution and magnetospheric return

27 December 2026

The opt-in whole-line frequency solver is a useful model for controlled studies of broad currents. Its magnetic work closes accurately, including across a numerical cut. Local weak fields in a realistic geometry remain uncertain. Energy conservation alone cannot establish their accuracy.

## What has to evolve

In steady ideal mapping the electric field is a gradient and the potential is constant on each connected field line, provided the parallel voltage vanishes. Plasma inertia drops out. In a transient, a loop with two ideal field-aligned sides has a transverse voltage difference given by the time derivative of the enclosed magnetic flux, with sign fixed by Faraday's law. The two transverse fields need not map. A massless inductive calculation can describe changing flux when transit times are negligible.

To resolve travel times we retain the cold transverse polarization current
\(J_\perp=(\rho/B_0^2+\epsilon_0)\partial_t E_\perp\) on both sides of a numerical cut. This adds kinetic energy and a transverse electric state, equivalently the plasma drift. The two current coordinates on each ray represent a particular magnetic field. A common scalar potential corrects it throughout space. The sheet stream represents the divergence-free part of the ionospheric current. The frequency calculation eliminates the line variables locally. A time implementation also needs propagation memory. Density, terminal impedance and remote connectivity must be specified.

At a cut on a retained line share both transverse voltages, cancel the two outward currents, and count the magnetic energy once. A short exterior segment carries magnetic and inertial work until it shrinks to zero. There is no load or independent state on the cut. Moving a physical terminal requires transporting both the incident wave and the exterior response. A known reference pair drives the boundary by
\[
 V-V_0=Z_{\rm ext}(s)(I-I_0).
\]
Here \(V=-D^T E_\perp\) in volts and \(I\) is the outward jump current per unit label area in amperes. The known incident field is retained. Only changes in the outgoing wave generate extra return. Subtract the magnetic continuation already included in the energy before extracting the current. Returning and escaping tubes have different exterior responses. The local fast-wave correction is an approximation outside its uniform-medium limit.

## Magnetic resolution near the sheet

For angular degree \(n\), a near-sheet magnetic source has an exterior potential proportional to \(r^{-n-1}\) above the source in a current-free region. Use dimensionless radius \(r=R/R_I\), top \(t\), and a column \(P(r)\) of Legendre functions of scaled inverse radius. The radial magnetic energy matrix per angular norm is
\[
 G_n=\int_1^t [r^2 P'P'^T+n(n+1)PP^T] dr
 +nP(1)P(1)^T+(n+1)tP(t)P(t)^T.
\]
The endpoint terms are the exact regular and decaying vacuum energies. Retain a full low-degree basis and span the higher degrees with \(G_n^{-1}P(r_j)\) for the first few Lobatto nodes starting at the ionosphere. Use the same subspace in the tests and the trial functions. This changes only the magnetic approximation. It adds no plasma parameters or fitted smoothing. The number of retained columns is a numerical resolution choice.

For an independent field diagnostic, apply the weak divergence constraint to a test continuous at the sheet, \(r^nY\) inside and \(r^{-n-1}Y\) outside. With Schmidt norm \(4\pi/(2n+1)\), regular potential coefficients at the sheet are
\[
 c_{nm}=\frac{n+1}{2n+1}\chi_{nm}
 +\frac{1}{4\pi}\int (R_I h)\cdot\nabla_r(r^{-n-1}Y_{nm})\,d^3r .
\]
Here \(h\) is the particular field strength in A/m and \(\chi\) the sheet stream in A. The integral covers the retained plasma and uses dimensionless coordinates. This reconstruction changes no feedback term. For \(n+1\) within the radial polynomial degree, the test is in the trial space. A dipole check with 24 and 48 line cells gives 1.15% and 0.288% differences from the solved trace, consistent with midpoint quadrature.

## Controlled incoming waves

Entries below are relative RMS differences in percent at \(s=(1+2\pi i)/T\), with the second calculation as denominator. Each comparison uses the same synthetic source. Times denote damped harmonic probes. The Dong archive cannot resolve five-second waves.

| Quantity and comparison | 60 s | 10 s | 5 s |
|---|---:|---:|---:|
| Dipole closed FAC, degree 16 vs 60 | 19.36 | 15.51 | 16.75 |
| Dipole closed FAC, degree 16 plus three profiles through 60 vs full 60 | 1.99 | 0.48 | 4.89 |
| Dipole broad FAC, same comparison | 0.10 | 0.18 | 0.66 |
| Dipole closed FAC, simultaneous grid and degree refinement 48 to 60 | 2.85 | 4.40 | 10.12 |
| IGRF closed FAC, degree 16 plus three profiles through 32 vs full 32 | 5.88 | 5.81 | 8.55 |
| IGRF driven cap FAC, same comparison | 0.09 | 0.22 | 0.52 |
| IGRF reciprocal ground field through degree 8, same comparison | 0.16 | 0.66 | 0.88 |
| IGRF closed FAC, 24 vs 48 longitude samples | 5.80 | 14.11 | 16.06 |
| IGRF closed FAC, maximum order 2 vs 3 | 31.43 | 46.04 | 75.53 |
| IGRF reciprocal ground field through degree 8, maximum order 2 vs 3 | 9.27 | 24.38 | 39.11 |

The dipole is axisymmetric. The reduced solve used 330 global unknowns against 506 and agreed with an independent projection of the parent system within 4.25 × 10⁻⁹. Relative work errors stayed below 6.2 × 10⁻¹⁴. The IGRF case uses epoch 2020, the first Dong TIE profile with prescribed continuation, 5 S Pedersen and 8 S Hall conductance, and a symmetric order-one generator. The prescribed terminal impedance uses 1000 km/s and the remote path uses 2000 km/s. The retained plasma uses physical light speed. No MAGE trajectory determines the source in this test.

At order two the IGRF reduction used 1176 vs 1496 unknowns. Median elimination time was 17.35 vs 26.29 s on the test machine. The maps contain 37 by 24 bins. FAC errors use field-normal areas below 50° or above 56° in absolute label latitude. The field diagnostic samples 216 stations at geographic latitudes within 40° of the equator. The complete degree-eight band is a broad observable. Restricting the output to that band omits physically important cancellation. Even at fixed solution, changing the output limit from degree 48 to 44 at order eight changed the station fields by 24.0%, 25.9% and 51.3%. The large relative errors concern very small fields. At full degree 32 and order two the reciprocal estimates through degree 48 and order eight had component RMS 0.0133, 0.00115 and 0.000804 nT. They exclude induction in Earth.

The order comparison has a small denominator. With order three, the weak closed-band RMS values are 0.01548, 0.00861 and 0.00495 nA/m². The driven cap RMS values are 1.258, 0.302 and 0.285 nA/m². The change in the weak map is 0.39%, 1.31% and 1.31% of the driven response. A global error budget can therefore hide a large local error.

### Which angular space limits the answer?

I fixed degree 16 with the full radial basis and independently restricted the volume harmonics and the ionospheric stream in the condensed equations. The cap functions stayed at order two in every comparison. Restricting both spaces to order two or three reproduced separate assemblies of the closed-band FAC within 7.1 × 10⁻¹¹. The maximum relative work error of all 39 restricted solutions was 9.5 × 10⁻¹⁴.

| Maximum order in volume and sheet | Global unknowns | Closed FAC change (%) | Cap FAC change (%) | Ground field through degree 8 (%) |
|---|---:|---|---|---|
| 2 and 2 | 936 | 63.2, 56.1, 73.9 | 0.45, 0.83, 4.52 | 10.3, 27.3, 44.1 |
| 2 and 6 | 1216 | 63.1, 54.4, 73.4 | 0.34, 0.47, 1.89 | 3.4, 7.9, 15.6 |
| 6 and 2 | 1636 | 47.6, 21.1, 35.3 | 0.31, 0.67, 3.75 | 9.9, 23.8, 39.2 |
| 5 and 5 | 1692 | 60.8, 17.1, 31.6 | 0.11, 0.15, 0.83 | 1.84, 2.02, 3.20 |

Each triplet is ordered by 60, 10 and 5 s. The reference retains order six in both spaces with 1916 unknowns. This comparison tests sensitivity on a fixed grid. It gives no continuum error bound. Adding sheet orders alone helps the broad field but barely changes the local FAC discrepancy. Adding volume orders helps the FAC at short periods. Both spaces matter. Even successive orders have large and nonmonotone differences on undriven lines. A cheap estimate of the dominant map is defensible in this example. For weak local signals, report resolution changes in physical units alongside the map. There is no evidence here for a universal fixed truncation or a smoothing law.

## Full IGRF angular test

The reference uses IGRF 2020 and all 288 nonconstant real spherical harmonics through degree 16, with seven radial coefficients each, six radial monopoles and 210 cap coefficients. The sheet has 35 cubic splines at each of 33 Fourier phases, less the zonal gauge. This gives 3386 global unknowns. The test keeps the same Dong mass input, symmetric incoming generator and exterior response as the earlier order sweep. It is a frequency response to a synthetic voltage. The three periods specify complex Laplace probes.

Use 48 longitudes, 42 nominal latitude nodes, 48 cells and ten polarization profiles per component on each leg. A second calculation uses 24 longitudes and stops at order ten. The map always uses the same 37 by 24 footprints, with exact Fourier integration and differencing on the two pairs of longitude edges. Compare outward current density with field-normal area weights. The ground diagnostic uses the reciprocal magnetic moments through degree eight at 216 stations. The unobserved higher degrees and induction in Earth remain outside that diagnostic.

### Which coefficients can we remove?

Write the physical plasma field as \(H=h-\nabla\psi\). For a scalar \(f\) constant on each closed line and zero outside the closed band, the change

\[
 h' = h+\nabla f,\qquad \psi'=\psi+f,\qquad \chi'=\chi-f_I
\]

preserves the plasma field and the interior trace \(\chi+\psi_I\). In the two outward leg orientations the increment of the current vector is
\(\pm (\partial_\phi f,-\partial_q f)\).
The two increments cancel at the apex. They have no derivative along the leg and add no polarization current. The sheet jump of the increment cancels the change in the sheet stream.

The numerical check takes the even part of compact mirrored splines. The retained basis \(R\) keeps the odd differences and continues the adjacent mean through the closed band. The complementary even columns \(E\) supply five functions per Fourier phase. For the complete change of coordinates, solve the original work equations with the same trial and test map \(T=\mathrm{diag}(1,[R\ E])\). Both the forcing and the two Hall coupling blocks must be transformed. Independently, reconstruct the current increment from the sheet jump and evaluate its volume field against the chain rule in \((\log L,\phi)\) at the curved IGRF cells.

On the three IGRF solutions the two constructions of the volume field agree within 4.5 × 10⁻¹⁴ in relative magnetic norm. The signed apex currents cancel to within 5.0 × 10⁻¹⁶ relative to one leg. This verifies the continuum transfer in the traced geometry. It does not imply that an arbitrary gradient is already in the truncated volume space.

The deletion control uses \(R\) alone. It saves 165 unknowns. This would be a pure gauge choice if the magnetic space already contained all the compensating gradients. A finite spherical basis need not contain them. Small successive differences after deletion are insufficient evidence of accuracy.

### Numerical comparisons

All entries below compare complex responses on the same 48-longitude grid against the full degree-16 result. The order restriction acts on the geographic harmonics and the sheet together. The degree restriction and the three Green functions per degree act on the volume alone with the whole sheet retained. The cap enrichment is fixed. These are resolution differences. The comparison does not establish continuum accuracy.

| Change from full order | Unknowns | Closed FAC, 60 s | 10 s | 5 s |
|---|---:|---:|---:|---:|
| Order 14 | 3204 | 18.402% | 8.671% | 15.183% |
| Order 10 | 2672 | 72.160% | 22.016% | 38.525% |
| Order 6 | 1916 | 91.457% | 33.273% | 51.539% |
| Delete compact even modes | 3221 | 92.317% | 30.502% | 47.739% |
| Volume through degree 14 | 2938 | 89.561% | 40.880% | 78.576% |
| Three radial columns above 12 | 2906 | 46.788% | 32.679% | 37.296% |
| Three radial columns above 8 | 2554 | 108.645% | 61.939% | 55.300% |

In period order 60, 10 and 5 s, the full closed FAC has RMS 31.227, 8.937, 5.630 pA/m². The driven cap has 1258.284, 301.837, 284.877 pA/m². The order-14 differences in that driven region are 0.0054, 0.0153, 0.1427 percent. The corresponding closed differences are 5.746, 0.775, 0.855 pA/m².

At fixed order ten, changing the native longitude count from 24 to 48 changes the closed FAC by 64.50, 27.09, 32.71 percent of the finer result. Both the traced chart and quadrature change. The full order-16 calculation uses 48 longitudes. Its longitude convergence remains unverified. Do not interpret a large last increment as physical amplification or a small increment as an error bound.

The maximum relative work residual over the two sweeps is 2e-13. Restoring the entire even complement by a change of coordinates reproduces the full closed FAC to a relative difference below 10⁻⁸. The projected calculations reuse full matrices, so smaller dimensions do not measure an end-to-end speedup.

The retained kinetic fraction of magnetic plus kinetic work is 0.675, 5.234, 16.417 percent. This ratio excludes remote propagation memory. It does not measure the error of removing inertia.

### A cheap correction for the inferred ground field

Two contributions to the reciprocal magnetic moment should cancel exactly when the representation is changed. Cell quadrature along a leg and projection of a spline on the physical sphere approximate the same moment differently. The error is particularly visible in weak fields.

Let \(J\) map the compact even coefficients to constant ray currents using the inverse of the physical sheet jump. Stack the two legs and let \(W\) contain their quadrature weights times the inductance of constant currents. Compute the left inverse \(P=(J^T W J)^{-1}J^T W\). With \(U\) the sheet moment of \(E\) and \(V\) the line moment of \(J\), use

\[
 c_{\mathrm{fixed}} = c_{\mathrm{raw}} + (U-V) P I_{\mathrm{apex}} .
\]

Under \(I\mapsto I+Jv,\ \chi\mapsto\chi-Ev\), the raw moment changes by \((V-U)v\). The correction cancels this because \(PJ=1\). The inductance metric selects one extension off the compact gradient subspace. This identity is exact on that subspace. It supplies no guarantee for the remaining current patterns. The real matrix can be prepared once for each geometry. No density, fitted width, state variable or frequency-dependent solve is added. The effect is confined to the inferred interior field.

| Ground diagnostic through degree 8 | 60 s | 10 s | 5 s |
|---|---:|---:|---:|
| Corrected component RMS (pT) | 59.3060 | 3.9820 | 1.6416 |
| Order 14 vs 16, raw | 0.10971% | 0.59422% | 1.26195% |
| Order 14 vs 16, corrected | 0.00691% | 0.05614% | 0.08950% |
| Order 10 vs 16, raw | 0.51811% | 3.27364% | 7.51298% |
| Order 10 vs 16, corrected | 0.03271% | 0.25828% | 0.39602% |
| Order 6 vs 16, raw | 1.16198% | 6.17833% | 9.86567% |
| Order 6 vs 16, corrected | 0.82454% | 1.52061% | 1.64144% |

The smaller differences support the corrected low-degree observable. They do not establish pointwise ground-field accuracy or cure the local FAC errors. Retain the complete even sector when solving. Report weak local currents with a resolution comparison. The ordinary solver and the default reciprocal output are unchanged.

For an independent quadrature check, transfer the compact even part of each solved sheet to the volume, keeping the physical field fixed. The raw degree-eight ground field changes by 0.84%, 5.33% and 8.97%. With 96 cells instead of 48 in the moment integral alone these fall to 0.21%, 1.33% and 2.24%. Doubling the latitude rows alone gives 0.84%, 5.34% and 8.98%. This is a midpoint integration error in a cancellation, quite distinct from the angular truncation of the response. The correction enforces this cancellation algebraically on the original grid.

In a separate output check the same projection removed the compact gradient from the ray contribution to the FAC integral. The change in the full closed map was only 0.26%, 0.32% and 0.40% in period order. The order-14 comparisons remained within 0.01 percentage point of their original values. The FAC sensitivity is a property of the numerical solution beyond this readout effect.

## Weak equatorial currents on short closed lines

Use the optional `regular_current=True` in `global_induction.assemble` with local sheet panels and the original chart from `global_fields.background`. This is a regularity condition for the smooth, cold, incoming-wave experiment. It assumes smooth material properties and no imposed singular source at the magnetic equator. The regularity of these shrinking lines at the ionosphere is a separate question from matching a short *exterior* arc at \(R_M\).

### A singular term that can be removed

Write \(q=|\sin\lambda_I|/\sqrt{1-R_I/R_M}\) and \(y=\operatorname{sign}(\lambda_I)q\sqrt{1-R_I/R_M}\). The natural line label \(1-R_I/L\) is \(y^2\). Let \(F,G\) be the two outward leg currents at the foot, in the \(q,\phi\) coordinates. For the physical sheet current the free stream has identically zero divergence. With footprint area density \(A\), \(\alpha=\rho/B_0^2+\epsilon_0\) and outward positive parallel current, conservation gives

\[
 A |b_r| j_{\rm out} = N(q) =
 -\partial_q F-\partial_\phi G-s A\alpha E_r .
\]

Use the **total** sheet for \(E_r\). At a nondegenerate fold \(A|b_r|\) has a simple zero. A bounded, smooth parallel current requires \(N(0)=0\), and then its one-sided outward value is \(N'(0)/(A|b_r|)'(0)\). The two outward signs reverse for a smooth through current. A finite integral over a cell straddling the equator does not test this condition.

A cubic spline knot at zero admits the even term \(c|q|^3\). Differentiation with respect to \(q^2\) gives \(3c|q|/2\). Thus the magnetic gradient can be finite yet have a cusp. The paired through impedance in the \(q\) direction vanishes as \(q^2\). In the paired sheet and inductance matrices take out \(\operatorname{diag}(q,1)\) on both sides and denote the finite matrices by \(D_*,L_*\). Inserting the even cubic into the through equation gives a linear term in \(F\) with coefficient \(3c[(D_*+sL_*)^{-1}D_*]_{q\phi}\), up to orientation. It leaves a constant in \(N\) and hence a false \(1/q\) in \(j_{\rm out}\). At 60 s the cubic alone predicts 3319 A RMS against 3317 A from the original fluxes. Reconstructing the original order change independently from the total sheet and polarization flux agreed within 0.0002 percentage points.

Use a single cubic across zero. This retains the ordinary odd cubic and all other spline knots. There is one fewer coefficient per Fourier phase, reducing the full solve from 3386 to 3353 unknowns. The constrained space gives the same work matrices as exact knot insertion and congruence on the original matrices. Both Hall couplings are included. The vacuum projection still integrates each hemisphere all the way to zero.

The two interpolated IGRF legs can create a second cusp. In the scaled sheet term the perpendicular footprint tangent is divided by \(q\). Pairing its cross term with the azimuthal current introduces a second division by \(q\). The first variation then sees the fourth angular derivative of position. The volume field also uses the radial derivative of the apex tangent. Keep the existing physical tangent and curvature, match the odd third and even fourth angular derivatives across the fold, and make the mixed radial and angular derivative odd. Only the parity errors are removed by minimum-norm polynomial corrections. The apex, pole and polar slope stay fixed. Neither a latitude filter nor a new dynamical variable is involved.

### Full IGRF check

The comparison uses the same Dong plasma input, generator, terminations and 37 by 24 map as the full angular experiment. For the limit test add twelve zero-weight probes at \(q=0.00025,0.00050,\ldots,0.003\). Fit the individual fluxes and area in a scaled quartic basis before differentiation, and differentiate in longitude by Fourier modes. The first two rows below are local re-evaluations of the old solution and its knot-constrained re-solve on the old chart. The remaining rows use the new global solve.

| Diagnostic | 60 s | 10 s | 5 s |
|---|---:|---:|---:|
| Original RMS of \(N(0)\) (A) | 3316.6 | 182.86 | 114.71 |
| Remove central knot only (A) | 119.81 | 1.088 | 0.792 |
| Remove knot and match chart (A) | 0.000505 | 0.000058 | 0.000051 |
| Change of extrapolated current using only the nearest six probes | 0.130% | 0.170% | 0.165% |
| Change of extrapolated current with volume degree 14 to 16 | 103.70% | 121.25% | 117.78% |
| Closed-band FAC RMS (pA/m²) | 15.256 | 8.784 | 5.596 |
| Original closed map, order 14 to 16 | 18.402% | 8.671% | 15.183% |
| Corrected closed map, order 14 to 16 | 5.539% | 6.167% | 8.115% |
| Corrected closed map, volume degree 14 to 16 | 38.619% | 37.531% | 77.638% |
| Same degree change in absolute units (pA/m²) | 5.891 | 3.297 | 4.345 |
| Corrected closed map, volume degree 15 to 16 | 32.639% | 25.474% | 50.509% |
| Driven cap, order 14 to 16 | 0.0049% | 0.0115% | 0.1411% |
| Driven cap, volume degree 14 to 16 | 0.0535% | 0.3152% | 1.0342% |

The order comparison restricts the volume and sheet together. The degree comparison retains every sheet phase and all cap functions. All relative map changes use the finer solution as denominator and field-normal area weights. Among 27 solves the largest relative work error was \(1.26\times10^{-13}\) or less and the relative apex current mismatch stayed below \(7.5\times10^{-16}\). The magnetic stationarity residual in the three unrestricted degree-16 solves was below \(2.6\times10^{-11}\).

For independent quadrature checks, reduce the 48-longitude system to degree 10 and order 8. Reassemble at the same angular resolution on two other grids and solve again. Changing 24 to 48 native longitudes at 42 rows and 48 line cells changed the closed map by 15.67%, 32.56% and 25.07%. This changes both the chart and the quadrature. At 48 longitudes increasing rows and cells together from 42 and 48 to 60 and 72 gave 1.38%, 4.44% and 7.07%. These controls do not check longitude convergence of the unrestricted degree-16 solution.

### What the correction establishes

For these smooth inputs the singular part is a discretization artefact. **The finite equatorial amplitude is unresolved.** The extrapolation test checks one discrete solution. For example, just increasing the polynomial space available to enforce chart parity from 32 to 40 latitude coefficients at fixed global coefficients changed the 60 s one-sided estimate from about 31 to 87 pA/m². Increasing the number of smooth compact even flux polynomials from five to eight in a separate control changed the 60 s closed map by 33%. Neither control supports a unique point value. The solver keeps the original chart degree and uses the simpler spline restriction.

The remaining error extends beyond the innermost cells. Omitting the five central latitude rows still gives 18.8%, 33.9% and 36.5% changes under the volume degree 14 to 16 comparison. There is no basis here for a fixed equatorial mask or empirical damping. Use the driven cap for quantitative comparisons at the stated resolutions. Report absolute errors and separate degree, order and longitude checks with weak maps. A convincing pointwise result also needs independent field-line geometry derivatives. The next numerical test is higher magnetic degree with simultaneous longitude refinement and the same conservative bin fluxes. The existing MAGE archive supplies the background in this experiment and a separate broad exchange check below.

## Test using the Dong MAGE archive

The native GAMERA face near 1.99 Earth radii is slightly aspherical. Contract the jump field with the actual surface normal, subtracting the decaying potential continuation of its normal component. With positive electric gradient coordinates in this diagnostic, outward normal \(n\), labels \(a=(L,\phi)\) and area per label pair \(A_s\), the power-conjugate current is
\[
 I^a=A_s\nabla a\cdot[(\delta B-B_{\rm vac})\times n]/\mu_0.
\]
Reverse both signs for the solver convention. Integrate against the gradients of six compact windows over \(2.25<L<4.5\) in both hemispheres. Compare with independently integrated perpendicular volume current. The two diagnostics share the simulated field.

The score is the norm of the prediction error divided by the norm of the measured changes. There are 179 roughly ten-second increments ending at steps 1279 through 1457 in the second half of the available hour. Persistence scores 1. The wave forecasts use only earlier launches, with the simulated speed cap in the travel times and no fitted gain.

| Test | Relative error |
|---|---:|
| Same-time transverse proxy | 0.1120 |
| Same-time surface traction | 0.0590 |
| History-only forecast using one coefficient fitted in the first half | 0.9743 |
| One median delay | 0.9568 |
| Different delay on each tube | 0.8388 |
| Delayed shear plus outgoing fast response | 0.8593 |
| Same split one sample late | 0.9183 |
| Same split with reversed sign | 1.4049 |
| Full two-component incoming field, split | 1.1741 |

The simultaneous measurements test current extraction. The split forecast beats persistence on broad exchange in all six five-minute blocks. Its errors for longitude orders 1, 2 and 3 are 0.720, 0.746 and 1.110. In the overlapping outer control band a late copy wins. Projected fast modes carry 2.05% of the measured increment power and their characteristic frequencies exceed the archive Nyquist frequency. Removing only numerical inertia from the travel time changes the median from 44.9 to 23.2 s for frozen plasma. It leaves the simulated launches unchanged, so it cannot infer the response of Earth's magnetosphere.

Use the simple tube delay as a predictive baseline. Keep the fast operator for physical limiting cases. This single coupled simulation cannot identify the causal response to changing the ionosphere independently of the external driver. The archive does not supply an independent high-cadence validation of the weak IGRF maps.

## Reproduction

Run from the repository root with the PynaMIT dependencies and Kompe revision in pyproject.toml. The dipole control needs no archive. The IGRF study reads the first secondary TIE history sample from 24 October 2011. The archive diagnostics also require the 16 matching GAMERA tiles under the configured Dong directory. Raw simulation data are separate.

~~~sh
export PYTHONPATH=src:../kompe/src:.:tests
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m experiments.gap_native.axis_surface
for case in full green core large longitude order orders summary geo sphere gradients full-summary equator equator-coarse equator-fine equator-summary
do
    python -m experiments.gap_native.igrf_sweep "$case"
done
python -m experiments.gap_native.mage_lateral_budget
python -m experiments.gap_native.mage_validation
python -m pytest -q --data-source fallback tests/test_gap_surface_modes.py tests/test_gap_weak_fold.py tests/test_gap_weak_response.py tests/test_gap_mage_validation.py
~~~

The scripts write to directories under output. The first archive command produces budget.npy and budget-inputs.npz for the second. The optional arguments surface_modes and trace_modes belong to experiments.gap_native.global_induction.assemble. The regular Simulation path is unchanged by this study.


The two new sweeps share one angular assembly per grid. The 48-longitude calculation condenses 320 columns at a time, then reconstructs each solution by applying its combined load on the rays. This retains all cap interactions. The 24-longitude control stores the complete ray responses. The files in `igrf-angular` contain the raw reciprocal field and the corrected field for the order comparisons. Run `gradients` after `sphere`. The `full-summary` command reads both grids. In other experiments, pass the map from `closed_trace_correction(model, even)` to `current_trace` with the optional `correction` keyword. The even columns come from `stream_coordinates` for the assembled sheet.
