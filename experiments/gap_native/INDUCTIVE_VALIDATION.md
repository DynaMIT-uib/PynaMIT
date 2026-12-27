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
for case in full green core large longitude order orders summary
do
    python -m experiments.gap_native.igrf_sweep "$case"
done
python -m experiments.gap_native.mage_lateral_budget
python -m experiments.gap_native.mage_validation
python -m pytest -q --data-source fallback tests/test_gap_surface_modes.py tests/test_gap_mage_validation.py
~~~

The scripts write to directories under output. The first archive command produces budget.npy and budget-inputs.npz for the second. The optional arguments surface_modes and trace_modes belong to experiments.gap_native.global_induction.assemble. The regular Simulation path is unchanged by this study.
