# Angular resolution and magnetospheric return

28 December 2026

The opt-in whole-line frequency solver is a useful model for controlled studies of broad currents. Its magnetic work closes accurately, including across a numerical cut. Local weak fields in a realistic geometry remain uncertain. Energy conservation alone cannot establish their accuracy.

See [the 24 October 2011 replay](SC_REPLAY.md) for an event test against 43 ground stations.

## Reduced model for broad signals

Start with [reduced.py](reduced.py) for the compact IGRF calculation. It selects one existing whole-line geometry and one set of magnetic tests. The line order is the only reduction parameter in this interface. The public Simulation integrator is separate. The experiments further down this page are controls on the assumptions and discretization.

### Independent variables and equations

Fix the background field, the tube labels, the two footpoints or terminal connections and the conductances. Assume a thin ionosphere, ideal parallel conduction and linear perturbations about a cold stationary plasma. On a leg let \(\ell\) increase outwards from the ionosphere. Let \(D\) map two label differentials into transverse displacements, \(a=\sqrt{\det(D^TD)}\) and \(M=a(D^TD)^{-1}\). The voltage covector is \(V=-D^TE_\perp\). Its power dual \(I\) is a **pair** of transverse current coordinates per label area, not a pointwise FAC. Let \(s\) be the Laplace frequency with positive real part and zero initial perturbations.

1. **Line currents.** The drift velocity is \(E\times B_0/B_0^2\). Linear transverse momentum gives the polarization current \(\rho\,\partial_t E_\perp/B_0^2\). Include the transverse displacement current and apply continuity in tube coordinates. With the outward convention,
   \[
   -\partial_\ell I=s C V,\qquad C=(\rho/B_0^2+\epsilon_0)M.
   \]
   Thus the terminal pair and the coefficients of \(sV\) determine the entire current by integration towards the foot. A constant test and a linear test in normalized transit time give two coefficients per transverse component. The code orthogonalizes the cell integrals in the kinetic metric. At zero order \(I\) is constant. Both interior and endpoint polarization are absent and the solve needs no interior density. This is the magnetoquasistatic through-current limit.
2. **Sheet current.** Close the footprint fluxes and add one free stream \(\chi\) for the divergence-free horizontal current. The sheet electric field follows from the resistivity tensor acting on the total sheet current \(K\), minus the neutral-wind electromotive field. The symmetric part dissipates energy. The Hall part rotates the response and makes the two coupling blocks different.
3. **Magnetic field.** Construct the particular field strength \(h_p\) from these same currents by Ampère's law. Any continuous scalar correction leaves their curl and sheet jumps unchanged. Enforcing zero magnetic divergence is equivalent to minimizing the magnetic energy. For current coordinates \(i\) including the free stream, define
   \[
   i^*L i=\min_\psi \mu_0\!\int_{\rm all\ space}|h_p(i)-\nabla\psi|^2\,d^3x,\qquad
   i^*A i=\sum_{\rm legs}\int(\partial_\ell I)^* C^{-1}(\partial_\ell I)\,d\ell\,d^2q.
   \]
   Here \(q\) denotes the two tube labels. The first form includes both vacuum continuations and every mutual term. The second divided by \(|s|^2\) gives twice the polarization energy. In the stiff space omit the second form altogether.
4. **Faraday and closure.** Test Faraday's law with admissible currents. The flux derivative contributes \(sL\), the transverse voltage contributes \(A/s\) by the line equation, and the sheet contributes \(R\). After projecting the terminal law onto the same variables the circuit equation is
   \[
   \left(R+sL+A/s+Z_{\rm ext}(s)\right)i=f_{\rm wind}+f_{\rm ext}.
   \]
   At a common apex the outward currents sum to zero and the voltage is shared. A numerical cut partitions the work integral without adding a load. At a physical termination the exterior response and forcing must be supplied. The compact experiment retains the short arc, delays only the remaining path and uses the existing outgoing fast approximation on a finite set of cap modes. The overlap shape, density extension, impedance and remote return are assumptions. None follows from energy conservation alone.

The independent unknowns are the through currents, optional line profiles and sheet stream, subject to the junction conditions. The common magnetic potential is an auxiliary stationarity variable. The code eliminates local currents first, solves for \(\psi,\chi\) and recovers the currents. Keeping the potential avoids a dense matrix of all ray pairs. For the 60 s synthetic wave, the two-profile solve and diagnostic recovery took 1.36 s compared with 3.03 s for eight profiles after assembly on one BLAS thread. These single timings are indicative. The local solve has size \(2+2p\) per leg at order \(p\). The compact global system stays at 727 coefficients. The same routine builds the coupled matrix for full, batched and selected magnetic columns.

### Use and interpretation

~~~python
import numpy as np
from experiments.gap_native.global_fields import background
from experiments.gap_native.lower_density import tie_snapshot
from experiments.gap_native.matched_study import delays, smooth_wave
from experiments.gap_native.reduced import assemble_reduced, response

chart = background("igrf", 24)
model = assemble_reduced(chart, profiles=2, snapshot=tie_snapshot(), incoming=smooth_wave)
delay = delays(model)  # specified synthetic exterior
out = response(model, (1 + 2j * np.pi) / 60, delay)
ground_rms_nT = np.linalg.norm(out["ground"]) * 1e9
sheet_rms_mA_m = np.linalg.norm(out["sheet"]) * 1e3
cap = np.r_[0:7, 30:37]
cap_rms_nA_m2 = np.sqrt(np.average(abs(out["fac"][cap])**2, weights=out["area"][cap])) * 1e9
~~~

For the stiff case use `profiles=0` and omit the snapshot. For the wind control replace `incoming=smooth_wave` with `wind=100` in m/s. The supplied snapshot is a Dong TIE-GCM low-altitude density input, independent of the IGRF epoch and synthetic drive. Omitting it at positive order selects the analytic density. The ground vector contains coefficients through geographic degree four, weighted so that its norm equals the global RMS field. There is no Earth conductivity response. The sheet vector carries square-root area weights. The FAC map returns field-normal averages in A/m² on 37 by 24 cells, with polarization removed from the radial current. The Joule form at one complex frequency is quadratic. Invert the linear fields before forming waveform norms or time-dependent heating.

### Validation of the reduction

For the compact grid use 24 longitudes, 18 nominal latitude rows, 24 cells per leg, degree six, maximum order four and two direct shells with three Gauss nodes per intersection. Use IGRF 2020, constant Pedersen and Hall conductances of 5 and 8 S, the filled density example and the same residual return at every order. On each row below the denominator is the eight-profile solution on that grid. Compare complex vectors before taking the norm. The cap region consists of the outer seven rows in each hemisphere. The Joule differences are signed.

| Driver | T (s) | Profiles | Ground | Sheet | Cap FAC | Joule |
|---|---:|---:|---:|---:|---:|---:|
| Wave | 60 | 0 | 5.24% | 7.38% | 2.81% | +2.00% |
| Wave | 60 | 2 | 0.187% | 0.200% | 0.126% | +0.075% |
| Wind | 60 | 0 | 18.89% | 85.39% | 90.79% | −34.15% |
| Wind | 60 | 2 | 0.097% | 0.469% | 11.67% | +0.097% |
| Wind | 60 | 4 | 0.007% | 0.027% | 0.353% | +0.008% |
| Wave | 10 | 2 | 7.15% | 17.41% | 15.07% | +5.61% |
| Wave | 10 | 4 | 1.02% | 2.27% | 1.38% | +0.92% |
| Wind | 10 | 2 | 4.24% | 33.17% | 232.49% | +17.96% |
| Wind | 10 | 4 | 0.53% | 2.78% | 18.13% | −0.62% |

At 60 s the wind-driven cap reference is 382 pA/m² RMS. The difference with two profiles is 45 pA/m². At 10 s these values are 877 and 2039 pA/m². The two-profile model is a candidate for minute-scale broad fields. Resolve additional profiles for faster signals and check FAC separately. The stiff case is a useful control and can carry inductive phase lag. In a Hall-free axisymmetric dipole the meridional load reduces to an ionospheric resistance and terminal impedance in series with the magnetic term \(sL\), even with no interior mass.

The same 40 frequency cases (two drivers, orders 0, 2, 4, 8 and T of 1200, 300, 60, 10 and 5 s) were previously calculated by restricting a larger line basis. Direct assembly and recovery agreed within \(1.7\times10^{-16}\) relative in ground, sheet, Joule and area-weighted FAC norms, including the central band. Maximum relative work imbalance was \(4.7\times10^{-15}\) or less. The checks establish agreement of the two implementations at fixed resolution. A separate spatial comparison changes the 60 s wave ground response by 1.69%, cap FAC by 1.30% and central five FAC rows by 91.16% when moving from this grid to degree ten, order six, four shells, 30 rows and 36 cells at eight profiles. No weak equatorial accuracy is implied.

### Timing check

Multiply the order-one series voltage by \(\sin^6(\pi t/60\,{\rm s})\) on 0 to 60 s, with zero drive outside. It peaks at 30 s. Invert the signed fields on the same time grid from −10 through 120 s at 0.25 s spacing. For each observable measure the first half-height of its own spatial RMS peak by linear interpolation. Waveform differences use the norm of the signed space-time difference divided by the eight-profile norm.

| Observable | Stiff change | Two-profile change | Half-height times (s), 0 / 2 / 8 profiles |
|---|---:|---:|---|
| Ground through degree four | 2.018% | 0.082% | 32.58 / 32.87 / 32.87 |
| Sheet current | 4.280% | 0.220% | 27.84 / 27.96 / 27.96 |
| Cap FAC | 2.263% | 0.160% | 26.75 / 26.90 / 26.89 |

The eight-profile RMS peaks in this window are 0.123 nT, 0.641 mA/m and 1.505 nA/m². Timing differences between two and eight profiles are smaller than one output interval. Each time marks the response of the chosen observable. It includes driving, induction and propagation. The broad FAC peak occurs at 110.75 s in a model with a prescribed delayed return. There is no measured storm driver here. The MAGE checks below test broad magnetospheric exchange separately.

~~~python
from experiments.gap_native.igrf_sweep import reduced_pulse

snapshot = tie_snapshot()
runs = {p: reduced_pulse(chart, snapshot, p) for p in (0, 2, 8)}
for key in ("ground", "sheet", "fac"):
    ref = runs[8][key]
    for p, run in runs.items():
        values = run[key]
        rms = np.linalg.norm(values, axis=1)
        half = rms.max() / 2
        i = np.flatnonzero(rms >= half)[0]
        t50 = np.interp(half, rms[i-1:i+1], run["time"][i-1:i+1])
        print(key, p, t50, 100 * np.linalg.norm(values - ref) / np.linalg.norm(ref))
~~~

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

The remaining error extends beyond the innermost cells. Omitting the five central latitude rows still gives 18.8%, 33.9% and 36.5% changes under the volume degree 14 to 16 comparison. There is no basis here for a fixed equatorial mask or empirical damping. Use the driven cap for quantitative comparisons at the stated resolutions. Report absolute errors and separate degree, order and longitude checks with weak maps. A convincing pointwise result also needs independent field-line geometry derivatives. The existing MAGE archive supplies the background in this experiment and a separate broad exchange check below.

## What the magnetic Green function resolves

For fixed cap currents the field integral at the equator converges cheaply. The coupled current map remains sensitive to the magnetic field **within** the source region. The following tests use the regular equatorial chart, cold legs and the same synthetic incident wave as above. No boundary impedance, density, physical state variable or dissipation has been added.

### Separate the field measurement from the response

Hold the currents fixed. Use both caps that cross the coupling sphere, all the way up the matched legs, and evaluate the field at the 48 grazing points on the ionosphere. This partitions the sources of a linear field integral. A cap cut out of a current system need not close independently. Its contribution cannot serve as an independent exterior boundary condition.

In Cartesian coordinates in units of \(R_I\), take \(G=1/(4\pi|x-y|)\), \(g=-\nabla_xG\), \(T=\nabla_x\nabla_y G\) and \(M=\mathrm{tr}(T)\,1-T^T\). Integrating the curl of the particular field by parts in the vector potential, then taking the target curl, gives the separated contribution

\[
 R_I H(x)=\int w M(R_I h)\,dV
 +\int_{r=1} w(R_I K_\chi)\times g\,dA
 +\int w'(q) I^q t\times g\,d\ell\,dq\,d\phi .
\]

Here \(w\) selects the cap and \(t\) points along each leg away from the ionosphere. The first term includes the lower line jump and upper return. Only the free stream enters the second term. Since \(\nabla q\times R_I h=-I^q t/A\) for tube area \(A\), the last term cancels the artificial side current of the cut. For the full cap, use the one-sided limit at \(q=0\) from three zero-weight probes. For exact free space \(M=-T\). Keeping both curls in a truncated series preserves reciprocity and cancels a pure gradient with its compensating jump.

Set \(D=x^2+y^2\), \(u=2x\cdot y/D\). The geometry gives \(u\le c=0.77288\). Map this interval to the Legendre interval before expanding the scalar kernel. The generating function gives

\[
 4\pi\sqrt D\,G_N=2\sqrt{a/(1+c)}
 \sum_{n=0}^N a^n P_n\!\left(\frac{2u+1-c}{1+c}\right),
 \qquad a=\frac{1+c}{3-c+\sqrt{8(1-c)}}.
\]

Use one fixed bound for both caps and both derivatives. The reference below is direct integration for the degree-16 solution. A source change means re-solving the coupled equations, then applying the direct integral. A kernel change uses identical currents throughout.

| Cap field at the equator | 60 s | 10 s | 5 s |
|---|---:|---:|---:|
| Direct component RMS (pT) | 4.3155 | 0.5804 | 0.2308 |
| Ordinary solid-harmonic measurement through 16 | 138.18% | 135.08% | 203.73% |
| Shifted series through 12 | 0.0658% | 0.0965% | 0.1175% |
| Shifted series through 16 | 0.00498% | 0.00447% | 0.00590% |
| Direct, source degree 14 vs 16 | 1.13% | 4.78% | 4.33% |
| Direct, source order 14 vs 16 | 0.009% | 0.026% | 0.053% |
| Direct, source with the degree-32 extension vs 16 | 1.78% | 3.62% | 4.14% |

Ordinary harmonic truncation here applies only to this field measurement. It does not estimate the error of the solver. The direct integral is inexpensive for 48 targets. In one single-threaded pass with three simultaneous sources it took 1.9 s vs 3.2 s for the unfactored degree-16 shifted kernel, excluding source preparation. Direct integration of the same response coefficients on 60 rows and 72 line cells instead of 42 and 48 changed the field by 0.97%, 3.06% and 3.15%. This separate quadrature control uses the finer integral as the denominator. Its effect already exceeds the shifted series errors.

**A self-energy counterexample.** On the unit sphere each Cartesian component of \(\hat r\times\nabla_\Omega Y_{Nm}\) has degree \(N\). The exact Legendre coefficient of \(4\pi G\) is one. Extending the separated polynomial to the same sheet gives only \([2a/(1+c)]^{N+1/2}\) from the leading coefficient. At \(N=16\) it retains 0.00688% of this current's magnetic energy. The code rejects pairs outside the specified interval. A good distant field does not justify using that approximation for the magnetic work everywhere.

### Re-solve the currents

The radial Green factor is \(r_<^n/r_>^{n+1}\). For a source at the ionosphere the exterior factor is \(p_0=r^{-n-1}\). With the two vacuum continuations its Dirichlet norm squared per Schmidt mode is \(4\pi\). Use it in both trial and test functions, retaining the volume and sheet couplings. A second column \(p_1=(n+1)(1-1/r)p_0\) has zero inner trace and resolves an independent radial moment. Only the first is an exact sheet response.

Keep all seven radial columns through degree and order 16. Above degree 16 keep orders through 16, adding one column per harmonic up to degree 32. This increases the global system from 3353 to 3881 unknowns. The sheet-only control fixes those new coefficients to \(-n\chi_{nm}/(2n+1)\) by congruence. It costs no new unknowns and omits the volume contribution to their values. The tables compare the same field-normal area bins as above. The final step is a resolution difference, without a continuum reference.

| Coupled map | 60 s | 10 s | 5 s |
|---|---:|---:|---:|
| Closed RMS at degree 32 (pA/m²) | 15.427 | 8.960 | 5.490 |
| Closed, 16 to 32 | 34.55% | 29.35% | 62.84% |
| Closed, 24 to 28 | 15.09% | 10.04% | 30.08% |
| Closed, 28 to 32 | 15.44% | 8.73% | 25.03% |
| Same final step (pA/m²) | 2.38 | 0.78 | 1.37 |
| Driven cap, 28 to 32 | 0.064% | 0.156% | 1.166% |
| Closed, order 14 to 16 at degree 32 | 5.39% | 6.85% | 8.81% |
| Closed, sheet-only vs solved extension | 20.94% | 23.09% | 41.81% |

For independent controls use a smaller core through degree 10, order 8, with the high band through degree 36. One and two radial columns give 2033 and 2475 unknowns. The longitude change also rebuilds the chart. The separate row and cell refinement keeps 48 longitudes. These tests bracket several numerical sensitivities without certifying the larger core.

| Closed map, smaller core | 60 s | 10 s | 5 s |
|---|---:|---:|---:|
| One to two columns, 42 rows and 48 cells | 25.78% | 57.63% | 71.32% |
| 32 to 48 longitudes, two columns | 3.78% | 19.29% | 10.78% |
| 42 rows and 48 cells to 60 and 72, two columns | 2.26% | 5.61% | 12.42% |
| One to two columns, 60 rows and 72 cells | 25.60% | 56.76% | 74.82% |
| Degree 32 to 36, finer grid and two columns | 25.25% | 10.92% | 25.53% |

Across 84 saved responses on four grids the maximum relative work defect was \(1.94\times10^{-13}\) and the maximum relative apex current mismatch was \(3.55\times10^{-16}\). All magnetic and Joule energies were positive. Reassembling the geometry and recovering the five main degree cases at each period from saved condensed matrices reproduced the closed maps within \(7.6\times10^{-11}\) relative. This checks implementation consistency. It does not supply a continuum reference.

### An exact radial reference

A point source for the scalar projection at radius \(s_0>1\) has response \(K_n(r,s_0)=r_<^n/[(2n+1)r_>^{n+1}]\) per unit angular norm. Its fraction of projection work captured by the single sheet column is

\[
 \frac{K_n(1,s_0)^2}{K_n(1,1)K_n(s_0,s_0)}=s_0^{-2n-1}.
\]

At \(s_0=1.05\) and degree 32 this is 4.19%. Adding \(p_1\) raises it to 45.62%, using the orthogonal norm \((n+1)^2(1-b^{-2n-3})/(2n+3)\) for outer radius \(b\). This manufactured example explains why refining angle alone can fail. It is not an estimate of the error on the actual current system.

There is a cheap exact alternative once the radial loads are known. Set \(z=\log r\), \(u=\sqrt r\,\psi\), \(\alpha=n+1/2\). Integration by parts including the two vacuum terms gives the energy per unit angular norm

\[
 \int (|u'|^2+\alpha^2|u|^2)\,dz + \alpha(|u_0|^2+|u_{\rm top}|^2).
\]

The inverse is \(e^{-\alpha|z-z'|}/(2\alpha)\). The function `radial_projection` applies it in one forward and one backward pass to nodal jumps and cellwise constant loads. On a cell of width \(d\) with load \(f\), the exact integral of the solution is \(w(u_L+u_R)+(d-2w)f/\alpha^2\), where \(w=\tanh(\alpha d/2)/\alpha\). The second term counts the work inside the cell. Tests check arbitrary thin sources, reciprocity, positivity and invariance under subdivision of a constant source. With 33 complex loads at degree 32 the 48 and 384 cell passes took 0.23 and 1.65 ms on the test machine, excluding angular projection and ray integration.

Apply this reference to the volume load of the solved degree-16 cap currents. Select degree 32 and all 33 real harmonics through order 16. Deposit the two integrated loads on \(u'\) and \(u\) in proportion to each ray cell's overlap with the log-radius bins. Assigning the entire load to its midpoint instead makes the reference sensitive to bin boundaries. Each constant derivative load contributes opposite jumps at the cell ends. Test both the exact inverse and the two analytic profiles with these same deposited loads.

| Fraction of cap volume projection work captured | 60 s | 10 s | 5 s |
|---|---:|---:|---:|
| Sheet profile, 128 shells | 0.63% | 3.39% | 4.69% |
| Two profiles, 32 shells | 2.93% | 12.87% | 18.24% |
| Two profiles, 64 shells | 2.88% | 12.28% | 18.06% |
| Two profiles, 128 shells | 2.83% | 11.25% | 17.68% |
| Two profiles, 128 shells with 60 rows and 72 cells | 2.77% | 11.95% | 17.63% |

These are fractions of the **scalar correction work** for the specified subset of the particular field. This split depends on the chosen representation. It excludes the sheet stream, the closed legs and all lower degrees. It does not measure a fraction of the total magnetic energy or an error in FAC. The finer ray check re-evaluates the same global solution coefficients. The radial inverse is exact for the deposited loads. Representing each cell by its mean and transferring it to shells are still approximations.

## Coupling the radial inverse to the current equations

The option `radial_shells=K` in the experimental whole-line assembly replaces the geographic radial polynomials. It retains the same current degrees of freedom, stream, plasma inertia, incident generator and terminal law. The optional cap enrichment still uses its original radial order. The following derivation states precisely what is exact.

### Exact work for a finite source cell

For one angular mode let \(d\) be the log-radius width and \(x=\alpha d\). The two homogeneous solutions on a shell interpolate its endpoint values. Their contribution to the work matrix is

\[
 \alpha\begin{pmatrix}\coth x&-\mathrm{csch}\,x\\-\mathrm{csch}\,x&\coth x\end{pmatrix}.
\]

Each exterior endpoint contributes another \(\alpha\). The resulting tridiagonal matrix is the inverse of the nodal Green matrix. Write \(\beta=(d-2w)/\alpha^2\) with \(w=\tanh(x/2)/\alpha\). The particular solution for constant load and zero endpoint values is orthogonal in energy to the homogeneous solutions. Give this third function unit energy and call its amplitude \(b\). The exact integral of the potential is \(I=w(u_L+u_R)+\sqrt\beta\,b\). The shell means of the two gradient components, before the common \(r^{-3/2}\) factor, are

\[
 \frac{u_R-u_L-I/2}{d}Y,\qquad \frac{I}{d}\nabla_\Omega Y.
\]

This implements the same radial inverse as the two-pass reference in a symmetric system that can be condensed along with the other currents. It adds one scalar per shell and harmonic to the nodal values. These are instantaneous magnetic coefficients. No new evolution law is required. The monopole needs only one radial field per shell.

### Work on traced tubes

The ray cell quadrature is in apex angle. Split each cell at the actual intersections with the log shells using \(r=L\cos^2\beta_{\rm apex}\). This integrates the fraction of the native cell weight up to a turn, where \(dr/d\beta_{\rm apex}=0\). Retain the line self work including the current slope. Deposit its cell mean onto each overlapping shell. The transpose of that same deposition feeds the solved gradient back to both legs. Include the cap functions on the legs and in the vacuum remainder. The regular inner trace is still \(\chi+\psi_I\). The decaying outer trace contributes once.

The traced angular quadrature does not integrate arbitrary products of harmonics exactly. For each shell, form the sample Gram matrices of \(r^{-3/2}Y\) and \(r^{-3/2}\nabla_\Omega Y\) with the fractional volume weights. Use Cholesky in increasing degree to give the discrete columns their continuum norms, \(d N_n\) and \(d n(n+1)N_n\) with \(N_n=4\pi/(2n+1)\). The first radial column is the constant angular mode. This is a quadrature correction, with potentially different changes to radial and tangential samples. It approaches identity when the sampling resolves the angular products. It does not enforce an exact pointwise gradient on the sampled rays. Check convergence separately.

For nonnegative weights the squared norm of each cell average is bounded by the mean squared norm. Applying that inequality first on the ray cells and then on each log shell bounds the sampled gradient work by the exact Dirichlet work. The line, cap and gradient blocks therefore give nonnegative magnetic energy, with the two vacuum squares counted exactly once. A small-grid test minimizes over arbitrary line and stream coefficients to check the full quadratic form.

### Two current sheets with known magnetic work

For an aligned dipole take \(f=r^{-1/2}\sin\theta\cos\phi\), which is constant on each field line. A constant current along each ray can generate \(\nabla f\) between two radii. Solve for this current from the inner jump. Its curl consists entirely of the two surface jumps. Add a separate free stream with the same angular harmonic at the inner boundary. In the order (ray amplitude, free stream amplitude), elimination of the scalar field should leave the work matrix

\[
 \frac{2}{3}\begin{pmatrix}2v&v\\v&1\end{pmatrix},\qquad
 v=1-b^{-3/2},
\]

in units of \(\mu_0 R_I 4\pi/3\) for outer radius \(b\). This follows from the unit self terms and mutual factor \(b^{-3/2}\) of two oppositely oriented degree-one sheets in log radius. Here the transformed radial load is constant, so even one shell is sufficient in the continuum limit of the ray integration.

For \(b=2.98\) and 12 longitudes, raising the nominal rows and cells together from 12 to 36 reduces the largest relative entry error from 0.0131% to 0.00146% with one shell and from 0.253% to 0.0199% with four. Increasing the number of shells at fixed quadrature can make this test worse. The independent two-pass inverse test covers complex loads and derivative jumps through degree 32. The other tests cover current recovery, the free stream, internal cut invariance, positivity and work.

### Coupled IGRF results

Use the 2020 IGRF field and the Dong TIE density snapshot. Keep the same incoming wave, physical boundaries, matched exterior, regular sheet and 37 by 24 field-normal area bins. The Laplace points are \(s=(1+2\pi i)/T\). To test a low-cost calculation use 24 longitudes, 30 nominal rows, 36 cells per leg, eight line profiles, geographic degree 16 and order 6. This is a lower angular cutoff than in the full order-16 study above. No axisymmetry is assumed. Remove the highest degrees in both the trial and test space before solving. The order check also removes the corresponding sheet phases. With shell normalization this tests a subspace of the same orthogonalized columns. Rebuilding a different longitude grid can give a different result.

All percentages are area-weighted complex RMS differences divided by the second map's RMS. These are sensitivity tests without an exact current map.

| Comparison | 60 s | 10 s | 5 s |
|---|---:|---:|---:|
| Closed RMS, six shells (pA/m²) | 13.664 | 8.514 | 4.531 |
| Closed, degree 14 to 16 with polynomials | 32.27% | 32.88% | 60.29% |
| Closed, degree 14 to 16 with four shells | 31.63% | 13.10% | 26.83% |
| Closed, degree 14 to 16 with six shells | 31.30% | 17.18% | 31.25% |
| Closed, order 4 to 6 with six shells | 11.66% | 13.06% | 17.03% |
| Closed, four to six shells | 11.22% | 39.25% | 38.31% |
| Same radial change (pA/m²) | 1.533 | 3.342 | 1.736 |
| Same radial change excluding the central five rows | 12.49% | 38.78% | 31.32% |
| Closed, polynomials to six shells | 41.94% | 79.11% | 106.23% |
| Driven cap, degree 14 to 16 with six shells | 0.050% | 0.202% | 0.508% |
| Driven cap, four to six shells | 0.128% | 0.367% | 1.166% |

The fast weak response is sensitive to both resolutions. At 10 s the integrated magnetic energy differs by just 0.0036% when replacing four shells by six. That small difference masks a 39% change in the closed FAC. The large changes outside the central bins also argue against removing an equatorial strip.

For the six-shell solution the central five latitude rows (apex latitude within 12.16° of zero) have RMS 24.99, 6.24 and 3.51 pA/m². In that band, going from four to six shells changes the response by 7.71%, 47.45% and 98.45%. The corresponding degree 14 to 16 changes are 38.75%, 35.50% and 110.66%. The central row alone changes under radial refinement by 3.13%, 28.85% and 112.88%. These are finite-area bins across both branches of the fold. They do not measure the pointwise equatorial limit.

At degree 12 and order 6 with four shells, increasing rows and cells from 30 and 36 to 42 and 48 changes the closed map by 5.78%, 4.71% and 18.57%. Separately rebuilding the 30 by 36 grid at 48 longitudes changes it by 4.29%, 9.04% and 12.47%. These controls diagnose the smaller calculation only.

For the six full solutions on the two uniform shell grids, the maximum relative work residual was 4.91 × 10⁻¹⁶, the magnetic stationarity residual was below 7.26 × 10⁻¹⁴ and the relative apex imbalance was below 7.08 × 10⁻¹⁵. Restricted solutions solve only the retained equations. Testing those against omitted columns gives a truncation residual. To check energy away from these particular solutions, minimize over the stream and over all independent local currents, even before imposing apex continuity. The smallest generalized eigenvalues of the remaining form relative to the magnetic potential block were 0.00343 and 0.00211 for four and six shells. The calculation uses the same Schur complement as the small dipole positivity test.

The separated radial inverse is linear in shell count. The coupled solve still condenses the magnetic columns with the rays and free stream. For \(N\) nonconstant harmonics the geographic block has \((2K+1)N+K\) unknowns, including the monopoles. The total system sizes on this grid were 1903 for the polynomial control, 2257 for four shells and 2971 for six. Measurements under changing machine load do not support a wall-time speedup.

### Why exact inversion can miss a local response

A decaying vacuum solution has \(u=e^{-\alpha z}\). Both gradient components after removing the common radial factor are proportional to this exponential. On one shell of log width \(d\), the fraction of its squared norm preserved by cell averaging is

\[
 \frac{|\int_0^d u\,dz|^2}{d\int_0^d |u|^2\,dz}
 =\frac{2\tanh(\alpha d/2)}{\alpha d}.
\]

This is a transfer diagnostic for one known gradient. The analytic stiffness still counts its whole magnetic energy. At degree 16, between 6500 km and four Earth radii, the fraction is 35.23% for four equal shells, 50.80% for six and 96.06% for 32. This exposes a limitation even with exact angular integration. It does not give an FAC error bound.

As a control, concentrate the same number of shells near the ionosphere by placing edges at fractions (j/K)² of the log interval. The closed FAC changes by 14.45%, 34.56% and 39.83% from four to six shells. With six graded shells the degree 14 to 16 change is 33.32%, 20.69% and 70.25%. Moving resolution toward the inner surface alone does not resolve the weak maps.

## Direct integration against the field-line currents

The experimental option `radial_shells=K, radial_quadrature=3` evaluates the Green profiles throughout each ray cell. It retains the previous coordinates for the shell endpoints and the zero-boundary source response. The change is in the magnetic integrals. The plasma, sheet law and remote termination are unchanged.

### Work on a sloping current

Inside the shell let \(v=\alpha(z-z_L)\), \(x=\alpha d\) and use the normalization \(\beta\) above. The three columns for \(u\) are

\[
 N_L=\frac{\sinh(x-v)}{\sinh x},\quad
 N_R=\frac{\sinh v}{\sinh x},\quad
 N_b=\frac{2\sinh(v/2)\sinh((x-v)/2)}
 {\alpha^2\cosh(x/2)\sqrt{\beta}}.
\]

Each column contributes \(r^{-3/2}[(N'-N/2)Y\hat r+N\nabla_\Omega Y]\) to the gradient, with the prime denoting differentiation in log radius. These profiles are exact. A varying volume source can also excite other functions with zero trace at both ends. The finite trial space retains only one of these per shell and harmonic.

Let \(t\) increase outwards from 0 to 1 across a native ray cell. On a subspan of width \(f\) and midpoint \(t_c\), write the particular magnetic field as \(h_c+h_1 p(t)\) where \(p=\sqrt{12}(t_c-t)/f\). The sign follows from the current being accumulated from the outer end. Its slope coefficient is \(h_1=f h_{\mathrm{slope}}/\sqrt{12}\). Split the span at the actual shell crossings using the apex angle. For Gauss weights normalized over that span, the magnetic coupling to a gradient column \(g\) uses both moments

\[
 -h_c\cdot\langle g\rangle-h_1\cdot\langle pg\rangle .
\]

The original line self work is \(|h_c|^2+|h_1|^2\). A positive Gauss rule with at least two nodes integrates this exactly on the split cells. Accumulate the full gradient products \(\langle g_i\cdot g_j\rangle\) at those same nodes. The line, cap and gradient work is then a sum of squares, even before imposing current continuity. The two vacuum continuations remain in the boundary work. In the source-free remainder, split the angular quadrature at any shell crossings before evaluating the volume energy.

This is a Galerkin calculation. It measures the volume gradient Gram matrix in the ray quadrature and uses no separate angular normalization of radial and tangential samples. Combining an analytic self block with differently sampled cross terms could destroy the sum of squares. The chart tensors, angular harmonics, volume Jacobian and cap enrichment on plasma cells still use the native midpoint rule. The reported comparison therefore changes both the transfer and its work metric. The direct method adds no global unknowns at a given K.

### An independent current system

Extend the two-sheet test to \(f=r^{-n/2}Y_{nn}\). This is constant along a dipole line since \(r=L\sin^2\theta\). Set \(D=\log b\), \(q=(n-1)/2\), \(c=e^{-qD}\), \(g=e^{-\alpha D}\). The signed jumps of the ray field in transformed coordinates are \((1,-c)\). In units of \(\mu_0R_I 4\pi/(2n+1)\) their magnetic work together with an independent inner stream is

\[
 W=\frac{n(n+1)}{2n+1}
 \begin{pmatrix}1+c^2-2cg&1-cg\\1-cg&1\end{pmatrix}.
\]

The free-sheet response lies exactly in the homogeneous span. This makes the mutual term a direct test of the transfer integral. With \(F(a)=(1-e^{-ad})/a\), averaging both profiles on an equal log grid retains only \(F(q)F(\alpha)/(dF(q+\alpha))\) of their exact overlap in the continuum ray limit. The original degree-one test has \(q=0\) and misses this error.

For \(n=6\), \(b=2.98\), 16 longitudes and four shells, the predicted mutual-work loss from averaging is 8.85%. On 48 rows and 48 cells, the measured loss was 8.90%. The direct error was 0.00062% on that grid and 0.0515% at 24 rows and 24 cells. The small 48-row residual is a comparison at that resolution.

The ray self work gives a different test. On a single shell the omitted work is the squared energy norm of \(e^{-qz}\) after projection onto the three columns. For \(d=D\) it equals

\[
 (q^2+\alpha^2)F(2q)
 -\alpha[(1+c^2)\coth x-2c\,\mathrm{csch}\,x]
 -[F(q)-w(1+c)]^2/\beta .
\]

For equal shells sum the local expression using \(c=e^{-qd}\) and the squared amplitude at each left endpoint. The predicted relative excess is 23.16% with one shell, 0.337% with four and 0.0715% with six. Direct integration on 48 rows and cells gives 23.16%, 0.348% and 0.0806%. Resolving the mutual work does not imply convergence of the self work.

### Direct IGRF comparison

Use the same incident order-one wave, 2020 IGRF geometry and Dong density as in the uniform-shell calculation. The main grid uses 24 longitudes, 30 nominal rows, 36 cells per leg, eight current profiles and degree 16 with azimuthal order capped at 6. Separate degree and order restrictions act on the same condensed system. The higher-degree control reassembles at degree 20. All percentage changes use the second map as reference. They measure sensitivity, with no claim that the second solution is exact.

| Comparison | 60 s | 10 s | 5 s |
|---|---:|---:|---:|
| Closed RMS at K = 6 (pA/m²) | 14.378 | 9.166 | 5.221 |
| Closed, 2 to 4 shells | 13.17% | 55.37% | 50.11% |
| Closed, 3 to 6 shells | 12.74% | 51.68% | 44.12% |
| Closed, 4 to 6 shells | 9.19% | 31.70% | 33.75% |
| Same change (pA/m²) | 1.321 | 2.905 | 1.762 |
| Driven cap, 4 to 6 shells | 0.071% | 0.181% | 0.473% |
| Central five rows, 4 to 6 shells | 10.05% | 30.12% | 47.44% |
| Central five rows, degree 14 to 16 at K = 6 | 25.43% | 51.73% | 135.29% |
| Central five rows, degree 16 to 18 at K = 4 | 29.10% | 31.22% | 154.87% |
| Central five rows, degree 18 to 20 at K = 4 | 29.78% | 34.53% | 89.45% |
| Central five rows, mixed increment | 8.36% | 30.64% | 28.50% |
| Closed, order 4 to 6 at K = 6 | 11.85% | 16.67% | 27.96% |
| Closed, degree 14 to 16 at K = 3 | 27.46% | 19.15% | 64.42% |
| Closed, degree 14 to 16 at K = 6 | 22.54% | 29.20% | 67.11% |
| Closed, degree 14 to 16 at K = 4 | 24.00% | 22.64% | 63.30% |
| Closed, degree 16 to 18 at K = 4 | 25.18% | 16.37% | 50.69% |
| Closed, degree 18 to 20 at K = 4 | 23.04% | 17.94% | 36.25% |
| Closed, 3 to 5 Gauss points at degree 12 | 0.00003% | 0.00009% | 0.00011% |
| Closed, refine rows and cells at degree 12 | 7.35% | 5.70% | 14.56% |
| Closed, 24 to 48 longitudes at degree 12 | 2.83% | 14.62% | 13.91% |

The central five rows cover apex latitudes within 12.16° of zero. Their RMS at six shells was 26.820, 8.004 and 7.765 pA/m². The 4 to 6 shell differences were 2.695, 2.411 and 3.684 pA/m². To check the broad part of the response, multiply each latitude row by the reference field-normal areas, extract both Fourier phases at order one, and divide by the square root of the row area. On the central five rows the norm of the change relative to the six-shell value was 5.15%, 30.43% and 62.36%. Discarding high longitude orders in the output would still leave a substantial uncertainty.

Can a cheap low-degree calculation supply the radial correction? For the map J(K,n), add J(6,14) − J(4,14) to J(4,16) and compare to J(6,16). The residual is the mixed increment in the table. At 10 s the central difference is 2.453 pA/m², as large as the entire 2.411 pA/m² radial correction at degree 16. This rules out that shortcut at the tested resolutions. Both refinements need to be checked together.

All three degree-12 controls use four shells. The row and cell test changes 30 and 36 to 42 and 48. The longitude test rebuilds only the longitude grid and the corresponding chart. The Gauss comparison isolates integration along each fixed ray cell. At six shells an additional control integrated the vacuum remainder without splitting at the last internal shell boundary. Restoring the split changed the closed FAC by 0.47%, 0.58% and 0.44%. The table includes the split. For two to four uniform shells the vacuum remainder lies in a single shell.

Across 24 unrestricted solutions the maximum relative work, magnetic stationarity and apex residuals were 2.4e-15, 4.5e-13 and 1.6e-15. The three-shell system has 1900 global coefficients, close to the 1903 used by the polynomial control. Four and six require 2257 and 2971. The radial quadrature adds assembly work without increasing these dimensions. At nearly equal size, the three-shell degree comparison improves on polynomials at 60 and 10 s and worsens at 5 s. Single-thread timings varied with machine load. Direct integration is accurate for the specified finite space at three Gauss points on the control grid. It gives no evidence of a cheap converged weak FAC map. The remaining differences involve both the radial trial space and the angular representation, including ray geometry. Increasing the Gauss count alone is unlikely to help.

Keep the direct calculation as an experimental reference. The archive test below evaluates broad current exchange separately. It cannot validate the weak equatorial prediction for this synthetic driver.

## Eliminating magnetic potential in current space

### Which operator is physical?

Let \(i\) contain every ray current and the independent sheet stream. In the following equations the current inner product includes the ray quadrature weights. Let \(B i\) be the total load on the gradient tests, including the stream contribution at the inner surface. With the convention for \(B\) used in the code, twice the magnetic energy in joules is

\[
 (i,L_0i) + 2\,\mathrm{Re}\,\psi^* B i + \psi^* H \psi .
\]

Here \(L_0\) includes the raw line metric and sheet self work. The gradient metric \(H\) includes both insulating continuations. Stationarity gives \(\psi=-H^{-1}B i\). Factor the Green operator as \(H^{-1}=W^*W\). The flux linkage in webers is

\[
 L i=L_0 i - F^* F i,\qquad F=W B.
\]

This is an inductance on currents alone. The negative term removes gradient work from an already constructed particular field. Using the opposite sign or dropping the local term gives the wrong physics. The same ray weights must appear exactly once in the work. Extra sampling rays receive the induced field with zero source weight. The positive magnetic square before minimization implies nonnegative minimized work. Reciprocity follows immediately from the common factor and its adjoint.

For shell-mean sources the nodal part of \(H^{-1}\) for each geographic harmonic is exactly

\[
 G_{jk} = \frac{\exp[-(n+1/2)|z_j-z_k|]}{4\pi\mu_0 R_I}.
\]

The denominator includes the Schmidt angular norm. Write \(\rho_j=\exp[-(n+1/2)(z_{j+1}-z_j)]\). For nodal loads \(b_j\), start at the outer node with \(v_K=b_K\) and sweep inwards using \(v_j=b_j+\rho_j v_{j+1}\). The projected work is

\[
 b^*G b = \frac{|v_0|^2+\sum_{j=1}^K(1-\rho_{j-1}^2)|v_j|^2}{4\pi\mu_0 R_I}.
\]

The transpose sweep supplies the reverse interaction. The local zero-trace source and radial monopole have diagonal work. Remove the geographic overlap of the additional cap gradients by a Schur complement before factoring their remaining work. This gives a linear radial cost per geographic harmonic for a fixed number of input columns.

Direct profile integration changes the discrete metric. The sampled geographic gradients need not be orthogonal. In this case use an inverse Cholesky factor of the sampled \(H\), preserving reciprocity and the original positive square. Applying the diagonal continuum formula to that sampled metric would mix two different quadratures. Neither route recovers the angular modes or radial functions omitted from the original calculation.

### Continuous radial check

The same projection has a useful current-only form before radial discretization. Take one nonconstant harmonic, \(a=n+1/2\), \(\sigma=\sqrt{n(n+1)}\). Write \(h,t\) for the coefficients of \(r^{3/2}R_I H_p\) along \(Y\hat r\) and \(\nabla_\Omega Y/\sigma\). The toroidal component is unchanged by the projection. In log radius the gradient of the transformed potential has columns \(D=(\partial_z-1/2,\sigma)^T\). Its normal operator on the whole line is \(D^*D=-\partial_z^2+a^2\).

For clarity consider just the particular field on \([0,d]\), the free sheet \(\chi\) at zero, and no cap correction. Below zero the particular field is minus the gradient of the regular extension of \(\chi\). Above \(d\) it vanishes. Sweep outwards with

\[
 p'+a p = n h + \sigma t,\qquad p(0^+)=-n\chi.
\]

In units of \(\mu_0 R_I\) times the angular norm, the work to **subtract** from the raw form is

\[
 \int_0^d |h-p|^2\,dz + |p(d)|^2/(2a).
\]

Indeed, \((\partial_z+a)(h-p)=-D^*(h,t)^T\) on the extended line, with \(p=h\) in the interior vacuum. The field \(p\) is continuous, while \(h-p\) retains the jumps of \(h\). This accounts for the local term that would be lost by differentiating the kernel only away from its diagonal. No wire radius or smoothing length is needed.

For the sectoral two-sheet example above, \(f=e^{-(n-1)z/2}\), \(h=-nf/2\), \(t=\sigma f\) and \(p=n[f-(1+\chi)e^{-az}]\) for unit ray amplitude. Integrating this square with 64 Gauss points at radius ratio 2.98 reproduced every entry of the analytic two-current work matrix within 2.3e-15 relative error at degrees 1, 2, 6 and 16. This independent test starts with known angular coefficients at each radius. In IGRF the hard step is obtaining those coefficients from weighted curved tubes without losing the work identity.


### Coupling back to the currents

The cold solver uses \(y=-F i\) as an auxiliary set of current moments. Eliminate the through currents, one pair of kinetic profiles per leg and the free sheet using their exact response to these moments. For any proposed values of the remaining profiles solve the low equations including their forcing by those profiles. Apply the reciprocal interaction and the sheet voltage, then solve the full local ray equations with the same apex and exterior laws. At a fixed point the updated high profiles equal their proposed values. The low equations then agree by uniqueness. GMRES solves this linear residual in kinetic coordinates weighted by the square root of the ray weights. Changing the number of profiles eliminated first changes the preconditioner. All profiles still contribute to the answer.

The factorization avoids constructing a dense current matrix. The standard grid has 50,400 independent weighted ray coefficients after matching closed apices and 441 sheet coefficients. One dense real matrix would occupy 20.7 GB. There is still a dense auxiliary factorization of the original magnetic plus sheet dimension, 2257 for four shells and 3685 for eight. The direct variant also factors the magnetic Gram once. This limits the possible savings. No new physical parameter or evolving state enters the model.

### Validation on the same wave

The independent sectoral-sheet test now measures mutual work using only the current operator. Other tests cover unequal radial intervals, both endpoints, reciprocity, the largest fraction of raw work removed over all currents in a small model, zero-weight probes and equivalence for two choices of preconditioner. Tests with a deliberately insufficient iteration budget require an explicit failure.

Use the preceding degree-16 IGRF grid with maximum order 6. The current calculation includes all 37-bin latitude edges and omits unused rim probes. At four shells the largest relative difference in the central five FAC rows from the existing coupled solution was \(2.09\times10^{-9}\) for shell means and \(5.66\times10^{-9}\) for direct integration. The figures below use direct integration at three Gauss points per intersection. Changes use the finer map as denominator.

| Quantity | 60 s | 10 s | 5 s |
|---|---:|---:|---:|
| Current iterations, four shells | 14 | 36 | 48 |
| Current iterations, eight shells | 15 | 66 | 86 |
| Central five RMS, eight shells (pA/m²) | 27.206 | 9.309 | 6.274 |
| Central five, four to eight shells | 12.80% | 52.11% | 61.12% |
| Central five, six to eight shells | 5.24% | 32.10% | 35.39% |
| Same change (pA/m²) | 1.427 | 2.988 | 2.221 |
| Closed, six to eight shells | 4.31% | 21.85% | 22.03% |
| Driven cap, six to eight shells | 0.040% | 0.134% | 0.425% |

Over the nine current solves the maximum relative kinetic iteration residual was 9.72e-11, the work residual 4.52e-13, the magnetic stationarity residual 3.45e-11 and the apex imbalance 9.01e-15. These test the solved equations. The much larger FAC differences under refinement remain a spatial problem.

### A sensitive test at fixed current

Let \(i_K\) be the solved currents and \(L_K\) the current-space inductance on the K-shell grid. Use the **same current** in both work evaluations. For each period recover the ray currents using \(z\) from the corresponding solve, on a common grid containing only the weighted rays and the 37-bin edges. Keep the free sheet coefficients in the current vector. Form the three by three matrix

\[
 W^{(K)}_{ab} = (i_a,L_K i_b),\qquad a,b\in\{4,6,8\}.
\]

Each column requires one call to `CurrentGreen.inductance`. Multiply each ray linkage by its weight, then take the complex inner product with the test currents and add the sheet term. The maximum relative Hermitian defect was below 2e-15. Each diagonal entry for its own solution agreed with the independently reconstructed magnetic work.

For a test vector \(u\), evaluate \(100[(u,L_Ku)/(u,L_8u)-1]\). The second pair of rows uses the actual direction in which the solution changed. The last two rows use the same eight-shell norm for both solutions and take the square root of the work ratio.

| Relative change or distance | 60 s | 10 s | 5 s |
|---|---:|---:|---:|
| Work of \(i_8\), four vs eight shells | 0.0267% | 0.0430% | 0.0774% |
| Work of \(i_8\), six vs eight shells | 0.0117% | 0.0226% | 0.0322% |
| Work of \(i_4-i_8\), four vs eight shells | 24.05% | 54.69% | 92.58% |
| Work of \(i_6-i_8\), six vs eight shells | 9.28% | 14.80% | 17.34% |
| Distance of \(i_4\) from \(i_8\) relative to \(i_8\) | 0.67% | 1.71% | 1.94% |
| Distance of \(i_6\) from \(i_8\) relative to \(i_8\) | 0.21% | 1.36% | 1.52% |

The total inductive work is dominated by currents common to both solutions. A small change in that work can hide poor resolution of the current directions that distinguish the solutions. The test uses only three solutions and gives no bound on arbitrary currents. Four and eight uniform shells are nested. Six and eight have different interior knots, so their work need not be monotone in every direction.

### Can the cheaper maps reconstruct the finer one?

Fit a complex linear combination of the four- and six-shell FAC maps to the eight-shell values. Do the fit separately for each frequency and region with the same area weights. Even with the target supplied to the fit, the minimum relative residual on the central five rows is 4.15%, 17.29% and 22.95%. This lower bound applies to any two scalar coefficients multiplying those maps, including extrapolation in shell width. It does not exclude a better current basis.

A predictive test is to use the two coarser current solutions as a trial and test space for the eight-shell operator. Let \(V=(i_4,i_6)\), \(f\) be the common drive, and \(D_s\) collect all nonmagnetic terms including the exterior response. At fixed \(s\) the coarse equations give \(D_s i_k=f-sL_k i_k\) when tested against compatible currents. Thus column \(k\) of the two by two projected system is

\[
 V^* f + s V^*(L_8-L_k)i_k,\quad k=4,6.
\]

Use \(V^*f\) as the right hand side. This test needs no eight-shell reference current to compute its two coefficients. Applying them to the two coarse maps left 5.00%, 35.70% and 38.10% differences from the central eight-shell maps. The small space misses important current changes during the fast probes.

The magnetic minimization itself helps explain the sensitivity. With eight shells, the fraction of raw magnetic work left after projection was 96.51%, 96.76% and 95.32% for \(i_8\). For \(i_6-i_8\) only 2.53%, 28.05% and 24.36% remained. The difference contains a much larger fraction of removable gradient work in this representation. This ratio depends on the choice of particular field. It does not establish that the entire weak response is a gauge artefact.

### Cost of current elimination

For the four-shell direct model I timed consecutive solves on the same machine with shared geometry and one BLAS thread. Each method solves on the same active rays and recovers all the probe values afterwards. Include the active-ray selection, factorizations and final state recovery. Exclude initial model assembly and diagnostics. The dense angular calculation took 40.7, 42.5 and 31.6 s. The current calculation took 22.5, 44.1 and 30.3 s. These are single runs with other jobs active. They do not establish a general speedup. The current iteration is useful for examining magnetic work on selected current systems. Changing the order of elimination alone cannot give cheaper spatial convergence.

I would keep the current operator as an independent work and sensitivity diagnostic. A resolution test for weak currents should measure the work of the correction as well as the local FAC itself. Agreement on the total magnetic energy or on the directly driven cap is insufficient to establish the accuracy of the induced equatorial signal.

## Selecting magnetic corrections by unresolved work

### What determines a useful direction?

At a given Laplace point, solve the coupled problem in a smaller space of magnetic potentials. Retain all the sheet variables, cap gradients and line currents. Use the same \(H,B,i\) as in the current operator above. The load left on the full magnetic tests is \(g=H\psi+B i\). It vanishes on the retained tests. For **fixed currents** including the sheet, the change in twice the magnetic energy on adding \(d\) is

\[
 2\,{\rm Re}\,d^*g + d^*H d
 = \|d+H^{-1}g\|_H^2 - g^*H^{-1}g .
\]

The largest possible removal is \(g^*H^{-1}g\). Its direction \(-H^{-1}g\) is orthogonal in magnetic work to the current trial space. This gives a selection rule without access to a fine solution or an FAC map. It uses the physical magnetic Green operator **within the specified fine space**. The identity gives no estimate of loads outside that space.

Factor the sampled metric as \(H=LL^T\). Take the real and imaginary parts of \(L^{-1}g\), keep independent left singular vectors and apply \(L^{-T}\) to them. The result adds at most two real basis functions per step. A singular value below \(10^{-10}\) times the larger one is treated as dependent. Use the same real functions as trials and tests. This preserves the reciprocal magnetic work for a fixed basis. Re-solve the full current feedback after each addition. The coupled response includes Hall and propagation terms, so the two cross blocks are evaluated separately. No assumption of monotone decrease after current feedback is required.

For direct integration, the initial trial matrix embeds the coarse solution into the target quadrature. Interpolate \(u=\sqrt r\,\psi\) at each interior knot using the three parent Green profiles. The normalized source coefficient in each child is the parent's times \(\sqrt{\beta_{\rm child}/\beta_{\rm parent}}\), since the source itself is constant. Copy the radial monopole. This works for unequal subdivisions. Independent dipole assemblies check the work and ray loads for splits into two and four children.

After eliminating the rays, divide the magnetic rows of the coupled equations by \(s\). Evaluate all rows for just the initial columns, factor the projected system once and evaluate additional columns only as selected. Eliminate the initial coefficients from the growing system using that factorization. The largest remaining costs include the full gradient metric and fine ray couplings. The method reduces the number of coupled columns, while still requiring the fine geometry.

### Can this reproduce a specified IGRF solution?

Use the IGRF 2020 geometry and the same incoming order-one wave at \(s=(1+2\pi i)/T\), the Dong TIE-GCM density input and extrapolation, matched cold exterior and three Gauss points per ray and shell intersection. Hold the 24 longitudes, 30 nominal rows, 36 cells, maximum order six and eight profile pairs fixed. Start with degree 12 and four shells (1789 global coefficients). The stopping measure is

\[
 q=\|L^{-1}g\|_2 / \|L^{-1}g_{\rm initial}\|_2 .
\]

The choice \(q\le 10^{-3}\) reduces the removable work to at most a millionth of its initial value. It gives no relative error bound on a local current. At eight shells use the unrestricted current solver at degree 16 and independent dense condensation at degree 20. Differences are norms of the complex FAC over the central five of 37 apex-latitude rows (within 12.16 degrees of the equator), with field-normal area weights. Divide each difference norm by the corresponding reference norm.

| Eight shells | 60 s | 10 s | 5 s |
|---|---:|---:|---:|
| Initial difference from degree 16 | 43.26% | 57.06% | 225.48% |
| Selected directions of 1896 at degree 16 | 22 | 58 | 70 |
| Difference from unrestricted degree 16 | 0.475% | 0.232% | 0.343% |
| Selected directions of 2780 at degree 20 | 26 | 80 | 80 |
| Difference from unrestricted degree 20 | 0.701% | 0.175% | 0.426% |
| Absolute difference at degree 20 (pA/m²) | 0.203 | 0.0132 | 0.0182 |

With only 32 directions, the 10 and 5 s errors at degree 16 were 1.70% and 4.25%. At degree 20 they were 3.55% and 8.49%. These are intermediate checkpoints, without retuning the selection rule.

The relative work imbalance was below \(2\times10^{-15}\) in all six selected solutions. Restricting the degree-20 equations to degree 16 at eight shells reproduced the separate degree-16 solutions within \(3\times10^{-7}\)% in this band. Embedding four shells in eight at degree 20 reproduced an independent four-shell run within \(3\times10^{-5}\)%. These comparisons also check that neither the change in Gauss locations nor the zero-weight map probes can account for the large differences below.

### What changes on refinement?

Use the higher resolution as the denominator in each pair. These are changes in the solution, without an assumption that the finer solution is exact. The degree-18 solution uses the same assembled operator as degree 20 with the higher tests and trials removed.

| Eight shells unless indicated | 60 s | 10 s | 5 s |
|---|---:|---:|---:|
| Central five RMS at degree 20 (pA/m²) | 28.900 | 7.575 | 4.277 |
| Degree 16 to 18 | 25.11% | 45.86% | 149.79% |
| Degree 18 to 20 | 27.15% | 43.81% | 122.40% |
| Degree 16 to 20 | 23.96% | 52.63% | 102.44% |
| Same change (pA/m²) | 6.924 | 3.987 | 4.382 |
| Same change, incident longitude order only | 10.50% | 29.46% | 119.0% |
| Same change, driven cap | 0.148% | 0.438% | 1.789% |
| Four to eight shells at degree 20 | 11.11% | 43.47% | 58.81% |
| Eight to sixteen shells at degree 16 | 15.77% | 35.19% | 87.06% |
| Sixteen shells, tightening q from 1e-3 to 1e-4 | 2.422% | 0.636% | 0.955% |

The central row alone spans 2.43 degrees on either side of the equator. Its field-normal area is just 4.17% of that in the five rows. Here the degree-20 reduction errors are 0.050%, 0.164% and 0.356%. Changing degree from 16 to 20 moves the same row by 7.74%, 34.70% and 99.75%. Its 5 s RMS at degree 20 is 16.79 pA/m², with a difference of 16.75 pA/m². A small area can make a local change look less important in a band average.

To test the incident longitude order, take both signed first Fourier coefficients of the area-weighted currents along each row, dividing by the square root of its area. The sensitivity reaches the driven spatial scale even though the directly driven cap is relatively stable. At five seconds, even summing the five central rows before taking the two coefficients leaves a 62% change between degrees 16 and 20. These diagnostics argue against interpreting all the error as short-wavelength longitude noise.

For sixteen shells start again with four shells, now using four children per parent. The target has 6541 global coefficients. At \(q\le 10^{-4}\) the added counts were 64, 186 and 230 for the three periods. For 5 s, after 100 steps the residual ratio was still 2.36e-4. Reusing the selected directions and refactoring the enlarged system reproduced the coefficient vector to 1.51e-12 relative before the final additions. The continuation used the original residual norm for stopping. The final two rows above compare the eight-shell solution with the tighter solve and the two stopping tolerances with one another. The tolerance comparison is only a sensitivity check. For a separate check at 5 s, condense and solve all 6541 coefficients with the original angular solver. The selected solution differs by 0.111% in the central five rows. The unrestricted eight-to-sixteen change is 87.03%. Restricting the sixteen-shell system back to eight shells, keeping the same Gauss nodes, recovers the separate eight-shell result within 0.00034%. This isolates the effect of the additional radial functions from the change of integration nodes at fixed angular quadrature.

### Cost and scope

With one BLAS thread, geometry and model assembly took about 85, 116 and 188 s for degree 16 with eight shells, degree 20 with eight and degree 16 with sixteen, respectively. After assembly, the selected solves at degree 16 with eight shells took 38, 44 and 49 s including final state recovery. At degree 20 the times were 77, 86 and 107 s. Dense condensation alone at degree 20 took 96, 92 and 96 s. At degree 16 the 10 s case took 62 s for dense condensation. These are single timings under changing machine load, excluding diagnostics and extra checkpoint maps. A large reduction in column count does not guarantee a wall-time saving.

The directions depend on the drive and Laplace point. On the degree-16 eight-shell grid, keep the same starting space and re-solve at 5 s using the 58 directions from 10 s. The central error is 190%. Appending the 22 directions from 60 s gives 207%, compared with 0.343% using the 70 directions selected at 5 s. No reference currents were used for selection. This experiment gives no basis for freezing these directions into a broadband time-domain model.

This is an opt-in way to approximate a specified spatial discretization. It introduces no new physical state, constitutive law, angular filter or boundary condition. The magnetic residual can decide which columns to compute on a specified grid. Establishing physical accuracy still requires varying the test space itself. In particular, using a higher degree on a fixed ray quadrature can confound angular resolution with errors in the sampled work. The tests do not establish convergence, or the physical amplitude of the weak equatorial signal. The MAGE archive below tests a different observable.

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
for case in magnetic magnetic-coarse magnetic-ref magnetic-fine magnetic-summary
do
    python -m experiments.gap_native.igrf_sweep "$case"
done
for k in 0 4 6
do
    python -m experiments.gap_native.igrf_sweep shells --shells "$k"
done
for k in 4 6
do
    python -m experiments.gap_native.igrf_sweep shells --graded --shells "$k"
done
python -m experiments.gap_native.igrf_sweep shells --shells 4 --grid 24 42 48 12 6 8
python -m experiments.gap_native.igrf_sweep shells --shells 4 --grid 48 30 36 12 6 8
python -m experiments.gap_native.igrf_sweep shell-summary
for k in 2 3 4 6
do
    python -m experiments.gap_native.igrf_sweep shells --shells "$k" --quadrature 3
done
python -m experiments.gap_native.igrf_sweep shells --shells 4 --quadrature 5 --grid 24 30 36 12 6 8
python -m experiments.gap_native.igrf_sweep shells --shells 4 --quadrature 3 --grid 24 42 48 12 6 8
python -m experiments.gap_native.igrf_sweep shells --shells 4 --quadrature 3 --grid 48 30 36 12 6 8
python -m experiments.gap_native.igrf_sweep shells --shells 4 --quadrature 3 --grid 24 30 36 20 6 8
python -m experiments.gap_native.igrf_sweep direct-summary
python -m experiments.gap_native.igrf_sweep currents --shells 4
for k in 4 8
do
    python -m experiments.gap_native.igrf_sweep currents --shells "$k" --quadrature 3
done
python -m experiments.gap_native.igrf_sweep adaptive --shells 8 --quadrature 3
python -m experiments.gap_native.igrf_sweep adaptive --shells 8 --quadrature 3 --grid 24 30 36 20 6 8
python -m experiments.gap_native.igrf_sweep shells --shells 8 --quadrature 3 --grid 24 30 36 20 6 8
python -m experiments.gap_native.igrf_sweep adaptive --shells 16 --quadrature 3 --stride 4 --rtol 1e-4
python -m experiments.gap_native.igrf_sweep adaptive-summary
python -m pytest -q --data-source fallback --backend numpy tests/test_gap_adaptive_magnetic.py
python -m experiments.gap_native.mage_lateral_budget
python -m experiments.gap_native.mage_validation
python -m pytest -q --data-source fallback tests/test_gap_surface_modes.py tests/test_gap_weak_fold.py tests/test_gap_weak_response.py tests/test_gap_mage_validation.py
~~~

The shell runs write to `output/gap-radial-2026-12-28`. Zero selects the polynomial control. The six grid numbers set longitudes, nominal rows, cells per leg, maximum degree, maximum order and line profiles. Each run solves three Laplace points. The shell sweep writes four responses per point. The current and adaptive runs each write one. The adaptive run saves the selected directions and the history of step, rank, relative magnetic residual and elapsed seconds. It raises an error if the requested tolerance is missed after 160 steps. The summary compares the resulting maps with the independent solutions above.

The magnetic studies write maps and `caps.npz` to `output/gap-green-2026-12-28`. Run one grid at a time to limit memory. The command `magnetic` includes the direct field and radial diagnostics for the main grid. The separate cap integration check at 60 rows and 72 cells used the stored degree-16 coefficients with the cap rays rebuilt on that finer grid. The `magnetic-fine` command instead re-solves the smaller core.

The first archive command produces budget.npy and budget-inputs.npz for the second. The optional arguments surface_modes and trace_modes belong to experiments.gap_native.global_induction.assemble. The regular Simulation path is unchanged by this study.

The two earlier sweeps share one angular assembly per grid. The 48-longitude calculation condenses 320 columns at a time, then reconstructs each solution by applying its combined load on the rays. This retains all cap interactions. The 24-longitude control stores the complete ray responses. The files in `igrf-angular` contain the raw reciprocal field and the corrected field for the order comparisons. Run `gradients` after `sphere`. The `full-summary` command reads both grids. In other experiments, pass the map from `closed_trace_correction(model, even)` to `current_trace` with the optional `correction` keyword. The even columns come from `stream_coordinates` for the assembled sheet.
