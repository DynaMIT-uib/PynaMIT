# Sudden commencement on 24 October 2011

**Use the currents to calculate the ground field. Keep stiff inductive mapping as the baseline for minute means.** The two interior models give almost identical minute errors once the magnetic observation is calculated consistently. The earlier apparent advantage of the stiff solution depended on how the field was measured. Travel times and rapid waveforms remain sensitive to inertia and the assumed exterior.

[Amplitude and ground validation](SC_AMPLITUDE.md) adds native MAGE, layered Earth and conductance controls. Earth induction improves minute changes. Most of the remaining mean-square shortfall is above 60° magnetic latitude. The rapid signed traces and vertical response remain unreliable.

## A magnetic observation independent of the solver basis

The variable used to minimize magnetic energy is a poor way to measure a small local field when only part of its angular spectrum is represented. In particular, the free sheet stream has fine latitude structure. Reading out the full stream plus a coarse potential can omit much of the compensating field from the current system. Increasing the angular degree then changes both the solved currents and which cancellations are possible.

Instead use the reciprocal magnetic moment already available in [surface_modes.py](surface_modes.py). For each Schmidt harmonic test with $r^n Y_{nm}$ below the sheet and $r^{-n-1}Y_{nm}$ above, with positions in units of $R_I$. This test is continuous. Its Dirichlet integral over all space is $(2n+1)\int Y_{nm}^2 d\Omega=4\pi$. Magnetic stationarity against this test gives the regular interior potential coefficient

$$
 c_{nm}=\frac{n+1}{2n+1}\,\chi_{nm}
 +\frac{1}{4\pi}\int_{\rm plasma}(R_I h_p)\cdot
 \nabla(r^{-n-1}Y_{nm})\,d^3x.
$$

Here $h_p$ is the particular field of the solved line currents. Include both legs of every closed line and both caps. The first term follows by subtracting the interior test work $n\chi_{nm}/(2n+1)$ from the sheet coefficient. The ground radial field is $-\mu_0 n c_{nm}(R_E/R_I)^{n-1}/R_I$. This linear observation costs a precomputed matrix per geometry and a contraction per frequency. It changes no current, load or model variable. The line integral still uses cell midpoints.

### Matched comparison

Use the revised MAGE forcing below, identical currents for each pair of observations, the spacecraft clock offset of +45 s and an insulating Earth. Keep the same geographic degree 48 and order 11 in **both** outputs. Eleven is the largest order below Nyquist on 24 longitudes. This limit alone cannot guarantee good quadrature on a deformed grid. Use the same 107 definitive and 43 one-second stations. All entries are in nT/s.

| Stiff solution | Minute RMSE from potential | Minute RMSE from currents | 20 s RMSE from potential | 20 s RMSE from currents |
|---|---:|---:|---:|---:|
| 6/4 | 0.607 | 0.495 | 1.312 | 1.023 |
| 8/5 | 0.594 | 0.491 | 1.263 | 1.014 |
| 10/6 | 0.582 | 0.490 | 1.238 | 1.006 |
| 12/7 | 0.581 | 0.490 | 1.223 | 1.000 |

At 6/4 the new observation lowers the error at 81 of 107 and 39 of 43 sites. The normalized dot product with observed minute changes increases from 0.478 to 0.811. The predicted RMS is only 0.234 against 0.666 measured. For 20 s the corresponding amplitudes are 0.538 and 1.286. The model underestimates both signals. At the 64 stations outside the one-second set, minute error falls from 0.544 to 0.454. No station data enter the solve.

| Change of solve degree/order | Minute spread from potential | Minute spread from currents | 20 s spread from potential | 20 s spread from currents |
|---|---:|---:|---:|---:|
| 6/4 to 8/5 | 0.1748 | 0.0254 | 0.3891 | 0.1439 |
| 8/5 to 10/6 | 0.1192 | 0.0185 | 0.2691 | 0.1029 |
| 10/6 to 12/7 | 0.0637 | 0.0111 | 0.1817 | 0.0617 |
| 12/7 to 16/8, keeping sheet order 7 | 0.1689 | 0.0073 | 0.3314 | 0.0638 |

Spread measures RMS differences of the signed predictions. Even the new 20 s spread stops falling in the last comparison. Doubling the 6/4 ray quadrature from 18 × 24 to 36 × 48 moves the new minute predictions by 0.0282 and the rapid ones by 0.1344. This includes sampling the local MAGE forcing on the finer rays, holding the continuation quadrature fixed. Raising the observation order from 11 to 23 on that finer grid moves them by 0.0055 and 0.0316. Changing the output degree from 48 to 24 on the compact grid moves them by 0.0393 and 0.1524. Angular convergence of the coupled solve at fixed observation resolution is only one part of the error.

### Inertia and the exterior

On the 6/4 grid, stiff and two-profile minute errors are 0.4954 and 0.4946. At 10/6 they are 0.4899 and 0.4891. At the 64 other stations they agree to 0.0004 at both resolutions. The inertia effect on the signed minute traces is 0.0189 and 0.0192, smaller than the ray refinement change. At 20 s the corresponding effects are 0.299 and 0.255. Inertia increases the rapid errors by 0.015 and 0.012. Suppressing the shear return at 6/4 changes minute predictions by 0.0278 for stiff lines and 0.0449 with inertia. The rapid changes are 0.119 and 0.186. Neither the small error difference nor this single event determines which return law is physical.

Halving the time step from 5 to 2.5 s changes the minute traces by 0.00069 and 0.00111 for stiff and inertial interiors. The 20 s differences change by 0.154 and 0.112. Their aggregate errors change little. Do not infer resolved rapid waveforms from an apparently stable error score.

### Optional reduction during the solve

For a more resolved calculation, retain the full radial space through degree/order 6/4. For every additional harmonic retain just its reciprocal test. In log radius $z$ the direct shell variable is $u=\sqrt r\,\psi$. The nodal values $u_j=\exp[-(n+1/2)z_j]$ with zero bubbles represent the decaying solution exactly between nodes. Use the same real restriction on both sides of the magnetic work and on its ray couplings. All sheet, cap and radial monopole coordinates remain. High-degree volume sources can require other radial functions, so this is an approximation to their **feedback**.

At 12/7 with two shells this reduces the global solve from 1,411 to 1,027 coefficients. The change relative to all radial functions is 0.0030 for minute means and 0.0757 for 20 s. At 16/8 with sheet order seven the corresponding counts are 1,801 and 1,105 and changes are 0.0042 and 0.0731. This projection still assembles the full geometry once. Use it for minute responses with a refinement check. Neither approximation establishes local FAC convergence.

In a paired timing check on one CPU thread, the median time for a frequency including work diagnostics and field recovery fell from 1.542 to 0.955 s. Field recovery alone took about 0.010 s in either case. We alternated the solve order at six contour indices (0, 5, 15, 35, 65, 96). The shared chart and assembly took 28.7 s and the restriction took 0.011 s. These are local timings. The 97-frequency reduced 12/7 run closed work to $4.5\times10^{-14}$ relative. Reconstructing the same harmonics from saved currents on the matched IGRF chart agreed within $1.2\times10^{-11}$ nT.

### Reproduction

Use the magnetic input extraction in the next section. For the matched comparisons repeat with the desired degree, order and profile count. At positive profile count also pass the frozen TIE-GCM snapshot as shown below. The 16/8 control fixes the sheet order by restricting the stream to its first seven Fourier orders and the mean. The full trial trace is returned for auditing. Apply the same order mask before scoring it. Omitting both `trace_modes` and `core` preserves the previous replay.

~~~python
from experiments.gap_native.sc_replay import assemble, conductances, discretization, replay

model = assemble(
    chart, **discretization(12, 7), trace_modes=(48, 11),
    order=0, speed=0, conductance=conductances(tie),
)
full = replay(model, TIMES, v, i)
reduced = replay(model, TIMES, v, i, core=(6, 4))
mask = np.asarray(model["space"]["interior_basis"].m) <= 11
trial = dict(full, br=full["trial_br"] * mask)
~~~

The sections below record earlier controls with the full degree-48 potential output. Use the reciprocal comparison above for the current assessment of inertia and angular resolution.

## Revised boundary forcing and earlier potential results

The magnetic reference should reproduce the field of the exterior sources inside the cut. This gives a test independent of the ionosphere. It also explains why minimizing a local normal-field error can give a misleading answer for a shaped surface.

Use the full surface tangents as columns of $X$, outward area vector $N$ and unit normal $n$. Preserve MAGE's tangential electric field and permit the normal component to change to enforce ideality along the model line $t$. Where $n\cdot t\ne0$ the completed field is $E-n(E\cdot t)/(n\cdot t)$. Multiplying by $X^T$ eliminates the correction exactly, so there is no division near grazing. The reference pair then satisfies

$$
V_0=-X^T E,\qquad XI_0=N\times(\delta B-B_{\rm vac})/\mu_0,
\qquad V_0^T I_0=N\cdot[E\times(\delta B-B_{\rm vac})]/\mu_0.
$$

This preserves power across the jump. Projecting E perpendicular to the new background before taking the surface trace changes tangential E when the simulation and model fields differ. Correcting that alone moves the stiff minute predictions by 0.0046 nT/s.

Write $B_{\rm vac}=-\nabla u$ in the source-free exterior. Green's identity with a decaying harmonic test $v$ gives

$$
\int_{\rm ext}\nabla v\cdot\nabla u\,d^3x
=\int_S v B_{\rm vac}\cdot n\,dS
=\int_S v\,\delta B\cdot n\,dS.
$$

The exterior domain has outward normal $-n$ on its inner boundary. The last imposes the measured normal flux weakly. For a degree $l$ field column $M$ its potential is $x\cdot M/(l+1)$. This gives a small dense solve with the same harmonics as before. Its symmetric part must have positive energy. Use the same discrete flux matrix on both sides so any resolved decaying field produces zero jump even with inexact quadrature. Integrate both caps together at 36 rows by 24 longitudes each, then evaluate at the 18 by 24 solver points. No new dynamical variables or fitted parameters enter.

### Direct check of the exterior field

Extend the measured field by zero inside the cut. The surface distributions in its curl and divergence are $n\times\delta B$ and $n\cdot\delta B$. At an interior point $x$ the field of the exterior volume currents must cancel their contributions. With $R=y-x$ this gives

$$
 B_{\rm ext}(x)=\int_S
 \frac{(n\times\delta B)\times R+(n\cdot\delta B)R}{4\pi |R|^3}\,dS_y .
$$

A decaying exterior vacuum field contributes zero to this integral. Subtracting it therefore leaves the tangential jump alone when normal fields match. The remaining flux error is tested against a smooth kernel at ground level. This is why weak flux accuracy matters. The check assumes a solenoidal field, quasistatic Ampère law and decay at infinity. It uses the same MAGE data and cannot establish the accuracy of MAGE itself. **Never add this field to the coupled ground prediction.**

Compare successive 10 s increments over all 61 frames. Use a separate 54 by 72 grid per cap for the full-trace integral at the 107 station locations and for evaluating the first two rows of the table. The last two rows compare signed horizontal fields against that integral. All ratios are norms of differences divided by the reference norm.

| Degree-eight diagnostic | Original least squares | Weak flux |
|---|---:|---:|
| Pointwise normal-field residual, area weighted | 78.68% | 90.33% |
| Flux moments of degrees one through three | 37.25% | 2.38% |
| Exterior field from jump integrated on the dense grid | 12.66% | 0.81% |
| Exterior field from jump integrated on the solver grid | 13.19% | 2.64% |

Divide each flux moment by the square root of the corresponding diagonal magnetic energy before forming the norm. The dense full-trace horizontal rate has RMS 0.0661 nT/s. Even integrating the full trace on the solver grid gives 2.70% discrepancy. In contrast, a uniform Cartesian input alone leaves a 57.5% local residual in the degree-eight least-squares fit on this shaped cut. The large local error warrants caution about local forcing. Passing the exterior-field test says little about the ionospheric response to it.

### Observed ground changes

Keep the original +45 s spacecraft clock, TIE-GCM sheet, return prescription, five-second integration step and insulating Earth. Compare signed north and east differences at the original stations. The first column uses four successive minute-mean changes at 107 sites. The other two use overlapping centered differences at 43 sites. Entries are horizontal vector RMSE in nT/s.

| Model | Minute means | 60 s | 20 s |
|---|---:|---:|---:|
| Zero change | 0.666 | 0.964 | 1.286 |
| Stiff | 0.610 | 0.880 | 1.320 |
| Two profiles | 0.625 | 0.903 | 1.433 |
| Stiff, no shear return | 0.611 | 0.877 | 1.304 |
| Two profiles, no shear return | 0.625 | 0.897 | 1.362 |
| Stiff, angular 8/5 | 0.597 | 0.872 | 1.274 |
| Two profiles, angular 8/5 | 0.614 | 0.897 | 1.381 |
| Stiff, angular 10/6 | 0.585 | 0.868 | 1.250 |
| Two profiles, angular 10/6 | 0.600 | 0.894 | 1.354 |
| Stiff, angular 12/7 | 0.582 | 0.862 | 1.231 |

The earlier stiff minute error was 0.563 nT/s. Improved exterior-field accuracy worsens the coupled fit. At 6/4 the revised stiff solution beats two profiles at 76 of 107 sites for minute means and 42 of 43 for 20 s differences. Omitting any one site leaves a minute advantage of 0.013–0.017 nT/s. At 20 s both 6/4 runs lose to zero change. Refining to 12/7 gives the stiff case 8.4% less mean squared vector error than zero change. A single event cannot identify a unique return law or exclude real propagation delays.

The following are RMS changes **between predictions** in nT/s, including all ground harmonics through degree 48 unless indicated. Degree four restricts only the synthesized response. It was selected for the broad-field test before this replay.

| Change | Minute means | 20 s | Minute means through degree 4 |
|---|---:|---:|---:|
| Stiff to two profiles | 0.0632 | 0.734 | 0.0038 |
| Remove shear return, stiff | 0.0704 | 0.258 | 0.0116 |
| Remove shear return, two profiles | 0.1274 | 0.558 | 0.0144 |
| Magnetic quadrature 36 × 24 to 54 × 72, stiff | 0.0009 | 0.010 | 0.0001 |
| Magnetic continuation degree 8 to 11, stiff | 0.0310 | 0.126 | 0.0006 |
| Solver rows 18 to 36, stiff | 0.0494 | 0.233 | 0.0042 |
| Angular 6/4 to 8/4, stiff | 0.1670 | 0.344 | 0.0025 |
| Angular 6/4 to 6/5, stiff | 0.0636 | 0.190 | 0.0028 |
| Angular 6/4 to 8/5, stiff | 0.1750 | 0.390 | 0.0035 |
| Angular 6/4 to 8/5, two profiles | 0.1828 | 0.460 | 0.0039 |
| Angular 8/5 to 10/6, stiff | 0.1191 | 0.276 | 0.0024 |
| Angular 8/5 to 10/6, two profiles | 0.1233 | 0.290 | 0.0025 |
| Angular 10/6 to 12/7, stiff | 0.0642 | 0.185 | 0.0011 |

The paired inertia effect is more stable than either waveform. Its minute RMS at 6/4, 8/5 and 10/6 is 0.0632, 0.0627 and 0.0618 nT/s. Differencing the signed inertia effects between resolutions gives 0.0161 and 0.0118 nT/s. The corresponding 20 s differences are 0.294 and 0.208 nT/s. In the broad minute response the last stiff refinement changes 0.0011 nT/s against a modeled amplitude of 0.153 nT/s. This checks angular resolution only.

The two numbers in an angular setting denote maximum degree and maximum azimuthal order. The degree-only change adds geographic magnetic modes at fixed sheet basis. Increasing order also changes the sheet space. Even with essentially unchanged network RMSE, different exterior loads can give different station vectors. Use the stiff case for broad minute signals. Keep inertia for questions involving travel times. Treat local waveforms and rapid transients as unresolved.

The four direct replays at 6/4 with and without shear return had maximum relative work error below $5.4\times10^{-14}$ across 97 frequencies. For the resolution sweep we reused the matrix for multiple forcing vectors at fixed frequency and model. Against direct replays the maximum difference in ground coefficients was below $2.0\times10^{-11}$ nT for both interior orders.

### Reproduce the surface check

Use a fresh output folder for the revised forcing. The original study and clock conventions are retained below. The following checks the jump against the independent surface integral without solving for the ionosphere.

~~~python
from pathlib import Path
import numpy as np
from experiments.gap_native.sc_ground import definitive, incident_horizontal, rms
from experiments.gap_native.sc_replay import EPOCH, TIMES, background, continuation, dong_fields, terminals

archive = Path.home() / "Gamera_Dong"
coords = definitive(Path.home() / "mag2011")["coords"]
chart = background("igrf", 24, epoch=EPOCH)
solver = terminals(chart)
quad = terminals(chart, 36)
dense = terminals(background("igrf", 72, epoch=EPOCH), 54)
points = np.vstack([m.xyz for m in (solver, quad, dense)])
fields, e = dong_fields(points, TIMES, archive)
db, source, check = np.split(fields, np.cumsum([len(solver.xyz), len(quad.xyz)]), axis=1)
direct = incident_horizontal(coords, dense, check)
for mesh, data in [(solver, db), (dense, check)]:
    fit, _ = continuation(quad, source, mesh.xyz, 8)
    jump = incident_horizontal(coords, mesh, data, vacuum=fit)
    print(rms(np.diff(jump - direct)) / rms(np.diff(direct)))
~~~

For additional resolution pairs, use the following with the same archive and fields. For the magnetic quadrature control use `(dense, check)` instead of `(quad, source)`. To double the solver rows set `rows=36` in `discretization` and use the corresponding terminal points and fields in `reference`.

~~~python
from experiments.gap_native.sc_replay import (
    assemble, conductances, discretization, reference, replay, tie_snapshot,
)

tie = next(archive.glob("11OcA_sech_tie*nc"))
electric = e[:, :len(solver.xyz)]
v, i, _ = reference(solver, db, electric, quadrature=(quad, source))
for degree, order, profiles in [(6,4,0), (6,5,0), (8,4,0), (8,5,0), (10,5,0), (10,6,0),
                                (12,7,0), (6,4,2), (8,5,2), (10,6,2)]:
    model = assemble(
        chart, **discretization(degree, order), order=profiles, speed=0,
        conductance=conductances(tie),
        snapshot=tie_snapshot(tie, index=149) if profiles else None,
    )
    result = replay(model, TIMES, v, i)
    np.savez(f"angular_{degree}_{order}_{profiles}.npz", **result)
~~~

## Original least-squares replay

The following results apply to [the archived calculation at 59e0857b](https://github.com/DynaMIT-uib/PynaMIT/blob/59e0857b3fb90ec2865e4944f10fdcf58f500515/experiments/gap_native/sc_replay.py). Its degree-eight reference uses the original voltage and local magnetic fit. Use this revision of the code to reproduce these historical numbers. The revised replay above retains the same data, clock, conductances and scoring rules.

### Ground comparison

Use an identical clock for all modeled quantities. The existing spacecraft comparisons put the initial MAGE compression 40 s early at THEMIS E and 50 s early at GOES 15. Shift the simulation by their midpoint, +45 s, without fitting station lags, amplitudes or polarities. This is one retrospective event. No stations enter the forward calculation.

All entries are horizontal vector RMS in nT/s. Compute north and east errors separately, sum their squares, then average over times and stations. The zero-change predictor has error equal to the observed RMS. The final column measures the RMS difference between predictions. The primary calculation uses the field above an insulating Earth.

| Data and observable | Observed RMS | Stiff error | Two-profile error | Prediction difference |
|---|---:|---:|---:|---:|
| 107 definitive stations, successive minute means | 0.666 | 0.563 | 0.571 | 0.045 |
| 64 of these outside the one-second network | 0.571 | 0.506 | 0.512 | 0.024 |
| 43 one-second stations, 60 s centered differences | 0.964 | 0.812 | 0.822 | 0.197 |
| Same 43, 20 s centered differences | 1.286 | 1.233 | 1.287 | 0.599 |

The definitive comparison uses four differences from 18:29 to 18:33 UTC. Apply the 19-point INTERMAGNET filter on a 5 s grid to the predictions before differencing. For the second records evaluate centered rates every second from 18:30 through 18:33. These overlapping times are correlated. The two one-minute observables have different filters and station coverage.

The measured 20 s network RMS peaks at 1.966 nT/s at 18:31:32. Stiff and two-profile peaks are 1.774 and 1.936 at 18:31:20. The signed alignments are only 0.429 and 0.402. The two-profile solution nearly matches the peak magnitude yet explains essentially none of the squared vector change relative to zero. The stiff solution has smaller error at 38 of 43 sites. Removing any one station leaves its advantage between 0.048 and 0.059 nT/s. Excluding SBA, CBB, IQA and RES together gives errors 0.944 and 1.006 against a measured RMS of 0.763. Both models then fail the zero-change comparison.

| Model delay | Raw UTC | +30 s | +40 s | +45 s | +50 s |
|---|---:|---:|---:|---:|---:|
| Stiff, 20 s rate error | 1.661 | 1.286 | 1.235 | 1.233 | 1.243 |
| Two profiles, 20 s rate error | 1.702 | 1.327 | 1.291 | 1.287 | 1.293 |
| Stiff, definitive error | 0.757 | 0.590 | 0.566 | 0.563 | 0.564 |
| Two profiles, definitive error | 0.759 | 0.594 | 0.573 | 0.571 | 0.572 |

### What changes the answer?

Hold the MAGE reference voltage and current fixed as the incremental load changes. Use two profiles with outgoing fast modes, the residual shear delay and a terminal speed of 1,000 km/s as the reference. The speed sets both the local impedance and the fast response. The prescribed shear travel time stays fixed in the speed sweep. Suppressing all returning shear waves is a stress test that also changes connectivity near grazing. The shear-only case applies the shear prescription to both polarizations.

| Change from reference | Definitive spread | Definitive error | 20 s spread | 20 s error |
|---|---:|---:|---:|---:|
| No change | 0 | 0.571 | 0 | 1.287 |
| Stiff interior | 0.045 | 0.563 | 0.599 | 1.233 |
| Four profiles | 0.001 | 0.571 | 0.053 | 1.283 |
| No returning shear | 0.090 | 0.569 | 0.433 | 1.242 |
| Shear only | 0.078 | 0.583 | 0.599 | 1.247 |
| Terminal speed 500 km/s | 0.076 | 0.580 | 0.791 | 1.326 |
| Terminal speed 2,000 km/s | 0.030 | 0.564 | 0.459 | 1.244 |
| Magnetic continuation degree 8 to 11 | 0.064 | 0.589 | 0.190 | 1.362 |
| Interior angular degree/order 6/4 to 8/5 | 0.135 | 0.562 | 0.381 | 1.253 |
| Integration step 5 to 2.5 s | 0.002 | 0.571 | 0.259 | 1.290 |

The definitive response to interior inertia has a stable RMS magnitude. Its RMS is 0.0449, 0.0445 and 0.0444 on the main, finer angular and half-step grids. The vector difference between the inertia effects at the two time steps is 0.0017. For the 20 s rate it is **0.448**. The rapid spatial pattern is unresolved even when aggregate scores look stable. On the finer angular grid the stiff and finite-mass definitive errors are 0.553 and 0.562. With no shear return the corresponding errors are 0.563 and 0.569.

Changing to constant Pedersen and Hall conductances of 5 and 8 S moves the two-profile 20 s predictions by 0.989 nT/s. With that sheet, doubling the residual delay moves them by 0.447. A separate local check using the existing layered Earth postprocessor on the event sheet gives definitive errors 0.555 and 0.572 for the Québec profile and 0.613 and 0.637 for British Columbia. These one-dimensional responses are applied globally with the ionospheric currents fixed. They test sensitivity to the observing model and omit electromagnetic feedback to the ionosphere.

### What enters the calculation?

* Sample the Dong GAMERA volume every 10 s from 18:25 to 18:35 at 864 points on the matched IGRF surface. Use event epoch 2011.813, nominal junction 2.98 Earth radii, overlap ending at 4 and the [reduced discretization](INDUCTIVE_VALIDATION.md). Subtract the stored split field before interpolation. Restore the analytic simulation dipole for the ideal electric field $-\mathbf v\times\mathbf B$. Rotate vectors from SM into geographic axes. This uses the archived fluid velocity, with no added frame velocity. The 48 samples requiring interpolation across the SM axis all occur after the score window.
* Freeze TIE-GCM conductances and the lower density input at 18:25. Use the existing column integrals, 2 and 1 S floors, the filled upper-density scenario and zero wind perturbation. The driver still contains the original MAGE dynamics, including its Boris correction. The speed sweep does not remove that correction.
* On the shaped cut let $X$ contain the two surface tangents, $D$ their projection perpendicular to the model line and $N$ the outward area vector per label area. Form $V_0=-D^\mathsf{T}E$ and $XI_0=N\times(\delta B-B_{\rm vac})/\mu_0$. Fit the decaying potential field to the normal perturbation by area-weighted least squares. Its residual in successive normal-field increments over the extraction interval is **77.6%** at degree eight and **69.1%** at eleven. Treat the inferred current as approximate. For the three first moments of Faraday's law, $\int x_i\partial_t B_n\,dS=\int(E\times n)_i\,dS$, the relative discrepancy is 17.0% with raw E and 17.1% after transverse projection during 18:30–18:33. This checks only the largest spatial moments.
* Solve $V-V_0=Z_{\rm ext}(s)(I-I_0)$ for changes relative to the first frame. The exterior field enters through the jump. Adding a direct MAGE ground trace would count part of it twice. Keep whole-line induction even at zero interior mass. The exterior retains its own propagation physics in both cases. This single coupled MAGE trajectory cannot identify how the real exterior responds to an independent ionospheric perturbation.
* Use trapezoidal convolution quadrature with linearly interpolated input, a 960 s padded period and exponential damping 8 across that period. Synthesize all returned geographic ground harmonics through degree 48 at WGS84 stations. The ground synthesis degree is distinct from the angular trial degree. Across 22 runs the maximum relative frequency-domain work residual is below $1.1\times10^{-13}$. Work balance does not guarantee spatial convergence.

## Reproduction of the event scores

Use a fresh output directory per scenario. The local MAGE, definitive October 2011 IAF files and IAGA one-second records are required. The optional layered check uses the earlier local Dong analysis. The commands below run the study with no Earth induction. The current code uses weak flux matching. For the historical tables use the archived version above.

~~~python
from pathlib import Path
import numpy as np
from experiments.gap_native.sc_replay import study
from experiments.gap_native.sc_ground import compare, definitive, minute_rates, observations, rms

root = Path("output/gap-sc-weak-flux")
iaf = Path.home() / "mag2011"
sec = observations(iaf, Path("notebooks/mag_data"))
means = definitive(iaf)
extra = ~np.isin(means["codes"], sec["codes"])
for label in ("tie", "uniform"):
    folder = root / label
    study(Path.home() / "Gamera_Dong", folder, uniform=label == "uniform")
    runs = {p.stem: dict(np.load(p)) for p in folder.glob("*.npz")}
    for width in (20, 60):
        scores, traces = compare(sec, runs, width=width)
        print(label, width, scores["45/180"])
    rates = minute_rates(means, runs)
    for key in runs:
        error = rates[key] - rates["observed"]
        print(key, rms(error), rms(error[extra]), rms(rates[key] - rates["2"]))
~~~
