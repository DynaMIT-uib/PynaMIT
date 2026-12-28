# Sudden commencement on 24 October 2011

**Keep stiff inductive mapping as the baseline for minute means.** In this event, resolving interior plasma inertia changes the traces but does not improve the signed ground comparison. Preserve the finite-mass option for travel times and fast waves. The remaining exterior response, spatial resolution and sheet conductances all matter. The fit is too weak to infer which exterior the magnetosphere actually has.

## Ground comparison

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

## What changes the answer?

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

## What enters the calculation?

* Sample the Dong GAMERA volume every 10 s from 18:25 to 18:35 at 864 points on the matched IGRF surface. Use event epoch 2011.813, nominal junction 2.98 Earth radii, overlap ending at 4 and the [reduced discretization](INDUCTIVE_VALIDATION.md). Subtract the stored split field before interpolation. Restore the analytic simulation dipole for the ideal electric field $-\mathbf v\times\mathbf B$. Rotate vectors from SM into geographic axes. This uses the archived fluid velocity, with no added frame velocity. The 48 samples requiring interpolation across the SM axis all occur after the score window.
* Freeze TIE-GCM conductances and the lower density input at 18:25. Use the existing column integrals, 2 and 1 S floors, the filled upper-density scenario and zero wind perturbation. The driver still contains the original MAGE dynamics, including its Boris correction. The speed sweep does not remove that correction.
* On the shaped cut let $X$ contain the two surface tangents, $D$ their projection perpendicular to the model line and $N$ the outward area vector per label area. Form $V_0=-D^\mathsf{T}E$ and $XI_0=N\times(\delta B-B_{\rm vac})/\mu_0$. Fit the decaying potential field to the normal perturbation by area-weighted least squares. Its residual in successive normal-field increments over the extraction interval is **77.6%** at degree eight and **69.1%** at eleven. Treat the inferred current as approximate. For the three first moments of Faraday's law, $\int x_i\partial_t B_n\,dS=\int(E\times n)_i\,dS$, the relative discrepancy is 17.0% with raw E and 17.1% after transverse projection during 18:30–18:33. This checks only the largest spatial moments.
* Solve $V-V_0=Z_{\rm ext}(s)(I-I_0)$ for changes relative to the first frame. The exterior field enters through the jump. Adding a direct MAGE ground trace would count part of it twice. Keep whole-line induction even at zero interior mass. The exterior retains its own propagation physics in both cases. This single coupled MAGE trajectory cannot identify how the real exterior responds to an independent ionospheric perturbation.
* Use trapezoidal convolution quadrature with linearly interpolated input, a 960 s padded period and exponential damping 8 across that period. Synthesize all returned geographic ground harmonics through degree 48 at WGS84 stations. The ground synthesis degree is distinct from the angular trial degree. Across 22 runs the maximum relative frequency-domain work residual is below $1.1\times10^{-13}$. Work balance does not guarantee spatial convergence.

## Reproduction

Use a fresh output directory per scenario. The local MAGE, definitive October 2011 IAF files and IAGA one-second records are required. The optional layered check uses the earlier local Dong analysis. The commands below reproduce the main tables with no Earth induction.

~~~python
from pathlib import Path
import numpy as np
from experiments.gap_native.sc_replay import study
from experiments.gap_native.sc_ground import compare, definitive, minute_rates, observations, rms

root = Path("output/gap-sc-2026-12-28")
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
