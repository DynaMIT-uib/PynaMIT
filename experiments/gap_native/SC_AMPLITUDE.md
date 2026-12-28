# What sets the ground amplitude on 24 October 2011?

**Correction for the archived ground product.** The MAGE rows below preserve what was in storm2.deltab.h5. The [paired ground test and source audit](SC_PAIRED.md) found that this historical CHIMP configuration effectively suppressed the direct magnetospheric contribution. Restoring it from the archived volume currents changes the MAGE + BC minute RMSE from 0.444 to 0.419 nT/s. The reduced predictions already include exterior forcing.

**Use the stiff inductive solution with a layered Earth observation for minute changes.** In this event, Earth induction explains 30.4–37.5% of the missing horizontal RMS at fixed currents. Switching between the archived conductance maps has a much smaller effect, as does allowing the induced field to act back on the currents. The largest discrepancy also appears in the parent MAGE calculation. A single amplitude factor would overcorrect the rapid response at lower latitudes.

The [Alaska resolution test](SC_AURORA.md) separates the strength of the disturbance from its spatial contrast, verifies the native FAC sampling and tests how much concentrating the same current could change the signal.

## Ground test

Keep the [replay](SC_REPLAY.md) geometry, 2011 IGRF, 6/4 magnetic solve, 48/11 current moments, 18:25 UTC TIE-GCM sheet, exterior and +45 s spacecraft clock. Compare signed geographic north and east changes at the same stations and times. Use four differences of five definitive filtered minute means from 18:29 through 18:33, and centered 20 s changes at 181 one-second centers from 18:30 through 18:33. The latter overlap heavily. RMS means the square root of the average **squared vector length** over sites and times. RMSE applies the same operation to prediction minus observation. Station observations enter only in the comparison.

| Horizontal field, nT/s | Minute RMS, 107 sites | Minute RMSE | 20 s RMS, 43 sites | 20 s RMSE |
|---|---:|---:|---:|---:|
| Observed | 0.666 | | 1.286 | |
| MAGE CHIMP, direct | 0.222 | 0.516 | 0.580 | 1.071 |
| MAGE radial field, continued to sites | 0.213 | 0.518 | 0.559 | 1.054 |
| MAGE radial field + BC | 0.373 | 0.444 | 1.000 | 1.067 |
| Reduced, insulating | 0.234 | 0.495 | 0.538 | 1.023 |
| Reduced + Québec | 0.365 | 0.427 | 0.865 | 0.977 |
| Reduced + BC | 0.396 | 0.410 | 0.949 | 0.984 |
| Reduced + perfect sphere | 0.412 | 0.403 | 0.986 | 0.991 |
| Re-solve with Québec feedback | 0.381 | 0.432 | 0.881 | 0.986 |
| Re-solve with BC feedback | 0.413 | 0.416 | 0.972 | 0.995 |

Québec and British Columbia (BC) are two 1D resistivity profiles from NERC's 2012 GMD report, figure 10. Apply each globally as a sensitivity test. Neither represents the actual subsurface of all stations. They recover 30.4% and 37.5% of the missing minute RMS, respectively, and 43.7% and 54.9% at 20 s. The denominator is observed RMS minus insulating RMS. For minute changes they improve 89 and 88 sites. With BC the 64 sites outside the one-second set improve from 0.454 to 0.405 RMSE.

Rapid errors improve at only 19 of 43 sites for either profile. Removing the four largest observed rapid signals (SBA, CBB, IQA, RES) as an influence check changes the comparison from 0.644 insulating to 0.711 with BC. The vertical test also fails. Minute down-component RMS is 0.222 measured against 0.031 with BC, with normalized dot product 0.12. This event does not validate local 3D Earth structure, local FACs or rapid waveforms.

## Where the shortfall occurs

Use absolute centered dipole latitude in the MAGE frame at 18:25. All entries below are RMS in nT/s, with BC at fixed currents.

| Latitude | Sites, minute / 20 s | Measured minute | Reduced | MAGE | Measured 20 s | Reduced | MAGE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Below 30° | 25 / 11 | 0.230 | 0.181 | 0.047 | 0.299 | 0.276 | 0.085 |
| 30° to below 60° | 58 / 19 | 0.343 | 0.262 | 0.206 | 0.571 | 0.546 | 0.501 |
| 60° and above | 24 / 13 | 1.280 | 0.706 | 0.718 | 2.218 | 1.574 | 1.712 |

High latitudes account for 89.1% of the minute and 97.9% of the rapid **mean-square deficit**, summing $|o|^2-|p|^2$ over sites and times. This statistic weights stations equally. The contribution to signed residual variance is a separate question. With normalized dot product $c$, observed RMS $O$ and predicted RMS $P$,

$$
\mathrm{RMSE}^2=(P-O)^2+2PO(1-c).
$$

With BC, $c=0.820$ and 0.650. Differences in the normalized patterns in space, time and direction contribute 57% and 88% of squared error. Even an unrestricted scalar gain can remove at most $(P-cO)^2$ of that error, just 13.4% and 1.3%. No gain is applied.

## What the forcing and conductances explain

* CHIMP was configured to sum magnetospheric, ionospheric and field-aligned contributions on the native 0.5° GEO grid. See the correction above. Sample the total vector directly at the station directions on the native sphere. Separately project its radial field through degree and order 48 and continue the regular potential to WGS84 station positions for the Earth comparison. The radial field alone does not determine any toroidal residual in the archive. Keep CHIMP separate from the coupled prediction, which already contains the exterior magnetic jump.
* In the linear boundary law $V-V_0=Z_{\rm ext}(I-I_0)$, retain one reference term at a time. With BC the magnetic jump alone gives 0.342 minute RMS, the voltage alone 0.092 and both 0.396. The signed Br responses superpose to relative error $4.4\times10^{-14}$. These are linear sensitivities to correlated inputs. They do not partition physical current systems.
* The earlier Dong spacecraft analysis (16 December) gives first 20 s GOES 15 field rises of 18.65 nT simulated and 18.78 observed. The second gives 9.58 and 19.95 nT. The first pressure rise at THEMIS E was actually stronger in MAGE (4.59 vs 3.60 nPa). Within ±30 s of the two observed GOES rise centers (18:30:40 and 18:32:10), BC gives ground RMS 0.307 vs 0.658 and 1.220 vs 1.580. The first ground shortfall is proportionally larger despite good first-rise agreement at GOES. A spacecraft ratio cannot be transferred directly to all ground currents. Varying the common delay from +40 to +50 s gives minute amplitudes of 0.389–0.398 including the midpoint.
* Freezing TIE-GCM at 18:31 or 18:33 gives 0.394 minute RMS in both cases. Replacing both caps by archived 18:25 ReMIX conductances gives 0.407. The cap edges introduce a splice, so use this only as a sensitivity. Removing the 2/1 S Pedersen/Hall floors gives 0.422. Uniform 5/8 S gives 0.813 and worsens minute RMSE to 0.513 and rapid RMSE to 1.587.
* A frozen snapshot comparison misses $\delta\Sigma E_0$. On the two ReMIX caps, keep the actual saved potential time series, rotate to fixed geographic locations, differentiate the potential and apply the dipole conductance tensor. Compare $A=\Sigma_0\delta E$ with $A+\delta\Sigma(E_0+\delta E)$. After the same time filters the added terms have 4.86% and 4.32% of the area-weighted norm of $A$. Full current RMS increases 1.26% and 0.81%. This prescribed-field test cannot bound individual ground changes or electric feedback. A later 18:35 snapshot has a much larger contribution, about 24% of the frozen perturbation norm.

## Earth operator and feedback check

In a constant conductivity layer, magnetic diffusion for $u=r^2 B_r$ gives
$u''-[n(n+1)/r^2+\mu_0\sigma s]u=0$. Match $u,u'$ across layers with common permeability, use the regular solution at the center and set $y=au'(a)/u(a)$ at $a=6350$ km. The outer solution has powers $r^{n+1}$ and $r^{-n}$. Hence

$$
g_n=\frac{y-n-1}{y+n},\qquad
b_n^{\rm ind}(R_E)=-g_n(a/R_E)^{2n+1}b_n^{\rm applied}(R_E).
$$

Use scaled modified Bessel functions and the replay convolution quadrature. This scalar per degree and frequency adds no evolving ionospheric variable. The radial perturbation opposes the applied field. The tangential factor at station radius $r$ is $1+[n/(n+1)]g_n(a/r)^{2n+1}$ for each harmonic. Superposition precludes a universal station gain.

For feedback, let $c=Cx$ be the regular potential at $R_I$ from the same line and sheet currents. The reflected potential there is $n g_n(a/R_I)^{2n+1}c/(n+1)$. Test its radial field against the equivalent stream $(2n+1)c/(n+1)$ using $-R_I^2\int\chi B_r\,d\Omega$ and the Schmidt norm $4\pi/(2n+1)$. The inductance correction is

$$
\Delta L(s)=-C^T\operatorname{diag}(D_n g_n)C,\qquad
D_n=4\pi\mu_0R_I\frac{n}{n+1}(a/R_I)^{2n+1}.
$$

Eliminate one algebraic image amplitude per retained coefficient. Check the perfect-image limit for nonnegative magnetic energy before solving. On this grid the minimum diagonally scaled eigenvalue after line elimination is $3.28\times10^{-6}$. The full check uses 1721 global columns against 727 without feedback. The largest relative work residual is $3.2\times10^{-14}$ for the two full feedback solves. Truncating feedback to degree 8 (807 columns) while observing all 48 degrees changes BC minute vectors by 0.0063 and rapid ones by 0.0545. The fixed-current approximation itself differs from full feedback by 0.072 and 0.191. Feedback can matter locally even though it does little for the aggregate shortfall. The MAGE reference remains prescribed.

Halving the 5 s time step changes fixed-current BC predictions by 0.0012 minute and 0.278 rapid, and the degree-8 feedback predictions by 0.0013 and 0.297. The corresponding rapid RMS values change by less than 0.005. The choice of stiff versus two inertial profiles gives minute RMSE 0.410 vs 0.411 and rapid RMSE 0.984 vs 1.041. Refining the stiff solve to 12/7 gives 0.400 and 0.929. Keep the simpler interior for these minute observables. A sharper test of forcing would require independently constrained high-latitude drivers or additional events.

## Reproduce

Use a fresh output folder. The local Dong archive must include the GAMERA tiles, TIE-GCM, msphere.mix.h5 and storm2.deltab.h5. The analysis reads the definitive IAF records and local IAGA one-second files separately. From the repository root, with the NumPy environment active, run the following Python.

```python
from pathlib import Path
from experiments.gap_native.sc_amplitude import compare, forward
from experiments.gap_native.sc_native import cap_changes

archive = Path.home() / "Gamera_Dong"
folder = Path("output/sc-amplitude")
forward(archive, folder)
scores, traces = compare(archive, Path.home() / "mag2011",
                         Path("notebooks/mag_data"), folder)
scores.to_csv(folder / "station_scores.csv", index=False)
print(cap_changes(archive))
```

The CSV reports seconds from 18 UTC. The columns `spread` and `better` compare each row with the insulating stiff solution in that group. For the additional half-step test, repeat replay and feedback with dt=2.5 and use the same dt for induced. The tabulated controls use 5 s.
