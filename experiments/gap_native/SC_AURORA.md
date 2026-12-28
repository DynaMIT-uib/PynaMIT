# Does MAGE resolve the Alaska current concentration?

**This MAGE run misses much of the observed spatial contrast over 305 km.** Increasing the degree used to evaluate the archived field barely changes the result. In a local straight-current calculation, even the most favorable redistribution by about half a mapped GAMERA cell falls well short of the observed change. A higher-resolution MHD run could change the current carried by the system as well as its distribution. This archive cannot quantify that effect.

The test follows the [24 October 2011 amplitude comparison](SC_AMPLITUDE.md). Keep the +45 s spacecraft clock, centered minute filter, WGS84 stations and the BC layered Earth response at fixed currents. The calculation is an offline check. It changes no solver state, conductance or forcing.

The [offline feedback test](SC_FEEDBACK.md) holds the inferred source fixed and removes the delayed shear return. This increases the Alaska contrast slightly and makes both station amplitudes smaller.

The [station inversion](SC_INVERSE.md) reconstructs the equivalent current change and tests which aspects of its strength and width are resolved.

## Strength and spatial contrast

Above 60° absolute magnetic latitude, 24 of 107 stations account for 83% of the observed horizontal mean square and 84% of the reduced model's squared vector error. Thirteen of those sites have a larger observed minute RMS than any site below 60°. They account for 88% of the network's mean-square amplitude deficit. This is a descriptive subset selected from the observations. Barrow (BRW) and Deadhorse (DED) alone contribute 35% of that deficit.

Compare the four changes between 18:29 and 18:33 UTC. Parallel transport both horizontal vectors to their great-circle midpoint. Divide the RMS length of their difference by the RMS length of their mean. This contrast is invariant to a common gain. The original rapid subset missed both Alaska sites. [THEMIS GMAG](SC_OVERLAP.md) supplies one-second data at Deadhorse and nearby Kaktovik.

| Ground calculation | BRW RMS (nT/s) | DED RMS (nT/s) | Pair contrast | Strongest 13 RMS (nT/s) |
|---|---:|---:|---:|---:|
| Definitive observations | 2.726 | 1.983 | 0.560 | 1.697 |
| Native CHIMP vector, insulating Earth | 0.436 | 0.484 | 0.171 | 0.538 |
| CHIMP radial field + BC, degree 48 | 0.612 | 0.654 | 0.136 | 0.924 |
| Same, degree 90 | 0.619 | 0.660 | 0.136 | 0.921 |
| Same, degree 180 | 0.619 | 0.661 | 0.135 | 0.921 |

The signed prediction spread from 48 to 180 over all stations is 0.0046 nT/s. The normalized BRW–DED contrast in the reduced stiff solution with BC is 0.137. In the parent run at degree 48 it ranges from 0.117 to 0.155 across Québec and perfect Earth controls. At the larger DED–College (CMO) separation of 612 km the comparison is much closer, 1.97 observed and 1.88 with BC. The Alaska pair diagnoses one missing spatial feature. Its observations cannot uniquely specify a current width or a general spatial resolution limit.

## Independent samples in the forcing

ReMIX uses a 6500 km shell with 54 meridional intervals over 54.736° and 360 azimuths. Near Alaska the spacing is 115 km by about 39 km. CHIMP samples the ground on a different 0.5° geographic grid. The archived GAMERA mesh is 96 by 96 by 128. Its second radial shell of volume centers maps to spacings of about 225–231 km and 145 km near BRW and DED. Neighboring grid lines are oblique to the magnetic axes.

To check the actual coupling, reconstruct the dipole map from this shell's mean radius and angles, and form its bilinear interpolation matrix. For each of 61 frames from 18:25 through 18:35, project the saved ReMIX field-aligned current (FAC) change from the first frame onto that matrix. This uses no station data. For each cap above 60°, **10,440 output values occupy a space of rank 1,192**. Aggregate relative residuals are $1.77\times10^{-8}$ north and $1.78\times10^{-8}$ south. Neighboring shell controls give 5.80% and 5.60% for the first and 4.94% and 4.79% for the third. Interpolation retains the sampled FAC pattern extremely well. A finer target grid cannot recover missing source samples. Horizontal currents can still acquire structure from local conductance.

## A current-conserving test

Use the change between the 18:32 and 18:33 minute means. The normal across the current is the model's degree-180 mean horizontal field direction at the pair midpoint. The stations project to offsets of about ±111 km at the shell. Sum the two signed projections. The observed change is 522 nT and MAGE gives 149 nT with BC. These are sums of **changes in nT**, distinct from the rates above.

With a source-free interior, the applied radial field determines an equivalent divergence-free current at any chosen shell above the ground. Write $K=\hat r\times\nabla\chi$. Matching normal field and the tangential jump between regular and decaying potentials gives

$$
\chi_{nm}=-\frac{R_I}{\mu_0}\frac{2n+1}{n(n+1)}
\left(\frac{R_I}{R_E}\right)^{n-1}b_{nm}^{\rm applied}(R_E).
$$

Use SI units here. Only the uninduced CHIMP radial field enters. This construction measures the combined magnetic signature of all external currents. It cannot isolate local FACs. Increasing degree amplifies noise in upward continuation, so check the inferred section at several cutoffs. Along the great circle normal to the ribbon, the directed sheet current is $-d\chi/dx$. Its main peak has full width at half maximum 1,217, 1,245 and 1,251 km at degrees 48, 120 and 180. The positive integral within ±3,750 km is 116–117 kA in all three.

As a separate check, reconstruct the sheet from the archived ReMIX potentials, Pedersen and Hall conductances, rotate onto fixed geographic locations, and retain the divergence-free part. With zero extension outside the caps this gives 1,345 km at half maximum on the same section. For the largest positive midpoint increment within ±45 s of 18:32:30, the 10 s and 20 s sections give 864 and 859 km. These are model widths. They depend on direction and temporal averaging.

For an infinitely long straight current at height $h$ over a perfect conducting plane, Biot–Savart and its oppositely directed image give the sum at two offsets $\pm a$ per kA at $x$, in nT with distances in km,

$$
G(x)=400h\left[\frac{1}{h^2+(x-a)^2}+\frac{1}{h^2+(x+a)^2}\right].
$$

The nonnegative maximizing position is $x_* = \sqrt{\max(0,2a\sqrt{h^2+a^2}-h^2-a^2)}$. For each positive element allow movement by at most $d$. Clamp $x_*$ to the reachable absolute offsets. Integrate the resulting maximum for each element, discarding any opposing contribution. This gives an intentionally generous bound **within the strip geometry**. It permits arbitrarily narrow filaments and ignores limitations on how neighboring currents connect.

| Ideal plane, $h=141$ km | Projected sum (nT) |
|---|---:|
| Original signed profile | 158 |
| Move each positive element by up to 65 km | 191 |
| Up to 140 km, about half the mapped cell diagonal | 220 |
| Up to 280 km | 262 |
| Unlimited movement | 434 |
| Observed target | 522 |

The ideal-plane baseline differs from the spherical BC prediction. Within the strip the 140 km gain is at most 62 of the missing 364 nT. The nominal direction requires at least 140 kA from the pair sum alone. This lower bound applies only to the assumed geometry. The real current remains unknown. Reconstructing the sheet at 110 km gives 236 nT for the 140 km test. Rotating the section by ±15° gives 214–228 nT against targets of 492–516 nT. One rotation allows the scalar target with unlimited movement. Matching both vector directions is a stronger requirement.

A single current channel and a uniform conducting plane cannot represent all current closure, source motion or lateral Earth induction. The evidence supports missing structure together with a weak response. It does not determine how much is due to the incoming disturbance, MHD resolution, current generation or regional conductivity. Keep the reduced model unchanged.

## Reproduce the principal checks

Run from the repository root with the local Dong archive and definitive IAF files. The first projection reads GAMERA grid geometry and ReMIX FAC. The second uses storm2.deltab.h5. Ground and source cutoffs are independent.

```python
from pathlib import Path
from experiments.gap_native import sc_aurora as study
from experiments.gap_native.sc_ground import definitive
from experiments.gap_native.sc_native import fac_residual

archive = Path.home() / "Gamera_Dong"
for shell in (1, 0, 2):
    print(fac_residual(archive, index=shell))
obs = definitive(Path.home() / "mag2011")
fields, br = study.spectrum(archive, obs)
sites = [list(obs["codes"]).index(k) for k in ("BRW", "DED")]
coords = obs["coords"][:, sites]
pair = {k: v[sites] for k, v in fields.items()}
up, radius, ned = study.pair_frame(coords)
for k, v in pair.items():
    print(k, study.contrast(study.transport(up, ned, v)))
s = study.section(coords, pair, br)
print(s["projections"])
for shift in (65, 140, 280):
    print(study.ribbon(s["km"], s["current"], s["height"], s["stations"], shift=shift))
```
