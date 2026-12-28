# Electric field, conductance and the missing Alaska current

**Higher background conductance is plausible. A uniform electric-field increase is hard to defend.** In the one region with a useful independent radar constraint, the simulation already has too much eastward drift and too few E-region electrons. Transferring the radar conductance ratios to the auroral zone explains only a small part of the [Barrow–Deadhorse discrepancy](SC_INVERSE.md). Keep the stiff inductive model for timing tests. Leave the conductance map unchanged in predictions.

## Two questions with different answers

All results refer to 24 October 2011. Shift the model later by 45 s, leave observations on UTC, and use the [BC layered Earth](SC_AMPLITUDE.md). In the archived spacecraft comparison, the first compression arrived 40 s early at THEMIS E and 50 s early at GOES 15. The second 20 s rise at GOES was 19.95 nT versus 9.58 in GAMERA. This cautions against treating the forcing as known exactly.

**What drove the simulated signal?** For the archived ReMIX conductance tensor $S$ and electric field $E$, apply the exact identity

$$
K-K_0 = S_0(E-E_0) + (S-S_0)E_0 + (S-S_0)(E-E_0).
$$

Form products on the fixed geographic grid before magnetic projection, Earth induction and filtering. Project the 18:33 minus 18:32 changes onto the same MAGE direction at the station midpoint. Reference time is 18:25 model time. Units are nT.

| Signed contribution | BRW | DED | Sum |
|---|---:|---:|---:|
| Field change at fixed conductance | 61.73 | 64.68 | 126.41 |
| Conductance change at fixed field | −3.25 | −3.62 | −6.86 |
| Product of changes | 5.35 | 6.53 | 11.88 |
| Both ReMIX caps | 63.84 | 67.59 | 131.43 |
| Entire MAGE prediction | 71.19 | 77.45 | 148.64 |
| Measured | 313.46 | 208.43 | 521.90 |

Holding conductance fixed retains 96.2% of the cap sum, 91.8–97.4% for delays +30 through +50 s in 5 s steps. Using 18:29 or 18:30 as reference gives 96.0% or 95.5% at +45. Degrees 48, 90 and 160 give 96.16%, 96.18% and 96.15%. Spectral closure is within $3\times10^{-14}$ nT. The difference from the full prediction stays unassigned.

**What caused the error?** Even an exact sheet current admits $E'=a(t)E,\ S'=S/a(t)$ for positive $a$. An electrostatic potential can be scaled by the same factor. This preserves current, its divergence and the magnetic observations for unchanged remaining currents. Heating changes. Prescribed Faraday curl, independently known incoming power or measured drift can break this ambiguity. It is a statement about the magnetic inverse problem alone. Neutral winds also matter when converting drift to the electric field in the neutral frame.

## Independent radar check

Use the [SRI Poker Flat archive](https://amisr.com/database/61/experiment/20111024.004/3/4), experiment 20111024.004. Compare the actual TIE-GCM outputs to the same beams, heights and integration windows. In the 66–66.5° magnetic bin, all 12 accepted long-pulse gates per window lie within the modeled heights (197–566 km). Their mapped footprints are about 560–690 km from the Alaska pair. Apply the radar line-of-sight projection to the archived geographic drift. Apply the same weighted velocity inversion, including the parallel prior, to data and prediction. The data reproduce the archived vectors and formal errors within $10^{-6}$ m/s.

| UTC | East measured / TIE, m/s | North measured / TIE, m/s | Median measured / TIE electron density, 100–120 km |
|---|---:|---:|---:|
| 18:23:51–29:07 | 43 ± 20 / 85 | −1 ± 48 / 16 | 1.77 |
| 18:29:07–34:23 | 82 ± 21 / 173 | −101 ± 50 / 19 | 1.78 |
| 18:34:24–39:39 | 489 ± 22 / 588 | −137 ± 51 / 86 | 2.13 |

At +30 and +50 the event east predictions are 198 and 163 m/s. Separately, mapping the archived ReMIX potential along IGRF lines and taking the perpendicular drift gives 205 m/s at +45. A gain cannot repair the northward sign. The radar integration is too long to resolve the one-minute reversal. These are formal fit errors only.

The alternating-code product supplies 19 density samples at 100–120 km per window in four beams. Mean measured densities were 3.12, 3.08 and 3.89 in $10^{10}\,\mathrm{m^{-3}}$. The deficit is already present before the impulse. Drift and density use different gates. Do not multiply the two averages into an inferred local current.

### Conductance from the measured profiles

Balance the Lorentz force with neutral drag for each singly charged species. With $r_s=m_s\nu_s/(eB)$ and fraction $f_s=n_s/n_e$, set $q_s=(en_e/B)f_s/(1+r_s^2)$. Then $\sigma_P=\sum_s r_s q_s$ and $\sigma_H=q_e-\sum_i q_i$ for the $\hat b\times E$ convention. The radar product supplies assumed collision rates and composition. They are **not independently measured**. Integrate in height along each beam over the common 102–145 km range and average the four estimates.

| Event partial conductance, S | Pedersen | Hall |
|---|---:|---:|
| TIE-GCM at the gates | 0.994 | 1.098 |
| Replace density alone in TIE mobilities | 1.567 | 1.829 |
| Radar density with radar fit assumptions | 1.502 | 1.996 |
| Half / double the assumed ion collision rates | 1.291 / 1.612 | 1.311 / 2.783 |

The two mobility choices agree on the direction of the bias. The relative Hall change is less certain. Range averaging, unresolved structure, ion chemistry and neutral conditions limit this estimate. It excludes the rest of the column.

### Why the nearer instruments do not settle it

* In [SuperDARN FitACF 3](https://doi.org/10.5281/zenodo.18476381), remove the duplicate Kodiak stream and compare beam and range at adjacent scans. Nine unflagged Kodiak echoes within 100 km of DED at 18:32:00–05 were all flagged as ground scatter 120 s earlier. The test $3|v|+w<90$ in m/s reproduces all 111,824 flags checked from 18:25–35. A Doppler shift alone changes the class. [Shi et al.](https://doi.org/10.1029/2022GL100014) describe the regional ground-scatter response. No unflagged echo in the 500 km midpoint search came within 286 km of BRW during 18:30–33.
* [GOCE](https://doi.org/10.5880/GFZ.2.3.2022.001) passed within about 76 km of the midpoint when mapped to 120 km near 18:31:04. By 18:32 it was about 430 km away. Its magnetometer constrains currents, and the single-track FAC estimate mixes time and space. No colocated particle measurement in the checked DMSP and NOAA passes separates the factors.

## Put the load back into the circuit

For a uniform sheet in a vertical field with fixed incoming shear wave, current continuity gives

$$
(\Sigma_A+\Sigma_P)E = 2\Sigma_A E_{\rm in},\qquad
\frac{K_H(f)}{K_H(1)}
= f\frac{\Sigma_A+\Sigma_P}{\Sigma_A+f\Sigma_P}.
$$

Here $f$ multiplies both conductances. Hall current is divergence free in this limit. At $v_A=1000$ km/s, $\Sigma_A=1/(\mu_0 v_A)=0.80$ S. For $\Sigma_P=2.3$–3 S the large-$f$ gain tends to 1.27–1.35. This illustrates how loading reduces the electric field. It gives no strict bound for the global problem.

Re-solve the stiff IGRF 6/4 system with the same [terminal pair and return](SC_FEEDBACK.md), 18:25 TIE-GCM background, 48/11 magnetic readout and no new simulation. Apply the rounded radar ratios to the **102–145 km portion only**, before the 2/1 S floors. Use both caps with weight $u^2(3-2u)$ for $u=\mathrm{clip}((|\lambda_{\rm SM}|-55^\circ)/10^\circ,0,1)$ at 18:25. Whole-column stress tests scale the floored map. This extrapolation tests leverage, without treating Poker Flat as a global measurement.

| Conductance choice | BRW + DED, nT | Minute RMSE, 107 stations | 20 s RMSE, 43 stations |
|---|---:|---:|---:|
| Baseline | 112.6 | 0.410 | 0.984 |
| Layer P ×1.50, H ×1.80 | 158.2 | 0.369 | 1.038 |
| Layer P ×1.58, H ×1.67 | 148.8 | 0.378 | 1.020 |
| Whole columns ×2 | 146.1 | 0.392 | 1.045 |
| Whole columns ×4 | 160.5 | 0.412 | 1.147 |
| Pedersen alone ×4 | 93.0 | 0.531 | 1.237 |
| Hall alone ×4 | 368.6 | 0.627 | 2.055 |

Errors are horizontal vector RMS in nT/s. The first layer test closes 11.2% of the two-site deficit. It improves 72/107 minute records and 19/43 rapid records. Refinement to 8/5 gives 131.5 to 184.8 nT and 0.403 to 0.359 nT/s at one minute. Even the extreme Hall-only run gives nearly equal changes at the two sites. An unresolved local conductance feature remains possible. The measurements do not determine the remaining error in the driver, closure, electric field or Earth response.

## Is the extra magnetic energy worth keeping?

Use all the same current degrees of freedom. Replace only the interior magnetic energy by the vacuum energy implied by their lower radial field. With regular scalar potential $c_{nm}$ in amperes at the ionosphere, normal continuity fixes the exterior decaying potential to $-nc_{nm}/(n+1)$. Integration of the two vacuum fields with Schmidt normalization gives

$$
2U_r=\sum_{nm}4\pi\mu_0 R_I\,\frac{n}{n+1}|c_{nm}|^2.
$$

This is the minimum in the continuum with specified normal field. The discrete magnetic trial and output moments use different projections, so exact matrix ordering is not guaranteed. A discrete check of the maximum radial to full energy ratio over currents obeying closed-line continuity gave 1.0094 at 6/4 and 1.0097 at 8/5. The control uses the same 48/11 moments in the energy and the observation. Its auxiliary block has negative sign. Check stationarity by comparing the trial and recovered radial fields on the retained modes, since the standard positive gradient norm does not apply to this block. They agree to relative norm below $2\times10^{-13}$ in the 6/4 runs, with work residual below $6\times10^{-12}$. It includes radial induction and differs from stock PynaMIT. Simply zeroing the interior magnetic terms leaves 36 undetermined directions in the 305-dimensional condensed system at 6/4.

| Matched comparison, +45 s | Minute RMSE radial → whole line | 20 s RMSE radial → whole line |
|---|---:|---:|
| 6/4 | 0.457 → 0.410 | 1.055 → 0.984 |
| 8/5 | 0.453 → 0.403 | 1.080 → 0.965 |
| 6/4 with layer ×1.50 and ×1.80 | 0.421 → 0.369 | 1.147 → 1.038 |
| 6/4 allowing shear escape at fixed archived pair | 0.446 → 0.410 | 1.044 → 0.969 |

* At 6/4 the whole-line model improves 71/107 stations at one minute and 18/43 at 20 s. The corresponding 8/5 counts are 73 and 19. The unmodified MAGE prediction with BC gives 0.444 and 1.067 nT/s. The [lower inertia test](SC_AMPLITUDE.md) gives 0.411 and 1.041. There is no empirical case for adding that inertia here.
* The minute advantage survives common +30, +35, +40, +45 and +50 s clocks, refinement, and the Québec profile. Holding the whole-line prediction at +45 s, the radial prediction closest to it in network RMS uses +56 s on a one-second grid. With that extra delay the respective errors become 0.410 versus 0.411 at 6/4 and 0.403 versus 0.403 at 8/5. This alignment uses model outputs alone. It lies outside the first-compression bracket. With a common +55 s, the ranking even reverses.
* Thus the main reason to retain the additional energy is the phase response predicted at an independently specified clock. The 11 s difference is not a measured flight time. The rapid observations, the clock and this one event cannot establish a unique induction law.

## Reproduce

Use the NumPy environment from the repository root. Download the calibrated files with prefix `20111024.004_` and suffixes `ac_5min-cal.h5`, `lp_5min-cal.h5` and `lp_5min-cal-vvelsLat-300sec.h5` from [SRI](https://amisr.com/database/dbase_site_media/PFISR/Experiments/20111024.004/DataFiles/). Run `python -m experiments.gap_native.sc_pfisr ~/Gamera_Dong /path/to/pfisr` for the matched TIE-GCM checks. The [ReMIX split](sc_aurora.py) uses the final example in [SC_INVERSE.md](SC_INVERSE.md) with `cap_spectra(archive, split=True, reference=0)`.

Use the following replay for the paired minute and rapid scores. Replace the sheet by `scale_layer(tie)` or `scale_caps(sheet, 1, 4)` for the layer and Hall tests. To change the clock, change only `delay`. No data files enter the solver package.

```python
from pathlib import Path
import numpy as np
from experiments.gap_native import sc_amplitude as sc
from experiments.gap_native.sc_attribution import radial_only, scale_caps, scale_layer

archive, iaf = Path.home() / "Gamera_Dong", Path.home() / "mag2011"
minutes = sc.definitive(iaf)
rapid = sc.observations(iaf, Path("notebooks/mag_data"))
coords = np.column_stack([minutes["coords"], rapid["coords"]])
split = len(minutes["codes"])
obs = np.diff(minutes["xyz"][..., np.isin(minutes["seconds"], sc.MINUTE)], axis=-1)/60
fast = sc.rates(rapid["seconds"], rapid["xyz"], sc.RAPID)
regular, n = sc.ground_rows(coords, vertical=True)
perfect, _ = sc.ground_rows(coords, sc.SPHERE, vertical=True)
inward = (regular - perfect)/(sc.SPHERE/sc.RE)**(2*n+1)

chart = sc.background("igrf", 24, epoch=sc.EPOCH)
v, i = sc.drivers(chart, archive)
tie, = archive.glob("11OcA_sech_tie*nc")
sheet = sc.conductances(tie)
full = sc.assemble(chart, **sc.discretization(6, 4), order=0, speed=0,
                   conductance=sheet, trace_modes=(48, 11))
delay = 45
for model in [radial_only(full, 48), full]:
    run = sc.replay(model, sc.TIMES, v, i)
    t, image = sc.induced(run, sc.PROFILES["BC"])
    np.testing.assert_array_equal(t, run["times"])
    b = regular @ run["br"].T + inward @ image.T
    slow = np.diff(sc.minute_means(t, b[:split], delay), axis=-1)/60
    quick = sc.rates(t + delay, b[split:], sc.RAPID)
    print(sc.rms((slow-obs)[:, :2]), sc.rms((quick-fast)[:, :2]), run["work"])
```

SRI International operates AMISR for the US National Science Foundation under cooperative agreement AGS-1840962. We acknowledge SuperDARN and its international operators and funders. The 2011 October data are from Chartier and Wiker, FitACF 3.0. Consult a SuperDARN PI before publication as requested by the data providers. GOCE calibrated magnetometry is from Michaelis and Korte, GFZ Data Services.
