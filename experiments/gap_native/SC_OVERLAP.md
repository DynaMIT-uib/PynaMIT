# Why the northern Alaska pulses are too small

**Moving the saved conductances cannot supply the missing signal within the tested distances and times.** Even arbitrary constant gains on Hall and Pedersen currents miss much of the vector waveform. A spatially structured error in the electric field, precipitation or their coupled evolution remains possible. Keep the [stiff whole-line calculation](SC_ATTRIBUTION.md) as a timing experiment. This event provides no reason to add a fit parameter or plasma inertia below the coupling sphere.

The [spacecraft follow-up](SC_COMPRESSION.md) checks whether the missing second compression transfers to ground and tests the upstream pressure against momentum conservation.

## A third northern station and a new clock check

The original INTERMAGNET subset missed two one-second records available through THEMIS. [Deadhorse (DED)](https://data.nasa.gov/dataset/dead-horse-ded-ground-based-vector-magnetic-field-l2-1-0-s-data) and [Kaktovik (KAKO)](https://data.nasa.gov/dataset/kaktovik-kako-ground-based-vector-magnetic-field-l2-1-0-s-data) both have 600 consecutive samples from 18:25 UTC on 24 October 2011. Use the THEMIS station table for KAKO (216.35° E, about 196 km east of DED). Using the rounded coordinates in the CDF description instead changes the final MAGE amplitude by 0.13 nT. Barrow (BRW) remains a minute station in this analysis.

Filtering DED reproduces all four definitive horizontal minute-change lengths within 0.059 nT. Shifting the record one second either way raises the maximum difference above 5 nT. Keep observations on UTC. Add 45 s to model times, bracketed by the [spacecraft comparison](SC_ATTRIBUTION.md). Use the BC layered Earth in all primary comparisons.

Use the centered 20 s difference of the horizontal **vector**, divided by 20 s, at one-second centers from 18:30 through 18:33. Identify the first prominent and largest peaks in its length (prominence 0.4 nT/s, separation at least 15 s). The angle is between the two vectors at one site, independent of absolute sensor azimuth.

| Site and source | First → second UTC | Peak rates, nT/s | Spacing | Ratio | Angle |
|---|---|---:|---:|---:|---:|
| DED measured | 18:31:12 → 18:32:13 | 2.74 → 7.02 | 61 s | 2.56 | 133° |
| KAKO measured | 18:31:09 → 18:32:11 | 2.66 → 7.32 | 62 s | 2.75 | 135° |
| DED native MAGE | 18:31:25 → 18:32:05 | 1.94 → 2.73 | 40 s | 1.41 | 172° |
| KAKO native MAGE | 18:31:25 → 18:32:05 | 2.14 → 3.04 | 40 s | 1.42 | 179° |
| DED stiff IGRF 12/7 | 18:31:25 → 18:32:15 | 1.26 → 2.24 | 50 s | 1.78 | 170° |
| KAKO stiff IGRF 12/7 | 18:31:25 → 18:32:10 | 1.47 → 2.51 | 45 s | 1.71 | 163° |

The observed rate lengths correlate at 0.981 between sites. Subsample both observations at every tenth second and interpolate linearly. Across all ten phases the spacing is 60–70 s, ratio 2.54–2.91 and angle 125.5–139.8°. Varying the differencing interval from 10 to 30 s in 10 s steps gives measured angles 127.7–140.1° against 172.3–179.4° in MAGE. Neither a common clock shift nor scalar amplification changes the geometry of a given pair of peaks. Overlapping windows are correlated. No significance estimate follows from 181 centers.

Withhold both KAKO components at all four differences in the [horizontal inversion](SC_INVERSE.md). Using the other 107 stations, the curl penalty predicts 163.17 nT for the length of the 18:33 minus 18:32 change at KAKO (163.11 at degree 100). KAKO measures 204.18 nT. Native MAGE predicts 78.18. Varying the spatial penalty power from 0 to 2 gives 129–177 nT. The strong disturbance extends east of DED. A unique ribbon width still cannot be inferred.

## Check the source maps

* Between those two filtered minutes the modeled electron energy flux rises from 0.225 to 0.410 mW/m² at BRW and 0.200 to 0.400 at DED. Hall conductance rises from 1.43 to 1.93 S and 1.67 to 2.19 S. At the first midrange crossings in 18:31:15–33:45, the rise in flux follows the eastward field reversal by 36–37 s. Hall conductance follows the reversal by 48–52 s. These waveform offsets include internal exchange timing and do not measure a chemical lifetime.
* Interpolate RCM electron energy flux to ReMIX nodes. The preceding 10 s frame matches the saved ReMIX input to relative norm error $9.95\times10^{-7}$, compared with 0.125 for simultaneous stamps. In 60–80° SM latitude and 265–295° longitude the transferred map, sampled back on RCM, retains 99.47–99.73% of integrated flux and 90.6–97.2% of peak flux over 18:30:20–33:00 model time. This only checks transfer of structures that RCM already resolves.
* Along the two station meridians the largest modeled field magnitude between 65 and 80° SM moves from 74.8° at 18:31:45 to 65.7–66.7° at 18:33:45. The strongest RCM precipitation stays near 71–72°. The offset changes sign. A fixed translation is a poor description of this evolution.
* All 34 Poker Flat radar gates selected between 99–147 km, both at their coordinates and mapped to 138 km, sample zero archived electron and proton precipitation. They lie equatorward of the modeled edge. The [density deficit](SC_ATTRIBUTION.md) constrains local conditions there. It cannot calibrate a precipitation multiplier at BRW or DED. A model cutoff or missing precipitation remains possible.

## How much can better alignment buy?

Fix the signed BRW + DED observable of the [source split](SC_ATTRIBUTION.md). Parallel transport both geocentric horizontal changes to their midpoint and project onto the native +45 s mean direction, held fixed in every test. This sum differs from the single-station lengths above. Add only the **change** from modifying the northern sheet to the full degree-180 MAGE prediction. Leave the electric field and all remaining magnetic contributions fixed.

For northern colatitude $\theta$, set $d=-2\cos\theta/\sqrt{1+3\cos^2\theta}$. With east and north components,

$$
K_e=P E_e-H E_n/d,\qquad K_n=P E_n/d^2+H E_e/d.
$$

Transpose the magnetic measurement to obtain per-cell and per-time coefficients $k_e,k_n$. For a source direction $x$, receiver $y$, source tangent $s$ (south for east current, east for north current) and transported receiver tangent $z$, the mixed derivative of the Legendre addition theorem is

$$
P'_n(x\cdot y)(s\cdot z)+P''_n(x\cdot y)(s\cdot y)(x\cdot z).
$$

Use the forward radial factors, quadrature, degree-dependent Earth response and minute filter. Split every 10 s increment equally between the two 5 s steps before differencing the weights back to samples. At degree 160 the independent forward calculation and transpose give 62.705812 and 66.464113 nT at BRW and DED for the northern sheet. The rest stays unassigned.

Writing $w_P=k_e E_e+k_n E_n/d^2$ and $w_H=(k_n E_e-k_e E_n)/d$, the change is exactly $\sum(w_P\delta P+w_H\delta H)$. For each coefficient independently, choose the largest nearby saved value if positive and the smallest if negative. Allow unlimited reuse, independent donors for both conductances and different choices at every 10 s knot. This bounds even nonphysical rearrangements of the saved samples. The radius is great-circle distance at 6,500 km. The window is symmetric and clipped to the archive.

| Northern change at +45 s | Signed sum, nT |
|---|---:|
| Frozen at 18:25 | 143.49 |
| Native | 148.64 |
| Advance both conductances by 10 / 50 / 60 s | 150.04 / 158.30 / 160.65 |
| Remap conductance / field / both using a shared upper point | 152.41 / 142.57 / 146.64 |
| Ceiling within 280 km at the same time | 239.48 |
| Ceiling within 140 / 280 / 450 km and ±60 s | 244.70 / 297.04 / 346.07 |
| Observed | 521.90 |

The 280 km, ±60 s ceiling is 297.22 / 297.04 / 296.94 nT at degree 90 / 160 / 179. At degree 160 and +30 / 35 / 40 / 45 / 50 s it is 250.43 / 268.38 / 284.11 / 297.04 / 304.91 nT. The common upper-point scenario connects IGRF and dipole feet through 2.98 Earth radii, pulls back the electric field as a covector and tapers the transformation from 1,000 to 1,500 km. This is a geometry sensitivity test. A second taper from 500 to 1,650 km gives 146.20 nT for both. These ceilings do **not** bound newly generated conductance, a self-consistent electric-field response, changed external sources or unresolved precipitation.

## Can uniform factors fix the waveform?

Test the entire three-minute horizontal rate as a complex time series. Let $p,h$ be the two-cap Pedersen and Hall contributions, $r$ the rest of native MAGE, and $y$ the observed signal. Relax constant multipliers to arbitrary complex coefficients per site, even permitting different rotations. Let $Q$ project off the span of $p,h$. For unknown azimuth the smallest possible relative residual is

$$
\min_{|a|=1}\|Qy-aQr\|/\|y\|.
$$

Choose the phase of the inner product, then repeat with conjugated data to allow reversed handedness. This gives a lower bound for real constant multipliers at fixed electric field. It is a diagnostic fit to the same data. At +45 s the minimum errors are **42.1% and 48.7%** for DED and KAKO. Over every integer shift from +30 to +50 s the minima are 37.2% and 45.2%. Degree 90 changes these minima by under 0.1 percentage point from degree 160.

The coupled tests change the field as well. Multiplying Hall alone by four in the 6/4 replay brings the last horizontal changes to 182 and 192 nT against 216 and 204. At Poker Flat it predicts 112 nT against 21. The 6/4 whole-line model gives second peaks 1.86 and 1.99 nT/s, versus 1.74 and 1.84 with lower inertia. The paired 6/4 radial-energy control gives spacings of 50 s at both sites but second-to-first ratios of only 1.14 and 1.04. The 12/7 whole-line replay gets the second peak within 2 s at both sites but still misses the first by 13–16 s. The [network timing advantage](SC_ATTRIBUTION.md) survives as a reason to study whole-line magnetic energy. These local pulses do not establish a unique induction law.

## Reproduction

Use the event files in [SC_AMPLITUDE.md](SC_AMPLITUDE.md) and the five lowercase codes in [sc_gmag.py](sc_gmag.py). Download the v01 CDFs from [NASA SPDF](https://spdf.gsfc.nasa.gov/pub/data/themis/thg/l2/mag/), install cdflib, then run the following with the existing archive and definitive data in the locations in the script.

```sh
python -m experiments.gap_native.sc_gmag /path/to/cdfs /path/to/fine.npz
```

For the primary bound use the 107-site definitive dictionary as `minute` and the Dong archive path as `archive`.

```python
import numpy as np
from experiments.gap_native import sc_aurora as au
from experiments.gap_native.sc_overlap import pair_kernel, conductance_weights, relocation_gain

pair = [list(minute["codes"]).index(s) for s in ("BRW", "DED")]
coords = minute["coords"][:, pair]
up, _, ned = au.pair_frame(coords)
fields, _ = au.spectrum(archive, minute, cuts=(180,))
v = au.transport(up, ned, fields[180][pair])[:, :, -1]
axis = v.mean(axis=0)
axis /= np.linalg.norm(axis)
theta, p, h, et, ep = au.cap_fields(archive)
k = pair_kernel(coords, axis, theta)
weights = conductance_weights(k, theta, et[:, 0], ep[:, 0])
gain = relocation_gain(weights, (p[:, 0], h[:, 0]), theta, 280, 60)
print((v @ axis).sum() + gain)
```

Credit NASA/SPDF and THEMIS GMAG, the USGS Geomagnetism Program (DED), the University of Alaska (KAKO and POKR), NASA contract NAS5-02099, INTERMAGNET and contributing observatories. SRI International operates AMISR for NSF. See [SC_ATTRIBUTION.md](SC_ATTRIBUTION.md) for additional credits and the radar source. No raw observations are redistributed.
