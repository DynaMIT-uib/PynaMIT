# How much current do the Alaska stations resolve?

**The main change is about 3.6 times stronger in a 1,000 km section. The intrinsic width is unresolved.** A smooth inversion suggests a narrower peak, but the same procedure also narrows a known MAGE source. The station data demand a much larger change and a stronger spatial gradient. Inferring the shape requires assumptions about how the current varies between stations.

This is an observation diagnostic for 24 October 2011. No new simulation, ionospheric state or fitted driver enters the forward model. All currents below are **changes between minute means**, with signs for 18:33 minus 18:32 UTC unless otherwise stated. An equivalent sheet at 6,500 km reproduces the magnetic signature below all external currents. It includes remote sources and cannot identify the local Hall current, field-aligned current or precipitation.

## A direct observable without upward continuation

At geocentric radius $R$ write $q=R/R_I$ and convert the measured field to a current in A/m,

$$
D=-q\,\hat r\times\Delta B/\mu_0 .
$$

For a perfect conducting sphere through the site, $D$ is exactly the Poisson average of the equivalent current $K$. To see this, insert the [stream relation](SC_AURORA.md) into the sum of the regular and reflected horizontal harmonics. The factors $1/n+1/(n+1)$ cancel $n(n+1)/(2n+1)$. The operator $\hat r\times\nabla_\Omega$ preserves degree in Cartesian components. Thus $D_n=q^n K_n$, or

$$
D(\hat r)=\int \frac{1-q^2}{4\pi(1-2q\hat r\cdot\hat r'+q^2)^{3/2}} K(\hat r')\,d\Omega'.
$$

This positive normalized kernel smooths even an infinitely narrow current. With a finite conductor the observation still exists, but it also includes the Earth's response in time. Treat the perfect-sphere bound on the maximum current as conditional. Use the [BC layered Earth](SC_AMPLITUDE.md) for the main comparison.

| Magnitude of D, A/m | Observed | MAGE with BC |
|---|---:|---:|
| Barrow (BRW) | 0.244 | 0.055 |
| Deadhorse (DED) | 0.168 | 0.060 |
| Length of the Cartesian vector difference | 0.095 | 0.007 |
| RMS over the 13 strongest stations and four changes | 0.079 | 0.043 |

A uniform gain cannot reverse the ranking of BRW and DED. The spatial difference also includes a change of direction. At a common ideal ground radius of 6,359 km, MAGE gives 0.060 and 0.067 A/m. With both vectors transported to their midpoint, the observed angle is 16° against 5° in MAGE with BC. In this 107-site set the nearest third observatory, College, is about 612 km from DED. [THEMIS GMAG](SC_OVERLAP.md) supplies one-second data at DED and a held-out site at Kaktovik, roughly 196 km east of DED.

In the common-radius ideal limit, the kernel gives a peak lower bound of 0.244 A/m somewhere on the shell. Rotating the input sheet through the station separation while holding its Cartesian components in a common frame changes the average by at most that arc length times the largest surface derivative. The 313 km separation at the source shell therefore requires a maximum derivative of at least 0.305 mA/m per km, compared with a similarly averaged MAGE difference of 0.031 mA/m per km. These bounds constrain the whole equivalent sheet. They do not fix a particular ribbon's peak or width.

## Reconstruct and test the same quantity twice

Use north and east changes between five successive definitive means from 18:29 through 18:33 at 107 stations. Apply the +45 s clock correction to the simulation before filtering. Keep the [original MAGE spectrum](sc_aurora.py) and also treat its station predictions as synthetic data. Use identical sampling, weights, shell radius and Earth response in both inversions. No MAGE map enters the observation fit.

Represent the applied radial field at Earth by 5 s increments from a zero perturbation at 18:25 model time. The steps are integration variables. The observations provide no 5 s time resolution. For each degree write the four observed changes as a sum over degrees of

$$
B_n X_n C^\mathsf T + J_n X_n D_n^\mathsf T .
$$

Here $X_n$ contains the increments by order and time, $B_n$ evaluates regular fields at WGS84 stations and $J_n$ is the perfect-image contribution. $C$ filters unit steps to minute differences. The time matrix $D_n$ applies the causal layered Earth response before the same filter. The image uses the same applied current as the direct field.

For the linear map $A$ above, choose the least squared change in the sheet under a specified spatial norm. With Schmidt coefficients of the stream $\chi$, the objective is proportional to

$$
\sum_{t,n,m} \frac{[n(n+1)]^{1+p}}{2n+1}\, |\delta_t\chi_{nm}|^2 .
$$

Use $p=1$ for the radial curl of the sheet change. This penalizes spurious local loops. Compare with $p=0$ for sheet change alone and $p=2$ for a smoother reconstruction. Let $W$ be this diagonal norm in applied-field coordinates. The solution $W^{-1} A^\mathsf T (A W^{-1} A^\mathsf T)^{-1} y$ requires just an 856-row Gram solve for the two horizontal components. [The implementation](sc_inverse.py) forms the Gram matrix by degree and returns the four filtered applied changes. Horizontal interpolation is exact by construction.

### The section

Use the same [great-circle section](SC_AURORA.md) normal to the modeled ribbon through the BRW–DED midpoint. The normal is the MAGE pair-mean field direction at +45 s, fixed before examining the station fit. Evaluate $-d\chi/dx$ and integrate it from −500 to +500 km. The integral equals the stream difference between those endpoints. This is a signed current crossing a fixed section. Its units and integration window differ from the earlier positive integral over 7,500 km.

| Source or reconstruction | Peak A/m | FWHM km | Signed change kA |
|---|---:|---:|---:|
| Full MAGE, degree 180 | 0.087 | 1,252 | 66 |
| MAGE through the stations, p=1 | 0.091 | 1,061 | 69 |
| Ground observations, p=1 | 0.425 | 666 | 250 |
| Ground observations, p=0 | 0.691 | 242 | 200 |
| Ground observations, p=2 | 0.409 | 1,157 | 253 |
| Ground observations including down, p=1 | 0.393 | 709 | 245 |

The horizontal fits for powers 0, 1, 2 and 2.25 reproduce all four increments to within 0.000003 nT on direct resynthesis. The matched ratio is 3.64 for the integral and 4.70 for the peak at $p=1$. For $p=0$ the inversion of MAGE alone produces a 428 km width from a 1,252 km source. A stronger smoothness penalty ($p=2.25$) can fit the observations with a 1,226 km width, though it predicts withheld stations poorly. This range measures sensitivity to the assumed norm. It has no statistical coverage interpretation. Retaining the unresolved MAGE component by adding the inversion of the residual to the original MAGE sheet gives 247 kA and 653 km at $p=1$.

* The matched integral ratios for +30, +35, +40, +45 and +50 s are 4.85, 4.27, 3.89, 3.64 and 3.51. Only MAGE is shifted. A 15° rotation either way at +45 s gives 3.58 and 3.69. Halving or enlarging the section to 500 or 2,000 km gives 3.73 and 3.45.
* Changing the degree from 180 to 100 gives 250 versus 69 kA. A 110 km sheet gives 234 versus 65 kA. The Québec and ideal conductor controls give 284 versus 68 and 226 versus 69 kA.
* Leave out all components and times at one station at a time. The relative error in the omitted horizontal changes is 0.67 network-wide and 0.44 over BRW and DED, compared with 0.50 and 0.16 for synthetic MAGE data. Predicting the down component from the horizontal fit gives relative error 1.06. These tests limit local interpretation.

## What is missing in the MAGE source?

Reconstruct the ReMIX sheet from the two cap potentials and conductances on fixed geographic points. For radial dipole direction cosine $d$ and local east, north components, eliminating vertical current gives $K_P=\Sigma_P(E_e,E_n/d^2)$ and $K_H=\Sigma_H(-E_n,E_e)/d$. Project both onto divergence-free sheet harmonics through degree 90, extend by zero off the caps, and apply the same BC reflection and station rotations. Keep the difference from the full prediction as an unassigned remainder. This diagnostic separates magnetic signatures, without attributing all of the remainder to a particular physical source.

| Projected change along the section, nT | BRW | DED |
|---|---:|---:|
| Measured | 313.5 | 208.4 |
| MAGE with BC | 71.2 | 77.4 |
| ReMIX Hall | 52.3 | 49.9 |
| ReMIX Pedersen | 11.5 | 17.7 |
| ReMIX combined with 18:25 conductances held fixed | 61.7 | 64.7 |

Hall and Pedersen contribute about 131 of the modeled 149 nT sum. The sum changes by about 5 nT upon freezing the conductances at fixed electric field. Matching the 522 nT observed sum with the remainder fixed would require about 3.84 times the modeled sheet perturbation. At +45 s the required ratio of the two sheet contributions is 1.54. Any nonnegative combination of the two fixed patterns gives at most 1.05. At +30 s the projected ratio alone is feasible. Even the best two independent nonnegative multipliers leave 20–24% of the observed horizontal vector norm unexplained across the five tested clock offsets. These are diagnostic rescalings only.

Thus an amplitude error alone misses a spatial change. The [sampling limit](SC_AURORA.md) and [return sensitivity](SC_FEEDBACK.md) constrain two explanations but cannot identify which combination of external forcing, local electric field, spatial conductance, current closure or regional Earth response caused it. There is no basis here for fitting a gain or changing the reduced solver.

The [independent radar and induction tests](SC_ATTRIBUTION.md) now separate the simulated electric and conductance terms and test how the current responds when the field can adjust.

## Reproduce the central comparison

Run in the NumPy environment at repository root. The section uses the same MAGE direction for all reconstructions. Change the power to test spatial ambiguity. For the clock control, change the delay in the forward spectrum and cap comparison only.


```python
from pathlib import Path
import numpy as np
from experiments.gap_native import sc_aurora as aurora
from experiments.gap_native.sc_ground import definitive
from experiments.gap_native.sc_inverse import reconstruct, resolved_change, withheld

archive = Path.home() / "Gamera_Dong"
sites = definitive(Path.home() / "mag2011")
coords = sites["coords"]
idx = [list(sites["codes"]).index(c) for c in ("BRW", "DED")]
fields, truth = aurora.spectrum(archive, sites, cuts=(180,), delay=45)
records = np.stack([fields["observed"][:, :2], fields[180][:, :2]], axis=-1)
br, gram = reconstruct(coords, records, power=1)
pred = withheld(gram, records)
print("Relative error at omitted stations", np.linalg.norm((records-pred)[..., 0])/np.linalg.norm(records[..., 0]))
for key in ("observed", 180):
    k = resolved_change(coords, fields[key])
    print("Station strength", key, np.linalg.norm(k[idx, :, -1], axis=1))

pair = {180: fields[180][idx]}
for coeff in [br[..., 0], br[..., 1], truth]:
    line = aurora.section(coords[:, idx], pair, coeff, limit=180)
    x, k = line["km"], line["current"]
    window = abs(x) <= 500
    print("Peak A/m and signed kA", k[window].max(), np.trapezoid(k[window], x[window]))

up, _, ned = aurora.pair_frame(coords[:, idx])
v = aurora.transport(up, ned, fields[180][idx])[:, :, -1].mean(axis=0)
axis = v/np.linalg.norm(v)
spectra = aurora.cap_spectra(archive)
for key, values in aurora.pair_changes(coords[:, idx], spectra).items():
    print(key, aurora.transport(up, ned, values)[:, :, -1] @ axis)
```
