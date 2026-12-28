# Does the modeled return suppress the auroral signal?

**Removing the delayed shear return makes the strongest stations slightly weaker.** The observed shortfall is much larger. A single coupled MAGE trajectory can test a proposed explanation but cannot determine the true feedback uniquely. Keep the stiff inductive model for minute changes.

## What the archive measures

Take the 24 October 2011 IGRF cut from the [sudden commencement replay](SC_REPLAY.md). Use the archived MHD electric field and dipole-subtracted magnetic field before any vacuum continuation. Subtract the first frame at 18:25 model time from both. With outward unit normal $n$, the inward quadratic perturbation flux is

$$
F=\delta E\cdot(n\times\delta B)/\mu_0 .
$$

It excludes the cross terms with the background. Its integral includes energy crossing the cut in any direction. It does not measure ionospheric heating. For an outward unit tangent $t$ to the model field and any reference speed $c>0$, form

$$
F_{\rm in,out}=\frac{n\cdot t}{4\mu_0 c}
\left|\delta E_\perp \pm c\,t\times\delta B\right|^2 .
$$

The difference gives the normal projection of the field-aligned flux exactly. The individual powers depend on $c$. In particular, their ratio cannot be read as a reflection coefficient.

On the +45 s spacecraft clock, the 18 frames in 18:30–18:33 give 126.16 GW net inward on 864 samples and 126.18 GW on 7,776. On the fine surface the field-aligned part contributes 101.96 GW. The remaining 24.22 GW would be missed by a shear-only interpretation.

| Footpoints above 60° absolute magnetic latitude | Frames | Net inward GW | Projected inward GW | Projected outward GW |
|---|---:|---:|---:|---:|
| 18:31:00–18:31:30 | 3 | 147.2 | 159.6 | 24.5 |
| 18:31:30–18:33:00 | 9 | 144.7 | 274.1 | 139.1 |

Use $c=1000$ km/s and the same 18:25 centered dipole latitude convention as for the stations. The outward-to-inward ratio grows from 0.154 to 0.507. At 500 and 2000 km/s it grows from 0.193 to 0.371 and from 0.317 to 0.691. Both directional powers increase while the net stays nearly constant. Three early frames cannot establish a propagation time or tell where the later outward field originated.

## Change only the return

For the coupled solve use the terminal voltage $V$ and conjugate outward **jump** current $I$ after removing the decaying potential field. These coordinates account for the magnetic continuation inside the variational model. Their work is distinct from the raw flux above.

Write the local characteristic impedance as $LL^\mathsf{T}$. With $v=L^{-1}V$, $u=L^\mathsf{T}I$, define the outgoing and incoming amplitudes $a=(v+u)/2$ and $b=(v-u)/2$. Then $\mathrm{Re}(I^\dagger V)=|a|^2-|b|^2$. At each Laplace point the existing reference condition is

$$
b=b_0+S(a-a_0)=g+Sa,\qquad g=b_0-Sa_0 .
$$

Here $S$ is the [assumed exterior](fast_exterior.py), with the synthetic tube delays and the outgoing fast response. Subscript zero denotes the archived pair. Every candidate $S$ has a compensating $g$ that fits this history exactly. Even imposing passivity does not make $g$ an independently measured driver.

Let $S_f$ allow shear escape while retaining the fast response. There are two different experiments.

* **Keep the archived pair.** Use $b=b_0+S_f(a-a_0)$. This tests the return of changes relative to MAGE. It also changes the inferred source by $(S-S_f)a_0$.
* **Keep the inferred source.** Use $b=g+S_f a$. This removes the modeled return of the original launch as well. To do this with the same solver, use the reference $V_*=Lg$, $I_*=-L^{-\mathsf{T}}g$. Its outgoing amplitude vanishes. Reinstating $S$ reproduces the original ground coefficients to $2.4\times10^{-14}$ relative norm or better.

This uses the full projected return operator, including the fast channel even when all shear delays are infinite. There is no new state, fitted amplitude or lag.

## Ground comparison

Use the [same stations and filters](SC_AMPLITUDE.md), fixed 18:25 TIE-GCM conductance, 6/4 solve, 48/11 reciprocal observation and BC Earth induction at fixed currents. Report RMS horizontal vector length for the four differences of minute means from 18:29 through 18:33, divided by 60 s. The [13 strongest stations and Alaska pair](SC_AURORA.md) were selected using the observations. They are descriptive checks.

| Case | All 107 | High 24 | Strongest 13 | BRW | DED | Pair contrast |
|---|---:|---:|---:|---:|---:|---:|
| Observed | 0.666 | 1.280 | 1.697 | 2.726 | 1.983 | 0.560 |
| Delayed return | 0.396 | 0.706 | 0.897 | 0.510 | 0.485 | 0.137 |
| Escape, archived pair | 0.384 | 0.698 | 0.890 | 0.494 | 0.455 | 0.158 |
| Escape, inferred source | 0.374 | 0.678 | 0.865 | 0.438 | 0.397 | 0.172 |

Units are nT/s except for the dimensionless contrast. The RMS difference of the two signed predictions at fixed source is 0.066 nT/s on the 13 sites, compared with 1.051 nT/s error with return. Even if the entire difference pointed toward the missing signal, it could reduce that error by at most about 6.3% by the triangle inequality. The actual error rises to 1.068 nT/s. The network error rises from 0.410 to 0.419 nT/s.

Vary one input at a time. Infer the source anew for each row and keep it fixed **within** that row. Changing terminal speed changes the modeled exterior as well as the normalization. The delay and speed controls are sensitivity tests, without recalibration to the magnetometers.

| Strongest 13, nT/s | Return | Escape |
|---|---:|---:|
| Half delay | 0.896 | 0.884 |
| Double delay | 0.885 | 0.884 |
| 500 km/s | 0.844 | 0.820 |
| 2000 km/s | 0.916 | 0.887 |
| Québec Earth | 0.808 | 0.777 |
| 2.5 s step instead of 5 s | 0.897 | 0.863 |
| Solve degree/order 8/5 | 0.912 | 0.878 |
| 36 × 48 rays per cap | 0.891 | 0.857 |

Doubling the quadrature from 18 × 24 to 36 × 48 changes the signed predictions at the 13 stations by 0.100 nT/s with return. That exceeds the change from removing the return on either grid. The aggregate amplitude result survives refinement, but quantitative attribution at individual stations is less secure.

For centered 20 s changes at 43 stations, switching the return at fixed source changes signed predictions by 0.197 nT/s. Halving the 5 s step alone changes them by 0.278 nT/s with the return enabled. These records do not validate rapid feedback.

The evidence disfavors this particular return as the main cause of weak minute amplitudes. The test cannot rule out other same-end reflection, exchange between tubes, errors in the incoming disturbance, regional induction or inadequate spatial resolution. An earlier [held-out forecast](INDUCTIVE_VALIDATION.md#test-using-the-dong-mage-archive) beats persistence for broad exchange but fails for the full incoming vector. Establishing causation would require an independent change of the load under comparable external driving or independent measurements of the driver.

## Reproduce from the original files

The following uses the Dong archive and definitive IAF files. Ground observations enter only after solving. Times in the power dictionary are seconds since 18 UTC on the corrected clock.

```python
from pathlib import Path
import numpy as np
from experiments.gap_native import sc_replay as sc
from experiments.gap_native.sc_amplitude import drivers
from experiments.gap_native.sc_earth import PROFILES, SPHERE, induced
from experiments.gap_native.sc_feedback import raw_power
from experiments.gap_native.sc_ground import definitive, ground_rows, minute_means, rms

archive = Path.home() / "Gamera_Dong"
power = raw_power(archive, cols=72, rows=54)
print(power["high", 1860, 1890, 1000])
chart = sc.background("igrf", 24, epoch=sc.EPOCH)
v, i = drivers(chart, archive)
tie, = archive.glob("11OcA_sech_tie*nc")
model = sc.assemble(
    chart, **sc.discretization(6, 4), order=0, speed=0,
    terminal_speed=1e6, conductance=sc.conductances(tie), trace_modes=(48, 11),
)

def run(delay, infer=None):
    return sc.replay(model, sc.TIMES, v, i, delay_scale=delay, infer_delay_scale=infer)

runs = [run(1), run(1, 1), run(None), run(None, 1)]
base, check = [x["br"] for x in runs[:2]]
print(np.linalg.norm(check - base) / np.linalg.norm(base))
obs = definitive(Path.home() / "mag2011")
reg, n = ground_rows(obs["coords"])
perfect, _ = ground_rows(obs["coords"], SPHERE)
image = (reg - perfect) / (SPHERE / sc.RE) ** (2*n + 1)
strong = np.isin(obs["codes"], "BLC BRW CBB DED DRV GDH IQA NAQ RES SBA THL VOS YKC".split())
use = np.isin(obs["seconds"], np.arange(29, 34) * 60)
measured = np.diff(obs["xyz"][:, :2, use], axis=-1) / 60
print(rms(measured), rms(measured[strong]))
for x in runs:
    t, secondary = induced(x, PROFILES["BC"])
    field = reg @ x["br"].T + image @ secondary.T
    pred = np.diff(minute_means(t, field), axis=-1) / 60
    print(rms(pred), rms(pred[strong]), rms(pred - measured))
```

For a different delay multiplier $d$, compare `run(d)` to `run(None, d)`. For the time-step check, set `dt=2.5` in both replay and induced. For the 20 s check, use the same observation operator at the one-second stations and `sc_ground.rates(t + 45, field, np.arange(1800, 1981))`.

For the denser ray test, keep the original 36 × 24 quadrature for the degree-eight vacuum continuation, sample the local archive on 36 × 48 rays, and hold the readout at 48/11. For example, after defining `tie`, replace the chart, inputs and model as follows.

```python
quad = sc.terminals(sc.background("igrf", 24, epoch=sc.EPOCH), rows=36)
chart = sc.background("igrf", 48, epoch=sc.EPOCH)
mesh = sc.terminals(chart, rows=36)
b, e = sc.dong_fields(np.vstack((mesh.xyz, quad.xyz)), sc.TIMES, archive)
j = len(mesh.xyz)
v, i, _ = sc.reference(mesh, b[:, :j], e[:, :j], quadrature=(quad, b[:, j:]))
model = sc.assemble(
    chart, **sc.discretization(6, 4, rows=36), order=0, speed=0,
    conductance=sc.conductances(tie), trace_modes=(48, 11),
)
```
