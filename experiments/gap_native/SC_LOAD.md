# The magnetic response of the lower region

**For the global axial compression, retain stiff field lines below the cut. Allow normal flux to change there.** In the 24 October 2011 test a single dipole calculation with a conducting sphere at 6350 km reproduced the outward field of the stiff IGRF calculation to 0.29%. The same geometry recovers MAGE’s imposed reflecting radius from the archived fields. The data test the simulation with its own boundary. They cannot establish the real magnetosphere’s reflection coefficient.

## One scalar magnetic response

Use the [outward and inward conventions](SC_RETURN.md) for the axial dipole at radius $a$. Write $b=\psi'/a=b_i+b_o$, so the physical tangential perturbation is $-b\sin\theta$, the radial coefficient is $B_r=2\psi/a^2$ and $s\psi/a=c(b_i-b_o)$. Here $c$ is the exterior characteristic speed. In a current-free stiff layer $\psi''=2\psi/r^2$. Set $\psi(r_*)=0$ at the conducting radius. The regular and irregular solutions give

$$
\psi=C(r^2-r_*^3/r),\qquad
d=\frac{\psi(a)}{\psi'(a)}
=a\frac{1-(r_*/a)^3}{2+(r_*/a)^3}.
$$

Two tests follow from the same length $d$.

$$
B_r=\frac{2d}{a}b,\qquad
\frac{b_o}{b_i}=\frac{1-sd/c}{1+sd/c}.
$$

The equivalent time equation is $(d/c)\dot b + b=2b_i$. Only one scalar is needed in a standalone exterior calculation. Inside the coupled solve the magnetic trace already exists. In either case the response has unit modulus at real wave frequencies for this perfect conductor. Its phase comes from storage in the magnetic field. Fixing flux at the cut itself sets $d=0$ and removes that phase. For $a=1.5$ archive Earth radii and $r_*=6350$ km, $d=2953$ km.

[static_return](sc_load.py) also admits a layered Earth and an isotropic sheet. Use $q=g(s)(R_*/R_I)^3$, where $g$ is minus induced over applied radial field at the Earth reference sphere. The tangential jump raises the logarithmic derivative at the sheet to $y=(2+q)/(1-q)+s\mu_0 R_I\Sigma$. Replace $(r_*/a)^3$ in $d$ by $[(y-2)/(y+1)](R_I/a)^3$. This follows by continuing the two powers of $r$ across the gap. This scalar check omits all currents there. The coupled calculation keeps the field-line currents and the anisotropic sheet.

For a standalone test, use the same Laplace grid as [radial_return](sc_return.py). The scalar case needs no fit to either simulation or station data.

```python
from experiments.gap_native.sc_load import static_return
from experiments.gap_native.sc_return import radial_return

wall = static_return(s, radius_m[0], speed_mps[0], earth=1.0)
reflected, inward = radial_return(s, radius_m, speed_mps, 1, wall)
```

Here `earth=1.0` selects the conducting sphere. Setting `wall=1.0` instead imposes fixed flux at the first radial node.

## Put the wave into the existing magnetic work

Let $p=Tz$ be the dipole coefficient of the magnetic scalar potential on the enclosing sphere. The particular field ends on the shaped terminals inside it. Hence $b=-\mu_0 p/a$. Use both the geographic and cap parts of the trace, projected onto the solar magnetic axis at 18:29 model UTC. For $N=4\pi/3$ the old decaying vacuum contribution to the frequency matrix is $2s\mu_0 aN T^\top T$. Use the inward condition to eliminate $B_r$ from the surface work $sa^2 N B_r$. This gives the following updates to the condensed matrix and right hand side.

$$
\Delta M=2\mu_0 N(c-sa)T^\top T,\qquad
\Delta f=-4aNcT^\top b_i.
$$

The other outer harmonics retain their vacuum continuation. The interior trace $Pz$ at $R_I$ includes both the common potential and the sheet stream. For degree $n$ set $q_n=g_n(s)(R_*/R_I)^{2n+1}$. Replace the regular interior coefficient $n$ in the magnetic Gram matrix by

$$
n\frac{(n+1)(1-q_n)}{n+1+nq_n}.
$$

This applies the Earth response once to the total field. Do not append a second image reaction or drive the same channel with archived total fields. The old vacuum divergence and power residuals assume different boundary data. [boundary](sc_load.py) audits the reconstructed sheet and leg currents against
$2Na^2c(|b_i|^2-|b_o|^2)/\mu_0$,
including shear escape, lower-region work and storage. Work fractions omit the common sinusoidal factor of one half. At positive real part of $s$, storage contributes to the balance.

### A spurious shear loss

An azimuthal current constant around a ring of fixed apex label does zero work against every single-valued gradient voltage, since the integral of $\partial_\phi U$ is zero. The smooth rotational basis misses some of these loops near the join. For an aligned dipole with a uniform 5 S sheet and no Hall current, symmetry forbids axial compression driving shear. The three-profile projection leaked 4.97% of incident power into shear at 60 s. Take the union of the smooth rotations and one loop per quadrature ring, orthonormalized in the terminal power metric. Suppress the planar fast jump on this subspace because the global magnetic boundary supplies the compressional work. The aligned leakage drops below $10^{-14}$ and the complex return agrees with the analytic sheet to within 0.0008 in the regression tests. This correction is local to this experiment.

## An archive test without an adjustable delay

Use the 10 s projected archive and the time window of [the return study](SC_RETURN.md). The radius unit here is 6378.10 km. Set $r_*=1.5$ radii from MAGE’s fixed face flux. Predict the change in radial field from the simultaneous tangential change, with **no wave speed, time shift, or fitted parameter**. Errors are norms of residuals relative to the archived radial changes. Slopes are through the origin and used only as diagnostics.

| Test radius | Predicted slope | Measured slope, 20 s | Error, 10 s | Error, 20 s | Error, 30 s |
|---|---|---|---|---|---|
| 1.8 | 0.327 | 0.322 | 3.7% | 2.3% | 2.2% |
| 2.0 | 0.477 | 0.477 | 6.5% | 2.9% | 2.3% |
| 2.2 | 0.590 | 0.603 | 11.6% | 5.7% | 4.1% |
| 2.4 | 0.674 | 0.709 | 18.6% | 10.5% | 7.4% |
| 3.0 | 0.824 | 0.896 | 52.3% | 35.3% | 23.0% |

At 2 radii the measured slope 0.47685 implies $r_*=1.501$ from $a[2(1-X)/(2+X)]^{1/3}$ for slope $X$. This is an effective radius in one simulation. Farther out, dynamics and departures from the single-mode approximation matter. At 1.6 the error is 6.3% and the [near-wall cell interpolation](SC_RETURN.md) is suspect.

A separate prediction uses the incoming record at 4 radii only. Keep propagation outside 2 radii and replace the region from 1.5 to 2 by the analytic law. At 2.8–3.8 radii the outward 20 s error is **11.8%** versus 12.1% for full radial propagation and 43.4% for simply moving fixed flux to 2. The two better predictions differ by 5.2% of the propagated result. This one event gives no basis for claiming one of them superior. Moving the approximation out to 2.6 raises the error to 25.7%.

## Replacing the simulation boundary

Now apply the wave at 1.5 radii. Use the same incoming series at 4 radii with frozen projected Boris inertia between 1.5 and 4, initial perturbation zero at 18:28:20. Compare 20 s changes centered from 18:29:20 through 18:31:50 at ten withheld radii from 2.0 to 3.8. No ground clock correction applies to this within-run test.

| Load | Outward error against MAGE | Tangential B error against MAGE | Outward difference from stiff IGRF |
|---|---|---|---|
| MAGE fixed flux | 14.3% | 11.5% | 28.16% |
| Matched load at 1.5 | 61.9% | 39.6% | 52.41% |
| Perfect conductor at 6350 km | 28.5% | 20.2% | 0.29% |
| Coupled stiff IGRF, layered Earth | 28.4% | 20.2% | 0 |
| Coupled IGRF, two inertial profiles | 28.5% | 20.2% | 0.44% |

Use the fixed-flux case to check the archive. The last three rows change the physics under the same incident wave. Their mutual agreement tests a reduction. The archive cannot validate the replacement boundary against nature. The transverse degree-one controls give 45% and 55% outward error even with fixed flux. A scalar axial approximation cannot predict a general nonaxisymmetric return or local auroral currents.

At a 60 s period the stiff IGRF response has amplitude 0.99388 and phase delay 6.11 s at 929 km/s. Of incident power, 0.50% goes to the sheet, 0.29% to shear and 0.44% to the lower region. Removing Earth induction gives 0.877 and 7.54 s. The Québec Earth gives 0.988 and 6.15 s. The geometric conductor gives 1 and 6.14 s and cannot predict dissipated power. Keeping the same interior and changing just the characteristic speed to the uncapped archive value of 2502 km/s gives 0.9975 and 2.34 s for IGRF. Neither speed is an observation of the cold plasma. Phase delay depends on frequency. It is distinct from travel time and the ground clock offset.

### Accuracy and scope

Use the same 24-longitude IGRF chart, actual 18:29 TIE-GCM conductances without a floor, $R_I=6500$ km, BC layered Earth through degree 8, shear escape at 1000 km/s and join at 1.4 radii. Between the shaped ends and 1.5 only the magnetic continuation is retained. Moving the join to 1.30 or 1.48 changes the 60 s amplitude by less than 0.001 and phase delay by less than 0.01 s. Replacing escape by the synthetic paired shear delay gives 0.9940 and 6.11 s. Halving or doubling both conductances gives 0.9947 or 0.9927. These tests constrain the returned dipole more tightly than its small loss channels.

Refining the magnetic and sheet calculation from 293 to 727 global unknowns changes the 60 s result to 0.99393 and 6.13 s. The largest work residual in 6339 frequency solves across 11 runs was below $4\times10^{-14}$ of incident power. These include repeated frequencies. The table uses 0.5 s convolution quadrature with two radial subdivisions per interval. Halving both spacings changes stiff outward error from 28.37% to 28.40%. The two outward waveforms differ by 1.09%, while the geometric versus coupled difference stays at 0.29% on each grid. Use the latter as a paired model comparison.

For 20 s differences of centered 10 s means, adding two inertial profiles changes the outgoing signal by 0.27%, the degree-one horizontal field at the Earth reference level by 3.0% and sheet electric field by 7.9%, relative to stiff IGRF. The respective changes are 0.28%, 2.9% and 7.3% with finer spatial sampling at 1 s. Individual rapid electric samples are more sensitive to interpolation and the mass model. Keep inertia as a check for those observables. Retain propagation above the lower region. Do not apply a second reflected wave to a one-way replay that already uses total MAGE traces.

The [paired ground test](SC_PAIRED.md) compares the two returns under one incident wave. It separates changing the boundary from restoring a missing magnetic source in the archived ground calculation.
