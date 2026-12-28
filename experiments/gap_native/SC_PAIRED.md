# Does a physical compressional return improve ground predictions?

**There is no robust improvement for the 24 October 2011 sudden commencement.** With the same incident axial wave, replacing the fixed-flux response barely changes the minute error and slightly increases the rapid error. The reflected wave is sensitive to the termination. Much less of this difference reaches the ground. A separate correction to the archived ground calculation matters more for minute changes.

## What can be changed offline?

Take the [radial propagation model](SC_RETURN.md) and the [stiff inductive load](SC_LOAD.md). Project the 61 MAGE frames from 18:25 to 18:35 UTC at 10 s cadence onto the axial SM dipole. At 4 model Earth radii prescribe only the incoming characteristic $(b-E_\phi/c)/2$. Here $b$ is the coefficient of $-\sin\theta$ in $B_\theta$ and $E_\phi$ denotes the coefficient of $\sin\theta$. Freeze the projected Boris speed profile at 18:29. Compute the outward wave separately for each termination. Reusing the observed total field while changing the outgoing wave would change the incident forcing.

At $a=1.5 R_E$ let $D$ be the uniform field from exterior sources and $U$ the radial dipole amplitude from interior sources. The radial coefficient multiplies $\cos\theta$. In the potential decomposition,

$$
B_r=D+U,\qquad b=D-U/2,\qquad D=(B_r+2b)/3.
$$

For a unit local incoming wave, the magnetic reflection coefficient $R$ gives $b=1+R$ and Faraday gives $B_r=2c(1-R)/(sa)$ in the Laplace domain. Fixed flux has $R=1$ and $D=4/3$ per unit local input. An artificial current screens the MHD domain at the wall. Exclude this current from the one-way ground calculation, as one would when integrating the exterior volume currents. The zero normal perturbation at the wall does not imply zero exterior excitation.

[sc_paired.py](sc_paired.py) computes $D_j$ for each termination per unit input at 4 radii, accounting for the different transmitted amplitudes. Divide the coupled station field for unit local incidence by its own $D$ to get the common linear transfer $G$. The two predictions are $G D_j$ times the **same** exterior input. This counts the layered Earth once, including its feedback. The fixed-flux branch is a one-way replay. The coupled branch lets the lower solution set its own return. A matched absorber ($R=0$) is a control.

Retain 2011 IGRF, stiff lines with induced FAC, 18:29 TIE-GCM conductances without a floor, a 1.4-radius join, 1000 km/s shear escape and the BC Earth profile through degree 8. Use the 24-longitude chart, 10 rows, 16 cells, one shell and degree/order 3/2, two radial subdivisions per interval and 0.5 s trapezoidal convolution quadrature. No local gain, station time adjustment or new plasma state is fitted.

## Paired ground test

Remove the entire axial dipole, including its image, from the [previous 6/4 stiff replay with BC](SC_AMPLITUDE.md). Replace it with each new axial prediction. All other harmonics are identical. This assumes the old axial component is interchangeable with the compressional prediction. It can also remove contributions from other drives. Check this assumption by adding only the predicted difference to the intact replay, and by changing the background.

Apply the established +45 s shift once to the simulation. Score signed geographic north and east rates using the square root of the mean squared vector error over stations and times. Take four differences of five filtered definitive minute means at 18:29–18:33, and centered 20 s differences at 181 one-second centers from 18:30 through 18:33. The latter overlap heavily.

| RMSE in nT/s | Fixed flux | Coupled | Matched | Sites improved by coupling |
|---|---:|---:|---:|---:|
| Minute | 0.419302 | 0.419437 | 0.419937 | 32/107 |
| 20 s | 0.995100 | 0.996702 | 0.992675 | 11/43 |
| 20 s below 30° absolute SM latitude | 0.326371 | 0.338167 | 0.314763 | 0/11 |

The RMS change in the predictions is 0.00458 nT/s at a minute and 0.02493 nT/s at 20 s. Subtracting two RMSEs measures something different. A perturbation helps only if it is sufficiently aligned with the original residual.

* At shifts of +30, +35, +40, +45 and +50 s the minute RMSE changes by −0.495, −0.311, −0.084, +0.136 and +0.302 pT/s. The corresponding rapid changes are +0.925, +1.235, +1.515, +1.603 and +1.457 pT/s.
* Applying only the difference to the intact replay gives 0.409916 → 0.409650 and 0.983882 → 0.985036 nT/s. With the restored archive below, replacing only the direct axial contribution and retaining ReMIX gives 0.419408 → 0.419401 and 1.066629 → 1.067536.
* All 17 variants at all five shifts increase rapid network RMSE in the replacement test. These are correlated sensitivity checks on one event. They vary grid, angular span, magnetic readout, conductance epoch, Earth, background, input radius, speed profile and geometric approximation. Removing the cap inside 4 radii cannot undo its influence on the archived input.
* A separate projection of the low-latitude horizontal data onto the axial pattern gives 20 s errors of 0.286 → 0.297 nT/s. The fixed and coupled peaks occur near 18:31:17 and 18:31:19, versus 18:31:55 observed. Their separation is smaller than the archive cadence. Both put too much of the rise early.

## Independent archive audit

The archived storm2.deltab.h5 product was configured to include all currents. Its axial radial and tangential dipole coefficients agree with an independent ReMIX sheet reconstruction within $1.1\times10^{-7}$ nT over all 61 frames. Dipole-meridian FAC paths have zero axial moment.

GAMERA d8a523d9 writes CODE currents. Ampère's law gives $4.581030371715\times10^{-9}/(\mu_0 R_E)$ in SI with $R_E=6378099.857$ m. For this EARTH, doJ configuration, CHIMP dc138746 uses in2G times $10^{-5}\times10^{-9}/(\mu_0 L_0)$ with in2G set to $10^{-5}$ and a length in cm (chmpunits.F90, chmpfields.F90 and calcdbutils.F90). This predicts a factor of $2.18\times10^{-13}$ relative to the physical current. The maps confirm effective suppression. They cannot resolve that precise factor. This finding is specific to this historical postprocessing path.

Integrate the 16 archived GAMERA tiles out to 30 radii, skipping the two inner layers as in CHIMP. The axial field spans 28.11 nT, or 28.24 and 28.20 nT skipping one or three layers. Including the artificial boundary layer gives 14.64 nT. Add the physical regular radial moments through degree 10 to the archived ground estimate and apply the same BC induction once by linearity. Continue the sum as a potential below the current system. The restricted volume alone need not be current closed.

| Minute RMSE in nT/s | Archived + BC | Restored + BC | Sites improved |
|---|---:|---:|---:|
| Below 30° | 0.23114 | 0.15389 | 24/25 |
| 30° to below 60° | 0.26821 | 0.21676 | 54/58 |
| 60° and above | 0.80488 | 0.80214 | 10/24 |
| All | 0.44360 | 0.41871 | 88/107 |

This improves the minute result at all five shifts. The 20 s error changes from 1.06715 to 1.06749 nT/s at +45 s. Keep the correction separate from the boundary experiment and from any replay already containing the exterior magnetic source.

## Numerical checks and scope

A direct prescribed-field solve reproduces the normalized lower potential and leg currents within $5.7\times10^{-12}$ relative error in the sampled tests. The maximum work residual across 2597 frequency solves was below $5\times10^{-15}$ of incident power. A separate Cartesian station calculation agrees within $4\times10^{-13}$ nT. For the restored source a direct Biot–Savart check at three times and six directions differs by at most 0.00142 nT in radial field. Degree 8 and 10 give 0.418712 and 0.418714 minute RMSE.

Keep the physical return for a two-way formulation that must account for energy exchange. Ground agreement here provides no reason to prefer it for one-way prediction. The experiment conditions on an archived incoming mode. It cannot recover later changes to that input from exterior feedback, other wave polarizations or a fully coupled rerun. The poor high-latitude fit remains.

The [peak timing study](SC_TIMING.md) locates the early compression in the archived currents and tests the Boris term, cold plasma mass and orbital timing independently.
