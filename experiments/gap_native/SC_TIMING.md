# Why does the axial ground peak arrive early on 24 October 2011?

**The archived first compression is sharpened by currents between 1.8 and 4 Earth radii. The Boris term supplies much of that current, yet removing it advances the first peak.** A slower, denser outer region can delay the signal enough to match the ground peak. That change alone leaves the second orbital rise too weak. The archive separates these effects within a conditional replay. It does not determine a unique physical transit time.

## Which clock and which peak?

Use the [paired ground experiment](SC_PAIRED.md) with the 2011 IGRF, stiff lines, induced FACs and BC Earth response. The observable is the signed horizontal magnetic change projected on the SM north dipole at the same 11 sites below 30° absolute magnetic latitude. Apply the established +45 s shift to the simulation once. Times below are seconds from 18:30 UTC. The MAGE frames are 10 s apart. The one-second grid for centered 20 s rates identifies the maxima of interpolated curves.

The observed maximum is at 115 s, the coupled prediction at 79 s and the fixed-flux prediction at 77 s. An independent reconstruction from [restored magnetospheric currents](SC_PAIRED.md) and the archived ground product peaks at 75 s. The original intact whole-line replay peaks at 170 s. The early peak specifically concerns the resolved compressional signal.

* With one low-latitude site omitted, the observed maximum spans 114–115 s. Longitude balancing and fitting the other dipole and quadrupole components leave it at 115 s. The lead is 28, 36, 38 and 44 s for 10, 20, 30 and 40 s differences.
* Extending the window through 18:34 gives observed maxima at 112 s on the dayside (4 stations) and 185 s on the nightside (7). Both features occur on the nightside. The coupled axial calculation peaks at 79 s in both groups. The groups sample different locations and longitudes.
* The centers of the positive rates over the original three minutes are 110 s modeled and 129 s observed. A timing claim depends on the waveform feature.

## The incident forcing already contains two rises

Fix the [incoming characteristic](SC_RETURN.md) at 4 radii. Its two strongest 20 s increases occur at 55 and 135 s. Hold it constant after the intervening minimum in rate at 95 s and separately drive the remaining increments. The two linear solutions sum to the original field. Moving the split by one frame leaves the first peak at 79 s and the second at 158 s. At the observed maximum the two contributions are −0.120 and +0.040 nT/s against +0.525 observed. The observation peaks between the two modeled increases.

A retrospectively chosen extra 36 s shift improves the axial rate RMSE from 0.297 to 0.172 nT/s. Test that interpretation against [independent GOES measurements](SC_COMPRESSION.md). For the two windows 0–80 and 80–180 s take the first crossing of half the net change in field magnitude. Interpolate the MAGE vectors to the spacecraft before taking magnitudes. Use 10 s UTC bins for GOES sensor 1.

| Satellite | First rise, observed minus modeled | Second rise, observed minus modeled | Remaining ground lead after aligning both |
|---|---:|---:|---:|
| GOES 15 | −1.8 s | +22.3 s | 23 s |
| GOES 13 | −5.7 s | +33.4 s | 17 s |

The last column stretches the modeled time axis to match both orbital markers, then recomputes the ground rates. Using peak-rate markers instead leaves 26 and 19 s. Both satellites already agree on the first rise within one frame. Neither measures the global incident wave. The [upstream pressure correction](SC_SHOCK.md) cannot simply be added to the empirical shift.

## Locate the source without a propagation model

Let $D(r)=(B_r+2b)/3$ be the spherical mean of the axial magnetic perturbation. Ampère's law integrated against the axial dipole gives

$$
D(a)-D(b_{\rm out})=\frac{1}{4\pi}\int_{a<r<b_{\rm out}}
\frac{[\mathbf r\times(\nabla\times\mathbf B)]_z}{r^3}\,d^3r.
$$

Check the left side using two magnetic surfaces and the right side using the archived volume currents. The RMS difference for the 1.8–4 shell is 0.000694 nT/s on a 0.119635 nT/s signal. The following are native centered 20 s rates **before** the ground response.

| Time | Outside 4 | Shell from surfaces | Shell from currents | Total at 1.8 |
|---|---:|---:|---:|---:|
| 18:31:15 | +0.188 | +0.339 | +0.341 | +0.527 |
| 18:31:55 | +0.076 | −0.107 | −0.106 | −0.031 |

The simulated shell first reinforces and later cancels the exterior field. Use the transverse acceleration in GAMERA d8a523d9, src/gamera/mhdgroup.F90, CellBoris. Crossing the momentum equation with the background field gives the approximation

$$
(\nabla\times\mathbf B)_\perp\simeq
\left(\mu_0\rho/B^2+c_B^{-2}\right)\mathbf B\times\partial_t\mathbf v .
$$

Evaluate each term locally using midpoint fields and density, consecutive velocities and $c_B=1000$ km/s. Compare like intervals. Average the two 10 s acceleration estimates, average the three field or current frames by Simpson quadrature and then take centered 20 s differences. [sc_timing.py](sc_timing.py) implements this for projected data. The volume check integrates cells independently.

At 75 s the volume-based shell rate after this averaging is +0.260 nT/s. Plasma accounts for +0.111 and Boris for +0.155. At 115 s these become −0.100, −0.049 and −0.050. Over three minutes the normalized residual is 3.5% with both terms and 55.5% retaining plasma alone on the same trajectory. A separate radial quadrature gives 3.4% and 55.7%. With trapezoidal time averaging the volume residual rises to 18.5%. The two-term approximation omits advection, pressure, field-aligned currents and numerical stresses. Its projected residual increases to 28% from 4 to 6.6 radii and exceeds 100% from 6.6 to 7.4.

## Change the physics and recompute the wave

Prescribe the same incoming signal in the **original** impedance at each selected outer radius. Match both magnetic and electric fields when changing the interior speed. Recompute propagation and the outgoing wave with the [same lower transfer](SC_LOAD.md). For the archived fixed-flux control, incident data at 4 and 6.6 predict the regular field rate at 1.6 with 9.0% and 14.4% relative error over 18:29:20–18:31:50 model UTC. The error reaches 65% from 7.4. Treat the longer paths as sensitivity tests.

| Input radius | Mass treatment | Radial flight to 1.5, s | Ground peak, s | Axial RMSE, nT/s |
|---|---|---:|---:|---:|
| 4 | Archived + Boris | 20.4 | 79 | 0.297 |
| 4 | Archived, no cap | 12.4 | 70 | 0.233 |
| 6.6 | Archived + Boris | 37.3 | 83 | 0.328 |
| 6.6 | Archived, no cap | 15.6 | 62 | 0.221 |
| 6.6 | Filled, 1 amu | 37.6 | 84 | 0.250 |
| 6.6 | Filled, 2 amu | 50.6 | 98 | 0.184 |
| 6.6 | Filled, 4 amu | 69.0 | 117 | 0.097 |
| 6.6 | Filled, 6 amu | 83.2 | 131 | 0.165 |

Flight is the integral of inverse speed. The peak also depends on geometric dispersion and interference. Removing Boris reduces the 4-radius peak from 0.776 to 0.568 nT/s but makes it earlier. Retaining two or four lower inertial profiles, changing conductance epoch, changing Earth profile, refining the grid and changing the frozen time give peaks at 79–80 s with the original 4-radius input and cap.

The filled cases are **exploratory**. Above 3 radii set a floor of $1390(3/L)^{4.8}$ electrons per cubic centimeter times the stated mass per electron, using dipole $L=r/\cos^2\lambda$ in Earth radii. Apply it before the angular projection of inverse speed squared, with no Boris term. It extrapolates the [existing profile control](SC_RETURN.md). No event-specific measurement fixes this mass. Cutting off the 4 amu floor beyond L of 5, 6 or 7 gives peaks at 89, 102 or 115 s. Holding the incident wave at 4 instead gives 88 s even with the full 4 amu floor. The change outside 4 is essential to this explanation.

The heavy 4 amu trial at 6.6 reduces the low-latitude paired vector rate error from 0.368 to 0.217 nT/s. Over all 43 rapid sites it moves 1.0005 to 0.9845 and worsens the high-latitude subset. Test the orbital consequence by adding only the predicted change of the returned axial vector relative to fixed flux to the archived vector at each spacecraft before taking magnitudes. The second increase falls from 19.29 to 15.73 nT at GOES 15 against 38.73 observed and from 17.16 to 13.59 nT at GOES 13 against 34.56. The late increment worsens across +30 to +50 s. The rate RMSE improves slightly at both satellites. The cumulative field error increases.

**Decision.** Retain stiff lower field lines. Separate uncertainty in the incident waveform and exterior plasma mass from the lower boundary. The artificial inertia is important for the observed simulation dynamics. Its local removal cannot supply the missing delay. The data do not identify how changing it everywhere would alter the incoming wave. An independent constraint on cold mass or on the directional electric and magnetic fields between 4 and 6.6 radii would discriminate the alternatives.

The [pre-event cold plasma test](SC_COLD.md) uses THEMIS potential and GOES magnetic oscillations to compare two profiles at equal outer density. It tests the timing result against independent orbital and ground observations without rerunning MAGE.
