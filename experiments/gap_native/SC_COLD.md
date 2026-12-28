# How much of the early ground peak could cold plasma explain?

**The radial shape matters.** With the same incident wave and the same trial density at dipole $L=6.8$, changing the profile moves the ground peak from 81 to 112 seconds. The observed maximum is at 115 seconds. Almost all of the extra flight time accumulates inside 5.5 Earth radii. The data support testing this mechanism. They leave its strength at the time of the event uncertain.

## A controlled comparison

Use the [24 October 2011 timing experiment](SC_TIMING.md). Apply +45 s once to MAGE, leave the instruments on UTC and measure seconds from 18:30. Hold the incoming axial characteristic at 6.6 Earth radii in the original impedance, solve again for propagation and return, and keep the stiff IGRF ionosphere with induced FAC and layered Earth response. The 11 low-latitude sites define one signed axial projection of the centered 20 s horizontal rates. The MAGE frames are 10 s apart. A three-second residual on the interpolated grid is smaller than one frame.

| Mass in the replay | Flight to 1.5, s | Peak, s | Maximum, nT/s | Axial RMSE, nT/s |
|---|---:|---:|---:|---:|
| Archived plasma and Boris | 37.3 | 83 | 0.855 | 0.328 |
| Archived plasma alone | 15.6 | 62 | 0.459 | 0.221 |
| Matched power law | 34.4 | 81 | 0.677 | 0.256 |
| Earlier THEMIS shape, third harmonic assumed | 64.8 | 112 | 0.749 | 0.091 |
| Previous filled profile with 4 proton masses per electron | 69.0 | 117 | 0.712 | 0.097 |
| Ground observations | | 115 | 0.525 | |

The original 36 s lead used an input at 4 Earth radii. With that input the third-harmonic trial moves 79 to 90 s. The two input surfaces supply different archived incident waves. Changing the mass between 4 and 6.6 requires prescribing the wave outside that region.

## What independently constrains the profile?

**Shape.** THEMIS A, D and E crossed the dayside region about 4–6 hours earlier, near 10.4–12.3 magnetic local time. At the shock they were beyond 10 Earth radii. Use the EFI spacecraft potential in the ESA full-mode product, [quality flags](https://themis.ssl.berkeley.edu/esa_flag.shtml) equal to zero and the [Berkeley potential conversion](https://themis.ssl.berkeley.edu/socware/spedas_6_1/idl/projects/themis/common/thm_scpot_density.pro) with dated coefficients. Of 85 candidate records, 58 pass. Interpolate log density separately on each outward pass, excluding gaps above 0.30 in L. Take the median across available probes at intervals of 0.1. Potential rises on all three around L of 5–6. Only A supplies the clean estimate at 4.

| Dipole L | Electron proxy, cm⁻³ | Trial mass, proton masses/cm³ | Matched power law, same units |
|---|---:|---:|---:|
| 4 | 1390 | 2012 | 265 |
| 5 | 417 | 604 | 91 |
| 5.5 | 195 | 282 | 57 |
| 6 | 66 | 95 | 38 |
| 6.8 | 14.3 | 20.7 | 20.7 |

The proxy depends on electron temperature and illumination. Its plasmaspheric calibration already uses a statistical density model and the quoted uncertainty is roughly a factor of two. The local samples were taken off the magnetic equator. Treat their **relative** profile as a trial shape. Time evolution and errors that vary with L survive normalization.

**Scale.** Use only pre-event GOES magnetometer records. Estimate the azimuthal component perpendicular to the slowly varying field and the Earth direction. Compare five-taper spectra over 17:25–18:25 UTC with their local continuum. The search bands, 14–19 mHz at GOES 15 and 11–15 at GOES 13, were chosen after inspecting earlier spectra. This is exploratory peak picking. A maximum in either band does not establish a resonance.

Following the [toroidal mode approach](https://doi.org/10.1002/2014JA020810), take transverse displacement $h y$ along an isolated polarization. The separation $h$ is the perpendicular distance between neighboring lines launched in the azimuthal direction. Magnetic tension and mass per unit flux give

$$
-\partial_s(B h^2 \partial_s y)
  = \mu_0\omega^2 \rho(s) h^2 y/B,\qquad
\rho(s)=\rho_a(r_{\max}/r)^p .
$$

Tie both ends at 1.02 Earth radii. The [tridiagonal calculation](sc_resonance.py) predicts $f_n(1)$ at unit apex density. Thus $\rho_a=[f_n(1)/f_{\rm obs}]^2$ in proton masses per cubic centimeter. Use SSCWeb locations, IGRF plus T96, pre-event hourly OMNI inputs and $p=1$. In a three-dimensional field this scalar approximation neglects polarization coupling. It is a diagnostic outside the evolution solver.

| Spacecraft | Dipole L | Peak, mHz | Power / continuum | Mass if n = 2 | n = 3 | n = 4 | n = 6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| GOES 15 | 6.786 | 16.67 | 1.60 | 6.2 | 15.9 | 30.0 | 71.6 |
| GOES 13 | 6.814 | 12.28 | 2.25 | 10.7 | 27.4 | 51.7 | 123.4 |

The third harmonic is common in GOES studies. In 16–17 UTC the two stronger peaks are 17.24 and 12.87 mHz. Assigning them to n = 3 predicts 10.8 mHz for n = 2 at GOES 15 and 22.5 and 32.1 for n = 5 and 7 at GOES 13. Features occur at 10.84, 23.02 and 32.15. The spectral half bandwidth is 0.83 mHz. Other assignments remain possible. Ending the main window four minutes later shifts the selected GOES 15 feature to 14.92 mHz. Allowing both sensors and taper bandwidths of 2–4 at the original end time gives 15.9–20.3 and 26.6–27.5 for n = 3. Varying $p$ from 0 to 4 and using IGRF alone, T89 or T96 gives 8.8–18.4 and 15.3–32.2 at the original peaks. These are sensitivity ranges.

**Independent checks.** A Canadian ground pair near 09:40 magnetic local time gives a 46° phase lead with squared coherence 0.963 at 6 mHz in 17:20–18:20. Interpolate FSIM and FSMI to YKC longitude. At the pair midpoint near L = 7.1, a dipole conversion gives roughly 4–5, 22–38 or 54–100 atomic mass units/cm³ for the first three harmonics. GILL and FCC closer to noon show the opposite phase. This cannot select the GOES harmonic.

The [LANL MPA products](https://www.ncei.noaa.gov/products/space-weather/partners/lanl-products-data) give pre-event 15-minute daytime medians of 0.98, 1.58 and 4.56 proton-equivalent ions/cm³ near 07.3, 09.9 and 15.3 magnetic local time. For fully detected singly charged ions the apparent density is $\sum_i n_i/\sqrt{A_i}\ge n_e/\sqrt{\langle A\rangle}$ by [proton weighting](https://doi.org/10.1002/jgra.50527) and convexity. The previous filled trial with mean mass 4 would require at least 94%, 89% and 67% of that minimum signal to be missed. Very cold ions can be invisible. The instruments leave a gap around noon and do not measure total mass.

## How the scale enters the replay

Divide each conditional apex density by the earlier proxy at the spacecraft dipole L. The two ratios are 1.06 and 1.97 for n = 3. Take their geometric mean, 1.448. A common multiplicative calibration error cancels. This procedure assumes the normalized shape persists across hours, longitude and L. The factor includes sampling and model error and cannot be interpreted as measured composition. No ground record enters the formula. The event had already been examined, so this is a retrospective consistency test.

Use the scaled proxy or $20.74(6.8/L)^{4.8}$ for the two matched equatorial shapes. Within $3.1\le L\le7.9$ and $r\ge3$, multiply by $L/r$, take the maximum with archived mass locally and project $\mu_0\rho/B^2$ with the squared axial electric basis. Elsewhere keep archived plasma. Omit the Boris term in both. The fixed incoming signal is identical. The resulting inverse speed is integrated in radius only. This angular projection cannot resolve separate wavefronts at different longitudes.

| Radius interval | Matched flight, s | THEMIS shape, s | Difference, s |
|---|---:|---:|---:|
| 1.5–3 | 6.68 | 7.09 | 0.41 |
| 3–4 | 6.86 | 16.10 | 9.24 |
| 4–5.5 | 11.52 | 28.71 | 17.19 |
| 5.5–6.6 | 9.36 | 12.88 | 3.51 |

The peak also depends on reflection and geometric dispersion. The flight integral alone does not predict it.

* Using n = 2, 3, 4 or 5 for both spacecraft gives peaks at 90, 112, 135 or 157 s. Using each spacecraft alone for n = 3 gives 104 and 122 s. Using pre-event hours ending at 17:00, 18:00 and 18:29 gives 110, 114 and 116 s. Scaling the modeled field everywhere to match local GOES magnitudes gives 118 s.
* Halving or doubling density below L = 5.5 with a log-linear return to the same value by L = 6.75 gives 97 or 133 s. Extending the profile only over the dayside or within two hours of noon gives 94 or 78 s. Extending the inner portion below L = 5.5 globally and the rest only on the dayside gives 107 s.
* Across the +30 to +50 s clock controls the main peak spans 97–117 s. Refining each radial interval from two to eight steps and halving the lower transfer sample time to 0.25 s leaves the two matched peaks unchanged. Across seven controls the largest RMSE change is 0.000132 nT/s or less. Halving the field-line resolution from 801 to 401 nodes changes the first ten frequencies by at most 0.086%.

## What still fails

The 112 s trial overshoots the peak by 43%. With all other harmonics fixed, the vector rate RMSE falls from 0.368 to 0.228 nT/s at the 11 low-latitude stations and from 1.001 to 0.985 across all 43 rapid sites. At the 107 minute sites it changes from 0.422 to 0.412. These networks overlap.

Add only the change of the returned axial vector relative to fixed flux at the two GOES trajectories. From 80 to 180 s the predicted increase in field magnitude falls from 19.29 to 17.35 nT at GOES 15 and from 17.16 to 15.20 at GOES 13. Observations give 38.73 and 34.56. Both modeled late rates peak at 110 s on the 10 s comparison grid against 130 and 140 s. The accumulated field RMSE rises at both satellites, even though the rate RMSE decreases slightly. The weak second rise persists across clock controls.

**Decision.** Keep the stiff lower solver. Represent uncertain exterior inertia through a prescribed radial speed profile in sensitivity tests. The conditional delay needs neither a fitted time lag beyond the existing clock correction nor a uniformly heavy outer plasma. The orbit and ground data together leave the incident waveform, omitted spatial dynamics and inner density partly confounded. Changing the cap globally would change the incident wave itself. One archived run cannot recover that counterfactual.

Data credit goes to NASA SPDF, SSCWeb, OMNI, the THEMIS ESA and EFI teams, NOAA/NCEI GOES, LANL and DOE/NNSA, the Geological Survey of Canada and Natural Resources Canada CANMOS, CARISMA and the Canadian Space Agency, and the [ground networks in the paired comparison](SC_PAIRED.md). The private study contains the retrieval manifests and processing details.
