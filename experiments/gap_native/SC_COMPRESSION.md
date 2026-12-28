# What the spacecraft constrain on 24 October 2011

**The modeled second compression is too weak at two dayside spacecraft. A single temporal correction inferred there fails on the ground.** A separate check identifies a problem with the thermal pressure in this MAGE input. Keep the stiff inductive model unchanged for the [Alaska comparison](SC_OVERLAP.md). No new magnetosphere simulation or fitted ground parameter enters this study.

## Look upstream before changing the ionosphere

The [THEMIS B MOM file](https://cdaweb.gsfc.nasa.gov/pub/data/themis/thb/l2/mom/2011/thb_l2_mom_20111024_v01.cdf) labels the three values in thb_peim_t3_mag as two perpendicular and one parallel ion temperature in eV. Compare the 61 knots in bcwind.h5 from 18:00 to 19:00 UTC with MOM, using the identified archive convention of interpolating on floored Unix seconds at file time minus 480 s. The density agrees, and every archived temperature matches 11,600 times the **sum** of the three directional temperatures to within $10^{-9}$ K. This establishes the numerical rule. Its intent is unknown. The 480 s offset belongs to input generation and is separate from the +45 s shift of the simulated event.

For isotropic reduction the ion temperature is the trace divided by three. A scalar single-fluid pressure also includes electron pressure. For a quasineutral proton-electron plasma, with both temperatures in eV,

$$
 p = e n_i\left(\operatorname{tr} T_i+\operatorname{tr} T_e\right)/3 .
$$

The archive uses $n_i k_B T_{\rm file}$. Simply dividing this by three would omit the electrons. The 18:30 and 18:31 file knots yield the following comparison. The two replacements keep the archived density, velocity and magnetic field, including the wind prescription for the normal field.

| Source | Upstream thermal pressure, nPa | Downstream thermal pressure, nPa | Increase including magnetic pressure, nPa |
|---|---:|---:|---:|
| Archived driver | 0.226 | 1.137 | 0.933 |
| THEMIS B ion plus electron scalar pressures | 0.107 | 0.506 | 0.422 |
| Quasineutral directional means | 0.105 | 0.495 | 0.412 |

**A necessary momentum check.** For a single planar, isotropic, ideal MHD shock in its rest frame, mass flux $j=\rho u_n$ and normal magnetic field are continuous. Normal stress continuity then gives $\Delta p_t=j^2(1/\rho_1-1/\rho_2)$ where $p_t=p+B^2/(2\mu_0)$. Eliminate $j$ using the velocity change and take $\rho=m_p n$ with $n_2>n_1$.

$$
 \Delta p_t =
 \frac{m_p n_1 n_2}{n_2-n_1}(\Delta\mathbf v\cdot\hat n)^2
 \leq \frac{m_p n_1 n_2}{n_2-n_1}|\Delta\mathbf v|^2.
$$

The ceiling is **0.417 nPa** for any orientation or shock speed. The archived jump requires 2.24 times this ceiling. Averaging 128 near-axis cells at 27.70 Earth radii at 18:25:50 and 18:26:50 gives 0.933 versus 0.417 nPa again. This verifies the pressure actually present in GAMERA. The directly measured scalar-pressure substitution is about 1% above the ceiling. Neither proximity to the bound nor satisfying it verifies all shock relations. Finite sampling, nonstationarity, multiple waves, heavy ions, anisotropy and uncertainties in the moments all limit the comparison.

An independent check at THEMIS E after the bow shock moved inward gives mean $p/n_i$ equivalent to 112 eV observed versus 231 eV modeled (+45 s), at 10 s centers from 18:34:00 through 18:35:50. Across +30 to +50 s the modeled value is 231–233 eV. During 18:30:40–31:40 the compressed sheath pressure agrees superficially (3.69 versus 3.74 nPa), but the densities differ (92 versus 51 cm$^{-3}$).

A diagnostic one-dimensional gas Riemann problem with $\gamma=5/3$ and the archived axial velocities gives a forward shock at 609 km/s, or 542 km/s after replacing the thermal pressures by the MOM scalar estimates. The simulated velocity and pressure fronts travel at approximately 610 and 615 km/s along the Sun–Earth axis from 28 to 14 Earth radii. The idealized speed difference is worth about 18 s over 14 Earth radii. The [perpendicular MHD and full pulse checks](SC_SHOCK.md) confirm this upstream delay, identify a trailing rarefaction and find an outward second rise inside the simulated magnetosphere. The upstream estimate cannot calibrate a new event delay.

## Separate the propagating structures

* The strongest upstream 20 s proton ram pressure rise at THEMIS B was 7.33 nPa. The largest 50–150 s later was 0.91 nPa. Computed from the saved GAMERA cells at 27.70 Earth radii the two rises were 7.04 and 0.94 nPa, and at 14.00 radii 7.32 and 0.97. A comparable second incident pressure jump is unsupported. The simulation retains a sharp front despite the one-minute input cadence.
* At THEMIS A, D and E near 13.5–13.7 magnetic local time the density fell by roughly a factor of three while flow accelerated from about 240 to 445 km/s. The magnetic field fell from 45–48 to 17–18 nT. This is consistent with an inward bow-shock crossing, as described by [Shi et al.](https://doi.org/10.1029/2022GL100014). For each probe, project the velocity jump perpendicular to the field jump to estimate a planar shock normal from tangential momentum balance. Use common 18:31:30–50 and 18:32:10–30 windows. The mean normal and mass flux give about 139 km/s earthward. Relative to D, predicted delays to A and E are 9.39 and 4.65 s, compared with 11.20 and 4.04 s from persistent field crossings. The largest timing residual across 12 window and threshold controls is 2.16 s. The E density drop in GAMERA is 55 s late with +45 s applied. It cannot set a common clock for all signatures.
* Independently sample the 16 GAMERA blocks at the SSC trajectories using tetrahedral interpolation of cell-average vectors, then take their magnitudes. Use the [NOAA magnetometers](https://www.ncei.noaa.gov/data/goes-space-environment-monitor/access/full/2011/10/) with unflagged sensor 1 data in 10 s UTC bins. At 18:32:10 GOES 15 and 13 are at 12.39 and 13.77 magnetic local time. Barrow, Deadhorse and Kaktovik span 6.46–7.31 h. Neither GOES satellite measures the Alaska incoming Alfvén characteristic.

| Field magnitude increase, nT | 18:30:00–31:20 observed / GAMERA | 18:31:20–33:00 observed / GAMERA |
|---|---:|---:|
| GOES 15 | 25.15 / 25.57 | 38.73 / 19.29 |
| GOES 13 | 22.81 / 22.72 | 34.56 / 17.16 |

The comparison shifts all modeled records later by 45 s. At GOES 15 the two steepest binned 20 s rises are 90 s apart versus 80 s in GAMERA. On the native 0.512 s sensor series they are 96.3 s apart. The second steepest rise is essentially simultaneous with the Alaska second peak. The spacing difference may help explain the [ground timing discrepancy](SC_OVERLAP.md). Treating the GOES field as a local causal input would be unjustified.

## Can the dayside correction transfer to ground?

Test a deliberately simple hypothesis. Every incoming spatial component experiences the same linear time filter. For the fixed linear replay, this filter commutes with the response, including the return and Earth induction. Applying it to both terminal traces preserves their relative phase and avoids double counting the direct magnetic response.

Take the model series from 18:29:40 just before the first steep jump and shift the observed sampling grid later by 45 s. Use 10 s steps through 18:34 (last complete knot). Solve the lower triangular convolution $\Delta G_{15}^{M} * c=\Delta G_{15}^{O}$ by forward substitution. This is a retrospective diagnostic with signed coefficients. Its one-sided delays do not make the estimated coefficients available in real time. No ground data or GOES 13 values enter the fit. Filter changes relative to the initial record value with constant prehistory.

GOES 13 RMS error in the change since the first knot through 18:33 falls from **6.82 to 3.27 nT**. It falls for all ten combinations of 10 or 20 s taps and +30, 35, 40, 45 or 50 s shifts. At ground level the same correction worsens the rapid signed network error in every combination and for all three models. Minute scores improve in two of ten cases for each stiff resolution. The primary +45 s, 10 s results follow.

| Model | DED second peak | KAKO second peak | 43-site rapid RMS error | 107-site minute RMS error |
|---|---:|---:|---:|---:|
| Measured peak in nT/s | 7.02 | 7.32 | | |
| MAGE | 2.73 → 4.17 | 3.04 → 4.71 | 1.067 → 1.442 | 0.444 → 0.509 |
| Stiff IGRF 6/4 | 1.86 → 2.70 | 1.99 → 2.70 | 0.984 → 1.238 | 0.410 → 0.457 |
| Stiff IGRF 12/7 | 2.24 → 3.34 | 2.51 → 3.64 | 0.929 → 1.224 | 0.400 → 0.450 |

Errors are in nT/s. Use the same BC Earth, centered 20 s differences and definitive minute filter as before. For 12/7 only 7 of 43 rapid sites improve. The signed 18:33 minus 18:32 Barrow + Deadhorse sum drops from 141 to 114 nT against 522 observed. Sharpening a peak can reduce an integrated change. Directly re-solving with both filtered terminal histories agrees with filtering the predicted ground field to relative norm $7.8\times10^{-5}$ at 6/4 and $7.5\times10^{-5}$ at 12/7. Maximum relative work residual is $1.91\times10^{-13}$. MAGE itself is only filtered as an output sensitivity.

## A bound without choosing a satellite filter

Let $H$ contain all delayed copies of the 43-station horizontal rates, with 5 s delay increments back to the start of the replay. Let $g$ denote the corresponding measurements. Give any real filter coefficients $c$ the error budget $\|Hc-g\|\leq\epsilon$ of the original +45 s model. For $H=QR$ with orthonormal columns, $Rc$ then lies in a ball about $z=Q^Tg$ with radius $\rho=(\epsilon^2-\|g-Qz\|^2)^{1/2}$.

For either independent Alaska site, form the two rows of $C$ by projecting its delayed signals onto its measured waveform and the same waveform rotated by 90°, dividing by measured squared norm. With $D=CR^{-1}$,

$$
 \|Cc\|\leq\|Dz\|+\rho\|D\|_2 .
$$

Repeat for reversed handedness. This allows any fixed sensor azimuth. A perfect waveform match requires a projection of one. The 12/7 ceilings at +45 s are **0.680 and 0.781** for DED and KAKO with 89 delay columns. With 10 s spacing they are 0.671 and 0.769. Across the five clock shifts the 5 s ceilings never exceed 0.696 and 0.802 with this fixed budget. These are upper bounds on normalized waveform projection, not explained variance or limits on a single peak. They concern the sampled response with a single common temporal filter. Changing the spatial structure, incident polarization, conductance or return lies outside the bound.

## Decision and reproduction

Keep the [stiff whole-line formulation](SC_ATTRIBUTION.md) for timing comparisons. The pressure inconsistency warrants checking the original driver generation and its intended temperature convention. An input-controlled magnetosphere comparison would be needed to assign a causal fraction of the Alaska deficit to it. Do not replace the MAGE temperature with one third, re-time the solver from the bow shock crossing or adopt the GOES filter in predictions.

The experiment helpers [sc_driver.py](sc_driver.py) and [sc_compression.py](sc_compression.py) are separate from all solver paths. For the pressure check, call audit with the path to bcwind.h5 and the THEMIS B MOM CDF. For transfer, pass the two clock-aligned GOES 15 series to match_increments. Apply filter_change with stride 1 to the 10 s voltage and current histories moved to time-last, or stride 2 to 5 s ground fields. Shift modeled timestamps only once. Use delayed_rates on the same unmodified record to construct the QR test.

Credit NOAA/NCEI, NASA SPDF, SSCWeb, THEMIS and ARTEMIS instrument teams, USGS, University of Alaska, INTERMAGNET and the MAGE data providers. See [SC_OVERLAP.md](SC_OVERLAP.md) for ground sources. No original data products are redistributed.
