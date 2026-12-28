# Two propagation tests for 24 October 2011

**Changing the upstream pressure delays the first front by about 18 s in a planar control. The second magnetic rise travels outward in the existing MAGE solution.** Treat the two effects separately. Keep the [reduced ionosphere](SC_ATTRIBUTION.md) unchanged. The upstream control ends outside the bow shock. No new magnetosphere run or ground fit enters either test.

## What pressure to use

The [input audit](SC_COMPRESSION.md) reproduces the 61 one-minute temperatures as 11,600 times the trace of the THEMIS B ion temperature tensor in eV. The run script selects the THB_v2 file. I found no explanation of the multiplier in the local preprocessing files or [published event description](https://doi.org/10.1029/2022GL100014). Its intent is unknown. In a quasineutral proton–electron gas the scalar temperature for pressure is the sum of the two species' directional **means**. Using three ion means would require $T_e=2T_i$.

The following use local time windows, 10–60 s on either side of each local magnetic jump, excluding flagged samples. Each entry gives upstream and downstream means. The pressure uses the local ion density for both species.

| Spacecraft | Ion temperature (eV) | Electron temperature (eV) | Scalar pressure (nPa) |
|---|---:|---:|---:|
| THEMIS B | 47.2 → 84.8 | 17.8 → 27.1 | 0.116 → 0.493 |
| THEMIS C | 42.0 → 84.9 | 19.6 → 26.9 | 0.123 → 0.485 |
| Wind | 9.0 → 30.2 | 20.8 → 32.9 | 0.041 → 0.255 |

With 12 choices of window and exclusion, the ratio of total pressure rise to the single-shock momentum ceiling spans 2.21–2.52 at B and 1.90–2.31 at C using three ion means. It spans 0.97–1.13 and 0.83–1.03 using both species. These overlapping windows test sensitivity. The bound assumes proton mass density and isotropic pressure. [ARTEMIS ion temperatures can be biased high in cold solar wind](https://doi.org/10.1029/2019JA026597). Wind sampled a different part of the front, about 81 Earth radii away in GSE Y. Including alpha particles gives 0.044 → 0.296 nPa there. For a future controlled input use the quasineutral estimate and retain the separately reported species pressures as a sensitivity check.

## One exact upstream solve

In bcwind.h5 the normal is proportional to $(1,-B_{yC},-B_{zC})$ and $B_{x0}=0$. Thus the **prescribed** field is exactly transverse. Take $u$ positive earthward along the normal. Tangential velocity is advected passively and its kinetic energy can be removed. Across either fast wave, $B_t/\rho$ is frozen. Write $b=B_t^2/(2\mu_0)$, $P=p+b$, $r=\rho_*/\rho$ and $a=(\gamma-1)/2$ with $\gamma=5/3$. The magnetic pressure becomes $br^2$. The energy jump for specific internal plus magnetic energy $(p/(\gamma-1)+b)/\rho$ gives the compressive branch

$$
 [1-a(r-1)]P_*=[r+a(r-1)]P-(\gamma-2)b r(r-1), \qquad
 f(P_*)=\sqrt{(P_*-P)(1-1/r)/\rho}.
$$

For an expansion use $P_*=p r^\gamma+b r^2$ and integrate $f=\int_1^r \sqrt{(\gamma p z^{\gamma-1}+2bz)/\rho}\,dz/z$. Match velocities at the contact by solving $f_1+f_2=u_2-u_1$, where state 1 is ahead of the shock. Its speed is $u_1+f_1 r_1/(r_1-1)$. This allows the two sampled states to launch multiple waves.

| 18:30 → 18:31 file knots | Normal speed (km/s) | Total pressure at contact (nPa) | Pressure released from state 2 (nPa) |
|---|---:|---:|---:|
| Archive | 606.65 | 0.911 | 0.251 |
| MOM scalar ion + electron pressures | 540.55 | 0.523 | 0.009 |
| Quasineutral means | 539.19 | 0.516 | 0.004 |

The excess pressure creates a substantial trailing rarefaction in this idealization. A plane fit to 4,000 archived cells within four Earth radii of the SM axis from 14 to 28 radii gives 611.6 km/s along its normal, 627.6 along the axis and 1.10 s RMS timing residual. Its normal differs from the inlet normal. Magnetic crossings give apparent GSE X speeds of 531 km/s from ACE to B and 527 from B to C. Geometry precludes equating these with normal speeds.

## Propagate the full sequence

[sc_shock.py](sc_shock.py) reconstructs the held inlet at 28 model Earth radii from the moving wind marker and velocity. This uses the available Kaiju wind convention. The archived revision differs, so the inlet is a hypothesis. The 18:31 file knot enters at 1,571.61 s after 18 UTC. At 1,860 s the lookup briefly returns to the 18:34 knot. Preserve both changes. The solver conserves mass, normal momentum, energy and transverse magnetic flux with limited linear reconstruction, upwind flux in superfast flow and two-stage Runge–Kutta.

Time the first 5.759 nPa normal ram crossing at each ring. Compare $\rho u^2+p+(B^2-2B_n^2)/(2\mu_0)$ at 14 radii. Integrate the first 180 s from **each local crossing**, subtracting its own mean at −40 through −21 s. The stress comparison uses one-second samples. These impulses measure pulse strength separately from timing.

| Case | Transit 27.70 → 14.00 radii (s) | Arrival after 18 UTC (s) | Excess impulse (nPa s) |
|---|---:|---:|---:|
| GAMERA, 128-cell ring means | 142.04 | 1711.95 | 1462 |
| Planar archived pressure, 512 cells | 142.88 | 1717.76 | 1479 |
| MOM scalar | 160.23 | 1735.54 | 1467 |
| Quasineutral | 160.61 | 1735.93 | 1470 |

Using a **common clock** from the archived planar crossing through 180 s later gives 1479 and 1300 nPa s for archived and MOM pressures, a 12% decrease. The 0.8% decrease in the table answers a different question by removing the delay. The front shapes also differ. A small change in aligned impulse need not imply a small change in a rapid ground transient.

At 128, 256, 512 and 1024 cells the MOM delay at 14 radii is 17.76, 17.82, 17.78 and 17.77 s. Crossing levels 4.30–7.225 nPa give 17.75–17.82 s at 512 cells. Driving from the measured outer GAMERA ring instead, projecting out the small normal field and applying the knot pressure ratios, yields 17.31–17.36 s across three smoothing widths. The archived-pressure control then arrives 1.70 s late. The subsecond grid sensitivity describes numerical error only.

**Keep the clocks separate.** Extrapolating a constant plane along the actual B–C baseline removes the unknown normal from the crossing-time formula. The observed ram times imply a 32 s model lead at GSE X = 13 on that line, with sampling brackets allowing −19 to +63 s. GAMERA reaches the Sun–Earth axis 66 s earlier than that flank at the same X. A different construction through Wind, ACE and B with normal Z/X between −0.2 and +0.2 predicts C within 1.3 s but permits a 21–69 s lead on the axis at X = 13. These are scenarios. The upstream correction would change a future simulation. Adding it to the empirical +45 s used for the [existing GOES and ground comparison](SC_COMPRESSION.md) risks double counting.

## An outward second rise in the existing simulation

The [inner boundary and return study](SC_RETURN.md) tests this interpretation with the archived boundary flux, a global magnetic projection, a conducting Earth and independent plasma mass scenarios.

Choose the two strongest positive local maxima of the field magnitude increase along SM +x in 18:29–18:32 UTC, with no imposed separation. Check the sign of

$$
 \hat x\cdot\left[\delta p\,\delta\mathbf v+
 (-\delta\mathbf v\times\bar{\mathbf B})\times\delta\mathbf B/\mu_0\right].
$$

This local quadratic work indicator omits background advection. It is negative then positive at all 25 rings from 2.92 to 7.14 radii for 10 and 20 s differences, and at 21 for 30 s. For 20 s differences the first peak moves inward from 18:29:50 to 18:30:10 and the second moves outward from 18:30:40 to 18:31:10. At the modeled GOES 15 location the radial velocity increments are −127 and +43 km/s. GOES 13 gives −122 and +47. The observed magnetometers alone cannot establish propagation direction.

A frozen fast-mode round trip from 6.50 radii to the inner boundary at 1.5 and back takes 82.69 s with the archived perpendicular mass multiplier $1+v_A^2/c_B^2$ and $c_B=1000$ km/s. Dropping the multiplier on the same profiles gives 42.58 s. Suppressing gas pressure alone gives 83.19 s. The simulated peaks are 80 s apart. At 6.01 radii they are 60 s apart versus 76.57 and 42.03 s. Across 25 rings the mean absolute errors with and without Boris are 6.6/19.3, 10.8/14.9 and 18.1/10.8 s for 10, 20 and 30 s differences. The ranking reverses. A return is plausible but neither a unique reflector nor the physical travel time follows from this comparison.

**Timing alone fails at both satellites.** Allow every endpoint of the observed 18:31:20–18:33:00 interval its own shift within ±30 s of +45 s. The largest possible increases in the piecewise-linear archived records are 31.55 and 26.30 nT at GOES 15 and 13, below 38.73 and 34.56 nT observed. The second radial magnetic stress increments are 2.75 and 2.40 nPa modeled at +45 s versus 5.67 and 4.75 observed. This leaves a genuine amplitude discrepancy. The upstream timing test cannot assign it to a particular boundary, conductance, electric field or Alfvén response.

The pressure controls use NASA SPDF THEMIS/ARTEMIS MOM, FGM and STATE, Wind 3DP, SWE and MFI, ACE MAG, SSCWeb positions, NOAA/NCEI GOES and the Dong MAGE archive. For the exact solve call `wind_inlet(wind, moments)` and pass the rows for file seconds 1800 and 1860 of each returned state array to `shock`. For the pulse use `propagate` with normal distance $|n_x|(28-x)\,6378.1$ km and sample every 0.25 s. No ionospheric solver path calls these helpers.
