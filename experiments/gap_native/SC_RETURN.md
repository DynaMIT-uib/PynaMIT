# What returns after the first compression?

**The inner region reflects a large-scale compressional wave in the 24 October 2011 MAGE run. A conducting Earth also gives a strong return in a simple physical control. The delay and amplitude are sensitive to both the artificial inertia and the missing constraint on cold plasma mass.** Keep this as an external driver diagnostic. No change to the stiff ionosphere or fitted time shift follows.

## Evidence in the archive

The [earlier radial timing test](SC_SHOCK.md) suggested a round trip. To test the direction separately, select the two strongest positive local maxima of 20 s changes in field magnitude from 18:29–18:32 model UTC. Use the sign of the radial quadratic work indicator defined there. Among 975 samples spanning 9–15 magnetic local time, ±20° SM latitude and 3–6.5 Earth radii, 970 show inward then outward work. A staggered grid gives 720/720. This is a local direction diagnostic, not a measurement of net wave power.

Omit one magnetic local time meridian at a time. Predict peak times there using either a plane or a spherical front fitted to the others. RMS errors on the native 10 s clock favor a plane for the incident wave (3.69 versus 5.25 s) and a sphere for the return (4.71 versus 6.64 s). If the strongest local compression at 1.60 radii marks turnaround, equal one-way times predict $t_2=2t_* - t_1$. This is within a frame at 928/975 sites, or 935 with quadratic peak interpolation. At 30 s differencing only 808/975 have the work sign sequence and 681/975 pass the interpolated timing test. The angular points share data.

**The boundary imposes a physical constraint at an artificial radius.** The event log and HDF5 files identify Kaiju revision d8a523d9. In src/voltron/ICs/earthcmi.F90, the inner-edge electromotive forces come from potential differences. Faraday circulation vanishes around each face. Across 12,288 faces, area-weighted RMS changes in normal perturbation field between restarts 36, 37 and 38 are below $5.1\times10^{-13}$ nT at 1.5 radii versus 2.32 and 5.73 nT one face farther out. The first active velocity is also relaxed toward a tangent drift over 5 s. It can have radial motion and lose energy.

One mapping detail matters. The ReMIX grid ends at colatitude $\arcsin\sqrt{1/1.5}=54.736°$. The equator on the inner sphere maps to $55.514°$ using the ionospheric radius of 6500 km. The archived interpolation code assigns zero weight outside. Nodes within ±7.87° magnetic latitude on the sphere therefore receive zero mapped ReMIX voltage. A stationary corotation term remains. Reconstructing the separate inner-magnetosphere potential map confirms the grid endpoint to within 4.6 microvolts RMS. This does not prove that extending the grid would remove the echo. A gradient electric field still freezes the normal flux.

## One input, ten interior test radii

For an axisymmetric poloidal perturbation write $B_r=\ell(\ell+1)\psi P_\ell/r^2$, $B_\theta=\psi'\partial_\theta P_\ell/r$ and $E_\phi=\dot\psi\partial_\theta P_\ell/r$. This satisfies Faraday's law. Primes are radial derivatives and the Legendre argument is the cosine of SM colatitude. In a cold plasma with a poloidal background the azimuthal current is transverse. Linear momentum balance, ideal induction and Ampère's law reduce to

$$
 \psi''=\left[\ell(\ell+1)/r^2+s^2/c_f^2\right]\psi,\qquad
 c_f^{-2}=\mu_0\rho/B_0^2+c_B^{-2}.
$$

Here $s$ is Laplace frequency. The second term in the inverse squared speed is the Boris correction, with $c_B=1000$ km/s in this run. Assume radial coefficients or project the inverse squared speed with weight $(\partial_\theta P_\ell)^2$. For the global dipole the projection weight is $\sin^2\theta$ in solid angle. The two magnetic characteristics are $(\psi'\pm s\psi/c_f)/(2r)$, with plus inward. [sc_return.py](sc_return.py) transports the ratio of outward to inward amplitude and the inward transmission through layers. Continuity of $\psi,\psi'$ permits eliminating any inner subdomain. No propagation time or attenuation is fitted.

Project the archived fields on the global $\ell=1,m=0$ mode using all 96 × 128 directions at each radius. Subtract the 18:28:20 state and freeze the projected inertia at 18:29. Drive **only** with the inward characteristic at 4 radii. Predict the fields at 2.0–3.8 radii in 0.2 steps. Compare 20 s differences centered from 18:29:20 to 18:31:50. Entries are pooled error norms divided by the corresponding archived norms.

| Inner treatment | Outward characteristic | Tangential B | Azimuthal E | Radial B |
|---|---:|---:|---:|---:|
| Fixed flux at 1.5 | 14.3% | 11.5% | 21.8% | 7.9% |
| Zero local reflection at 1.5 | 61.9% | 39.6% | 58.3% | 73.3% |
| Continue to ionosphere and Earth | 29.1% | 20.5% | 28.8% | 21.6% |
| Fixed flux, remove Boris inside 4 | 54.8% | 35.7% | 63.0% | 36.8% |

When varying the cap inside 4 radii, match magnetic and electric fields at 4 and retain the original exterior characteristic impedance. The fixed-flux outward error is 27% for 10 s and 9.4% for 30 s. Halving the numerical time step and radial spacing leaves the 20 s error at 14.3%. The projected Faraday residual using cell-centered ideal E is 11–16% at the test radii and very large next to the boundary. The direct face check above uses staggered flux. This is a test against the simulation. Small-scale angular structure, mode conversion, background flow and thermal pressure are omitted. A local noon-ray calculation is less predictive, especially outside 4 radii.

## Replace the surface and vary the mass

A sheet carrying $\Sigma E_\phi$ gives $[\psi']=\mu_0\Sigma s\psi$. With $q$ the negative induced-to-applied radial field ratio continued from a [conducting Earth](sc_earth.py) to the sheet at $R_I$, the outer logarithmic derivative and magnetic return are

$$
 Y=\frac{\ell+1+\ell q}{R_I(1-q)}+\mu_0\Sigma s,\qquad
 \mathcal R=\frac{c_fY-s}{c_fY+s}.
$$

Continue this response to 1.5 radii using the 18:29 noon TIE-GCM mass column, the existing [topside continuation](lower_density.py), a dipole field matched to the first archived cell and physical plasma inertia. Use the local 30.1 S Pedersen value as a scalar load. This neglects Hall coupling, collisions in the propagation region and spatial variation of the sheet. For the capped exterior the 60 s degree-one amplitude ratio at 1.5 radii is 0.983 with 6.5 s phase delay. Removing the sheet alone gives 0.997. The conducting Earth supplies much of the constraint. These ratios apply to one polarization in this reduction.

At 5.13 radii the archive has 0.15 proton masses per cm³. The effective mass $\rho+B_0^2/(\mu_0 c_B^2)$ is 28.38. In the radial equation $k_r^2=\omega^2/c_f^2-\ell(\ell+1)/r^2$. The local degree-one turning period changes from 10.5 to 145.6 s. Thus the cap can change penetration as well as timing. A local turning condition alone cannot determine transmission through a finite layer.

Drive a separate noon-ray control at 6.50 radii with a unit 20 s magnetic ramp. Keep the Earth load and compare 20 s outward increments. The CRRES controls use [Sheeley et al. (2001)](https://doi.org/10.1029/2000JA000286), evaluating the noon trough or filled profile at $L=r/R_E$. Use it as a mass floor above 3 radii. The trough gives 18.8 electrons per cm³ at 5.13 radii. Composition and filling are scenarios.

| Mass control | Strongest outward increment | Center after input midpoint |
|---|---:|---:|
| Archived plasma with Boris | 0.63 | 86.5 s |
| Archived plasma alone | 0.91 | 2.5 s |
| Uncapped trough, one proton mass per electron | 0.67 | 68 s |
| Uncapped trough, two | 0.78 | 78.5 s |
| Uncapped filled profile, one | 0.91 | 103.5 s |

The 2.5 s feature is a prompt response to the outer gradient and angular term. The largest rise 40–120 s later is only 0.13. With Boris, changing the Earth load to a fixed sphere gives 82.5 s. Refining the Earth calculation from 0.5 to 0.125 s and quadrupling radial resolution gives 86.5 s and amplitude 0.67. A 40 s ramp gives 77.5 s and degree three with the original ramp gives 24.5 s. These times depend on angular scale, input shape and profile. The mass scenarios do not reconstruct the event. For related sensitivity of compressional penetration to density, see [Claudepierre et al. (2016)](https://doi.org/10.1002/2015JA022048).

## What the observations establish

GOES 15 shows two steep 20 s rises separated by 96.3 s. The two GOES spacecraft differ in radius by just 83 km at 18:32. Reconstructing a common plane from the two field increments and half-rise times gives inward motion for 15 s increments, outward for 20 s and inward for 40 s. Both magnetometer sensors reproduce the instability. Nine low-latitude stations show a mean horizontal increase of 1.2 nT then 32.2 nT over the [two comparison intervals](SC_COMPRESSION.md). This does not measure radial work. No event-specific cold mass profile was found for the dayside interval from 4 to 6.6 radii.

**Use the returning wave as a driver uncertainty.** The archive already contains this response. Adding a second return to the replay would double count it. The observations do not identify a reflected fraction of the second rise or of the Alaska amplitude discrepancy. No new magnetosphere run or production solver change was made.

The [coupled boundary test](SC_LOAD.md) replaces the dipole vacuum work in the stiff IGRF formulation and checks an analytic reduction at several radii in this archive.
