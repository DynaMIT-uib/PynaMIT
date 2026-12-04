# Test suite

The test tree follows scientific responsibilities rather than generic labels
such as “unit” and “integration”:

- `regression/` contains the small, one-scenario numerical regressions.
- `inputs/` covers empirical providers, input contracts, projection, and
  prepared input packages.
- `mage/` covers MAGE forcing preparation, projection, and runnable scripts.
- `visualization/` covers result inspection and plotting, with separate
  modules for field evaluation, renderers, settings, movie/script exports,
  and the GUI.
- The root contains the core simulation, field, geometry, storage, and backend
  tests.

Install the complete test environment as described in
[CONTRIBUTING.md](../CONTRIBUTING.md). Selection hooks and runtime isolation
live together in `conftest.py`. Pure spherical and linear-algebra contracts
belong in Kompe's tests, not duplicated here.

The finite curved-gap release checklist is in
[`gap_validation.rst`](../docs/source/gap_validation.rst). Its native
observable/error budgets do not replace the tighter analytic unit-test
tolerances. Partial diagnostics and passing component tests must not be
reported as acceptance of the full curved workflow.

The IGRF source-solve tests additionally check Green-identity energy
against independent volume integrals, untruncated footprint potentials
against Kompe SECS kernels, and the actual one-sided electric limits of
the resistance-derived transmission lifting. Analytic dipole-ring moments
check potential cross energy without fitting a normal trace. These local
repairs do not override the still-failed loaded IGRF boundary-Faraday
convergence recorded in `igrf_validation.rst`.

`mage/test_current_sector.py` compares selected-Fourier reassembly with
the full physical problem, including Hall coupling, both boundaries and
the held-input clock. Green-table tests compare selected columns with
full-space integration. Current-energy tests compare analytic longitude
integration with independent three-component volume quadrature and check
both dense field combinations and matrix-free coordinate selections.
`mage/test_observables.py` independently checks the two-meridian moment
normalization and rejects invalid selected measurement bands. None of
these shortcuts changes the native input, equations or frozen budgets.

`test_symbolic_physics.py` uses exact SymPy arithmetic to derive the full
conductivity inverse and its sheet limit, Hall power, weighted-wind signs,
Ampere/Faraday factors, dipole twist and ribbon geometry, oblique boundary
power, and the weak-Faraday volume term. Expectations start from constitutive
laws, scalar potentials or Cartesian geometry, not production expressions.
Numerical comparisons exercise both backends; symbolic-only identities run
once. SymPy is in the test extra, never the runtime path. These checks replace
the old expression-printing helper and prove algebra under stated hypotheses,
not the physical assumptions or convergence of the complete model.
The driven normal electric field and the numerically stable impedance
tensor are checked symbolically and numerically, including small grazing
eigenvalues. `test_dynamic_normal_cusp.py` includes a discontinuous electric
field with zero off-interface curl but nonzero distributional curl: the
footprint weak tests must detect it, not hide it behind point probes.
`scripts/tools/check_boundary_quadrature.py` repeats the independent
high-degree manufactured-curl experiment without native data or a saved
solution. Its JSON output records all quadrature choices and physical
scales. This complements the smaller boundary-grid regression tests.

`mage/test_footprints.py` exercises the saved regional-history audit with
an independently specified potential jump, analytic finite-gap normal
field and Hall-free sheet curl. The rate is chosen from those equations,
not from the evolution matrix. Both signed parts and the correction must
be retained. `test_dynamic_normal_cusp.py` also checks the footprint
quadrature's exact solid-angle measure and square-root cusp integrals.
`scripts/tools/check_mage_footprints.py` applies these fixed-width tests
to native checkpoints, refining the normal trace separately from electric
quadrature. These are finite-observable checks, not a complete residual
norm or an assumption of pointwise smoothness at the sheet.
The saved-history audit checks every output by default and both rate
limits at interior input knots. An analytic held-drive test verifies
the forcing jump without re-integration; a manufactured shared early
defect must remain visible even when the final state and the correction
pass. The final endpoint uses the last interval, not the unused next
input sample. Signed reports retain test, sample and state axes.

`test_half_space_admittance.py` checks the eliminated uniform cold-plasma
exterior directly against momentum, Faraday and magnetic divergence,
including oblique fields, complex frequencies and coincident shear/fast
roots. Its energy check integrates the decaying fields independently.
The companion interface tests cover Fourier/Laplace broadcasting, complex
adjoints, JAX application and materialization. This benchmark is not a
curved dipole/MAGE boundary or a time-domain memory approximation.

`test_radial_exterior.py` eliminates a spherical radial cold-plasma
exterior with constant Alfvén speed. Independent Bessel solutions,
spherical volume equations and energy integrals check the exact load;
its slow limit retains exterior potential energy through the normal
magnetic trace. `test_boundary_replay.py` reduces that limit to the two
existing radial magnetic states and checks the Hall-coupled gap rate
and the split between exterior storage and radiated power. Omitting
the exterior energy must change the answer. The magnetic-energy tests
also compare weak and modal evolution with nonuniform conductances,
both with and without image shielding. None of these radial checks
establishes a curved MAGE boundary law.

`test_boundary_exchange.py` checks inspectable incoming/outgoing impedance
signals, signed Poynting work, full magnetic traces and reference cross
terms on NumPy/JAX, including grazing and unmaterialized loads. These
signals are not general MHD characteristics. `test_boundary_replay.py`
also checks interval energy balance and continuous magnetic state across
held-input jumps. `mage/test_impedance.py` checks saved boundary grids,
fields and interval work records. Recording outward work does not feed
energy back into MAGE or establish two-way conservation.

`test_exterior_storage.py` checks the conditional curved derivation in
`exterior_closure.rst`: integral potential/current energy orthogonality,
an exact force-free dipole twist, its exterior inductance and the signed
Poynting flux for a connected line or an explicitly absorbed segment.
It is a CPU analytic oracle; no curved production boundary is selected
by these tests.

`test_inductive_termination.py` uses the production magnetic-energy
and reference-correction solvers for the specified Hall-free dipole
continuation. Split and unsplit energies give the same decay/history
without extra state. Matching E and boundary work are checked after a
load change with fixed reference forcing, on NumPy/JAX and in both
physical and mixed coordinates. Its absorbing radius is a benchmark
input, not a new MAGE setting.

`test_quasistatic_boundary.py` checks the explicit slow half-space
approximation: potential magnetic storage, surface Faraday, positive
radiated power, and the coupling between scalar and rotational electric
fields. It measures the first omitted term and separate error orders;
the large storage response must not hide a smaller-sector error.
These maps retain the physical normal magnetic trace, not fitted
relaxation variables. Their asymptotic accuracy is not uniform near
grazing fields and does not establish curved-boundary accuracy.
`test_loaded_gap.py` closes a separate uniform oblique sheet/gap/exterior
benchmark in Fourier/Laplace variables. It checks all volume equations,
FAC-rate mapping, both boundary laws and integrated magnetic work, with
independent scalar solutions in the radial case. The optional
`check_boundary_response --coupled-gap` sweep compares actual ionospheric
electric/current responses, not just isolated admittance errors. It adds
no time-domain or curved boundary model and is an explicit CPU diagnostic.
The non-axisymmetric force-free benchmarks construct their fields from a
particular curl solution, a divergence correction and harmonic images.
Exact symbolic identities precede the numerical radial-convergence check.
They also check propagation of the third Faraday equation from the two
field-line transport equations and the solenoidal condition.

`test_field_line_induction.py` reconstructs full interior E from known
manufactured fields, including longitude variation, both polarities, the
apex, reversed/null paths, and quadrature split at radial cell edges.
Independent spherical finite differences check all three Faraday components.
`test_igrf_mapping.py` tests the same maps on actual non-axisymmetric IGRF
traces, using independent scalar line integrals to construct ideal E.
Analytic FAC and potential magnetic rates have separate Cartesian
Ampere/divergence/Faraday checks, and the background is compared with
ppigrf. Both cap and conjugate paths converge under transverse refinement;
NumPy/JAX application, path reversal and vector-frame rotation are covered.
CPU traces are reused across backends. The larger twelve-path refinement
survey is `scripts/tools/check_igrf_mapping.py`. This verifies the mapping
mechanism, not arbitrary ionospheric/Alfvén closure or full IGRF evolution.
`test_igrf_evolution.py` couples a manufactured time-dependent IGRF solution
to the sheet and full upper load. It checks independent local equations,
both normal traces, volume energy, SI-unit ribbon mapping, input-event
timing, and reconstruction of higher-degree field-aligned currents. A
separate load-quadrature refinement splits at the actual IGRF grazing curve;
manufactured forcing alone can hide quadrature error. Its exact four-mode
space includes a nonzero but stationary constant-alpha current, not a
general evolving IGRF current distribution. The work compiler runs on both
backends; provider geometry and independent numerical differentiation are
CPU diagnostics. See `docs/source/igrf_validation.rst` for scope and results.
`test_igrf_currents.py` checks nonuniform, time-varying prescribed sources,
actual IGRF separating surfaces, global current balance and sheet junctions.
Independent weak and Cartesian divergence tests distinguish transported
labels from geographic longitude. Current maps are reused on NumPy/JAX.
These source-space checks do not certify loaded IGRF evolution; the separate
`check_igrf_current_field.py` audit measures SH/radial reconstruction errors.
`test_igrf_current_projection.py` adds independent dipole surface/delta
integrals and analytic Ampere, divergence, Faraday and boundary checks
for continuous radial Green integration. The IGRF reconstruction audit
factors the paired sheet's square-root endpoint behaviour instead of
giving it a thickness. It also tests an independently integrated ideal
potential against ribbon mapping, analytic volume energy/cap averages,
and analytic dipole potential seeds on closed and cap legs. The current
induction diagnostic refines actual IGRF sheet/volume mapping and compatible
potential seeds across the separator. These prescribed-rate checks are
not acceptance of a boundary-loaded IGRF trajectory.
`test_dipole_gap.py` checks that a finite-space sheet residual is transported
into the volume, not silently removed by fitting E a second time.
`test_axisymmetric_induction.py` checks an independent boundary-first rate:
surface Faraday determines the potential rate, while endpoint inductance
determines the torsional rate directly, without the magnetic-work solve.
Actual Hall/Pedersen and upper loads pass local Faraday and an independent
energy check. A degree-one Hall input exposes a missing explicit unpaired
grazing-current contribution in the existing finite current space. Tests
check the candidate mode's finite energy, cross energy, distributional total
current balance, and exact Hall-free decay. The numerical reconstruction
comparison is not a fit of evolution equations or a complete native-model
validation; the production guard remains in place.
`test_grazing_current.py` extends the independent half-sheet checks to
longitude-dependent modes: exact cap moments, toroidal divergence, jump
traces, zero normal field, full-field magnetic energy (including cross
terms), and refinement of the remaining field-alignment defect. This is
an experimental space extension, not a complete native convergence test.
Its regular cap current is checked against an independent curl of the
magnetic primitive. The native Ampere audit includes this source as well
as the ordinary current basis; a terminating mode is not only a delta sheet.
Near the upper equator, distinct one-sided samples must not be classified
as on-sheet merely because `sin(theta)**2` rounds to one. The regression
also exercises the clustered boundary-trace quadrature, without shifting
its nodes or replacing the physical jump by an average.
`test_dipole_currents.py` checks the alternative connected current basis:
conjugate and along-line continuity, axis regularity, zero net current,
independent vector quadrature, exact nesting, batched/adjoint/JAX maps,
and assembly with the unchanged gap energy and boundary laws. Refining
the auxiliary magnetic basis must retain the physical state dimensions
and normal traces, with either SH normalization. Independent
smooth-current and square-root-cusp magnetic solutions test reconstruction
convergence. Finite upper normal current may give an integrable, non-L2
volume current at grazing; its diagnostic uses fixed off-interface probes,
not a divergent squared-current norm. These tests do not certify arbitrary
native-driven current states or the curved model's spatial convergence.
The current basis now reconstructs its toroidal field directly with a
Fourier Green integral, without projecting singular radial current into
SH or interpolating it radially. Independent tests cover analytic pole
limits, both Fourier phases, the exact integrable cusp, radial Ampere's
law, and smooth/singular magnetic energy. The energy uses that same field.
The transverse current remains subject to the poloidal SH approximation.
`test_gap_reconstruction.py` checks an experimental alternative, not a
production switch: magnetic-potential traces give explicit boundary
currents, while direct radial Green quadrature integrates the varying
current. Independent solid-harmonic matching, lower-plus-gap volume energy,
manufactured poloidal fluxes and a separate force-free Poisson solution
check their signs and consistency. Footprint gradients use their actual
functions rather than truncated SH; independent weak derivatives check
both normalizations. Analytic footprint moments also sum the missing
positive energy without new states. A regression checks that changing the
continuation preserves the same trace space and metric when its energy
tail is retained. Exact one-sided footprint-gradient jumps are checked
against the actual trace functions, with both SH normalizations; the native
diagnostic reports the resulting tangential-electric jump independently
of its off-interface ribbon probes. Radial tables interpolate a single
magnetic flux and its derivative, preserving divergence rather than
separately interpolating field components. A manufactured logarithmic current tests Green integration
uniformly near the upper boundary. The known cap logarithm is subtracted
at the samples and restored with exact log-weighted moments, not cut off.
Independent full-vector integration checks the common current/junction
energy and its mixed terms. NumPy and JAX run the same numerical checks.
`test_regional_traces.py` checks a separate topology-aligned potential
prototype: independent weak differentiation, exact one-sided jumps,
pole values, fixed coordinates under harmonic refinement, and separate
energy-cutoff and quadrature refinement. Its high-degree recurrence is
checked against independent associated-Legendre evaluations. The potential
is continuous; its physical gradient is not replaced by a harmonic fit.
Nested-space checks vary closed and cap degree independently and together;
common functions retain their gradients, continuation, energy and jumps.
The independent Newton normal-trace integral includes both footprint line
sources. Analytic harmonic eigenvalues and finite-gap images check signs
and radius factors; nonsmooth traces check algebraic SH convergence to
the integral. Scalar, batched and zero inputs cross its explicit SciPy
boundary without changing the configured array backend.
`mage/test_impedance.py` also replays the new reconstruction from saved
inputs/tables, selects a Fourier sector without refitting, preserves exact
native input knots and compares exponential with adaptive integration in
magnetic-energy norm. It exercises both potential spaces and the optional
six-coordinate electric-continuity constraint, checking the saved reduced
coordinates and exact interface jump. These tests do not establish native
gap convergence. The optional interior-Faraday check retains reference,
response and correction separately, including per-probe errors; neither
subtraction nor a single global normalization may hide a local defect.
The footprint-jump report likewise retains both total fields, not only
their difference. Optional direct Newton evaluation of inner Br_dot saves
its integration estimates and the harmonic result alongside it; it does
not change the evolved history or reconstructed electric field.
Repeated radius/colatitude pairs reuse their latitude integrals before
longitude phases are applied. Tests compare repeated and separate points,
including poles, mixed radii and nearby but distinct colatitudes; no
tolerance-based coordinate merging is permitted.
Setup tests ensure that no unused radial SH projection is assembled;
explicit component projections remain independently testable. Shell
geometry is validated for every current reconstruction, including the
direct axisymmetric case.
`test_current_potential.py` checks the smooth magnetic-reconstruction
experiment's curl, divergence, normal traces and backend behavior. Its
resonant radial logarithm has an exact symbolic check. A separate
longitude-dependent junction mode retains the field-aligned current jump
and both normal traces, but its SH divergence correction has a measured
source tail. Tests check that residual independently, instead of treating
small field changes as proof of local Maxwell accuracy. A symbolic radial
Green identity and polynomial-source solve validate the Neumann inverse.
The actual Alfvén operator checks zero scalar boundary work despite a
nonzero gradient magnetic field at the upper sphere. These are experiments,
not a replacement for the general segment-current space or a validation
of arbitrary longitude-dependent histories.

The same file checks independent weak Faraday diagnostics for saved/native
gap histories. Exact, zero-normal-trace magnetic test fields pair the
volume B rate with the actual sheet E and upper voltage; no assembled
energy matrix supplies the expected result. Globally smooth Fourier/flux
polynomials and independent axisymmetric regional tests have distinct coverage.
For the connected current basis these diagnostics integrate the actual
toroidal field with cap-u/closed-latitude quadrature, without recreating
radial SH samples. Analytic torsional histories, both Fourier phases and
independently integrated singular-cap work test this route on both backends.
Analytic electrostatic and inductive histories check boundary-work signs,
nonzero magnetic work, both hemispheres and the closed region. A separate
inductive sheet history checks the junction contribution. Full angular quadrature checks
the low-mode overlap shortcut, including the continuous junction field.
Both NumPy and JAX run these tests. A finite set of smooth tests is not a
certificate for arbitrary current sheets or cap-local longitude structure.

The harmonic double layer in `electrodynamics/dipole_junction.py`
keeps the actual interface rather than truncating its volume source.
`test_current_potential.py` independently checks the analytic Fourier
kernel, off-sheet curl and divergence, Neumann reflection convergence,
the field-aligned jump under one-sided refinement, and all three Faraday
components after composition with the ribbon operator. The tests also
exercise both backends, batches, adjoints and JIT application. These are
magnetic reconstruction and local induction checks, not validation of
the other endpoint's law in an arbitrary assembled trajectory.
Exact on-interface sampling remains unsupported and fails explicitly.
The expensive sheet-jump refinement and finite-difference volume audit
run on NumPy; JAX has independent kernel, field-equivalence, magnetic-identity,
boundary-convergence and operator tests instead of duplicating these studies.

`test_gap_closure.py` checks the **same computed magnetic rate** against
the sheet, full interior Faraday, both ribbon endpoints and the upper load.
Its independent smooth two-state history has nonzero poloidal induction,
FACs, Hall resistance and prescribed incoming drive. Two voltage functions
derived from that history enter the existing factories as LinearMaps, not
a new basis class. Refining the actual DipoleGap current patches approaches
the same analytic rate approximately quadratically at three radii; forcing
is held fixed and never adjusted using the numerical residual. This is a
controlled manufactured solution, not arbitrary-MAGE or junction validation.

Coupled trajectory snapshots use the `physical_vector_v1` formulation:
prescribed radial current drives only the caps, while low-latitude current
continuity has a zero right-hand side. Electric matching uses all three
pointwise components before horizontal projection. IGRF mapping vectors are
aligned with the same B used by Ohm's law. `test_interhemispheric.py` checks
these identities, manufactured solutions, and convergence to an independent
regular axisymmetric steady solution. Updating a snapshot must follow an explained equation change,
not merely an observed difference from an earlier output.

The manufactured coupling solution is checked over four decades of the
current/E weight. The weak-current test uses the full three-component E
residual, not its older horizontal approximation. Coupled surface quadrature
is checked independently of the model-grid projection weighting policy.
`test_electrodynamic_response.py` also checks that internal Ohm-law projection
discards known unresolved E modes without damping retained Faraday modes.
These identities do not establish convergence for arbitrary forcing: broader
studies must refine the basis, product grid and conjugate quadrature separately,
compare physical fields off the fitting nodes, and vary the current/E weight.

MAGE tests distinguish missing ReMIX coverage from observed zero FAC, recover
a known SH field from cap-only samples, check moving-source coverage against
the fixed RI/RM dipole caps, and reject using a cap-only input as global
prescribed current. The saved-input and in-memory workflows retain the same
domain contract and the existing input-jump timing checks. These tests use
synthetic forcing, not a full MAGE event validation.

`test_radial_alfven_induction.py` checks the boundary-only radial model:
analytic modal rates, Hall cancellation, Pedersen/radiation energy loss,
reference residuals, and complete `Simulation` trajectories with Euler,
exponential, and adaptive integration. The workflow tests include voltage
and conductance events, both live magnetic states, saved restart, streaming,
and coupled equilibria. `test_alfven.py` and `test_alfven_boundary.py` check
the stationary local characteristic conventions. No exterior fluid solve
is part of this model. These tests do not validate the experimental
oblique dipole/MAGE dynamic boundary.

`test_alfven_impedance.py` checks the full memoryless tangential load:
radial and oblique power, frame covariance, exact grazing behavior,
the nongrazing zero-wavenumber half-space limit, and portable LinearMap
semantics. `test_gap_impedance.py` checks the dynamic-normal dipole gap's
complete magnetic energy, both surface Faraday equations, Hall and
Poynting work, unclamped outer flux, and one-way reference evolution.
`test_boundary_replay.py` adds an independent three-state radial history:
both boundary normal fields and the FAC-associated field evolve with
Hall/Pedersen coupling. Analytic scalar equations generate physical E/B
samples; only their incoming combination drives the spherical-field and
magnetic-energy assembly. Off-grid fields, volume Maxwell identities,
changed sheet loads, boundary work and smooth-input cadence convergence
are checked on NumPy/JAX. This is not a curved-MAGE convergence certificate.
The native reconstruction CLI's optional `--input-cadence-strides` audit
keeps the input fit and output clock fixed while dropping input samples.
Its separate implicit-Radau comparison checks integration, not unknown
sub-cadence input. `mage/test_impedance.py` checks the report against an
analytic scalar solution and exercises it in the saved-table workflow.
`test_gap_impedance_ribbons.py` independently checks both ribbon
components in axisymmetric cases and convergence of evolved twist
against the analytic line-inductance solution, including the junction
current rather than smoothing it away.
It also checks signed normal-Faraday error attribution: an exact
poloidal history has no residual, while a deliberately changed magnetic
rate produces exactly the independently reconstructed trace error.
The transported start and negative end contributions are tested
separately: cancellation between two inaccurate boundary traces must
not be mistaken for two accurate traces.
`test_gap_impedance_nonaxisymmetric.py` adds an independent ideal,
curl-free, longitude-dependent voltage with zero magnetic rate. This
checks source orientations and the exact nullspace, not arbitrary current
evolution. Cusp-aligned quadrature integrates the actual retained field
without changing that strict cancellation tolerance. A CPU refinement test
requires decreasing endpoint errors and bounded current-rate errors;
the underlying maps and exact identities run on both NumPy and JAX.
`scripts/tools/check_gap_impedance.py` independently measures
both ribbon covectors and current reconstruction under spatial refinement;
those general convergence checks currently expose unresolved errors.
For the current basis, curl is independently differentiated from the
actual magnetic field rather than inferred from obsolete SH coefficients.
A separate regression checks derivative-step convergence and the outward
trace at radial-cell boundaries. Junction tests ensure that mixing boundary
and interior points in one query cannot change a boundary field value.
These are tests of a chosen local termination, not a claim of exact
transparency or converged general MAGE dynamics.

`test_magnetic_energy.py` checks the weak magnetic-energy formulation
against the radial equations and the exact closed-dipole torsional
inductance equation. It also checks basis covariance, Hall cancellation,
batch/adjoint/JIT use, and preservation of diagonal metrics.
The exact absorbing torsional history is checked on a Faraday loop crossing
the cap/closed separator, including its magnetic/electric jumps and zero
interface work. Independent spherical-volume integration checks its full
magnetic-energy norm. A Hall/Pedersen work bound includes exactly grazing fields
and very small radial components; physical terms must not disappear through
subtractive cancellation. These checks do not prove the general Hall-coupled
junction problem well posed.
A planar current-step example independently checks the Hall-driven
Fourier response. Together with symbolic jump and summation checks, it
distinguishes continuous tangential E from a logarithmic Br footprint;
finite magnetic energy does not imply bounded pointwise fields.
`test_alfven_admittance.py` derives the oblique scalar load independently
from outgoing-wave power and checks its finite-energy dipole voltage
space. Quadrature convergence for admissible voltages is distinguished
from the genuine grazing divergence of unrestricted voltages. These
tests establish the building blocks, not a complete MAGE closure.
The changing-normal-B tests also check surface Faraday, the inhomogeneous
equatorial trace, and orthogonality to the free homogeneous voltage space.
Independent grazing tests distinguish finite boundary energy from a
regular current: a quadratic voltage has an equatorial flux-jump current,
while a regular current proportional to cos(theta) requires a voltage
that is not twice differentiable at the equator. The latter is an analytic
convergence benchmark, not just comparison to the previous implementation.
An explicit counterexample also checks the nonzero twist-rate mismatch
between independently radiating cap lines and adjacent closed lines. A
passing test here records the limitation; it does not certify that boundary
choice as a smooth global closure.

`test_dipole_gap.py` checks the assembled curved-gap model: independent
patch-current integrals, current compatibility and magnetic normal traces,
total-energy work including a changing outer normal field, inner Faraday,
both ribbon components, batches/adjoints/JIT, and exact input-interval timing
with exponential, Euler and adaptive integration. A singular magnetic space
must fail, not be rescued by truncating current states. These tests do not
claim complete spatial convergence or native MAGE workflow integration.
The exact axisymmetric magnetic field has independent finite-difference
Ampere tests for both dipole polarities, spherical-volume energy integration,
and a weak ribbon test against every retained current mode. Both exact
axisymmetric and general SH paths retain batch/adjoint/JIT semantics.
A global field-line electrostatic potential must give zero magnetic rate
when its sheet forcing and upper voltage are imposed together. This is
an independent cancellation test, not a comparison to a saved trajectory.
The junction-current Hall source is checked against an independent integral
of its smooth curl and both delta functions. Omitting the delta terms would
violate global normal-flux conservation. The q block's independent Pedersen
rates check its induced response.
`scripts/tools/check_dipole_gap.py` independently evaluates both ribbon
equations for a manufactured current-bearing state, with optional
axisymmetry. It reports caps and closed lines separately, including their
signal magnitudes; psi and phi covectors have different units and must not
be combined into a single norm. It also compares reconstructed curl(B)/mu0
with alpha*B0 for the state and its rate, and differentiates physical sheet E
at independent points to check radial Faraday without Helmholtz analysis.
The diagnostic itself has analytic constant-alpha and poloidal/Hall checks.
Angular projection loss and radial reconstruction error are reported
separately, with absolute current and induction RMS magnitudes. The signed
angular energy remainder is not clipped to conceal quadrature error.
`--time 20` evaluates a later manufactured state rather than only the initial
condition. This is a convergence diagnostic, not a CI assertion of general
accuracy or a native MAGE validation.
Its `--history` mode instead compares evolving fields against the exact
axisymmetric, Hall-free absorbing-boundary solution. This solution admits
a separating current sheet. The tests independently verify its ribbon
inductance, full sheet law, outgoing-wave power and local energy balance,
then check convergence of the assembled model's finite fields and smooth
integrated FAC. Assembly quadrature follows flux-patch footprints on both
spheres. The convergence pair uses 6 and 12 flux bins per region; the
unsmoothed current field must be checked in its convergent regime, not
against the earlier SH-smoothed-field errors. The diagnostic also reports
a narrow-band FAC integral,
which converges more slowly than the smooth observable. FAC peak height
is not treated as a physical layer-width prediction. This benchmark does
not validate general Hall-driven ground fields or native MAGE evolution.

`test_dipole_gap_junction.py` checks the incorporated axisymmetric sheet
coordinate: its Ampere jump, separation from volume alpha, closed self/cross
energy integrals, Hall footprint delta functions, forced energy balance,
and use of the existing time integrator and restart. Interior E checks
retain the finite-SH sheet residual under ribbon transport; a focused CPU
history test checks convergence against the exact Hall-free solution.
Independent volume
and integrated-ribbon tests in `test_dipole_gap.py` also exercise the enriched
space. Non-axisymmetric tests also check the Fourier sheet energies,
cross-energy integrals, upper magnetic traces and zero scalar FAC work.
Auxiliary SH energy refinement is monotone and reproduces the exact m=0
integral; independent radial quadrature refinement must agree.
The connected volume-current and sheet fields use a common positive Gram.
An independent flux-antiderivative reference checks generalized energies
and near-canceling field combinations, including a case where separate
self/cross quadratures previously gave negative energy. Positivity alone
does not pass: radial refinement must resolve those weak directions.
Nonaxisymmetric direct three-component volume integrals separately check
the full Gram, mixed terms and both SH normalizations.
`test_current_coordinates.py` independently changes between two complete
polynomial coordinate systems and checks field evaluation, the H and C
congruences, electric drives, and physical trajectories. The cap Jacobi
normalization changes coordinates, not the currents retained by the model.
It also embeds a lower longitude band into a larger one and verifies
invariance of fields, both induction matrices and the full evolution
under axisymmetric Hall and upper loads, on NumPy/JAX. This justifies
controlled Fourier-sector experiments for those loads, not filtering
general longitude-dependent conductances or forcing.
The streamed volume-work assembly is checked against independent dense
angular pairings, including every state block, both outer-normal modes
and mixed harmonic normalizations. Batching retains the original nodes.
No separate sheet evolution, artificial width or regularization is
introduced. Boundary quadrature comes from `dipole_boundary_grid`, resolving
all flux-patch footprints on both spheres for the exact axisymmetric field.
The general finite-SH volume-current field is smooth across those edges;
its boundary quadrature instead needs to resolve the actual junction jump
and the grazing load, without redundant subdivisions at every patch edge.

`scripts/tools/check_junction_sheet.py` uses that same `DipoleGap` assembly
as a reproducible CPU convergence diagnostic, not a new `Simulation` option.
It compares original/enriched spaces,
Hall-free exact errors, Hall refinement and the predicted logarithmic Br
coefficient. All q and below-sheet fields are retained. Strong-Hall and
longitude-dependent evolution are not certified by the favorable
Hall-free result; see `docs/source/boundary_response.rst`.

`mage/test_gap.py` reads a manufactured native-format ReMIX history,
projects the incoming drive and evolves the fixed-normal dipole gap.
It checks current signs/units, exact nonuniform source times, invariance
to an added outgoing wave, explicit projection losses and net current,
and passive outgoing response after a sheet-load change. Exponential,
Euler and adaptive sampling must preserve the same input events for
materialized and matrix-free operators. This does not validate a native
MAGE event. The history integrator accepts an assembled state operator
and forcing history, independent of the particular boundary law; tests
cover multidimensional states, nonzero feedback and NumPy/JAX ownership.
Magnetic references now obtain current moments directly by
weak Ampere projection, with tests against independent toroidal fields;
normal and gradient fields remain an explicit, inactive remainder.
An independent higher-degree Legendre input checks that finer source
quadrature prevents aliasing into retained modes. GAMERA reader tests
recover manufactured polynomial perturbations on reordered radial stencils,
without extrapolating the much larger background dipole. ReMIX potential
mapping has its own native zero-extension rule and can run without FAC
datasets; missing current coverage is still an error. The native magnetic
trace sensitivity and convergence experiment in `check_mage_gap.py` is a
separate diagnostic, not a CI dependency on local data. It can use every
saved timestamp and audit both ribbon endpoints. A manufactured highest-m
cosine input checks that its default longitude partition does not lose the
Nyquist current phase.
`mage/test_impedance.py` checks the full-impedance diagnostic's native-like
input fit with independent analytic fields: both magnetic Helmholtz parts,
potential gauge, longitude phases, ideal grazing trace, grid-independent
evaluation, affine-drive invariance and history/energy bookkeeping.
Independent scalar/vector arrays check absolute and regional RMS histories,
fixed interface bands and whole-history error normalization. A zero
reference has no relative error scale; no denominator floor is introduced.
Saved equation rates retain the exact input-knot convention for later
closure checks without numerical differentiation of the output history.
The initial normal-trace attribution separates direct-minus-weak-projected
sheet curl by magnetic state component, preserving signed contributions
and the unmasked total. A manufactured resolved curl and an intentionally
unresolved current field check both outcomes independently. Refinement must
clear the latter without changing its directly evaluated magnetic field.
`test_dynamic_normal_cusp.py` checks exact time-dependent half-space
responses against direct Faraday and magnetic energy, including the history
term omitted by instantaneous cusp cancellation. It also checks signed
weak Faraday observables with nonzero normal rates. Footprint support is
a diagnostic averaging region, not smoothing applied to model fields.
`test_gap_normal_space.py` checks independent enriched normal coordinates:
all field, energy, volume-induction, and forcing maps equal the full
magnetic problem's Galerkin pullbacks. Independent Jacobi-weighted moments
check square-root tails; exact Legendre-Q moments check both logarithmic
tails and reflection signs. Quadrature refinement is checked separately.
Native-like histories retain signed residuals and save canonical
SH normal coefficients for independent replay, including for non-orthogonal
state coordinates. These tests do not turn the dynamic cusp into a
constraint on the FAC amplitude or certify native spatial convergence.
`test_gap_residual_work.py` uses manufactured ideal electric fields with a
nonzero Faraday residual to check the complete volume/boundary work
identity. Both residual terms are needed. Independent cap and closed-line
integrals reproduce the same work, including exact apex samples without
dividing by the radial background field.
An independent exact-current companion also checks the modified-test
interpretation of `H+C`: its discrepancy from the physical test equals
the oriented boundary pairing of a known potential trace with the normal
Faraday residual. The same fixed smooth current fails this physical test
with an insufficient normal space and passes when the required normal
modes are retained. This is a finite-space consistency check, not native
gap-convergence certification.
An independent exact-current Galerkin model checks radial convergence
of the energy metric, volume correction, evolution operator and complete
10-second propagator in a fixed smooth physical space. The PFAC forward
operator separately converges against an exact smooth dipole current field
in `test_gap_field_lines.py`; neither check relies on the old code as truth.
`test_magnetic_energy.py` tests the energy-stability diagnostic using exact
propagators in nonorthogonal coordinates: negative eigenvalues alone must
not conceal transient physical-energy growth.
`mage/test_normal_trace.py` checks the conditional equilibrium diagnostic
and rejects saved states with missing or incompatible current coordinates.
Independent analytical gradients and rotated gradients check the direct
spherical Helmholtz Green integration, including a discontinuous trace
and both real Fourier phases. This diagnostic has no latitude bandlimit.
`test_dynamic_normal_cusp.py` demonstrates why pointwise derivatives of
canceling jump traces need not converge even as fields and weak Faraday
residuals do. That counterexample does not excuse unbounded field errors.
Saved nonuniform radial cells are replayed exactly; older uniform-only
reports retain their declared geometry. Native-like impedance experiments
exercise both radial spacings and the optional unforced-energy audit.
`scripts/tools/check_mage_impedance.py` separately audits real input losses,
cell-to-face sensitivity, spatial refinement, endpoint ribbons and time
integration. Its native data are not a CI dependency. The diagnostic
can use `--trace-order` to attribute endpoint errors to unresolved normal
Faraday and the remaining gap/current mismatch. Both signed pieces and
the original residual are retained; no electric field is replaced in
the physical solution. Native-like tests check their linearity across
reference, response and correction histories.
The diagnostic
currently fails general spatial/input convergence; passing synthetic tests
must not be interpreted as native-event validation.
Ribbon reports distinguish error relative to the full endpoint E from error
relative to its much smaller inductive change. Both need checking: accurate
noninductive transport can otherwise mask a poorly resolved induced response.
Refinement must preserve both the physical incoming voltage and its
gradient, even when the outgoing-load basis changes. A separate test
checks fixed-load projection invariance. Nested flux/longitude patches
retain the old physical currents and magnetic projection without refitting.
The longitude Nyquist check demonstrates that increasing SH degree cannot
recover the missing m=3 current phase on a six-sector partition.
`test_gap_field.py` checks modal magnetic energy against an analytic
current field and direct volume quadrature, including unnormalized SH
and complex cross terms. Radial and constant-alpha dipole current laws
are exact even with one inverse-radius interpolation cell. Polynomial
radial flux through degree three independently checks both the field's
curl and the shared diagnostic derivative, including exact edge points.
Surface Green
kernels must share storage at repeated radii; their adjoints retain the
corresponding sums. Both backend paths run these checks.

The native-data Faraday diagnostic in `scripts/tools/check_gamera_faraday.py`
has a manufactured changing-Br test in `mage/test_scripts.py`. Its outputs
measure compatibility of derived cell-sample boundary data, not GAMERA's
own discrete induction residual. `mage/test_gamera_boundary.py` also checks
the separate coupling E's CODE-unit conversion, geometric shell matching,
and exact source-time agreement. Manufactured restart fluxes verify the
inner-face component and internal `t-ot` interval independently of cell B,
output cadence, and the next integration step. Native checkpoint results
and their limitations are recorded in `docs/source/input_workflows.rst`.

`test_current_boundary.py` checks the analytically derived sheet, cap-cusp
and upper-grazing magnetic tails against split quadrature and independent
Neumann Green coefficients. Their gradient corrections must preserve every
retained SH coefficient; they are evaluation refinements, not smoothing or
new states. Prepared boundary fields must reuse their sheet Green integrals
across spatial batches and retain the same fields, batched application,
adjoints, and materialization on NumPy and JAX. No new cache object or
physical approximation is involved.
The lower tails now include sheet curvature and the jump in the regular
part of the volume current, in addition to the leading cap cusp. Tests
check the cubic absolute-power/logarithmic moments independently and the
improved coefficient convergence against the Neumann integral for both
sheet families, two radius ratios, and separate cap/closed volume modes.
They do not infer field accuracy from retained-coefficient preservation
alone, or replace a native re-solve when boundary-work assembly changes.

`test_local_inductive_layer.py` supplies a separate local startup
benchmark: two potential magnetic half-spaces, a resistive sheet, and a
held square-wave electric drive. Independent spatial differences check
the volume equations and Faraday signs; modal power checks the sheet
work. The actual gap-history integrator is compared with the analytic
solution, and time quadrature checks continuous magnetic flux. The
Poisson-kernel electric solution distinguishes physical first-order
induction from artificial heat diffusion. This is a local principal-part
benchmark, not a validation of the curved upper boundary or all interfaces.

`test_regional_traces.py` also checks the geometry-only closed-endpoint
embedding against independently integrated derivatives, exact retention
of low polynomials, nested trial spaces and congruence of energy/work.
`scripts/tools/check_mage_endpoint_space.py` uses that embedding to
re-solve fixed physical forms, then expands the states for the existing
independent audits. These projected endpoint shapes are not fitted to a
trajectory, and their parent polynomial cutoff still needs convergence.
`check_mage_resolution.py --endpoint-base-degree` also assembles this
compact space directly, independently of the parent's closed cutoff.
Its `--degrees` controls the projection cutoff; `--startup-offsets`
re-solves both held-input totals. Tests compare direct compact gradients,
continuation, energy, nonsymmetric Hall work and analytic jumps with full
space congruence on NumPy/JAX. Newton diagnostics expand only the small
batch of sampled fields, not a full dense evolution operator. A physical
small-gap end-to-end test checks both boundary forms and the compact
checkpoint/replay/interface-audit path. Refining the projected profiles
is not yet exact singular-function evaluation or an interface pass.
`test_gap_impedance_ribbons.py` independently checks patch flux
against electric circulation, including units, all edge orientations and
deliberately inconsistent data. Neither passing check enables the curved
production model without the remaining native spatial/energy validation.

`test_regional_potential_field.py` checks direct magnetic layer evaluation
without a lower SH-continuation cutoff. Independent solid harmonics,
two-dimensional Biot–Savart quadrature, kernel derivatives, and vacuum
curl/divergence test signs and all three components. The exact one-sided
surface trace is tested separately from off-surface limits. Batch scaling,
zeros and compact embeddings must preserve the same field on NumPy/JAX;
the special-function integration itself is an explicit CPU diagnostic.
The gap-history manufactured replay exercises this evaluator plus the
regular finite-gap image, as well as the older SH continuation. Native
`--potential-heights` results compare evaluations of one saved state,
not different solutions or a Faraday residual. A lower boundary jump
enforced by the analytic layer identity is labeled as such. Focused
`--endpoint-indices` runs must reproduce the corresponding full-run
ribbons, and cannot be reported as checks of all nine endpoints.

`test_regional_traces.py` independently evaluates potential-jump magnetic
energy through the Newton surface-current integral. It checks logarithmic
product quadrature, the longitude kernel, exact harmonic eigenvalues, and
convergence against the harmonic sum, including regional cross terms.
This changes evaluation, not the magnetic norm or physical state space.
Its rotating-dipole benchmark also checks the complete boundary-work
equation against every regional-potential, continuous-current, paired-sheet
and independent half-sheet test direction in the chosen finite space.
The electric field is known independently from rigid rotation: it must
induce the exact potential dipole and no FAC rate, without a finite-cell
volume correction. This is an independent solution, not a second evolution
of the same assembled matrix.
The complementary changing-twist benchmark has a nonzero, analytically
known FAC rate. It checks the exact magnetic-energy metric and boundary work
against every continuous-current and sheet direction, including their
cross terms, on both backends.
The independent upper-equatorial potential tails are checked by weak
integration of their exact angular gradients, positive magnetic energy,
and invariance when changing their harmonic continuation. These are
additional approximation functions, not fitted amplitudes or damping.
`test_gap_reconstruction.py` also differentiates actual manufactured
fields to check divergence and dipole-current alignment; deliberate
defects must be detected. The native reconstruction audit records these
off-interface checks at two derivative steps, separately from its ribbon
and boundary checks.
Both boundary Faraday reports retain the total reference and response,
not only their difference. A manufactured two-field test checks that a
shared defect is detected even when it cancels exactly in the correction.

`mage/test_impedance.py` also replays independent Pedersen/Hall changes
and a positive latitude/longitude-dependent conductance. Boundary
resistance products retain their full spatial dependence. An independently
refined longitude quadrature must recover the same energy-scaled operator;
the response may generate modes absent from the unchanged input fit.
Exponential and adaptive histories must agree at the original input knots.
The upper-equatorial variant retains its actual boundary gradient in
mixed boundary/interior batches. The optional `--upper-faraday-tests`
report integrates both total solutions against independent whole-sphere
harmonics, beyond the state degree when requested. A small collection of
off-interface probes must not conceal an unresolved grazing trace.
These small workflow tests do not replace native spatial convergence.

`test_field_line_induction.py` also uses an independent degree-384
poloidal field with known full Faraday solution. It demonstrates that
radial table edges alone can severely underresolve a ribbon near its
apex. Explicit `theta_breaks` independently refine the angular integral,
including reversed paths and combinations with radial knots. They are
quadrature points, not magnetic modes or a change to the mapping law.

`test_gap_impedance_ribbons.py` also differentiates the actual reconstructed
interior E in all three spherical coordinates. A deliberately incompatible
sheet field must produce its analytically known, field-aligned Faraday
residual, while the mapping itself remains accurate. The native audit's
optional `--interior-faraday` uses the same independent diagnostic and
reports both errors for the total reference, total response and their
correction, each with its own rate norm. A tiny propagation error cannot
hide a boundary error, and a shared total-field defect cannot disappear
by subtracting the histories before testing them.

`mage/test_gap_history.py` checks the saved-history audit against an
analytic solid-harmonic potential and the full ideal sheet electric field,
including its radial component and both rate sides at an input knot.
The same fixture checks magnetic changes and electric integrals without
time differencing, including a zero window and a 1e-8-second window.
An independent Newton normal trace must recover the analytic finite-gap
solid harmonic. Endpoint checks include the full driven ideal radial E,
the held forcing's time integral and upper normal-field continuation.
A gradient upper E has zero surface curl but still fails endpoint
mapping for an incompatible manufactured history: neither check may
stand in for the other. Native use of `check_mage_gap_history.py` can
select `--volume`, `--endpoints` and `--seed-normal-tolerance`; adding
`--startup-integrals` applies them to the unchanged exponential replay.
The mutually exclusive `--startup-rates` uses its saved instantaneous
states and rates instead, including the initial right limit. It must not
silently replace rates with finite differences or omit the zero sample.
The Newton result is diagnostic only, never a correction to ribbon E.
Its closed-region source uses one all-degree Legendre recurrence and
its derivative, equivalent to the Jacobi formulas. An independent
degree-64 Jacobi-source test checks the complete Newton integral,
including both real phases and the footprint line sources. This
reduces diagnostic cost without reducing polynomial degree or changing
the integration rule.
`--boundary-traces` compares the volume field with the actual magnetic
jump/tangential field used by the lower/upper laws, separating potential
and current errors. It also compares the potential metric with its finite
volume continuation; it does not certify the current-field energy tail.
The history audit inherits the saved source quadrature unless explicitly
overridden. Tests check both provenance paths, so a finer field cannot
silently be audited using a lower source order than its assembly.
The high-degree manufactured Green case in `test_gap_reconstruction.py`
demonstrates why source quadrature requires its own convergence test.
Its full-vector energy check includes both separating-sheet families and
potential/current orthogonality, not just individual diagonal energies.
`check_mage_energy.py` independently refines the Newton energy integral
on actual startup states, response rates and mean magnetic changes.
It contracts the fields before kernel multiplication, avoiding another
large coordinate metric without changing the physical integral.
`test_regional_traces.py` checks this contraction, including complex
coefficients, both real longitude phases and signed cross terms, on
NumPy and JAX. The analytic solid-harmonic history fixture checks the
driver's removal of the finite-gap image against known harmonic energy.
These are selected-field metric checks, not an operator-norm bound,
a current-energy tail bound or a full native energy/work acceptance.

`mage/test_gap_history.py` also checks analytic footprint-jump signs against the vector
sheet law for both dipole polarities and longitude-varying conductance.
A negative control shows why changing Hall/Pedersen ratio breaks an old
state's interface compatibility, while common conductance scaling does
not. The startup replay is checked against a polynomial affine solution,
including a tiny nonzero coupling and a disconnected nonzero stationary
state. Its two auxiliary exponential columns give the magnetic change
and time integral directly, even for a singular generator; no time
quadrature or subtraction of nearly equal full states is needed.
`mage/test_footprints.py` checks the independent time-integrated lower
Faraday balance against an analytic decaying harmonic under two sheet
laws with the same initial magnetic state. A shared missing magnetic
change fails both totals even though it cancels from the correction.
These tests validate diagnostic machinery, not native convergence or
the existence of a singular magnetoquasistatic solution through the
initial load switch. A temporal E step is allowed; a spatial tangential
E jump requires the distributional Faraday check.

`check_mage_footprints.py --extra-colatitudes` adds fixed C2 latitude
bands away from the footprints. It retains the footprint tests and
splits quadrature at every band edge and both physical interfaces;
overlapping bands remain distinct measurements. Moment and manufactured
Faraday tests cover overlapping bands, the equator and both hemispheres.
These are additional observables, not smoothing added to the model.

`check_mage_gap_history.py --loop-orders` checks magnetic flux change
against circulation of the ribbon-reconstructed electric integral on
fixed, off-interface spherical patches inside the gap. The loops are
not aligned with the magnetic ribbons and use Stokes' theorem, not
finite-difference curls. The shared flux/circulation primitive retains
time and load axes, including zero changes, and has independent analytic
orientation, units and wrong-sign tests on NumPy and JAX. Patches avoid
singular interfaces; this check alone does not certify those interfaces
or all three components of the volume Faraday equation.
`--seed-loop-orders` maps the same patches to their lower footprints
and integrates the seed defect directly, retaining the reversed
orientation of a southern closed patch seeded from the north. This is
a conditional transport prediction, not a replacement for the independent
gap loop check. The manufactured saved-history test compares both
calculations, including unequal angular widths, zero time integrals and
state/rate pairs that deliberately violate Faraday.
`--loop-longitude-order` allows independent latitude and longitude
quadrature refinement instead of oversampling a smooth direction while
trying to resolve an oscillatory one; both orders are recorded.
Combining seed loops with `--seed-normal-tolerance` also computes
magnetic flux by circulating a Newton-integral vector potential.
Its source is the first angular derivative of the continuous regional
potential, without footprint delta sources. In contrast, the independent
normal-field integral retains both footprint lines from its distributional
Laplacian. Their flux/circulation identity is tested on nonsmooth regional
traces, as well as analytic spherical harmonics, with NumPy/JAX inputs.
This avoids the free normal trace's harmonic cutoff, not state-space
truncation. Edge quadrature and adaptive source tolerance remain separate
diagnostics; the source integrator's error estimate is not a flux bound.
`--seed-offsets` samples fixed colatitude neighborhoods of the original
normal-field seeds without moving the four flux patches. The saved-history
test verifies the expanded coordinates against the analytic field and
retains the original time and load axes. This distinguishes a shrinking
oscillatory residual from a fortunate zero at a single probe.

`test_lower_potential_test_rows_are_weak_normal_faraday` checks that
the lower magnetic-potential work rows equal independently integrated
normal-Faraday residuals. Arbitrary magnetic rates and electric fields
retain a nonzero defect, so the identity cannot pass just by setting
both sides to zero. The test covers the radius factor, curl sign,
gradient and rotated-gradient electric fields on NumPy and JAX.

`check_mage_resolution.py` independently reassembles nested cap and
closed-region potential spaces, preserving the native fit, current space
and upper load. It re-solves both totals and their initial reference
equilibrium, rather than interpolating an old history. The small physical
axisymmetric fixture in `mage/test_gap_history.py` compares fresh assembly
with reused forms and rejects changed source tables, even at the same
path. Source checksums protect that cache; they do not certify native
convergence or replace a durable archive of the complete replay chain.
With `--reuse-assembly`, changing only `--energy-order` recomputes the
lower potential energy while retaining the same boundary work, forcing
and current energy. The fixture compares this path with a fresh finer
assembly, including both startup histories, and forbids boundary-work
reassembly in the energy-only check.

`check_mage_gap_history.py --endpoint-normals` evaluates normal Faraday
at the same nine endpoint pairs without integrating their ribbons.
The manufactured-history test compares it with the full endpoint check
and forbids ribbon construction in the focused path. A completed
normal-only report does not claim to validate electric-field mapping.

`test_ribbon_transport_retains_a_distributional_seed_defect` in
`test_symbolic_physics.py` retains an explicit Dirac line source in the
field-line chart. Both ribbon equations and all off-interface checks can
hold while that Faraday defect persists. The test complements the smooth
transport identity; it is not a singular-solution existence theorem.

The planar Hall-step test in `test_dynamic_normal_cusp.py` independently
sums the exact positive-time magnetic-rate norm and bounds the infinite
magnetic-state tail. It checks the diagonal exponential on NumPy/JAX and
shows why continuous magnetic fields need not have a finite initial
energy-space derivative. The scalar magnetic energy still has a finite
initial derivative; these two derivatives must not be confused. This
analytic example does not certify the native dipole's initial layer.

The non-axisymmetric current benchmark in `test_gap_reconstruction.py`
has an explicit three-component magnetic field and nonzero field-aligned
current proportional to dipole flux times `cos(2*phi)` or `sin(2*phi)`.
The current coordinates, radial Green reconstruction and both normal
boundary traces must recover this independent field. Its explicit ideal
electric field in `test_gap_impedance_ribbons.py` also checks all three
Faraday components and the ribbon reconstruction, including a deliberately
wrong sheet field and a zero-rate batch. Polar logarithms are integrable;
these derivative tests do not assert uniform smoothness on the axis.

`test_current_potential.py` checks the Neumann Green kernel's exact
boundary derivatives, reciprocity and unit source jump through degree
2048, including a thin shell. The jump test integrates the differential
equation across adjacent floating-point radii; it retains the small but
resolvable volume term instead of mistaking that finite interval for a
zero-width limit.

The same file checks direct flux-sheet reconstruction against an
independent analytic volume-current field, differentiates its curl and
divergence, and exercises its full NumPy/JAX map and adjoint. The smooth
Neumann images are checked against independent Kelvin images. Closed
sheets and independently terminating segments retain the actual two
boundary spheres. `test_grazing_current.py` checks that splitting a
terminating mode into volume and sheet contributions preserves its
physical current. These interior tests do not certify singular boundary
traces or an energy matrix assembled with another approximation.

The common layer evaluator is checked against separate volume, paired-sheet
and grazing fields, including exact Fourier reuse, both real phases and
batched NumPy/JAX applications. Its energy Gram has an exact axisymmetric
normalization and an independent nonaxisymmetric Poisson-field comparison;
the latter also checks orthogonality to harmonic potential gradients.
Dedicated polar probes detect near-field quadrature panels that miss the
nearly radial source segment. These tolerances are independent of the native
trajectory's residual. `mage/test_gap_history.py` reassembles and evolves a
small physical axisymmetric case with both reconstructions, then compares
energy, histories, boundary power and time continuity. Saved layer runs must
retain their reconstruction in endpoint, power and startup diagnostics.
These checks do not establish native quadrature convergence.

`test_regional_traces.py` and `test_regional_potential_field.py` also
exercise sine-graded closed traces: weak harmonic projection, analytic
one-sided jumps, Newton flux/circulation, direct Biot--Savart and an
independent magnetic-energy sum. The finite trial space changes, but
the boundary law and current sources do not. Saved-history tests require
the coordinate label, reassemble changed spaces, and reject incompatible
cached forms. A finer trial still has to pass the native startup audit;
unit identities cannot replace that test.

Native replay initialization is explicit: `own-equilibrium` starts each
fixed load in its own steady state; `reference-equilibrium` deliberately
switches the response load from the common reference state. The saved-form
test checks that changing this choice reuses H, W and forcing, that each
own-equilibrium remains stationary until the first input event, and that
the old initial rate equals the operator change acting on the reference
equilibrium. Independent exponential/adaptive replay tests cover the
steady-start histories too. Footprint acceptance must reject treating an
initialization change as a resolution refinement. Equilibrium energy
audits test the states, not unit-normalized roundoff derivatives.

The reference tests in `test_alfven_admittance.py` ensure that adding an
outgoing wave does not change the incoming drive, and that unrepresented
rotational E is retained explicitly. `test_reference_correction.py`
checks total = reference + correction with moving references and load
events, exponential/Euler/adaptive integration, and diagonal/matrix-free
operators on both backends. An unchanged compatible reference must give
zero correction rather than a second copy of its response. These tests
do not infer an interior magnetic reference trajectory from MAGE's boundary
snapshots. Evolving the total gap solution requires compatible boundary
data, not an invented interior reference.

`test_dipole_gap_segments.py` checks local current states on connected
field-line segments, exact patch fluxes and the explicit net-current
constraint. `test_segment_gap_field.py` connects those currents through
unregularized SH projection to the radial Green functions and ribbon flux.
It tests the finite spatial approximation, not an assumption that a
discontinuous local current is exactly representable by a finite SH basis.

`test_igrf_loaded.py` checks the experimental general IGRF assembly against
analytic source moments, magnetic energy, boundary ideality, independent ODE
integration and rotating-dipole reconstruction. Its interface negative control
must detect an incompatible upper load. Finite Ampere loops include exact
delta-sheet currents; pointwise curls of their SH partial sums are not an
acceptance norm. Passing these component tests does not override the failed
loaded-trajectory acceptance documented in `igrf_validation.rst`.

`test_igrf_radial_current.py` checks a source-space Green inverse for the
toroidal sheet field: independent quadrature, exact magnetic jumps,
Cartesian divergence, finite-patch Ampere, and analytic finite-energy ring
identities. It also checks when a toroidal jump is insufficient for the full
sheet current. This is a CPU reconstruction experiment, not a replacement
for the unaccepted loaded IGRF model or its NumPy/JAX regression suite.

`test_igrf_sheet_field.py` tests the complete continuous-sheet Biot--Savart
field: radial return kernels, the analytic dipole limit, source balance,
independent Cartesian curl/divergence, the full poloidal-plus-toroidal
magnetic jump, and off-node alignment with IGRF. The external radial returns
define a Green inverse, not extra gap physics. These source tests do not
assert boundary-loaded or total-energy acceptance.

`test_igrf_volume_field.py` checks an unprojected continuous volume-current
inverse. Observation-centred ray coordinates cancel the Biot--Savart
singularity exactly, with no excluded cell or softened kernel. Independent
dipole and degree-13 IGRF fields test both boundaries and the gap interior;
Cartesian derivatives test actual volume currents and divergence. Prepared
endpoint-flux quadrature is checked separately from the volume integral.
The full energy Gram matrix retains all cross terms and continues total
inner normal field into the regular potential ball, without including the
fictitious radial return currents' energy. Five- and seven-coordinate
manufactured dipole benchmarks re-solve varying volume FACs, a separating sheet and
potential fields from an initially steady state. Its independent ideal
electric field supplies the forcing; boundary work, currents, sheet jumps,
and energy are checked on the same solved state and rate. This does **not**
accept the non-manufactured, independently loaded IGRF cap/sheet problem.
These are CPU reconstruction/reference tests; portable evolution operators
remain covered by the separate NumPy/JAX tests.

`test_igrf_boundary_field.py` checks source-conforming endpoint-current
quadrature, including the uncapped grazing profile and the entire polar
cap. Independent traced intersections and signed fluxes test geometry;
analytic dipole fields and a separate solid-harmonic solution test the
magnetic integrals. Duffy triangles integrate at the bounding sphere
without softened kernels or displaced observations. Norm roundoff at
rotated sphere points is distinguished from genuinely outside points.
These tests do not validate singular volume FACs or a new loaded history.
The graded endpoint rule is also checked for the full source measure and
its first moments in each transverse coordinate. Its thin source strips
use physical-distance-scaled triangles and graded longitude panels, not
point offsets or softened kernels.

The grazing-potential tests in `test_igrf_tube_field.py` check an independent
axisymmetric electric-curl identity, including the zero-mean Green
inverse's mean term. They distinguish the continuous FAC cusp from a
separating sheet's jump, verify that the potential adds no volume current,
and demonstrate moderate-order source quadrature. In
`test_igrf_source_solve.py`, arbitrary state/rate vectors verify that the
free-potential work rows are the two boundaries' weak normal-Faraday
equations. None of these identities replaces off-grid, same-trajectory
acceptance checks.

The composite dipole evolution test also changes the current particular
inverse by represented potential fields and re-solves: physical states,
boundary fields, currents and full energy must remain unchanged.

`test_igrf_tube_field.py` checks continuous singular volume FACs in actual
field-line charts. The curve-integral tests also separate transverse
quadrature from along-curve segment refinement. They compare against
independent dipole Ampere primitives, keep the two cap legs independent,
and differentiate the reconstructed field to recover the volume current.
Analytic integration on chords is a quadrature of traced field lines, not
a wire model, a current cap, or a change to the gap boundary conditions.

The original three-dimensional quadrature controls in that file use
field-line coordinates. Volume curves, tangents and spherical endpoints
share one geometry. Independent dipole Ampere primitives test the uncapped
grazing profiles at both boundaries and inside; differentiated magnetic
fields test nonuniform currents and divergence, including actual IGRF.
Tensor-product reuse must reproduce paired-point evaluation, and the
quadrature must retain the complete source measure. These CPU reference
tests introduce no radial conducting field lines or kernel softening.
The seven-coordinate energy benchmark includes two singular FAC modes;
finite-area Ampere must include both the volume cusp and the delta sheet.
Refinement errors and the re-solved states/rates are retained as JUnit
properties. These checks do not accept a new general IGRF trajectory.

`test_igrf_source_solve.py` checks the continuous-source loaded assembly:
geometric area/volume Jacobians, shared tube/sheet geometry, the explicit
net-current constraint, both potential traces, lower potential continuation,
the signs and units of both boundary laws, full cross energy and passivity.
Known potential traces must not be re-projected. Independent analytic vector
potentials test the off-grid Faraday diagnostic; an analytic dipole field
tests finite-area circulation including volume and sheet current.
Inverse-Laplacian kernels compute the curl-free lower sheet current directly
from FAC continuity, without a magnetic normal-trace projection in that load.
Degree-1 and composite dipole solutions check the kernel independently.
Checked field tables can be reused across trajectories, and mismatched checkpoints
fail explicitly. These CPU audit tests do not claim acceptance of the
boundary-loaded IGRF candidate, which still fails off-grid Faraday.

`test_igrf_boundary_work.py` checks the separate work/space diagnostics.
Independent full-sphere Gauss--Legendre integration verifies weak curl
signs, Schmidt normalization, radius factors and the zero curl of a
gradient. A manufactured lower closure inverts the Pedersen/Hall law by
hand and recovers the potential without regularization. The controlled
IGRF work refinements re-solve the full saved state; conditional potential
refinements hold FAC fixed and must not be presented as new gap histories.
It also verifies that bounded cap-potential combinations have exactly zero
grazing residue and add no volume-current or sheet-jump coordinates. An
independent uniform-field identity checks the refined Green energy,
including the lower ball; current cross terms must be retained unchanged.
These are explicit CPU audit calculations, not new production backends.
The upper controls add a manufactured impedance closure, regular-solid-
harmonic energy and exact cross-degree orthogonality. A nonpotential
magnetic test field independently checks current--potential energy cross
terms. The upper grazing kernel is checked against a convergent harmonic
series, its scalar gradient, zero curl/divergence, and an analytic ring
cusp. A local half-plane Biot--Savart calculation verifies the particular
field's half jump: the transmission potential must add only the missing
half. These component identities do not certify the full loaded model.

The normal suite runs on NumPy and, when installed, JAX using the bundled input
snapshot. Native Lompe, PyAMPS, and HWM validation is deliberately focused:

```bash
pytest -q
pytest -q --backend numpy --data-source fallback
pytest -q -m native_input_validation --backend numpy --backend jax --data-source native
```

The normal suite also exercises every supported least-squares algorithm on the
same small electrodynamic reconstruction problem. This gives each algorithm a
direct physical correctness check without rerunning the entire suite five times.
The deterministic baseline for unrelated tests remains `normal_pinv`.
For a broader diagnostic run with one alternative solver, use for example
`pytest -q --least-squares-solver lsmr`.

Keep numerical regression scenarios in separate files when that makes their
physical configuration easier to read. Share helpers only when they represent
a substantial reused setup, such as constructing a complete synthetic MAGE
forcing file.

`example_scenario.py` states the event time and every physical input passed to
Hardy, AMPS, and HWM by the shared regression case. Those values belong to the
tests; PynaMIT's empirical-input workflow requires callers to provide them.
