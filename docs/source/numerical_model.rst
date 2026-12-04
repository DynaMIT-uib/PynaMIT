Physics and numerics
====================

This page records the mathematical contracts behind the ownership described
in :doc:`architecture`. See :doc:`sphere_operators` for spherical conventions
and :doc:`input_workflows` for provider and projection boundaries.

One shared fit policy
---------------------

``least_squares_solver`` and ``least_squares_tolerance`` configure sampled
input projections, wind-to-``Q_eff`` coefficient fits, and the instantaneous
toroidal-potential response. They are saved with prepared inputs and inherited
by ``Simulation.from_inputs`` and ``run_from_inputs`` unless explicitly
overridden. Input setters take physical data, weights, and regularization,
not separate solver/tolerance menus::

    preparation = InputPreparation(
        horizontal_basis_kind="CS",
        least_squares_solver="lsmr",
        least_squares_tolerance=1e-10,
    )
    # preparation.set_conductance(...), preparation.set_boundary_jr(...)
    simulation = Simulation.from_inputs(preparation)

Defaults remain SH ``normal_pinv``, CS ``lsmr``, and tolerance ``1e-15``.
``KOMPE_LEAST_SQUARES_SOLVER`` supplies the default algorithm when set.
There is no tolerance-driven or problem-inspection algorithm switching.
The common tolerance has the selected algorithm's conventional meaning:

* ``svd`` discards singular values below a relative cutoff.
* ``normal_pinv`` applies that cutoff to normal-matrix eigenvalues (squared
  singular values). This preserves its historical behavior; the same number
  does not imply the same spectral filtering as SVD.
* ``lsmr`` uses residual and normal-residual convergence tolerances.
* ``cgls`` uses relative convergence of the normal equations.
* ``normal_solve`` uses reusable direct factors, with no spectral truncation.
  It requires a nonsingular normal matrix after removing known gauges;
  tolerance does not affect it. Unregularized native CS analysis reuses its
  sparse constrained LU inverse, and full-rank SH analysis can reuse Cholesky.

Weights, regularization, and gauges define the mathematical problem and do
not select its algorithm. Helmholtz fit gauges fix constant potentials without
changing the field objective or the scale of its smoothness penalty. Fits
use independent zero-mean coordinates rather than adding gauge penalties.
A coefficient subset is constrained only if it still represents a constant.
Wind-to-``Q_eff`` regularization remains the absolute coefficient penalty
``lambda * ||Q_eff||²``. It is expressed with a structured diagonal operator,
so it works identically with every algorithm and with right preconditioning.

Fixed geometric inverses, surface Poisson maps, small pointwise coordinate
solves, and the compact equilibrium pseudoinverse are not configurable input
fits. Their reusable factorizations remain explicit at their mathematical
boundaries. In particular, evolution does not replace a fixed geometric map
with adaptive iterative analysis when the fit solver changes.

Numerical operators and value identity
----------------------------------------

``LinearMap`` is the common operator abstraction for dense, sparse,
matrix-free, and structured-einsum calculations. Least-squares problems and
physical compositions should retain ``LinearMap`` objects until an explicit
representation is genuinely required. ``to_matrix()`` returns a flat 2-D
matrix, while ``to_array()`` retains the shaped domain and codomain axes. The
tensor helper module contains only
contractions and pseudoinverses that still operate on multidimensional arrays;
do not add parallel wrappers for operations already expressed by
``LinearMap``.
``operator(values)`` applies the map's declared input/output shapes and retains
trailing batch axes. Physics code need not flatten fields or repeat the map's
output shape. ``@``, ``matvec``, and ``matmat`` retain flat linear-algebra semantics.
Creating an explicit map is also an execution decision. The response layer
prepares compact maps once, when their cached operator is first constructed;
large CS surface maps remain structured. Inspection and evolution use that same
operator, without a second set of runtime aliases or caches. Plotting and export
code should otherwise retain structured maps until explicit values are needed.
When a rectangular map must become explicit, materialization probes the
smaller side: input columns for tall maps and adjoint output rows for wide
maps. This is important for rectangular surface-to-poloidal and
boundary-current-to-gap-field maps, whose compact physical output should
determine temporary memory use.

Sparse equality-constrained least-squares factorization is a solver-layer
primitive rather than a cubed-sphere implementation detail. Native CS
Helmholtz inverse maps supply their sparse synthesis matrix and two constant
constraint rows to that primitive, then retain the resulting analysis as a
``LinearMap`` for both NumPy and JAX arrays. This avoids a dense
``(2 Ncs_surface)^2`` pseudoinverse while preserving the same weighted field
fit and fixing both potential gauges exactly. Request these fixed maps through
``SphericalTransform.helmholtz_analysis_operator``. ``analyze_helmholtz`` also
reuses this factorization when ``normal_solve`` is selected: this is the same
direct normal-equation solve, not an algorithm substitution. Iterative and
pseudoinverse selections retain their convergence and cutoff semantics.
Mean-free SH Helmholtz inverse maps use the corresponding dense full-rank
factorization. Their coefficient spaces omit both constant gauges, so a
cached normal-system factor replaces the tall SVD while retaining a
structured adjoint. Spaces retaining a mean mode, undersampled grids, and
otherwise rank-deficient transforms keep the pseudoinverse fallback.

``SphericalGrid`` is an immutable coordinate value. Its coordinate signature defines
grid-value compatibility and remapping identity. Its separate analysis
signature also includes optional area weights: equal coordinates can share
synthesis matrices while requiring different weighted least-squares analyses.
Transform caches must choose deliberately between those two identities.
Likewise, basis coefficient compatibility is distinct from its evaluation
signature. A requested SH Legendre algorithm is preserved by ``with_basis``
even when the coefficients themselves are interchangeable.
Mean-freedom is owned by coefficient spaces, not by post-step cleanup. The
geometry's ``conductance_basis`` retains the mean/monopole term in SH mode,
while ``poloidal_basis`` omits it for radial magnetic fields.
The evolving ``induced_Br`` at ``RI`` and prescribed ``boundary_Br`` at ``RM``
therefore live directly in the mean-free poloidal SH space.

Model-grid sampling is independent of those coefficient spaces. For example::

    from kompe import SHBasis, gauss_legendre_grid
    from pynamit import Simulation, SimulationGeometry

    geometry = SimulationGeometry.from_bases(
        SHBasis(8, 8, mean_free=False),
        model_grid=gauss_legendre_grid(17),
        area_weighted_least_squares=True,
    )
    simulation = Simulation.from_geometry(geometry)

The cubed-sphere sampling default is unchanged. Gauss-Legendre quadrature
integrates band-limited harmonic inner products, but nonlinear resistance and
coupling products require oversampling and convergence checks. Sampling degree
is an explicit model choice, not an inferred solver optimization. An experimental
Kompe benchmark explores latitude contractions plus longitude FFTs behind the
existing ``LinearMap`` interface; it is not yet a production transform.

Use ``area_weighted_least_squares=True`` with a Gauss-Legendre model grid:
its supplied weights already integrate solid angle
``dOmega = d(cos(theta)) d(phi)``. Do not multiply them by another ``sin(theta)``.
Increasing the model-grid degree refines physical products and constraint
quadrature without adding coefficients. Increasing the SH degree changes the
represented fields; check these two refinements separately. No grid choice
makes a discontinuous latitude mask band-limited.

For dipole PFAC integration, use an odd GL sampling degree, as above:
it gives an even number of latitude rings and no points exactly at a field-line
apex. The two-footpoint choice at a dipole apex is ambiguous, and field-line
tracing explicitly rejects it. The interhemispheric constraints themselves
do not have this restriction. A future PFAC quadrature split across both
branches would remove this separate sampling limitation.

``boundary_jr``, ``Phi``, and ``W`` live in the selected horizontal surface
space. In CS mode the surface potentials use an explicit zero-area-mean gauge
constraint. Saved ``boundary_jr`` is kept in the exact range of the discrete
surface Laplacian instead of applying a second, slightly different
area-mean projection. Each stored representation supplies its own synthesis
operator on the model grid, so ``SimulationGeometry`` does not carry a
parallel full-scalar transform.

Coefficient values are ordinary backend arrays. Ownership is established where
values become persistent state: ``FieldTimeSeries`` owns inserted rows,
``Simulation.set_state`` owns the live field, and ``ElectrodynamicResponse``
owns its fixed conductance snapshot. Numerical evaluation does not repeatedly
wrap or copy these arrays. ``CoefficientSpace`` supplies layout and gauge
normalization, without a second value-container representation.

Basis and grid metadata follow the same rule. Coefficient-index names are
tuples, and coefficient indices, CS coordinates, metric tensors, and cell
areas are owned read-only arrays. A basis cache key and its persisted
coefficient identity therefore cannot diverge through mutation by a caller.

Spatial bases
-------------

Spherical harmonics and cubed-sphere support have different implementation
needs, but they should present the same public basis contract wherever
possible. ``GlobalCSBasis`` is Kompe's public cubed-sphere basis. Its private
implementation is split into:

* ``cs_coordinates`` for panel and coordinate transforms;
* ``global_mesh`` for mesh shape and indexing;
* ``global_remapping`` for scattered scalar and vector remapping;
* ``global_differencing`` and ``finite_differences`` for derivative
  stencils and sparse operators; and
* ``cs_vectors`` for vector-basis conversions.

Prefer adding focused CS behavior to one of these collaborators instead of
growing ``GlobalCSBasis`` again. ``GlobalCSProjection`` owns the public
continuous coordinate and vector transformations; ``GlobalCSMesh`` owns
sampled geometry; and ``GlobalCSBasis`` owns expansion, interpolation, and
closed-surface differential behavior. Keep the ``CS`` abbreviation in class
names that represent actual objects.

``kompe`` is a warranted standalone package because its bases, grids,
analysis/synthesis transforms, and solid-harmonic continuation form a coherent
numerical domain that can be used without a PynaMIT simulation.

``geomagnetism`` is the corresponding standalone physical domain. ``MainField``
owns background-field models, field-line and conjugate mapping, magnetic
coordinates, and apex basis vectors. ``MainField.evaluate(grid, radius)``
returns ``(Br, Btheta, Bphi)`` directly on the active array backend. Its
bounded cache reuses values for equal coordinate signatures, radii, and
backends. ``unit_vector``, ``apex_to_electric_field_array``, and
``apex_to_radial_scale`` expose the related local geometry without another
bound evaluation object. The electric array has shape ``(3, 2, N)``;
``apex_to_horizontal_array`` takes its theta/phi slice. Each contains one
pointwise component transform per sample; sampled fields use component or
value names instead.

The simulation frame is explicit and follows the main-field kind.
``kaiju_dipole``, ``igrf``, and ``radial`` use
``geocentric_geographic`` coordinates, so the SH and cubed-sphere positions
denote locations on Earth directly. The generic idealized ``dipole`` model
uses ``centered_dipole`` coordinates. For ``kaiju_dipole``,
``MainField`` alone owns the fixed GEO-to-MAG rotation: it evaluates the
analytic dipole, field-line mapping, conjugacy, magnetic latitude, and apex
basis vectors in MAG and returns coordinates and vector components in GEO.
The Kaiju/Geopack dipole coefficients and axis are frozen at
``main_field_epoch``. ``SM`` remains a timestamped external-source coordinate
system whose Sun-facing longitude origin is transformed at every source time;
it is never the coordinate space of the model coefficients. The background
field is not re-tilted every timestep.

Do not promote every focused module to a package. A standalone package is
warranted when the concept has a reusable public vocabulary and a dependency
boundary of its own. The PynaMIT boundary, ionospheric closure, and induction
equations are mutually coupled parts of one simulation model, so they remain
together under ``simulation.electrodynamics``.

Electrodynamic physics
----------------------

The ``electrodynamics`` modules follow the direction of the model equations
instead of mirroring individual coefficient names:

* ``electrodynamics.magnetic_boundary`` maps the physical
  ``induced_Br``, ``boundary_Br``, and ``boundary_jr`` quantities to the
  derived horizontal sheet current ``JS``. Solid harmonics own generic radial
  continuation; this module owns the particular potential jump and shielding
  relations used by PynaMIT, including radial shell integration of the gap
  field created by field-aligned current. That integral composes field-line
  mapping, current conversion, and solid-harmonic response in one function;
  ``SimulationGeometry`` owns reuse and cache identity of the resulting matrix.
  Poloidal potential is a private operator coordinate. Toroidal magnetic
  potential is eliminated in the algebraic-FAC model and retained as a
  dynamic state with an Alfvén load.
* ``electrodynamics.ionospheric_closure`` applies the height-integrated
  Ohm-law closure. It maps physical Pedersen/Hall conductance or resistance
  into the canonical log-conductance coordinates, reconstructs the resistance
  tensor, and maps neutral motion or sheet current through the magnetic
  geometry to ``E``. Results evaluation uses the same direct log-to-resistance
  conversion, preserving resistance values when intermediate conductance
  components would underflow. It owns both the direct grid law
  ``E = R JS - u x B`` and the coefficient-operator compositions used by
  ``ElectrodynamicResponse``. It also owns the Pedersen/Hall geometry tensors
  and collisional Joule-heating kernel. Pointwise vectors and tensors keep
  their component axes first, followed by grid or time axes; these kernels
  do not require callers to flatten sampled fields. Joule heating is the Pedersen
  dissipation ``etaP * J.T @ P @ J``; ``J dot E`` is electromagnetic work and
  is not generally the same quantity when neutral motion contributes to the
  closure. Its functions remain numerical kernels; iteration over input times
  and coefficient storage belong to ``_InputProjector``.
* ``electrodynamics.induction`` owns Faraday's law for physical
  ``induced_Br`` and its instantaneous equilibrium. Generic Euler, exponential,
  and adaptive integration belong to Kompe's linear-evolution primitive. It integrates in the private
  induced-poloidal-potential coordinate where that improves conditioning, then
  converts exactly at the module boundary. Motion of an SM forcing pattern
  appears through timestamped SM-to-GEO preparation, not through a rotating
  model basis.
  The SciPy path completes its forcing calculation on the selected array
  backend, then transfers the forcing and initial state at the solver
  boundary. Intermediate coordinate conversions do not round-trip through
  the CPU.

``SimulationGeometry`` supplies simulation-specific grids, magnetic-field factors,
transforms, radial field-line mapping, exact physical-to-private coordinate
maps, and interhemispheric constraint geometry to these equations. It is a
numerical object: persisted xarray values are unwrapped at construction, and
``SimulationResults`` alone wraps the numerical ``gap_Br_response`` for storage.
``ElectrodynamicResponse`` receives that geometry, owns the fixed conductance
at one simulation time, solves the toroidal-potential constraint behind
``boundary_jr``, and caches the composed operators whose values depend on the
current resistance distribution. It exposes named physical operators for
inspection; explicit arrays and matrices are obtained from those same maps.
Keeping those compositions with their
caches avoids split ownership between an operator facade and the response
object whose private state they mutate.

``driving_E`` contains horizontal Helmholtz coefficients for induction and
outputs. It can contain one neutral-wind representation, a ``boundary_Br``
response, or an ``induced_Br`` response. The toroidal-potential fit separately
uses each source's full pointwise electric field on the conjugate grids.
The horizontal projection is not sufficient to determine that fit.
``E_neutral_wind`` is the public name for an externally prepared equivalent
neutral-wind electric field. It does not claim that the stored field is the
total electric field. In the MAGE workflow it is derived from separate
Pedersen- and Hall-weighted winds; the model composes the other terms
while solving the closure.
This input stream stores horizontal Helmholtz coefficients under
``E_neutral_wind`` and radial scalar coefficients under ``E_neutral_wind_r``.
The radial scalar space includes its mean: radial E is not a potential gauge.

The poloidal and horizontal surface spaces coincide in the default SH mode.
They are intentionally distinct in CS mode. ``surface_to_poloidal_operator``
is the only bridge in Faraday's law: it projects the surface ``W`` potential
onto the configured poloidal harmonics.
``boundary_jr_to_gap_Br_operator`` has the corresponding rectangular shape.
Its input is radial current at ``RI+`` and its output is the unshielded
poloidal ``Br`` produced in the gap at ``RI``. That gap field and the inward
continuation of ``boundary_Br`` are both external-source radial fields, so the
same divergence-free ionospheric sheet-current response shields them. This
factorization prevents unobservable high-resolution CS modes from being
carried as part of ``induced_Br``.

Expensive optional geometry follows use rather than construction. The
``gap_Br_response`` is reused when persisted, but a new one is not built merely
to construct ``Simulation`` or project inputs. It is constructed and saved
when an equilibrium or dynamic path first requests model output. When PFAC
coupling is disabled (or the main field is radial), the optional contribution
is represented by absence rather than by constructing and multiplying a dense
zero matrix.

Surface-sized operators should remain structured in CS mode. In particular,
native Helmholtz analysis, wind and sheet-current closure compositions, and
ordinary runtime toroidal-potential responses must not materialize dense
surface maps.
The surface-to-poloidal bridge composes a factorized full-column-rank SH
analysis with the horizontal synthesis operator; native CS nodal synthesis
therefore stays an implicit identity rather than allocating a dense grid-sized
identity. The analogous poloidal-current fit used while constructing the gap
response also keeps a factorized normal system and an implicit adjoint instead
of forming an SVD pseudoinverse of its tall grid matrix.
The compact poloidal feedback matrix remains intentionally dense because its
matrix exponential and equilibrium pseudoinverse require an explicit
poloidal operator. The equilibrium response composes that compact
pseudoinverse with the structured surface-to-poloidal bridge; its full
cross-space matrix is materialized only when explicitly requested for
diagnostics. The generic dense ``normal_pinv`` solver remains the SH default
and is retained for reproducibility. CS toroidal-potential solves default to
matrix-free ``lsmr``; ``cgls`` and the ``jacobi`` preconditioner remain
explicit alternatives when their cost is justified for a particular system.

The toroidal-potential runtime follows the same rule. A single active
``boundary_jr`` and each source's full-E mismatch are assembled into one
physical least-squares right-hand side and solved directly. Full source
response maps remain available through ``source_to_W_operators`` for
diagnostics, but normal simulation steps do not construct them.
Interhemispheric induction solves only the source columns reachable from
``induced_Br``, rather than first constructing the response to every possible
horizontal-E coefficient.

Magnetic-boundary maps also retain structured ``LinearMap`` compositions.
This matters in CS mode, where the native gradient and Helmholtz synthesis
operators are sparse. Repeated E-response maps are cached densely for compact
poloidal inputs and when the horizontal and poloidal SH spaces coincide; large
CS surface-to-surface maps remain structured until an explicit matrix is
requested.

The persisted input artifact is named ``conductance``. Its canonical scalar
fields are
``log_conductance_magnitude = log(hypot(SigmaP, SigmaH) / 1 S)`` and
``log_hall_to_pedersen_ratio = log(SigmaH / SigmaP)``. The fixed one-siemens
reference makes the first logarithm dimensionless without changing numeric
values already expressed in siemens. Both components are required to be
strictly positive. Fitting these two unconstrained coordinates guarantees
positive reconstructed Pedersen and Hall conductance. It also treats the
reciprocal resistance naturally: conductance and resistance have opposite
log magnitudes and the same Hall/Pedersen ratio.

``set_conductance`` is the canonical physical input API.
``set_coefficients('conductance', values)`` accepts already-projected
log-coordinate arrays in a dictionary keyed by the two canonical field names.
``set_resistance`` remains a
sample-level convenience for physical resistance values. It maps the
reciprocal resistance magnitude and unchanged Hall/Pedersen ratio directly
onto the same canonical log coordinates, without constructing intermediate
conductance components. A response owns two fixed coefficient arrays in its
shared conductance space, without per-field wrappers. It synthesizes them once,
reconstructs the resistance tensor on the model grid, and caches the
closure-dependent operators. ``simulation.response_at_time(t)`` returns a
response without changing simulation time. Equal conductance snapshots reuse
the previous response; changed values construct a new one, leaving previously
returned responses intact. Comparison and fingerprinting use the selected CPU
coefficients before transfer to the numerical backend.

``_TimeEvolution`` selects winds and boundary forcing independently, retaining
backend coefficient arrays and their noninductive solution until the forcing
or conductance changes. Selecting an earlier time or replacing inputs drops
forcing that is no longer present. The wind-to-electric-field map depends only
on geometry and lives on ``SimulationGeometry``.

New conductance creates new resistance-dependent operators. The toroidal
fit, its prepared solver, and its boundary-current response are retained when
there is no interhemispheric electric-field constraint: their operators depend
only on magnetic geometry. With that constraint enabled they are rebuilt;
``reuse_preconditioner`` may retain the preconditioner as configured. New
couplings should place their cached quantities with the physical inputs that
determine them in ``response.py``.

The shared surface convention is
``F = -grad(phi) + rhat x grad(psi)``. Stored ``Phi`` and ``W`` are the
curl-free and divergence-free electric-potential coefficients normalized by
``RI``; they therefore have units of V/m, while visualization multiplies them
by ``RI`` to display volts. Stored magnetic variables are instead physical:
``induced_Br`` is the continuous induced radial field at ``RI``,
``boundary_jr`` is radial current density at ``RI+``, and ``boundary_Br`` is
the prescribed radial field at ``RM``. Private potential coordinates obey
``boundary_jr = RI / mu0 * surface_laplacian(toroidal_potential)``,
``induced_Br = -RI**2 * poloidal_laplacian(induced_poloidal_potential)``, and
``d(induced_poloidal_potential)/dt = W / RI``. Exact forward and inverse maps
keep these numerical coordinates out of the public schema without changing
the established sign, radius, or time-evolution convention.

The CS toroidal-potential system has one physically irrelevant constant gauge.
The toroidal ``LeastSquaresProblem`` declares the surface-mean row through
``constraints=``. Kompe enforces zero-area-mean potentials and returns full
coefficient fields, without adding an artificial residual or requiring
PynaMIT to reconstruct independent coordinates.
This is a constraint, not Tikhonov regularization:
``toroidal_potential_regularization_lambda`` remains an optional numerical
policy damping observable directions within that constrained space. Its
relative scale is determined by the physical residuals alone, not gauge rows.

``SimulationGeometry`` names describe the physical map rather than the symbols
used in one derivation. In particular, ``pedersen_geometry_tensor``,
``hall_geometry_tensor``, and ``wind_motional_E_tensor`` are pointwise maps,
while ``induced_poloidal_potential_faraday_rate_scale`` converts the
divergence-free electric potential to the private potential rate.
``boundary_jr_to_gap_Br_matrix`` denotes the specific PFAC-derived physical
map from upper-boundary current to unshielded gap radial field; its persisted
artifact is ``gap_Br_response``.

Interhemispheric constraints and the equator
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``interhemispheric_coupling_latitude`` bounds the region in which field lines
connect the hemispheres; it is not a magnetic boundary or a smoothing width.
``geometry.constraint_grids`` contains the uncoupled caps and paired northern
and southern footpoints. Gauss rules integrate each latitude band separately
in sine of magnetic latitude, with uniform longitude. Their sampling density
follows the model grid's point count. The cutoff remains sharp, but no
discontinuous mask is applied to the global grid. IGRF quadrature includes the
quasi-dipole area Jacobian, undoing the provider's WGS84 metric because the
model interprets its geodetic angles as spherical angles. These weights
retain the accuracy of ApexPy's approximate base vectors; they are not an
exact geographic quadrature. Dipole rotations preserve area. All weights are
solid angles (the common radius-squared factor cancels from the fit).

At each conjugate pair the physical forward relations are

.. math::

   j_{r,N} = e_{3r,N} J_{e3},\qquad j_{r,S} = e_{3r,S} J_{e3},

   \mathbf E_N = D_N\mathbf E_{\rm apex},\qquad
   \mathbf E_S = D_S\mathbf E_{\rm apex},\qquad
   D = [\mathbf d_1,\mathbf d_2].

These are the apex mapping relations described in
`Laundal and Richmond (2017), equations 75–78
<https://link.springer.com/article/10.1007/s11214-016-0275-y>`_.
The shared apex quantity is eliminated *locally*, without adding simulation
unknowns. For either relation, stack the two area-weighted forward arrays in
``A`` and the sampled physical values in ``y``. The residual is
``(I - A A+) y``: the smallest area-weighted physical correction needed to
satisfy the mapping. Small batched SVDs form these fixed pointwise projectors
once. Only roundoff sets their rank cutoff; no latitude epsilon, taper, or
additional iterative solver is involved. The global operators remain
``LinearMap`` compositions, including for CS fields and batched right-hand sides.

Here E has all three ``(r, theta, phi)`` components, evaluated from
``R J - u x B`` before horizontal Helmholtz projection. The full forward
electric array retains rank two at the dip equator. Its horizontal slice
does not. MainField's IGRF adapter projects ApexPy's approximate coordinate
gradients perpendicular to the independently evaluated model B and rebuilds
their reciprocal vectors. This is the field-alignment construction in
`NCAR's Richmond apex implementation, subroutine basevec
<https://github.com/NCAR/apex_fortran/blob/master/apex.f90>`_. It does not
change B, introduce a cutoff, or make approximate apex coordinates exact.
The geographic/geodetic approximation remains an explicit model limitation.
Correct field alignment exposes narrower IGRF variations near the dip
equator than the raw approximate apex vectors. Resolving these may require
denser conjugate quadrature; the tests refine it independently of the
product grid rather than weakening the convergence target.

``radial_current_constraint_operator`` combines this paired radial-current
residual below the cutoff with the direct radial-current residual above it.
``interhemispheric_electric_field_residual_maps`` supplies the two maps
from full pointwise E to the paired residual. Both include their quadrature weights,
independently of the input-projection weighting flag. When coupling is off,
radial current is fitted directly on the model grid using the configured
``area_weighted_least_squares`` policy.

``prescribed_radial_current_operator`` puts the input current only in the
cap rows of the right-hand side. The paired-current right-hand side is
zero: continuity applies to the total solved current, not to its difference
from the prescribed input. In particular, projecting cap input into global
harmonics must not turn its low-latitude leakage into a coupling source.
If the entire surface is coupled there are no prescribed-current rows.
This makes the homogeneous current-continuity condition explicit. Applying
the same current operator to both solution and input, as in the compact
right-hand side of the 2025 paper's equation C29, gives this condition only
when the projected input itself has zero paired-current residual.

Writing ``L`` for the toroidal-potential-to-current map, ``C_j`` and ``C_E``
for the current and electric residual maps, ``B_j`` for the prescribed-current
map, and ``Q`` for the potential-to-full-pointwise-E map, the unregularized fit is

.. math::

   \min_T \|C_j L T - B_j j_r^{\rm input}\|^2
   + w_E^2\|C_E(QT + E_{\rm driving})\|^2.

The first term therefore contains cap misfit and homogeneous paired-current
misfit; the second constrains the total electric field, including every
driving contribution. The potential's constant gauge is fixed separately.

This is a *physical full-vector surface-field* error norm, replacing both
the former apex-component norm and the subsequent projected-horizontal-E
norm. Neither change is algebraically neutral preconditioning. No residual
divides by ``Br`` at the dip equator. A bounded radial current residual
still does not enforce ``jr = O(br)`` or bound the eliminated apex current.
The scalar current projector can change rank where both forward current
factors vanish; the full electric forward array need not lose rank there.

For bounded resistance, sheet current and a single neutral-wind field, the
pointwise resistance law has a finite three-dimensional perpendicular E.
Projection into the finite Helmholtz space need not preserve its
equatorial trace. That is why field-line matching now precedes projection,
and externally supplied electric-wind forcing must retain radial E instead
of recovering it by division by ``br``. Check physical-field
and spatial convergence separately from convergence of the linear solve.
These are soft least-squares constraints, not exact boundary conditions,
and they do not supply missing equatorial thin-sheet physics.

There is also no resolution-independent bound on the radial-current norm
from this residual, even for smooth fields with a regular equatorial trace.
For an aligned dipole without PFAC, let ``mu = sin(latitude)`` and
``T = C epsilon**(3/2) F(mu/epsilon)``, with ``F(x) = x exp(-x**2/2)``.
Normalize the low-latitude surface L2 norm of ``jr`` to a fixed nonzero
value. This smooth odd current is zero at the equator and matches between
hemispheres exactly. As ``epsilon`` shrinks, its cap residual vanishes and
its electric residual decreases as ``epsilon**2``. Using the full pointwise
three-dimensional E does not remove this weakly controlled family.
Consequently, a finite-resolution solve or an equatorial zero-trace condition
does not by itself establish current convergence. A declared current-norm
penalty would control these modes, but would change the objective; no such
penalty is inserted automatically. The existing potential-coefficient
regularization is not a resolution-independent radial-current bound.

Mapping the total inductive E also retains the additional gap-region
approximation in `Laundal et al. (2025), section 3.2.1
<https://angeo.copernicus.org/articles/43/803/2025/>`_: changes to the
field-line mapping due to induction are neglected. It does not follow from
``E_parallel = 0`` alone.

``interhemispheric_electric_field_weight`` still multiplies the E residual
before combining it with current residuals, so its units are S/m and its
square weights that term. Its numerical tradeoff should be reassessed for
the new norm. Saved settings record ``electrodynamic_constraint_norm``.
The current value is ``physical_vector_v1``. Older histories remain readable
but cannot resume with this changed objective. Old electric-wind inputs lack
radial E and must be re-prepared; other input representations can be reused.

Validate the physical fit separately from the linear solve. Hold the
represented inputs and basis fixed while refining product and conjugate
quadratures independently, then refine the basis against fixed physical
inputs. Compare currents, E and the retained Faraday rate on independent
evaluation grids, and vary the current/E weight. A small steady-state
``dBr/dt`` is not evidence that the current is spatially converged.
For a compatible manufactured solution, weight sensitivity should disappear
as approximation errors decrease; competing conditions need not become
weight-independent. Distinguish unresolved horizontal E from errors in its
retained projection: adequate quadrature can remove the latter without
adding smoothing or recovering the former. In CS, refine the quadrature
across interpolation cells as well as the number of coefficients.

Response and evolution
----------------------

``Simulation`` owns the live ``current_time`` and ``induced_Br`` and exposes
``evolve_to_time``. ``_TimeEvolution`` produces backend-native batches for
``iter_evolve_to_time``; the ordinary method consumes those batches into
results and disk storage. Faraday's law, physical tolerances and coordinate conversion
belong in ``electrodynamics.induction``. Kompe's
``prepare_linear_evolution(A, b, ...)`` owns reusable integration of
``x' = A x + b``, without PynaMIT-specific state or units.
Conductance-dependent operators belong in ``ElectrodynamicResponse``.

There are three separate clocks:

* Input timestamps mark changes in held forcing and conductance. Integrators
  stop exactly at these changes, even between requested outputs.
  Identical consecutive coefficient records are not changes and do not
  interrupt accepted solver steps.
* ``output_interval`` selects uniform output spacing in seconds, anchored at
  ``t0`` (default 0.1 s). Alternatively, ``output_times`` gives an increasing
  sequence of seconds after ``t0``. Explicit times do not add an initial row;
  ``output_times=[final_time]`` requests only the final state.
* Euler's ``dt`` is its fixed internal step (default 0.5 ms). SciPy chooses
  adaptive internal steps using ``rtol`` and ``atol``. Exponential evolution
  has no artificial internal timestep. Supplying ``dt`` to either of the
  latter integrator families is an error.

At a change timestamp the integrated magnetic state is continuous: the old
inputs govern the interval ending there, and the new inputs govern the next
interval. Algebraic output at that timestamp uses the new inputs. Input selection
matches equivalent floating-point clocks within four float64 rounding units,
not a fixed microsecond window. Distinct sub-microsecond requests remain distinct.
MAGE keeps its nominal TIEGCM clock for all projected input streams; the separate
GAMERA/ReMIX source offsets remain provenance and are not activation-time shifts.

The final time is always retained as a restart checkpoint. A checkpoint cannot
reconstruct missing earlier outputs; start from an earlier trajectory instead.
Euler uses its linear within-step interpolant at observation times, without
committing those observations as integration steps. Input changes and the final
time do end an accepted step, potentially fractionally. Thus output frequency
does not alter Euler's trajectory, but stopping and restarting at a fractional
step can differ from an uninterrupted run. Align restart times with Euler steps
when exact continuation equivalence matters.

SciPy runs one adaptive solver per constant-input interval and streams samples
from its dense interpolant. It does not restart at each sample or collect a full
trajectory before writing. The fixed rate matrix and completed forcing cross the
CPU boundary once per prepared response/forcing; the initial state crosses once
per interval. The integration tolerances are ``rtol=1e-3`` and
``atol=1e-12`` tesla by default, applied to physical induced-Br coefficients.
The diagonal conversion ``P[n,m] = Br[n,m] / (n*(n+1))`` converts the absolute
tolerance to the private solver coordinates, preserving the same error bounds.
This small tolerance vector also crosses the CPU boundary at preparation.
Integration tolerances are independent of the least-squares fit policy.

For constant inputs the induction equation is ``dP/dt = A P + b``.
Kompe's ``affine_exponential(A, b, duration)`` returns the propagator and
forcing increment. Dense propagation exponentiates an augmented matrix with
only one extra row and column. It requires neither an inverse nor an equilibrium
and retains growing forced null modes. Diagonal rates stay vectors, including
exactly zero rates. Dense exponentials materialize a matrix-free generator;
this is not an iterative exponential-action method. The prepared stepper caches
four recent duration maps for its fixed response and forcing. For uniform
outputs it reuses the requested interval as the key when timestamp subtraction
differs only by roundoff; input-boundary durations remain distinct.

``equilibrium_induced_Br`` remains a minimum-norm diagnostic and initialization
option. A singular or truncated fit can leave a residual; inspect
``induced_Br_time_derivative`` to assess the remaining evolution. No integrator
requires this estimate to be an exact equilibrium.

Kompe returns bounded blocks with shape ``state_shape + (n_samples,)``.
PynaMIT converts these blocks to physical magnetic coefficients and evaluates
output fields in batches. Euler and exponential array kernels execute sample
blocks inside JAX; SciPy keeps one adaptive solver and transfers a block of
samples at a time. Matrix-free Euler remains matrix-free.

Output fields remain backend arrays until ``samples_per_write`` triggers an
xarray update and optional disk persistence. Completed blocks become visible
without waiting for the complete trajectory; the final checkpoint is always
retained. Interruption flushes completed samples to memory and propagates the
exception. Batch boundaries do not restart internal stepping or move input
changes, and do not change which physical samples are retained.
Output cadence and write batching may change on continuation without changing
the trajectory identity. New regular sampling applies from the active checkpoint;
it does not fabricate missing historical output. Explicit requests for missing
earlier samples are rejected.

``equilibrium_coefficients(time)`` calculates independent equilibria without
changing state or histories. Scalar or 1-D time queries retain their order;
multiple times sharing conductance use a batched forcing solve. Conductance
must exist at every requested time, while optional sources are zero before
onset. Held inputs are the default, matching dynamic evolution. Explicit
``interpolation=True`` calculates diagnostics under interpolated inputs; it
does not change the live trajectory's held-input policy.

``sample_equilibria(times)`` records these diagnostics in bounded batches.
Earlier times may be added independently of the dynamic trajectory. No
integrator or initial condition is involved. ``evolve_to_time`` always evolves
the dynamic state; ``sample_equilibrium=True`` also records equilibria at its
output times. The high-level prepared-input workflow and GUI can still select
dynamic, equilibrium-only, or combined output, dispatching to these operations.
An equilibrium-only saved run has no dynamic state to resume.
The prepared-input workflow manifest is version 7 and
records output timing and integration tolerances. Older workflow manifests fail
the explicit version check; saved field data and the simulation-settings schema
are unchanged and remain accessible through ``Simulation.from_directory``
and ``SimulationResults.from_directory``.

To initialize an equilibrium explicitly, calculate its coefficients and pass
``induced_Br`` to ``set_state``. ``record_state()`` records the live dynamic
state without evolution; ``save=False`` suppresses the optional disk write.
Setting a state before later recorded dynamic output is rejected because
retaining both would create two trajectory branches in one history.

``ElectrodynamicResponse`` stores fixed conductance coefficients and the
algebraic response implied by that resistance. Winds, effective currents, and
magnetic-boundary forcing are explicit keyword arguments to
``solve_noninductive_response``. Its coefficient arrays may have trailing,
broadcast-compatible batch axes for independent cases with fixed conductance.
The evolving
``induced_Br`` is an explicit value owned by ``Simulation``. Equilibrium
estimates are separate diagnostic values, never aliases of the live field.
``_TimeEvolution`` passes those coefficient vectors into response methods.
The persisted artifact name
``dynamic`` identifies the time-dependent output stream; ``equilibrium``
identifies the instantaneous zero-Faraday-rate comparison.

Live state and restoration
~~~~~~~~~~~~~~~~~~~~~~~~~~

Opening a saved simulation restores its latest dynamic checkpoint once.
Subsequent evolution uses the live field, even if recorded rows are edited
or removed. ``set_state(Br, time=...)`` installs an owned backend array without
recording output. ``restore_state(results, time=...)`` restores an exact dynamic
checkpoint; it does not interpolate, infer missing history, or delete later
records. Use a new simulation for an earlier branch::

    branch = Simulation.from_inputs(simulation.inputs)
    branch.restore_state(simulation.results, time=checkpoint_time)
    branch.evolve_to_time(final_time)

Restoration checks coefficient layout, radius, coordinate frame (including
dipole epoch), and time origin. ``Simulation.output_coefficients()`` evaluates
the live field and held inputs independently of recorded results. Saving
persists recorded histories; call ``record_state()``
first to record a newly installed or edited state. This distinction also lets
researchers save deliberately edited result datasets without changing the run.

If evolution is interrupted between requested samples, live time and Br retain
the last completed integration endpoint. Continuation uses that state, not the
older recorded sample. Reopening from disk still starts at the last persisted
dynamic checkpoint.

Input intervals
~~~~~~~~~~~~~~~

``FieldTimeSeries.iter_intervals`` reads adjacent input rows once and supplies
``(left, right, entries)`` with held coefficients. Identical records retain
their entry identity and do not restart an integrator. Independent stream
clocks merge with the same float64-roundoff policy as scalar time lookup.
The final zero-length interval carries inputs exactly at the endpoint:
magnetic state is continuous, while electric field and currents use the new
inputs. No extra lookup or coefficient comparison is needed in evolution.

Each new iteration reads current datasets, including direct edits and removed
streams. Only unchanged selected entries are reused across continuation calls;
there is no persistent input schedule or second history cache.

Local Alfvén characteristics
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``electrodynamics.alfven.alfven_characteristic_operators`` prepares two
pointwise ``LinearMap`` objects for stationary, locally uniform,
field-aligned shear waves. It is a reusable boundary calculation, **not an
inductive FAC evolution mode**. The caller chooses the reference magnetic
field and supplies perturbations relative to that reference plasma.

For reference field :math:`\mathbf B_0`, density :math:`\rho`, and outward
unit normal :math:`\mathbf n`, define

.. math::

   P_\perp &= I-\widehat{\mathbf B}_0\widehat{\mathbf B}_0^T,\\
   \rho_{\mathrm{eff}} &= \rho + \frac{|\mathbf B_0|^2}{\mu_0 c_a^2},\\
   a &= \sqrt{\mu_0\rho_{\mathrm{eff}}},\qquad
   s=\operatorname{sign}(\mathbf B_0\cdot\mathbf n),\\
   \mathbf w_{\mathrm{in}} &= P_\perp\delta\mathbf v
                           +sP_\perp\delta\mathbf b/a,\\
   \mathbf w_{\mathrm{out}} &= P_\perp\delta\mathbf v
                            -sP_\perp\delta\mathbf b/a.

``boris_speed=None`` omits the additional transverse inertia; supplying
:math:`c_a` in m/s applies Boris correction. Actual separated wave velocities
are :math:`\mathbf w_{\mathrm{in/out}}/2`. For either magnetic polarity the
outward quadratic wave-energy flux is

.. math::

   S_n=-\frac{\mathbf B_0\cdot\mathbf n}{\mu_0}
         \delta\mathbf v_\perp\cdot\delta\mathbf b_\perp
       =\frac{|\mathbf B_0\cdot\mathbf n|a}{4\mu_0}
         \left(|\mathbf w_{\mathrm{out}}|^2-|\mathbf w_{\mathrm{in}}|^2\right).

Reference vectors and normals have shape ``(3, N)``; each map takes stacked
``(delta_v, delta_b)`` arrays shaped ``(2, 3, N)`` and returns ``(3, N)``.
Trailing independent batch axes are supported. The fixed pointwise arrays
are constructed once, without a global dense matrix, and apply through the
configured NumPy/JAX backend.

The normal selects field-aligned crossing direction; these maps are not the
general compressible MHD characteristics normal to an oblique boundary.
Exactly tangent fields are rejected rather than shifted. Mean-flow and
corotation effects are not removed automatically; in particular a Galilean
shift of the stationary Boris formula is not an established general closure.
Turning these maps into the model's full inductive boundary requires global
magnetic reconstruction and ribbon-flux evolution, with compatible normal-B
boundary data. Prescribing measured FAC, potential, total B and velocity
simultaneously would not supply that missing closure.

One-way reference and outgoing response
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``alfven_boundary_operators`` returns the same channels in electric-field
units, taking ``(E, b)`` instead of ``(v, b)``:

.. math::

   C_{\mathrm{in}}(E,b)
     &=P_\perp E+s v_A\widehat{\mathbf B}_0\times b,\\
   C_{\mathrm{out}}(E,b)
     &=P_\perp E-s v_A\widehat{\mathbf B}_0\times b.

Within this field-aligned shear-wave approximation, for a prescribed
reference such as MAGE, hold
:math:`C_{\mathrm{in}}(E,b)=C_{\mathrm{in}}(E_M,b_M)` fixed. The correction
then satisfies :math:`C_{\mathrm{in}}(\delta E,\delta b)=0`: it can radiate
outward without changing the MAGE trajectory. This is **not** zero total
incoming forcing. The reference's existing outgoing wave is not counted
as an additional incoming wave.
This is not a complete outgoing condition for arbitrary oblique magnetic
traces: the fast sector and the normal magnetic response need a compatible
boundary law. The exact uniform half-space benchmark, the chosen full
local impedance, and the restricted scalar load are distinguished in
:ref:`gap-boundary-contract`.

For radial fields this becomes
:math:`\delta E_t+v_A\mathbf n\times\delta b_t=0`, with positive outgoing
power :math:`|\delta E_t|^2/(\mu_0v_A)`. The impedance is
:math:`Z_A=\mu_0v_A` in ohms. These powers describe the quadratic correction
energy; total-field power also includes cross terms with the reference.
For oblique fields keep the field-aligned operator, not the radial formula.

The reference inside the modeled domain matters as well. If
:math:`\dot x=A x+f` and :math:`x=x_M+\delta x`, then

.. math::

   \delta\dot x=A\delta x+\underbrace{A x_M+f-\dot x_M}_{\text{reference residual}}.

Dropping this residual is valid only when the reference satisfies the same
reduced equations. At the ionosphere the corresponding electric forcing is
:math:`\mathcal R_{\mathrm{new}}K_M+E_{u,\mathrm{new}}-E_{I,M}`.
This accounts for a changed conductance or wind without adding a second
complete ionospheric response. Alternatively, evolve the total reduced
solution with prescribed incoming data and explicitly replace, rather than
add to, the reference ionosphere.

Radial FAC induction model
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``radial_alfven_evolution_operators(response, alfven_speed)`` compiles the
coupled magnetic equations into three ordinary ``LinearMap`` objects. It
uses the existing uneliminated sheet-current and Ohm's-law operators; it
does not solve the old algebraic FAC constraint during integration. With
:math:`a=R_I`, :math:`d=R_M-R_I`, and :math:`T` the toroidal magnetic
potential in tesla,

.. math::

   \dot q&=-a\Delta_S W_I,\\
   d\dot T&=\chi/a-\Phi_I-v_A T,\\
   j_r(R_I)&=\frac{a}{\mu_0}\Delta_S T.

Here :math:`\Phi_I,W_I` are PynaMIT's electric-potential coefficients in
V/m, while :math:`\chi=R_M\Phi_M+a v_A T` is an incoming **voltage** in
volts. The state concatenates :math:`q` and :math:`T`, both in tesla. For
fixed forcing, the existing Kompe integrator is sufficient:

.. code-block:: python

   from kompe.math import get_array_module, prepare_linear_evolution
   from pynamit.simulation.electrodynamics.induction import (
       radial_alfven_evolution_operators,
   )

   A, electric_rate, incoming_rate = radial_alfven_evolution_operators(
       response, alfven_speed=1e6,
   )
   forcing = electric_rate(E_forcing) + incoming_rate(incoming_voltage)
   advance = prepare_linear_evolution(A, forcing, method="exponential")
   xp = get_array_module()
   state = xp.concatenate((initial_Br, initial_T))
   samples = next(advance(state, [0.0, 1.0, 2.0]))

This model requires radial geometry, a horizontal basis without a
constant mode, and spatially uniform speed. Angularly varying speed cannot
be substituted by multiplying :math:`T`: the physical load multiplies
:math:`\nabla_\Omega T`, not :math:`T` inside the gradient. The load applies
only to the FAC/shear sector. The poloidal magnetic boundary is a separate
choice: decaying continuation or fixed outer normal field with image
shielding. Varying prescribed outer normal field requires its own Faraday
forcing and is not handled by this model.

For one harmonic, let :math:`N=\ell(\ell+1)` and
:math:`C=(2\ell+1)/N` for decaying continuation. With zero outer normal
field, replace it by :math:`C/(1-(a/R_M)^{2\ell+1})`. For a unit-normalized
harmonic the retained magnetic energy obeys

.. math::

   U&=\frac{a^3 C q^2+a^2dN T^2}{2\mu_0},\\
   \dot U&=-\frac{a^2N\eta_P}{\mu_0^2}(C^2q^2+T^2)
            -\frac{a^2Nv_A}{\mu_0}T^2+\frac{aN}{\mu_0}\chi T.

Hall terms cancel. The remaining terms are sheet dissipation, outgoing
shear-wave power, and incoming work. Tests check this identity, the analytic
modal rates, both field polarities, reference subtraction, forcing-event
timing, and continuation with both magnetic state components. Numerical
agreement does not remove the slow-gap approximation: fast relaxation
transients need a propagation-timescale check.

``Simulation(alfven_speed=...)`` evolves this radial system, with both
magnetic states carried through input events, output and restart. See
:doc:`boundary_response` for a complete example. **It does not enable
dynamic FAC in the dipole/MAGE scripts.** Curved geometry still needs compatible gap reconstruction
and ribbon-flux operators. In particular, a local outgoing load does not
automatically make the cap/closed-line junction regular at a grazing field
line. That issue must be resolved explicitly, not by tapering the current,
shifting the boundary, or applying hidden smoothing.

One-way coupling to MAGE is distinct from this local absorbing approximation.
A prescribed linear exterior response can transmit a correction between
conjugate upper-boundary ports without updating MAGE. Such an upper load
generally has spatial coupling and memory. For closed lines whose exterior
segment shrinks to zero at the grazing junction, conjugate transmission,
not independent absorption at the two ports, is the consistent limit.
Neither that general response operator nor its curved-gap integration is
implemented by the radial model above.

Radial-shell reconstruction and dipole ribbon flux
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The spatial construction now has an explicit operator path from ionospheric
radial current to magnetic flux through a dipole field-line ribbon. It is
separate from time integration. No additional ribbon state or class is used.

``gap_field.gap_current_projection_operators`` projects an explicit current
evaluation map onto SH coordinates on concentric shells. This can be the
existing continuation :math:`\mathbf j=\mathbf B_0 j_r(R_I)/B_{0r}(R_I)`,
or the local connected-segment representation :math:`\mathbf j=\alpha\mathbf B_0`.
Radial current is sampled at cell edges;
the divergence-free horizontal current is sampled at cell midpoints. The
same physical current-continuation operator is used by the existing PFAC
calculation. The new field reconstruction uses these two radial
representations:

* ``gap_shell_current_field_operator`` integrates a constant horizontal
  divergence-free current coefficient inside each radial cell. Regular
  and irregular magnetic Green functions are integrated analytically,
  splitting the cell at the evaluation radius. This includes sources both
  inside and outside that radius, with no artificial thin-sheet field jumps
  at the cell midpoints. Potential images enforce zero normal field on both
  bounding spheres.
* ``gap_radial_current_field_operator`` interpolates :math:`r^2j_r` between
  radial edges and obtains the toroidal magnetic field from Ampere's law.
  Its associated curl-free horizontal current is determined by continuity,
  not fitted independently.
* ``gap_boundary_field_operator`` supplies the remaining potential magnetic
  field with prescribed :math:`B_r` at the inner and outer spheres. These
  are positive-radial components at both boundaries, not both outward-normal
  components of the gap domain.

The new cell integration does not silently replace the old midpoint PFAC
quadrature. Their relation is checked under radial refinement. In particular,
the old PFAC output is an effective incident field used to calculate the
ionospheric shielding current, not the total field at the inner boundary:
the shielded current contribution has zero :math:`B_r` there.

For the axis-aligned signed dipole

.. math::

   \mathbf B_0=\frac{\mathcal M}{r^3}
       (2\cos\theta,\sin\theta,0),\qquad
   \psi=\frac{\mathcal M\sin^2\theta}{r},

``dipole_ribbon_quadrature`` uses the labels :math:`(\psi,\phi)` and
integrates in colatitude, including across the apex. Public coordinate
angles are in degrees, as in Kompe; derivatives with respect to longitude
are per radian. The oriented surface weights are

.. math::

   \mathbf x_\theta\times\mathbf x_\psi
       &=\frac{r^2}{\psi}\widehat{\boldsymbol\phi},\\
   \mathbf x_\theta\times\mathbf x_\phi
       &=r^2(\sin\theta\widehat{\mathbf r}
                    -2\cos\theta\widehat{\boldsymbol\theta}).

Their contraction with the full evolving magnetic field gives flux per
transverse label. The two outputs have different coordinate units; they
must not be treated as two identically scaled physical components in an
unweighted least-squares fit. Endpoint tangents are chart derivatives,
not unit vectors or boundary normals. For :math:`\mathbf E\cdot\mathbf B_0=0`,

.. math::

   e_i(\mathrm{end})-e_i(\mathrm{start})
     =-\frac{d}{dt}\int
       \mathbf b\cdot(\mathbf x_\theta\times\mathbf x_i)\,d\theta.

The following composition makes the physical sequence explicit. Here
``ribbon`` is a quadrature dictionary, ``solid`` supplies the poloidal SH
basis, and ``transform`` supplies the angular integration grid:

.. code-block:: python

   from kompe import SphericalGrid
   from pynamit.simulation.electrodynamics.gap_field import (
       gap_current_projection_operators,
       gap_shell_current_field_operator,
       gap_radial_current_field_operator,
       gap_boundary_field_operator,
   )
   from pynamit.simulation.electrodynamics.field_line_induction import (
       dipole_segment_current_operator, ribbon_flux_operator,
   )

   def current_at_radius(radius):
       return dipole_segment_current_operator(
           segments, radius, transform.grid.theta, transform.grid.phi,
       )

   radial_current, horizontal_current = gap_current_projection_operators(
       current_at_radius, transform, shell_edges=shell_edges,
   )
   grid = SphericalGrid(theta=ribbon["theta"], phi=ribbon["phi"])
   radii = ribbon["r"]
   B_from_current = (
       gap_shell_current_field_operator(solid, grid, radii, shell_edges) @ horizontal_current
       + gap_radial_current_field_operator(solid, grid, radii, shell_edges) @ radial_current
   )
   B_from_boundary = gap_boundary_field_operator(
       solid, grid, radii, inner_radius=shell_edges[0], outer_radius=shell_edges[-1],
   )
   flux = ribbon_flux_operator(ribbon["area_weights"])
   current_to_flux = flux @ B_from_current
   boundary_to_flux = flux @ B_from_boundary
   # Optionally materialize the compact final maps once for evolution.
   current_to_flux.to_matrix()
   boundary_to_flux.to_matrix()

Radial kernels share weights across the orders of each harmonic degree.
The field and quadrature operators retain batches and adjoints without
constructing a dense point-by-cell-by-harmonic matrix.

There remain important physical limits. On closed lines, conjugate input
currents must share :math:`\alpha=j_r/B_{0r}`; arbitrary independent northern
and southern coefficients do not define a continuous field-aligned current.
Angular projection and radial discretization introduce approximation errors
that require refinement checks. Fixed-geometry flux maps may be reused;
time-varying geometry would also introduce their time derivatives. The
analytic ribbon chart is dipolar, not a general IGRF field-line tracer.

This spatial path is not yet a general dynamic FAC mode. Local independent
current coordinates are implemented, but the compatible electric boundary,
grazing-line treatment and full dipole evolution still need verification.
Existing MAGE simulations continue to use their documented algebraic FAC
closure; the radial two-state workflow is not substituted for them.

Remaining outer-boundary closure
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

There are two distinct boundary requirements, even before choosing a
time integrator. The incoming FAC/shear response must be specified, and
the outer normal magnetic field must obey surface Faraday induction.
They cannot generally be prescribed independently in all components.
For example, a radial potential mode with fixed :math:`B_r(R_M)=0`
has nonzero tangential magnetic field at :math:`R_M`. Setting the full
incoming characteristic to zero would require
:math:`\mathbf E_t=-v_A\widehat{\mathbf r}\times\mathbf b_t`.
Its surface curl is generally nonzero, contradicting that fixed normal
field. The radial benchmark avoids this conflict by applying its load
only to the FAC/shear sector, not the full reconstructed magnetic field.

On an oblique surface there is another limitation. Write
:math:`\mathbf b=\mathbf b_\perp+b_\parallel\widehat{\mathbf B}_0`
and :math:`s=\operatorname{sign}(\mathbf B_0\cdot\mathbf n)`.
With :math:`\mathbf E\cdot\mathbf B_0=0`, the full homogeneous local
characteristic implies
:math:`\mathbf E=-s v_A\widehat{\mathbf B}_0\times\mathbf b`, whose
actual boundary Poynting flux is

.. math::

   \frac{(\mathbf E\times\mathbf b)\cdot\mathbf n}{\mu_0}
   =\frac{s v_A}{\mu_0}\left[
      |\mathbf b_\perp|^2\widehat{\mathbf B}_0\cdot\mathbf n
      -b_\parallel\mathbf b_\perp\cdot\mathbf n\right].

The first term is the positive outgoing shear-wave flux. The second has
no fixed sign. Thus the local shear maps are not a general passive load
for arbitrary magnetic reconstruction; its potential contribution need
not be transverse to the main field. Evolving the outer normal field
would remove the first overconstraint, but not supply the missing
longitudinal/compressional response in the second example.

The selected architecture is a reduced magnetic gap coupled to an explicit
linear boundary response, described in :doc:`boundary_response`. MAGE supplies
the reference trajectory and local plasma properties; no exterior fluid
solver is required. A boundary response may have memory and couple ports if
reflections or conjugate transmission are retained. Independent local
absorbers do not reproduce the zero-length conjugate-transmission limit.
The unused native-volume prototype has been removed. The oblique boundary
closure remains a mathematical implementation requirement, not a reason to
silently substitute either the radial formula or a full MHD solver.
