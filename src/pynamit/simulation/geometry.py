"""Run-invariant spatial and magnetic context for simulations."""

from __future__ import annotations

import json
from functools import cached_property, partial
from typing import Any

import numpy as np
from kompe import (
    GlobalCSBasis,
    GlobalCSMesh,
    ScalarBasis,
    SHBasis,
    SolidHarmonicOperators,
    SphericalGrid,
    SurfaceDifferentialBasis,
)
from kompe.basis_io import bases_from_dict, bases_to_dict
from kompe.constants import EARTH_RADIUS_M, MU0
from kompe.math import (
    LinearMap,
    array_fingerprint,
    as_linear_map,
    dense_full_rank_least_squares_map,
    diagonal_linear_map,
    get_array_module,
    get_backend,
    identity_linear_map,
    take_linear_map,
    vstack_linear_maps,
)
from kompe.spherical_transform import SphericalTransform, resolve_sqrt_weights
from numpy.typing import ArrayLike

from pynamit.geomagnetism import MainField
from pynamit.simulation.config import (
    SimulationConfig,
    normalize_horizontal_basis_kind,
    read_basis_definitions,
)
from pynamit.simulation.electrodynamics import (
    interhemispheric,
    ionospheric_closure,
    magnetic_boundary,
)

_BOUNDARY_JR_TO_GAP_BR_CACHE_VERSION = 1
_BASIS_NAMES = ("poloidal_basis", "horizontal_basis", "conductance_basis")
_GEOMETRY_SETTINGS = (
    "RI",
    "RM",
    "magnetic_boundary_shielding",
    "enable_pfac_coupling",
    "fac_integration_radii",
    "enable_interhemispheric_coupling",
    "interhemispheric_coupling_latitude",
    "area_weighted_least_squares",
    "main_field_kind",
    "main_field_epoch",
    "main_field_B0",
)


def build_main_field(config: SimulationConfig) -> MainField:
    """Build the background field selected by a simulation config."""
    return MainField(
        kind=config.main_field_kind,
        epoch=config.main_field_epoch,
        ionosphere_height_km=(config.RI - EARTH_RADIUS_M) * 1e-3,
        B0=config.main_field_B0,
    )


class SimulationGeometry:
    """Run-invariant spatial context for one ionospheric simulation.

    The geometry owns grids, transforms, background-field factors,
    boundary maps, and interhemispheric mappings. It contains no mutable
    forcing coefficients or persistence-shaped objects.

    Treat the shared numerical definitions as fixed. Use ``with_config``
    to change physical assumptions without mutating sibling experiments.
    Only spatial construction settings are retained. Time origin,
    integrator, and fitting policy belong to the consuming experiment.
    """

    def __init__(
        self,
        horizontal_basis: SurfaceDifferentialBasis,
        model_grid: SphericalGrid,
        main_field: MainField,
        config: SimulationConfig,
        *,
        solid_harmonics: SolidHarmonicOperators,
        conductance_basis: ScalarBasis,
        boundary_jr_to_gap_Br_matrix: ArrayLike | None = None,
        operator_cache=None,
    ) -> None:
        """Initialize the geometric context."""
        if not isinstance(model_grid, SphericalGrid) or not model_grid.size:
            raise ValueError("model_grid must be a nonempty SphericalGrid.")
        if not solid_harmonics.basis.coefficient_count:
            raise ValueError("The poloidal basis must contain at least one nonconstant harmonic.")
        self.horizontal_basis = horizontal_basis
        self.conductance_basis = conductance_basis
        self.solid_harmonics = solid_harmonics
        self.poloidal_basis = self.solid_harmonics.basis
        self.main_field = main_field
        self.operator_cache = operator_cache
        self._physical_settings = {name: getattr(config, name) for name in _GEOMETRY_SETTINGS}
        self.backend = get_backend()

        # Store the configuration values used by geometric construction.
        self.RI = config.RI
        self.RM = config.RM
        self.magnetic_boundary_shielding = config.magnetic_boundary_shielding
        self.enable_interhemispheric_coupling = config.enable_interhemispheric_coupling
        self.interhemispheric_coupling_latitude = config.interhemispheric_coupling_latitude
        self.enable_pfac_coupling = config.enable_pfac_coupling
        self.fac_integration_radii = config.fac_integration_radii
        self.area_weighted_least_squares = config.area_weighted_least_squares

        self.model_grid = model_grid
        self.horizontal_transform = SphericalTransform(
            horizontal_basis, self.model_grid, area_weighted=config.area_weighted_least_squares
        )
        self._init_boundary_jr_to_gap_Br_matrix(boundary_jr_to_gap_Br_matrix)

    @classmethod
    def from_config(
        cls,
        config,
        *,
        Nmax=20,
        Mmax=20,
        Ncs=30,
        horizontal_basis_kind="SH",
        conductance_basis=None,
        model_grid=None,
        operator_cache=None,
    ):
        """Construct an SH/CS setup from explicit resolutions.

        Resolution keywords construct objects; they are not retained in
        the experiment config. Ncs supplies the default model mesh and
        any requested CS coefficient basis. An explicit model_grid is
        independent of these coefficient spaces.
        """
        kind = normalize_horizontal_basis_kind(horizontal_basis_kind)
        conductance_kind = normalize_horizontal_basis_kind(
            kind if conductance_basis is None else conductance_basis
        )
        sh = SHBasis(Nmax, Mmax, mean_free=False, operator_cache=operator_cache)
        mesh = (
            GlobalCSMesh(Ncs) if model_grid is None or "CS" in (kind, conductance_kind) else None
        )
        cs = GlobalCSBasis(mesh=mesh) if "CS" in (kind, conductance_kind) else None
        return cls(
            cs if kind == "CS" else sh.with_mean_free(True),
            mesh.cell_centers if model_grid is None else model_grid,
            build_main_field(config),
            config,
            conductance_basis=cs if conductance_kind == "CS" else sh,
            solid_harmonics=SolidHarmonicOperators(sh.with_mean_free(True)),
            operator_cache=operator_cache,
        )

    @classmethod
    def from_settings(cls, settings, *, config=None, operator_cache=None):
        """Restore actual bases and model points from an archive."""
        config = SimulationConfig.from_settings(settings) if config is None else config
        definitions = read_basis_definitions(settings)
        if definitions is None:
            return cls.from_config(
                config,
                operator_cache=operator_cache,
                **{
                    name: settings.attrs[name]
                    for name in ("Nmax", "Mmax", "Ncs", "horizontal_basis_kind")
                },
                conductance_basis=settings.attrs["conductance_projection_basis"],
            )
        bases = bases_from_dict(definitions, operator_cache=operator_cache)
        if settings.attrs["simulation_schema_version"] == 5:
            grid = bases["cs_basis"].native_grid
            conductance = bases[
                "sh_basis"
                if settings.attrs["conductance_projection_basis"] == "SH"
                else "cs_basis"
            ]
        else:
            shape = tuple(json.loads(settings.attrs["model_grid_shape"]))
            grid = SphericalGrid(
                theta=settings["model_grid_theta"].values.reshape(shape),
                phi=settings["model_grid_phi"].values.reshape(shape),
                area_weights=settings["model_grid_area_weights"].values
                if "model_grid_area_weights" in settings
                else None,
            )
            conductance = bases["conductance_basis"]
        return cls(
            bases["horizontal_basis"],
            grid,
            build_main_field(config),
            config,
            conductance_basis=conductance,
            solid_harmonics=SolidHarmonicOperators(bases["poloidal_basis"]),
            operator_cache=operator_cache,
        )

    def basis_definitions(self):
        """Describe coefficient coordinates and shared bases."""
        return bases_to_dict({name: getattr(self, name) for name in _BASIS_NAMES})

    def validate_settings(self, settings):
        """Require the same archived bases, points, and weights."""
        stored = type(self).from_settings(settings)
        for name in _BASIS_NAMES:
            if not getattr(self, name).coefficients_are_compatible_with(getattr(stored, name)):
                raise ValueError(f"Saved coefficient bases do not match the supplied {name}.")
        if self.model_grid.analysis_signature != stored.model_grid.analysis_signature or (
            self.model_grid.shape != stored.model_grid.shape
        ):
            raise ValueError("Saved model grid does not match the supplied model_grid.")

    @classmethod
    def from_bases(
        cls, sh_basis, *, model_grid, horizontal_basis=None, conductance_basis=None, **settings
    ):
        """Reuse Kompe bases and derive their simulation settings.

        ``sh_basis`` supplies poloidal harmonics. Horizontal fields
        default to mean-free SH; conductance defaults to full SH or
        the horizontal CS basis. The model grid supplies evaluation
        points for physical coupling, independently of every basis.
        The horizontal basis must support a Laplacian within its own
        coefficient space, as required by the MIT equations.
        Supplied bases define both in-memory and saved mathematics.
        Supply time origin and solver choices when constructing
        InputPreparation or Simulation, not on the geometry.
        """
        if not isinstance(sh_basis, SurfaceDifferentialBasis) or not isinstance(
            sh_basis.root_basis, SHBasis
        ):
            raise TypeError("sh_basis must be an SH basis or its mean-free view.")
        poloidal_basis = sh_basis.with_mean_free(True)
        if horizontal_basis is None:
            horizontal_basis = poloidal_basis
        if not isinstance(horizontal_basis, SurfaceDifferentialBasis):
            raise TypeError("horizontal_basis must provide surface differential operators.")
        if conductance_basis is None:
            conductance_basis = (
                horizontal_basis
                if isinstance(horizontal_basis, GlobalCSBasis)
                else sh_basis.with_mean_free(False)
            )
        if not isinstance(conductance_basis, ScalarBasis):
            raise TypeError("conductance_basis must be a ScalarBasis.")
        nonspatial = settings.keys() - set(_GEOMETRY_SETTINGS)
        if nonspatial:
            raise ValueError(
                f"Unsupported geometry settings: {sorted(nonspatial)}. Resolution comes from "
                "the supplied bases; experiment controls belong on InputPreparation or Simulation."
            )
        config = SimulationConfig(**settings)
        operator_cache = sh_basis.root_basis.operator_cache
        return cls(
            horizontal_basis,
            model_grid,
            build_main_field(config),
            config,
            conductance_basis=conductance_basis,
            solid_harmonics=SolidHarmonicOperators(poloidal_basis),
            operator_cache=operator_cache,
        )

    def with_config(self, config):
        """Reuse bases and share only compatible physical caches."""
        same_field = all(
            np.array_equal(getattr(config, name), self._physical_settings[name])
            for name in ("RI", "main_field_kind", "main_field_epoch", "main_field_B0")
        )
        if self.backend == get_backend() and all(
            np.array_equal(getattr(config, name), self._physical_settings[name])
            for name in _GEOMETRY_SETTINGS
        ):
            return self
        geometry = type(self)(
            self.horizontal_basis,
            self.model_grid,
            self.main_field if same_field else build_main_field(config),
            config,
            conductance_basis=self.conductance_basis,
            solid_harmonics=self.solid_harmonics,
            operator_cache=self.operator_cache,
        )
        if (
            self.backend == geometry.backend
            and self.area_weighted_least_squares == geometry.area_weighted_least_squares
        ):
            geometry.horizontal_transform = self.horizontal_transform
        return geometry

    @property
    def physical_settings(self):
        """Return a snapshot of the fixed spatial settings."""
        return self._physical_settings.copy()

    def __repr__(self):
        """Summarize the simulation's fixed spatial context."""
        return (
            f"SimulationGeometry(horizontal_basis={self.horizontal_basis!r}, "
            f"poloidal_basis={self.poloidal_basis!r}, model_grid={self.model_grid!r}, "
            f"main_field={self.main_field.kind!r}, RI={self.RI:g}, RM={self.RM!r})"
        )

    @cached_property
    def u_coeffs_to_E_coeffs_operator(self):
        """Map wind to motional E independently of conductance."""
        return ionospheric_closure.wind_to_E_coeffs_operator(
            self.helmholtz_analysis_operator,
            self.wind_motional_E_tensor,
            self.horizontal_transform.helmholtz_synthesis_operator,
        )

    @cached_property
    def surface_laplacian_operator(self):
        """Surface Laplacian at the ionosphere."""
        return self.horizontal_basis.surface_laplacian_operator(self.RI)

    @cached_property
    def poloidal_laplacian_operator(self):
        """Laplacian in the radial magnetic-field coefficient space."""
        return self.poloidal_basis.surface_laplacian_operator(self.RI)

    @cached_property
    def helmholtz_curl_free_potential_operator(self):
        """Select the curl-free electric potential."""
        return self.horizontal_basis.helmholtz_curl_free_potential_operator()

    @cached_property
    def helmholtz_divergence_free_potential_operator(self):
        """Select the divergence-free electric potential."""
        return self.horizontal_basis.helmholtz_divergence_free_potential_operator()

    @cached_property
    def toroidal_potential_to_boundary_jr_operator(self):
        """Ampere-law radial current from toroidal potential."""
        return self.RI / MU0 * self.surface_laplacian_operator

    @cached_property
    def induced_poloidal_potential_to_Br_operator(self):
        """Radial magnetic field from private poloidal potential."""
        return -(self.RI**2) * self.poloidal_laplacian_operator

    @cached_property
    def induced_Br_to_poloidal_potential_operator(self):
        """Invert the radial-field degree factors."""
        poloidal_degree = self.poloidal_basis.n
        xp = get_array_module(poloidal_degree)
        poloidal_degree = xp.asarray(poloidal_degree)
        return diagonal_linear_map(1.0 / (poloidal_degree * (poloidal_degree + 1)))

    @property
    def induced_poloidal_potential_faraday_rate_scale(self):
        """Convert surface W to a poloidal-potential time derivative."""
        return 1.0 / self.RI

    @cached_property
    def poloidal_to_normalized_potential_jump_operator(self):
        """Jump in normalized magnetic potential across the sheet."""
        return diagonal_linear_map(
            self.solid_harmonics.poloidal_to_normalized_potential_jump_factors
        )

    def _init_boundary_jr_to_gap_Br_matrix(self, matrix: ArrayLike | None) -> None:
        """Validate and retain an optional boundary-jr to gap-Br map."""
        self._boundary_jr_to_gap_Br_matrix = None
        if matrix is None:
            return
        expected_shape = (
            self.poloidal_basis.coefficient_count,
            self.horizontal_basis.coefficient_count,
        )
        matrix = np.asarray(matrix)
        if matrix.shape != expected_shape:
            raise ValueError(
                f"boundary_jr_to_gap_Br_matrix must have shape {expected_shape}; got {matrix.shape}."
            )
        if not np.all(np.isfinite(matrix)):
            raise ValueError("boundary_jr_to_gap_Br_matrix must contain only finite values.")
        self._boundary_jr_to_gap_Br_matrix = matrix.copy()
        self._boundary_jr_to_gap_Br_matrix.flags.writeable = False

    @property
    def helmholtz_analysis_operator(self) -> LinearMap:
        """Map gridded vectors to Helmholtz coefficients."""
        return self.horizontal_transform.helmholtz_analysis_operator

    @cached_property
    def poloidal_transform(self):
        """Evaluate and analyze poloidal harmonics on the model grid."""
        return self.horizontal_transform.with_basis(self.poloidal_basis)

    @cached_property
    def radial_electric_field_basis(self):
        """Scalar coordinates for radial electric forcing and its mean.

        Use the full horizontal SH family or the horizontal nodal basis.
        Radial E is a physical field, not a mean-free potential gauge.
        """
        basis = self.horizontal_basis.root_basis
        return basis.with_mean_free(False) if isinstance(basis, SHBasis) else basis

    @cached_property
    def constraint_grids(self):
        """Uncoupled surface and paired low-latitude quadrature."""
        if self.enable_interhemispheric_coupling and self.main_field.kind != "radial":
            return interhemispheric.constraint_grids(
                self.main_field, self.interhemispheric_coupling_latitude, self.model_grid.size
            )
        return self.model_grid, None, None

    @cached_property
    def constraint_transforms(self):
        """Synthesis on the current and conjugate-field quadratures."""
        if self.constraint_grids[0] is self.model_grid:
            return self.horizontal_transform, None, None
        return tuple(
            None if grid is None else SphericalTransform(self.horizontal_basis, grid)
            for grid in self.constraint_grids
        )

    def model_grid_sqrt_weights(self, *, vector=False):
        """Return model-grid weights for area-weighted analysis."""
        return resolve_sqrt_weights(
            self.model_grid, area_weighted=self.area_weighted_least_squares, vector=vector
        )

    @cached_property
    def surface_to_poloidal_operator(self):
        """Project surface coefficients into poloidal SH space.

        The horizontal basis owns ionospheric surface operators.
        The poloidal basis owns ``induced_Br`` and its radial
        continuation. For the CS surface path this map removes surface
        content that cannot be represented by the configured poloidal
        harmonics; for the SH path it is the identity. The projection is
        composed with the horizontal synthesis operator so a native CS
        identity remains structured rather than becoming a dense matrix.
        """
        if self.poloidal_basis.coefficients_are_compatible_with(self.horizontal_basis):
            return identity_linear_map((self.horizontal_basis.coefficient_count,))
        poloidal_synthesis = self.poloidal_transform.scalar_synthesis_array
        grid_to_poloidal_operator = dense_full_rank_least_squares_map(
            poloidal_synthesis,
            sqrt_weights=self.model_grid_sqrt_weights(),
            input_shape=(self.model_grid.size,),
            output_shape=(self.poloidal_basis.coefficient_count,),
        )
        return grid_to_poloidal_operator @ self.horizontal_transform.scalar_synthesis_operator

    def induced_Br_to_gridded_JS_operator(
        self, transform: SphericalTransform | None = None
    ) -> LinearMap:
        """Map induced Br to sheet current on the requested grid."""
        return magnetic_boundary.induced_Br_to_gridded_JS_operator(
            self.solid_harmonics,
            self.poloidal_transform if transform is None else transform,
            radius=self.RI,
            boundary_radius=self.RM,
            boundary_shielding=self.magnetic_boundary_shielding,
        )

    @cached_property
    def boundary_jr_to_gap_Br_operator(self) -> LinearMap:
        """Map radial current to effective incident gap ``Br(RI)``."""
        return as_linear_map(
            self.boundary_jr_to_gap_Br_matrix,
            input_shape=(self.horizontal_basis.coefficient_count,),
            output_shape=(self.poloidal_basis.coefficient_count,),
        )

    @property
    def _active_boundary_jr_to_gap_Br_operator(self) -> LinearMap | None:
        """Return the gap response only when that coupling is active."""
        if self.main_field.kind == "radial" or not self.enable_pfac_coupling:
            return None
        return self.boundary_jr_to_gap_Br_operator

    @cached_property
    def boundary_jr_to_toroidal_potential_operator(self) -> LinearMap:
        """Return the gauge-fixed boundary-current inverse."""
        return MU0 / self.RI * self.horizontal_basis.mean_free_surface_poisson_operator(self.RI)

    def toroidal_potential_to_gridded_JS_operator(
        self, transform: SphericalTransform | None = None
    ) -> LinearMap:
        """Map toroidal potential to sheet current on this grid."""
        transform = (
            self.horizontal_transform
            if transform is None
            else transform.with_basis(self.horizontal_basis)
        )
        return magnetic_boundary.toroidal_potential_to_gridded_JS_operator(
            self.solid_harmonics,
            transform,
            toroidal_potential_to_boundary_jr=self.toroidal_potential_to_boundary_jr_operator,
            boundary_jr_to_gap_Br=self._active_boundary_jr_to_gap_Br_operator,
        )

    def boundary_jr_to_gridded_JS_operator(
        self, transform: SphericalTransform | None = None
    ) -> LinearMap:
        """Map boundary jr to sheet current on the transform's grid."""
        transform = (
            self.horizontal_transform
            if transform is None
            else transform.with_basis(self.horizontal_basis)
        )
        return magnetic_boundary.boundary_jr_to_gridded_JS_operator(
            self.solid_harmonics,
            transform,
            boundary_jr_to_toroidal_potential=self.boundary_jr_to_toroidal_potential_operator,
            boundary_jr_to_gap_Br=self._active_boundary_jr_to_gap_Br_operator,
        )

    @cached_property
    def radial_current_constraint_operator(self):
        """Fit physical jr above the cutoff and mapped jr below it.

        Coupled regions use surface quadrature. Outside coupling mode,
        the existing model-grid fitting weight policy applies. Both
        norms measure radial current, not the singular apex inverse.
        """
        surface, north, south = self.constraint_transforms
        maps = []
        if surface is not None:
            weights = resolve_sqrt_weights(
                surface.grid,
                area_weighted=(surface.grid is not self.model_grid)
                or self.area_weighted_least_squares,
            )
            current = surface.scalar_synthesis_operator
            if weights is not None:
                current = diagonal_linear_map(weights) @ current
            maps.append(current)
        if north is not None:
            # jr_N = e3_r_N J_e3, jr_S = e3_r_S J_e3.
            residual_north, residual_south = interhemispheric.footpoint_residual_maps(
                self.main_field.apex_to_radial_scale(north.grid, self.RI)[None, None, :],
                self.main_field.apex_to_radial_scale(south.grid, self.RI)[None, None, :],
                north.grid.area_weights,
                south.grid.area_weights,
            )
            maps.append(
                residual_north
                @ as_linear_map(north.scalar_synthesis_operator, output_shape=(1, north.grid.size))
                + residual_south
                @ as_linear_map(south.scalar_synthesis_operator, output_shape=(1, south.grid.size))
            )
        return vstack_linear_maps(maps)

    @cached_property
    def prescribed_radial_current_operator(self):
        """Map prescribed jr to cap data, with zero coupling RHS.

        Low-latitude current continuity constrains the total current,
        not its difference from the prescribed input. Global input
        projection may leak cap data into low latitudes; that leakage
        must not become an interhemispheric current source.
        """
        constraints = self.radial_current_constraint_operator
        surface, _, _ = self.constraint_transforms
        if surface is not None and surface.grid is self.model_grid:
            return constraints
        if surface is None:
            prescribed = vstack_linear_maps(
                [], input_shape=(self.horizontal_basis.coefficient_count,)
            )
        else:
            prescribed = (
                diagonal_linear_map(np.sqrt(surface.grid.area_weights))
                @ surface.scalar_synthesis_operator
            )
        # The adjoint selection embeds cap samples in the full residual,
        # filling paired-current rows with zeros without a dense pad.
        cap_rows = take_linear_map((constraints.shape[0],), np.arange(prescribed.shape[0]))
        return as_linear_map(
            cap_rows.adjoint() @ prescribed, output_shape=constraints.output_shape
        )

    @cached_property
    def interhemispheric_electric_field_residual_maps(self):
        """Paired full-vector E residuals, before field projection.

        E = (d1, d2) E_apex at both footpoints. Eliminate E_apex
        locally in the physical three-dimensional field norm. Each
        map accepts (r, theta, phi) samples on its own footpoint grid.
        """
        _, north, south = self.constraint_transforms
        if north is None:
            return None
        return interhemispheric.footpoint_residual_maps(
            self.main_field.apex_to_electric_field_array(north.grid, self.RI),
            self.main_field.apex_to_electric_field_array(south.grid, self.RI),
            north.grid.area_weights,
            south.grid.area_weights,
        )

    @cached_property
    def pedersen_geometry_tensor(self) -> Any:
        """Return the Pedersen part of the resistance tensor."""
        b_r, b_th, b_ph = self.main_field.unit_vector(self.model_grid, self.RI)
        return ionospheric_closure.pedersen_geometry_tensor(b_th, b_ph, b_r)

    @cached_property
    def hall_geometry_tensor(self) -> Any:
        """Return the Hall part of the resistance tensor."""
        unit_br = self.main_field.unit_vector(self.model_grid, self.RI)[0]
        return ionospheric_closure.hall_geometry_tensor(unit_br)

    @cached_property
    def wind_motional_E_tensor(self) -> Any:
        """Map neutral wind to motional electric field pointwise."""
        Br = self.main_field.evaluate(self.model_grid, self.RI)[0]
        return ionospheric_closure.wind_motional_E_tensor(Br)

    @property
    def boundary_jr_to_gap_Br_matrix(self) -> np.ndarray:
        """Return the incident field used for ionospheric shielding.

        Map radial current at RI to effective poloidal Br at RI.
        The field-aligned continuation includes the image needed
        to keep Br at RM fixed during the shielding response. The
        ionospheric sheet response itself is still to be applied.
        The magnetic_boundary_shielding flag independently controls
        reflection of the evolving lower magnetic field.
        """
        if self._boundary_jr_to_gap_Br_matrix is None:
            self._build_boundary_jr_to_gap_Br_matrix()
        return self._boundary_jr_to_gap_Br_matrix

    def _build_boundary_jr_to_gap_Br_matrix(self) -> None:
        """Construct the gap-Br map by radial integration."""
        if self.main_field.kind == "radial" or not self.enable_pfac_coupling:
            matrix = np.zeros(
                (self.poloidal_basis.coefficient_count, self.horizontal_basis.coefficient_count)
            )
        else:
            build_matrix = partial(
                magnetic_boundary.boundary_jr_to_gap_Br_matrix,
                self.main_field,
                self.horizontal_basis,
                self.poloidal_transform,
                self.solid_harmonics,
                ionosphere_radius=self.RI,
                integration_radii=self.fac_integration_radii,
                boundary_radius=self.RM,
            )
            matrix = (
                build_matrix()
                if self.operator_cache is None
                else self.operator_cache.get_or_create(
                    "gap_Br_response", self._boundary_jr_to_gap_Br_cache_identity(), build_matrix
                )
            )
        matrix.flags.writeable = False
        self._boundary_jr_to_gap_Br_matrix = matrix

    def _boundary_jr_to_gap_Br_cache_identity(self) -> dict:
        """Return the exact identity of the gap-Br response."""
        field_components = self.main_field.evaluate(self.model_grid, self.RI)
        return {
            "algorithm": "boundary_jr_to_gap_Br_radial_integration",
            "version": _BOUNDARY_JR_TO_GAP_BR_CACHE_VERSION,
            "input_quantity": "boundary_jr_at_RI",
            "output_quantity": "unshielded_gap_Br_at_RI",
            "horizontal_basis": self.horizontal_basis.signature,
            "poloidal_basis": self.poloidal_basis.signature,
            "model_grid_coordinates": self.model_grid.signature,
            "model_grid_area_weights": array_fingerprint(self.model_grid.area_weights),
            "main_field_kind": self.main_field.kind,
            "main_field_epoch": self.main_field.epoch,
            "main_field_on_model_grid": tuple(
                array_fingerprint(component) for component in field_components
            ),
            "ionosphere_radius": self.RI,
            "boundary_radius": self.RM,
            "integration_radii": array_fingerprint(self.fac_integration_radii),
            "area_weighted_least_squares": self.area_weighted_least_squares,
        }

    def boundary_Br_to_gridded_JS_operator(
        self, transform: SphericalTransform | None = None
    ) -> LinearMap | None:
        """Map boundary Br to sheet current on the requested grid."""
        if self.RM is None:
            return None
        return magnetic_boundary.boundary_Br_to_gridded_JS_operator(
            self.solid_harmonics,
            self.poloidal_transform if transform is None else transform,
            radius=self.RI,
            boundary_radius=self.RM,
        )
