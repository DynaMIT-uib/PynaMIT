"""Background main-field models and magnetic coordinates."""

import apexpy
import dipole
import numpy as np
import ppigrf
from kompe import SphericalGrid
from kompe.cache import BoundedCache
from kompe.constants import EARTH_RADIUS_M
from kompe.math import get_array_module, get_backend

from pynamit.coordinates import (
    CENTERED_DIPOLE,
    GEOCENTRIC_GEOGRAPHIC,
    decimal_year_to_datetime,
    wrap_longitude_180,
)
from pynamit.coordinates import local_noon_longitude as geographic_noon_longitude
from pynamit.geographic_approximation import (
    library_geographic_to_spherical_geo,
    spherical_geo_to_library_geographic,
)
from pynamit.geomagnetism.kaiju_geopack import (
    kaiju_geopack_alignment,
    kaiju_geopack_dipole,
    kaiju_geopack_mag,
    kaiju_geopack_sm,
)

MAIN_FIELD_KINDS = ("radial", "dipole", "kaiju_dipole", "igrf")
_DIPOLE_KINDS = frozenset({"dipole", "kaiju_dipole"})


def normalize_main_field_kind(kind: str) -> str:
    """Return the canonical background-field model name."""
    normalized = str(kind).strip().lower()
    if normalized not in MAIN_FIELD_KINDS:
        raise ValueError(f"main_field_kind must be one of {list(MAIN_FIELD_KINDS)}.")
    return normalized


def is_dipole_kind(kind):
    """Return whether a kind uses centered-dipole geometry."""
    return str(kind).lower() in _DIPOLE_KINDS


def horizontal_coordinate_system_for_kind(kind):
    """Return the canonical horizontal frame for a main-field kind."""
    normalized = normalize_main_field_kind(kind)
    return CENTERED_DIPOLE if normalized == "dipole" else GEOCENTRIC_GEOGRAPHIC


def _east_north_up_to_spherical(vector):
    """Convert east/north/up components to radial/theta/phi."""
    vector = np.asarray(vector)
    return np.stack((vector[2], -vector[1], vector[0]))


def _igrf_apex_input_from_spherical(r, theta, phi):
    """Return the spherical approximation used by ApexPy."""
    return spherical_geo_to_library_geographic(
        90.0 - np.asarray(theta, dtype=float),
        phi,
        (np.asarray(r, dtype=float) - EARTH_RADIUS_M) * 1e-3,
    )


def _read_only_numpy_array(values):
    """Protect a NumPy value retained in a shared evaluation cache."""
    if isinstance(values, np.ndarray):
        values.setflags(write=False)
    return values


class MainField:
    """Class for representing the main magnetic field.

    Provides implementations of different magnetic field models,
    providing field components, coordinate mapping, basis vectors, and
    explicit conversions between geographic and model coordinates.

    Available models:

    - dipole: Centered dipole magnetic field using IGRF coefficients for
      alignment. The moment can be overridden with ``B0``.
    - kaiju_dipole: Centered dipole aligned with the degree-1 IGRF
      coefficients embedded in Kaiju's Geopack implementation. Public
      coordinates are geographic; MAG is used only inside the magnetic
      model. The moment can be overridden with ``B0``.
    - igrf: International Geomagnetic Reference Field in geocentric
      coordinates (with geodetic conversion ignored).
    - radial: Radial field lines with configurable magnitude.

    Notes
    -----
    ``kaiju_dipole``, ``igrf``, and ``radial`` use geocentric geographic
    coordinates. The generic ``dipole`` model retains centered-dipole
    magnetic coordinates. SM and MAG are physical working frames owned
    by the Kaiju field/source adapters, not simulation-state coordinate
    systems. For IGRF, geodetic height is approximated as
    ``h = r - EARTH_RADIUS_M``.

    Treat model parameters as fixed after construction. Create a new
    ``MainField`` for a different epoch, magnitude, or model; provider
    objects and cached evaluations are initialized for those parameters.
    ``clear_cache()`` discards evaluations, not the model configuration.
    """

    def __init__(self, kind="dipole", epoch=2020, ionosphere_height_km=0.0, B0=None):
        """Initialize a MainField instance.

        Parameters
        ----------
        kind : {'dipole', 'kaiju_dipole', 'igrf', 'radial'}, optional
            Type of magnetic field model.
        epoch : float, optional
            Decimal year for field coefficients.
        ionosphere_height_km : float, optional
            Ionospheric height in km.
        B0 : float, optional
            Equatorial ground field magnitude for dipole/radial models
            in Tesla. If None, uses reference field magnitude for epoch.
        """
        self.kind = normalize_main_field_kind(kind)
        self.epoch = float(epoch)
        self.ionosphere_height_km = float(ionosphere_height_km)
        if not np.isfinite(self.epoch):
            raise ValueError("epoch must be finite.")
        if not np.isfinite(self.ionosphere_height_km):
            raise ValueError("ionosphere_height_km must be finite.")
        self.epoch_datetime = decimal_year_to_datetime(self.epoch)
        if B0 is not None:
            B0 = float(B0)
            if not np.isfinite(B0) or B0 <= 0.0:
                raise ValueError("B0 must be finite and greater than zero.")
            if self.kind == "igrf":
                raise ValueError("B0 is not supported for the IGRF main-field model.")
        self.B0 = B0
        self._grid_cache = BoundedCache(8)

        if is_dipole_kind(self.kind):
            if self.kind == "kaiju_dipole":
                self.dipole = kaiju_geopack_dipole(self.epoch_datetime, B0=B0)
                self._mag_transform = kaiju_geopack_mag(self.epoch_datetime)
            else:
                self.dipole = dipole.Dipole(self.epoch)
                if B0 is not None:
                    self.dipole = dipole.Dipole(
                        dipole_pole=tuple(self.dipole.north_pole), B0=B0 * 1e9
                    )
            self.B0 = self.dipole.B0 * 1e-9

        elif self.kind == "igrf":
            self.apex = apexpy.Apex(self.epoch, refh=self.ionosphere_height_km)

        else:
            # Use Dipole B0 as default.
            self.B0 = dipole.Dipole(self.epoch).B0 * 1e-9 if B0 is None else B0

    @property
    def horizontal_coordinate_system(self):
        """Return this model's horizontal coordinate system."""
        return horizontal_coordinate_system_for_kind(self.kind)

    def __repr__(self):
        """Summarize the background magnetic-field model."""
        return (
            f"MainField(kind={self.kind!r}, epoch={self.epoch:g}, "
            f"ionosphere_height_km={self.ionosphere_height_km:g}, B0={self.B0!r})"
        )

    def evaluate(self, grid, radius):
        """Return ``(Br, Btheta, Bphi)`` on a spherical grid.

        The result has shape ``(3, grid.size)`` and uses the active
        array backend. Equal grid coordinates and radii share a bounded
        cache.
        """
        entry = self._grid_cache_entry(grid, radius)
        if "components" not in entry:
            xp = entry["array_module"]
            components = self.field_components(entry["radius"], grid.theta, grid.phi)
            entry["components"] = _read_only_numpy_array(
                xp.stack([xp.asarray(component) for component in components], axis=0)
            )
        return entry["components"]

    def unit_vector(self, grid, radius):
        """Return magnetic unit-vector components.

        Component order is ``(br, btheta, bphi)``.
        """
        entry = self._grid_cache_entry(grid, radius)
        if "unit_vector" not in entry:
            xp = entry["array_module"]
            components = self.evaluate(grid, radius)
            entry["unit_vector"] = _read_only_numpy_array(
                components / xp.linalg.norm(components, axis=0)
            )
        return entry["unit_vector"]

    def horizontal_to_apex_array(self, grid, radius):
        """Invert horizontal E to apex E away from the dip equator.

        Use the same apex basis as synthesis, not a separately evaluated
        field direction. This inverse is singular where Br vanishes;
        field-line constraints should use the finite forward array.
        """
        entry = self._grid_cache_entry(grid, radius)
        if "horizontal_to_apex_array" not in entry:
            xp = entry["array_module"]
            forward = self.apex_to_horizontal_array(grid, radius)
            entry["horizontal_to_apex_array"] = _read_only_numpy_array(
                xp.moveaxis(xp.linalg.inv(xp.moveaxis(forward, -1, 0)), 0, -1)
            )
        return entry["horizontal_to_apex_array"]

    def apex_to_horizontal_array(self, grid, radius):
        """Evaluate horizontal E from field-line-invariant apex E.

        ``E = E_d1 d1 + E_d2 d2``; retain its theta/phi components.
        Unlike the inverse, this (2, 2, N) array is finite at the dip
        equator, where its horizontal projection loses rank.
        """
        entry = self._grid_cache_entry(grid, radius)
        if "apex_to_horizontal_array" not in entry:
            entry["apex_to_horizontal_array"] = _read_only_numpy_array(
                self.apex_to_electric_field_array(grid, radius)[1:]
            )
        return entry["apex_to_horizontal_array"]

    def apex_to_electric_field_array(self, grid, radius):
        """Map invariant apex E to full (r, theta, phi) components.

        The (3, 2, N) array retains the perpendicular electric plane
        at the dip equator, where its horizontal projection loses rank.
        """
        entry = self._grid_cache_entry(grid, radius)
        if "apex_to_electric_field_array" not in entry:
            xp = entry["array_module"]
            d1, d2 = self._cached_basis_vectors(grid, radius)[:2]
            entry["apex_to_electric_field_array"] = _read_only_numpy_array(
                xp.stack((d1, d2), axis=1)
            )
        return entry["apex_to_electric_field_array"]

    def apex_to_radial_scale(self, grid, radius):
        """Evaluate radial current from invariant field-aligned J_e3.

        ``J = J_e3 e3`` gives ``jr = J_e3 e3_r`` without dividing by Br.
        """
        return self._cached_basis_vectors(grid, radius)[5][0]

    def radial_to_apex_scale(self, grid, radius):
        """Invert jr to J_e3 away from the dip equator."""
        entry = self._grid_cache_entry(grid, radius)
        if "radial_to_apex_scale" not in entry:
            entry["radial_to_apex_scale"] = _read_only_numpy_array(
                1 / self.apex_to_radial_scale(grid, radius)
            )
        return entry["radial_to_apex_scale"]

    def _cached_basis_vectors(self, grid, radius):
        """Return cached apex vectors on one evaluation surface."""
        entry = self._grid_cache_entry(grid, radius)
        if "basis_vectors" not in entry:
            xp = entry["array_module"]
            vectors = self.basis_vectors(entry["radius"], grid.theta, grid.phi)
            entry["basis_vectors"] = tuple(
                _read_only_numpy_array(xp.asarray(vector)) for vector in vectors
            )
        return entry["basis_vectors"]

    def _grid_cache_entry(self, grid, radius):
        """Return shared numerical values for one evaluation surface."""
        radius = float(radius)
        if not np.isfinite(radius) or radius <= 0.0:
            raise ValueError("Main-field evaluation radius must be finite and positive.")
        try:
            grid_signature = grid.signature
            grid_size = grid.size
        except AttributeError as exc:
            raise TypeError("MainField.evaluate requires a SphericalGrid-like object.") from exc
        if grid_size < 1:
            raise ValueError("MainField.evaluate requires a non-empty grid.")

        backend = get_backend()
        key = (grid_signature, radius, backend)
        return self._grid_cache.get_or_create(
            key, lambda: {"array_module": get_array_module(), "radius": radius}
        )

    def clear_cache(self):
        """Discard shared grid evaluations owned by this field model."""
        self._grid_cache.clear()

    def cache_info(self):
        """Return cache occupancy without exposing mutable entries."""
        return {"grids": len(self._grid_cache), "max_size": self._grid_cache.max_size}

    @staticmethod
    def _has_tangent_vector(east, north):
        """Return whether tangent-vector components were supplied."""
        if (east is None) != (north is None):
            raise ValueError("east and north vector components must be provided together.")
        return east is not None

    def geo_to_model_coordinates(self, lat, lon, east=None, north=None):
        """Convert geographic coordinates to model coordinates.

        Parameters
        ----------
        lat, lon : array-like
            Geocentric geographic latitude and longitude in degrees.
        east, north : array-like, optional
            Tangential vector components in geographic east/north basis.

        Returns
        -------
        lat_model, lon_model[, east_model, north_model]
            Coordinates in the horizontal system returned by
            :attr:`horizontal_coordinate_system`. Longitudes are
            wrapped to [-180, 180).
        """
        has_vector = self._has_tangent_vector(east, north)

        if self.kind == "dipole":
            if not has_vector:
                result = self.dipole.geo2mag(lat, lon)
            else:
                result = self.dipole.geo2mag(lat, lon, east, north)
        else:
            if not has_vector:
                result = (lat, lon)
            else:
                result = (lat, lon, east, north)

        result = tuple(np.asarray(value) for value in result)
        return (result[0], wrap_longitude_180(result[1]), *result[2:])

    def model_to_geo_coordinates(self, lat, lon, east=None, north=None):
        """Convert model coordinates to geographic coordinates."""
        has_vector = self._has_tangent_vector(east, north)

        if self.kind == "dipole":
            if not has_vector:
                result = self.dipole.mag2geo(lat, lon)
            else:
                result = self.dipole.mag2geo(lat, lon, east, north)
        else:
            if not has_vector:
                result = (lat, lon)
            else:
                result = (lat, lon, east, north)

        result = tuple(np.asarray(value) for value in result)
        return (result[0], wrap_longitude_180(result[1]), *result[2:])

    def magnetic_latitude(self, r, theta, phi):
        """Return centered-dipole or apex magnetic latitude."""
        r, theta, phi = np.broadcast_arrays(r, theta, phi)
        if self.kind == "radial":
            return np.full(r.shape, np.nan, dtype=float)
        if self.kind == "kaiju_dipole":
            magnetic_latitude, _ = self._mag_transform.geo2mag(90.0 - theta, phi)
            return np.asarray(magnetic_latitude)
        if self.kind == "dipole":
            return 90.0 - theta
        library_latitude, library_longitude, library_height = _igrf_apex_input_from_spherical(
            r, theta, phi
        )
        latitude, _ = self.apex.geo2apex(library_latitude, library_longitude, library_height)
        return np.asarray(latitude)

    def magnetic_latitude_trace_to_geographic(
        self, magnetic_latitude, magnetic_longitude=None, *, n_points=721
    ):
        """Return a magnetic-latitude trace in GEO coordinates.

        For centered dipoles these are conventional MAG coordinates.
        For IGRF they are apex coordinates at this field's reference
        height.
        """
        if magnetic_longitude is None:
            magnetic_longitude = np.linspace(-180.0, 180.0, int(n_points))
        mlat, mlon = np.broadcast_arrays(
            np.asarray(magnetic_latitude, dtype=float), np.asarray(magnetic_longitude, dtype=float)
        )

        return self.magnetic_to_geographic_coordinates(mlat, mlon)

    def magnetic_to_geographic_coordinates(self, latitude, longitude):
        """Convert this field model's magnetic coordinates to GEO."""
        latitude, longitude = np.broadcast_arrays(
            np.asarray(latitude, dtype=float), np.asarray(longitude, dtype=float)
        )

        if self.kind == "radial":
            return (
                np.full_like(latitude, np.nan, dtype=float),
                np.full_like(longitude, np.nan, dtype=float),
            )
        if self.kind == "igrf":
            library_latitude, library_longitude, _ = self.apex.apex2geo(
                latitude, longitude, self.apex.refh
            )
            geo_lat, geo_lon = library_geographic_to_spherical_geo(
                library_latitude, library_longitude
            )
            return np.asarray(geo_lat, dtype=float), wrap_longitude_180(geo_lon)
        if self.kind == "kaiju_dipole":
            geo_lat, geo_lon = self._mag_transform.mag2geo(latitude, longitude)
        else:
            geo_lat, geo_lon = self.model_to_geo_coordinates(latitude, longitude)
        return np.asarray(geo_lat, dtype=float), wrap_longitude_180(geo_lon)

    def grid_from_magnetic_coordinates(self, latitude, longitude, *, area_weights):
        """Map ionospheric magnetic quadrature to model coordinates.

        Weights integrate d(sin(magnetic latitude)) d(longitude).
        Dipole rotations preserve area. For IGRF at the apex reference
        height, modified-apex and quasi-dipole latitudes coincide and
        physical area is magnetic area divided by the QD Jacobian F.
        Undo the provider's WGS84 area metric to integrate the spherical
        model's latitude/longitude measure. The QD base vectors retain
        ApexPy's approximation accuracy. Geometry is evaluated on CPU.
        """
        if self.kind == "radial":
            raise ValueError("A radial main field has no magnetic-coordinate grid.")
        if self.kind == "dipole":
            return SphericalGrid(lat=latitude, lon=longitude, area_weights=area_weights)
        latitude, longitude = self.magnetic_to_geographic_coordinates(latitude, longitude)
        if self.kind == "igrf":
            f1, f2 = self.apex.basevectors_qd(latitude, longitude, self.apex.refh, coords="geo")
            jacobian = np.abs(f1[0] * f2[1] - f1[1] * f2[0])
            # ApexPy's F includes ellipsoidal metric factors, even
            # though we interpret its geodetic angles as spherical.
            # WGS84 radii below are in km, like ApexPy's height and RE.
            flattening = 1 / 298.257223563
            eccentricity2 = flattening * (2 - flattening)
            denominator = 1 - eccentricity2 * np.sin(np.deg2rad(latitude)) ** 2
            prime_vertical_radius = 6378.137 / np.sqrt(denominator)
            meridional_radius = prime_vertical_radius * (1 - eccentricity2) / denominator
            height = self.apex.refh
            metric = (prime_vertical_radius + height) * (meridional_radius + height)
            area_weights = (
                np.asarray(area_weights) / jacobian * (self.apex.RE + height) ** 2 / metric
            )
        return SphericalGrid(lat=latitude, lon=longitude, area_weights=area_weights)

    def geographic_to_magnetic_coordinates(self, latitude, longitude):
        """Convert GEO to this field model's magnetic coordinates."""
        latitude, longitude = np.broadcast_arrays(
            np.asarray(latitude, dtype=float), np.asarray(longitude, dtype=float)
        )

        if self.kind == "radial":
            return (
                np.full_like(latitude, np.nan, dtype=float),
                np.full_like(longitude, np.nan, dtype=float),
            )
        if self.kind == "igrf":
            library_latitude, library_longitude, library_height = (
                spherical_geo_to_library_geographic(latitude, longitude, self.apex.refh)
            )
            magnetic_latitude, magnetic_longitude = self.apex.geo2apex(
                library_latitude, library_longitude, library_height
            )
        elif self.kind == "kaiju_dipole":
            magnetic_latitude, magnetic_longitude = self._mag_transform.geo2mag(
                latitude, longitude
            )
        else:
            magnetic_latitude, magnetic_longitude = self.geo_to_model_coordinates(
                latitude, longitude
            )
        return np.asarray(magnetic_latitude, dtype=float), wrap_longitude_180(magnetic_longitude)

    def magnetic_noon_longitude(self, event_time):
        """Return the local-noon meridian in magnetic coordinates."""
        if self.kind == "radial":
            raise ValueError("magnetic noon is not defined for a radial field model.")
        if self.kind == "igrf":
            if event_time is None:
                raise ValueError("IGRF magnetic noon requires event_time.")
            return float(np.asarray(wrap_longitude_180(self.apex.mlt2mlon(12.0, event_time))))
        if self.kind == "kaiju_dipole":
            if event_time is None:
                raise ValueError(
                    "kaiju_dipole magnetic noon requires event_time because SM follows the Sun."
                )
            sm = kaiju_geopack_sm(event_time)
            geo_lat, geo_lon = sm.sm2geo(0.0, 0.0)
            _, magnetic_lon = self._mag_transform.geo2mag(geo_lat, geo_lon)
            return float(np.asarray(wrap_longitude_180(magnetic_lon)))
        return float(np.asarray(wrap_longitude_180(self.dipole.mlt2mlon(12.0, event_time))))

    def local_noon_longitude(self, event_time):
        """Return the local-noon longitude in model coordinates."""
        if self.horizontal_coordinate_system == GEOCENTRIC_GEOGRAPHIC:
            return geographic_noon_longitude(event_time)
        return self.magnetic_noon_longitude(event_time)

    def alignment_metadata(self, event_time=None):
        """Return centered-field alignment metadata."""
        if not is_dipole_kind(self.kind):
            return {
                "main_field_kind": self.kind,
                "main_field_horizontal_coordinate_system": self.horizontal_coordinate_system,
            }
        if self.kind == "kaiju_dipole":
            alignment_time = self.epoch_datetime if event_time is None else event_time
            dipole_model = self.dipole
            alignment = kaiju_geopack_alignment(alignment_time, magnetic_epoch=self.epoch_datetime)
            noon_longitude = self.local_noon_longitude(alignment_time)
            alignment["magnetic_noon_longitude_deg"] = self.magnetic_noon_longitude(alignment_time)
        else:
            dipole_model = self.dipole
            noon_longitude = dipole_model.mlt2mlon(12.0, event_time)
            alignment = {
                "dipole_alignment_model": "klaundal_dipole_igrf_centered_dipole",
                "dipole_alignment_epoch": self.epoch,
                "dipole_axis_geo_cartesian": np.asarray(dipole_model.axis, dtype=float),
                "dipole_north_pole_geo_lat_lon": np.asarray(dipole_model.north_pole, dtype=float),
                "dipole_south_pole_geo_lat_lon": np.asarray(dipole_model.south_pole, dtype=float),
            }
        return {
            "main_field_kind": self.kind,
            "main_field_horizontal_coordinate_system": self.horizontal_coordinate_system,
            "axis_geo_cartesian": np.asarray(dipole_model.axis, dtype=float),
            "north_pole_geo_lat_lon": np.asarray(dipole_model.north_pole, dtype=float),
            "south_pole_geo_lat_lon": np.asarray(dipole_model.south_pole, dtype=float),
            "noon_model_longitude_deg": float(np.asarray(wrap_longitude_180(noon_longitude))),
            **alignment,
        }

    def field_components(self, r, theta, phi):
        """Calculate magnetic field components.

        Parameters
        ----------
        r : array-like
            Radius in meters.
        theta : array-like
            Colatitude in degrees.
        phi : array-like
            Longitude in degrees.

        Returns
        -------
        Br : ndarray
            Radial component of the magnetic field.
        Btheta : ndarray
            Southward component of the magnetic field.
        Bphi : ndarray
            Eastward component of the magnetic field.

        Notes
        -----
        Arrays are broadcast to common shape. Output components are in
        spherical coordinate basis.
        """
        r, theta, phi = np.broadcast_arrays(r, theta, phi)
        field_theta = theta
        if self.kind == "kaiju_dipole":
            magnetic_latitude, magnetic_longitude = self._mag_transform.geo2mag(90.0 - theta, phi)
            field_theta = 90.0 - magnetic_latitude

        if is_dipole_kind(self.kind):
            Bnorth, Br = self.dipole.B(90.0 - field_theta, r * 1e-3)
            components = (Br * 1e-9, -Bnorth * 1e-9, Bnorth * 0.0)
        elif self.kind == "igrf":
            # ppigrf builds point-by-harmonic work arrays. The four
            # displacements of a traced footprint Jacobian can span
            # many thousands of points in one Runge-Kutta stage.
            field = np.empty((3, r.size))
            for start in range(0, r.size, 2048):
                rows = slice(start, start + 2048)
                values = ppigrf.igrf_gc(
                    r.flat[rows] * 1e-3, theta.flat[rows], phi.flat[rows], self.epoch_datetime
                )
                field[:, rows] = np.asarray(values).reshape(3, -1) * 1e-9
            components = tuple(field)
        else:
            components = ((EARTH_RADIUS_M / r) ** 2 * self.B0, r * 0.0, r * 0.0)

        if self.kind == "kaiju_dipole":
            Br, Btheta_magnetic, Bphi_magnetic = components
            _, _, Bphi, north = self._mag_transform.mag2geo(
                magnetic_latitude, magnetic_longitude, east=Bphi_magnetic, north=-Btheta_magnetic
            )
            components = (Br, -north, Bphi)

        shaped_components = []
        for component in components:
            values = np.asarray(component)
            if values.size == 1 and r.size != 1:
                values = np.broadcast_to(values, r.shape)
            elif values.size != r.size:
                raise ValueError(
                    f"{self.kind} field component has shape {values.shape}, "
                    f"which cannot represent broadcast shape {r.shape}."
                )
            shaped_components.append(values.reshape(r.shape))
        return tuple(shaped_components)

    def inclination_sine(self, r, theta, phi):
        """Calculate sine of the inclination angle.

        Inclination is measured from the horizontal plane, positive
        downward: ``sin(I) = -Br / |B|``.
        Broadcasting rules apply.

        Parameters
        ----------
        r : array-like
            Radius [m] of the points where the magnetic field is to be
            evaluated.
        theta : array-like
            Colatitude [deg] of the points where the magnetic field is
            to be evaluated.
        phi : array-like
            Longitude [deg] of the points where the magnetic field is
            to be evaluated.

        Returns
        -------
        sinI : array
            sin(inclination).
        """
        B = np.stack(self.field_components(r, theta, phi), axis=0)

        return -B[0] / np.linalg.norm(B, axis=0)

    def map_along_field_lines(self, r_dest, r, theta, phi):
        """Map coordinates along field lines.

        Maps points to new radius along magnetic field lines.

        Parameters
        ----------
        r_dest : float
            Destination radius in meters.
        r : array-like
            Starting radius in meters.
        theta : array-like
            Starting colatitude in degrees.
        phi : array-like
            Starting longitude in degrees.

        Returns
        -------
        theta_out : ndarray
            Mapped colatitude in degrees.
        phi_out : ndarray
            Mapped longitude in degrees.

        Notes
        -----
        Implementation differs by model type:
        - IGRF: Uses apex coordinates.
        - Dipole: Uses analytic dipole field line equation.
        - Radial: Angular coordinates unchanged.

        A dipole point exactly at its apex has two equatorward branches.
        Mapping it to a different radius requires a hemisphere and is
        therefore rejected; start on the intended side of the equator.
        """
        r, theta, phi = np.broadcast_arrays(r, theta, phi)

        if self.kind == "radial":
            # Angular coordinates are kept the same.
            theta_out = theta
            phi_out = phi
        elif self.kind == "kaiju_dipole":
            magnetic_latitude, magnetic_longitude = self._mag_transform.geo2mag(90.0 - theta, phi)
            if np.any((magnetic_latitude == 0.0) & (r_dest != r)):
                raise ValueError("Mapping a dipole apex to another radius requires a hemisphere.")
            hemisphere = np.sign(magnetic_latitude)
            unsigned_magnetic_latitude = 90.0 - np.rad2deg(
                np.arcsin(np.cos(np.deg2rad(magnetic_latitude)) * np.sqrt(r_dest / r))
            )
            mapped_magnetic_latitude = hemisphere * unsigned_magnetic_latitude
            latitude_out, phi_out = self._mag_transform.mag2geo(
                mapped_magnetic_latitude, magnetic_longitude
            )
            theta_out = 90.0 - latitude_out
        elif self.kind == "dipole":
            # Map from r to r_dest for dipole field.
            if np.any((theta == 90.0) & (r_dest != r)):
                raise ValueError("Mapping a dipole apex to another radius requires a hemisphere.")
            hemisphere = np.sign(90 - theta)
            unsigned_magnetic_latitude = 90 - np.rad2deg(
                np.arcsin(np.sin(np.deg2rad(theta)) * np.sqrt(r_dest / r))
            )
            theta_out = 90 - hemisphere * unsigned_magnetic_latitude
            # Longitude is kept the same.
            phi_out = phi

        elif self.kind == "igrf":
            # Use apexpy to map along IGRF field lines.
            library_latitude, library_longitude, library_height = _igrf_apex_input_from_spherical(
                r, theta, phi
            )
            mlat, mlon = self.apex.geo2apex(library_latitude, library_longitude, library_height)
            library_latitude_out, library_longitude_out, _ = self.apex.apex2geo(
                mlat, mlon, (np.asarray(r_dest, dtype=float) - EARTH_RADIUS_M) * 1e-3
            )
            latitude_out, phi_out = library_geographic_to_spherical_geo(
                library_latitude_out, library_longitude_out
            )
            theta_out = 90.0 - latitude_out

        return (theta_out, phi_out)

    def conjugate_coordinates(self, r, theta, phi):
        """Find magnetically conjugate points.

        Calculates coordinates of magnetically connected points
        in opposite hemisphere.

        Parameters
        ----------
        r : array-like
            Radius in meters.
        theta : array-like
            Colatitude in degrees.
        phi : array-like
            Longitude in degrees.

        Returns
        -------
        theta_conj : ndarray
            Conjugate point colatitude in degrees.
        phi_conj : ndarray
            Conjugate point longitude in degrees.

        Raises
        ------
        ValueError
            If called with radial field model.

        Notes
        -----
        Implementation differs by model type:
        - IGRF: Uses apex coordinate transformations.
        - Dipole: Conjugate points are at (180°-`theta`, `phi`).
        - Radial: Not defined.
        """
        r, theta, phi = np.broadcast_arrays(r, theta, phi)

        if self.kind == "radial":
            raise ValueError("Conjugate coordinates do not exist with radial field lines")

        if self.kind == "kaiju_dipole":
            magnetic_latitude, magnetic_longitude = self._mag_transform.geo2mag(90.0 - theta, phi)
            latitude_conj, phi_conj = self._mag_transform.mag2geo(
                -magnetic_latitude, magnetic_longitude
            )
            theta_conj = 90.0 - latitude_conj
        elif self.kind == "dipole":
            theta_conj, phi_conj = (180 - theta, phi)
        elif self.kind == "igrf":
            library_latitude, library_longitude, library_height = _igrf_apex_input_from_spherical(
                r, theta, phi
            )
            mlat, mlon = self.apex.geo2apex(library_latitude, library_longitude, library_height)
            library_latitude_conj, library_longitude_conj, _ = self.apex.apex2geo(
                -mlat, mlon, library_height
            )
            latitude_conj, phi_conj = library_geographic_to_spherical_geo(
                library_latitude_conj, library_longitude_conj
            )
            theta_conj = 90.0 - latitude_conj

        return (theta_conj, phi_conj)

    def basis_vectors(self, r, theta, phi):
        """Calculate apex coordinate basis vectors.

        Computes modified apex coordinate basis vectors defined in
        Richmond (1995).

        Parameters
        ----------
        r : array-like
            Radius in meters.
        theta : array-like
            Colatitude in degrees.
        phi : array-like
            Longitude in degrees.

        Returns
        -------
        d1, d2, d3 : ndarray
            Contravariant basis vectors, shape (3,N).
        e1, e2, e3 : ndarray
            Covariant basis vectors, shape (3,N).

        Notes
        -----
        Vector components are in spherical coordinates.

        IGRF's approximate ApexPy gradients are projected perpendicular
        to the evaluated model field, then their reciprocal vectors
        are rebuilt. This is the field-alignment step in Richmond's
        apex construction. It keeps Ohm's law and field-line mapping
        in the same perpendicular plane without changing B. The apex
        coordinates and spherical/geodetic approximation remain.

        Implementation differs by model type:
        - IGRF: Uses apex coordinate transformations.
        - Dipole: Uses analytic dipole expressions.
        - Radial: Uses simple orthonormal vectors.
        """
        r, theta, phi = map(np.ravel, np.broadcast_arrays(r, theta, phi))
        if self.kind == "radial":
            size = r.size
            zeros = np.zeros(size)
            ones = np.ones(size)
            east = np.vstack((zeros, zeros, ones))
            north = np.vstack((zeros, -ones, zeros))
            upward = np.vstack((ones, zeros, zeros))
            field_sign = np.sign(np.asarray(self.field_components(r, theta, phi)[0])).reshape(
                1, -1
            )
            return (east, north * field_sign, upward * field_sign) * 2

        if self.kind == "kaiju_dipole":
            magnetic_latitude, magnetic_longitude = self._mag_transform.geo2mag(90.0 - theta, phi)
            vectors = self.dipole.get_apex_base_vectors(
                magnetic_latitude, r * 1e-3, R=EARTH_RADIUS_M * 1e-3
            )

            def magnetic_vector_to_geographic(vector):
                _, _, east, north = self._mag_transform.mag2geo(
                    magnetic_latitude, magnetic_longitude, east=vector[0], north=vector[1]
                )
                return np.stack((vector[2], -north, east))

            return tuple(magnetic_vector_to_geographic(vector) for vector in vectors)

        if self.kind == "dipole":
            vectors = self.dipole.get_apex_base_vectors(
                90 - theta, r * 1e-3, R=EARTH_RADIUS_M * 1e-3
            )
        else:
            library_latitude, library_longitude, library_height = _igrf_apex_input_from_spherical(
                r, theta, phi
            )
            vectors = self.apex.basevectors_apex(
                library_latitude, library_longitude, library_height, coords="geo"
            )[6:]

        vectors = tuple(_east_north_up_to_spherical(vector) for vector in vectors)
        if self.kind == "igrf":
            # Provider boundary: ApexPy and ppigrf return CPU arrays.
            # Align approximate coordinate gradients with the same B
            # used by Ohm's law; retain d_i dot e_j = delta_ij.
            # See NCAR apex.f90, subroutine basevec (Richmond 1995).
            b = np.asarray(self.field_components(r, theta, phi))
            b = b / np.linalg.norm(b, axis=0)
            d1, d2 = (d - b * np.sum(b * d, axis=0) for d in vectors[:2])
            scale = np.sum(b * np.cross(d1, d2, axis=0), axis=0)
            d3, e3 = b / scale, b * scale
            e1, e2 = np.cross(d2, d3, axis=0), np.cross(d3, d1, axis=0)
            vectors = d1, d2, d3, e1, e2, e3
        return vectors
