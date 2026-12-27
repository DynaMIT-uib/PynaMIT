"""Read and remap GAMERA inner-boundary fields for MAGE forcing."""

from __future__ import annotations

import datetime as dt
import re
from contextlib import ExitStack
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from kompe.constants import EARTH_RADIUS_M
from kompe.math import backend_context
from kompe.mesh import spherical_triangle_solid_angle

from pynamit.coordinates import decimal_year
from pynamit.geomagnetism import MainField
from pynamit.geomagnetism.kaiju_geopack import kaiju_geopack_sm

GAMERA_EARTH_SPEED_SCALE_M_S = 1.0e5
MJD_EPOCH = dt.datetime(1858, 11, 17)


class GameraBoundaryReader:
    """Read selected radial cell shells from MPI GAMERA history files.

    Use as a context manager. ``radial_indices`` are global, zero-based
    cell indices, not vertex radii. Scalars have axes ``(shell, j, k)``;
    Vectors have axes ``(xyz, shell, j, k)`` in native SM coordinates.
    ``position_m``, ``B0`` and ``solid_angle`` are time-independent.
    ``B0`` is the volume-averaged split field, not the point dipole.
    ``radial_face_radius_m`` has axes (inner/outer face, shell,j,k),
    giving the mean vertex radius of each radial cell face. The inner
    face of cell zero, not its centre, is the physical MHD boundary.
    ``radial_face_position_m`` adds a leading Cartesian component axis;
    positions lie at that radius in the mean vertex direction.
    ``radial_face_solid_angle`` integrates the actual face vertices.

    ``steps``, ``mjd`` and ``time_seconds`` retain the saved history,
    including its first frame. ``read(step)`` takes a saved step number,
    not an index into that history. It returns total ``B`` in tesla,
    ``velocity`` in m/s and ``number_density`` in m^-3. Mass density
    requires the run's mass normalization, not an assumed composition.
    Reading and geometry calculations run on the CPU; only the requested
    radial slices are loaded.
    """

    def __init__(self, directory, tag="msphere", *, radial_indices=(0,)):
        self.directory = Path(directory)
        self.tag = tag
        indices = np.asarray(radial_indices)
        if (
            indices.ndim != 1
            or not indices.size
            or indices.dtype.kind not in "iu"
            or np.any(indices < 0)
            or np.unique(indices).size != indices.size
        ):
            raise ValueError("radial_indices must be distinct nonnegative integer cell indices.")
        self.radial_indices = indices
        self._stack = None

    def __enter__(self):
        """Open and validate MPI histories and shell geometry."""
        if self._stack is not None:
            raise RuntimeError("GameraBoundaryReader is already open.")
        pattern = re.compile(
            rf"{re.escape(self.tag)}_"
            + r"(\d{4})_(\d{4})_(\d{4})_(\d{4})_(\d{4})_(\d{4})\.gam\.h5"
        )
        paths = {}
        partitions = set()
        for path in sorted(self.directory.glob(f"{self.tag}_*.gam.h5")):
            match = pattern.fullmatch(path.name)
            if match:
                ranks = tuple(map(int, match.groups()))
                partitions.add(ranks[:3])
                paths[ranks[3:]] = path
        if len(partitions) != 1:
            raise ValueError(
                "Expected one MPI GAMERA partition layout matching the requested tag."
            )
        partition_shape = partitions.pop()
        if set(paths) != set(product(*(range(n) for n in partition_shape))):
            raise ValueError("GAMERA history files do not form a complete MPI partition.")

        with ExitStack() as stack:
            files = {
                rank: stack.enter_context(h5py.File(path, "r")) for rank, path in paths.items()
            }
            first = files[(0, 0, 0)]
            self.source_files = tuple(paths.values())
            if (
                _h5_text(first.attrs["UnitsID"]) != "EARTH"
                or _h5_text(first.attrs["timeID"]) != "s"
            ):
                raise ValueError("GAMERA boundary reading requires EARTH units and timeID='s'.")
            time_scale = float(first.attrs["tScl"])
            if not np.isfinite(time_scale) or time_scale <= 0:
                raise ValueError("GAMERA tScl must be finite and positive.")
            self.length_scale_m = time_scale * GAMERA_EARTH_SPEED_SCALE_M_S
            self.mag_m0_nT = float(first.attrs["MagM0"])
            if not np.isfinite(self.mag_m0_nT) or self.mag_m0_nT == 0:
                raise ValueError("GAMERA MagM0 must be finite and nonzero.")
            self.steps = np.array(
                sorted(int(name[5:]) for name in first if name.startswith("Step#"))
            )
            if not self.steps.size:
                raise ValueError("GAMERA history contains no saved steps.")
            self.mjd = np.array([first[f"Step#{step}"].attrs["MJD"] for step in self.steps])
            self.time_seconds = np.array(
                [first[f"Step#{step}"].attrs["time"] for step in self.steps]
            )
            for times in (self.mjd, self.time_seconds):
                if np.any(~np.isfinite(times)) or np.any(np.diff(times) <= 0):
                    raise ValueError("GAMERA saved times must be finite and strictly increasing.")
            vertex_shape = first["X"].shape
            if len(vertex_shape) != 3 or min(vertex_shape) < 2:
                raise ValueError("GAMERA boundary reading requires a three-dimensional cell grid.")
            # HDF5 axes are (k,j,i); Kaipy reverses them to (i,j,k).
            self._cell_shape = tuple(n - 1 for n in vertex_shape)
            nk, nj, ni = self._cell_shape
            if np.any(self.radial_indices >= ni * partition_shape[0]):
                raise ValueError("radial_indices exceed the GAMERA radial cell count.")
            self.shape = (
                len(self.radial_indices),
                nj * partition_shape[1],
                nk * partition_shape[2],
            )
            self._shells = []
            vertices = np.empty(self.shape + (8, 3))
            for (i, j, k), file in files.items():
                for name in ("UnitsID", "timeID", "tScl", "MagM0"):
                    if file.attrs[name] != first.attrs[name]:
                        raise ValueError(f"GAMERA MPI blocks disagree on {name}.")
                steps = sorted(int(name[5:]) for name in file if name.startswith("Step#"))
                if not np.array_equal(steps, self.steps):
                    raise ValueError("GAMERA MPI blocks have different saved steps.")
                for step, mjd, time in zip(self.steps, self.mjd, self.time_seconds, strict=True):
                    attrs = file[f"Step#{step}"].attrs
                    if attrs["MJD"] != mjd or attrs["time"] != time:
                        raise ValueError(f"GAMERA MPI blocks disagree on time at Step#{step}.")
                    if attrs["hasGhosts"] != 0:
                        raise ValueError(
                            "GAMERA boundary reading requires ghost-free history fields."
                        )
                for name in ("X", "Y", "Z"):
                    if file[name].shape != vertex_shape:
                        raise ValueError("GAMERA MPI blocks have inconsistent vertex shapes.")
                    if _h5_text(file[name].attrs["Units"]) != "CODE":
                        raise ValueError("GAMERA vertex coordinates must use CODE units.")
                jslice = slice(j * nj, (j + 1) * nj)
                kslice = slice(k * nk, (k + 1) * nk)
                for shell, radial_index in enumerate(self.radial_indices):
                    local_index = int(radial_index - i * ni)
                    if not 0 <= local_index < ni:
                        continue
                    self._shells.append((file, local_index, shell, jslice, kslice))
                    xyz = np.stack(
                        [
                            file[name][:, :, local_index : local_index + 2].T
                            for name in ("X", "Y", "Z")
                        ],
                        axis=-1,
                    )
                    vertices[shell, jslice, kslice] = np.stack(
                        (
                            xyz[0, :-1, :-1],
                            xyz[1, :-1, :-1],
                            xyz[1, 1:, :-1],
                            xyz[0, 1:, :-1],
                            xyz[0, :-1, 1:],
                            xyz[1, :-1, 1:],
                            xyz[1, 1:, 1:],
                            xyz[0, 1:, 1:],
                        ),
                        axis=-2,
                    )
            self.position_m = (
                np.moveaxis(_trilinear_hexahedron_volume_centers(vertices), -1, 0)
                * self.length_scale_m
            )
            self.radial_face_radius_m = (
                np.stack(
                    [
                        np.linalg.norm(vertices[..., corners, :], axis=-1).mean(axis=-1)
                        for corners in ([0, 3, 4, 7], [1, 2, 5, 6])
                    ]
                )
                * self.length_scale_m
            )
            faces = np.stack(
                [vertices[..., corners, :] for corners in ([0, 3, 7, 4], [1, 2, 6, 5])]
            )
            direction = (faces / np.linalg.norm(faces, axis=-1, keepdims=True)).mean(axis=-2)
            direction /= np.linalg.norm(direction, axis=-1, keepdims=True)
            self.radial_face_position_m = np.moveaxis(direction, -1, 0) * self.radial_face_radius_m
            self.radial_face_solid_angle = _quadrilateral_solid_angle(faces)
            self.solid_angle = _gamera_boundary_solid_angle(vertices)
            self.B0 = self._read_cell_fields(("Bx0", "By0", "Bz0"), "nT", 1e-9)
            self._stack = stack.pop_all()
        return self

    def __exit__(self, *exc):
        """Close all MPI history files."""
        self._stack.close()
        self._stack = None

    def _read_cell_fields(self, names, units, scale, step=None):
        fields = np.empty((len(names),) + self.shape)
        for file, radial_index, shell, jslice, kslice in self._shells:
            group = file if step is None else file[f"Step#{step}"]
            for component, name in enumerate(names):
                dataset = group[name]
                if dataset.shape != self._cell_shape:
                    raise ValueError(f"GAMERA {dataset.name} has an inconsistent cell shape.")
                if _h5_text(dataset.attrs["Units"]) != units:
                    raise ValueError(f"GAMERA {dataset.name} must use {units} units.")
                fields[component, shell, jslice, kslice] = (
                    np.asarray(dataset[:, :, radial_index].T, dtype=float) * scale
                )
        if np.any(~np.isfinite(fields)):
            raise ValueError(f"GAMERA fields {names} must be finite on the selected shells.")
        return fields

    def read(self, step):
        """Read total B, velocity and number density at a saved step."""
        if self._stack is None:
            raise RuntimeError("Use GameraBoundaryReader as an open context manager.")
        if step not in self.steps:
            raise ValueError(f"Step#{step} is not in the GAMERA saved history.")
        B = self._read_cell_fields(("Bx", "By", "Bz"), "nT", 1e-9, step)
        velocity = self._read_cell_fields(("Vx", "Vy", "Vz"), "km/s", 1e3, step)
        number_density = self._read_cell_fields(("D",), "#/cc", 1e6, step)[0]
        if np.any(number_density <= 0):
            raise ValueError("GAMERA number density must be positive on the selected shells.")
        return {"B": B, "velocity": velocity, "number_density": number_density}

    def reconstruct_inner_magnetic_field(self, step, *, radial_order):
        """Extrapolate the perturbation B to the physical inner face.

        Return native Cartesian SM components (3,j,k), in tesla.
        Subtract the saved volume-averaged split dipole BEFORE fitting;
        extrapolating the much larger total B would invent dipole FAC.
        The one-sided polynomial in radius follows each logical radial
        cell line, using cell centres 0..radial_order. Order zero holds
        the first cell value. Order one is linear, order two quadratic.

        This is a declared trace reconstruction, not saved face data.
        The grid is curvilinear and cell B is volume averaged; compare
        radial orders as an input sensitivity, not proof of native
        boundary convergence. It does not reconstruct magnetic flux
        through the face, nor impose the reduced model's normal field.
        """
        indices, weights = self.inner_face_weights(radial_order)
        if step not in self.steps:
            raise ValueError(f"Step#{step} is not in the GAMERA saved history.")
        field = self._read_cell_fields(("Bx", "By", "Bz"), "nT", 1e-9, step) - self.B0
        return np.einsum("sjk,csjk->cjk", weights, field[:, indices])

    def inner_face_weights(self, radial_order):
        """Return radial shell indices and one-sided Lagrange weights.

        Index the selected cell data with the returned indices before
        summing over the shell axis. Weights have axes (shell, j, k).
        The trace at the mean vertex radius estimates a point value.
        Integrating through the face is a separate operation.
        """
        if self._stack is None:
            raise RuntimeError("Use GameraBoundaryReader as an open context manager.")
        if not isinstance(radial_order, (int, np.integer)) or radial_order < 0:
            raise ValueError("radial_order must be a nonnegative integer.")
        requested = np.arange(radial_order + 1)
        if not np.all(np.isin(requested, self.radial_indices)):
            raise ValueError("The reader must include radial cells 0..radial_order.")
        indices = np.array([np.flatnonzero(self.radial_indices == i)[0] for i in requested])
        radius = np.linalg.norm(self.position_m[:, indices], axis=0)
        target = self.radial_face_radius_m[0, indices[0]]
        if np.any(np.diff(radius, axis=0) <= 0) or np.any(target >= radius[0]):
            raise ValueError("The inner trace requires outward-ordered cells beyond the face.")
        weights = np.ones_like(radius)
        for i in requested:
            other = requested[requested != i]
            weights[i] = np.prod((target - radius[other]) / (radius[i] - radius[other]), axis=0)
        return indices, weights


def _datetime_from_mjd(value: float) -> dt.datetime:
    """Convert one finite MJD value to a naive UTC datetime."""
    mjd = float(value)
    if not np.isfinite(mjd):
        raise RuntimeError("Source MJD time must be finite.")
    return MJD_EPOCH + dt.timedelta(days=mjd)


def _kaiju_sm_transform_time(event_time: dt.datetime) -> dt.datetime:
    """Return the whole-second time used by Kaiju's ``mjdRECALC``."""
    if not isinstance(event_time, dt.datetime):
        raise TypeError("Kaiju SM transform time must be a datetime.")
    if event_time.tzinfo is not None:
        event_time = event_time.astimezone(dt.timezone.utc).replace(tzinfo=None)
    # Fortran NINT rounds the non-negative second-of-minute value to the
    # nearest integer, including carry into the next minute.
    return (event_time + dt.timedelta(microseconds=500_000)).replace(microsecond=0)


def _gamera_internal_dipole_axes(mag_m0_nT: float) -> dict[str, np.ndarray]:
    """Return GAMERA dipole-moment and magnetic-pole axes."""
    if not np.isfinite(mag_m0_nT) or mag_m0_nT == 0.0:
        raise ValueError("GAMERA MagM0 must be finite and nonzero.")
    sign = float(np.sign(mag_m0_nT))
    moment_axis = np.array([0.0, 0.0, sign])
    north_axis = -moment_axis
    moment_axis[np.isclose(moment_axis, 0.0)] = 0.0
    north_axis[np.isclose(north_axis, 0.0)] = 0.0
    return {"moment_axis": moment_axis, "north_axis": north_axis}


def _pynamit_dipole_B0_T(mag_m0_nT: float, length_scale_m: float) -> float:
    """Convert GAMERA MagM0 to PynaMIT's reference-radius B0."""
    if not np.isfinite(mag_m0_nT) or mag_m0_nT == 0.0:
        raise ValueError("GAMERA MagM0 must be finite and nonzero.")
    if not np.isfinite(length_scale_m) or length_scale_m <= 0.0:
        raise ValueError("GAMERA length scale must be finite and positive.")
    return abs(float(mag_m0_nT)) * 1e-9 * (float(length_scale_m) / EARTH_RADIUS_M) ** 3


def _centered_dipole_alignment_attrs(event_time: dt.datetime, mag_m0_nT: float) -> dict[str, Any]:
    """Return coordinate alignment for prepared GAMERA forcing."""
    transform_time = _kaiju_sm_transform_time(event_time)
    main_field = MainField(kind="kaiju_dipole", epoch=decimal_year(transform_time))
    alignment = main_field.alignment_metadata(transform_time)
    internal = _gamera_internal_dipole_axes(mag_m0_nT)
    return {
        "gamera_source_coordinate_system": "SM",
        "gamera_internal_magnetic_north_axis": internal["north_axis"],
        "gamera_internal_dipole_moment_axis": internal["moment_axis"],
        **alignment,
    }


def _h5_text(value: Any) -> str:
    """Return one HDF5 text attribute as a stripped string."""
    if isinstance(value, bytes):
        value = value.decode("ascii", errors="replace")
    return str(value).strip()


def _gamera_length_scale_m(gsph: Any) -> float:
    """Return the EARTH-normalized GAMERA coordinate scale in metres."""
    with h5py.File(gsph.f0, "r") as file:
        units_id = _h5_text(file.attrs.get("UnitsID", ""))
        if units_id.upper() != "EARTH":
            raise RuntimeError(
                "MAGE preparation requires an EARTH-normalized GAMERA file; "
                f"got UnitsID={units_id!r}."
            )
        if "tScl" not in file.attrs:
            raise RuntimeError("EARTH-normalized GAMERA metadata is missing tScl.")
        time_scale_seconds = float(file.attrs["tScl"])
        if not np.isfinite(time_scale_seconds) or time_scale_seconds <= 0.0:
            raise RuntimeError("GAMERA tScl must be finite and positive.")
        if _h5_text(file.attrs.get("timeID", "")) != "s":
            raise RuntimeError("GAMERA tScl must be expressed in seconds.")
    # Kaiju's EARTH normalization fixes v0=100 km/s and tScl=Rp/v0.
    return time_scale_seconds * GAMERA_EARTH_SPEED_SCALE_M_S


def _gamera_dipole_strength_nT(gsph: Any) -> float:
    """Return GAMERA's required signed dipole strength in nT."""
    with h5py.File(gsph.f0, "r") as file:
        if "MagM0" not in file.attrs:
            raise RuntimeError(
                "GAMERA root metadata is missing the signed dipole strength MagM0. "
                "It is required to align and scale the prepared forcing."
            )
        strength = float(file.attrs["MagM0"])
    if not np.isfinite(strength) or strength == 0.0:
        raise RuntimeError("GAMERA MagM0 must be finite and nonzero.")
    return strength


def _gamera_background_field(
    gsph: Any, inner_index: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the volume-averaged inner-boundary GAMERA split field."""
    names = ("Bx0", "By0", "Bz0")
    with h5py.File(gsph.f0, "r") as root_file:
        missing = [name for name in names if name not in root_file]
        wrong_units = [
            name
            for name in names
            if name in root_file and _h5_text(root_file[name].attrs.get("Units", "")) != "nT"
        ]
    if missing:
        raise RuntimeError(
            "This preparation path expects Kaiju background-field output. "
            f"Missing root datasets: {missing}. For MAGE/GAMERA Earth simulations, "
            "Kaiju writes total Bx/By/Bz and root Bx0/By0/Bz0."
        )
    if wrong_units:
        raise RuntimeError(f"GAMERA split-background datasets must use nT: {wrong_units}.")
    return tuple(np.asarray(gsph.GetVar(name)[inner_index]) for name in names)


def _validate_gamera_dynamic_field_units(gsph: Any, step: int) -> None:
    """Require physical nT units for saved GAMERA magnetic histories."""
    group_name = f"Step#{step}"
    names = ("Bx", "By", "Bz")
    with h5py.File(gsph.f0, "r") as file:
        if group_name not in file:
            raise RuntimeError(f"GAMERA file is missing {group_name!r}.")
        group = file[group_name]
        missing = [name for name in names if name not in group]
        wrong_units = [
            name
            for name in names
            if name in group and _h5_text(group[name].attrs.get("Units", "")) != "nT"
        ]
    if missing:
        raise RuntimeError(f"GAMERA history {group_name!r} is missing {missing}.")
    if wrong_units:
        raise RuntimeError(f"GAMERA magnetic histories must use nT: {wrong_units}.")


@dataclass(frozen=True)
class _GameraBoundaryGeometry:
    """Geometry of one GAMERA magnetic-field shell."""

    sm_latitude: np.ndarray
    sm_longitude: np.ndarray
    radius_m: np.ndarray
    radial_unit_x: np.ndarray
    radial_unit_y: np.ndarray
    radial_unit_z: np.ndarray
    solid_angle: np.ndarray

    def radial_component(self, bx: np.ndarray, by: np.ndarray, bz: np.ndarray) -> np.ndarray:
        """Return a Cartesian field's radial component on this shell."""
        bx, by, bz = (np.asarray(component) for component in (bx, by, bz))
        if bx.shape != self.radius_m.shape or by.shape != bx.shape or bz.shape != bx.shape:
            raise ValueError("GAMERA boundary-field components must match the boundary geometry.")
        return bx * self.radial_unit_x + by * self.radial_unit_y + bz * self.radial_unit_z


def _gamera_inner_boundary_geometry(
    gsph: Any, inner_index: int, length_scale_m: float
) -> _GameraBoundaryGeometry:
    """Return Kaiju cell centers corresponding to ``B[inner_index]``.

    GAMERA stores ``X/Y/Z`` at cell vertices and magnetic fields at cell
    centers. The selected magnetic shell therefore lies between vertex
    shells ``inner_index`` and ``inner_index + 1``. Kaiju defines the
    location as the volume barycenter of the trilinear cell.
    """
    vertices = _gamera_inner_boundary_vertices(gsph, inner_index)
    x, y, z = np.moveaxis(_trilinear_hexahedron_volume_centers(vertices), -1, 0)

    r_re = np.sqrt(x**2 + y**2 + z**2)
    radial_unit_x = x / r_re
    radial_unit_y = y / r_re
    radial_unit_z = z / r_re
    return _GameraBoundaryGeometry(
        sm_latitude=np.degrees(np.arcsin(np.clip(radial_unit_z, -1.0, 1.0))),
        sm_longitude=np.degrees(np.arctan2(y, x)),
        radius_m=r_re * length_scale_m,
        radial_unit_x=radial_unit_x,
        radial_unit_y=radial_unit_y,
        radial_unit_z=radial_unit_z,
        solid_angle=_gamera_boundary_solid_angle(vertices),
    )


def _gamera_inner_boundary_vertices(gsph: Any, inner_index: int) -> np.ndarray:
    """Return boundary hexahedron vertices in Kaiju's corner order."""
    x, y, z = (
        np.asarray(coordinate[inner_index : inner_index + 2], dtype=float)
        for coordinate in (gsph.X, gsph.Y, gsph.Z)
    )
    positions = np.stack((x, y, z), axis=-1)
    vertices = np.stack(
        (
            positions[0, :-1, :-1],
            positions[1, :-1, :-1],
            positions[1, 1:, :-1],
            positions[0, 1:, :-1],
            positions[0, :-1, 1:],
            positions[1, :-1, 1:],
            positions[1, 1:, 1:],
            positions[0, 1:, 1:],
        ),
        axis=-2,
    )
    if np.any(~np.isfinite(vertices)):
        raise RuntimeError("GAMERA inner-boundary vertices must be finite.")
    return vertices


def _trilinear_hexahedron_volume_centers(vertices: np.ndarray) -> np.ndarray:
    """Return volume barycenters using Kaiju's Gaussian quadrature."""
    vertices = np.asarray(vertices, dtype=float)
    if vertices.shape[-2:] != (8, 3):
        raise ValueError("Hexahedron vertices must have final shape (8, 3).")
    corner_signs = np.array(
        [
            [-1.0, -1.0, -1.0],
            [1.0, -1.0, -1.0],
            [1.0, 1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0],
            [1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0],
        ]
    )
    points, weights = np.polynomial.legendre.leggauss(12)
    volume = np.zeros(vertices.shape[:-2], dtype=float)
    first_moment = np.zeros(vertices.shape[:-2] + (3,), dtype=float)
    for i, xi in enumerate(points):
        for j, eta in enumerate(points):
            for k, zeta in enumerate(points):
                factors = (
                    (1.0 + corner_signs[:, 0] * xi)
                    * (1.0 + corner_signs[:, 1] * eta)
                    * (1.0 + corner_signs[:, 2] * zeta)
                    / 8.0
                )
                position = np.einsum("...vc,v->...c", vertices, factors, optimize=True)
                derivatives = (
                    np.stack(
                        (
                            corner_signs[:, 0]
                            * (1.0 + corner_signs[:, 1] * eta)
                            * (1.0 + corner_signs[:, 2] * zeta),
                            (1.0 + corner_signs[:, 0] * xi)
                            * corner_signs[:, 1]
                            * (1.0 + corner_signs[:, 2] * zeta),
                            (1.0 + corner_signs[:, 0] * xi)
                            * (1.0 + corner_signs[:, 1] * eta)
                            * corner_signs[:, 2],
                        ),
                        axis=-1,
                    )
                    / 8.0
                )
                jacobian = np.einsum("...vc,vq->...cq", vertices, derivatives, optimize=True)
                weighted_volume = (
                    weights[i] * weights[j] * weights[k] * np.abs(np.linalg.det(jacobian))
                )
                volume += weighted_volume
                first_moment += weighted_volume[..., None] * position
    if np.any(~np.isfinite(volume)) or np.any(volume <= 0.0):
        raise RuntimeError("GAMERA inner-boundary cells must have finite positive volumes.")
    return first_moment / volume[..., None]


def _gamera_boundary_solid_angle(vertices: np.ndarray) -> np.ndarray:
    """Return each boundary cell's solid angle from its vertices."""
    mid_shell = np.stack(
        (
            0.5 * (vertices[..., 0, :] + vertices[..., 1, :]),
            0.5 * (vertices[..., 3, :] + vertices[..., 2, :]),
            0.5 * (vertices[..., 7, :] + vertices[..., 6, :]),
            0.5 * (vertices[..., 4, :] + vertices[..., 5, :]),
        ),
        axis=-2,
    )
    return _quadrilateral_solid_angle(mid_shell)


def _quadrilateral_solid_angle(vertices: np.ndarray) -> np.ndarray:
    """Integrate spherical quadrilaterals with cyclic vertices."""
    norms = np.linalg.norm(vertices, axis=-1, keepdims=True)
    if np.any(~np.isfinite(norms)) or np.any(norms <= 0.0):
        raise RuntimeError("GAMERA inner-boundary vertices must have finite nonzero radii.")
    unit = vertices / norms
    lower_left, upper_left, upper_right, lower_right = np.moveaxis(unit, -2, 0)
    # Build provider-file geometry on the CPU before input projection.
    with backend_context("numpy"):
        solid_angle = spherical_triangle_solid_angle(
            lower_left, upper_left, upper_right
        ) + spherical_triangle_solid_angle(lower_left, upper_right, lower_right)
    if np.any(~np.isfinite(solid_angle)) or np.any(solid_angle <= 0.0):
        raise RuntimeError("GAMERA inner-boundary cells must have finite positive solid angles.")
    return solid_angle


def _gamera_native_angles(
    sm_latitude: np.ndarray, sm_longitude: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return GAMERA-native colatitude and azimuth in radians.

    GAMERA's spherical grid uses the SM +x axis as its polar axis and
    measures azimuth from +y toward +z.
    """
    sm_latitude, sm_longitude = np.broadcast_arrays(
        np.asarray(sm_latitude, dtype=float), np.asarray(sm_longitude, dtype=float)
    )
    latitude = np.deg2rad(sm_latitude)
    longitude = np.deg2rad(sm_longitude)
    cos_latitude = np.cos(latitude)
    x = cos_latitude * np.cos(longitude)
    y = cos_latitude * np.sin(longitude)
    z = np.sin(latitude)
    colatitude = np.arccos(np.clip(x, -1.0, 1.0))
    azimuth = np.mod(np.arctan2(z, y), 2.0 * np.pi)
    return colatitude, azimuth


class _GameraBoundaryInterpolator:
    """Apply Kaiju-style four-point bilinear interpolation on GAMERA.

    The full inner boundary is a periodic tensor grid in GAMERA's native
    angular coordinates even though it is folded in ordinary SM
    latitude/longitude. Cell transforms are built once and reused for
    every magnetic history. Values at the omitted +x and -x poles are
    reconstructed from the means of their adjacent cell-center rings.
    """

    def __init__(self, source_sm_lat: np.ndarray, source_sm_lon: np.ndarray) -> None:
        source_sm_lat, source_sm_lon = np.broadcast_arrays(
            np.asarray(source_sm_lat, dtype=float), np.asarray(source_sm_lon, dtype=float)
        )
        if source_sm_lat.ndim != 2 or min(source_sm_lat.shape) < 2:
            raise ValueError(
                "A GAMERA boundary grid must be two-dimensional with at least two cells per axis."
            )
        if np.any(~np.isfinite(source_sm_lat)) or np.any(~np.isfinite(source_sm_lon)):
            raise ValueError("GAMERA boundary coordinates must be finite.")

        colatitude, azimuth = _gamera_native_angles(source_sm_lat, source_sm_lon)
        azimuth = np.unwrap(azimuth, axis=1)
        azimuth += 2.0 * np.pi * np.round((azimuth[0, 0] - azimuth[:, [0]]) / (2.0 * np.pi))
        colatitude_axis = np.mean(colatitude, axis=1)
        azimuth_axis = np.mean(azimuth, axis=0)

        self._colatitude_order = np.arange(source_sm_lat.shape[0])
        self._azimuth_order = np.arange(source_sm_lat.shape[1])
        if np.all(np.diff(colatitude_axis) < 0.0):
            self._colatitude_order = self._colatitude_order[::-1]
            colatitude = colatitude[::-1]
            colatitude_axis = colatitude_axis[::-1]
            azimuth = azimuth[::-1]
        if np.all(np.diff(azimuth_axis) < 0.0):
            self._azimuth_order = self._azimuth_order[::-1]
            colatitude = colatitude[:, ::-1]
            azimuth = azimuth[:, ::-1]
            azimuth_axis = azimuth_axis[::-1]
        if np.any(np.diff(colatitude_axis) <= 0.0) or np.any(np.diff(azimuth_axis) <= 0.0):
            raise ValueError("GAMERA native angular coordinates must be monotonic.")
        if colatitude_axis[0] <= 0.0 or colatitude_axis[-1] >= np.pi:
            raise ValueError("GAMERA cell-center colatitudes must lie strictly between its poles.")

        colatitude_step = np.min(np.diff(colatitude_axis))
        azimuth_step = np.min(np.diff(azimuth_axis))
        if np.max(np.abs(colatitude - colatitude_axis[:, None])) >= 0.25 * colatitude_step:
            raise ValueError("GAMERA colatitudes do not form a searchable logical grid.")
        if np.max(np.abs(azimuth - azimuth_axis[None, :])) >= 0.25 * azimuth_step:
            raise ValueError("GAMERA azimuths do not form a searchable logical grid.")

        self._source_shape = source_sm_lat.shape
        self._colatitude_axis = np.concatenate(([0.0], colatitude_axis, [np.pi]))
        self._azimuth_axis = azimuth_axis
        self._periodic_azimuth_axis = np.concatenate(
            (azimuth_axis, [azimuth_axis[0] + 2.0 * np.pi])
        )
        polar_azimuth = np.broadcast_to(azimuth_axis, (1, azimuth_axis.size))
        colatitude = np.vstack(
            (np.zeros_like(polar_azimuth), colatitude, np.full_like(polar_azimuth, np.pi))
        )
        azimuth = np.vstack((polar_azimuth, azimuth, polar_azimuth))
        self._cell_inverse = self._build_cell_inverse(colatitude, azimuth)

    @staticmethod
    def _build_cell_inverse(colatitude: np.ndarray, azimuth: np.ndarray) -> np.ndarray:
        """Return Kaiju's four-corner bilinear transforms."""
        lower_azimuth = azimuth[:-1]
        upper_azimuth = azimuth[1:]
        lower_right_azimuth = np.roll(lower_azimuth, -1, axis=1)
        upper_right_azimuth = np.roll(upper_azimuth, -1, axis=1)
        lower_right_azimuth[:, -1] += 2.0 * np.pi
        upper_right_azimuth[:, -1] += 2.0 * np.pi
        vertex_azimuth = np.stack(
            (lower_azimuth, lower_right_azimuth, upper_azimuth, upper_right_azimuth), axis=-1
        )
        vertex_colatitude = np.stack(
            (
                colatitude[:-1],
                np.roll(colatitude[:-1], -1, axis=1),
                colatitude[1:],
                np.roll(colatitude[1:], -1, axis=1),
            ),
            axis=-1,
        )
        basis = np.stack(
            (
                np.ones_like(vertex_azimuth),
                vertex_azimuth,
                vertex_colatitude,
                vertex_azimuth * vertex_colatitude,
            ),
            axis=-2,
        )
        try:
            inverse = np.linalg.inv(basis)
        except np.linalg.LinAlgError as exc:
            raise ValueError(
                "GAMERA boundary cells must have invertible angular geometry."
            ) from exc
        if np.any(~np.isfinite(inverse)):
            raise ValueError("GAMERA boundary interpolation geometry must be finite.")
        return inverse

    def interpolate(
        self, values: np.ndarray, *, target_sm_lat: np.ndarray, target_sm_lon: np.ndarray
    ) -> np.ndarray:
        """Interpolate one boundary field at SM target positions."""
        values = np.asarray(values, dtype=float)
        if values.shape != self._source_shape:
            raise ValueError(
                f"GAMERA boundary field shape {values.shape} does not match {self._source_shape}."
            )
        if np.any(~np.isfinite(values)):
            raise ValueError("GAMERA boundary interpolation requires finite source values.")
        values = values[np.ix_(self._colatitude_order, self._azimuth_order)]
        values = np.vstack(
            (
                np.full((1, values.shape[1]), np.mean(values[0])),
                values,
                np.full((1, values.shape[1]), np.mean(values[-1])),
            )
        )

        target_sm_lat, target_sm_lon = np.broadcast_arrays(
            np.asarray(target_sm_lat, dtype=float), np.asarray(target_sm_lon, dtype=float)
        )
        target_shape = target_sm_lat.shape
        colatitude, azimuth = _gamera_native_angles(target_sm_lat, target_sm_lon)
        colatitude = colatitude.reshape(-1)
        azimuth = azimuth.reshape(-1)
        if np.any(~np.isfinite(colatitude)) or np.any(~np.isfinite(azimuth)):
            raise ValueError("GAMERA boundary target coordinates must be finite.")
        azimuth = np.mod(azimuth - self._azimuth_axis[0], 2.0 * np.pi) + self._azimuth_axis[0]

        colatitude_index = np.searchsorted(self._colatitude_axis, colatitude, side="right") - 1
        colatitude_index = np.clip(colatitude_index, 0, self._colatitude_axis.size - 2)
        azimuth_index = np.searchsorted(self._periodic_azimuth_axis, azimuth, side="right") - 1
        azimuth_index = np.clip(azimuth_index, 0, self._azimuth_axis.size - 1)
        next_azimuth_index = (azimuth_index + 1) % self._azimuth_axis.size

        target_basis = np.column_stack(
            (np.ones_like(azimuth), azimuth, colatitude, azimuth * colatitude)
        )
        weights = np.einsum(
            "nij,nj->ni", self._cell_inverse[colatitude_index, azimuth_index], target_basis
        )
        # Skewed logical cells can give signed weights; clipping them
        # would break constant and bilinear field reproduction.
        corners = np.column_stack(
            (
                values[colatitude_index, azimuth_index],
                values[colatitude_index, next_azimuth_index],
                values[colatitude_index + 1, azimuth_index],
                values[colatitude_index + 1, next_azimuth_index],
            )
        )
        return np.sum(weights * corners, axis=1).reshape(target_shape)


def _geographic_grid_in_sm(
    latitude: np.ndarray, longitude: np.ndarray, event_time: dt.datetime
) -> tuple[np.ndarray, np.ndarray]:
    """Return Kaiju SM coordinates of a fixed GEO grid."""
    return kaiju_geopack_sm(_kaiju_sm_transform_time(event_time)).geo2sm(latitude, longitude)
