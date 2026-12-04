"""Native MHD boundary histories, separate from projected sheet forcing.

GAMERA plasma velocity and total B describe the original coupled run,
not independent prescriptions for a new ionosphere. Retain their frame,
density units and Boris setting until a wave reference is chosen.
"""

from __future__ import annotations

import re
from pathlib import Path

import h5py
import numpy as np

from pynamit.workflows.mage.gamera import _datetime_from_mjd

PLASMA_BOUNDARY_KIND = "pynamit_gamera_plasma_boundary"
PLASMA_BOUNDARY_VERSION = 1
PLASMA_UNITS = {
    "position": "m",
    "B0": "T",
    "B": "T",
    "velocity": "m s-1",
    "mass_density": "kg m-3",
    "solid_angle": "sr",
    "source_mjd": "day",
    "source_time_seconds": "s",
}


def read_gamera_run_metadata(log_path):
    """Read this run's normalization and boundary physics from its log.

    HDF5 labels D as #/cc, but the mass assigned to that number depends
    on GAMERA's normalization. Recover it from P0/v0**2, not a modern
    proton-mass constant. A log containing conflicting run settings is
    not a valid normalization source. Missing settings are not guessed.
    ``magnetic_scale_T`` is the CODE-unit scale printed as B0 in the
    log, not the spatially varying computational background field.
    """
    log_path = Path(log_path).expanduser()
    text = re.sub(r"\x1b\[[0-9;]*m", "", log_path.read_text())
    patterns = {
        "length_scale_m": r"x0\s+\[m\]\s*=\s*(\S+)",
        "velocity_scale_m_s": r"v0\s+\[m/s\]\s*=\s*(\S+)",
        "pressure_scale_nPa": r"P0\s+\[nPa\]\s*=\s*(\S+)",
        "magnetic_scale_nT": r"B0\s+\[nT\]\s*=\s*(\S+)",
        "boris_correction": r"KAIJU/GAMERA/physics/doBoris\s*:\s*([TF])\b",
        "multifluid": r"KAIJU/GAMERA/multifluid/doMF\s*:\s*([TF])\b",
        "corotation": r"KAIJU/GAMERA/prob/doCorot\s*:\s*([TF])\b",
        "ionosphere_velocity_push": r"KAIJU/GAMERA/ibc/doIonPush\s*:\s*([TF])\b",
        "ionosphere_velocity_push_cells": r"KAIJU/GAMERA/ibc/nIonP\s*:\s*(\d+)\b",
    }
    values = {}
    for name, pattern in patterns.items():
        matches = set(re.findall(pattern, text))
        if len(matches) != 1:
            raise ValueError(f"GAMERA log must provide one consistent {name}; found {matches}.")
        value = matches.pop()
        values[name] = value == "T" if value in ("T", "F") else float(value.replace("D", "E"))
    if values.pop("multifluid"):
        raise NotImplementedError("Plasma boundary preparation currently requires single-fluid D.")
    for name in (
        "length_scale_m",
        "velocity_scale_m_s",
        "pressure_scale_nPa",
        "magnetic_scale_nT",
    ):
        if not np.isfinite(values[name]) or values[name] <= 0:
            raise ValueError(f"GAMERA {name} must be finite and positive.")
    values["mass_per_number_kg"] = (
        values.pop("pressure_scale_nPa") * 1e-9 / values["velocity_scale_m_s"] ** 2 / 1e6
    )
    values["magnetic_scale_T"] = values.pop("magnetic_scale_nT") * 1e-9
    values["ionosphere_velocity_push_cells"] = int(values["ionosphere_velocity_push_cells"])
    if values["boris_correction"]:
        speeds = {
            float(value.replace("D", "E"))
            for value in re.findall(r"KAIJU/GAMERA/physics/Ca\s*:\s*(\S+)", text)
        }
        if len(speeds) != 1:
            raise ValueError("A Boris-corrected GAMERA run requires one consistent Ca.")
        speed = speeds.pop() * values["velocity_scale_m_s"]
        if not np.isfinite(speed) or speed <= 0:
            raise ValueError("GAMERA Boris speed must be finite and positive.")
        values["boris_speed_m_s"] = speed
    values["source_log"] = str(log_path.resolve())
    return values


def write_plasma_boundary(group, reader, run_metadata, *, steps=None, **dataset_options):
    """Stream selected native shells into an open prepared-file group.

    Vectors use (time, xyz, shell, j, k); geometry/background omit time.
    Source timestamps are retained exactly, including the initial state.
    No geographic remapping, corotation subtraction or wave selection
    occurs here. The caller owns atomic publication of the whole file.
    """
    if not np.isclose(reader.length_scale_m, run_metadata["length_scale_m"], rtol=1e-12):
        raise ValueError("GAMERA log and HDF5 length normalizations disagree.")
    if run_metadata["velocity_scale_m_s"] != 1e5:
        raise ValueError("GAMERA EARTH history requires the 100 km/s velocity normalization.")
    steps = np.asarray(reader.steps if steps is None else steps)
    if steps.ndim != 1 or steps.dtype.kind not in "iu":
        raise ValueError("Plasma boundary steps must be integer source step identifiers.")
    indices = np.searchsorted(reader.steps, steps)
    if (
        steps.size == 0
        or np.any(np.diff(steps) <= 0)
        or np.any(indices >= len(reader.steps))
        or not np.array_equal(np.asarray(reader.steps)[indices], steps)
    ):
        raise ValueError("Plasma boundary steps must be increasing source step identifiers.")
    group.attrs.update(run_metadata)
    group.attrs.update(
        kind=PLASMA_BOUNDARY_KIND,
        version=PLASMA_BOUNDARY_VERSION,
        coordinate_system="SM",
        vector_components="xyz",
        spatial_axes="shell,j,k",
        magnetic_field="total",
        background_reference="cell_volume_average_split_B0",
        velocity_reference="gamera_plasma_velocity",
        sm_transform_time_convention="kaiju_mjdrecalc_nearest_second",
        mag_m0_nT=reader.mag_m0_nT,
    )
    group.attrs["source_files"] = [str(path.resolve()) for path in reader.source_files]
    static = {
        "position": reader.position_m,
        "B0": reader.B0,
        "solid_angle": reader.solid_angle,
        "radial_indices": reader.radial_indices,
        "source_step": steps,
        "source_mjd": np.asarray(reader.mjd)[indices],
        "source_time_seconds": np.asarray(reader.time_seconds)[indices],
    }
    for name, values in static.items():
        group.create_dataset(name, data=values)
    vector_shape = (len(steps), *reader.position_m.shape)
    scalar_shape = (len(steps), *reader.position_m.shape[1:])
    for name in ("B", "velocity", "mass_density"):
        shape = scalar_shape if name == "mass_density" else vector_shape
        group.create_dataset(
            name, shape=shape, dtype="f8", chunks=(1, *shape[1:]), **dataset_options
        )
    for name, units in PLASMA_UNITS.items():
        group[name].attrs["units"] = units
    group["B0"].attrs["description"] = (
        "GAMERA computational split background; not automatically the reference field "
        "of a stationary Alfven-wave linearization"
    )
    for index, step in enumerate(steps):
        sample = reader.read(int(step))
        group["B"][index] = sample["B"]
        group["velocity"][index] = sample["velocity"]
        group["mass_density"][index] = (
            sample["number_density"] * run_metadata["mass_per_number_kg"]
        )
    group.attrs["complete"] = True


def read_plasma_boundary(path, index=0):
    """Load one native plasma snapshot from a prepared MAGE file.

    Return a dictionary with SI arrays, exact source time, geometry,
    computational B0, and run metadata. Arrays retain (xyz, shell,j,k)
    or (shell,j,k), so adjacent sampling shells remain distinguishable.
    This does not subtract a reference flow or identify incoming waves.
    """
    with h5py.File(Path(path).expanduser(), "r") as source:
        if "plasma_boundary" not in source:
            raise ValueError(
                "Prepare MAGE forcing with gamera_log to retain plasma boundary data."
            )
        group = source["plasma_boundary"]
        if (
            group.attrs.get("kind") != PLASMA_BOUNDARY_KIND
            or group.attrs.get("version") != PLASMA_BOUNDARY_VERSION
            or not group.attrs.get("complete", False)
        ):
            raise ValueError("Unsupported or incomplete prepared plasma boundary.")
        for name, expected in PLASMA_UNITS.items():
            if name not in group or group[name].attrs.get("units") != expected:
                raise ValueError(f"Prepared plasma boundary requires {name} in {expected}.")
        conventions = {
            "coordinate_system": "SM",
            "vector_components": "xyz",
            "spatial_axes": "shell,j,k",
            "magnetic_field": "total",
            "background_reference": "cell_volume_average_split_B0",
            "velocity_reference": "gamera_plasma_velocity",
        }
        if any(group.attrs.get(name) != value for name, value in conventions.items()):
            raise ValueError("Prepared plasma boundary has incompatible coordinate conventions.")
        sample = {name: group[name][index] for name in ("B", "velocity", "mass_density")}
        sample.update(
            {name: group[name][:] for name in ("position", "B0", "solid_angle", "radial_indices")}
        )
        spatial_shape = sample["position"].shape[1:]
        if (
            sample["position"].ndim != 4
            or sample["position"].shape[0] != 3
            or any(sample[name].shape != (3, *spatial_shape) for name in ("B", "B0", "velocity"))
            or any(sample[name].shape != spatial_shape for name in ("mass_density", "solid_angle"))
        ):
            raise ValueError("Prepared plasma boundary arrays have inconsistent shapes.")
        if any(np.any(~np.isfinite(sample[name])) for name in sample):
            raise ValueError("Prepared plasma boundary arrays must be finite.")
        if np.any(sample["mass_density"] <= 0):
            raise ValueError("Prepared plasma mass density must be positive.")
        sample["source_step"] = int(group["source_step"][index])
        sample["source_mjd"] = float(group["source_mjd"][index])
        sample["source_time_seconds"] = float(group["source_time_seconds"][index])
        sample["time"] = _datetime_from_mjd(sample["source_mjd"])
        sample["metadata"] = dict(group.attrs)
    return sample
