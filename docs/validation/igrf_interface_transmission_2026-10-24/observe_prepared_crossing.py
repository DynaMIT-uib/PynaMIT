"""Unfiltered Faraday and current continuity on the benchmark crossing.

Reuse signed flux integrals that depend only on the geometry. The
magnetic side includes both native sheet legs, the lower potential,
the distributed FAC and the potential continued from the other sphere.
The electric side is an independent integral of the ionospheric load.
No boundary or evolution equation is solved in this observer.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe.constants import MU0
from scripts.tools.compare_coupled_boundary_checkpoints import (
    INNER,
    CurrentBasis,
    boundary_fields,
    igrf_snapshot,
    load_tube_geometry,
    observation_knots,
    patch_grid,
    stable_current_flux,
)
from scripts.tools.observe_coupled_energy import read_arrays, sphere_form, total_scalar_trace


def main():
    """Evaluate all times and retain signed flux changes."""
    p = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.suffix != ".json" or args.output.exists():
        parser.error("Choose a new JSON output.")
    provenance = {}

    def digest(path):
        with path.open("rb") as stream:
            h = hashlib.file_digest(stream, "sha256").hexdigest()
        provenance[str(path)] = h
        return h

    def record(name):
        path = p / (name + ".json")
        digest(path)
        return json.loads(path.read_text())

    def weights(name):
        report = record(name)
        path = p / (name + ".npz")
        if digest(path) != report["payload_sha256"]:
            raise ValueError(f"Changed geometric weights: {path}")
        with np.load(path) as arrays:
            return report, dict(arrays)

    saved, tr = read_arrays(args.trajectory, provenance)
    vrep, vwork = weights("coupled-lower-crossing-distributed-mutual-functional-L256-20261118")
    srep, swork = weights("coupled-lower-crossing-native-self-functional-20261118")
    sheetwork, sheet = read_arrays(
        p / "coupled-crossing-sheet-l0-v070-q16-20261118.npz", provenance
    )
    rules = record("coupled-energy-observation-baseline-20261117")
    options = tr["options"]
    same_space = p / "coupled-refined-mass-step-20261118.parts/trajectory-012.json"
    if digest(same_space) != srep["sources_sha256"][str(same_space.relative_to(Path.cwd()))]:
        raise ValueError("Changed scalar-space definition.")
    gp = Path(tr["geometry"])
    gh = digest(gp)
    if not (
        gh
        == tr["provenance"][str(gp)]
        == vrep["geometry_sha256"]
        == srep["geometry_sha256"]
        == sheet["geometry_sha256"]
        and tr["current_basis"] == vrep["current_basis"]
        and options == json.loads(same_space.read_text())["options"]
        and srep["physical_patch"] == vrep["patch"]
        and rules["lower"] == srep["rule"]
    ):
        raise ValueError("The geometry, current and trace spaces must match the weights.")
    _, leg, lon, edges = vrep["patch"]
    width = vrep["width"]
    so = sheet["options"]
    if (leg, lon, edges, width) != (so["leg"], so["longitude"], so["edges"][1:3], so["width"]):
        raise ValueError("Mismatched sheet aperture.")
    vb = lon + width * np.array([-0.5, 0.5])
    geom = load_tube_geometry(gp)
    basis = CurrentBasis(geom, **tr["current_basis"])
    coords = basis.coordinates()
    if coords["m"] != so["fourier_order"]:
        raise ValueError("Mismatched sheet Fourier order.")
    w = 2 * coords["m"] + 1
    times = saved["times"]
    nt = len(times)
    amp = saved["amplitudes"]
    rates = np.column_stack((saved["amplitude_rates"], np.diff(amp, axis=1)))
    unit = tr["units"]["magnetic_scale_T"] * tr["units"]["reference_radius_m"] ** 2
    sheet_modes = (coords["regular"][-2 * w :] @ rates).reshape(2, w, -1)
    direct_sheet = unit * np.einsum("lm,lmf->f", sheetwork["native"][1].sum(0), sheet_modes)
    distributed = unit * vwork["distributed"].T @ rates
    mutual = np.zeros(rates.shape[1])
    for i, name in enumerate(("lower", "upper")):
        rule = rules[name]
        form = sphere_form(
            geom,
            upper=bool(i),
            degree=options[name + "_source"][-1],
            **{k: rule[k] for k in ("intervals", "m", "order", "longitudes")},
        )
        trace = total_scalar_trace(saved, options, form, upper=bool(i))
        trace = np.concatenate((trace[..., nt:], np.diff(trace[..., :nt], axis=-1)), axis=-1)
        if not i:
            own = unit * np.einsum("nm,nmf->f", swork["trace_work"][..., leg], trace)
        mutual += unit * np.einsum("nm,nmf->f", vwork[name + "_mutual"][..., -1], trace)
    magnetic = own + direct_sheet + distributed + mutual
    tab, dl, incidence, _ = patch_grid(geom, leg, edges, vb, observation_knots(options), order=24)
    dl = dl * incidence[:, 0, None]
    K, E, _ = boundary_fields(
        saved,
        options,
        tab,
        upper=False,
        field=igrf_snapshot(),
        drive_scale=tr["controls"]["drive_scale"],
    )
    voltage = unit * np.einsum("pc,pcf->f", dl, E[..., :nt])
    iu = unit / (MU0 * tr["units"]["reference_radius_m"])
    outflow = iu * np.einsum("pc,pcf->f", np.cross(dl, tab["points"] / INNER), K[..., :nt])
    inflow = iu * np.column_stack(
        [
            stable_current_flux(basis, a, geom, leg, edges, vb, radius=INNER, order=48)
            for a in amp.T
        ]
    )
    for f in (boundary_fields, total_scalar_trace, patch_grid, stable_current_flux):
        digest(Path(f.__code__.co_filename))
    digest(Path(__file__))
    result = dict(
        scope=__doc__,
        trajectory_sha256=tr["sha256"],
        directions=tr["dimension"],
        mass_degree=tr["controls"]["energy"]["poloidal"]["degree"],
        times_s=times.tolist(),
        patch=vrep["patch"],
        distributed_degrees=vrep["cuts"],
        magnetic_columns="Instantaneous V, then endpoint flux differences in Wb.",
        own_potential=own.tolist(),
        sheet=direct_sheet.tolist(),
        distributed=distributed.tolist(),
        mutual_potential=mutual.tolist(),
        magnetic=magnetic.tolist(),
        electric_V=voltage.tolist(),
        faraday_V=(magnetic[:, :nt] + voltage).tolist(),
        horizontal_outflow_A=outflow.tolist(),
        volume_sheet_flux_A=inflow.tolist(),
        current_defect_A=(outflow + inflow.sum(0)).tolist(),
        provenance=provenance,
        full_model_accepted=False,
    )
    args.output.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
