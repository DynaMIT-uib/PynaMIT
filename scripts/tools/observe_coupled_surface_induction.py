"""Independent sharp-patch Faraday rates and endpoint flux changes.

Use native own-boundary and separating-sheet fluxes on each sphere.
The geometry-only lower-sheet integrals are reused across trajectories.
Endpoint changes use saved states; voltages use the boundary laws on
the exact time means of this history. Never borrow another run's E.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from scripts.tools.check_coupled_flux_change import interval_means, mean_boundary_sources
from scripts.tools.observe_coupled_faraday import (
    CurrentBasis,
    boundary_fields,
    igrf_snapshot,
    load_tube_geometry,
    map_upper,
    observation_knots,
    patch_grid,
    read_arrays,
)
from scripts.tools.observe_sheet_patch_flux import sheet_patch_flux


def mean_sources(run, saved, report, geometry, field, provenance):
    """Evaluate this trajectory's loads on exact interval means."""
    manifest = run.parent / "inputs.json"
    provenance[str(manifest)] = hashlib.sha256(manifest.read_bytes()).hexdigest()
    seed_path = Path(json.loads(manifest.read_text())["solve"]).with_suffix(".npz")
    seed, info = read_arrays(seed_path, provenance)
    if report["provenance"][str(seed_path)] != info["sha256"]:
        raise ValueError("Changed steady state.")
    columns = [
        read_arrays(run.parent / f"direction-{j:03d}.npz", provenance)[0]
        for j in range(1, report["dimension"] + 1)
    ]
    V, H, W = (np.column_stack([col[key] for col in columns]) for key in ("V", "HV", "WV"))
    gamma = report["controls"]["drive_scale"]
    scale = seed["scale"]
    G = -solve(V.T @ H, V.T @ W)
    z0 = (V * scale[:, None]).T @ (scale * ((1 - gamma) * seed["state"]))
    ends, means = interval_means(G, z0, saved["times"])
    initial = gamma * seed["state"][:, None]
    error = np.linalg.norm(
        scale[:, None] * (initial + V @ ends - saved["state"]), axis=0
    ) / np.linalg.norm(scale[:, None] * saved["state"], axis=0)
    if error.max() > 1e-9:
        raise ArithmeticError("The projected exponential did not replay the saved states.")
    x = np.column_stack((saved["state"][:, 0], initial + V @ means))
    dx = np.column_stack((saved["rate"][:, 0], V @ (G @ means)))
    del V, H, W, columns
    native, errors = mean_boundary_sources(saved, report, x, dx, geometry, field, provenance)
    return native, error, errors


def main():
    """Compare electric circulation and magnetic flux on every patch."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--faraday", type=Path, required=True)
    parser.add_argument("--surface-bands", type=Path, required=True)
    parser.add_argument("--lower-sheet-weights", nargs="+", type=Path, required=True)
    parser.add_argument(
        "--upper-rule",
        nargs=3,
        type=int,
        default=[64, 192, 2304],
        metavar=("CONTOUR", "ALONG", "LONGITUDES"),
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix != ".json" or min(args.upper_rule) < 2:
        parser.error("Choose a new JSON result and a positive upper-sheet rule.")
    provenance = {}

    def digest(path):
        with path.open("rb") as f:
            provenance[str(path)] = hashlib.file_digest(f, "sha256").hexdigest()
        return provenance[str(path)]

    def read(path):
        digest(path)
        return json.loads(path.read_text())

    phys, observed = read(args.faraday), read(args.surface_bands)
    run = Path(phys["options"]["trajectory"])
    saved, tr = read_arrays(run, provenance)
    gp = Path(tr["geometry"])
    gh = digest(gp)
    if not (
        tr["sha256"] == phys["trajectory_sha256"] == observed["trajectory_sha256"]
        and gh == tr["provenance"][str(gp)] == phys["provenance"][str(gp)]
        and phys["magnetic_sha256"] in {v["sha256"] for v in observed["fields"]}
    ):
        raise ValueError("Geometry, trajectory and magnetic observations must match.")
    times = saved["times"]
    nt = len(times)
    np.testing.assert_array_equal(times, observed["times_s"])
    cuts = [f["degree"] for f in observed["fields"]]
    opt = phys["options"]
    width = opt["longitude_width"]
    unit = tr["units"]["reference_radius_m"] ** 2 * tr["units"]["magnetic_scale_T"]
    geo, field = load_tube_geometry(gp), igrf_snapshot()
    basis = CurrentBasis(geo, **tr["current_basis"]).coordinates()
    m = basis["m"]
    w = 2 * m + 1
    amplitudes = np.column_stack((saved["amplitude_rates"], np.diff(saved["amplitudes"], axis=1)))
    modes = (basis["regular"][-2 * w :] @ amplitudes).reshape(2, w, -1)

    def key(r):
        return r["upper"], r["leg"], r["longitude"], tuple(r["apex_bounds"])

    sources = {key(r): r for r in observed["rows"]}
    native_sheet = {}
    for path in args.lower_sheet_weights:
        rule = read(path)
        o = rule["options"]
        data = path.with_suffix(".npz")
        if not (
            rule["geometry_sha256"] == gh
            and digest(data) == rule["sha256"]
            and o["fourier_order"] == m
            and o["width"] == width
        ):
            raise ValueError("Lower sheet weights do not describe these paths and currents.")
        with np.load(data) as a:
            direct = np.einsum("cslm,lmf->cf", a["native"], modes)
            finite = np.einsum(
                "cdlm,lmf->cdf", a["finite"][:, [o["degrees"].index(d) for d in cuts]], modes
            )
        for k in sources:
            if k[:3] == (False, o["leg"], o["longitude"]):
                start, stop = map(o["edges"].index, k[-1])
                if k in native_sheet:
                    raise ValueError("Duplicate lower strip.")
                native_sheet[k] = unit * (
                    direct[start:stop, None].sum(0) - finite[start:stop].sum(0)
                )
    upper = [k for k in sources if k[0]]
    direct, finite = sheet_patch_flux(geo, m, modes, upper, width, cuts, args.upper_rule)
    native_sheet.update(zip(upper, unit * (direct.sum(1)[:, None] - finite), strict=True))
    if native_sheet.keys() != sources.keys():
        raise ValueError("Missing physical sheet-flux patches.")

    native, replay, source_errors = mean_sources(run, saved, tr, geo, field, provenance)
    drive = np.r_[1.0, np.full(nt - 1, tr["controls"]["drive_scale"])]
    knots = observation_knots(tr["options"])
    edges = np.array(sorted({e for *_, bounds in sources for e in bounds}))
    order, flux_order = max(opt["orders"]), max(opt["flux_orders"])
    reference = {
        key(r): r for r in phys["patches"] if r["order"] == order and r["flux_order"] == flux_order
    }
    rows = []
    for lon in opt["longitudes"]:
        for leg in (0, 1):
            tab, dl, inc, cells = patch_grid(
                geo, leg, edges, (lon - width / 2, lon + width / 2), knots, order=order
            )
            for side in (False, True):
                keep = tab["region"] == 1 if side else np.ones(len(dl), dtype=bool)
                t, d = {k: v[keep] for k, v in tab.items()}, dl[keep]
                if side:
                    t, d = map_upper(geo, t, d)
                E = boundary_fields(
                    native, tr["options"], t, upper=side, field=field, drive_scale=drive
                )[1]
                voltage = unit * (inc[keep].T @ np.einsum("pc,pcf->pf", d, E[..., :nt]))
                for j, (i, k) in enumerate(cells):
                    aperture = side, leg, lon, (edges[i], edges[k])
                    if aperture not in sources:
                        continue
                    r = sources[aperture]
                    ref = reference[aperture]
                    np.testing.assert_allclose(
                        voltage[j, 0], ref["reference_defect_V"], atol=1e-9, rtol=0
                    )
                    electric = np.r_[r["electric_circulation_V"], np.diff(times) * voltage[j, 1:]]
                    bands = []
                    for c, degree in enumerate(cuts):
                        area = max(
                            (s for s in r["samples"] if s["degree"] == degree),
                            key=lambda s: s["area_order"],
                        )
                        finite_flux = np.array(area["magnetic_flux_with_native_self"])
                        if len(finite_flux) != 2 * nt - 1:
                            raise ValueError("Native magnetic endpoint fluxes are required.")
                        magnetic = finite_flux + native_sheet[aperture][c]
                        bands.append(
                            dict(
                                degree=degree,
                                magnetic=magnetic.tolist(),
                                defect=(magnetic + electric).tolist(),
                            )
                        )
                    rows.append(
                        dict(
                            patch=aperture,
                            electric=electric.tolist(),
                            bands=bands,
                            current_defect_A=ref["current_defect_A"],
                            current_rate_defect_A_per_s=ref["current_rate_defect_A_per_s"],
                        )
                    )
    if len(rows) != len(sources):
        raise ValueError("Not every surface patch was observed.")
    for f in (
        interval_means,
        mean_boundary_sources,
        boundary_fields,
        patch_grid,
        sheet_patch_flux,
    ):
        digest(Path(f.__code__.co_filename))
    digest(Path(__file__))
    result = dict(
        scope=__doc__,
        trajectory_sha256=tr["sha256"],
        times_s=times.tolist(),
        degrees=cuts,
        upper_rule=args.upper_rule,
        columns="Four instantaneous V then three finite-interval Wb for the standard four-time benchmark. In general len(times) rates followed by len(times)-1 intervals.",
        endpoint_replay_relative=replay.tolist(),
        mean_source_replay=source_errors,
        rows=rows,
        provenance=provenance,
        full_model_accepted=False,
    )
    args.output.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
