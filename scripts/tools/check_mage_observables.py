"""Measure finite-area sheet fields and analytic footprint jumps.

Read already re-solved nested histories, never refit or evolve them.
The C2 latitude windows are the validation contract's 2/5-degree bands;
longitude moments retain m=0..12. These are measurements of physical
components, not smoothing inserted into the model. Both totals and
their correction remain separate. Field-evaluation cutoffs must still
be qualified independently; this is not full G2/G3 acceptance.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis, SphericalGrid
from kompe.constants import MU0
from kompe.math import backend_context
from scripts.tools.check_current_boundary import prepare_current_boundary_field
from scripts.tools.check_gap_reconstruction import potential_trace_operators
from scripts.tools.check_mage_gap_history import footprint_electric_jumps
from scripts.tools.check_normal_trace import footprint_test_grid, sheet_electric_field
from scripts.tools.check_regional_traces import regional_potential_traces

from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis
from pynamit.simulation.electrodynamics.ionospheric_closure import conductance_to_resistance


def latitude_moments(grid, centres, width, max_order, evaluate, *, batch_size=128):
    """Integrate component fields against normalized C2/Fourier tests.

    evaluate(points) returns (component,point,*batch). Each moment
    divides by integral(abs(test)) dOmega, using the analytic longitude
    norm, not quadrature of abs(sin). Return component/band/phase/batch
    values and signed phases (nonnegative cosine, negative sine).
    Quadrature and streaming are explicit CPU diagnostic boundaries.
    """
    theta, phi = np.deg2rad(grid.theta), np.deg2rad(grid.phi)
    xi = (theta[None] - np.deg2rad(centres)[:, None]) / np.deg2rad(width)
    envelopes = np.where(abs(xi) < 1, (1 - xi**2) ** 3, 0)
    phases = np.r_[np.arange(max_order + 1), -np.arange(1, max_order + 1)]
    factors = np.where(
        phases[:, None] < 0, np.sin(abs(phases[:, None]) * phi), np.cos(phases[:, None] * phi)
    )
    norms = (envelopes @ grid.area_weights)[:, None] * np.where(phases == 0, 1, 2 / np.pi)
    if np.any(norms <= 0):
        raise ValueError("The quadrature must resolve every finite-area test.")
    result = None
    for first in range(0, grid.size, batch_size):
        part = slice(first, first + batch_size)
        active = np.flatnonzero(np.any(envelopes[:, part] != 0, axis=1))
        if not active.size:
            continue
        points = SphericalGrid(theta=grid.theta[part], phi=grid.phi[part])
        values = np.asarray(evaluate(points))
        if result is None:
            result = np.zeros((values.shape[0], len(centres), phases.size) + values.shape[2:])
        tests = envelopes[active, part, None] * factors[:, part].T[None]
        weights = tests * np.asarray(grid.area_weights[part])[None, :, None]
        result[:, active] += np.einsum("bpk,cp...->cbk...", weights, values, optimize=True)
    return result / norms.reshape((1,) + norms.shape + (1,) * (result.ndim - 3)), phases


def longitude_rms(moments, phases):
    """RMS of a measured latitude-average field from its real moments.

    Normalization by integral(abs(test)) means nonzero moments are
    pi/4 times their Fourier coefficients. This fixes the dimensional
    field scale for each component/band/total before comparisons.
    It is not relative accuracy of every small individual phase.
    """
    weight = np.where(np.asarray(phases) == 0, 1, 0.5 * (4 / np.pi) ** 2)
    return np.sqrt(np.einsum("k,cbk...->cb...", weight, moments**2))


def closed_indices(parent_degree, degree, cap_degree, phases, size):
    """Inject a nested closed-potential space, retaining every cap."""
    keep, start = [], 0
    for phase in phases:
        global_count = 1 if phase == 0 else 2
        keep.extend(range(start, start + global_count + degree + 1))
        cap = start + global_count + parent_degree + 1
        keep.extend(range(cap, cap + 2 * (cap_degree + 1)))
        start = cap + 2 * (cap_degree + 1)
    return np.r_[keep, np.arange(start, size)].astype(int)


def main():
    """Evaluate all saved refinements through one fixed field map."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("subspaces", type=Path, help="JSON plus NPZ from check_mage_subspaces.")
    parser.add_argument("--closed-checkpoints", type=Path, nargs="*", default=[])
    parser.add_argument("--orders", type=int, nargs="+", default=[16, 24, 32])
    parser.add_argument(
        "--normal-only",
        type=Path,
        metavar="PILOT",
        help="Refine only Br measurement quadrature, retaining this completed observer's frozen scales.",
    )
    parser.add_argument(
        "--frozen-scales", type=Path, help="Refine all fields using this pilot's unchanged scales."
    )
    parser.add_argument(
        "--centres",
        type=float,
        nargs="+",
        help="Refine these existing colatitude bands, plus both footprints.",
    )
    parser.add_argument(
        "--half-widths", type=float, nargs="+", default=[2.0, 5.0], choices=(2.0, 5.0)
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.normal_only is not None and args.frozen_scales is not None:
        parser.error("Supply the frozen pilot once.")
    frozen_path = args.normal_only or args.frozen_scales
    if args.centres is not None and frozen_path is None:
        parser.error("Selected bands must retain an existing pilot's scales.")
    if args.centres is not None and (
        len(set(args.centres)) != len(args.centres)
        or not np.all(np.isfinite(args.centres))
        or min(args.centres) < max(args.half_widths)
        or max(args.centres) > 180 - max(args.half_widths)
    ):
        parser.error("Use distinct finite band centres with their full support inside the sphere.")
    if len(args.orders) < 3 or min(args.orders) < 1 or np.any(np.diff(args.orders) <= 0):
        parser.error("Use at least three increasing positive diagnostic orders.")
    started = perf_counter()
    subspaces = json.loads(args.subspaces.read_text())
    checkpoint = Path(subspaces["checkpoint"])
    if (
        not subspaces["completed"]
        or hashlib.sha256(checkpoint.read_bytes()).hexdigest() != subspaces["checkpoint_sha256"]
    ):
        raise ValueError("Use a completed subspace study with its unchanged parent.")
    meta, s = subspaces["source_metadata"], subspaces["source_metadata"]["settings"]
    if s["conductance_contrast"][1] != 0:
        raise NotImplementedError("This Fourier-limited observer requires axisymmetric loads.")
    native = meta["native"]
    a, R, M = (native[k] for k in ("inner_radius_m", "outer_radius_m", "dipole_moment_T_m3"))
    D, C, m = s["inner_degree"], s["cap_degree"], meta["longitude_order"]
    if m > 12:
        raise NotImplementedError("Increase the measurement band before testing m > 12 fields.")
    key = f"{D}/"
    with np.load(checkpoint) as saved:
        Pu, Pv, times = saved[key + "Pu"], saved[key + "Pv"], saved["times"]
        inputs = {name: saved[name] for name in saved.files if name.startswith("input/")}
    currents = DipoleCurrentBasis(
        meta["current_degree"], m, inner_radius=a, outer_radius=R, dipole_moment=M
    )
    nu, nv, k, nj = Pu.shape[1], Pv.shape[1], currents.coefficient_count, len(currents.orders)
    g = s["grazing_order"]
    grazing = np.r_[np.arange(g + 1), -np.arange(1, g + 1)]
    names, histories, families = ["parent"], [], {}
    with np.load(args.subspaces.with_suffix(".npz")) as saved:
        histories.append(saved["original"])
        for family, rows in subspaces["levels"].items():
            families[family] = []
            for row in rows[:-1]:
                label = f"{family}/{row['degree']}"
                families[family].append(len(names))
                names.append(label)
                histories.append(saved[label + "/state"])
            families[family].append(0)
    if args.closed_checkpoints:
        families["closed"] = []
    sources = [checkpoint, args.subspaces, args.subspaces.with_suffix(".npz")]
    for path in args.closed_checkpoints:
        with np.load(path) as saved:
            other = json.loads(str(saved["assembly_metadata_json"]))
            degree = other["settings"]["inner_degree"]
            if not 0 <= degree < D or other["settings"]["cap_degree"] != C:
                raise ValueError("Use lower closed degrees with unchanged caps.")
            for name in (
                "native",
                "input_degree",
                "input_order",
                "model_assumptions",
                "sheet_conductance_S",
                "initialization",
            ):
                if other[name] != meta[name]:
                    raise ValueError(f"The closed refinement changed {name}.")
            if not np.array_equal(saved["times"], times) or any(
                not np.array_equal(saved[name], value) for name, value in inputs.items()
            ):
                raise ValueError("Closed refinements must retain the input arrays and clock.")
            ids = closed_indices(D, degree, C, currents.orders, histories[0].shape[0])
            un = ids.size - (histories[0].shape[0] - nu)
            if not np.array_equal(saved[f"{degree}/Pu"], Pu[:, ids[:un]]) or not np.array_equal(
                saved[f"{degree}/Pv"], Pv
            ):
                raise ValueError("The closed coordinates must be exactly nested in the parent.")
            values = np.zeros_like(histories[0])
            values[ids] = np.stack(
                [saved[f"{degree}/{n}"] for n in ("reference", "response")], axis=-1
            )
            families["closed"].append(len(names))
            names.append(f"closed/{degree}")
            histories.append(values)
        sources.append(path)
    if args.closed_checkpoints:
        if len(args.closed_checkpoints) < 2 or np.any(
            np.diff([int(names[i].split("/")[1]) for i in families["closed"]]) <= 0
        ):
            parser.error("Use at least two increasing lower closed degrees.")
        families["closed"].append(0)
    values = np.stack(histories, axis=1)
    shape = values.shape[1:]
    values = values.reshape(values.shape[0], -1)
    basis = SHBasis(s["continuation"], m)
    normal, _ = potential_trace_operators(basis, inner_radius=a, outer_radius=R)
    br = normal(np.stack((Pu @ values[:nu], Pv @ values[-nv:])))[0]
    _, gradient, _, jumps, _ = regional_potential_traces(
        SHBasis(max(1, m), m),
        D,
        cap_degree=C,
        inner_radius=a,
        outer_radius=R,
        energy_degree=max(1, m),
        quadrature_order=8,
        cap_coordinates=s["cap_coordinates"],
        closed_coordinates=s["closed_coordinates"],
    )
    conductances = [meta["sheet_conductance_S"][n] for n in ("reference", "response")]
    etaP, etaH = conductance_to_resistance(*np.asarray(conductances).T)
    etaP, etaH = (np.tile(v, values.shape[1] // 2) for v in (etaP, etaH))
    boundary = Path(meta["inner_boundary_refinement"]["table"])
    with np.load(boundary) as table:
        field_degree = int(table["degree"])
        field = prepare_current_boundary_field(
            currents,
            SHBasis(field_degree, m),
            table["tangential"],
            quadrature_order=meta["boundary_source_order"],
            grazing_orders=grazing,
            singularities=True,
            current_map=values[nu:-nv],
        )
    sources.append(boundary)

    def evaluate(points):
        normal_values = basis.scalar_evaluation_operator(points, persist=False)(br)[None]
        if args.normal_only is not None:
            return normal_values
        B = field(points, a).to_array()
        jump = B[1:] - gradient(points) @ values[:nu]
        K = np.stack((-jump[1], jump[0])) / MU0
        E = sheet_electric_field(points, K, M, etaP, etaH)
        E[..., 1::2] /= (1 + s["conductance_contrast"][0] * np.cos(np.deg2rad(points.theta)))[
            :, None
        ]
        return np.concatenate((K, E, normal_values), axis=0)

    phi = np.arange(0, 360, 2)
    jump = footprint_electric_jumps(
        np.einsum("hpn,ntsl->hptsl", jumps, values[:nu].reshape((nu,) + shape)).reshape(
            2, nj, -1, 2
        ),
        values[nu + k : nu + k + nj].reshape(nj, -1, 2),
        values[nu + k + nj : -nv].reshape(grazing.size, -1, 2),
        phases=currents.orders,
        grazing_orders=grazing,
        radius_ratio=a / R,
        dipole_moment=M,
        conductances=conductances,
        contrast=s["conductance_contrast"],
        phi=phi,
    ).reshape((2, phi.size) + shape)
    jump = np.concatenate((jump, jump[..., 1:] - jump[..., :1]), axis=-1)
    report = dict(
        completed=False,
        full_model_accepted=False,
        meaning=__doc__,
        histories=names,
        families=families,
        times_seconds=times.tolist(),
        states=["reference", "response", "correction"],
        fields=["K_theta", "K_phi", "E_theta", "E_phi", "B_r"],
        units=["A/m", "A/m", "V/m", "V/m", "T"],
        current_boundary_degree=field_degree,
        normal_degree=basis.max_degree,
        footprint_jump_max_abs_V_m=abs(jump).max(axis=(0, 1, 3)).tolist(),
        footprint_axes=["hemisphere", "longitude", "history", "time", "state"],
        phi_deg=phi.tolist(),
        checks=[],
        sources=[],
        diagnostic_quadrature=[],
        unqualified=[
            "current boundary cutoff",
            "normal continuation cutoff",
            "combined finer state space",
            "volume interfaces",
            "full model acceptance",
        ],
    )
    frozen = None
    if frozen_path is not None:
        frozen = json.loads(frozen_path.read_text())
        if not frozen["completed"] or any(
            frozen[name] != report[name]
            for name in (
                "histories",
                "families",
                "times_seconds",
                "states",
                "fields",
                "units",
                "normal_degree",
            )
        ):
            raise ValueError("Retain the frozen observer's histories and normal field map.")
        for source in sources:
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            if dict(path=str(source.resolve()), sha256=digest) not in frozen["sources"]:
                raise ValueError("Use the frozen observer's unchanged source histories.")
        report["frozen_scale_source"] = str(frozen_path)
        if args.normal_only is not None:
            report.update(fields=["B_r"], units=["T"])
            report["unqualified"].remove("current boundary cutoff")
        sources.extend([frozen_path, frozen_path.with_suffix(".npz")])
    arrays = dict(footprint_jump_V_m=jump, times=times)
    for width in args.half_widths:
        extra = np.arange(2, 180, 2) if args.centres is None else np.asarray(args.centres)
        extra = extra[(extra >= width) & (extra <= 180 - width)]
        theta_c = np.rad2deg(np.arcsin(np.sqrt(a / R)))
        centres = np.r_[theta_c, 180 - theta_c, extra]
        for order in args.orders:
            print("Evaluating width/order", width, order, flush=True)
            grid = footprint_test_grid(
                inner_radius=a,
                outer_radius=R,
                longitude_order=12,
                quadrature_order=order,
                band_half_width_degrees=width,
                extra_colatitudes=extra,
            )
            moments, phases = latitude_moments(grid, centres, width, 12, evaluate)
            moments = moments.reshape(moments.shape[:3] + shape)
            moments = np.concatenate((moments, moments[..., 1:] - moments[..., :1]), axis=-1)
            arrays[f"{width}/{order}"] = moments
            if order == args.orders[0]:
                scale = longitude_rms(moments[..., 0, :, :2], phases).max(axis=-2)
                scale = np.concatenate((scale, scale.max(axis=-1, keepdims=True)), axis=-1)
                if np.any(scale <= 0):
                    raise ValueError("A zero field requires an explicit dimensional budget.")
                arrays[f"{width}/scale"] = scale
                phase_scale = abs(moments[..., 0, :, :2]).max(axis=-2)
                # Axisymmetric loads preserve the native longitude band.
                # Above it the exact field is zero: use a declared total
                # field budget, not numerical roundoff as a denominator.
                phase_scale[:, :, abs(phases) > m] = scale[:, :, None, :2]
                phase_scale = np.concatenate(
                    (phase_scale, phase_scale.max(axis=-1, keepdims=True)), axis=-1
                )
                if np.any(phase_scale <= 0):
                    raise ValueError("A zero retained phase needs an explicit absolute budget.")
                if frozen is not None:
                    original = next(
                        row for row in frozen["checks"] if row["half_width_degrees"] == width
                    )
                    if (
                        any(c not in original["centres_deg"] for c in centres)
                        or original["phases"] != phases.tolist()
                    ):
                        raise ValueError("Keep the frozen test windows and Fourier moments.")
                    bands = [original["centres_deg"].index(c) for c in centres]
                    fields = slice(-1, None) if args.normal_only is not None else slice(None)
                    with np.load(frozen_path.with_suffix(".npz")) as saved:
                        scale = saved[f"{width}/scale"][fields][:, bands]
                        phase_scale = saved[f"{width}/phase_scale"][fields][:, bands]
                    arrays[f"{width}/scale"] = scale
                arrays[f"{width}/phase_scale"] = phase_scale
            row = dict(
                half_width_degrees=width,
                quadrature_order=order,
                centres_deg=centres.tolist(),
                phases=phases.tolist(),
                scale_meaning=(
                    "Unchanged scales from frozen_scale_source; no rescaling for this quadrature refinement."
                    if frozen is not None
                    else "Frozen first-rule parent peak longitudinal RMS per component/band/total; common absolute phase budget, not relative accuracy of a tiny mode."
                ),
                families={},
            )
            for family, ids in families.items():
                increments = np.diff(moments[..., ids, :, :], axis=3)
                fractions = abs(increments) / scale[:, :, None, None, None, :]
                phase_fractions = abs(increments) / phase_scale[:, :, :, None, None, :]
                worst = np.unravel_index(fractions.argmax(), fractions.shape)
                row["families"][family] = dict(
                    maximum_increment_fraction=float(fractions[worst]),
                    maximum_per_phase_increment_fraction=float(phase_fractions.max()),
                    all_increments_below_quarter_budget=bool(np.all(fractions <= 0.0025)),
                    all_per_phase_increments_below_quarter_budget=bool(
                        np.all(phase_fractions <= 0.0025)
                    ),
                    worst=dict(
                        field=report["fields"][worst[0]],
                        centre_deg=float(centres[worst[1]]),
                        phase=int(phases[worst[2]]),
                        to_history=names[ids[worst[3] + 1]],
                        time_index=int(worst[4]),
                        state=report["states"][worst[5]],
                    ),
                )
            report["checks"].append(row)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            print(
                "width/order",
                width,
                order,
                "seconds",
                perf_counter() - started,
                "increments",
                {k: v["maximum_increment_fraction"] for k, v in row["families"].items()},
                flush=True,
            )
        fine = [arrays[f"{width}/{order}"] for order in args.orders[-3:]]
        uncertainty = np.maximum(abs(fine[1] - fine[0]), abs(fine[2] - fine[1]))
        fractions = uncertainty / phase_scale[:, :, :, None, None, :]
        worst = np.unravel_index(fractions.argmax(), fractions.shape)
        report["diagnostic_quadrature"].append(
            dict(
                half_width_degrees=width,
                orders=args.orders[-3:],
                maximum_per_phase_uncertainty_fraction=float(fractions[worst]),
                all_below_equation_uncertainty_budget=bool(np.all(fractions <= 0.0001)),
                worst=dict(
                    field=report["fields"][worst[0]],
                    centre_deg=float(centres[worst[1]]),
                    phase=int(phases[worst[2]]),
                    history=names[worst[3]],
                    time_index=int(worst[4]),
                    state=report["states"][worst[5]],
                ),
            )
        )
    for path in sources:
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        report["sources"].append(dict(path=str(path.resolve()), sha256=digest))
    np.savez_compressed(args.output.with_suffix(".npz"), **arrays)
    report.update(completed=True, elapsed_seconds=perf_counter() - started)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with backend_context("numpy"):
        main()
