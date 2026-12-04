"""Locate upper curl with compact physical tests, without a Hodge fit.

Replay one immutable state and its saved fixed-current potential
corrections. Test curl(E) on smooth compact patches in the field-line
angle, resolving longitude by Fourier modes. These are independent weak
equations, not fitted corrections or pointwise derivative estimates.
The original source quadrature stays fixed and is not certified here.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from closed_hodge_check import dual_vectors
from experiments.igrf.boundary_geometry import potential_boundary_modes, upper_potential_traces
from experiments.igrf.boundary_work import upper_work_factor
from kompe.constants import MU0
from lower_work_fields import digest
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_tube_field import load_tube_geometry, tube_jacobian
from steady_check import OUTER, boundary_electric, chart_quadrature, igrf_snapshot
from upper_hodge_check import factor_electric
from upper_nested_control import radial_extension


def compact_gradient(angle, longitude, dual, left, right, order, sine):
    """Gradient of a C2 compact bump times a longitude Fourier mode."""
    z = (2 * angle - left - right) / (right - left)
    inside = abs(z) < 1
    b = np.where(inside, (1 - z**2) ** 3, 0)
    da = np.where(inside, -12 * z * (1 - z**2) ** 2 / (right - left), 0)
    f = np.sin(order * longitude) if sine else np.cos(order * longitude)
    df = order * np.cos(order * longitude) if sine else -order * np.sin(order * longitude)
    return dual[:, 0] * (da * f)[:, None] + dual[:, 1] * (b * df)[:, None]


def main():
    """Locate independent curl and objective changes on one field."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extension", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Preserve previous evidence; choose a fresh output.")
    extension = json.loads(args.extension.read_text())
    if not extension["options"]["radial_only"] or extension["options"].get("manufactured", False):
        parser.error("This control observes an actual-state radial extension.")
    iterate = Path(extension["options"]["iterate"])
    observed = json.loads(iterate.read_text())
    prep = Path(observed["options"]["preparation"])
    factors = Path(observed["options"]["upper_work"])
    geometry_path = Path(json.loads(prep.read_text())["geometry"])
    paths = [
        args.extension,
        args.extension.with_suffix(".npz"),
        iterate,
        iterate.with_suffix(".npz"),
        prep,
        prep.with_suffix(".npz"),
        geometry_path,
        factors / "inputs.json",
        factors / "upper-indices.npz",
        Path(__file__),
    ]
    paths += [
        Path(f.__code__.co_filename)
        for f in (
            potential_boundary_modes,
            radial_extension,
            boundary_electric,
            factor_electric,
            tube_jacobian,
            chart_quadrature,
            dual_vectors,
            upper_work_factor,
        )
    ]
    provenance = {str(p): digest(p) for p in paths}
    for path in paths[:9]:
        if path in (args.extension, args.extension.with_suffix(".npz")):
            continue
        expected = (
            observed["arrays_sha256"]
            if path == iterate.with_suffix(".npz")
            else extension["provenance"].get(str(path), observed["provenance"].get(str(path)))
        )
        if provenance[str(path)] != expected:
            raise ValueError(f"Changed input: {path}")
    if provenance[str(args.extension.with_suffix(".npz"))] != extension["arrays_sha256"]:
        raise ValueError("Changed potential corrections.")
    with np.load(prep.with_suffix(".npz")) as saved:
        trial = {k.removeprefix("trial_"): saved[k] for k in saved.files if k.startswith("trial_")}
    with np.load(iterate.with_suffix(".npz")) as saved:
        state = saved["states"][:, 1]
    with np.load(args.extension.with_suffix(".npz")) as saved:
        correction = dict(saved)
    with np.load(factors / "upper-indices.npz") as saved:
        indices = saved["indices"]
    degrees = extension["options"]["degrees"]
    rule = json.loads((factors / "inputs.json").read_text())["upper_rule"]
    geometry, field = load_tube_geometry(geometry_path), igrf_snapshot()
    table = chart_quadrature(
        geometry, "upper", order=rule[0], longitudes=rule[1], coordinate="endpoint_mu"
    )
    _, membership = np.unique(table["labels"][:, 1], return_inverse=True)
    old = np.column_stack([correction[f"old_delta_{d}"] for d in degrees])
    first = int(trial["upper_interface_radial_degree"]) + 2
    longitude = extension["options"]["longitude"]
    labels = np.tile(np.arange(first, max(degrees) + 1), 2 * (2 * longitude + 1))
    extra = np.zeros((len(labels), len(degrees)))
    for j, degree in enumerate(degrees):
        extra[labels <= degree, j] = correction[f"extra_coefficients_{degree}"]
    electric = np.empty((len(table["points"]), 3, len(degrees) + 1))
    work = np.zeros(len(degrees) + 1)
    sample_work = np.zeros((3, len(degrees)))
    physical_work = np.zeros_like(sample_work)
    mismatch = np.zeros(len(degrees))
    baseline = np.zeros(3)
    associations = []
    potential = int(trial["upper_interface_start"]) + np.arange(old.shape[0])
    columns = np.searchsorted(indices, potential)
    np.testing.assert_array_equal(indices[columns], potential)
    for j in range(rule[1]):
        path = factors / f"upper-{j:03d}.npy"
        provenance[str(path)] = digest(path)
        if provenance[str(path)] != observed["provenance"][str(path)]:
            raise ValueError("Changed sample factor.")
        take = membership == j
        local = {k: v[take] for k, v in table.items()}
        x, W = local["points"], local["weights"]
        B0 = field(x)[0]
        mag = np.linalg.norm(B0, axis=1)
        rate = (
            MAGNETIC_SCALE_T
            * mag
            / np.sqrt(MU0 * 2e-18 + (MAGNETIC_SCALE_T * mag / 1e6) ** 2)
            / REFERENCE_RADIUS_M
        )
        F = np.load(path, mmap_mode="r")
        y = (F[:, :-1] @ state[indices] + F[:, -1]).reshape(len(x), 3, 1)
        E0 = factor_electric(x / OUTER, B0 / mag[:, None], rate, W, y)
        amplitudes = np.column_stack((state[potential], old))
        all_B = potential_boundary_modes(
            trial, geometry, local, trial["projection"], lower=False, amplitudes=amplitudes
        )
        B = all_B[..., 1:].copy()
        gradient = radial_extension(geometry, local, first, max(degrees), longitude)
        B += gradient @ extra
        g, dE, _ = boundary_electric(field, x, B)
        G, _ = upper_work_factor(
            x / OUTER,
            B0 / mag[:, None],
            rate,
            W,
            -np.cross(x[:, :, None] / OUTER, gradient, axis=1),
            np.zeros_like(x),
        )
        physical, _ = upper_work_factor(x / OUTER, B0 / mag[:, None], rate, W, g, np.zeros_like(x))
        sampled = F[:, columns] @ old + G @ extra
        old_physical, _ = upper_work_factor(
            x / OUTER,
            B0 / mag[:, None],
            rate,
            W,
            -np.cross(x[:, :, None] / OUTER, all_B[..., :1], axis=1),
            np.zeros_like(x),
        )
        old_sampled = F[:, columns] @ state[potential]
        error = old_physical[:, 0] - old_sampled
        error_E = factor_electric(
            x / OUTER, B0 / mag[:, None], rate, W, error.reshape(len(x), 3, 1)
        )
        baseline += [
            error @ error,
            old_sampled @ old_sampled,
            np.einsum("pci,pci,p->", error_E, error_E, W),
        ]
        if j in (0, rule[1] // 4, rule[1] // 2, 3 * rule[1] // 4):
            raw_G = upper_potential_traces(trial, geometry, local)[1]
            C = trial["upper_potential_coordinates"]
            separate = (raw_G @ C) @ amplitudes
            raw_contracted = raw_G @ (C @ amplitudes)
            new_factor, _ = upper_work_factor(
                x / OUTER,
                B0 / mag[:, None],
                rate,
                W,
                -np.cross(x[:, :, None] / OUTER, raw_G @ C, axis=1),
                np.zeros_like(x),
            )
            actual = F[:, columns] @ amplitudes
            new = new_factor @ amplitudes
            associations.append(
                dict(
                    longitude_index=j,
                    factor_reassembly_relative=float(
                        np.linalg.norm(new_factor - F[:, columns]) / np.linalg.norm(new_factor)
                    ),
                    contracted_factor_difference=np.linalg.norm(actual - new, axis=0).tolist(),
                    magnetic_associativity_difference=np.linalg.norm(
                        (separate - raw_contracted).reshape(-1, len(degrees) + 1), axis=0
                    ).tolist(),
                )
            )
        for action, sums in ((sampled, sample_work), (physical, physical_work)):
            sums[0] += np.sum(action**2, axis=0)
            sums[1] += action.T @ y.ravel()
            sums[2] += np.einsum("pk,pk->k", action, y.reshape(-1, 1) + action)
        mismatch += np.sum((physical - sampled) ** 2, axis=0)
        electric[take] = np.concatenate((E0, E0 + dE), axis=-1)
        # Avoid subtraction of nearly equal total powers.
        work[1:] += 2 * np.einsum("pci,pc,p->i", g, E0[..., 0], W)
        work[1:] += np.einsum("pci,pci,p->i", g, dE, W)
    rows, unit = [], MAGNETIC_SCALE_T * REFERENCE_RADIUS_M**2
    windows = [
        (0, 0.04),
        (0.02, 0.10),
        (0.05, 0.20),
        (0.10, 0.35),
        (0.25, 0.65),
        (0.5, 1.0),
        (0.85, 1.35),
        (1.2, np.pi / 2),
    ]
    for leg in (0, 1):
        take = table["leg"] == leg
        a, v = table["labels"][take, :2].T
        _, J = tube_jacobian(geometry["cap"], table["labels"][take])
        dual, _ = dual_vectors(J[:, :2, leg])
        n, W, E = table["points"][take] / OUTER, table["weights"][take], electric[take]
        for left, right in windows:
            moments = []
            for order in range(33):
                for sine in range(1 + int(order > 0)):
                    G = compact_gradient(a, v, dual, left, right, order, sine)
                    norm = np.sqrt(np.einsum("pc,pc,p->", G, G, W))
                    load = -np.cross(n, G)
                    values = np.einsum("pc,pci,p->i", load, E, W) / norm * unit
                    moments.append((order, sine, values))
            values = np.array([r[2] for r in moments])
            peak = np.argmax(abs(values), axis=0)
            band = (a >= left) & (a <= right)
            norm = np.sqrt(np.einsum("pci,pci,p->i", E[band], E[band], W[band])) * unit
            rows.append(
                dict(
                    leg=leg,
                    angle_window=[left, right],
                    peak_curl_V=np.max(abs(values), axis=0).tolist(),
                    peak_order=[moments[k][0:2] for k in peak],
                    electric_norm_V=norm.tolist(),
                )
            )
    if any(digest(Path(p)) != value for p, value in provenance.items()):
        raise ValueError("Changed immutable input.")
    np.savez_compressed(args.output.with_suffix(".npz"), electric=electric)
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        states=["seed", *degrees],
        source_rule=rule,
        objective_change=work.tolist(),
        sample_dissipation_linearwork_stationarity=sample_work.tolist(),
        physical_dissipation_linearwork_stationarity=physical_work.tolist(),
        physical_factor_difference_relative=np.sqrt(mismatch / sample_work[0]).tolist(),
        baseline_factor_difference_relative=float(np.sqrt(baseline[0] / baseline[1])),
        baseline_electric_difference_norm_V=float(np.sqrt(baseline[2]) * unit),
        matrix_associativity=associations,
        compact_test_quadrature_accepted=False,
        records=rows,
        provenance=provenance,
        arrays_sha256=digest(args.output.with_suffix(".npz")),
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "provenance"}, indent=2))


if __name__ == "__main__":
    main()
