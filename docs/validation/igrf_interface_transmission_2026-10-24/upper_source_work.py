"""Evaluate complete upper work through source-adjoint Hodge solves.

For g=-n cross b and E=grad(chi)+n cross grad(eta),
    (g,E) = -(div g,chi) -(curl g,eta).
The CF current contributes its transported volume and sheet-line flux.
The prescribed transmission potential contributes a second line source.
Free magnetic potentials U contribute -integral grad(U).grad(eta).
All current/potential coupling remains; no conservative electric field
is removed from the physical solution. The physical boundary action
uses matching current and electric inverse spaces. Its Hodge and
quadrature errors remain separate from physical trial-space errors.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from closed_hodge_check import dual_vectors, fourier, splines, surface_poisson
from experiments.igrf.boundary_geometry import upper_potential_traces
from experiments.igrf.boundary_work import upper_work_factor
from kompe.constants import MU0
from kompe.math import as_linear_map
from lower_work_fields import digest
from numpy.polynomial.legendre import legvander
from scipy.special import roots_legendre
from scripts.tools.check_igrf_boundary_field import current_flux_density
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_tube_field import load_tube_geometry, tube_jacobian
from steady_check import OUTER, boundary_electric, chart_quadrature, igrf_snapshot
from upper_chart_hodge import CHARTS, chart_samples
from upper_current_integrity import grazing_line_sources
from upper_hodge_check import factor_electric


def upper_source_work(h, geometry, potentials, rule, *, degree=3, potential_work=None):
    """Pair all upper tests, including the sheet transmission source.

    Rule is (Hodge intervals, Fourier order, longitudes, Gauss order).
    Hodge arrays contain all CF fields followed by all DF fields.
    Split every Hodge knot and integrate raw moments before applying
    coordinate maps. Closed currents and lower potentials have no upper
    load. The magnetic trial is unchanged by this dual evaluation.
    If supplied, potential_work contains directly integrated raw
    potential tests. This avoids projecting those tests through the
    electric Hodge space when evaluating a physical boundary action.
    """
    intervals, m, nv, order = rule
    basis = splines(intervals, degree)
    n, fields = len(basis.c) - 1, potentials.shape[-1] // 2
    if potentials.shape != (2 * n + 1, 2 * m + 1, 2 * fields):
        raise ValueError("Supply paired upper Hodge scalars on the stated grid.")
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    C = as_linear_map(trial["upper_potential_coordinates"])
    P, M = int(h["current_degree"]), int(h["current_longitude_degree"])
    width, size = 2 * M + 1, (P + 1) * (2 * M + 1)
    cf_raw = np.zeros((3 * size + 2 * width, fields + 1))
    df_raw = np.zeros_like(cf_raw)
    potential_raw = np.zeros((C.shape[0], fields)) if potential_work is None else potential_work
    integral, area = np.zeros(2 * fields), 0.0
    edges = np.unique(basis.t)
    z, w = roots_legendre(order)
    mid, half = (edges[1:] + edges[:-1]) / 2, np.diff(edges) / 2
    q = (mid[:, None] + half[:, None] * z).ravel()
    angle, wa = q * np.pi / 2, (half[:, None] * w).ravel() * np.pi / 2
    v, dv = np.arange(nv) * 2 * np.pi / nv, 2 * np.pi / nv
    V, Vv = fourier(v, m)
    for patch, (_, leg) in enumerate(CHARTS):
        block = potentials[patch * n : (patch + 1) * n + 1]
        if patch == 0:
            block = block[::-1]
        values = np.einsum("qi,imf,vm->qvf", basis(q), block, V, optimize=True)
        if potential_work is None:
            da = np.einsum("qi,imf,vm->qvf", basis(q, nu=1) * (2 / np.pi), block, V, optimize=True)
            dv_values = np.einsum("qi,imf,vm->qvf", basis(q), block, Vv, optimize=True)
        for start in range(0, len(q), 4):
            stop = min(start + 4, len(q))
            a = angle[start:stop]
            labels = np.column_stack((np.repeat(a, nv), np.tile(v, len(a)), np.zeros(len(a) * nv)))
            x, J = tube_jacobian(geometry["cap"], labels)
            jac = J[:, :2, leg]
            dual, measure = dual_vectors(jac)
            W = measure * np.repeat(wa[start:stop], nv) * dv
            value = values[start:stop].reshape(-1, 2 * fields)
            integral += W @ value
            area += W.sum()
            table = dict(
                points=x[:, leg],
                labels=labels,
                leg=np.full(len(labels), leg),
                region=np.ones(len(labels), dtype=int),
                surface_jacobian=jac,
                weights=W,
            )
            if potential_work is None:
                derivative_a = da[start:stop].reshape(-1, 2 * fields)[:, fields:]
                derivative_v = dv_values[start:stop].reshape(-1, 2 * fields)[:, fields:]
                stream_gradient = dual[:, 0, :, None] * derivative_a[:, None]
                stream_gradient += dual[:, 1, :, None] * derivative_v[:, None]
                G = upper_potential_traces(trial, geometry, table)[1]
                potential_raw -= G.reshape(-1, C.shape[0]).T @ (
                    W[:, None, None] * stream_gradient
                ).reshape(-1, fields)
            profile = current_flux_density(
                geometry["cap"]["boundaries"][OUTER],
                labels[:, 0],
                labels[:, 1],
                radial_degree=0,
                longitude_degree=M,
                cap_profile="grazing",
            )
            cf = np.concatenate(
                (values[start:stop, :, :fields], np.ones((len(a), nv, 1))), axis=-1
            )
            moments = np.einsum("qvm,qvf->qmf", profile.reshape(len(a), nv, width), cf)
            polynomial = legvander(2 * np.sin(a) - 1, P)
            cf_raw[(1 + leg) * size : (2 + leg) * size] -= (
                (1 - 2 * leg)
                * dv
                * np.einsum("qp,qmf,q->pmf", polynomial, moments, wa[start:stop]).reshape(
                    size, fields + 1
                )
            )
    mean_cf, mean_df = np.split(integral / area, 2)
    _, line_cf, line_df = grazing_line_sources(geometry, M, nv)
    trace = V @ potentials[n]
    cf = np.column_stack((trace[:, :fields], np.ones(nv)))
    df = np.column_stack((trace[:, fields:], np.ones(nv)))
    for leg in (0, 1):
        rows = slice(3 * size + leg * width, 3 * size + (leg + 1) * width)
        cf_raw[rows] = -(1 - 2 * leg) * line_cf.T @ cf
        df_raw[rows] = -(1 - 2 * leg) * line_df.T @ df
    for raw, mean in ((cf_raw, mean_cf), (df_raw, mean_df)):
        raw[:, :-1] -= raw[:, -1, None] * mean
    lower = int(trial["upper_interface_start"])
    first = lower + C.shape[1]
    work = np.zeros((len(h["steady"]), fields))
    work[lower:first] = C.adjoint() @ potential_raw
    coordinates = h["current_amplitudes"]
    work[first : first + coordinates.shape[1]] = coordinates.T @ (cf_raw[:, :-1] + df_raw[:, :-1])
    return work, dict(
        mean_cf=mean_cf,
        mean_df=mean_df,
        potential_raw=potential_raw,
        current_cf_raw=cf_raw,
        current_df_raw=df_raw,
        current_net_flux=-coordinates.T @ cf_raw[:, -1],
    )


def upper_boundary_work(h, geometry, states, rule, *, degree=3, driven=True):
    """Apply the upper load through the same current inverse and dual.

    Reconstruct g_current from transported volume and sheet sources;
    add -n cross grad(U), then apply E=Zg+drive. Free-potential tests
    pair with E directly. Current tests use the exact adjoint of the
    discrete Poisson inverse, including both sheet line measures.
    The resulting work and boundary power describe one operator;
    no old sample factor or additional physical state is introduced.
    """
    from circuit_sheet_work import chart_gradients
    from upper_current_poisson import current_potentials

    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    coordinates = as_linear_map(trial["upper_potential_coordinates"])
    if "upper_spline_intervals" in trial and rule[0] % int(trial["upper_spline_intervals"]):
        raise ValueError(
            "Upper work panels must split every potential knot: use a multiple of its interval count."
        )
    lower = int(trial["upper_interface_start"])
    first = lower + coordinates.shape[1]
    current_coordinates = h["current_amplitudes"]
    raw = current_coordinates @ states[first : first + current_coordinates.shape[1]]
    C, charge, rows = current_potentials(
        geometry,
        raw,
        int(h["current_degree"]),
        int(h["current_longitude_degree"]),
        rule,
        spline_degree=degree,
    )
    k, m, nv, _ = rule
    basis = splines(k, degree)
    v = np.arange(nv) * 2 * np.pi / nv
    V, Vv = fourier(v, m)
    amplitudes = coordinates @ states[lower:first]
    potential_work = np.zeros_like(amplitudes)
    loss, forcing_power = np.zeros((2, states.shape[1]))
    field = igrf_snapshot()

    def electric_samples():
        for chart, q, dual, n, W, _ in rows:
            gradients = chart_gradients(C, chart, basis, q, dual, V, Vv, charts=CHARTS)
            cf, stream = np.split(gradients, 2, axis=-1)
            current = -cf - np.cross(n[..., None], stream, axis=1)
            table = dict(
                points=OUTER * n,
                labels=np.column_stack((np.full(nv, q * np.pi / 2), v, np.zeros(nv))),
                leg=np.full(nv, chart[1]),
                region=np.ones(nv, dtype=int),
            )
            G = upper_potential_traces(trial, geometry, table)[1]
            B = np.cross(n[..., None], current, axis=1) + G @ amplitudes
            g, homogeneous, drive = boundary_electric(field, table["points"], B)
            E = homogeneous + drive[..., None] if driven else homogeneous
            potential_work[:] += G.reshape(-1, coordinates.shape[0]).T @ (
                np.cross(n[..., None], E, axis=1) * W[:, None, None]
            ).reshape(-1, states.shape[1])
            loss[:] += np.einsum("pcf,pcf,p->f", g, homogeneous, W)
            if driven:
                forcing_power[:] += np.einsum("pcf,pc,p->f", g, drive, W)
            yield chart, q, dual, n, W, E

    electric = surface_poisson(
        electric_samples(), *rule[:3], source="electric", charts=CHARTS, degree=degree
    )
    work, _ = upper_source_work(
        h, geometry, electric, rule, degree=degree, potential_work=potential_work
    )
    return work, loss, forcing_power, electric, charge


def main():
    """Compare complete source work and immutable sampled work."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterate", type=Path, required=True)
    parser.add_argument("--intervals", type=int, nargs="+", default=[96, 128])
    parser.add_argument("--quadrature", type=int, default=6)
    parser.add_argument(
        "--bilinear-controls",
        action="store_true",
        help="Separate homogeneous potential/current/change fields and the affine drive.",
    )
    parser.add_argument(
        "--electric-rule",
        type=int,
        nargs=2,
        default=[56, 12],
        metavar=("FOURIER_ORDER", "INTERPOLATION_POINTS"),
        help="Control the fresh decomposition of the bilinear test fields.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--reconstructed-current",
        type=Path,
        help="Use the independent current inverse from upper_current_poisson; keep all coefficients.",
    )
    args = parser.parse_args()
    if args.reconstructed_current and not args.bilinear_controls:
        parser.error("The reconstruction check requires separate bilinear controls.")
    m, interpolation = args.electric_rule
    if not args.bilinear_controls and args.electric_rule != [56, 12]:
        parser.error("Frozen Hodge arrays have the original electric rule.")
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Preserve evidence; choose a fresh output.")
    observed = json.loads(args.iterate.read_text())
    prep = Path(observed["options"]["preparation"])
    factors = Path(observed["options"]["upper_work"])
    geometry_path = Path(json.loads(prep.read_text())["geometry"])
    paths = [
        args.iterate,
        args.iterate.with_suffix(".npz"),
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
            upper_potential_traces,
            dual_vectors,
            fourier,
            splines,
            current_flux_density,
            load_tube_geometry,
            tube_jacobian,
            grazing_line_sources,
            surface_poisson,
            chart_quadrature,
            chart_samples,
            factor_electric,
            igrf_snapshot,
            upper_work_factor,
        )
    ]
    provenance = {str(p): digest(p) for p in paths}
    if provenance[str(args.iterate.with_suffix(".npz"))] != observed["arrays_sha256"]:
        raise ValueError("Changed frozen state.")
    for p in paths[2:7]:
        if provenance[str(p)] != observed["provenance"][str(p)]:
            raise ValueError(f"Changed numerical input: {p}")
    with np.load(prep.with_suffix(".npz")) as saved:
        h = {
            k: saved[k]
            for k in saved.files
            if k.startswith("trial_upper_")
            or k in ("steady", "current_amplitudes", "current_degree", "current_longitude_degree")
        }
    with np.load(args.iterate.with_suffix(".npz")) as saved:
        states = saved["states"]
        potentials = {}
        count = states.shape[1]
        for k in () if args.bilinear_controls else args.intervals:
            value = saved[f"upper_hodge_k{k}"]
            if value.shape[-1] != 2 * (count + 2):
                raise ValueError("Expected physical fields and two analytic observer controls.")
            # Observer controls are not extra physical states.
            potentials[k] = value[..., np.r_[np.arange(count), count + 2 + np.arange(count)]]
    with np.load(factors / "upper-indices.npz") as saved:
        indices = saved["indices"]
    geometry = load_tube_geometry(geometry_path)
    current_change = None
    if args.reconstructed_current:
        path = args.reconstructed_current
        reconstruction = json.loads(path.read_text())
        arrays_path = path.with_suffix(".npz")
        provenance.update({str(p): digest(p) for p in (path, arrays_path)})
        if digest(arrays_path) != reconstruction["arrays_sha256"] or (
            reconstruction["provenance"][str(args.iterate)] != digest(args.iterate)
        ):
            raise ValueError("Changed or unrelated current reconstruction.")
        intervals = reconstruction["records"][-1]["intervals"]
        with np.load(arrays_path) as saved:
            np.testing.assert_array_equal(
                saved["states"], np.column_stack((states, states[:, 1] - states[:, 0]))
            )
            current_change = saved[f"current_k{intervals}"] - saved["native_current"]
            current_points = saved["points"]
    lower = int(h["trial_upper_interface_start"])
    first = lower + h["trial_upper_potential_coordinates"].shape[-1]
    if args.bilinear_controls:
        controls = np.zeros((len(states), 4))
        controls[lower:first, 0] = states[lower:first, 1]
        controls[first:, 1] = states[first:, 1]
        controls[:, 2] = states[:, 1] - states[:, 0]
        states = controls
        driven = np.array([0.0, 0.0, 0.0, 1.0])
        order, nv, _ = json.loads((factors / "inputs.json").read_text())["upper_rule"]
        if not 0 <= m < nv / 2:
            parser.error("The electric Fourier order must be below native Nyquist.")
        table = chart_quadrature(
            geometry, "upper", order=order, longitudes=nv, coordinate="endpoint_mu"
        )
        if current_change is not None:
            np.testing.assert_array_equal(table["points"], current_points)
        _, membership = np.unique(table["labels"][:, 1], return_inverse=True)
        electric = np.empty((len(table["points"]), 3, 4))
        gram = np.zeros((4, 4))
        field = igrf_snapshot()
    else:
        driven = np.ones(states.shape[1])
    native = np.zeros_like(states)
    for j, p in enumerate(sorted(factors.glob("upper-*.npy"))):
        provenance[str(p)] = digest(p)
        if provenance[str(p)] != observed["provenance"][str(p)]:
            raise ValueError("Changed upper factor.")
        F = np.load(p, mmap_mode="r")
        sample = F[:, :-1] @ states[indices] + F[:, -1, None] * driven
        if current_change is None:
            native[indices] += F[:, :-1].T @ sample
        if args.bilinear_controls:
            take = membership == j
            x, W = table["points"][take], table["weights"][take]
            B = field(x)[0]
            magnitude = np.linalg.norm(B, axis=1)
            rate = (
                MAGNETIC_SCALE_T
                * magnitude
                / np.sqrt(MU0 * 2e-18 + (MAGNETIC_SCALE_T * magnitude / 1e6) ** 2)
                / REFERENCE_RADIUS_M
            )
            if current_change is not None:
                # Only current and actual-correction controls change.
                # Potential and affine driving data remain untouched.
                delta = np.zeros((len(x), 3, 4))
                delta[..., 1:3] = current_change[take, :, 1:3]
                sample += upper_work_factor(
                    x / OUTER, B / magnitude[:, None], rate, W, delta, np.zeros_like(x)
                )[0]
            gram += sample.T @ sample
            electric[take] = factor_electric(
                x / OUTER, B / magnitude[:, None], rate, W, sample.reshape(len(x), 3, 4)
            )
    if args.bilinear_controls:
        norms = np.sqrt(np.diag(gram))
        states /= norms
        native /= norms
        electric /= norms
        gram /= norms[:, None] * norms[None, :]
        for k in args.intervals:
            value = surface_poisson(
                chart_samples(geometry, table, electric, k, 12, interpolation),
                k,
                m,
                nv,
                source="electric",
                charts=CHARTS,
            )
            potentials[k] = value[..., np.r_[np.arange(4), 6 + np.arange(4)]]
            print("Decomposed independent work fields", k, flush=True)
    arrays, records, started = dict(states=states), [], perf_counter()
    if current_change is None:
        arrays["native"] = native
    if args.bilinear_controls:
        arrays.update(native_gram=gram, norms=norms)
    for k in args.intervals:
        work, detail = upper_source_work(h, geometry, potentials[k], (k, m, 128, args.quadrature))
        arrays[f"work_k{k}"] = work
        arrays.update({f"k{k}_{name}": value for name, value in detail.items()})
        row = dict(
            intervals=k,
            quadrature=args.quadrature,
            potential_difference_norm=np.linalg.norm(
                work[lower:first] - native[lower:first], axis=0
            ).tolist(),
            current_difference_norm=np.linalg.norm(work[first:] - native[first:], axis=0).tolist(),
            current_work_norm=np.linalg.norm(native[first:], axis=0).tolist(),
            source_total_work=np.einsum("if,if->f", states, work).tolist(),
            native_total_work=np.einsum("if,if->f", states, native).tolist(),
            maximum_current_net_flux=float(np.max(abs(detail["current_net_flux"]))),
            elapsed_seconds=perf_counter() - started,
        )
        if current_change is not None:
            # Old factor columns are not tests of the repaired current.
            # Compare the full reciprocal bilinear form instead.
            for key in (
                "potential_difference_norm",
                "current_difference_norm",
                "current_work_norm",
                "native_total_work",
            ):
                del row[key]
            row["sampled_total_work"] = np.r_[np.diag(gram)[:3], 0.0].tolist()
        if args.bilinear_controls:
            coupling = states[:, :3].T @ work
            arrays[f"coupling_k{k}"] = coupling
            row.update(
                normalized_coupling=coupling.tolist(),
                maximum_gram_error=float(np.max(abs(coupling - gram[:3]))),
                maximum_asymmetry=float(np.max(abs(coupling[:, :3] - coupling[:, :3].T))),
                symmetric_eigenvalues=np.linalg.eigvalsh(
                    (coupling[:, :3] + coupling[:, :3].T) / 2
                ).tolist(),
            )
        records.append(row)
        print(row, flush=True)
    if any(digest(Path(p)) != value for p, value in provenance.items()):
        raise ValueError("Changed input during the audit.")
    np.savez_compressed(args.output.with_suffix(".npz"), **arrays)
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        changes_state=False,
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        records=records,
        provenance=provenance,
        arrays_sha256=digest(args.output.with_suffix(".npz")),
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
