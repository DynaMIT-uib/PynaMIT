"""Resolve the high magnetic degrees at fixed ionospheric work.

Refine the poloidal energy and its two traces, first above
degree twenty and then at all degrees. Retain the toroidal work.
Project a few harmonics at a time to avoid writing several GiB
of sampled current to disk.
"""

import json
import sys
from pathlib import Path

import numpy as np
from kompe import SHBasis
from scipy.linalg.blas import dgemm

from experiments.gap_native import common_flux
from experiments.gap_native import magnetic_tail as T
from experiments.gap_native import steady_longitude as S
from experiments.gap_native.igrf_pairing import RI, RM
from pynamit.simulation.electrodynamics import gap_inductance as G

CLOSED = 8


def profile_weights(rule, count, offset, rows, order, cap, points):
    """Integrate the angular profiles at each magnetic radius.

    Longitude cosine and sine share the same latitude integral.
    The two legs and the two sheets each retain their own sign.
    """
    sigma = np.concatenate(
        [G._piece_sigma(rule["edges"], count, i)[0] for i in range(len(rule["edges"]) - 1)]
    )
    crossing = sigma * np.sqrt(RM / (RM + offset))
    # Reflection of the angular cardinal functions gives the
    # opposite leg. Its separately oriented line changes sign.
    weights = np.empty((len(crossing), order + 1, CLOSED + cap + 2, rows))
    for i, (s, r) in enumerate(zip(crossing, rule["radius"], strict=True)):
        matrix = common_flux.flux_weights(
            r, s, offset, rows, order, cap, CLOSED, points, cap_profile=S.jacobi_profile
        )[::2]
        weights[i, :, :-1] = matrix[:, : CLOSED + cap + 1]
        weights[i, :, -1] = matrix[:, -2]
    return weights


def shell_currents(table, interpolation, weights, radius):
    """Project the column block on all shells, in A/m²."""
    fields = np.tensordot(interpolation, table, axes=1)
    size, phases, _, modes = fields.shape
    width = weights.shape[2] - CLOSED - 1
    source = np.empty((size, phases, CLOSED + 2 * width + 2, modes))
    # Phase ordering is zonal, cos(λ), sin(λ), cos(2λ), sin(2λ), ...
    for start in (0, 1):
        current = source[:, start::2]
        basis = weights[:, start:]
        values = fields[:, start::2]
        current[:, :, : CLOSED + width] = basis[:, :, :-1] @ values
        reflected = values[:, :, ::-1].copy()
        current[:, :, CLOSED + width : -2] = basis[:, :, CLOSED:-1] @ reflected
        current[:, :, -2:-1] = basis[:, :, -1:] @ values
        current[:, :, -1:] = -(basis[:, :, -1:] @ reflected)
    source /= radius[:, None, None, None] ** 2
    return source.reshape(size, -1, modes)


def radial_work(source, n, rule, work):
    """Apply the radial Green operator to each azimuthal order.

    Evaluate the existing weak form on unit shell sources. The
    resulting radial matrix is common to all orders of n. Add its
    congruence directly to the accumulated magnetic energy matrix.
    """
    nodes, circuits, modes = source.shape
    norm = np.array([4 * np.pi / (2 * n + 1)])
    gram, low, high = G.gap_poloidal_terms(np.eye(nodes)[..., None], n, norm, RI, RM, rule)
    values = source.reshape(nodes, -1)
    inner = (low.T @ values).reshape(circuits, modes)
    outer = (high.T @ values).reshape(circuits, modes)
    potential = (gram @ values).reshape(nodes, circuits, modes)
    test = source.transpose(0, 2, 1).reshape(-1, circuits)
    field = potential.transpose(0, 2, 1).reshape(-1, circuits)
    work = dgemm(1.0, test.T, field.T, trans_b=1, beta=1.0, c=work, overwrite_c=1)
    return work, inner, outer


def source_columns(chart, rule, degrees, *, pairs=288):
    """Yield the volume source on all shells for a few harmonics."""
    with np.load(chart / "chart.npz") as cfg:
        samples, rows, order = (int(cfg[k]) for k in ("radial", "count", "order"))
        if order != S.ALIGNED or int(cfg["magnetic_degree"]) != T.MAXIMUM:
            raise ValueError("Use the order-12, magnetic-degree-28 geometry.")
        offset = float(cfg["offset"])
    count = rule["nodes_per_piece"]
    r = rule["radius"]
    weights = profile_weights(rule, count, offset, rows, order, T.CAP, 224)
    interpolation = G._interpolation_rows(samples, 2 * (r - RI) / (RM - RI) - 1)
    degree = SHBasis(T.MAXIMUM, T.MAXIMUM).n
    for n in degrees:
        ids = np.flatnonzero(degree == n)
        block = np.empty((samples, 2 * order + 1, rows, len(ids)))
        for j in range(samples):
            block[j] = np.load(chart / f"geometry-{j}.npy", mmap_mode="r")[:, :, ids]
        # Bound the number of shell and mode pairs per panel.
        batch = max(1, pairs // len(r))
        for first in range(0, len(ids), batch):
            take = slice(first, first + batch)
            columns = ids[take]
            yield n, columns, shell_currents(block[..., take], interpolation, weights, r)
        del block


def refine(chart, reference, output, count, *, low=False):
    """Integrate either side of the degree-20 truncation."""
    with np.load(reference / "traces.npz") as trace:
        inner, outer = trace["inner"], trace["outer"]
    rule = G.gap_radial_rule(RI, RM, 16, nodes_per_piece=count)
    degree = SHBasis(T.MAXIMUM, T.MAXIMUM).n
    work = np.zeros((len(T.ITEMS), len(T.ITEMS)), order="F")
    degrees = range(1, T.MAGNETIC + 1) if low else range(T.MAGNETIC + 1, T.MAXIMUM + 1)
    for n, columns, source in source_columns(chart, rule, degrees):
        work, inner[:, columns], outer[:, columns] = radial_work(source, n, rule, work)
        del source
        if columns[-1] != np.flatnonzero(degree == n)[-1]:
            continue
        print("Magnetic degree", n, "poloidal work norm", np.linalg.norm(work))
        if n in (24, T.MAXIMUM):
            np.save(output / f"magnetic-{n}", work)
    if low:
        keep = degree <= T.MAGNETIC
        np.savez(output / "low", work=work, inner=inner[:, keep], outer=outer[:, keep])
    else:
        np.savez(output / "traces", inner=inner, outer=outer)


def complete(root, output):
    """Replace the low-degree poloidal work in the fixed background.

    The retained matrix already includes the original low degrees.
    Use the difference of the two Gram matrices so the toroidal
    energy, including the singular corner integral, cancels out of
    this change. The lower and upper mutual terms use new traces.
    """
    coarse = root / "volume-80"
    fine = root / "volume-128"
    low = SHBasis(T.MAXIMUM, T.MAXIMUM).n <= T.MAGNETIC
    errors = {}
    with np.load(coarse / "low.npz") as old, np.load(fine / "low.npz") as new:
        with np.load(root / "traces.npz") as ref, np.load(fine / "traces.npz") as high:
            traces = {}
            for key in ("inner", "outer"):
                original = ref[key][:, low]
                errors[key] = float(np.linalg.norm(old[key] - original) / np.linalg.norm(original))
                traces[key] = high[key]
                traces[key][:, low] = new[key]
        delta = new["work"] - old["work"]
    # Reproduce the original degrees 21–28 with the column algorithm.
    with np.load(root / "traces.npz") as ref, np.load(coarse / "traces.npz") as high:
        for key in ("inner", "outer"):
            original = ref[key][:, ~low]
            errors[key + "_high"] = float(
                np.linalg.norm(high[key][:, ~low] - original) / np.linalg.norm(original)
            )
    reference = np.load(root / "magnetic-28.npy")
    errors["work"] = float(
        np.linalg.norm(np.load(coarse / "magnetic-28.npy") - reference) / np.linalg.norm(reference)
    )
    print("Original grid relative differences", errors)
    if not all(error < 1e-10 for error in errors.values()):
        raise ArithmeticError("The reference poloidal work or traces changed.")
    (output / "control.json").write_text(json.dumps(errors, allow_nan=False) + "\n")
    np.savez(output / "traces", **traces)
    np.save(output / "magnetic-20", delta)


def full_interior(root, reference, n):
    """Combine the resolved poloidal degrees before adding the load."""
    folder = root / "volume-all"
    if n > T.MAGNETIC:
        work = np.load(root / f"volume-128/magnetic-{n}.npy")
        work += np.load(folder / "magnetic-20.npy")
        np.save(folder / f"magnetic-{n}", work)
        del work
    T.interior(folder, reference, n, original=root)


def periodic_traces(wind, resistance, load, inductance, toroidal):
    """Compare two orders of limits at fixed periodic wind state.

    The full jump uses L. Taking the trace at finite poloidal
    degree leaves only the toroidal jump. Change this one term
    in both voltage predictions, retaining the common line sum.
    """
    from experiments.gap_native.regional_response import FREQUENCIES

    frequency = 1j * FREQUENCIES
    Z = resistance[..., None] + inductance[..., None] * frequency
    change = (toroidal - inductance)[..., None] * frequency
    ordinary = Z + load[..., None]
    voltage = wind["voltage"][..., 1:3]
    through = wind["through_voltage"][..., 1:3]
    common = wind["line"][..., 1:3].mean(axis=0)
    transfer = through * Z.sum(axis=0) - (change[1] - change[0]) * common
    return voltage * ordinary / (ordinary + change), transfer / (Z + change).sum(axis=0)


def jump_test(root, paths):
    """Measure the sensitivity to the missing poloidal jump."""
    from experiments.gap_native import common_pole
    from experiments.gap_native.changing_report import longitude_rms
    from experiments.gap_native.igrf_pairing import fields
    from experiments.gap_native.magnetic_resolution import rms
    from experiments.gap_native.paired_boundary import paired_grid
    from experiments.gap_native.rim_identity import longitude_modes
    from experiments.gap_native.rim_igrf import sheet_factor

    with np.load(root / "s128-60/signed-128-64.npz") as top:
        grid = paired_grid(top, 64)
        load = common_pole.rim_coefficients(top, grid, 1)["r"]
    field, _ = fields(fixed_igrf=True)
    R, L = common_pole.leg_impedances(field, grid[-1], 20)
    _, shell = common_pole.leg_impedances(field, grid[-1], 20, toroidal_only=True)
    # Resolve both transfer errors in the actual line-current space.
    modes = longitude_modes(grid[-1], S.ALIGNED)
    flux = sheet_factor(field, len(grid[-1]))
    Q, _ = np.linalg.qr(flux[:, None] * modes.T)
    results = {}
    for key, (folder, p, _) in paths.items():
        with np.load(folder / f"wind-12-{p}.npz") as wind:
            direct = wind["direct"][..., 1:3]
            south, north = wind["line"][..., 1:3]
            carried = (north - south) / 2
            ordinary, transfer = periodic_traces(wind, R, load, L, shell)
            np.testing.assert_allclose(carried, Q @ (Q.T @ carried), rtol=1e-10, atol=1e-8)
            results[key] = dict(
                toroidal_error_nA_m2=(1e9 * rms(direct - ordinary)).tolist(),
                toroidal_transfer_error_A=longitude_rms(carried - transfer).tolist(),
            )
            for label, predicted in (
                ("full", wind["through_voltage"][:, 1:3]),
                ("toroidal", transfer),
            ):
                resolved = Q @ (Q.T @ predicted)
                results[key][label + "_inside_A"] = longitude_rms(carried - resolved).tolist()
                results[key][label + "_outside_A"] = longitude_rms(predicted - resolved).tolist()
    return results


def archive(root):
    """Compare angular sampling, radial sampling and magnetic degree."""
    from experiments.gap_native.conjugate_voltage import convergence

    p_values = (28, 34, 36, 38, 39, 40)
    paths = {}
    ribbons = set()
    pairs = []
    # Each main run uses one angular grid across all magnetic
    # degrees. Keep the mixed resolutions as separate controls.
    for n in (20, 24, 28):
        for p in p_values:
            key = f"n{n}-p{p}"
            paths[key] = root / "volume-all" / f"n{n}", p, 8
            if p == 40:
                ribbons.add(key)
            else:
                pairs.append((key, f"n{n}-p40"))
            if n > 20:
                pairs.append((f"n{n - 4}-p{p}", key))
            coarse = "original-" + key
            paths[coarse] = root / f"n{n}", p, 8
            pairs.append((coarse, key))
            if p == 40:
                ribbons.add(coarse)
            if n > 20:
                mixed = "r64-" + key
                paths[mixed] = root / "volume-r64" / f"n{n}", p, 8
                pairs.extend(((coarse, mixed), (mixed, key)))
                if p in (28, 36, 40):
                    ribbons.add(mixed)

    for p in (28, 40):
        for label in ("check", "angle", "128"):
            paths[f"{label}-p{p}"] = root / f"volume-{label}/n28", p, 8
        for first, last in (
            ("original-n28", "angle"),
            ("angle", "check"),
            ("check", "r64-n28"),
            ("angle", "128"),
            ("128", "n28"),
        ):
            pairs.append((f"{first}-p{p}", f"{last}-p{p}"))

    report = convergence(
        paths,
        pairs,
        ribbons,
        quadrature_axes=["angle", "longitude", "radial_interpolation", "radial_quadrature"],
        quadrature=dict(
            original=[80, 72, 16, 48],
            all_degrees=[128, 72, 16, 48],
            above_20={
                "angle": [112, 72, 16, 48],
                "check": [112, 96, 18, 48],
                "r64": [112, 96, 18, 64],
                "128": [128, 72, 16, 48],
            },
        ),
        control=json.loads((root / "volume-all/control.json").read_text()),
        periodic_jump=jump_test(root, paths),
    )
    (root / "poloidal_resolution.json").write_text(json.dumps(report, allow_nan=False) + "\n")


if __name__ == "__main__":
    action, *args = sys.argv[1:]
    if action == "report":
        archive(Path(args[0]))
    elif action == "complete":
        complete(*map(Path, args))
    elif action == "interior":
        root, reference, n = args
        full_interior(Path(root), Path(reference), int(n))
    elif action == "low":
        folder, root = map(Path, args)
        refine(folder / "chart", root, folder, 48, low=True)
    elif action == "high":
        chart, reference, output, count = args
        refine(Path(chart), Path(reference), Path(output), int(count))
    else:
        raise ValueError(action)
