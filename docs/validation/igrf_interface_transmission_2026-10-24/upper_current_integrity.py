"""Check cap-current Green identities before any load solve.

The bounded-current load satisfies curl_S g=0 and div_S g=j_n. Recover g
from the saved homogeneous sample factors, verify that forward factors
reproduce them, and independently integrate analytic current sources.
Separate conserved-chart flux from alpha times the physical IGRF B_r.
By default only bounded extra currents are checked. --include-base
also retains the singular carrier, separating sheets and their tied
transmission potential. Its divergence and curl include explicit line
distributions, integrated independently of the Green fields. No free
potential or imposed drive enters either check.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from closed_hodge_check import dual_vectors
from experiments.igrf.boundary_work import upper_work_factor
from kompe.constants import MU0
from lower_work_fields import digest
from numpy.polynomial import chebyshev as cheb
from scripts.tools.check_igrf_boundary_field import current_flux_density, endpoint_coordinates
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_loaded import source_profile
from scripts.tools.check_igrf_sheet_field import sheet_curve
from scripts.tools.check_igrf_source_solve import spherical_arrays
from scripts.tools.check_igrf_tube_field import (
    load_tube_geometry,
    tube_jacobian,
    tube_sheet_geometry,
)
from steady_check import OUTER, chart_quadrature, igrf_snapshot
from upper_hodge_check import harmonic_hodge


def grazing_line_sources(geometry, longitude_degree, longitudes):
    """Positions and integrated divergence/curl sources of one sheet.

    Multiply these signed flux columns by sigma_0-sigma_1. The curl
    columns represent the full prescribed transmission potential,
    not an extra current or an independently adjustable jump.
    """
    sheet = tube_sheet_geometry(geometry["cap"])
    v = np.arange(longitudes) * 2 * np.pi / longitudes
    positions, density, curl_density = [], [], []
    for angle in v:
        phase = np.exp(1j * sheet["orders"] * angle)
        c = np.einsum("tlvc,v->tlc", sheet["coefficients"], phase).real
        ct = np.einsum("tlvc,v->tlc", sheet["derivatives"], phase).real
        cv = np.einsum("tlvc,v->tlc", sheet["coefficients"], 1j * sheet["orders"] * phase).real
        x, along = sheet_curve(c, ct, 0.0)
        normal = x[0] / OUTER
        tangent = cheb.chebvander(-1, len(c) - 1).ravel() @ cv[:, 0]
        tangent -= normal * (normal @ tangent)
        tangent /= np.linalg.norm(tangent)
        transverse = np.cross(tangent, normal)
        ratio = (along[1] @ tangent) / (along[1] @ transverse)
        profile = source_profile(
            "sheet", np.array([OUTER]), np.array([angle]), 0, longitude_degree
        )[0]
        strength = (sheet["flux"] @ phase).real * profile * (2 * np.pi / longitudes)
        positions.append(x[0])
        density.append(strength)
        curl_density.append(strength * ratio)
    return np.array(positions), np.array(density), np.array(curl_density)


def main():
    """Separate source reconstruction from the boundary laws."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterate", type=Path, required=True)
    parser.add_argument("--degree", type=int, default=48)
    parser.add_argument("--include-base", action="store_true")
    parser.add_argument("--include-correction", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Choose a fresh output.")
    observed = json.loads(args.iterate.read_text())
    prep = Path(observed["options"]["preparation"])
    factors = Path(observed["options"]["upper_work"])
    geometry_path = Path(json.loads(prep.read_text())["geometry"])
    rule = json.loads((factors / "inputs.json").read_text())["upper_rule"]
    paths = [args.iterate, args.iterate.with_suffix(".npz"), Path(__file__)]
    paths += [
        Path(f.__code__.co_filename)
        for f in (
            dual_vectors,
            upper_work_factor,
            current_flux_density,
            endpoint_coordinates,
            source_profile,
            spherical_arrays,
            load_tube_geometry,
            tube_jacobian,
            chart_quadrature,
            harmonic_hodge,
            tube_sheet_geometry,
            sheet_curve,
            grazing_line_sources,
        )
    ]
    provenance = {str(p): digest(p) for p in paths}
    if digest(args.iterate.with_suffix(".npz")) != observed["arrays_sha256"]:
        raise ValueError("Changed observed state.")
    for p in (
        prep,
        prep.with_suffix(".npz"),
        geometry_path,
        factors / "inputs.json",
        factors / "upper-indices.npz",
    ):
        provenance[str(p)] = digest(p)
        if provenance[str(p)] != observed["provenance"][str(p)]:
            raise ValueError("Changed input.")
    with np.load(prep.with_suffix(".npz")) as saved:
        h = dict(saved)
    with np.load(args.iterate.with_suffix(".npz")) as saved:
        states = saved["states"]
    if args.include_correction:
        states = np.column_stack((states, states[:, 1] - states[:, 0]))
    fields = states.shape[1]
    with np.load(factors / "upper-indices.npz") as saved:
        indices = saved["indices"]
    first = (
        int(h["trial_upper_interface_start"]) + h["trial_upper_potential_coordinates"].shape[-1]
    )
    cap_count = h["cap_coordinates"].shape[1]
    first_cap = first + h["current_amplitudes"].shape[1] - 2 * cap_count
    selected = np.arange(first_cap, first_cap + 2 * cap_count)
    base_count = h["coordinates"].shape[1]
    if args.include_base:
        selected = np.r_[np.arange(first, first + base_count), selected]
    base_raw = h["coordinates"] @ states[first : first + base_count]
    base_width = len(base_raw) // 14
    base_m = (base_width - 1) // 2
    columns = np.searchsorted(indices, selected)
    np.testing.assert_array_equal(indices[columns], selected)
    geometry, field = load_tube_geometry(geometry_path), igrf_snapshot()
    table = chart_quadrature(
        geometry, "upper", order=rule[0], longitudes=rule[1], coordinate="endpoint_mu"
    )
    _, membership = np.unique(table["labels"][:, 1], return_inverse=True)
    current = np.empty((len(table["points"]), 3, fields))
    roundtrip, min_cosine = 0.0, 1.0
    for j in range(rule[1]):
        p = factors / f"upper-{j:03d}.npy"
        provenance[str(p)] = digest(p)
        if provenance[str(p)] != observed["provenance"][str(p)]:
            raise ValueError("Changed physical sample factor.")
        F = np.load(p, mmap_mode="r")
        take = membership == j
        x, W = table["points"][take], table["weights"][take]
        n = x / OUTER
        B = field(x)[0]
        mag = np.linalg.norm(B, axis=1)
        b = B / mag[:, None]
        c = np.einsum("pc,pc->p", n, b)
        if np.any(c == 0):
            raise ValueError("This observation requires non-grazing quadrature nodes.")
        min_cosine = min(min_cosine, float(min(abs(c))))
        root = np.sqrt(abs(c))
        t = b - c[:, None] * n
        denominator = (1 + root) * (1 + abs(c))
        rate = (
            MAGNETIC_SCALE_T
            * mag
            / np.sqrt(MU0 * 2e-18 + (MAGNETIC_SCALE_T * mag / 1e6) ** 2)
            / REFERENCE_RADIUS_M
        )
        y = (F[:, columns] @ states[selected]).reshape(len(x), 3, fields)
        unweighted = y / np.sqrt(W * rate)[:, None, None]
        g = (
            unweighted
            + t[..., None]
            * (np.einsum("pc,pck->pk", t, unweighted) / (root * denominator)[:, None])[:, None]
        )
        reconstructed, _ = upper_work_factor(n, b, rate, W, g, np.zeros_like(n))
        roundtrip = max(
            roundtrip,
            float(np.linalg.norm(reconstructed - y.reshape(-1, fields)) / np.linalg.norm(y)),
        )
        current[take] = g
    source = np.zeros((len(current), fields, 2))
    for leg in (0, 1):
        take = table["leg"] == leg
        labels = table["labels"][take]
        raw = (
            h["cap_coordinates"]
            @ states[first_cap + leg * cap_count : first_cap + (leg + 1) * cap_count]
        )
        _, J = tube_jacobian(geometry["cap"], labels)
        _, area = dual_vectors(J[:, :2, leg])
        profile = current_flux_density(
            geometry["cap"]["boundaries"][OUTER],
            labels[:, 0],
            labels[:, 1],
            radial_degree=int(h["cap_degree"]),
            longitude_degree=int(h["cap_longitude_degree"]),
            cap_profile="grazing",
        )
        source[take, :, 0] = (1 - 2 * leg) * (profile @ raw) / area[:, None]
        u, _ = endpoint_coordinates("cap", labels[:, 0])
        alpha = (
            source_profile(
                "cap",
                u,
                labels[:, 1],
                int(h["cap_degree"]),
                int(h["cap_longitude_degree"]),
                cap_profile="grazing",
            )
            @ raw
        )
        x = table["points"][take]
        Br = np.einsum("pc,pc->p", field(x)[0], x / OUTER)
        source[take, :, 1] = alpha * Br[:, None]
        if args.include_base:
            raw = base_raw[(1 + leg) * 4 * base_width : (2 + leg) * 4 * base_width]
            profile = current_flux_density(
                geometry["cap"]["boundaries"][OUTER],
                labels[:, 0],
                labels[:, 1],
                radial_degree=3,
                longitude_degree=base_m,
                cap_profile="grazing",
            )
            source[take, :, 0] += (1 - 2 * leg) * (profile @ raw) / area[:, None]
            alpha = source_profile("cap", u, labels[:, 1], 3, base_m, cap_profile="grazing") @ raw
            source[take, :, 1] += alpha * Br[:, None]
    basis, coefficients, control = harmonic_hodge(table, current, args.degree)
    ell = np.asarray(basis.n)
    norm = 4 * np.pi * ell * (ell + 1) / (2 * ell + 1)
    flux = np.zeros((len(ell), fields, 2))
    for start in range(0, len(current), 256):
        sl = slice(start, start + 256)
        Y = spherical_arrays(table["points"][sl], basis)[2]
        flux += np.einsum("pk,pij,p->kij", Y, source[sl], table["weights"][sl])
    line_checks = []
    line_div, line_curl = np.zeros((len(ell), fields)), np.zeros((len(ell), fields))
    if args.include_base:
        previous = None
        for count in (256, 512):
            sheet_amplitude = base_raw[-2 * base_width : -base_width] - base_raw[-base_width:]
            positions, density, curl_density = grazing_line_sources(geometry, base_m, count)
            Y = spherical_arrays(positions, basis)[2]
            line_div = Y.T @ (density @ sheet_amplitude)
            line_curl = Y.T @ (curl_density @ sheet_amplitude)
            if previous is not None:
                line_checks.append(
                    dict(
                        longitudes=count,
                        max_moment_change=float(
                            max(
                                np.max(abs(line_div - previous[0])),
                                np.max(abs(line_curl - previous[1])),
                            )
                        ),
                    )
                )
            previous = (line_div.copy(), line_curl.copy())
    residual = coefficients[:, :fields, None] * norm[:, None, None] + flux + line_div[..., None]
    relative = residual / np.sqrt(norm)[:, None, None]
    current_norm = np.sqrt(np.einsum("pci,pci,p->i", current, current, table["weights"]))
    curl = (coefficients[:, fields:] * norm[:, None] + line_curl) / np.sqrt(norm[:, None])
    rows = []
    for lo, hi in ((1, 24), (25, 36), (37, args.degree)):
        mask = (ell >= lo) & (ell <= hi)
        rows.append(
            dict(
                degrees=[lo, hi],
                div_relative=(
                    np.max(abs(relative[mask]), axis=0) / current_norm[:, None]
                ).tolist(),
                curl_relative=(np.max(abs(curl[mask]), axis=0) / current_norm).tolist(),
            )
        )
    if any(digest(Path(p)) != v for p, v in provenance.items()):
        raise ValueError("Changed immutable input.")
    np.savez_compressed(
        args.output.with_suffix(".npz"),
        current=current,
        states=states,
        source=source,
        divergence_residual=residual,
        curl_moments=curl,
        current_norm=current_norm,
        line_divergence=line_div,
        line_curl=line_curl,
    )
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        source_order=rule[2],
        include_base=args.include_base,
        include_correction=args.include_correction,
        line_quadrature_checks=line_checks,
        source_axes=["conserved_chart", "physical_IGRF"],
        records=rows,
        factor_roundtrip_relative=roundtrip,
        minimum_abs_normal_field_cosine=min_cosine,
        harmonic_control=control,
        provenance=provenance,
        arrays_sha256=digest(args.output.with_suffix(".npz")),
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "provenance"}, indent=2))


if __name__ == "__main__":
    main()
