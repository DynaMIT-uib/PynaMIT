"""Enrich the toroidal magnetic field with the five compact FAC fields.

On each physical sphere let G0 and G1 invert the same Poisson form
in nested longitude spaces. For each compact source b, (G1-G0)b
is energy-orthogonal to the old space. Orthonormalize those fields,
pair them with *all* currents and circuits, then integrate in radius.
The resulting Gram adds self and mutual work from one magnetic field;
there is no new dynamic variable or fitted circuit constraint.
"""

import argparse
from pathlib import Path

import numpy as np
from apex_height_work import current_work_rows, height_profiles
from apex_patch_work import combined_parent_load, local_shell_loads
from closed_footprint_work import toroidal_test_load
from extend_longitude_potentials import write_packet
from grazing_current_trials import full_trial
from localized_cap_currents import CapFootprints, cell_fourier_moments
from longitude_current_shell_work import physical_current_sources
from regular_cap_enrichment import parent_cap_sources
from regular_cap_magnetic_work import bundle_loads
from scipy.linalg import cholesky, solve_triangular
from scripts.tools.observe_coupled_fields import read_arrays
from shell_current import shell_current_source
from surface_form import SurfaceForm


def compact_residual_fields(form, old_order, loads):
    """Return energy-orthonormal fields missed by the old Poisson solve.

    Both solves use the same knots, geometry, quadrature and gauge.
    The loads must be independent and active on this sphere. Integrate
    the squared Cartesian gradients directly, without subtracting two
    nearly equal total magnetic energies.
    """
    mf = (form.width - 1) // 2
    if not 0 <= old_order < mf:
        raise ValueError("The added field must extend the old longitude space.")
    phases = np.r_[: old_order + 1, mf + 1 : mf + old_order + 1]
    low = SurfaceForm(
        form.patch,
        form.q,
        form.dual,
        form.normal,
        form.weights,
        charts=form.charts,
        intervals=form.local_count - form.degree,
        m=old_order,
        degree=form.degree,
        bases=form.bases,
    )
    low.factor()
    coarse = low.solve(loads[:, phases])
    form.factor()
    residual = form.solve(loads)
    residual[:, phases] -= coarse
    g = form.gradient(residual)
    # Lower trial projection of each residual, measured in field energy.
    projection = low.poisson_work_factor(form.gradient_work(g)[:, phases])
    g *= np.sqrt(form.weights)[..., None, None]
    g = g.reshape(-1, loads.shape[-1])
    norm = np.linalg.norm(g, axis=0)
    g /= norm
    factor = cholesky(g.T @ g, lower=True)
    basis = solve_triangular(factor, (residual.reshape(-1, len(norm)) / norm).T, lower=True).T
    check = solve_triangular(factor, (projection / norm).T, lower=True)
    return basis.reshape(residual.shape), np.linalg.norm(check, axis=1)


def compact_response_load(compact_loads, compact_work, amplitudes):
    """Recover the source of one already-solved enrichment field.

    F contains energy-orthonormal fine-minus-coarse compact fields.
    By Galerkin orthogonality (G1-G0) B = F (F.T B). Thus one small
    change of coordinates gives the same field from one compact load;
    no new trial, field fit or subtraction of magnetic energies.
    """
    scale = np.linalg.norm(compact_work, axis=0)
    return (compact_loads / scale) @ np.linalg.solve(compact_work / scale, amplitudes)


def assemble(folder, output, solution, fine_order, first, stop):
    """Save added magnetic work on a range of native shells."""
    pr = {}
    s, sm = read_arrays(solution, pr, keys=["rate", "old_indices", "paths", "current_orders"])
    _, pm = read_arrays(folder / "bisected-apex-switch-20261125.npz", pr, keys=[])
    c, cm = read_arrays(Path(pm["difference_work"]["coordinates"]), pr)
    tr, tm = read_arrays(
        folder / "bisected-apex-poloidal-traces-20261126.npz", pr, keys=["paths", "endpoints"]
    )
    a, am = read_arrays(
        folder / "bisected-apex-toroidal-work-20261125.npz", pr, keys=["radii", "weights"]
    )
    geo, native, bundles, gh = physical_current_sources(folder, pr)
    assert all(m["geometry_sha256"] == gh for m in (sm, pm, cm, tm, am))
    assert pm["sha256"] == sm["baseline_sha256"] == tm["solution_sha256"]
    np.testing.assert_array_equal(tr["paths"], s["paths"])
    idx, R = s["old_indices"], c["change"]
    np.testing.assert_array_equal(idx, c["old_indices"])
    old = sm["toroidal_order"]
    K, _, nv, q = am["rule"]
    if not old < fine_order < nv / 2 or not 0 <= first < stop <= len(a["radii"]):
        raise ValueError(
            "Use a resolved higher longitude order and a nonempty native shell range."
        )
    coarse = np.asarray(pm["coarse_edges"])
    fine, _, _, density = height_profiles(coarse)
    np.testing.assert_array_equal(fine, sm["apex_edges"])
    last, parent = int(max(s["current_orders"])), pm["order"]
    full, _ = parent_cap_sources(folder, geo, native, pr)
    caps, cfg = full_trial(folder, parent)
    caps = CapFootprints(
        geo,
        caps.patches[: -len(cfg["held_out_paths"])],
        bands=caps.bands,
        transfers=caps.transfers,
    )
    flat = tr["endpoints"].reshape(-1, 4)
    mu = np.stack(
        [cell_fourier_moments(np.array([v]), w, fine_order, 0)[0, :, 0] for _, v, _, w in flat]
    )
    count, cell = pm["longitude_count"], pm["column_cell"]
    dv = 2 * np.pi / count
    angular = cell_fourier_moments(dv * np.arange(count), dv, fine_order, 0)[..., 0]
    mixed = np.zeros((max(idx) + 1, R.shape[1]))
    mixed[idx] = R[: len(idx)]
    compact = bundles[:5]
    shells = np.arange(first, stop)
    dims = len(shells), len(compact)
    current = np.zeros((*dims, s["rate"].shape[1]))
    circuits = np.zeros((*dims, len(s["paths"])))
    differences = np.zeros((*dims, R.shape[1]))
    overlap = np.zeros(dims)
    for j, i in enumerate(shells):
        r, dw = a["radii"][i], a["weights"][i]
        # No current beyond a pair's physical apex support.
        ids = [k for k, b in enumerate(compact) if r < b.apex + b.du]
        if not ids:
            continue
        src = shell_current_source(geo, full, r, (K, fine_order, nv, q))
        form = src.form
        phi, error = compact_residual_fields(
            form, old, bundle_loads(form, r, [compact[k] for k in ids])
        )
        overlap[j, ids] = error
        if max(error) > 1e-7:
            raise ArithmeticError(
                "Enrichment fields are not orthogonal to the old magnetic trial."
            )
        # sqrt(dr) gives a Gram factor for the physical radial integral.
        phi *= np.sqrt(dw)
        raw = current_work_rows(
            src,
            phi,
            r,
            q,
            bundles,
            caps,
            coarse,
            fine,
            density,
            angular,
            cell,
            idx,
            added_orders=(parent + 1, last),
        )
        current[j, ids] = raw.T
        Z = phi.reshape(-1, len(ids))
        loads = toroidal_test_load(form, r, flat, mu, q)
        circuits[j, ids] = Z.T @ loads.reshape(len(Z), -1)
        # Form the 15 nearly cancelling currents before measuring work.
        combined = combined_parent_load(src, r, q, bundles, caps, coarse, parent, mixed)
        for cols, F in local_shell_loads(form, r, coarse, angular, q, cell):
            combined += F @ R[len(idx) + cols]
        differences[j, ids] = Z.T @ combined.reshape(len(Z), -1)
        del src, form, combined, loads, Z, phi
        print(f"Compact field: shell {i}, {len(ids)} active pairs", flush=True)
    write_packet(
        output,
        dict(
            shells=shells,
            radii=a["radii"],
            weights=a["weights"],
            current_factor=current,
            difference_factor=differences,
            circuit_factor=circuits,
            old_space_overlap=overlap,
            replaced=c["replaced"],
            paths=s["paths"],
        ),
        dict(
            scope=__doc__,
            geometry_sha256=gh,
            solution_sha256=sm["sha256"],
            baseline_sha256=pm["sha256"],
            coordinates_sha256=cm["sha256"],
            old_rule=[K, old, nv, q],
            fine_rule=[K, fine_order, nv, q],
            provenance=pr,
        ),
        source=__file__,
    )


def footprint_tail(folder, output, solution, candidate, footprint, part, shells):
    """Measure the high longitude orders on one toroidal field."""
    from surface_form import poisson_inverse

    pr = {}
    s, sm = read_arrays(solution, pr, keys=["old_indices"])
    c, cm = read_arrays(candidate, pr, keys=["equation_candidate", "drives"])
    h, hm = read_arrays(
        footprint, pr, keys=["paths", "maximizing_coefficients", "toroidal_cutoffs", "drives"]
    )
    t, tm = read_arrays(
        folder / "bisected-apex-poloidal-traces-20261126.npz", pr, keys=["paths", "endpoints"]
    )
    a, am = read_arrays(part, pr)
    geo, native, bundles, gh = physical_current_sources(folder, pr)
    assert all(m["geometry_sha256"] == gh for m in (sm, cm, hm, tm, am))
    assert cm["solution_sha256"] == sm["sha256"] and hm["candidate_sha256"] == cm["sha256"]
    assert am["solution_sha256"] == sm["compact_field_enrichment"]["reference_sha256"]
    assert am["sha256"] in sm["provenance"].values()
    np.testing.assert_array_equal(c["drives"], h["drives"])
    path = h["paths"].item()
    drive = h["maximizing_coefficients"][-1, 0]
    rate = c["equation_candidate"] @ drive
    ends = t["endpoints"][t["paths"].tolist().index(path)]
    circuit = a["paths"].tolist().index(path)
    bundles = bundles[:5]
    ids = np.array(
        [
            s["old_indices"].tolist().index(k)
            for k in native["regular"].shape[1] + np.arange(len(bundles))
        ]
    )
    K, old, nv, q = am["old_rule"]
    K1, fine, nv1, q1 = am["fine_rule"]
    assert (K, nv, q) == (K1, nv1, q1) and old < fine
    mu = np.stack(
        [cell_fourier_moments(np.array([v]), dv, fine, degree=0)[0, :, 0] for _, v, _, dv in ends]
    )
    harmonic = np.r_[0 : fine + 1, 1 : fine + 1]
    low = harmonic <= old
    first, stop = shells
    if (
        not 0 <= first < stop <= len(a["radii"])
        or not np.isin(np.arange(first, stop), a["shells"]).all()
    ):
        raise ValueError("Select shells covered by this compact-field packet.")
    voltages = np.zeros((stop - first, fine + 1))
    archive = np.zeros(stop - first)
    for j, i in enumerate(range(first, stop)):
        at = a["shells"].tolist().index(i)
        r, dw = a["radii"][i], a["weights"][i]
        active = np.array([k for k, b in enumerate(bundles) if r < b.apex + b.du], dtype=int)
        if not len(active) or r >= max(ends[:, 0] + ends[:, 2]):
            continue
        W = a["current_factor"][at, active].copy()
        W[:, a["replaced"]] = a["difference_factor"][at, active]
        mix = W @ rate
        archive[j] = a["circuit_factor"][at, active, circuit] @ mix
        form = shell_current_source(geo, native, r, am["fine_rule"]).form
        B = bundle_loads(form, r, [bundles[k] for k in active])
        load = compact_response_load(B, W[:, ids[active]], mix)
        coarse = SurfaceForm(
            form.patch,
            form.q,
            form.dual,
            form.normal,
            form.weights,
            charts=form.charts,
            intervals=K,
            m=old,
            degree=form.degree,
            bases=form.bases,
        )
        # The two geometries and metrics are identical. Reconstruct the
        # difference only to check it against the archived whole work.
        # The high-order measurement itself needs only the fine field.
        psi = poisson_inverse(form, rtol=1e-11)[0](load[..., None])[..., 0]
        psi[:, low] -= poisson_inverse(coarse, rtol=1e-11)[0](load[:, low, None])[..., 0]
        test = toroidal_test_load(form, r, ends, mu, q)[..., 0]
        voltages[j] = dw * np.bincount(harmonic, weights=np.sum(test * psi, axis=0))
        print("Compact-field longitude check: shell", i, flush=True)
    write_packet(
        output,
        dict(
            shells=np.arange(first, stop),
            apex_longitude_orders=np.arange(fine + 1),
            enrichment_per_order_V=sm["voltage_unit"] * voltages,
            archived_enrichment_V=sm["voltage_unit"] * archive,
            drive_coefficients=drive,
        ),
        dict(
            scope=footprint_tail.__doc__,
            geometry_sha256=gh,
            solution_sha256=sm["sha256"],
            candidate_sha256=cm["sha256"],
            path=path,
            base_field_order=old,
            fine_field_order=fine,
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "output", "solution"):
        p.add_argument(name, type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--order", type=int)
    mode.add_argument(
        "--footprint-tail", nargs=3, type=Path, metavar=("RATES", "HELD_OUT_WORK", "FIELD_PACKET")
    )
    p.add_argument("--shells", type=int, nargs=2, required=True)
    a = p.parse_args()
    if a.footprint_tail:
        footprint_tail(a.folder, a.output, a.solution, *a.footprint_tail, a.shells)
    else:
        assemble(a.folder, a.output, a.solution, a.order, *a.shells)
