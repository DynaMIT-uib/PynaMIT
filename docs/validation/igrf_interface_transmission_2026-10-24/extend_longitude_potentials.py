"""Extend the free boundary fields of the IGRF load-step experiment.

For degrees 129..P use the harmonic continuations of the two normal
fields of all physical current patterns. Orthogonalize in magnetic
energy, never against a measured voltage. Lower degrees keep their
original independent coordinates. Only the coordinate basis is fixed;
every potential amplitude is free to change in time.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from experiments.igrf.boundary_work import harmonic_load_work_grid
from experiments.igrf.spectral_energy import potential_traces_from_normal
from kompe import SHBasis
from scipy.linalg import eigvalsh, solve, solve_triangular
from scripts.tools.check_igrf_spectral_energy import source_pairings, source_synthesis
from scripts.tools.observe_coupled_fields import INNER, OUTER, read_arrays
from scripts.tools.solve_coupled_current_potential import equilibrated_load_step


def write_packet(path, data, report, *, source=__file__):
    """Save field arrays with their numerical provenance."""
    with path.with_suffix(".npz").open("xb") as stream:
        np.savez_compressed(stream, **data)
    with path.with_suffix(".npz").open("rb") as stream:
        report["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    report["executed_source"] = Path(source).read_text()
    report["full_model_accepted"] = False
    with path.with_suffix(".json").open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)


def assemble(folder, degree, output):
    """Measure added energy, surface work and circuit traces."""
    provenance = {}

    def packet(stem, keys):
        return read_arrays(folder / (stem + "-20261119.npz"), provenance, keys=keys)

    old, meta = packet(
        "equilibrated-longitude-current-step-k48-m48",
        ["mass", "current_ids", "partner_ids", "longitude_ids", "high_free"],
    )
    gh = meta["geometry_sha256"]

    def read(stem, keys):
        fields, report = packet(stem, keys)
        assert report["geometry_sha256"] == gh
        return fields

    old_norm = read(
        "both-physical-boundary-normals-of-all-103-fields-through192",
        ["degrees", "orders", "total_normal"],
    )
    new_norm = read(
        "longitude-current-poloidal-energy-and-compact-flux-L192-q288",
        ["degrees", "orders", "source_normal"],
    )
    basis = SHBasis(degree, degree, legendre_method="scipy")
    ell, az = np.asarray(basis.n), np.asarray(basis.m)
    high = ell > 128
    ls = ell[high]
    source = []
    for data, key in ((old_norm, "total_normal"), (new_norm, "source_normal")):
        use = (data["degrees"] > 128) & (data["degrees"] <= degree)
        np.testing.assert_array_equal(data["degrees"][use], ls)
        np.testing.assert_array_equal(data["orders"][use], az[high])
        source.append(data[key][:, use])
    normal = np.concatenate(source, axis=-1)
    ids = old["current_ids"]
    scale = np.sqrt(old["mass"][ids, ids])
    weight = -np.array([INNER**2, OUTER**2])[:, None] * 4 * np.pi / (2 * ls + 1)
    eye = np.broadcast_to(np.eye(2)[:, None], (2, len(ls), 2))
    lower, upper = potential_traces_from_normal(ls, eye)
    metric = np.stack((weight[0, :, None] * lower, -weight[1, :, None] * upper)).transpose(1, 0, 2)
    chol = np.linalg.cholesky(metric).transpose(0, 2, 1)
    vectors = (chol @ normal.transpose(1, 0, 2)).reshape(2 * len(ls), -1) / scale
    # The first three redundant coordinates have already-retained FAC
    # parts; their independent potential parts end at degree 80.
    active = np.setdiff1d(np.arange(len(ids)), [33, 34, 35])
    u, sv, _ = np.linalg.svd(vectors[:, active], full_matrices=False)
    cutoff = max(vectors.shape) * np.finfo(float).eps * sv[0]
    rank = np.count_nonzero(sv > cutoff)
    u = u[:, :rank]
    missed = np.linalg.norm(vectors - u @ (u.T @ vectors), axis=0)
    normals = np.linalg.solve(chol, u.reshape(len(ls), 2, rank)).transpose(1, 0, 2)
    chi, upper = potential_traces_from_normal(ls, normals)
    free = np.stack((chi, -upper))
    green = (weight[:, :, None] * free).reshape(-1, rank).T
    gram = green @ normals.reshape(-1, rank)
    np.testing.assert_allclose(gram, np.eye(rank), atol=4e-12)
    ns = old["mass"].shape[0]
    cross = np.zeros((ns, rank))
    cross[ids] = normal.reshape(-1, len(ids)).T @ green.T
    mid = (ell > 24) & (ell <= 128)
    low = ell <= 24
    hp = np.r_[1351 : old["longitude_ids"][0], old["partner_ids"]]
    base = read("physical-normal-partner-potentials-25-128", ["free_potentials", "orders"])
    np.testing.assert_array_equal(base["orders"], az[mid])
    partners = np.concatenate((base["free_potentials"], old["high_free"]), axis=-1)
    save = dict(
        tail_degrees=ls,
        tail_orders=az[high],
        tail_free=free,
        tail_normal=normals,
        H_cross=cross,
        H_self=gram,
    )
    for q in (9, 5):
        for side, name in enumerate(("lower", "upper")):
            a = read(
                f"longitude-L192-{name}-physical-work-q{q}",
                [
                    "degrees",
                    "orders",
                    "tensor",
                    "tensor_degrees",
                    "harmonic_test_current",
                    "current_test_harmonic_T",
                    "drive",
                ],
            )
            at = (a["degrees"] > 128) & (a["degrees"] <= degree)
            np.testing.assert_array_equal(a["orders"][at], az[high])
            phi = free[side]
            radius = (INNER, OUTER)[side]
            low_cols = 88 + (side * sum(low)) + np.arange(sum(low))
            right = np.zeros((ns, rank))
            left = np.zeros((rank, ns))
            right[ids] = a["current_test_harmonic_T"][at].T @ phi
            left[:, ids] = phi.T @ a["harmonic_test_current"][at]
            self_work = np.empty((rank, rank))
            pts, tensor = harmonic_load_work_grid(
                degree, a["tensor"][a["tensor_degrees"] <= 2 * degree], method="ducc"
            )
            for start in range(0, rank, 4):
                cols = slice(start, min(start + 4, rank))
                c = np.zeros((2, len(ell), cols.stop - start))
                c[1, high] = phi[:, cols]
                K = source_synthesis(pts, basis, c, vector=True, method="ducc") / radius
                r = source_pairings(pts, basis, tensor @ K, vector=True, method="ducc")[1] / radius
                adjoint = (
                    r
                    if side
                    else source_pairings(
                        pts, basis, tensor.swapaxes(1, 2) @ K, vector=True, method="ducc"
                    )[1]
                    / radius
                )
                right[low_cols, cols] = r[low]
                left[cols, low_cols] = adjoint[low].T
                right[hp, cols] = partners[side].T @ r[mid]
                left[cols, hp] = adjoint[mid].T @ partners[side]
                self_work[:, cols] = phi.T @ r[high]
            k = f"q{q}_{name}_"
            save.update(
                {
                    k + "right": right,
                    k + "left": left,
                    k + "self": self_work,
                    k + "drive": phi.T @ a["drive"][at],
                }
            )
            print(degree, q, name, rank, flush=True)
    ribbon = read(
        "longitude-L192-harmonic-voltages-and-patch-currents", ["degrees", "orders", "q1_voltage"]
    )
    solid = read(
        "closed-circuit-field-energy-and-independent-flux-L192",
        ["scalar_weights", "degrees", "orders"],
    )
    at = (solid["degrees"] > 128) & (solid["degrees"] <= degree)
    np.testing.assert_array_equal(solid["orders"], ribbon["orders"])
    np.testing.assert_array_equal(solid["orders"][at], az[high])
    circuits = [0, 1, 2, 3, 4, 5, 6, 9]
    unit = 1e3 * meta["units"]["magnetic_scale_T"] * meta["units"]["reference_radius_m"] ** 2
    flux = np.take(solid["scalar_weights"][1][:, at], circuits, axis=-1).transpose(2, 0, 1)
    save["tail_flux_mWb"] = unit * np.einsum(
        "ish,shj->ij", flux, free * np.array([1, -1])[:, None, None], optimize=True
    )
    save["tail_voltage_mV"] = 1e3 * np.einsum(
        "ish,shj->ij", ribbon["q1_voltage"][12:][:, :, at], free, optimize=True
    )
    write_packet(
        output,
        save,
        dict(
            scope=__doc__,
            geometry_sha256=gh,
            degree=degree,
            rank=int(rank),
            rank_cutoff=float(cutoff),
            singular_values=sv.tolist(),
            omitted_normal_norm_over_total_field_norm=missed.tolist(),
            current_ids=ids.tolist(),
            reference_history=meta["sha256"],
            provenance=provenance,
        ),
    )


def potential_equivalence(folder, s, retained, provenance):
    """Unmix the four FAC-free potentials and compare their fields."""
    space, _ = read_arrays(
        folder / "coupled-balanced-current-potential-response-space-20261118.npz",
        provenance,
        keys=["parent33_to_parent37", "basis", "broad_current"],
    )
    columns = solve_triangular(space["parent33_to_parent37"], np.eye(37)[:, 33:])
    current_map = space["basis"][: len(space["broad_current"]), :37]
    scale = np.linalg.norm(abs(current_map) @ abs(columns), axis=0)
    fac = np.linalg.norm(current_map @ columns, axis=0) / scale
    H, W, f = s["mass"], s["work"], s["unit_drive"]
    original = np.zeros((len(f), 4))
    original[:37] = columns
    free = np.setdiff1d(retained, s["current_ids"])
    difference = original.copy()
    difference[free] = -solve(H[np.ix_(free, free)], H[free, :37] @ columns, assume_a="pos")
    errors = {}
    for name, A in (("energy", H), ("trial_work", W), ("test_work", W.T)):
        scale = np.sqrt(A[retained, retained])[:, None]
        errors[name] = (
            np.linalg.norm((A @ difference)[retained] / scale, axis=0)
            / np.linalg.norm((A @ original)[retained] / scale, axis=0)
        ).tolist()
    for name, A in (
        ("eight_fluxes", s["compact_flux_mWb"]),
        ("eight_voltages", s["compact_voltage_mV"]),
    ):
        errors[name] = (
            np.linalg.norm(A @ difference, axis=0) / np.linalg.norm(A @ original, axis=0)
        ).tolist()
    errors["FAC_cancellation_relative"] = fac.tolist()
    return errors


def evolve(folder, history, extension, output, response_count=None):
    """Verify equivalent field coordinates and evolve the upper step."""
    provenance = {}
    s, m = read_arrays(history, provenance)
    ext, em = read_arrays(extension, provenance)
    assert m["geometry_sha256"] == em["geometry_sha256"]
    np.testing.assert_array_equal(s["current_ids"], em["current_ids"])
    degree = em["degree"]
    ix0 = s["both_retained"]
    ns = len(s["unit_drive"])
    end = np.arange(ns, ns + em["rank"])
    response = "mid_free" in ext
    if response:
        assert em["original_extension_sha256"] == m["extension_sha256"]
    if response and (response_count is None or response_count not in range(1, len(end) + 1)):
        raise ValueError("Select the number of independent surface-response fields.")
    s["mass"] = np.block([[s["mass"], ext["H_cross"]], [ext["H_cross"].T, ext["H_self"]]])
    for q in (5, 9):
        for name in ("lower", "upper"):
            k = f"q{q}_{name}_"
            s[k + "work"] = np.block(
                [[s[k + "work"], ext[k + "right"]], [ext[k + "left"], ext[k + "self"]]]
            )
            s[k + "drive"] = np.r_[s[k + "drive"], ext[k + "drive"]]
    H = s["mass"]
    W = s["work"] = s["q9_lower_work"] + s["q9_upper_work"]
    drive = s["unit_drive"] = s["q9_lower_drive"] + s["q9_upper_drive"]
    F = s["compact_flux_mWb"] = np.column_stack((s["compact_flux_mWb"], ext["tail_flux_mWb"]))
    E = s["compact_voltage_mV"] = np.column_stack(
        (s["compact_voltage_mV"], ext["tail_voltage_mV"])
    )
    ix = np.r_[ix0, end[:response_count]]
    errors = potential_equivalence(folder, s, ix, provenance)
    # Its FAC belongs to the retained parent currents. Its independent
    # potential occupies 81..192, so only the full band replaces it.
    ix = np.setdiff1d(ix, [36]) if degree == 192 else ix
    hk = H[np.ix_(ix, ix)]
    wk = W[np.ix_(ix, ix)]
    scale = np.sqrt(np.diag(hk))
    wscale = np.sqrt(np.diag(wk))
    mine = eigvalsh((hk + hk.T) / (2 * np.outer(scale, scale)), subset_by_index=[0, 0])[0]
    passive = eigvalsh((wk + wk.T) / (2 * np.outer(wscale, wscale)), subset_by_index=[0, 0])[0]
    report = dict(
        scope=__doc__,
        geometry_sha256=m["geometry_sha256"],
        rule=m["rule"],
        units=m["units"],
        drive_scale=m["drive_scale"],
        free_degree=degree,
        original_history_sha256=m["original_history_sha256"],
        parent_p128_sha256=m.get("parent_p128_sha256", m["sha256"]),
        preceding_history_sha256=m["sha256"],
        additional_surface_response_modes=response_count,
        extension_sha256=em["sha256"],
        harmonic_partner_rank=em["rank"],
        physical_potential_equivalence=errors,
        donor36_retained=36 in ix,
        positive_scaled_mass=float(mine),
        positive_passive_work=float(passive),
        provenance=provenance,
    )
    t = s["times"]
    if min(mine, passive) <= 0:
        write_packet(output, dict(retained=ix, mass=hk, work=wk), dict(report, solver_ran=False))
        return
    x, v, avg, pre = equilibrated_load_step(hk, wk, drive[ix], t, drive_scale=m["drive_scale"])
    duration = np.r_[np.ones(len(t)), np.diff(t)]
    vel = np.column_stack((v, np.diff(x, axis=1))) - pre[:, None] * duration
    changed = np.column_stack((x, avg * np.diff(t))) - x[:, :1] * duration
    observe = F[:, ix] @ vel + E[:, ix] @ changed
    tag = "k48-m48" if m["rule"].startswith("k48") else "k64-m80"
    control = (
        folder / f"longitude-normal-band-edge-and-current-work-increments-{tag}-20261119.json"
    )
    raw = control.read_bytes()
    provenance[str(control)] = hashlib.sha256(raw).hexdigest()
    switches = json.loads(raw)
    assert switches["trajectory_sha256"] == report["parent_p128_sha256"]
    reference = next(
        r["signed_mV"]
        for r in switches["rows"]
        if r["longitude_order"] == 8
        and r["free_degree"] == degree
        and r["donor36_retained"] == (degree < 192)
    )
    row = dict(
        case="both",
        eight_signed_mV_then_mWb=observe.tolist(),
        steady_eight_mV=(F[:, ix] @ pre + E[:, ix] @ x[:, 0]).tolist(),
        withheld_rms_mV_then_mWb=np.sqrt(np.mean(observe[5:] ** 2, axis=0)).tolist(),
        retained_rms_mV_then_mWb=np.sqrt(np.mean(observe[:5] ** 2, axis=0)).tolist(),
        independent_normal_switch_eight_max_mV=float(max(abs(observe[:, 0] - reference))),
        prestep_over_switch_magnetic_norm=float(
            np.sqrt((pre @ hk @ pre) / (vel[:, 0] @ hk @ vel[:, 0]))
        ),
    )
    save = {
        k: a
        for k, a in s.items()
        if not k.startswith(("parent_", "currents_", "partners_", "both_"))
    }
    if response:
        # One physical potential can span both disjoint harmonic bands.
        # The shared state coordinate contributes once in each band.
        for key in ("free", "normal"):
            save["high_" + key] = np.concatenate((s["high_" + key], ext["mid_" + key]), axis=-1)
            save["tail_" + key] = np.concatenate((s["tail_" + key], ext["tail_" + key]), axis=-1)
        save["partner_ids"] = np.r_[s["partner_ids"], end]
        save["tail_ids"] = np.r_[s["tail_ids"], end]
    else:
        save.update(
            {k: ext[k] for k in ("tail_degrees", "tail_orders", "tail_free", "tail_normal")}
        )
        save["tail_ids"] = end
    save.update(both_state=x, both_rate=v, both_mean=avg, both_pre_rate=pre, both_retained=ix)
    write_packet(output, save, dict(report, solver_ran=True, times_s=t.tolist(), rows=[row]))
    print(
        degree,
        tag,
        row["withheld_rms_mV_then_mWb"],
        row["independent_normal_switch_eight_max_mV"],
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    a = modes.add_parser("assemble")
    a.add_argument("folder", type=Path)
    a.add_argument("degree", type=int, choices=(176, 192))
    a.add_argument("output", type=Path)
    e = modes.add_parser("evolve")
    e.add_argument("--response-count", type=int)
    for name in ("folder", "history", "extension", "output"):
        e.add_argument(name, type=Path)
    audit = modes.add_parser("audit")
    audit.add_argument("folder", type=Path)
    audit.add_argument("output", type=Path)
    audit.add_argument("histories", type=Path, nargs="+")
    args = parser.parse_args()
    if args.mode == "assemble":
        assemble(args.folder, args.degree, args.output)
    elif args.mode == "evolve":
        evolve(args.folder, args.history, args.extension, args.output, args.response_count)
    else:
        provenance = {}
        rows = []
        for path in args.histories:
            s, meta = read_arrays(
                path,
                provenance,
                keys=[
                    "mass",
                    "work",
                    "unit_drive",
                    "current_ids",
                    "compact_flux_mWb",
                    "compact_voltage_mV",
                    "both_retained",
                ],
            )
            retained = np.union1d(s["both_retained"], [36])
            rows.append(
                dict(
                    history_sha256=meta["sha256"],
                    degree=meta["free_degree"],
                    rule=meta["rule"],
                    errors=potential_equivalence(args.folder, s, retained, provenance),
                )
            )
        with args.output.open("x") as file:
            json.dump(
                dict(
                    scope="The four FAC-free physical directions, not the individual mixed solver columns. Supersedes donor36_representative_errors in the original four run reports; the evolution equations and trajectories are unchanged.",
                    bands=[[1, 24], [25, 48], [49, 80], [81, 192]],
                    rows=rows,
                    provenance=provenance,
                    executed_source=Path(__file__).read_text(),
                ),
                file,
                allow_nan=False,
                indent=2,
            )
