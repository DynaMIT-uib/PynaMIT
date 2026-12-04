"""Evolve missing boundary fields without fitting a Faraday circuit.

Take the magnetic normal-rate defects of the two spheres on a training
history. Remove the fields already in its trial space in physical
magnetic energy. The remaining shapes become independent dynamical
coordinates in a new evolution. Form their magnetic and electrical
work from the held-fixed physical model; do not prescribe amplitudes.
"""

import argparse
from pathlib import Path

import numpy as np
from experiments.igrf.boundary_work import harmonic_load_work_grid
from experiments.igrf.spectral_energy import potential_modes, potential_traces_from_normal
from extend_longitude_potentials import write_packet
from kompe import SHBasis
from longitude_trajectory_fields import current_extensions, observed_history
from scripts.tools.check_igrf_spectral_energy import source_pairings, source_synthesis
from scripts.tools.observe_coupled_fields import INNER, OUTER, read_arrays


def assemble(folder, history, residuals, output, *, current_partners=False):
    """Give new normal fields their own free potential coordinates."""
    provenance = {}
    with np.load(history) as header:
        local_parent = "local_current_ids" in header or "added_current_ids" in header
    if local_parent:
        s, tr = observed_history(folder, history, provenance)
    else:
        s, tr = read_arrays(
            history,
            provenance,
            keys=[
                "unit_drive",
                "current_ids",
                "longitude_ids",
                "partner_ids",
                "high_free",
                "high_normal",
                "tail_ids",
                "tail_free",
                "tail_normal",
                "tail_degrees",
                "tail_orders",
                "both_retained",
            ],
        )
    if current_partners:
        res, rm = read_arrays(
            residuals, provenance, keys=["degrees", "orders", "normal", "source_normal"]
        )
        measured, check = res["normal"], res["source_normal"]
        snapshots = list(range(measured.shape[-1]))
    else:
        res, rm = read_arrays(
            residuals,
            provenance,
            keys=["degrees", "orders", "q5_missing_normal", "q9_missing_normal"],
        )
        assert rm["trajectory_sha256"] == tr["sha256"]
        measured, check = res["q9_missing_normal"], res["q5_missing_normal"]
        # The switch increment is exactly in the original space.
        snapshots = [0, 2, 3, 4, 5, 6, 7]
    assert rm["geometry_sha256"] == tr["geometry_sha256"] and tr["free_degree"] == 192

    def read(stem, keys):
        a, m = read_arrays(folder / (stem + "-20261119.npz"), provenance, keys=keys)
        assert m["geometry_sha256"] == tr["geometry_sha256"]
        return a

    Y = SHBasis(192, 192, legendre_method="scipy")
    ell, az = np.asarray(Y.n), np.asarray(Y.m)
    np.testing.assert_array_equal(az, res["orders"])
    old = read(
        "physical-normal-partner-potentials-25-128",
        ["degrees", "orders", "free_potentials", "both_normals"],
    )
    mid = (ell > 24) & (ell <= 128)
    tail = ell > 128
    high = ell > 24
    ls = ell[high]
    np.testing.assert_array_equal(az[mid], old["orders"])
    np.testing.assert_array_equal(az[tail], s["tail_orders"])
    if local_parent:
        for at, name in ((mid, "high"), (tail, "tail")):
            lower, upper = s[name + "_free"]
            s[name + "_normal"] = np.stack(
                [potential_modes(ell[at], r, lower, -upper)[0] for r in (INNER, OUTER)]
            )
    dofs = np.r_[1351 : s["longitude_ids"][0], s["partner_ids"]]
    blocks = [
        (
            mid,
            dofs,
            np.concatenate((old["free_potentials"], s["high_free"]), axis=-1),
            np.concatenate((old["both_normals"], s["high_normal"]), axis=-1),
        ),
        (tail, s["tail_ids"], s["tail_free"], s["tail_normal"]),
    ]
    weight = -np.array([INNER**2, OUTER**2])[:, None] * 4 * np.pi / (2 * ell + 1)
    lower, upper = potential_traces_from_normal(
        ls, np.broadcast_to(np.eye(2)[:, None], (2, len(ls), 2))
    )
    G = np.stack((weight[0, high, None] * lower, -weight[1, high, None] * upper)).transpose(
        1, 0, 2
    )
    root = np.linalg.cholesky(G).transpose(0, 2, 1)
    used = np.intersect1d(s["both_retained"], np.union1d(dofs, s["tail_ids"]))
    old_space = np.zeros((len(ls), 2, len(used)))
    for at, ids, _, normals in blocks:
        sel = np.isin(ids, used)
        loc = np.searchsorted(used, ids[sel])
        old_space[np.ix_(np.flatnonzero(at[high]), np.arange(2), loc)] = root[at[high]] @ normals[
            :, :, sel
        ].transpose(1, 0, 2)
    U = old_space.reshape(-1, len(used))
    np.testing.assert_allclose(U.T @ U, np.eye(len(used)), atol=1e-10)
    v = (root @ measured[:, high].transpose(1, 0, 2)).reshape(2 * len(ls), -1)[:, snapshots]
    repeat = (root @ check[:, high].transpose(1, 0, 2)).reshape(2 * len(ls), -1)[:, snapshots]
    q_check = np.linalg.norm(v - repeat, axis=0) / np.linalg.norm(v, axis=0)
    # Remove only the already represented magnetic field. No
    # electric voltage or magnetic-field amplitude is prescribed.
    Q = np.empty_like(v)
    retained = []
    diagonal = []
    rank = 0
    for i, vec in enumerate(v.T):
        d = vec.copy()
        for _ in range(2):
            d -= U @ (U.T @ d)
            d -= Q[:, :rank] @ (Q[:, :rank].T @ d)
        size = np.linalg.norm(d)
        diagonal.append(float(size / np.linalg.norm(vec)))
        if size > np.finfo(float).eps * len(d) * np.linalg.norm(vec):
            Q[:, rank] = d / size
            retained.append(snapshots[i])
            rank += 1
    Q = Q[:, :rank]
    coordinates = Q.T @ v
    remaining = v - U @ (U.T @ v) - Q @ coordinates
    missed = np.linalg.norm(remaining, axis=0) / np.linalg.norm(v, axis=0)
    np.testing.assert_allclose(missed, 0, atol=3e-10)
    norm = np.zeros((2, len(ell), rank))
    norm[:, high] = np.linalg.solve(root, Q.reshape(len(ls), 2, rank)).transpose(1, 0, 2)
    chi, upper = potential_traces_from_normal(ell, norm)
    free = np.stack((chi, -upper))
    weighted = weight[:, :, None] * free
    gram = weighted.reshape(-1, rank).T @ norm.reshape(-1, rank)
    np.testing.assert_allclose(gram, np.eye(rank), atol=3e-12)
    ns = len(s["unit_drive"])
    cross = np.zeros((ns, rank))
    base_ids = s["current_ids"]
    groups = list(current_extensions(s))
    ids = np.concatenate((base_ids, *(idx for idx, *_ in groups)))
    new = read(
        "longitude-current-poloidal-energy-and-compact-flux-L192-q288", ["normal", "orders"]
    )
    np.testing.assert_array_equal(az, new["orders"])
    N = np.zeros((2, len(ell), len(ids)))
    N[:, :, 103 : len(base_ids)] = new["normal"]
    first = len(base_ids)
    for idx, prefix, poloidal, _ in groups:
        local = read(f"{prefix}-{poloidal}-" + tr["source_rule"], ["normal", "orders"])
        np.testing.assert_array_equal(local["orders"], az)
        N[:, :, first : first + len(idx)] = local["normal"]
        first += len(idx)
    for at, stem in (
        (mid, "direct-FAC-sheet-and-two-potential-normal-fields-L128"),
        (tail, "both-physical-boundary-normals-of-all-103-fields-through192"),
    ):
        a = read(stem, ["degrees", "orders", "total_normal"])
        pick = (a["degrees"] >= min(ell[at])) & (a["degrees"] <= max(ell[at]))
        np.testing.assert_array_equal(az[at], a["orders"][pick])
        N[:, at, :103] = a["total_normal"][:, pick]
    cross[ids] = N.reshape(-1, len(ids)).T @ weighted.reshape(-1, rank)
    for at, ix, _, normals in blocks:
        cross[ix] += normals.reshape(-1, len(ix)).T @ weighted[:, at].reshape(-1, rank)
    save = dict(
        H_cross=cross,
        H_self=gram,
        mid_free=free[:, mid],
        mid_normal=norm[:, mid],
        tail_free=free[:, tail],
        tail_normal=norm[:, tail],
        input_normal_coordinates=coordinates,
    )
    for q in (5, 9):
        for side, name in enumerate(("lower", "upper")):
            a = read(
                f"longitude-L192-{name}-physical-work-q{q}",
                ["orders", "tensor", "harmonic_test_current", "current_test_harmonic_T", "drive"],
            )
            np.testing.assert_array_equal(az, a["orders"])
            phi = free[side]
            pts, R = harmonic_load_work_grid(192, a["tensor"], method="ducc")
            radius = (INNER, OUTER)[side]
            K = (
                source_synthesis(pts, Y, np.stack((0 * phi, phi)), vector=True, method="ducc")
                / radius
            )
            right = source_pairings(pts, Y, R @ K, vector=True, method="ducc")[1] / radius
            adj = (
                right
                if side
                else source_pairings(pts, Y, R.swapaxes(1, 2) @ K, vector=True, method="ducc")[1]
                / radius
            )
            left = np.zeros((rank, ns))
            trial = np.zeros((ns, rank))
            trial[base_ids] = a["current_test_harmonic_T"].T @ phi
            left[:, base_ids] = phi.T @ a["harmonic_test_current"]
            for idx, prefix, _, electric in groups if side == 0 else ():
                boundary = read(
                    f"{prefix}-{electric}-q{q}",
                    ["orders", "new_test_harmonic", "harmonic_test_new"],
                )
                np.testing.assert_array_equal(boundary["orders"], az)
                trial[idx] = boundary["new_test_harmonic"] @ phi
                left[:, idx] = phi.T @ boundary["harmonic_test_new"]
            lo = np.arange(sum(~high)) + 88 + side * sum(~high)
            trial[lo] = right[~high]
            left[:, lo] = adj[~high].T
            for at, ix, previous, _ in blocks:
                trial[ix] += previous[side].T @ right[at]
                left[:, ix] += adj[at].T @ previous[side]
            k = f"q{q}_{name}_"
            save.update(
                {
                    k + "right": trial,
                    k + "left": left,
                    k + "self": phi.T @ right,
                    k + "drive": phi.T @ a["drive"],
                }
            )
    solid = read(
        "closed-circuit-field-energy-and-independent-flux-L192", ["scalar_weights", "orders"]
    )
    traces = read("longitude-L192-harmonic-voltages-and-patch-currents", ["q1_voltage", "orders"])
    np.testing.assert_array_equal(az, solid["orders"])
    np.testing.assert_array_equal(az, traces["orders"])
    F = np.take(solid["scalar_weights"][1], [0, 1, 2, 3, 4, 5, 6, 9], axis=-1).transpose(2, 0, 1)
    unit = 1e3 * tr["units"]["reference_radius_m"] ** 2 * tr["units"]["magnetic_scale_T"]
    save["tail_flux_mWb"] = unit * np.einsum(
        "ibh,bhj->ij", F, free * np.array([1, -1])[:, None, None], optimize=True
    )
    save["tail_voltage_mV"] = 1e3 * np.einsum(
        "ibh,bhj->ij", traces["q1_voltage"][12:], free, optimize=True
    )
    write_packet(
        output,
        save,
        dict(
            scope=(
                "Free harmonic continuations of the local physical current normals. "
                "Current and potential amplitudes evolve independently."
                if current_partners
                else __doc__
            ),
            geometry_sha256=tr["geometry_sha256"],
            degree=192,
            rank=rank,
            **({} if local_parent else {"original_extension_sha256": tr["extension_sha256"]}),
            training_history_sha256=tr["sha256"],
            residual_sha256=rm["sha256"],
            training_columns=retained,
            remaining_fraction_before_normalizing=diagonal,
            comparison="field vs source normals" if current_partners else "q5 vs q9 rate",
            input_comparison_relative=q_check.tolist(),
            unrepresented_relative=missed.tolist(),
            current_ids=ids.tolist(),
            provenance=provenance,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "history", "residuals", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--current-partners", action="store_true")
    a = p.parse_args()
    assemble(a.folder, a.history, a.residuals, a.output, current_partners=a.current_partners)
