"""Test the magnetic-energy budget on the saved enriched trajectory.

The volume field, its lower-ball continuation, and the work on each
electrical boundary are observed separately. In particular the mutual
energy of the closed currents with the sheets, other FACs, and both
boundary-potential fields is retained. Use two integration rules on
each unchanged history, independently of the ODE rows.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from experiments.igrf.spectral_energy import potential_modes
from kompe import MU0
from longitude_current_switch import checkpoint_sum
from longitude_trajectory_fields import current_extensions, observed_history, rotation_histories
from scipy.linalg import cholesky, eigvals, schur, solve, solve_triangular
from scipy.linalg.lapack import dtrsyl
from scipy.special import roots_legendre
from scripts.tools.boundary_flux_response import split_normal_mass
from scripts.tools.observe_coupled_fields import INNER, OUTER, read_arrays


def boundary_work(s, meta, name):
    """Integrate both boundary powers without time differencing."""
    ix = s[name + "_retained"]
    pick = np.ix_(ix, ix)
    mass, work = s["mass"][pick], s["work"][pick]
    x, v, avg = (s[name + "_" + k] for k in ("state", "rate", "mean"))
    gamma = meta["drive_scale"]
    dt = np.diff(s["times"])
    u = meta["units"]
    joule = u["magnetic_scale_T"] ** 2 * u["reference_radius_m"] ** 3 / MU0
    change = s.get(name + "_upper_step")
    if change is None:
        final = gamma * x[:, 0]
    else:
        # A differently oriented drive has a different equilibrium;
        # it is not a multiple of the old field.
        d = np.sqrt(np.diag(work))
        rhs = (s["unit_drive"] + change)[ix]
        final = solve(work / np.outer(d, d), -rhs / d) / d
    # In energy-scaled coordinates the decaying part satisfies y'=A y.
    # Its exact second moment solves A M + M A.T = [y y.T].
    scale = np.sqrt(np.diag(mass))
    L = cholesky((mass + mass.T) / (2 * np.outer(scale, scale)), lower=True)
    T = solve_triangular(L.T, np.eye(len(L)), lower=False) / scale[:, None]
    A, Q = schur(solve(T.T @ mass @ T, -T.T @ work @ T), output="real")
    rotation = T @ Q
    to_y = (Q.T @ L.T) * scale[None, :]
    Y = to_y @ (x - final[:, None])
    V = to_y @ v
    means = to_y @ (avg - final[:, None]) * dt
    derivative = np.linalg.norm(V - A @ Y) / np.linalg.norm(V)
    interval = np.linalg.norm(A @ means - np.diff(Y)) / np.linalg.norm(np.diff(Y))
    assert eigvals(A).real.max() < 0 and max(derivative, interval) < 2e-6, (derivative, interval)
    moments = []
    errors = []
    for y0, y1 in zip(Y.T[:-1], Y.T[1:], strict=True):
        rhs = np.outer(y1, y1) - np.outer(y0, y0)
        M, sf, info = dtrsyl(A, A, rhs, tranb="T")
        assert info == 0 and sf > 0
        M = (M + M.T) / (2 * sf)
        errors.append(float(np.linalg.norm(A @ M + M @ A.T - rhs) / np.linalg.norm(rhs)))
        moments.append(M)
    assert max(errors) < 1e-6
    out = {}
    for q in (5, 9):
        bounds = {}
        for side in ("lower", "upper"):
            stem = f"q{q}_{side}_"
            W = s[stem + "work"][pick]
            drive = s[stem + "drive"][ix]
            K = rotation.T @ W @ rotation
            quadratic = np.einsum("ij,tij->t", K, moments)
            bounds[side] = {}
            add = (
                (gamma - 1) * drive
                if change is None
                else (change[ix] if side == "upper" else np.zeros_like(drive))
            )
            for prefix, value, equilibrium, forcing in (
                ("", x, final, drive + add),
                ("induced_", x - x[:, :1], final - x[:, 0], add),
            ):
                power = joule * np.sum(value * (W @ value + forcing[:, None]), axis=0)
                linear = rotation.T @ ((W + W.T) @ equilibrium + forcing)
                steady = equilibrium @ (W @ equilibrium + forcing)
                energy = joule * (steady * dt + linear @ means + quadratic)
                bounds[side][prefix + "power_W"] = power.tolist()
                bounds[side][prefix + "work_J"] = energy.tolist()
        out[str(q)] = bounds
    return out, dict(
        derivative_relative=float(derivative),
        interval_mean_relative=float(interval),
        second_moment_residual=errors,
    )


def harmonic_radial_energy(levels, order):
    """Integrate two harmonic fields in the gap and lower ball."""
    chi = np.tile([1.0, 0.0], (len(levels), 1))
    U = np.tile([0.0, -1.0], (len(levels), 1))
    omega = 4 * np.pi / (2 * levels + 1)
    b = potential_modes(levels, INNER, chi, U)[0]
    G = (INNER**3 * omega / levels)[:, None, None] * (b[:, :, None] * b[:, None, :])
    z, w = roots_legendre(order)
    for r, dr in zip(
        (OUTER + INNER + (OUTER - INNER) * z) / 2, (OUTER - INNER) * w / 2, strict=True
    ):
        br, cf, _ = potential_modes(levels, r, chi, U)
        G += (omega * dr * r**2)[:, None, None] * (
            br[:, :, None] * br[:, None, :]
            + (levels * (levels + 1))[:, None, None] * cf[:, :, None] * cf[:, None, :]
        )
    return G


def measure(folder, history, native_dirs, output, *, rotations=None):
    """Compare the observed volume-field energy with boundary work."""
    pr = {}
    s, meta = observed_history(folder, history, pr)
    if rotations is not None:
        s, meta = rotation_histories(s, meta, rotations, pr)
    gh = meta["geometry_sha256"]

    def read(n, keys):
        a, m = read_arrays(folder / (n + "-20261119.npz"), pr, keys=keys)
        assert m["geometry_sha256"] == gh
        return a

    def doc(path):
        raw = path.read_bytes()
        pr[str(path)] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    oldbank = read(
        "all-103-orthogonal-poloidal-toroidal-and-perimeter-sectors-L128",
        ["poloidal_gram_by_degree"],
    )
    old_poloidal = oldbank["poloidal_gram_by_degree"].sum(0)
    a = read(
        "all-boundary-potentials-and-independent-perimeters-through192",
        ["potential_gram_by_degree"],
    )
    old_poloidal += a["potential_gram_by_degree"][128:192].sum(0)
    n = read(
        "native-both-boundaries-minus-actual-retained-scalar-energy-for-curved-fields",
        ["native_minus_matching_retained", "curved_band", "cuts"],
    )
    old_poloidal += n["native_minus_matching_retained"][
        n["curved_band"].tolist().index(24), n["cuts"].tolist().index(128)
    ].sum(0)
    old_poloidal += read(
        "curved-current-energy-zero-normal-orthogonality-and-solenoidal-interpolation",
        ["R22_total_split_flux"],
    )["R22_total_split_flux"]
    low = read(
        "low13-tube-Green-volume-with-source-resolved-panels-R22",
        ["old_low_poloidal_gram", "physical_two_boundary_normal", "degrees", "orders"],
    )
    high = read(
        "orthogonal-poloidal-volume-energy-of-curved-currents-degrees14-to24",
        ["direct", "old", "normal", "degrees", "orders"],
    )
    old_poloidal += high["direct"] - high["old"] - low["old_low_poloidal_gram"]
    tail = read(
        "complete-measured-poloidal-work-and-fixed-circuit-flux-through192",
        ["degrees", "source_gram_by_degree"],
    )
    old_poloidal += tail["source_gram_by_degree"][tail["degrees"] > 128].sum(0)
    pol = read(
        "longitude-current-poloidal-energy-and-compact-flux-L192-q288",
        ["source_normal", "source_mutual", "source_self", "degrees", "orders"],
    )
    ell = pol["degrees"]
    Nnew = pol["source_normal"]
    Nold = np.empty((2, len(ell), 103))
    for f, at, key in [
        (low, ell <= 13, "physical_two_boundary_normal"),
        (high, (ell > 13) & (ell <= 24), "normal"),
    ]:
        m = (f["degrees"] >= min(ell[at])) & (f["degrees"] <= max(ell[at]))
        np.testing.assert_array_equal(f["orders"][m], pol["orders"][at])
        Nold[:, at] = f[key][:, m]
    for n, at in [
        ("direct-FAC-sheet-and-two-potential-normal-fields-L128", (ell > 24) & (ell <= 128)),
        ("both-physical-boundary-normals-of-all-103-fields-through192", ell > 128),
    ]:
        f = read(n, ["total_normal", "degrees", "orders"])
        m = (f["degrees"] >= min(ell[at])) & (f["degrees"] <= max(ell[at]))
        np.testing.assert_array_equal(f["orders"][m], pol["orders"][at])
        Nold[:, at] = f["total_normal"][:, m]
    _, cn = split_normal_mass(ell, np.zeros((16, 16)), Nnew)
    pol_cross = pol["source_mutual"].sum(0) + cn @ Nold.reshape(-1, 103)
    pol_self = pol["source_self"].sum(0) + cn @ Nnew.reshape(-1, 16)
    sm = ell <= 24
    mid = (ell > 24) & (ell <= 128)
    lp = ell[sm]
    lh = ell[mid]
    orb = read("physical-normal-partner-potentials-25-128", ["free_potentials", "orders"])
    bank = read(
        "shared-magnetic-field-gram-and-perimeter-L128",
        ["degrees", "orders", "free_scalar_cross", "free_scalar_gram_by_degree"],
    )
    b = bank["degrees"] > 24
    np.testing.assert_array_equal(bank["orders"][b], orb["orders"])
    np.testing.assert_array_equal(orb["orders"], pol["orders"][mid])
    wt = -np.array([INNER**2, OUTER**2])[:, None] * (4 * np.pi / (2 * ell + 1))
    levels = np.arange(25, 129)
    high_gram = harmonic_radial_energy(levels, 80)
    coarse_gram = harmonic_radial_energy(levels, 48)
    replay = np.linalg.norm(
        high_gram - bank["free_scalar_gram_by_degree"][24:128]
    ) / np.linalg.norm(high_gram)
    assert replay < 1e-10
    if "tail_ids" in s:
        tail_modes = (ell > 128) & (ell <= meta["free_degree"])
        np.testing.assert_array_equal(pol["orders"][tail_modes], s["tail_orders"])
        np.testing.assert_array_equal(ell[tail_modes], s["tail_degrees"])
        tail_levels = np.arange(129, meta["free_degree"] + 1)
        tail_gram = harmonic_radial_energy(tail_levels, 80)
        G48 = harmonic_radial_energy(tail_levels, 48)
        radial_tail_control = float(np.linalg.norm(tail_gram - G48) / np.linalg.norm(tail_gram))
    rules = {}
    extensions = list(current_extensions(s))
    added_normals = {}
    for directory in native_dirs:
        cfg, new, check, hashes = checkpoint_sum(directory)
        pr.update(hashes)
        assert cfg["geometry_sha256"] == gh
        K, M, _, _, dr, loc = cfg["rule"]
        rule = f"k{K}-m{M}-global{dr}-local{loc}"
        torname = "all-103-physical-toroidal-current-fields-" + rule
        # The earlier packet stores its gradient under full_toroidal.
        mutual = new["mutual"] + pol_cross
        t = read(torname, None)
        tor_key = "gradient_toroidal" if "gradient_toroidal" in t else "full_toroidal"
        G = np.block(
            [[old_poloidal + t[tor_key], mutual.T], [mutual, pol_self + new["gradient_self"]]]
        )
        if extensions:
            tag = f"k{K}-m{M}"
            which = "coarse" if K == 48 else "fine"
            normals = [Nold, Nnew]
            for ids, prefix, source, _ in extensions:
                add = read(f"{prefix}-native-shell-work-{tag}", ["mutual", "gradient_self"])
                p = read(
                    f"{prefix}-{source}-{which}",
                    ["orders", "source_mutual", "source_self", "source_normal"],
                )
                np.testing.assert_array_equal(p["orders"], pol["orders"])
                normal = p["source_normal"]
                count = normal.shape[-1]
                assert count == len(ids)
                _, c = split_normal_mass(ell, np.zeros((count, count)), normal)
                mutual = add["mutual"] + p["source_mutual"].sum(0)
                mutual += c @ np.concatenate(normals, axis=-1).reshape(-1, len(G))
                own = (
                    add["gradient_self"] + p["source_self"].sum(0) + c @ normal.reshape(-1, count)
                )
                G = np.block([[G, mutual.T], [mutual, own]])
                normals.append(normal)
            added_normals[rule] = np.concatenate(normals[2:], axis=-1)
        rules[rule] = (G, check, tor_key)
    t = s["times"]
    nt = len(t)
    u = meta["units"]
    unit = u["magnetic_scale_T"] ** 2 * u["reference_radius_m"] ** 3 / MU0
    cases = []
    for setting in meta["rows"]:
        name = setting["case"]
        print("Energy:", name, flush=True)
        ix = s[name + "_retained"]
        Y = np.zeros((len(s["unit_drive"]), 3 * nt))
        x = s[name + "_state"]
        Y[ix] = np.column_stack((x, s[name + "_rate"], x - x[:, :1]))
        J = Y[s["current_ids"]]
        free = Y[88:1336].reshape(2, len(lp), -1)
        ph = (
            orb["free_potentials"] @ Y[1351 : s["longitude_ids"][0]]
            + s["high_free"] @ Y[s["partner_ids"]]
        )
        extra = np.zeros((3 * nt, 3 * nt))
        for side, r in enumerate((INNER, OUTER)):
            bnorm = potential_modes(lp, r, free[0], -free[1])[0]
            extra += free[side].T @ (wt[side, sm, None] * bnorm)
            mix = free[side].T @ (
                wt[side, sm, None] * (Nold[side, sm] @ J[:103] + Nnew[side, sm] @ J[103:])
            )
            extra += mix + mix.T
        mix = np.einsum(
            "bht,bhj,js->ts", ph, bank["free_scalar_cross"][:, b], J[:103], optimize=True
        )
        mix += np.einsum("bht,bh,bhj,js->ts", ph, wt[:, mid], Nnew[:, mid], J[103:], optimize=True)
        extra += (
            mix + mix.T + np.einsum("bht,hbc,chs->ts", ph, high_gram[lh - 25], ph, optimize=True)
        )
        if "tail_ids" in s:
            p = s["tail_free"] @ Y[s["tail_ids"]]
            currents = Nold[:, tail_modes] @ J[:103] + Nnew[:, tail_modes] @ J[103:]
            cross = np.einsum("bht,bh,bhs->ts", p, wt[:, tail_modes], currents, optimize=True)
            extra += (
                cross
                + cross.T
                + np.einsum(
                    "bht,hbc,chs->ts", p, tail_gram[ell[tail_modes] - 129], p, optimize=True
                )
            )
        bounds, schur_control = boundary_work(s, meta, name)
        net = {
            (int(q), key): np.asarray(sides["lower"][key]) + sides["upper"][key]
            for q, sides in bounds.items()
            for key in sides["lower"]
        }
        work = net[9, "work_J"]
        power = net[9, "power_W"]
        results = []
        for rule, (G, check, tor_key) in rules.items():
            if extensions:
                added = Y[np.concatenate([ids for ids, *_ in extensions])]
                combined = np.vstack((J, added))
                H = extra + combined.T @ G @ combined
                bn = added_normals[rule] @ added
                for at, phi in ((sm, free), (mid, ph), (tail_modes, p)):
                    cross = np.einsum("bht,bh,bhs->ts", phi, wt[:, at], bn[:, at], optimize=True)
                    H += cross + cross.T
            else:
                H = extra + J.T @ G @ J
            dE = (unit / 2) * np.diff(np.diag(H)[:nt])
            rate = unit * np.diag(H[:nt, nt : 2 * nt])
            de_ind = (unit / 2) * np.diff(np.diag(H)[2 * nt :])
            rate_ind = unit * np.diag(H[2 * nt :, nt : 2 * nt])
            work_ind = net[9, "induced_work_J"]
            results.append(
                dict(
                    rule=rule,
                    old_toroidal_field_measurement=tor_key,
                    native_checks=check,
                    field_energy_change_J=dE.tolist(),
                    field_energy_rate_W=rate.tolist(),
                    imbalance_J=(dE + work).tolist(),
                    imbalance_W=(rate + power).tolist(),
                    induced_field_energy_change_J=de_ind.tolist(),
                    induced_outward_work_J=work_ind.tolist(),
                    induced_imbalance_J=(de_ind + work_ind).tolist(),
                    induced_imbalance_W=(rate_ind + net[9, "induced_power_W"]).tolist(),
                    steady_mutual_imbalance_J=(dE + work - de_ind - work_ind).tolist(),
                    relative_interval_imbalance=float(
                        np.linalg.norm(dE + work) / np.linalg.norm(work)
                    ),
                )
            )
        cases.append(
            dict(
                case=name,
                boundary_powers=bounds,
                signed_net_outward_work_J=work.tolist(),
                coarse_minus_fine_work_J=(net[5, "work_J"] - work).tolist(),
                step_replay=schur_control,
                field_measurements=results,
            )
        )
    parent_score = doc(folder / "joint-four-trajectory-physical-validation-20261119.json")
    control = next(c for c in parent_score["corners"] if c["rule"] == meta["rule"])
    assert meta["original_history_sha256"] == control["trajectory_sha256"]
    parent_replay = {}
    if cases[0]["case"] == "parent":
        parent = next(x for x in cases[0]["field_measurements"] if x["rule"] == meta["rule"])
        error = np.asarray(parent["imbalance_J"]) - control["net_energy_defect_J"]
        parent_replay["parent_replay_imbalance_change_J"] = error.tolist()
    if "tail_ids" in s:
        parent_replay["extra_radial_48_vs_80_relative"] = radial_tail_control
    with output.open("x") as f:
        json.dump(
            dict(
                scope=__doc__,
                trajectory_sha256=meta["sha256"],
                geometry_sha256=gh,
                rule=meta["rule"],
                times_s=t.tolist(),
                cases=cases,
                **parent_replay,
                high_self_vs_analytic_relative=float(replay),
                high_self_rule_change_relative=float(
                    np.linalg.norm(high_gram - coarse_gram) / np.linalg.norm(high_gram)
                ),
                toroidal_mutual_note="The old/new native mutual uses reciprocity on the integrated field; its independence is tested by changing the angular and radial shell rule. Not a second independent mutual within one rule.",
                provenance=pr,
                executed_source=Path(__file__).read_text(),
                full_model_accepted=False,
            ),
            f,
            allow_nan=False,
            indent=2,
        )
    print(output, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("history", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("shell_directories", type=Path, nargs="+")
    p.add_argument(
        "--rotations", type=Path, help="Three rotated steps on the same physical space."
    )
    a = p.parse_args()
    measure(a.folder, a.history, a.shell_directories, a.output, rotations=a.rotations)
