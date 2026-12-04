"""Check physical Faraday work on each added closed-current test.

The same physical tests are withheld on the parent trajectory and
retained on the refined one. Integrate the electric field on both
footprints and the source and gradient work of the magnetic field over
the gap. Report mV per unit of transported current, not the arbitrary
scale of a cubic basis coefficient.
"""

import argparse
from pathlib import Path

import numpy as np
from experiments.igrf.spectral_energy import potential_modes
from extend_longitude_potentials import write_packet
from global_current_refinement import extension_modes
from longitude_trajectory_fields import (
    baseline_current_normals,
    current_extensions,
    free_boundary_scalars,
    observed_history,
    step_response_columns,
)
from numpy.polynomial import Legendre, Polynomial
from scripts.tools.boundary_flux_response import split_normal_mass
from scripts.tools.observe_coupled_fields import INNER, OUTER, read_arrays
from scripts.tools.observe_ribbon_normal_lift import normal_flux_moments


def ribbon_work_change(before, after, traces, reference):
    """Separate circuit changes in the original physical coordinates."""
    s0, m0 = before
    s, m = after
    x0, v0, drive0, duration = step_response_columns(s0, m0)
    x, v, drive, dt = step_response_columns(s, m)
    np.testing.assert_array_equal(dt, duration)
    np.testing.assert_array_equal(drive0, drive)
    n0 = len(x0)
    x[:n0] -= x0
    v[:n0] -= v0
    physical = np.concatenate((s0["current_ids"], *(ids for ids, *_ in current_extensions(s0))))
    added = "added" if "added_current_ids" in s else "local"
    groups = {
        "original_currents": physical,
        "original_potentials": np.setdiff1d(np.arange(n0), physical),
        "added_currents": s[added + "_current_ids"],
        "added_potentials": s[added + "_partner_ids"],
    }
    np.testing.assert_array_equal(
        np.sort(np.concatenate(list(groups.values()))), np.arange(len(x))
    )
    parts = {}
    for field, matrix, delta in (("electric", "electric_V", x), ("magnetic", "flux_Wb", v)):
        # The applied voltage is unchanged. Reconstruct both measured
        # changes separately, not just their nearly cancelling sum.
        operator = traces["q64_" + matrix]
        for label, ids in groups.items():
            parts[label + "_" + field] = 1e3 * (operator[:, ids] @ delta[ids]) * dt
        diff = traces["both_q64_" + field] - reference["both_q64_" + field]
        diff[:, 1:] -= diff[:, :1] * dt[1:]
        np.testing.assert_allclose(
            sum(parts[g + "_" + field] for g in groups), diff, rtol=2e-7, atol=2e-7
        )
    return parts


def compare(folder, tag, local, output, *, ribbons=None):
    """Measure return voltage and physical flux without an ODE row."""
    pr = {}
    s1, m1 = observed_history(folder, local, pr)
    if "periodic_current_ids" in s1:
        prefix = s1["periodic_prefix"]
        parent_prefix = "global-meridional-3x3"
        added_id = "periodic_current_ids"
        modes = s1["modes"]
        # Half the unsigned FAC on one leg: w integrates to one and
        # each sine/cosine density has longitude integral of |g| = 4.
        transport = np.full(len(modes), 2.0)
    elif "global_current_ids" in s1:
        prefix = "global-meridional-3x3"
        parent_prefix = "local-8x32"
        added_id = "global_current_ids"
        # Current normalisation: half the total unsigned transported FAC
        # on one leg. I^u = D(x) g(v), x in [-1,1]; the absolute
        # derivative integrates to the variation between extrema.
        modes = extension_modes()[1]
        np.testing.assert_array_equal(s1["modes"], modes)
        transport = np.empty(len(modes))
        for i, (p, m) in enumerate(modes):
            D = Polynomial([1, 0, -1]) ** 2 * Legendre.basis(p).convert(kind=Polynomial)
            roots = D.deriv().roots()
            interior = roots[np.isreal(roots)].real
            knots = np.r_[-1, np.sort(interior[abs(interior) < 1]), 1]
            transport[i] = 0.5 * abs(np.diff(D(knots))).sum() * (4 if m else 2 * np.pi)
    else:
        parent_prefix = None
        prefix = "local-8x32"
        added_id = "local_current_ids"
        # A full cardinal cubic integrates to one apex spacing and
        # has maximum 2/3 in longitude.
        transport = np.full(25, (OUTER - INNER) / 8 * 2 / 3)
    if parent_prefix:
        parent = f"{parent_prefix}-coupled-{tag}-{m1['source_rule']}"
    else:
        parent = "equilibrated-longitude-current-step-P192-" + tag
    _, actual_prefix, pol, lower = list(current_extensions(s1))[-1]
    assert actual_prefix == prefix
    states = [observed_history(folder, folder / (parent + "-20261119.npz"), pr), (s1, m1)]
    s0, m0 = states[0]
    assert m1["parent" if parent_prefix else "parent_history_sha256"] == m0["sha256"]
    parent_groups = list(current_extensions(s0))
    ids = np.concatenate((s0["current_ids"], *(idx for idx, *_ in parent_groups)))

    def read(stem, keys):
        a, m = read_arrays(folder / (stem + "-20261119.npz"), pr, keys=keys)
        assert m["geometry_sha256"] == m0["geometry_sha256"]
        return a

    shapes = read("physical-normal-partner-potentials-25-128", ["free_potentials", "orders"])
    tor = read(prefix + "-native-shell-work-" + tag, ["gradient_self", "mutual"])
    unit = 1e3 * m0["units"]["magnetic_scale_T"] * m0["units"]["reference_radius_m"] ** 2
    scale = unit / transport[:, None]
    save = {}
    rows = []
    total_normals = []
    for q, rule in ((5, "coarse"), (9, "fine")):
        p = read(
            f"{prefix}-{pol}-{rule}",
            ["source_mutual", "source_self", "source_normal", "degrees", "orders"],
        )
        b = read(
            f"{prefix}-{lower}-q{q}",
            ["new_test_old", "new_test_new", "new_test_harmonic", "orders"],
        )
        ell, az = p["degrees"], p["orders"]
        np.testing.assert_array_equal(az, b["orders"])
        old = baseline_current_normals(read, ell, az)
        for _, stem, poloidal, _ in parent_groups:
            previous = read(f"{stem}-{poloidal}-{rule}", ["source_normal"])
            old = np.concatenate((old, previous["source_normal"]), axis=-1)
        count = len(transport)
        _, C = split_normal_mass(ell, np.zeros((count, count)), p["source_normal"])
        for (s, m), label in zip(states, ("withheld", "retained"), strict=True):
            X, V, _, duration = step_response_columns(s, m)
            phi = free_boundary_scalars(s, m, ell, az, np.column_stack((X, V)), shapes)
            phi, pv = np.split(phi, 2, axis=-1)
            J, Jdot = X[ids], V[ids]
            normal = old @ Jdot
            F = (tor["mutual"] + p["source_mutual"].sum(0)) @ Jdot
            E = b["new_test_old"] @ J + b["new_test_harmonic"] @ phi[0]
            if added_id in s:
                loc = s[added_id]
                normal += p["source_normal"] @ V[loc]
                F += (tor["gradient_self"] + p["source_self"].sum(0)) @ V[loc]
                E += b["new_test_new"] @ X[loc]
            for side, r in enumerate((INNER, OUTER)):
                normal[side] += potential_modes(ell, r, pv[0], -pv[1])[0]
            if ribbons is not None and q == 9:
                total_normals.append(normal)
            F += C @ normal.reshape(-1, len(duration))
            E = scale * E * duration
            F = scale * F * duration
            save[f"q{q}_{label}_electric_mV_then_mWb"] = E
            save[f"q{q}_{label}_flux_mV_then_mWb"] = F
            rows.append(
                dict(
                    q=q,
                    case=label,
                    trajectory=m["sha256"],
                    RMS_mV_then_mWb=np.sqrt(np.mean((E + F) ** 2, axis=0)).tolist(),
                    max_mV_then_mWb=np.max(abs(E + F), axis=0).tolist(),
                )
            )
    ribbon_paths = None
    if ribbons is not None:
        obs, om = read_arrays(ribbons, pr)
        base_path = (
            f"{parent_prefix}-independent-ribbons-{tag}-{m1['source_rule']}"
            if parent_prefix
            else "P192-same-history-ribbons-" + tag
        )
        base, bm = read_arrays(
            folder / (base_path + "-20261119.npz"),
            pr,
            keys=["both_q64_electric", "both_q64_magnetic"],
        )
        assert om["trajectory_sha256"] == states[1][1]["sha256"]
        assert bm["trajectory_sha256"] == m0["sha256"] and om["paths"] == bm["paths"]
        changes = ribbon_work_change(*states, obs, base)
        save.update({"ribbon_change_" + k: v for k, v in changes.items()})
        ribbon_paths = om["paths"]
        # Split the total *magnetic field*, independent of how a current
        # and its harmonic partner divide their common boundary normals.
        # The harmonic lift is unique; the remainder has zero normal
        # field on both spheres. Neither piece is an extra unknown.
        thin, tm = read_arrays(
            folder / "coupled-solid-potential-ribbon-moments-L256-20261118.npz",
            pr,
            keys=["degrees", "orders", "rule_192"],
        )
        at = thin["degrees"] <= ell.max()
        assert tm["geometry_sha256"] == m0["geometry_sha256"] and tm["paths"] == ribbon_paths[:12]
        np.testing.assert_array_equal(thin["orders"][at], az)
        wide = read(
            "closed-circuit-field-energy-and-independent-flux-L192", ["orders", "scalar_weights"]
        )
        np.testing.assert_array_equal(wide["orders"], az)
        moments = np.concatenate(
            (
                thin["rule_192"][:, 0][:, :, at],
                np.take(wide["scalar_weights"][1], [5, 6, 9], axis=-1).transpose(2, 0, 1),
            )
        )
        lift = normal_flux_moments(ell, moments)
        for label, normal, measured in zip(
            ("parent", "enriched"), total_normals, (base, obs), strict=True
        ):
            solid = unit * np.einsum("pbh,bht->pt", lift, normal) * duration
            total = measured["both_q64_magnetic"].copy()
            total[:, 1:] -= total[:, :1] * duration[1:]
            save[label + "_harmonic_flux_mV_then_mWb"] = solid
            save[label + "_zero_normal_flux_mV_then_mWb"] = total - solid
    write_packet(
        output,
        save,
        dict(
            scope=__doc__,
            geometry_sha256=m0["geometry_sha256"],
            rule=tag,
            **(
                dict(modes=modes.tolist(), current_per_pattern=transport.tolist())
                if parent_prefix
                else dict(
                    apex_centres=(INNER + (OUTER - INNER) * np.arange(2, 7) / 8).tolist(),
                    longitude_centres=(2 * np.pi * np.arange(2, 7) / 32).tolist(),
                    current_per_pattern=float(transport[0]),
                )
            ),
            ribbon_change_paths=ribbon_paths,
            rows=rows,
            provenance=pr,
            columns="steady; induced at 0+, 0.5, 5, 20 s; three time integrals",
        ),
        source=__file__,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("rule")
    p.add_argument("local_history", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--ribbons", type=Path, help="Independent circuit fields and measurements")
    a = p.parse_args()
    compare(a.folder, a.rule, a.local_history, a.output, ribbons=a.ribbons)
