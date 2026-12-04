"""Read physical currents and potentials from coupled IGRF histories."""

import numpy as np
from scripts.tools.observe_coupled_fields import read_arrays


def step_response_columns(s, tr):
    """Return steady, induced endpoint and induced interval columns."""
    ix = s["both_retained"]
    t = s["times"]
    dt = np.diff(t)
    x = s["both_state"]
    pre = s["both_pre_rate"]
    duration = np.r_[1, np.ones(len(t)), dt]
    X = np.zeros((len(s["unit_drive"]), len(duration)))
    V = np.zeros_like(X)
    X[ix] = np.column_stack((x[:, 0], x - x[:, :1], s["both_mean"] - x[:, :1]))
    V[ix] = np.column_stack(
        (pre, s["both_rate"] - pre[:, None], np.diff(x, axis=1) / dt - pre[:, None])
    )
    amplitude = np.r_[1, np.full(len(duration) - 1, tr["drive_scale"] - 1)]
    return X, V, amplitude, duration


def free_boundary_scalars(s, tr, ell, az, data, partner):
    """Evaluate both free boundary potentials in a common SH basis."""
    low = ell <= 24
    mid = (ell > 24) & (ell <= 128)
    np.testing.assert_array_equal(az[mid], partner["orders"])
    scalars = np.zeros((2, len(ell), data.shape[1]))
    scalars[:, low] = data[88:1336].reshape(2, sum(low), -1)
    scalars[:, mid] = (
        partner["free_potentials"] @ data[1351 : s["longitude_ids"][0]]
        + s["high_free"] @ data[s["partner_ids"]]
    )
    if "tail_ids" in s:
        at = (ell > 128) & (ell <= tr["free_degree"])
        np.testing.assert_array_equal(s["tail_orders"], az[at])
        scalars[:, at] = s["tail_free"] @ data[s["tail_ids"]]
    return scalars


def baseline_current_normals(read, ell, az):
    """Read the normal fields of the original 119 current patterns."""
    pol = read(
        "longitude-current-poloidal-energy-and-compact-flux-L192-q288",
        ["normal", "degrees", "orders"],
    )
    np.testing.assert_array_equal(az, pol["orders"])
    N = np.empty((2, len(ell), 119))
    N[:, :, 103:] = pol["normal"]
    for name, lo, hi, key in [
        (
            "low13-tube-Green-volume-with-source-resolved-panels-R36",
            0,
            13,
            "physical_two_boundary_normal",
        ),
        (
            "curved-poloidal-volume-field-degrees14-to24-R36",
            13,
            24,
            "physical_two_boundary_normal",
        ),
        ("direct-FAC-sheet-and-two-potential-normal-fields-L128", 24, 128, "total_normal"),
        ("both-physical-boundary-normals-of-all-103-fields-through192", 128, 192, "total_normal"),
    ]:
        f = read(name, ["degrees", "orders", key])
        at = (ell > lo) & (ell <= hi)
        fs = (f["degrees"] > lo) & (f["degrees"] <= hi)
        np.testing.assert_array_equal(f["orders"][fs], az[at])
        N[:, at, :103] = f[key][:, fs]
    return N


def current_extensions(s):
    """Identify the added physical currents and their measured forms."""
    if "local_current_ids" in s:
        yield (
            s["local_current_ids"],
            "local-8x32",
            "poloidal-energy-and-ribbon-flux-L192",
            "lower-electric-work-L192",
        )
    if "global_current_ids" in s:
        yield (
            s["global_current_ids"],
            "global-meridional-3x3",
            "poloidal-work",
            "lower-electric-work",
        )
    if "periodic_current_ids" in s:
        yield (
            s["periodic_current_ids"],
            s["periodic_prefix"],
            "poloidal-work",
            "lower-electric-work",
        )


def observed_history(folder, path, provenance):
    """Express the full-grid solution in physical coordinates."""
    s, meta = read_arrays(path, provenance)
    if "added_current_ids" in s:
        if meta["steady_only"]:
            raise ValueError("This checkpoint contains a steady state, not an evolution.")
        tag, rule = meta["tag"], meta["source"]
        prefix = meta.get("field_prefix", "global-meridional-3x3")
        parent_path = meta.get("parent_file", f"local-8x32-coupled-{tag}-{rule}-20261119.npz")
        parent, pm = observed_history(folder, folder / parent_path, provenance)
        assert meta["parent"] == pm["sha256"] and meta["geometry_sha256"] == pm["geometry_sha256"]
        ext, em = read_arrays(
            folder / f"{prefix}-free-normal-partners-{rule}-20261119.npz",
            provenance,
            keys=["mid_free", "tail_free"],
        )
        assert em["geometry_sha256"] == pm["geometry_sha256"]
        for key in (
            "current_ids",
            "local_current_ids",
            "longitude_ids",
            "tail_degrees",
            "tail_orders",
        ):
            s[key] = parent[key]
        for ids, free, field in (
            ("partner_ids", "high_free", "mid_free"),
            ("tail_ids", "tail_free", "tail_free"),
        ):
            s[ids] = np.r_[parent[ids], s["added_partner_ids"]]
            s[free] = np.concatenate((parent[free], ext[field]), axis=-1)
        if prefix == "global-meridional-3x3":
            s["global_current_ids"] = s["added_current_ids"]
        elif prefix == f"periodic-FAC-m9-{meta['longitude_order']}":
            s["global_current_ids"] = parent["global_current_ids"]
            s["periodic_current_ids"] = s["added_current_ids"]
            s["periodic_prefix"] = prefix
        else:
            raise ValueError(f"Unknown physical current extension: {prefix}")
        return physical_history(s, "all_paired"), dict(
            meta,
            rule=pm["rule"],
            source_rule=rule,
            times_s=pm["times_s"],
            free_degree=pm["free_degree"],
            original_history_sha256=pm["original_history_sha256"],
            rows=[dict(case="both")],
        )
    if "local_current_ids" not in s:
        return s, meta
    if meta["steady_only"]:
        raise ValueError("A full trajectory is needed for time-dependent observations.")
    tag = "k48-m48" if meta["rule"].startswith("k48") else "k64-m80"
    parent, pm = read_arrays(
        folder / f"equilibrated-longitude-current-step-P192-{tag}-20261119.npz",
        provenance,
        keys=[
            "longitude_ids",
            "partner_ids",
            "high_free",
            "tail_ids",
            "tail_free",
            "tail_degrees",
            "tail_orders",
        ],
    )
    assert pm["sha256"] == meta["parent_history_sha256"]
    ext, em = read_arrays(
        folder / ("local-8x32-free-normal-partners-L192-" + meta["source_rule"] + "-20261119.npz"),
        provenance,
        keys=["mid_free", "tail_free"],
    )
    assert em["geometry_sha256"] == pm["geometry_sha256"] == meta["geometry_sha256"]
    s.update(parent)
    for ids, free, field in (
        ("partner_ids", "high_free", "mid_free"),
        ("tail_ids", "tail_free", "tail_free"),
    ):
        s[ids] = np.r_[s[ids], s["local_partner_ids"]]
        s[free] = np.concatenate((s[free], ext[field]), axis=-1)
    full = s["u8_v32_paired_transform"]
    np.testing.assert_allclose(full @ full.T, np.eye(len(full)), atol=2e-12)
    return physical_history(s, "u8_v32_paired"), dict(
        meta,
        free_degree=pm["free_degree"],
        original_history_sha256=pm["original_history_sha256"],
        rows=[dict(case="both")],
    )


def physical_history(s, case):
    """Expand a nested solution in the physical current coordinates."""
    s = s.copy()
    T = s[case + "_transform"]
    old = s["parent_retained"]
    if "added_current_ids" in s:
        extra = np.r_[s["added_current_ids"], s["added_partner_ids"]]
    else:
        extra = np.r_[s["local_current_ids"], s["local_partner_ids"]]
    s["both_retained"] = np.r_[old, extra]
    for field in ("state", "rate", "mean", "pre_rate"):
        x = s[case + "_" + field]
        s["both_" + field] = np.concatenate((x[: len(old)], T @ x[len(old) :]))
    return s


def rotation_histories(s, meta, path, provenance):
    """Expand the rotated steps in their common physical field bank."""
    a, rm = read_arrays(path, provenance)
    assert (
        rm["original_z_history"] == meta["sha256"]
        and rm["geometry_sha256"] == meta["geometry_sha256"]
    )
    np.testing.assert_array_equal(a["parent_indices"], s["parent_retained"])
    T = a["order16_transform"]
    np.testing.assert_array_equal(T, s["all_paired_transform"])
    np.testing.assert_array_equal(a["times"], s["times"])
    old = len(s["parent_retained"])
    s = s.copy()
    for j, axis in enumerate(rm["axes"]):
        s[axis + "_retained"] = s["both_retained"]
        for target, source in (
            ("state", "state"),
            ("mean", "mean"),
            ("rate", "rate"),
            ("pre_rate", "pre"),
        ):
            x = a[f"order16_{axis}_{source}"]
            s[f"{axis}_{target}"] = np.concatenate((x[:old], T @ x[old:]))
        s[axis + "_upper_step"] = (rm["drive_scale"] - 1) * a["physical_upper_drives"][:, j]
    return s, dict(
        meta, sha256=rm["sha256"], axes=rm["axes"], rows=[dict(case=k) for k in rm["axes"]]
    )
