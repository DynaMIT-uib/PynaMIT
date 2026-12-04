"""Vary free-potential bandwidth at fixed current and integration rule.

At switch-on surface Faraday specifies the represented normal rates. If
a normal harmonic is no longer free, its tied continuation must return
to BOTH magnetic energy and observed flux. The pure 81--192 potential
direction is redundant at 192 only. Compare its declared removal with
holding the independent-coordinate list identical throughout. Do not
use this instantaneous elimination for a time trajectory.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigvalsh, solve
from scripts.tools.boundary_flux_response import split_normal_mass
from scripts.tools.observe_coupled_fields import read_arrays
from scripts.tools.observe_ribbon_normal_lift import normal_flux_moments


def compare(folder, switch, trajectory, dest):
    """Restore tied harmonic work and flux at each free cutoff."""
    pr = {}
    bank, meta = read_arrays(switch, pr)
    x, tr = read_arrays(trajectory, pr, keys=["times"])
    gh = meta["geometry_sha256"]
    assert tr["geometry_sha256"] == gh and meta["rule"] == tr["rule"]

    def packet(n, keys):
        a, m = read_arrays(folder / (n + "-20261119.npz"), pr, keys=keys)
        assert m["geometry_sha256"] == gh
        return a

    norm = packet(
        "both-physical-boundary-normals-of-all-103-fields-through192",
        ["degrees", "orders", "total_normal"],
    )
    lon = packet(
        "longitude-current-poloidal-energy-and-compact-flux-L192-q288",
        ["degrees", "orders", "source_normal"],
    )
    solid = packet(
        "closed-circuit-field-energy-and-independent-flux-L192",
        ["degrees", "orders", "scalar_weights"],
    )
    ell = lon["degrees"]
    old_high = norm["degrees"] > 128
    np.testing.assert_array_equal(norm["orders"][old_high], lon["orders"][ell > 128])
    np.testing.assert_array_equal(norm["degrees"][old_high], ell[ell > 128])
    np.testing.assert_array_equal(solid["degrees"], ell)
    np.testing.assert_array_equal(solid["orders"], lon["orders"])
    normal = np.concatenate(
        (norm["total_normal"][:, old_high], lon["source_normal"][:, ell > 128]), axis=-1
    )
    observers = [0, 1, 2, 3, 4, 5, 6, 9]
    W = np.take(solid["scalar_weights"][1], observers, axis=-1).transpose(2, 0, 1)
    W = normal_flux_moments(ell[ell > 128], W[:, :, ell > 128])
    rate = bank["B192_known_normal_rate"].reshape(2, len(ell))[:, ell > 128]
    unit = 1e3 * tr["units"]["reference_radius_m"] ** 2 * tr["units"]["magnetic_scale_T"]
    H0 = bank["B192_remaining_mass"]
    F0 = bank["B192_compact_zero_normal_flux"]
    f0 = bank["B192_switch_rhs"]
    g0 = bank["B192_known_normal_flux"]
    deg = ell[ell > 128]
    # Band increments are computed once, not once per Fourier family.
    H = H0.copy()
    F = F0.copy()
    rhs = f0.copy()
    g = g0.copy()
    rows = []
    cuts = (192, 192, 191, 190, 188, 184, 176, 160, 144, 128)
    for stop, start in zip(cuts[:-1], cuts[1:], strict=True):
        at = (deg > start) & (deg <= stop)
        if at.any():
            signed, C = split_normal_mass(deg[at], np.zeros_like(H0), normal[:, at])
            H -= signed
            rhs += C @ rate[:, at].ravel()
            F += W[:, :, at].reshape(len(F), -1) @ normal[:, at].reshape(-1, 119)
            g -= W[:, :, at].reshape(len(F), -1) @ rate[:, at].ravel()
        for common in [True] if start == 192 else [True, False]:
            original = np.setdiff1d(np.arange(103), [33, 34, 35, 36] if common else [33, 34, 35])
            previous = prev_voltage = None
            for m in range(9):
                ix = np.r_[original, 103 + np.arange(2 * m)]
                T = H[np.ix_(ix, ix)]
                sc = np.sqrt(T.diagonal())
                T = T / np.outer(sc, sc)
                z = np.zeros(len(rhs))
                z[ix] = solve(T, rhs[ix] / sc, assume_a="gen") / sc
                measured = unit * (F @ z + g)
                mine = eigvalsh((T + T.T) / 2, subset_by_index=[0, 0])[0]
                rows.append(
                    dict(
                        free_degree=start,
                        zero_normal_field_degree=192,
                        longitude_order=m,
                        donor36_retained=not common,
                        minimum_scaled_energy=float(mine),
                        signed_mV=measured.tolist(),
                        withheld_RMS_mV=float(np.linalg.norm(measured[5:]) / np.sqrt(3)),
                    )
                )
                if previous is not None:
                    # For a new sine/cosine pair, eliminate ONLY the
                    # previous trial directions. The remaining drive
                    # and the remaining observation are different
                    # factors in the change to the measured circuit.
                    old, new = ix[:-2], ix[-2:]
                    ss = np.sqrt(H[old, old])
                    hh = H[np.ix_(old, old)] / np.outer(ss, ss)
                    lifting = (
                        solve(hh, H[np.ix_(old, new)] / ss[:, None], assume_a="gen") / ss[:, None]
                    )
                    gram = H[np.ix_(new, new)] - H[np.ix_(new, old)] @ lifting
                    forcing = rhs[new] - H[np.ix_(new, old)] @ previous[old]
                    amplitude = solve(gram, forcing, assume_a="gen")
                    dual = F[:, new] - F[:, old] @ lifting
                    change = unit * dual @ amplitude
                    dz = z - previous
                    G = (gram + gram.T) / 2
                    energy = dz @ H @ dz
                    dual_norm = np.sqrt(np.diag(dual @ solve(G, dual.T, assume_a="pos")))
                    rows[-1]["new_phase_pair"] = dict(
                        residual_voltage_before_adding_mV=(unit * forcing).tolist(),
                        independent_drive_amplitudes=amplitude.tolist(),
                        magnetic_rate_increment_norm=float(np.sqrt(energy)),
                        increment_over_zero_normal_rate_norm=float(np.sqrt(energy / (z @ H @ z))),
                        angle_factors=np.divide(
                            change,
                            unit * dual_norm * np.sqrt(energy),
                            out=np.zeros_like(change),
                            where=dual_norm != 0,
                        ).tolist(),
                        eight_predicted_changes_mV=change.tolist(),
                        largest_replay_error_mV=float(
                            abs(change - (measured - prev_voltage)).max()
                        ),
                    )
                previous, prev_voltage = z, measured

    def canon(p, m):
        return next(
            z
            for z in rows
            if z["free_degree"] == p
            and z["longitude_order"] == m
            and z["donor36_retained"] == (p < 192)
        )

    # The degree-128 analytic surface elimination must reproduce the
    # actual degree-128 dynamical solve at its first instant.
    controls = []
    for p, m, expected in [
        (128, 0, tr["rows"][0]["eight_signed_mV_then_mWb"]),
        (128, 8, tr["rows"][-1]["eight_signed_mV_then_mWb"]),
    ]:
        actual = np.asarray(canon(p, m)["signed_mV"])
        expected = np.asarray(expected)[:, 0]
        controls.append(dict(P=p, m=m, maximum_mV=float(max(abs(actual - expected)))))
    at192 = []
    for m in (0, 1, 2, 3, 4, 6, 8):
        expect = next(r for r in meta["rows"] if r["band"] == 192 and r["longitude_order"] == m)
        at192.append(
            float(max(abs(np.asarray(canon(192, m)["signed_mV"]) - expect["eight_signed_mV"])))
        )
    assert max(at192) < 1e-12
    with dest.open("x") as f:
        json.dump(
            dict(
                scope=__doc__,
                rule=meta["rule"],
                geometry_sha256=gh,
                trajectory_sha256=tr["sha256"],
                free128_replay_against_actual_ODE=controls,
                free192_replay_max_mV=max(at192),
                rows=rows,
                provenance=pr,
                executed_source=Path(__file__).read_text(),
                full_model_accepted=False,
            ),
            f,
            indent=2,
            allow_nan=False,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("folder", "switch", "trajectory", "destination"):
        p.add_argument(n, type=Path)
    a = p.parse_args()
    compare(a.folder, a.switch, a.trajectory, a.destination)
