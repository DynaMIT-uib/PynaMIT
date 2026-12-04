"""Locate the change of a Faraday circuit in the magnetic work integral.

At switch-on the induced magnetic rates satisfy H1 v1 = H2 v2 = f.
For the physical flux covector F1, let H1.T z = F1.T. Exactly,

    F2 v2 - F1 v1 = (F2 - F1) v2 - z.T (H2 - H1) v2.

The first term changes only the observed flux. The second changes the
magnetic rate that follows from Faraday work. Contract each radial
panel separately when both shell integrals retain their panels.
Neither the adjoint test nor the observation changes the trajectory.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from scripts.tools.observe_coupled_fields import read_arrays

BASE = "k48-m48-global80-local6"


def closed_circuit_observation(read, first, fm, history_meta):
    """Magnetic flux in mWb and physical Ohm-law voltage in mV.

    Both covectors act on the same P128 magnetic state. Applying the
    flux to its rate gives mV. The closed paths have no imposed drive.
    """
    gh = history_meta["geometry_sha256"]
    assert history_meta["degree"] == 128 and history_meta["mode"] == "partner"
    baseline, bm = read("all-103-physical-toroidal-current-fields-" + BASE)
    electric, em = read("physical-voltages-on-retained-and-held-out-250km-currents")
    circuits = em["circuit_indices"]
    assert len(circuits) == 8 and fm["circuits"] == bm["circuits"]
    low, lm = read("free-boundaries-and-closed-currents-L024-q9")
    partners, pm = read("physical-normal-partner-potentials-25-128")
    harmonics, hm = read("closed-circuit-field-energy-and-independent-flux-L192")
    assert all(x["geometry_sha256"] == gh for x in (fm, bm, em, lm, pm, hm))

    # Include the current fields, tied potentials and free potentials.
    u = history_meta["units"]
    unit = 1e3 * u["reference_radius_m"] ** 2 * u["magnetic_scale_T"]
    nlo = len(low["degrees"])
    mer = 88 + 2 * nlo
    mix = np.r_[:88, mer : mer + 15]
    F = np.zeros((len(circuits), mer + 15 + partners["free_potentials"].shape[-1]))
    for j, i in enumerate(circuits):
        kind = "retained" if i in circuits[:5] else "heldout"
        m, meta = read(f"{kind}-250km-independent-field-{i}-q40")
        assert meta["geometry_sha256"] == gh and meta["pathid"] == i
        F[j, mix] = (
            m["base128_finite_scalar"]
            + m["native_minus_finite_bare"]
            + m["additional_source"].sum(axis=0)
            + first["perimeter_toroidal"][i]
            - baseline["perimeter_toroidal"][i]
        )
    degrees = harmonics["degrees"]
    signs = np.array([1, -1])
    free = harmonics["scalar_weights"][1][:, :, circuits].transpose(2, 0, 1)
    free = signs[None, :, None] * free
    lo, hi = degrees <= 24, (degrees > 24) & (degrees <= 128)
    np.testing.assert_array_equal(harmonics["orders"][lo], low["orders"])
    np.testing.assert_array_equal(harmonics["orders"][hi], partners["orders"])
    F[:, 88:mer] = free[:, :, lo].reshape(len(circuits), -1)
    F[:, mer + 15 :] = np.einsum(
        "cbh,bhj->cj", free[:, :, hi], partners["free_potentials"], optimize=True
    )
    F *= unit
    E = np.zeros_like(F)
    lo, hi = electric["degrees"] <= 24, electric["degrees"] > 24
    np.testing.assert_array_equal(electric["orders"][lo], low["orders"])
    np.testing.assert_array_equal(electric["orders"][hi], partners["orders"])
    E[:, mix] = electric["q48_current"]
    E[:, 88 : 88 + nlo] = electric["q48_potential"][:, lo]
    E[:, mer + 15 :] = electric["q48_potential"][:, hi] @ partners["free_potentials"][0]
    return F, 1e3 * E, mix, circuits, unit


def budget(directory, old, new):
    """Compare two P128 trajectories driven by the same load step."""
    provenance = {}

    def read(name):
        return read_arrays(directory / f"{name}-20261119.npz", provenance)

    def history(rule):
        name = (
            "dynamic-free-harmonic-partner-P128"
            if rule == BASE
            else "dynamic-free-harmonic-P128-toroidal-" + rule
        )
        return read(name)

    a, ma = history(old)
    b, mb = history(new)
    gh = ma["geometry_sha256"]
    assert gh == mb["geometry_sha256"] and ma["units"] == mb["units"]
    np.testing.assert_array_equal(a["work"], b["work"])
    np.testing.assert_array_equal(a["unit_drive"], b["unit_drive"])
    assert ma["drive_scale"] == mb["drive_scale"]
    first, fm = read("all-103-physical-toroidal-current-fields-" + old)
    second, sm = read("all-103-physical-toroidal-current-fields-" + new)
    assert sm["geometry_sha256"] == gh and sm["circuits"] == fm["circuits"]
    F, _, mix, circuits, unit = closed_circuit_observation(read, first, fm, ma)

    # Only the toroidal mass changes. Its mixed-current submatrix has
    # all 103 original, localized and meridional current coordinates.
    delta = second["full_toroidal"] - first["full_toroidal"]
    delta_flux = second["perimeter_toroidal"][circuits] - first["perimeter_toroidal"][circuits]
    hdiff = b["mass"] - a["mass"]
    hdiff[np.ix_(mix, mix)] -= delta
    static_defect = float(np.max(np.abs(hdiff)))
    np.testing.assert_allclose(hdiff, 0, atol=1e-12, rtol=0)
    panels = "energy_by_radial_panel" in first and "energy_by_radial_panel" in second
    if panels:
        np.testing.assert_array_equal(first["edges"], second["edges"])
        dg = second["energy_by_radial_panel"] - first["energy_by_radial_panel"]
        df = (
            second["perimeter_by_radial_panel"][:, circuits]
            - first["perimeter_by_radial_panel"][:, circuits]
        )

    rows = []
    for count in (0, 15):
        k = f"m{count}_"
        ix = a[k + "retained"]
        np.testing.assert_array_equal(ix, b[k + "retained"])
        np.testing.assert_array_equal(a[k + "state"][:, 0], b[k + "state"][:, 0])
        v1, v2 = (y[k + "rate"][:, 0] - y[k + "pre_rate"][:, 0] for y in (a, b))
        H = a["mass"][np.ix_(ix, ix)]
        scale = np.sqrt(np.diag(H))
        z = np.zeros((len(a["mass"]), len(circuits)))
        scaled = H / np.outer(scale, scale)
        test = F[:, ix].T / scale[:, None]
        y = solve(scaled.T, test)
        z[ix] = y / scale[:, None]
        residual = np.linalg.norm(scaled.T @ y - test, axis=0) / np.linalg.norm(test, axis=0)
        obs = unit * delta_flux @ v2[mix]
        physical = F @ (v2 - v1)
        work = -z[mix].T @ (delta @ v2[mix])
        row = dict(
            added=count,
            old_mV=(F @ v1).tolist(),
            new_mV=(F @ v2 + obs).tolist(),
            fixed_history_flux_change_mV=obs.tolist(),
            resolved_response_change_mV=physical.tolist(),
            work_predicted_response_change_mV=work.tolist(),
            adjoint_relative_residual=residual.tolist(),
            identity_defect_mV=(work - physical).tolist(),
        )
        if panels:
            ep = -np.einsum("ic,pij,j->pc", z[mix], dg, v2[mix], optimize=True)
            fp = unit * np.einsum("pcj,j->pc", df, v2[mix], optimize=True)
            row.update(
                work_response_by_panel_mV=ep.tolist(),
                flux_observer_by_panel_mV=fp.tolist(),
                work_panel_sum_minus_total_mV=(ep.sum(0) - work).tolist(),
                flux_panel_sum_minus_total_mV=(fp.sum(0) - obs).tolist(),
            )
        rows.append(row)
    return dict(
        scope=__doc__,
        rules=[old, new],
        trajectory_sha256=[ma["sha256"], mb["sha256"]],
        geometry_sha256=gh,
        circuits=[fm["circuits"][i] for i in circuits],
        radial_panel_edges_in_reference_radii=first["edges"].tolist() if panels else None,
        maximum_other_mass_difference=static_defect,
        rows=rows,
        provenance=provenance,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        full_model_accepted=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("old")
    parser.add_argument("new")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = budget(args.directory, args.old, args.new)
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
