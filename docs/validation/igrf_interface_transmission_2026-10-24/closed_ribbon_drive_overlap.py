"""Identify upper-drive leakage of closed Faraday circuits at switch-on.

H xdot + W x + a f = 0 and R = e x + F xdot on a closed ribbon.
Its two lower electric arcs have no imposed voltage. Thus H.T z = F.T
gives R = (e - z.T W) x - a z.T f. Only the upper boundary is driven.
At a step the state is continuous, so delta R(0+) = -delta a z.T f,
independent of the initial steady state and lower resistivity. This is
a discrete compatibility diagnostic, not independent evidence of
Faraday. Its F and e are the measured physical field observations.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from extend_longitude_potentials import write_packet
from kompe import SHBasis
from local_current_convergence import restrict_form
from longitude_harmonic_boundary_work import ring_sheet_current
from longitude_trajectory_fields import free_boundary_scalars, observed_history
from scipy.linalg import solve
from scripts.tools.check_igrf_mapping import igrf_coefficients
from scripts.tools.check_igrf_spectral_energy import source_synthesis
from scripts.tools.observe_coupled_fields import (
    OUTER,
    UPPER_CHARTS,
    boundary_electric,
    boundary_quadrature,
    load_tube_geometry,
    read_arrays,
    splines,
    upper_meridian,
)


def check(folder, history, output):
    """Compare circuit rates with upper-drive work."""
    pr = {}
    s, meta = observed_history(folder, history, pr)
    keep = s["parent_retained"]
    n = s["added_current_ids"][0]
    assert not np.any(s["q9_lower_drive"])
    da = meta["drive_scale"] - 1
    unit = 1e3 * meta["units"]["magnetic_scale_T"] * meta["units"]["reference_radius_m"] ** 2
    dt = np.diff(s["times"])
    duration = np.r_[np.ones(len(s["times"])), dt]
    rows, arrays = [], {}
    for case in ("original", "through_10", "through_12", "all_currents", "all_paired"):
        T = s[case + "_transform"]
        H = restrict_form(s["mass"], n, keep, T)
        E, F = [np.column_stack((a[:, keep], a[:, n:] @ T)) for a in (s["voltage"], s["flux"])]
        scale = np.sqrt(np.diag(H))
        h = H / np.outer(scale, scale)
        z = solve(h.T, F.T / scale[:, None]) / scale[:, None]
        residual = (z.T @ H - F) / scale
        relative = np.linalg.norm(residual, axis=1) / np.linalg.norm(F / scale, axis=1)
        assert max(relative) < 1e-7
        x = s[case + "_state"]
        delta = np.column_stack((x - x[:, :1], (s[case + "_mean"] - x[:, :1]) * dt))
        # Contract in the physical coordinates of the loaded model.
        # No inverse/pseudoinverse of the upper impedance is involved.
        f = s["q9_upper_drive"]
        jump = -da * unit * (z.T @ np.r_[f[keep], T.T @ f[n:]])
        lower, upper = (
            restrict_form(s["q9_" + side + "_work"], n, keep, T) for side in ("lower", "upper")
        )
        lower_response = unit * ((E - z.T @ lower) @ delta)
        upper_response = -unit * ((z.T @ upper) @ delta)
        # Unlike a single signed drive overlap, this passive load
        # seminorm can see all upper directions on which Z acts.
        # Hall work is antisymmetric and drops out of z.T W z.
        up_power = np.sum(z * (upper @ z), axis=0)
        low_power = np.sum(z * (lower @ z), axis=0)
        assert np.min(low_power) > 0 and np.min(up_power) >= 0
        total = jump[:, None] * duration + lower_response + upper_response
        direct = s[case + "_finite"][:, 1:]
        replay = np.max(abs(total - direct), axis=0)
        # This checks the identity at endpoints AND for interval flux
        # changes. It cannot make the independently observed R vanish.
        np.testing.assert_allclose(total, direct, rtol=2e-7, atol=4e-5)
        for name, value in [
            ("jump", jump),
            ("lower", lower_response),
            ("upper", upper_response),
            ("direct", direct),
        ]:
            arrays[case + "_" + name] = value
        rows.append(
            dict(
                case=case,
                upper_drive_overlap_mV=jump.tolist(),
                upper_fraction_of_test_dissipation=(up_power / (low_power + up_power)).tolist(),
                lower_at_half_second_mV=lower_response[:, 1].tolist(),
                upper_at_half_second_mV=upper_response[:, 1].tolist(),
                max_observation_replay_mV_then_mWb=replay.tolist(),
                adjoint_defect=relative.tolist(),
            )
        )
    write_packet(
        output,
        arrays,
        dict(
            scope=__doc__,
            trajectory_sha256=meta["sha256"],
            geometry_sha256=meta["geometry_sha256"],
            times_s=s["times"].tolist(),
            provenance=pr,
            rows=rows,
        ),
        source=__file__,
    )


def upper_regions(folder, history, output, order, nv):
    """Locate the physical upper trace of the two remote test loops."""
    pr = {}
    s, tr = observed_history(folder, history, pr)
    config = folder / "coupled-regular-cap-n083-L096-20261118.json"
    raw = config.read_bytes()
    cfg = json.loads(raw)
    pr[str(config)] = hashlib.sha256(raw).hexdigest()
    geom = Path(cfg["geometry"])
    with geom.open("rb") as stream:
        pr[str(geom)] = hashlib.file_digest(stream, "sha256").hexdigest()
    assert pr[str(geom)] == cfg["geometry_sha256"] == tr["geometry_sha256"]
    geo = load_tube_geometry(geom)
    bank, bm = read_arrays(
        folder / "coupled-83-native-upper-current-and-magnetic-traces-20261118.npz",
        pr,
        keys=["hodge"],
    )
    shapes, sm = read_arrays(
        folder / "physical-normal-partner-potentials-25-128-20261119.npz",
        pr,
        keys=["orders", "free_potentials"],
    )
    assert bm["geometry_sha256"] == sm["geometry_sha256"] == pr[str(geom)]
    keep, n = s["parent_retained"], s["added_current_ids"][0]
    fields, powers, steps = [], [], []
    da = tr["drive_scale"] - 1
    unit = 1e3 * tr["units"]["magnetic_scale_T"] * tr["units"]["reference_radius_m"] ** 2
    for name in ("original", "all_paired"):
        T = s[name + "_transform"]
        H = restrict_form(s["mass"], n, keep, T)
        F = np.column_stack((s["flux"][-2:, keep], s["flux"][-2:, n:] @ T))
        diag = np.sqrt(np.diag(H))
        z = solve((H / np.outer(diag, diag)).T, F.T / diag[:, None]) / diag[:, None]
        full = np.zeros((len(s["unit_drive"]), 2))
        full[keep], full[n:] = z[: len(keep)], T @ z[len(keep) :]
        fields.append(full)
        powers.extend(np.sum(full * (s["q9_upper_work"] @ full), axis=0))
        steps.extend(-da * unit * (s["q9_upper_drive"] @ full))
    Z = np.column_stack(fields)
    Y = SHBasis(192, 192, legendre_method="scipy")
    free = free_boundary_scalars(s, tr, Y.n, Y.m, Z, shapes)[1]
    native = bank["hodge"] @ Z[:83]
    modes = np.stack((0 * free, free))
    radial, coeff = igrf_coefficients()
    ell = radial.n
    rg = coeff * OUTER ** (-ell - 2)
    br_modes = (ell + 1) * rg
    tangent_modes = np.stack((-rg, 0 * rg))[:, :, None]
    k, m, _, _, deg = bm["source_rule"]
    spline = splines(k, deg)
    flat = native.reshape(*native.shape[:2], -1)
    # These boundaries are actual source spline knots. The intervals
    # partition an upper cap from its grazing curve to its pole.
    edges = (np.pi / 2) * np.sin(np.pi * np.array([0, 1 / 8, 1 / 4, 1 / 2, 1]) / 2) ** 2
    work = np.zeros((2, len(edges) - 1, 4, 3))
    absolute = np.zeros_like(work)
    power = np.zeros(work.shape[:-1])
    area = np.zeros(power.shape[:2])
    for tab, w in boundary_quadrature(
        cfg["options"], geo, upper=True, order=order, longitudes=nv, harmonic_degree=384
    ):
        pt = tab["points"]
        normal = pt / np.linalg.norm(pt, axis=1)[:, None]
        br = source_synthesis(pt, radial, br_modes[:, None], method="ducc")[:, 0]
        B = (
            source_synthesis(pt, radial, tangent_modes, vector=True, method="ducc")[:, :, 0]
            + br[:, None] * normal
        )
        g = ring_sheet_current(
            tab, flat, spline, m, nv, UPPER_CHARTS, upper_meridian, "cap", OUTER
        )
        g += source_synthesis(pt, Y, modes, vector=True, method="ducc") / OUTER
        _, electric, _ = boundary_electric(
            lambda _, field=B: (field,), pt, np.cross(normal[..., None], g, axis=1)
        )
        diss = np.einsum("pci,pci->pi", g, electric)
        integrand = -da * unit * 100 / tr["units"]["reference_radius_m"] * br[:, None, None] * g
        which = np.searchsorted(edges[1:-1], tab["labels"][:, 0])
        leg = tab["leg"][0]
        for i in np.unique(which):
            at = which == i
            area[leg, i] += w[at].sum()
            power[leg, i] += w[at] @ diss[at]
            for dest, vec in ((work, integrand[at]), (absolute, abs(integrand[at]))):
                dest[leg, i] += np.einsum("p,pci->ic", w[at], vec)
    total = work.sum((0, 1))
    absum = absolute.sum((0, 1))
    actual = power.sum((0, 1))
    assert np.all(power >= 0)
    write_packet(
        output,
        dict(edges=edges, area=area, signed_mV=work, unsigned_mV=absolute, power=power),
        dict(
            scope="Actual upper current of two closed-circuit adjoints. Spatially integrate g.E_drive and g.Zg, not scalar integration by parts over subpatches. Power is a virtual test norm, not energy lost by the simulation.",
            geometry_sha256=tr["geometry_sha256"],
            trajectory_sha256=tr["sha256"],
            rule=[order, nv],
            angle_edges_degrees=np.rad2deg(edges).tolist(),
            cases=["157_100km", "157_250km", "173_100km", "173_250km"],
            area_relative=float(area.sum() / (4 * np.pi * OUTER**2) - 1),
            signed_total_mV=total.tolist(),
            signed_z_minus_assembled_mV=(total[:, 2] - steps).tolist(),
            power_relative_to_assembled=(actual / np.array(powers) - 1).tolist(),
            unsigned_total_mV=absum.tolist(),
            z_fraction_unsigned_by_strip=(absolute[:, :, :, 2].sum(0) / absum[:, 2]).T.tolist(),
            fraction_power_by_strip=(power.sum(0) / actual).T.tolist(),
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("folder", "history", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--upper-rule", nargs=2, type=int, metavar=("GAUSS", "LONGITUDES"))
    a = p.parse_args()
    if a.upper_rule:
        upper_regions(a.folder, a.history, a.output, *a.upper_rule)
    else:
        check(a.folder, a.history, a.output)
