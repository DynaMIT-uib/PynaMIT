"""Measure a known ideal curl on the physical closed ribbons.

On an exact closed line E·dx = 0 for every ideal field. On the fitted
chart, integrate the error on the actual compact FAC pairs. Also measure
the total transverse path length, which bounds the voltage from *any*
bounded ideal field, without assuming either trial field is the answer.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from extend_longitude_potentials import write_packet
from ideal_gradient_lift import lift_spectra
from ideal_switch_energy import angular_fields, envelopes, volume_rule
from kompe import SHBasis
from scipy.special import roots_legendre
from scripts.tools.check_igrf_evolution import REFERENCE_RADIUS_M
from scripts.tools.check_igrf_mapping import igrf_coefficients, igrf_snapshot
from scripts.tools.check_igrf_source_solve import spherical_arrays
from scripts.tools.check_igrf_spectral_energy import source_synthesis
from scripts.tools.check_igrf_tube_field import load_tube_geometry, tube_jacobian
from scripts.tools.closed_circuit_work import footprint_legs
from scripts.tools.closed_ribbon_bundle import _density
from scripts.tools.observe_coupled_fields import INNER, OUTER, read_arrays


def lobe_paths(chart, footprint, rule):
    """Oriented lower–apex–lower legs with normalized weights."""
    u, phi, du, dphi = footprint
    z, w = roots_legendre(rule[0])
    q, wq = roots_legendre(rule[1])
    a = np.arctan2(np.sqrt(u + du * z - INNER), np.sqrt(OUTER - u - du * z))
    labels = np.stack(np.meshgrid(a, phi + dphi * z, (1 + q) / 2, indexing="ij"), axis=-1)
    weight = np.einsum("i,j,k->ijk", w * _density(z), w * _density(z), wq / 2).ravel()
    x, jac = tube_jacobian(chart, labels.reshape(-1, 3))
    for k, orient in enumerate((-1, 1)):
        yield x[:, k], orient * jac[:, 2, k], weight


def lobe_integral(chart, footprint, rule, field, velocity, drive):
    """Per-leg work and transverse length in the fitted closed chart."""
    result = []
    for x, tangent, weight in lobe_paths(chart, footprint, rule):
        B = field(x)[0]
        # (v × B)·dx = v·(B × dx); |B × dx| / |B| is transverse length.
        cross = np.cross(B, tangent)
        perp = np.linalg.norm(cross, axis=1) / np.linalg.norm(B, axis=1)
        length, rms_length = weight @ perp, np.sqrt(weight.sum() * (weight @ perp**2))
        v = velocity(x)
        work = np.einsum("p,pc,pcid->id", weight, cross, v)
        E = np.cross(v @ drive, B[..., None], axis=1)
        result.append((work, length, rms_length, np.linalg.norm(E, axis=1).max(axis=0)))
    return tuple(np.stack(x) for x in zip(*result, strict=True))


def measure(witness, footprints, circuits, geometry, output):
    """Compare geometry work with the voltages on these same pairs."""
    pr = {}
    s, sm = read_arrays(witness, pr)
    f, fm = read_arrays(footprints, pr, keys=["endpoints"])
    o, om = read_arrays(circuits, pr, keys=["drives", "fixed_drive", "poloidal_V", "toroidal_V"])
    assert sm["step_sha256"] == om["step_sha256"] and fm["sha256"] == om["footprints_sha256"]
    np.testing.assert_array_equal(o["drives"], s["drives"])
    np.testing.assert_array_equal(o["fixed_drive"], s["fixed_drive"])
    with geometry.open("rb") as stream:
        pr[str(geometry)] = hashlib.file_digest(stream, "sha256").hexdigest()
    assert pr[str(geometry)] == sm["geometry_sha256"] == fm["geometry_sha256"]
    chart = load_tube_geometry(geometry)["closed"]
    n, w, _, _ = volume_rule(*sm["check_rule"])
    modes, _, _, upper = angular_fields(n, w, s["drives"])
    interior = s["velocity_coefficients"][-1]
    degree = s["degree"].max()
    np.testing.assert_array_equal(modes.n[modes.n <= degree], s["degree"])
    np.testing.assert_array_equal(modes.m[modes.n <= degree], s["order"])
    ucoef = np.moveaxis(interior, 0, 1)
    field = igrf_snapshot()

    def velocity(x):
        r, _, y, _ = spherical_arrays(x, modes, include_gradient=False)
        h = (r - INNER) / (OUTER - INNER)
        linear = (y @ upper.reshape(len(upper), -1)).reshape(len(r), 3, -1) * h[:, None, None]
        shapes = (y[:, modes.n <= degree] @ ucoef.reshape(len(ucoef), -1)).reshape(
            len(r), *ucoef.shape[1:]
        )
        f, _ = envelopes(r, len(interior))
        added = np.einsum("pk,pkcd->pcd", f, shapes)
        return np.stack((linear, linear + added), axis=2)

    rules = [(6, 12), (10, 18), (14, 26)]
    work, transverse, rms_length, peak = [], [], [], []
    for rule in rules:
        cases = [
            [lobe_integral(chart, end, rule, field, velocity, s["fixed_drive"]) for end in pair]
            for pair in f["endpoints"]
        ]
        work.append([[entry[0] for entry in pair] for pair in cases])
        transverse.append([[entry[1] for entry in pair] for pair in cases])
        rms_length.append([[entry[2] for entry in pair] for pair in cases])
        peak.append([[entry[3] for entry in pair] for pair in cases])
        print(f"Integrated fitted paths at footprint/along orders {rule}", flush=True)
    volts = fm["voltage_unit"]
    write_packet(
        output,
        dict(
            rules=rules,
            directed_leg_V=volts * np.array(work),
            transverse_length_m=REFERENCE_RADIUS_M * np.array(transverse),
            rms_length_bound_m=REFERENCE_RADIUS_M * np.array(rms_length),
            sampled_peak_E_V_per_m=volts / REFERENCE_RADIUS_M * np.array(peak),
            observed_V=(o["poloidal_V"] + o["toroidal_V"])[-1],
            fixed_drive=o["fixed_drive"],
        ),
        dict(
            scope=__doc__,
            geometry_sha256=fm["geometry_sha256"],
            step_sha256=sm["step_sha256"],
            footprints_sha256=fm["sha256"],
            order="rule, circuit, lobe, leg, electric trial, drive",
            electric_trials=["linear lift", "interior minimum-work witness"],
            first_circuit="represented control; exclude from held-out statistics",
            provenance=pr,
        ),
        source=__file__,
    )


def poloidal_curl_source(radii, modes, toroidal_E):
    """DF current of bdot = -curl E for the linear electric lift."""
    # For a toroidal electric harmonic T, b_r=N T/r, b_CF=(rT)'/r,
    # and (curl b)_DF=((rT)''-N T/r)/r. Both normal traces vanish.
    r = radii[:, None]
    p = np.arange(1, len(toroidal_E) + 1)
    h, dh = (r - INNER) / (OUTER - INNER), 1 / (OUTER - INNER)
    power = r ** (-p - 2)
    second = power * ((p + 1) * (p + 2) * h / r**2 - 2 * (p + 1) * dh / r)
    N = modes.n * (modes.n + 1)
    return np.einsum("rp,pld->rld", second, toroidal_E) - N[None, :, None] * np.einsum(
        "rp,pld->rld", h * power / r**2, toroidal_E
    )


def curl_perimeter(x, dx, w, modes, radial, tangent):
    """Poloidal and toroidal flux from two vector potentials of bdot."""
    # E=A nY+P gradY+T n×gradY. Add grad(r P Y) to -E: the two
    # vector potentials are -T n×gradY and ((rP)'-A) nY. Their curls
    # give the poloidal and toroidal field separately. At the lower
    # boundary neither has a tangential trace.
    p = np.arange(1, len(radial) + 1)
    coefs = [
        a.transpose(1, 0, 2).reshape(len(modes.n), -1)
        for a in (radial, *tangent.transpose(1, 0, 2, 3))
    ]
    out = np.zeros((2, radial.shape[-1]))
    for start in range(0, len(x), 512):
        at = slice(start, start + 512)
        r, n, y, grad = spherical_arrays(x[at], modes)
        rotated = np.einsum("pcl,pc->pl", grad, np.cross(dx[at], n))
        dr = np.einsum("pc,pc->p", n, dx[at])
        r = r[:, None]
        h = (r - INNER) / (OUTER - INNER)
        power = r ** (-p - 2)
        S, dS = h * power, power * (r / (OUTER - INNER) - (p + 1) * h)
        A, P, T = [
            (Y @ c).reshape(len(r), len(p), -1)
            for Y, c in zip((y, y, rotated), coefs, strict=True)
        ]
        out[0] -= np.einsum("p,pk,pkd->d", w[at], S, T)
        out[1] += np.einsum("p,pkd->d", w[at] * dr, dS[..., None] * P - S[..., None] * A)
    return out


def toroidal_potential(r, radial, cf):
    """Evaluate the toroidal rate's radial potential chi=(rP)'-A."""
    p = np.arange(1, len(radial) + 1)
    h, dh = (r - INNER) / (OUTER - INNER), 1 / (OUTER - INNER)
    power = r ** (-p - 2)
    return np.einsum("p,pld->ld", power * (r * dh - (p + 1) * h), cf) - np.einsum(
        "p,pld->ld", h * power, radial
    )


def toroidal_lobes(geometry, r, lobes, q, modes, chi):
    """Pair a known shell potential with the actual signed crossings."""
    pts, dr, indices = [], [], []
    for i, end in enumerate(lobes):
        for x, dx in footprint_legs(geometry, r, end, q):
            pts.append(x)
            dr.append(np.einsum("pc,pc->p", x, dx) / r)
            indices.append(np.full(len(x), i))
    value = np.zeros((len(lobes), chi.shape[-1]))
    if pts:
        at = source_synthesis(np.concatenate(pts), modes, chi, method="ducc")
        np.add.at(value, np.concatenate(indices), np.concatenate(dr)[:, None] * at)
    return value


def toroidal_radial_work(geometry, ends, modes, radial, cf, radii, weights):
    """Integrate the known toroidal field on native or split shells."""

    def shell(r, lobes, q):
        return toroidal_lobes(geometry, r, lobes, q, modes, toroidal_potential(r, radial, cf))

    lobes = ends.reshape(-1, 4)
    currents = []
    for q in (8, 14):
        currents.append(sum(w * shell(r, lobes, q) for r, w in zip(radii, weights, strict=True)))
        print(
            f"Observed toroidal field on {len(radii)} native shells at footprint order {q}",
            flush=True,
        )
    # A lobe changes its support at u0-du and vanishes at u0+du. Use
    # those physical edges for an independent radial observation only.
    for radial_order in (8, 14):
        z, w = roots_legendre(radial_order)
        total = np.zeros_like(currents[0])
        for i, end in enumerate(lobes):
            edges = [INNER, end[0] - end[2], end[0] + end[2]]
            for lo, hi in zip(edges[:-1], edges[1:], strict=True):
                r = hi - (hi - lo) * ((1 + z) / 2) ** 2
                dr = w * (hi - lo) * (1 + z) / 2
                total[i] += sum(dw * shell(rj, [end], 14)[0] for rj, dw in zip(r, dr, strict=True))
        currents.append(total)
        print(
            f"Observed toroidal field on support-split shells at radial order {radial_order}",
            flush=True,
        )
    current = np.stack(currents)
    return current[:, ::2] - current[:, 1::2]


def observe_curl(witness, footprints, traces, grid, dual, geometry, output, *, shells=None):
    """Pass a known ideal curl through the native poloidal observer."""
    pr = {}
    s, sm = read_arrays(witness, pr, keys=["drives", "fixed_drive"])
    f, fm = read_arrays(footprints, pr, keys=["endpoints"])
    t, tm = read_arrays(traces, pr, keys=["directed_leg_V", "rules", "fixed_drive"])
    g, gm = read_arrays(grid, pr, keys=["source_radii", "degree", "order"])
    d, dm = read_arrays(dual, pr, keys=["source_dual"])
    assert fm["sha256"] == tm["footprints_sha256"] == dm["footprints_sha256"]
    assert sm["step_sha256"] == tm["step_sha256"] and gm["sha256"] == dm["grid_sha256"]
    with geometry.open("rb") as stream:
        pr[str(geometry)] = hashlib.file_digest(stream, "sha256").hexdigest()
    assert (
        pr[str(geometry)]
        == sm["geometry_sha256"]
        == fm["geometry_sha256"]
        == gm["geometry_sha256"]
    )
    np.testing.assert_array_equal(t["fixed_drive"], s["fixed_drive"])
    tube = load_tube_geometry(geometry)
    chart = tube["closed"]
    main, c = igrf_coefficients()
    seed = SHBasis(8, 8, min_degree=0, legendre_method="scipy")
    modes, A, tangent = lift_spectra(main, c, seed, s["drives"], 40)
    keep = g["degree"] <= modes.max_degree
    np.testing.assert_array_equal(g["degree"][keep], modes.n)
    np.testing.assert_array_equal(g["order"][keep], modes.m)
    J = poloidal_curl_source(g["source_radii"], modes, tangent[:, 1])
    native = np.einsum("rlc,rld->cd", d["source_dual"][:, keep], J, optimize=True)
    volts = fm["voltage_unit"]
    rules, observed = t["rules"][1:], []
    for rule in rules:
        values = []
        for pair in f["endpoints"]:
            lobes = [
                sum(
                    curl_perimeter(x, dx, w, modes, A, tangent)
                    for x, dx, w in lobe_paths(chart, end, rule)
                )
                for end in pair
            ]
            values.append(lobes[0] - lobes[1])
        observed.append(values)
        print(f"Observed known magnetic curl at footprint/along orders {rule}", flush=True)
    # This electric line integral was measured in Cartesian coordinates
    # with the independent IGRF evaluator. Faraday reverses its sign.
    legs = t["directed_leg_V"][1:, :, :, :, 0].sum(axis=3)
    shell_data = {}
    if shells is not None:
        rr, rm = read_arrays(shells, pr, keys=["radii", "weights"])
        assert rm["geometry_sha256"] == fm["geometry_sha256"]
        shell_data["toroidal_radial_V"] = volts * toroidal_radial_work(
            tube, f["endpoints"], modes, A, tangent[:, 0], rr["radii"], rr["weights"]
        )
    write_packet(
        output,
        dict(
            rules=rules,
            perimeter_V=volts * np.array(observed),
            native_poloidal_V=volts * native,
            negative_electric_work_V=legs[:, :, 1] - legs[:, :, 0],
            fixed_drive=s["fixed_drive"],
            **shell_data,
        ),
        dict(
            scope=observe_curl.__doc__,
            step_sha256=sm["step_sha256"],
            geometry_sha256=sm["geometry_sha256"],
            footprints_sha256=fm["sha256"],
            components=["poloidal", "toroidal"],
            shell_rules=[
                "native/support 8",
                "native/support 14",
                "split 8/support 14",
                "split 14/support 14",
            ]
            if shell_data
            else [],
            provenance=pr,
        ),
        source=__file__,
    )


def joined_shells(parent, footprints, shell_grid, output, indices):
    """Observe the known current through the shell Poisson solve."""
    from closed_footprint_work import toroidal_test_load
    from localized_cap_currents import cell_fourier_moments
    from longitude_current_shell_work import physical_current_sources
    from shell_current import shell_current_source
    from surface_form import poisson_inverse

    pr = {}
    k, km = read_arrays(parent, pr, keys=["drives"])
    f, fm = read_arrays(footprints, pr, keys=["endpoints"])
    s, sm = read_arrays(shell_grid, pr, keys=["radii", "weights"])
    geo, native, _, gh = physical_current_sources(shell_grid.parent, pr)
    assert gh == km["geometry_sha256"] == fm["geometry_sha256"] == sm["geometry_sha256"]
    assert km["radial_sha256"] == sm["sha256"] and km["solution_sha256"] == fm["solution_sha256"]
    rule = km["rule"]
    main, c = igrf_coefficients()
    seed = SHBasis(8, 8, min_degree=0, legendre_method="scipy")
    modes, A, tangent = lift_spectra(main, c, seed, k["drives"], 40)
    N = modes.n * (modes.n + 1)
    ends = f["endpoints"].reshape(-1, 4)
    moments = np.stack(
        [cell_fourier_moments(np.array([v]), dv, rule[1], 0)[0, :, 0] for _, v, _, dv in ends]
    )
    direct, measured, charge, exact_work, solved_work = [], [], [], [], []
    for i in indices:
        r = s["radii"][i]
        chi = toroidal_potential(r, A, tangent[:, 0])
        lobe = toroidal_lobes(geo, r, ends, 14, modes, chi)
        direct.append(lobe[::2] - lobe[1::2])
        form = shell_current_source(geo, native, r, rule).form
        Jr = N[:, None] * chi / r**2
        gradient = np.stack((chi / r, np.zeros_like(chi)))
        flux = np.empty((*form.weights.shape, len(chi.T)))
        grad_work = np.zeros((*form.shape, len(chi.T)))
        for start in range(0, len(flux), 96):
            rows = slice(start, start + 96)
            xyz = form.normal[rows].reshape(-1, 3)
            shape = form.weights[rows].shape
            j = source_synthesis(xyz, modes, Jr, method="ducc").reshape(*shape, -1)
            flux[rows] = form.weights[rows, :, None] * j
            g = source_synthesis(xyz, modes, gradient, vector=True, method="ducc")
            grad_work += form.gradient_work(g.reshape(*shape, 3, -1), rings=rows)
        # -Delta_S chi = jr: the area-current and gradient weak loads
        # agree in the continuum. Neither comes from the solved matrix.
        charges = flux.sum(axis=(0, 1)) / abs(flux).sum(axis=(0, 1))
        loads = np.concatenate((form.flux_work(flux), grad_work), axis=-1)
        field = poisson_inverse(form, rtol=1e-11)[0](loads).reshape(-1, loads.shape[-1])
        tests = toroidal_test_load(form, r, ends, moments, rule[-1])
        measured.append((tests.reshape(len(field), -1).T @ field).reshape(-1, 2, len(chi.T)))
        charge.append(charges)
        exact_work.append(chi.T @ ((4 * np.pi * N / (2 * modes.n + 1))[:, None] * chi))
        solved_work.append(loads.reshape(field.shape).T @ field)
        print(f"Observed known Poisson source on native shell {i}, r={r:.6f}", flush=True)
    write_packet(
        output,
        dict(
            indices=indices,
            radii=s["radii"][indices],
            weights=s["weights"][indices],
            drives=k["drives"],
            direct_per_radius_V=fm["voltage_unit"] * np.array(direct),
            joined_per_radius_V=fm["voltage_unit"] * np.array(measured),
            net_relative_charge=charge,
            exact_shell_work=exact_work,
            computed_shell_work=solved_work,
        ),
        dict(
            scope=joined_shells.__doc__,
            rule=rule,
            parent_sha256=km["sha256"],
            geometry_sha256=gh,
            footprints_sha256=fm["sha256"],
            radial_sha256=sm["sha256"],
            loads=["area current", "gradient work"],
            provenance=pr,
        ),
        source=__file__,
    )


def shell_balance(magnetic, footprints, step, grid, parts, output):
    """Compare full native flux with independent electric work."""
    pr = {}
    m, mm = read_arrays(magnetic, pr)
    f, fm = read_arrays(footprints, pr, keys=["endpoints"])
    s, sm = read_arrays(step, pr, keys=["drives"])
    g, gm = read_arrays(grid, pr, keys=["radii", "weights"])
    assert fm["sha256"] == mm["footprints_sha256"] and sm["sha256"] == mm["step_sha256"]
    assert fm["geometry_sha256"] == sm["geometry_sha256"] == gm["geometry_sha256"]
    radii, weights = g["radii"], g["weights"]
    ends = f["endpoints"].reshape(-1, 4)
    active = radii < max(ends[:, 0] + ends[:, 2])
    seen = np.zeros(len(radii), dtype=bool)
    n, nd = len(f["endpoints"]), s["drives"].shape[1]
    direct, joined = np.zeros((len(radii), n, nd)), np.zeros((len(radii), n, 2, nd))
    charge = np.zeros((len(radii), nd))
    for part in parts:
        b, bm = read_arrays(part, pr)
        assert (
            bm["geometry_sha256"] == gm["geometry_sha256"] and bm["radial_sha256"] == gm["sha256"]
        )
        assert (
            bm["footprints_sha256"] == fm["sha256"] and bm["parent_sha256"] == sm["parent_sha256"]
        )
        np.testing.assert_array_equal(b["drives"], s["drives"])
        i = b["indices"]
        if np.any((i < 0) | (i >= len(radii))) or len(np.unique(i)) != len(i) or np.any(seen[i]):
            raise ValueError("Invalid or repeated shell in the angular observation.")
        np.testing.assert_array_equal(b["radii"], radii[i])
        np.testing.assert_array_equal(b["weights"], weights[i])
        seen[i] = True
        direct[i], joined[i], charge[i] = (
            b["direct_per_radius_V"],
            b["joined_per_radius_V"],
            b["net_relative_charge"],
        )
    # Above the highest physical apex there is no crossing, hence no
    # test flux. Do not count omitted radii below it as zero.
    if np.any(active & ~seen):
        raise ValueError(f"Missing {np.sum(active & ~seen)} shells crossed by the ribbons.")
    T = np.einsum("r,rcad->cad", weights, joined)
    replay = np.einsum("r,rcd->cd", weights, direct) - m["toroidal_radial_V"][1]
    total = m["native_poloidal_V"][:, None] + T
    write_packet(
        output,
        dict(
            active=active,
            sampled=seen,
            radii=radii,
            weights=weights,
            fixed_drive=m["fixed_drive"],
            direct_angular_replay_V=replay,
            joined_minus_direct_shell_V=joined - direct[:, :, None],
            toroidal_V=T,
            full_flux_V=total,
            native_minus_known_V=total - m["negative_electric_work_V"][-1, :, None],
            net_relative_charge=charge,
        ),
        dict(
            scope=shell_balance.__doc__,
            loads=["area current", "gradient work"],
            step_sha256=sm["sha256"],
            geometry_sha256=sm["geometry_sha256"],
            footprints_sha256=fm["sha256"],
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    trace = sub.add_parser("trace", help=measure.__doc__)
    for name in ("witness", "footprints", "circuits", "geometry", "output"):
        trace.add_argument(name, type=Path)
    curl = sub.add_parser("curl", help=observe_curl.__doc__)
    for name in ("witness", "footprints", "traces", "grid", "dual", "geometry", "output"):
        curl.add_argument(name, type=Path)
    curl.add_argument("--shell-radii", type=Path)
    shells = sub.add_parser("shells", help=joined_shells.__doc__)
    for name in ("parent", "footprints", "shell_grid", "output"):
        shells.add_argument(name, type=Path)
    shells.add_argument("--indices", type=int, nargs="+", required=True)
    balance = sub.add_parser("balance", help=shell_balance.__doc__)
    for name in ("magnetic", "footprints", "step", "grid", "output"):
        balance.add_argument(name, type=Path)
    balance.add_argument("parts", nargs="+", type=Path)
    args = parser.parse_args()
    if args.action == "trace":
        measure(args.witness, args.footprints, args.circuits, args.geometry, args.output)
    elif args.action == "curl":
        observe_curl(
            args.witness,
            args.footprints,
            args.traces,
            args.grid,
            args.dual,
            args.geometry,
            args.output,
            shells=args.shell_radii,
        )
    elif args.action == "shells":
        joined_shells(args.parent, args.footprints, args.shell_grid, args.output, args.indices)
    else:
        shell_balance(
            args.magnetic, args.footprints, args.step, args.grid, args.parts, args.output
        )
