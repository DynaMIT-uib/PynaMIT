"""Resolve the angular field of a finite closed test circuit.

For its radial flux density g per solid angle, -Delta_Omega psi = g.
The reconstructed toroidal field tests the *actual current* against
psi. Measure the SH energy already captured and bound the unresolved
part from the physical squared density, not another magnetic solve.
This concerns a smooth finite footprint, not the L2 norm of a sheet.
"""

import argparse
from pathlib import Path

import numpy as np
from extend_longitude_potentials import write_packet
from kompe import SHBasis
from longitude_current_shell_work import physical_current_sources
from scipy.special import roots_legendre
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_spectral_energy import source_pairings
from scripts.tools.check_igrf_tube_field import tube_jacobian
from scripts.tools.closed_ribbon_bundle import _density
from scripts.tools.observe_coupled_fields import read_arrays


def footprint_moments(geometry, radius, ends, basis, order):
    """Return integral g Y dOmega and integral g^2 dOmega.

    In s=sqrt(u-r), v=apex longitude, dI = F ds dv. A pair of
    footprints uses the signed difference of its two densities,
    including any overlap. Each closed leg carries the opposite
    charge. Its squared-density integral is F²/J, where
    J=|n·(X_s cross X_v)|/r² is solid angle per ds dv.
    """
    apex, centre, du, dv = np.asarray(ends).T
    centre = np.unwrap(centre)
    se = np.unique(np.sqrt(np.maximum(np.r_[apex - du, apex + du] - radius, 0)))
    if len(se) < 2:
        return np.zeros(basis.coefficient_count), 0.0
    ve = np.unique(np.r_[centre - dv, centre + dv])
    z, w = roots_legendre(order)
    s = (se[:-1, None] + np.diff(se)[:, None] * ((1 + z) / 2)).ravel()
    v = (ve[:-1, None] + np.diff(ve)[:, None] * ((1 + z) / 2)).ravel()
    weight = np.outer(
        (np.diff(se)[:, None] * w / 2).ravel(), (np.diff(ve)[:, None] * w / 2).ravel()
    )
    u = radius + s**2
    A = _density((u[:, None] - apex) / du) / du
    V = _density((v[:, None] - centre) / dv) / dv
    flux = 2 * s[:, None] * (A[:, 0, None] * V[:, 0] - A[:, 1, None] * V[:, 1])

    d = np.sqrt(u - INNER)
    outside = np.sqrt(OUTER - u)
    angle = np.arctan2(d, outside)
    fraction = s / d
    labels = np.column_stack(
        (np.repeat(angle, len(v)), np.tile(v, len(s)), np.repeat(fraction, len(v)))
    )
    x, jac = tube_jacobian(geometry["closed"], labels)
    da = np.repeat(s / (d * outside), len(v))
    df = np.repeat((radius - INNER) / d**3, len(v))
    xs = jac[:, 0] * da[:, None, None] + jac[:, 2] * df[:, None, None]
    area = abs(np.einsum("plc,plc->pl", x, np.cross(xs, jac[:, 1]))) / radius**3
    measure = (weight * flux).reshape(-1, 1)
    moments = source_pairings(x[:, 0], basis, measure, method="ducc")[:, 0]
    moments -= source_pairings(x[:, 1], basis, measure, method="ducc")[:, 0]
    squared = np.sum((weight * flux**2).reshape(-1, 1) / area)
    return moments, squared


def energy_bracket(degrees, moments, density_norm, cutoffs):
    """Enclose the Poisson energy without extrapolating its spectrum."""
    power = moments**2 / (4 * np.pi / (2 * degrees + 1))
    N = degrees * (degrees + 1)
    energy, upper = [], []
    for cutoff in cutoffs:
        keep = degrees <= cutoff
        partial = np.sum(power[keep] / N[keep])
        remainder = density_norm - np.sum(power[keep])
        energy.append(partial)
        upper.append(partial + remainder / ((cutoff + 1) * (cutoff + 2)))
    return energy, upper


def measure(folder, output, paths, radii, cutoffs, orders):
    """Measure the same physical footprints on independent rules."""
    pr = {}
    geo, _, _, gh = physical_current_sources(folder, pr)
    trace, tm = read_arrays(
        folder / "bisected-apex-poloidal-traces-20261126.npz", pr, keys=["paths", "endpoints"]
    )
    assert gh == tm["geometry_sha256"]
    ends = trace["endpoints"][[trace["paths"].tolist().index(p) for p in paths]]
    h = SHBasis(max(cutoffs), max(cutoffs), legendre_method="scipy")
    lower = np.empty((len(orders), len(radii), len(paths), len(cutoffs)))
    upper = np.empty_like(lower)
    density = np.empty(lower.shape[:-1])
    for k, order in enumerate(orders):
        for j, r in enumerate(radii):
            for i, pair in enumerate(ends):
                F, mass = footprint_moments(geo, r, pair, h, order)
                density[k, j, i] = mass
                lower[k, j, i], upper[k, j, i] = energy_bracket(np.asarray(h.n), F, mass, cutoffs)
            print("Footprint angular energy:", order, r, flush=True)
    write_packet(
        output,
        dict(
            paths=paths,
            radii=radii,
            cutoffs=cutoffs,
            orders=orders,
            lower=lower,
            upper=upper,
            density_norm=density,
        ),
        dict(scope=__doc__, geometry_sha256=gh, endpoints=ends.tolist(), provenance=pr),
        source=__file__,
    )


def projected_pairing(degrees, charge_moments, field_moments, cutoffs):
    """Pair P_L g with psi using their real Schmidt moments."""
    omega = 4 * np.pi / (2 * degrees + 1)
    return np.asarray(
        [
            (charge_moments[keep] / omega[keep, None]).T @ field_moments[keep]
            for keep in (degrees <= k for k in cutoffs)
        ]
    )


def projected_work(
    folder,
    output,
    solution,
    paths,
    radii,
    radial_order,
    shells,
    cutoffs,
    field_rule,
    observations,
    *,
    rate_packet=None,
):
    """Compare a finite circuit with its SH projection on one field.

    For -Delta psi = f, the full toroidal work against a footprint
    g is integral g psi. Restrict only g to geographic degrees <= L
    by pairing its moments with those of the very same psi. Thus
    full minus projected is the omitted part of the test, not a
    change of physical current or of the Poisson solve.
    """
    from apex_height_work import current_work_rows, height_profiles, nested_switch_load
    from apex_patch_work import combined_parent_load, local_shell_loads
    from closed_footprint_work import toroidal_test_load
    from experiments.igrf.toroidal_energy import gap_shell_quadrature
    from grazing_current_trials import full_trial
    from localized_cap_currents import CapFootprints, cell_fourier_moments
    from regular_cap_enrichment import parent_cap_sources
    from scipy.linalg import cholesky, solve_triangular
    from shell_current import shell_current_source

    pr = {}
    s, sm = read_arrays(solution, pr, keys=["rate", "old_indices", "current_orders"])
    _, parent = read_arrays(folder / "bisected-apex-switch-20261125.npz", pr, keys=[])
    t, tm = read_arrays(
        folder / "bisected-apex-poloidal-traces-20261126.npz", pr, keys=["paths", "endpoints"]
    )
    geo, native, training, gh = physical_current_sources(folder, pr)
    assert all(m["geometry_sha256"] == gh for m in (sm, tm, parent))
    assert tm["solution_sha256"] == sm["baseline_sha256"] == parent["sha256"]
    if rate_packet is None:
        g, gm = read_arrays(
            folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
            pr,
            keys=["physical_drive_gram"],
        )
        d, dm = read_arrays(
            folder / "bisected-apex-inner-source-voltage-budget-20261126.npz",
            pr,
            keys=["paths", "final_drive_white"],
        )
        assert (
            gm["geometry_sha256"] == dm["geometry_sha256"] == gh
            and dm["solution_sha256"] == sm["sha256"]
        )
        drive = solve_triangular(
            cholesky(g["physical_drive_gram"], lower=True).T, d["final_drive_white"].T
        )
        rates, drive_paths = s["rate"][-1] @ drive, d["paths"]
    else:
        c, cm = read_arrays(
            rate_packet, pr, keys=["drives", "physical_candidate", "equation_candidate"]
        )
        assert cm["geometry_sha256"] == gh and cm["solution_sha256"] == sm["sha256"]
        d, dm = read_arrays(
            folder / "bisected-apex-medium-shell-m80-action-20261126.npz",
            pr,
            keys=["drive", "drive_paths"],
        )
        assert dm["geometry_sha256"] == gh
        np.testing.assert_array_equal(c["drives"], d["drive"])
        rates, drive, drive_paths = c["physical_candidate"], c["drives"], d["drive_paths"]
    indices = s["old_indices"]
    inherited = np.zeros((max(indices) + 1, len(drive.T)))
    inherited[indices] = rates[: len(indices)]
    if rate_packet is not None:
        coords, coord_meta = read_arrays(
            Path(parent["difference_work"]["coordinates"]),
            pr,
            keys=["old_indices", "replaced", "change"],
        )
        np.testing.assert_array_equal(coords["old_indices"], indices)
        R = coords["change"]
        mixed = np.zeros((len(inherited), R.shape[1]))
        mixed[indices] = R[: len(indices)]
    coarse, low, last = (
        np.asarray(parent["coarse_edges"]),
        parent["order"],
        int(max(s["current_orders"])),
    )
    fine, _, _, density = height_profiles(coarse)
    np.testing.assert_array_equal(fine, sm["apex_edges"])
    ends = t["endpoints"][[t["paths"].tolist().index(p) for p in paths]]
    count, column = parent["longitude_count"], parent["column_cell"]
    full, _ = parent_cap_sources(folder, geo, native, pr)
    cap, cfg = full_trial(folder, low)
    cap = CapFootprints(
        geo, cap.patches[: -len(cfg["held_out_paths"])], bands=cap.bands, transfers=cap.transfers
    )
    K, M, _, q = field_rule
    dv = 2 * np.pi / count
    angular = cell_fourier_moments(dv * np.arange(count), dv, M, 0)[..., 0]
    flat = ends.reshape(-1, 4)
    mu = np.stack([cell_fourier_moments(np.array([v]), w, M, 0)[0, :, 0] for _, v, _, w in flat])
    if radial_order is not None:
        supports = [u for b in training[:5] for u in (b.apex - b.du, b.apex + b.du)]
        edges = np.r_[fine, supports, flat[:, 0] - flat[:, 2], flat[:, 0] + flat[:, 2]]
        radii, weights = gap_shell_quadrature(96, apex_edges=edges, min_panel_order=radial_order)
        inside = radii < max(flat[:, 0] + flat[:, 2])
        radii, weights = radii[inside], weights[inside]
    else:
        weights = np.ones(len(radii))  # shell density per unit radius
    active = np.arange(len(radii))
    if shells is not None:
        first, stop = shells
        if not 0 <= first < stop <= len(active):
            raise ValueError("Select a nonempty range of contributing shells.")
        active = active[first:stop]
    h = SHBasis(max(cutoffs), max(cutoffs), legendre_method="scipy")
    ell = np.asarray(h.n)
    complete, projected, source_gram, field_gram, equation_work = [], [], [], [], []
    for i in active:
        r = radii[i]
        src = shell_current_source(geo, full, r, field_rule)
        form = src.form
        F = nested_switch_load(
            src,
            r,
            q,
            training,
            cap,
            coarse,
            fine,
            density,
            angular,
            column,
            indices,
            inherited,
            rates,
            sm["old_count"],
            low,
            last,
        )
        form.factor()
        psi = form.solve(F)
        if rate_packet is not None:
            # The shell's physical self and mutual work, not just the
            # values of its field on a handful of perimeters.
            # b_T = -n x grad(psi); both rotations cancel in b_i.b_j.
            grad = form.gradient(psi)
            field_gram.append(
                weights[i] * np.einsum("qv,qvci,qvcj->ij", form.weights, grad, grad, optimize=True)
            )
            source_gram.append(
                weights[i] * F.reshape(-1, len(drive.T)).T @ psi.reshape(-1, len(drive.T))
            )
            del grad
            rows = current_work_rows(
                src,
                psi,
                r,
                q,
                training,
                cap,
                coarse,
                fine,
                density,
                angular,
                column,
                indices,
                added_orders=(low + 1, last),
            )
            # Integrate near-cancelling FAC differences before pairing
            # with the field, as in the magnetic evolution equations.
            differences = combined_parent_load(src, r, q, training, cap, coarse, low, mixed)
            for ids, patch in local_shell_loads(form, r, coarse, angular, q, column):
                differences += patch @ R[len(indices) + ids]
            rows[coords["replaced"]] = differences.reshape(-1, R.shape[1]).T @ psi.reshape(
                -1, len(drive.T)
            )
            equation_work.append(weights[i] * rows)
        test = toroidal_test_load(form, r, flat, mu, q)
        scale = weights[i] * sm["voltage_unit"]
        complete.append(scale * (test.reshape(-1, len(ends)).T @ psi.reshape(-1, len(drive.T))))
        del src, form, F
        moments = np.column_stack([footprint_moments(geo, r, pair, h, 56)[0] for pair in ends])
        per_rule = []
        for nv, quadrature in observations:
            obs = shell_current_source(geo, native, r, (K, M, nv, quadrature)).form
            value = obs.values(psi)
            # The circuit has zero total radial charge. Remove the
            # arbitrary potential constant before integrating moments.
            area = obs.weights / r**2
            value -= np.einsum("qv,qvd->d", area, value) / area.sum()
            mapped = source_pairings(
                obs.normal.reshape(-1, 3),
                h,
                (area[..., None] * value).reshape(-1, len(drive.T)),
                method="ducc",
            )
            per_rule.append(scale * projected_pairing(ell, moments, mapped, cutoffs))
            del obs, value
        projected.append(per_rule)
        print("Projected toroidal ribbon:", i + 1, "of", len(radii), flush=True)
    write_packet(
        output,
        dict(
            paths=paths,
            radii=radii,
            weights=weights,
            shells=active,
            cutoffs=cutoffs,
            full_V=complete,
            projected_V=projected,
            drive=drive,
            drive_paths=drive_paths,
            **(
                dict(
                    physical_rates=rates,
                    source_gram=source_gram,
                    field_gram=field_gram,
                    equation_work=equation_work,
                    gram_from_equations=c["equation_candidate"].T @ np.stack(equation_work),
                )
                if rate_packet is not None
                else {}
            ),
        ),
        dict(
            scope=projected_work.__doc__,
            geometry_sha256=gh,
            solution_sha256=sm["sha256"],
            **(
                dict(rate_sha256=cm["sha256"], coordinates_sha256=coord_meta["sha256"])
                if rate_packet is not None
                else {}
            ),
            field_rule=field_rule,
            observations=observations,
            radial_order=radial_order,
            endpoints=ends.tolist(),
            provenance=pr,
        ),
        source=__file__,
    )


def compare_source(folder, output, solution, fields, cutoffs, refine):
    """Separate the cutoff of the footprint from disagreement inside it.

    Projecting a field already obtained on the joined shell is not
    the same as solving Poisson on geographic harmonics. For the
    latter integrate each physical current against Y_lm and divide
    by l(l+1); no joined Poisson coefficients enter this integral.
    """
    from apex_height_observation import nested_flux_rows
    from apex_height_work import height_profiles
    from apex_patch_observation import patch_flux
    from closed_current_completion import trial_modes
    from experiments.igrf.closed_tube_currents import apex_prolongation
    from grazing_current_observation import grouped_flux
    from grazing_current_trials import full_trial
    from localized_cap_currents import CapFootprints
    from periodic_current_observation import periodic_flux_work, physical_flux
    from periodic_current_work import periodic_labels
    from regular_cap_enrichment import regular_cap_modes

    pr = {}
    a, fm = read_arrays(fields, pr)
    s, sm = read_arrays(solution, pr, keys=["rate", "old_indices", "current_orders"])
    _, parent = read_arrays(folder / "bisected-apex-switch-20261125.npz", pr, keys=[])
    geo, native, training, gh = physical_current_sources(folder, pr)
    assert fm["solution_sha256"] == sm["sha256"] and parent["sha256"] == sm["baseline_sha256"]
    assert gh == sm["geometry_sha256"] == fm["geometry_sha256"]
    cuts = np.array([a["cutoffs"].tolist().index(k) for k in cutoffs])
    if np.any(np.diff(cutoffs) <= 0):
        raise ValueError("Use increasing harmonic cutoffs.")
    coarse, low, last = parent["coarse_edges"], parent["order"], max(s["current_orders"])
    fine, added, nearby, _ = height_profiles(np.asarray(coarse))
    np.testing.assert_array_equal(fine, sm["apex_edges"])
    knot = apex_prolongation(np.asarray(coarse), fine)
    labels = periodic_labels(last, fine)
    old_band = (labels[:, 1] + 1) // 2 <= low
    np.testing.assert_array_equal(labels[old_band], periodic_labels(low, fine))
    reg, coords, _ = regular_cap_modes(folder, geo, pr)
    # Change source sampling only, never the trial or its current.
    periodic_rule = (24, 512) if refine else (16, 384)
    mapped_rule = (256, 128, 768, 28) if refine else (192, 96, 512, 20)
    patch_rule = (28, 28) if refine else (20, 18)
    nmap, ncap, nlon, nturn = mapped_rule
    sources = ((native, nmap), (reg.coordinates(coords), ncap))
    cap, cfg = full_trial(folder, ncap)
    local = grouped_flux(
        CapFootprints(
            geo,
            cap.patches[: -len(cfg["held_out_paths"])],
            bands=cap.bands,
            transfers=cap.transfers,
        )
    )
    modes, _, controls = trial_modes()
    indices = s["old_indices"]
    rates = a["physical_rates"] if "physical_rates" in a else s["rate"][-1] @ a["drive"]
    ends = np.asarray(fm["endpoints"])
    h = SHBasis(max(cutoffs), max(cutoffs), legendre_method="scipy")
    ell = np.asarray(h.n)
    geographic, by_family = [], []
    for i in a["shells"]:
        r, dr = a["radii"][i], a["weights"][i]
        g = np.column_stack([footprint_moments(geo, r, pair, h, 56)[0] for pair in ends])
        # physical_flux integrates r^-2 times the normalized harmonic
        # source.  dr r² / l(l+1) is the toroidal magnetic inverse.
        field = (dr * r**2 / (ell * (ell + 1)))[:, None] * g
        T = np.column_stack(
            [
                field * ((lo < ell) & (ell <= hi))[:, None]
                for lo, hi in zip([0, *cutoffs[:-1]], cutoffs, strict=True)
            ]
        )
        work = periodic_flux_work(geo, h, r, T, None, last, *periodic_rule, 2, apex_edges=fine)
        periodic, heights = nested_flux_rows(work[:, old_band], knot, added, nearby, low)
        raw = physical_flux(
            geo,
            h,
            r,
            T,
            None,
            sources,
            training,
            local,
            modes[len(controls) :],
            ncap,
            nlon,
            nturn,
            order=low,
            apex_edges=coarse,
            periodic=periodic,
        )
        patches = [
            patch_flux(
                geo,
                h,
                r,
                T,
                None,
                np.asarray(coarse),
                parent["longitude_count"],
                *patch_rule,
                column_cell=cell,
            )
            for cell in (None, parent["column_cell"])
        ]
        rows = np.column_stack((raw[:, indices], *patches, heights, work[:, ~old_band]))
        bands = (rows @ rates).reshape(len(cutoffs), len(ends), -1)
        geographic.append(sm["voltage_unit"] * np.cumsum(bands, axis=0))
        group = np.concatenate(
            (
                np.select(
                    (indices < 83, indices < 173, indices < raw.shape[1] - periodic.shape[1]),
                    (0, 1, 2),
                    default=3,
                ),
                np.full(sum(p.shape[1] for p in patches), 4),
                np.full(heights.shape[1], 5),
                np.full(sum(~old_band), 6),
            )
        )
        pieces = np.stack(
            [(rows[:, group == k] @ rates[group == k]).reshape(bands.shape) for k in range(7)]
        )
        by_family.append(sm["voltage_unit"] * np.cumsum(pieces, axis=1))
        print("Independent harmonic source:", i + 1, "of", len(a["radii"]), flush=True)
    write_packet(
        output,
        dict(
            paths=a["paths"],
            drive_paths=a["drive_paths"],
            drive=a["drive"],
            radii=a["radii"],
            weights=a["weights"],
            shells=a["shells"],
            cutoffs=cutoffs,
            full_V=a["full_V"],
            joined_band_V=a["projected_V"][:, -1, cuts],
            geographic_V=geographic,
            geographic_by_family_V=by_family,
        ),
        dict(
            scope=compare_source.__doc__,
            geometry_sha256=gh,
            solution_sha256=sm["sha256"],
            **(dict(rate_sha256=fm["rate_sha256"]) if "rate_sha256" in fm else {}),
            radial_order=fm["radial_order"],
            joined_rule=fm["field_rule"],
            endpoints=fm["endpoints"],
            observation_rule=fm["observations"][-1],
            source_rules=dict(periodic=periodic_rule, mapped=mapped_rule, patches=patch_rule),
            families=[
                "original mapped FACs and sheets",
                "first closed footprint and smooth currents",
                "other cap and smooth currents",
                "coarse periodic FACs",
                "local patch pairs",
                "nested apex-height profiles",
                "longitude orders above the parent",
            ],
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--paths", type=int, nargs="+")
    domain = p.add_mutually_exclusive_group()
    domain.add_argument("--radii", type=float, nargs="+")
    domain.add_argument("--radial-order", type=int)
    p.add_argument("--cutoffs", type=int, nargs="+", required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--orders", type=int, nargs="+")
    mode.add_argument("--solution", type=Path)
    p.add_argument("--field-rule", type=int, nargs=4)
    p.add_argument(
        "--rates",
        type=Path,
        help="Measure this candidate's actual physical currents and shell work.",
    )
    p.add_argument("--observe", type=int, nargs=2, action="append")
    p.add_argument("--shells", type=int, nargs=2)
    p.add_argument(
        "--refine-source",
        action="store_true",
        help="Increase only the independent source quadratures.",
    )
    p.add_argument(
        "--compare-field", type=Path, help="Measure these same shells from the physical currents."
    )
    a = p.parse_args()
    if a.rates is not None and (a.solution is None or a.compare_field is not None):
        p.error("--rates applies only to measuring a shell field on a solution's current basis.")
    if a.compare_field is not None:
        if (
            not a.solution
            or a.paths
            or a.radii
            or a.radial_order
            or a.shells
            or a.field_rule
            or a.observe
        ):
            p.error(
                "The source comparison takes its field, shells, paths and drives from the saved packet; specify its solution and the cutoffs."
            )
        compare_source(a.folder, a.output, a.solution, a.compare_field, a.cutoffs, a.refine_source)
    elif a.refine_source:
        p.error("--refine-source applies to the independent harmonic source comparison.")
    elif not a.paths or (a.radii is None and a.radial_order is None):
        p.error("Select physical paths and either radii or a radial order.")
    elif a.solution:
        if not a.field_rule or not a.observe:
            p.error("Projected work needs a field rule and independent observation quadrature.")
        projected_work(
            a.folder,
            a.output,
            a.solution,
            a.paths,
            a.radii,
            a.radial_order,
            a.shells,
            a.cutoffs,
            a.field_rule,
            a.observe,
            rate_packet=a.rates,
        )
    elif a.radii is not None:
        measure(a.folder, a.output, a.paths, a.radii, a.cutoffs, a.orders)
    else:
        p.error("Specify physical radii for the footprint energy test.")
