"""Pair known ideal electric curls with the actual driven IGRF currents.

For a force-free test field b, integrate -curl(E)·b over the gap.
E·curl(b) vanishes, including on field-aligned sheets. If E is zero
at the bottom and grad(Phi) at the top, the remaining work is +∫Phi dI
at the top. Two independent zero-trace lifts test the interior alone.
The electric fields are constructed without a magnetic solve.
"""

import argparse
import re
from pathlib import Path

import numpy as np
from extend_longitude_potentials import write_packet
from ideal_gradient_lift import lift_spectra
from ideal_ribbon_observation import poloidal_curl_source
from kompe import SHBasis
from scipy.special import roots_legendre
from scripts.tools.check_igrf_mapping import igrf_coefficients
from scripts.tools.observe_coupled_fields import INNER, OUTER, read_arrays


def potential_coefficients(r, radial, tangent):
    """Separate h and h' in the vector potential of -curl(h E).

    E = A Y n + P grad(Y) + T n×grad(Y). Adding grad(r P Y) to -E
    leaves the curl unchanged and gives a potential whose tangential
    trace vanishes at both ends. Its work can be paired directly
    with j_DF and j_r, without differentiating reconstructed currents.
    """
    p = np.arange(1, len(radial) + 1)
    power = r[:, None] ** (-p - 2)
    df = -np.einsum("rp,pld->rld", power, tangent[:, 1])
    # (r h r^(-p-2))' = r^(-p-2) [r h' - (p+1) h].
    cf = np.einsum("rp,pld->rld", power, tangent[:, 0])
    chi0 = np.einsum("rp,pld->rld", power, -(p + 1)[:, None, None] * tangent[:, 0] - radial)
    return df, chi0, r[:, None, None] * cf


def radial_profiles(r, panel_edges=()):
    """Driven, zero-trace and panel-local ideal test fields."""
    s = (r - INNER) / (OUTER - INNER)
    even, de = 4 * s * (1 - s), 4 * (1 - 2 * s)
    h = [s, even, even * (2 * s - 1)]
    dh = [v / (OUTER - INNER) for v in (np.ones_like(s), de, de * (2 * s - 1) + 2 * even)]
    for lo, hi in zip(panel_edges[:-1], panel_edges[1:], strict=True):
        # This polynomial and its derivative vanish at both interfaces.
        u = np.clip((r - lo) / (hi - lo), 0, 1)
        h.append(16 * (u * (1 - u)) ** 2)
        dh.append(32 * u * (1 - u) * (1 - 2 * u) / (hi - lo))
    return np.array(h), np.array(dh)


def source_weights(edges, offsets, radii):
    """Physical dr for each saved square-root Gauss panel."""
    weights = np.empty_like(radii)
    for lo, hi, start, end in zip(edges[:-1], edges[1:], offsets[:-1], offsets[1:], strict=True):
        z, w = roots_legendre(end - start)
        t = (z + 1) / 2
        np.testing.assert_allclose(radii[start:end], hi - (hi - lo) * t**2, rtol=0, atol=2e-15)
        weights[start:end] = (hi - lo) * t * w
    return weights


def measure(step, field, grid, fine_sources, sources, shells, shell_dirs, output):
    """Compare signed cross-drive work on both free solutions."""
    pr = {}
    s, sm = read_arrays(step, pr, keys=["applied_work", "drives", "fine_coefficients"])
    b, bm = read_arrays(field, pr, keys=["degree", "order", "source_radii", "source_dual"])
    g, gm = read_arrays(
        grid, pr, keys=["degree", "order", "radial_edges", "offsets", "source_radii"]
    )
    f, fm = read_arrays(fine_sources, pr, keys=["current_df", "source_radii"])
    sh, rm = read_arrays(shells, pr, keys=["radii", "weights"])
    assert bm["step_sha256"] == sm["sha256"] and bm["states"] == ["previous", "new"]
    assert gm["sha256"] == bm["candidate_sha256"] == fm["candidate_sha256"]
    assert fm["directions_sha256"] == sm["sources_sha256"] == bm["directions_sha256"]
    assert rm["sha256"] == sm["radial_sha256"] and rm["geometry_sha256"] == sm["geometry_sha256"]
    r = g["source_radii"]
    for packet in (f, b):
        np.testing.assert_array_equal(r, packet["source_radii"])
    main, c = igrf_coefficients()
    seed = SHBasis(8, 8, min_degree=0, legendre_method="scipy")
    modes, A, tangent = lift_spectra(main, c, seed, s["drives"], 40)

    def modes_of(packet):
        keep = packet["degree"] <= modes.max_degree
        np.testing.assert_array_equal(packet["degree"][keep], modes.n)
        np.testing.assert_array_equal(packet["order"][keep], modes.m)
        return keep

    keep = modes_of(g)
    np.testing.assert_array_equal(modes_of(b), keep)
    # First measure the driven lift in the reconstructed Green field.
    J = poloidal_curl_source(r, modes, tangent[:, 1])
    green = np.einsum("rla,rlb->ab", J, b.pop("source_dual")[:, keep], optimize=True)
    # Repeat on the original FACs, sheets and added FACs directly.
    amplitudes = np.concatenate(s["fine_coefficients"][[0, -1]], axis=1)
    df = f.pop("current_df")[:, keep] @ amplitudes
    seen = []
    for path in sorted(sources.glob("p*.npz")):
        j, jm = read_arrays(path, pr, keys=["degree", "order", "radii", "intervals", "df"])
        assert jm["switch_sha256"] == sm["sha256"] and jm["radial_sha256"] == gm["radial_sha256"]
        ix = j["intervals"]
        np.testing.assert_array_equal(ix, np.arange(ix[0], ix[-1] + 1))
        at = slice(g["offsets"][ix[0]], g["offsets"][ix[-1] + 1])
        np.testing.assert_array_equal(j["radii"], r[at])
        df[at] += j["df"][:, modes_of(j)]
        seen.extend(ix)
    np.testing.assert_array_equal(seen, np.arange(len(g["radial_edges"]) - 1))
    omega = 4 * np.pi / (2 * modes.n + 1)
    dr = source_weights(g["radial_edges"], g["offsets"], r)
    rr, wr = sh["radii"], sh["weights"]
    # The native nodes descend within each panel. Its weights sum to
    # its exact width; every toroidal edge is a poloidal edge too.
    starts = np.r_[0, np.flatnonzero(np.diff(rr) > 0) + 1]
    edges = INNER + np.r_[0, np.cumsum(np.add.reduceat(wr, starts))]
    nearest = abs(edges[:, None] - g["radial_edges"]).argmin(axis=1)
    np.testing.assert_allclose(g["radial_edges"][nearest], edges, rtol=0, atol=2e-14)
    edges = g["radial_edges"][nearest]
    np.testing.assert_allclose(edges[[0, -1]], [INNER, OUTER], rtol=0, atol=2e-14)
    pol, _, _ = potential_coefficients(r, A, tangent)
    p = np.einsum(
        "r,l,rla,rlb->rab", r**2, omega * modes.n * (modes.n + 1), pol, df, optimize=True
    )
    h, _ = radial_profiles(r, edges)
    poloidal = np.einsum("sr,rab->sab", h * dr, p)
    # j_r is a Schmidt coefficient, not an integral against Y.
    _, chi0, chi1 = potential_coefficients(rr, A, tangent)
    h, dh = radial_profiles(rr, edges)
    toroidal, moments, refinements = [], [], []
    for folder in shell_dirs:
        shell_work = np.empty((2, len(rr), *p.shape[1:]))
        seen, rules = [], set()
        for path in sorted(folder.glob("*.npz")):
            if not re.fullmatch(r"s\d+-\d+", path.stem):
                continue
            j, jm = read_arrays(
                path, pr, keys=["degree", "order", "indices", "radii", "weights", "jr", "drives"]
            )
            assert jm["step_sha256"] == sm["sha256"] and jm["radial_sha256"] == rm["sha256"]
            np.testing.assert_array_equal(j["drives"], s["drives"])
            i = j["indices"]
            np.testing.assert_array_equal(j["radii"], rr[i])
            np.testing.assert_array_equal(j["weights"], wr[i])
            jr = j["jr"][:, modes_of(j)].reshape(len(i), len(omega), -1)
            for k, chi in enumerate((chi0, chi1)):
                shell_work[k, i] = np.einsum(
                    "r,l,rla,rlb->rab", rr[i] ** 2, omega, chi[i], jr, optimize=True
                )
            seen.extend(i)
            rules.add(jm["source_refinement"])
        np.testing.assert_array_equal(sorted(seen), np.arange(len(rr)))
        if len(rules) != 1:
            raise ValueError("Do not mix source refinements within a shell integral.")
        toroidal.append(np.einsum("ksr,krab->sab", np.array([h, dh]) * wr, shell_work))
        moments.append(shell_work)
        refinements.append(rules.pop())
    # Applied work is -upper_work. Put the electric test first.
    expected = np.zeros_like(poloidal)
    expected[0] = np.concatenate(s["applied_work"][[0, -1]].transpose(0, 2, 1), axis=1)
    write_packet(
        output,
        dict(
            drives=s["drives"],
            source_refinement=refinements,
            radial_edges=edges,
            poloidal_radii=r,
            poloidal_dr=dr,
            poloidal_density=p,
            toroidal_radii=rr,
            toroidal_dr=wr,
            toroidal_density=moments,
            boundary_work=expected,
            green_poloidal_work=green,
            poloidal_work=poloidal,
            toroidal_work=toroidal,
            defect=poloidal + toroidal - expected,
        ),
        dict(
            scope=__doc__,
            step_sha256=sm["sha256"],
            geometry_sha256=sm["geometry_sha256"],
            profiles=[
                "driven linear",
                "zero-trace even",
                "zero-trace odd",
                "one zero-trace bubble per radial panel, in order",
            ],
            field_columns="previous three drive rates, new three drive rates",
            work_axes="radial profile, electric drive, magnetic field column; toroidal work and defect also lead with source rule",
            provenance=pr,
        ),
        source=__file__,
    )


def refine_panel(
    step,
    solution,
    sources,
    comparison,
    panel,
    order,
    split,
    output,
    *,
    with_toroidal=None,
    native_poloidal=False,
):
    """Reintegrate one current component at fixed physical rates."""
    from green_apex_fields import closed_apex_spectrum
    from longitude_current_shell_work import physical_current_sources
    from poloidal_current_spectrum import current_spectrum

    pr = {}
    b, bm = read_arrays(comparison, pr)
    k, km = read_arrays(step, pr, keys=["drives", "old_physical_currents", "fine_coefficients"])
    s, sm = read_arrays(solution, pr, keys=["old_indices", "profile", "signed_order"])
    _, pm = read_arrays(solution.parent / "bisected-apex-switch-20261125.npz", pr, keys=[])
    y, ym = read_arrays(sources, pr, keys=["fine_currents", "apex_edges"])
    geo, native, tubes, gh = physical_current_sources(solution.parent, pr)
    assert gh == bm["geometry_sha256"] == km["geometry_sha256"] == sm["geometry_sha256"]
    assert km["sha256"] == bm["step_sha256"] and ym["sha256"] == km["sources_sha256"]
    assert km["solution_sha256"] == ym["solution_sha256"] == sm["sha256"]
    assert sm["baseline_sha256"] == pm["sha256"]
    np.testing.assert_array_equal(k["drives"], b["drives"])
    ref = np.flatnonzero(b["source_refinement"] == 1).item()
    old = np.concatenate(k["old_physical_currents"][[0, -1]], axis=1)
    released = y["fine_currents"] @ np.concatenate(k["fine_coefficients"][[0, -1]], axis=1)
    current = current_spectrum(solution.parent, geo, native, tubes, s, sm, pm, pr, old)
    main, c = igrf_coefficients()
    seed = SHBasis(8, 8, min_degree=0, legendre_method="scipy")
    modes, A, tang = lift_spectra(main, c, seed, k["drives"], 40)

    edges = b["radial_edges"]
    lo, hi = edges[panel : panel + 2]
    knots = y["apex_edges"]
    cuts = np.r_[lo, knots[(knots > lo) & (knots < hi)], hi] if split else np.array([lo, hi])
    z, w = roots_legendre(order)
    t = (z + 1) / 2
    r = (cuts[1:, None] - np.diff(cuts)[:, None] * t**2).ravel()
    dr = (np.diff(cuts)[:, None] * (t * w)).ravel()
    omega = 4 * np.pi / (2 * modes.n + 1)
    if with_toroidal is not None:
        tor, tm = read_arrays(with_toroidal, pr, keys=["edges", "radii", "dr", "updated_defect"])
        assert tm["comparison_sha256"] == bm["sha256"] and tm["step_sha256"] == km["sha256"]
        np.testing.assert_array_equal(tor["edges"], cuts)
        np.testing.assert_array_equal(tor["radii"], r)
        np.testing.assert_array_equal(tor["dr"], dr)
        rp, wp = b["poloidal_radii"], b["poloidal_dr"]
        at = (rp > lo) & (rp < hi)
        h, _ = radial_profiles(rp[at], edges)
        stored = np.einsum("sr,rab->sab", h * wp[at], b["poloidal_density"][at])
        if native_poloidal:
            r, dr = rp[at], wp[at]
        pol, _, _ = potential_coefficients(r, A, tang)
        norm = omega * modes.n * (modes.n + 1)
        density = []
        for i, radius in enumerate(r):
            jdf = current(modes, radius, component="df")
            jdf += closed_apex_spectrum(
                geo, modes, radius, knots, released, 10, 384, components=("df",)
            )[1]
            density.append(pol[i].T @ ((radius**2 * norm)[:, None] * jdf))
            print(f"Physical tangent current: {i + 1}/{len(r)} at r={radius:.8f}", flush=True)
        h, _ = radial_profiles(r, edges)
        fresh = np.einsum("sr,rab->sab", h * dr, density)
        write_packet(
            output,
            dict(
                radii=r,
                dr=dr,
                poloidal_density=density,
                native_panel_work=stored,
                refined_panel_work=fresh,
                updated_defect=tor["updated_defect"] + fresh - stored,
            ),
            dict(
                scope="Repeat the horizontal-current work on original or matched radial nodes.",
                comparison_sha256=bm["sha256"],
                toroidal_sha256=tm["sha256"],
                geometry_sha256=gh,
                step_sha256=km["sha256"],
                native_poloidal=native_poloidal,
                panel=panel,
                angular_degree=modes.max_degree,
                provenance=pr,
            ),
            source=__file__,
        )
        return
    if native_poloidal:
        raise ValueError("--native-poloidal requires a toroidal field for comparison.")
    rr = b["toroidal_radii"]
    ix = np.flatnonzero((rr > lo) & (rr < hi))
    # Keep a shared native point in each rule. Establish a fresh
    # whole-panel reference before attributing a change to dr alone.
    probe = ix[len(ix) // 2]
    radii = np.r_[rr[probe], r]
    _, a0, a1 = potential_coefficients(radii, A, tang)
    moments, gram = [], []
    for i, radius in enumerate(radii):
        jr = current(modes, radius, component="radial")
        jr += closed_apex_spectrum(
            geo, modes, radius, knots, released, 10, 384, components=("radial",)
        )[0]
        moments.append([a[i].T @ (radius**2 * omega[:, None] * jr) for a in (a0, a1)])
        previous, new = np.split(jr, 2, axis=1)
        j = np.column_stack((previous, new - previous))
        gram.append(j.T @ ((radius**4 * omega / (modes.n * (modes.n + 1)))[:, None] * j))
        print(f"Physical crossing current: {i}/{len(r)} at r={radius:.8f}", flush=True)
    replay = np.array(moments[0])
    moments = np.array(moments[1:]).swapaxes(0, 1)
    h, dh = radial_profiles(r, edges)
    fresh = np.einsum("ksr,krab->sab", np.array([h, dh]) * dr, moments)
    h, dh = radial_profiles(rr[ix], edges)
    native = np.einsum(
        "ksr,krab->sab",
        np.array([h, dh]) * b["toroidal_dr"][ix],
        b["toroidal_density"][ref][:, ix],
    )
    write_packet(
        output,
        dict(
            edges=cuts,
            radii=r,
            dr=dr,
            replay_radius=rr[probe],
            native_point_work=replay,
            native_point_minus_archive=replay - b["toroidal_density"][ref, :, probe],
            source_moments=moments,
            native_panel_work=native,
            refined_panel_work=fresh,
            updated_defect=b["defect"][ref] + fresh - native,
            partial_toroidal_gram=np.einsum("r,rab->ab", dr, gram[1:]),
        ),
        dict(
            scope=refine_panel.__doc__,
            step_sha256=km["sha256"],
            geometry_sha256=gh,
            comparison_sha256=bm["sha256"],
            panel=panel,
            split_at_source_knots=split,
            radial_order=order,
            angular_degree=modes.max_degree,
            released_source_rule=[10, 384],
            partial_gram_columns="three previous rates, three new-minus-previous rates",
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    m = sub.add_parser("measure")
    for name in ("step", "field", "grid", "fine_sources", "sources", "shells"):
        m.add_argument(name, type=Path)
    m.add_argument("shell_dirs", nargs="+", type=Path)
    m.set_defaults(action=measure)
    p = sub.add_parser("panel")
    for name in ("step", "solution", "sources", "comparison"):
        p.add_argument(name, type=Path)
    p.add_argument("--panel", required=True, type=int)
    p.add_argument("--order", required=True, type=int)
    p.add_argument("--split", action="store_true")
    p.add_argument("--with-toroidal", type=Path, help="Add j_DF work to this completed j_r test.")
    p.add_argument(
        "--native-poloidal",
        action="store_true",
        help="Use original poloidal nodes for the j_DF control.",
    )
    p.set_defaults(action=refine_panel)
    for command in (m, p):
        command.add_argument("--output", required=True, type=Path)
    args = vars(parser.parse_args())
    args.pop("action")(**args)
