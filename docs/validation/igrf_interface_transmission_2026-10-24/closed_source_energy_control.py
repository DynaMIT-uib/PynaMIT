"""Measure how closed-source integration changes the magnetic solve.

Reintegrate the 187 distributed closed FAC columns of the full-circle
trial. Keep all other sources, the toroidal field and the applied drive
fixed. On the same radial splines and harmonics, find the field change
dF from Ampere's equation. D = dF.T dF is positive and gives a bound;
it is not the change in magnetic energy. For a re-solve also integrate
V = F.T dF against every original field. Then dH = V + V.T + D, with
the changed columns inserted in their original current coordinates.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from closed_current_completion import trial_modes
from closed_exchange_currents import ClosedExchangeCurrents
from closed_switch_work import unit_drive_operator
from common_poloidal_field import field_work, radial_trial
from experiments.igrf.closed_tube_currents import closed_shell_source_moments, meridional_transport
from extend_longitude_potentials import write_packet
from grazing_current_observation import grouped_flux, physical_flux_rows
from grazing_current_solve import field_columns, poloidal_bands, resolved_current_energy
from grazing_current_trials import full_trial
from kompe import SHBasis
from localized_cap_currents import CapFootprints
from longitude_current_shell_work import physical_current_sources
from regular_cap_enrichment import regular_cap_modes
from regular_cap_weak_faraday import closed_meridian_rule, distributed_closed_fac
from scipy.linalg import cho_solve, cholesky, eigh, solve_triangular, svdvals
from scripts.tools.observe_coupled_fields import OUTER, read_arrays


def assemble(folder, output, *, mutual=False):
    """Integrate the poloidal field difference over the whole gap."""
    pr = {}
    geo, native, training, gh = physical_current_sources(folder, pr)
    current = ClosedExchangeCurrents()
    for name in (
        "closed_exchange_currents.py",
        "regular_cap_weak_faraday.py",
        "common_poloidal_field.py",
    ):
        path = Path(__file__).with_name(name)
        pr[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    _, pm = read_arrays(folder / "cap-trace-P-fine-q64-L49-72-20261125.npz", pr, keys=[])
    seed, _ = read_arrays(
        folder / "cap-trace-switch-fine-refined-q64-i128-L72-20261125.npz", pr, keys=["rate"]
    )
    assert pm["geometry_sha256"] == gh
    degree, panels, order, angular, nv = pm["rule"]
    h = SHBasis(degree, degree, legendre_method="scipy")
    ell = np.asarray(h.n)
    idx, _, control = trial_modes()
    idx = idx[len(control) :]
    columns = np.r_[
        88:173, len(seed["rate"][-1]) : len(seed["rate"][-1]) + len(idx) + len(current.labels)
    ]
    edges = [u for b in training[:5] for u in (b.apex - b.du, b.apex + b.du)]
    edges.extend(current.radial_knots[1:-1])
    b, rr, dr = radial_trial(panels, edges, order)
    V, D = b(rr), b(rr, nu=1)
    K0, K1 = D.T @ (dr[:, None] * D), V.T @ ((dr / rr**2)[:, None] * V)
    loads = np.zeros((V.shape[1], len(ell), len(columns)))
    if mutual:
        nominal = np.zeros_like(loads)

    def transport(u, v):
        return None, np.column_stack(
            (distributed_closed_fac(u, v), meridional_transport(u, v, 5, 5)[1][:, idx])
        )

    for i, (r, w) in enumerate(zip(rr, dr, strict=True)):
        d = np.sqrt(OUTER - r)
        bb, ww = [], []
        for q, pan, sign in ((order + 2, 1, -1), (14, 2, 1)):
            beta, bw = closed_meridian_rule(r, q, turn_panels=pan)
            bb.extend(beta)
            ww.extend(sign * bw)
        v = np.tile(2 * np.pi * np.arange(nv) / nv, len(bb))
        _, global_df = closed_shell_source_moments(
            geo,
            h,
            transport,
            d,
            np.repeat(bb, nv),
            v,
            np.repeat(ww, nv) * (2 * np.pi / nv),
            components=("df",),
        )
        _, coarse = current.shell_moments(geo, h, r, order + 2, 24, ("df",))
        _, fine = current.shell_moments(geo, h, r, 14, 40, ("df",), turn_panels=2)
        delta = np.column_stack((global_df, fine - coarse))
        if mutual:
            beta, bw = closed_meridian_rule(r, order + 2)
            _, prior = closed_shell_source_moments(
                geo,
                h,
                transport,
                d,
                np.repeat(beta, nv),
                np.tile(2 * np.pi * np.arange(nv) / nv, len(beta)),
                np.repeat(bw, nv) * (2 * np.pi / nv),
                components=("df",),
            )
            original = np.column_stack((prior, coarse))
        for j in np.flatnonzero(V[i]):
            loads[j] -= (r * w * V[i, j] / d) * delta
            if mutual:
                nominal[j] -= (r * w * V[i, j] / d) * original
        if i % 32 == 0:
            print("Physical closed-current field difference", i + 1, "/", len(rr), flush=True)
    gram = np.zeros((len(columns), len(columns)))
    if mutual:
        field = np.empty_like(loads)
        native_cross = np.zeros_like(gram)
        native_gram = np.zeros_like(gram)
    for lev in np.unique(ell):
        N = lev * (lev + 1)
        use = ell == lev
        s, W = field_work(K0 + N * K1, loads[:, use].reshape(len(K0), -1))
        W = W.reshape(-1, len(columns))
        gram += (4 * np.pi * N / (2 * lev + 1)) * (W.T @ W)
        if mutual:
            field[:, use] = s.reshape(len(K0), -1, len(columns))
            _, W0 = field_work(K0 + N * K1, nominal[:, use].reshape(len(K0), -1))
            W0 = W0.reshape(-1, len(columns))
            native_cross += (4 * np.pi * N / (2 * lev + 1)) * (W0.T @ W)
            native_gram += (4 * np.pi * N / (2 * lev + 1)) * (W0.T @ W0)
    arrays = dict(delta_field_gram=gram, raw_columns=columns)
    if mutual:
        # V_ij=(F_i,delta F_j). Together with the positive error Gram
        # this updates every affected row AND column of F.T F.
        check, cm = read_arrays(
            folder / "closed-exchange-source-energy-20261125.npz", pr, keys=["delta_field_gram"]
        )
        assert cm["geometry_sha256"] == gh
        np.testing.assert_allclose(gram, check["delta_field_gram"], rtol=3e-8, atol=3e-17)
        cap, settings = full_trial(folder, 64)
        local = grouped_flux(
            CapFootprints(
                geo,
                cap.patches[: -len(settings["held_out_paths"])],
                bands=cap.bands,
                transfers=cap.transfers,
            )
        )
        regular, modes, _ = regular_cap_modes(folder, geo, pr)
        sources = ((native, 128), (regular.coordinates(modes), angular))
        end = len(seed["rate"][-1])
        cross = np.zeros((end + len(idx) + len(current.labels), len(columns)))
        norm = 4 * np.pi * ell * (ell + 1) / (2 * ell + 1)
        batches = np.array_split(np.arange(len(columns)), 3)
        for i, (r, w) in enumerate(zip(rr, dr, strict=True)):
            s = (V[i] @ field.reshape(len(K0), -1)).reshape(len(ell), -1)
            for block in batches:
                P = (-r * w * norm)[:, None] * s[:, block]
                cross[:end, block] += physical_flux_rows(
                    geo,
                    h,
                    r,
                    None,
                    P,
                    sources,
                    training,
                    local,
                    shell_rule=(angular, nv, order + 2),
                ).T
            if i % 24 == 0:
                print("Mutual work of refined physical currents", i + 1, "/", len(rr), flush=True)
        cross[end:] = native_cross[85:]
        np.testing.assert_allclose(cross[columns[:85]], native_cross[:85], rtol=2e-7, atol=2e-13)
        arrays.update(nominal_mutual_delta=cross, nominal_changed_gram=native_gram)
    write_packet(
        output,
        arrays,
        dict(
            scope=__doc__,
            geometry_sha256=gh,
            degree=degree,
            radial_rule=[panels, order],
            changed_currents=["85 earlier distributed", "38 smooth global", "64 full-circle"],
            coarse_apex_degree=order + 2,
            fine_apex_degree=14,
            fine_turn_panels=2,
            inherited_longitudes=nv,
            sector_orders=[24, 40],
            provenance=pr,
        ),
        source=__file__,
    )


def bound(folder, output, *, parent=False):
    """Compare the field perturbation to the full magnetic metric."""
    pr = {}

    def packet(stem, keys):
        return read_arrays(folder / (stem + "-20261125.npz"), pr, keys=keys)

    a, am = packet("closed-exchange-source-energy", ["delta_field_gram", "raw_columns"])
    stem = "closed-global-5x5" if parent else "closed-exchange"
    rate, rm = packet(stem + ("-nested-switch" if parent else "-switch"), ["rate"])
    p, pm = packet(stem + "-P", ["cross", "self_work", "controls"])
    t, tm = packet(stem + "-T", ["cross", "self_work", "controls"])
    G, gm = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram"],
    )
    assert (
        am["geometry_sha256"]
        == rm["geometry_sha256"]
        == pm["geometry_sha256"]
        == tm["geometry_sha256"]
        == gm["geometry_sha256"]
    )
    ix, H = resolved_current_energy(folder, pr)
    nc = len(p["controls"])
    B = (p["cross"] + t["cross"])[ix, nc:]
    K = (p["self_work"] + t["self_work"])[nc:, nc:]
    H = np.block([[H, B], [B.T, K]])
    nraw = len(p["cross"])
    ix = np.r_[ix, np.arange(nraw, nraw + len(K))]
    raw = a["raw_columns"]
    keep = raw < len(rate["rate"][-1])
    jj = np.searchsorted(ix, raw[keep])
    np.testing.assert_array_equal(ix[jj], raw[keep])
    drive = cholesky(G["physical_drive_gram"], lower=True)
    x = unit_drive_operator(rate["rate"][-1, ix], drive)
    if parent:
        fs = []
        for k in ("poloidal", "toroidal"):
            orig, om = packet(f"cap-trace-closed-{k}-L144-r80", ["flux"])
            extra, em = packet("closed-global-5x5-closed-L144", [k])
            assert om["geometry_sha256"] == em["geometry_sha256"] == am["geometry_sha256"]
            fs.append(np.column_stack((orig["flux"], extra[k][:, nc:])))
        F, paths = sum(fs), rm["closed_bundles"]
    else:
        obs, om = packet("closed-exchange-closed-check", ["observer_flux"])
        assert om["geometry_sha256"] == am["geometry_sha256"]
        F, paths = obs["observer_flux"], om["paths"]
    observer = rm["voltage_unit"] * F[:, ix]
    error = field_change_bounds(H, jj, a["delta_field_gram"][np.ix_(keep, keep)], x, observer)
    write_packet(
        output,
        dict(changed_source_indices=jj),
        dict(
            scope=__doc__,
            geometry_sha256=am["geometry_sha256"],
            paths=paths,
            number_of_changed_columns=int(keep.sum()),
            number_of_independent_currents=len(ix),
            bound_applies_to="Replacing the selected closed P source integrals, with physical observation fixed. Not all field truncation, FACs or continuum error.",
            **error,
            provenance=pr,
        ),
        source=__file__,
    )


def field_change_bounds(H, jj, D, x, observer):
    """Bound a re-solve from the positive energy of delta F.

    H=F.T F. Only columns jj of F change; D is their error Gram.
    x maps unit drives to rates; observer maps rates to volts.
    The electric forcing stays fixed. No inverse cutoffs.
    """
    diag = np.sqrt(H.diagonal())
    L = cholesky(H / np.outer(diag, diag), lower=True)
    # S is the dual Gram of the coordinate selectors. This computes
    # the largest ||delta F x||/||F x|| over *all* trial coefficients.
    pick = np.zeros((len(H), len(jj)))
    pick[jj, np.arange(len(jj))] = 1 / diag[jj]
    Z = solve_triangular(L, pick, lower=True)
    M = cholesky(Z.T @ Z, lower=True)
    eps = np.sqrt(
        eigh(M.T @ D @ M, eigvals_only=True, subset_by_index=(len(D) - 1, len(D) - 1))[0]
    )
    norm = svdvals(L.T @ (diag[:, None] * x))[0]
    delta = np.sqrt(
        eigh(
            x[jj].T @ D @ x[jj],
            eigvals_only=True,
            subset_by_index=(x.shape[1] - 1, x.shape[1] - 1),
        )[0]
    )
    # (1-eps)^2 H <= H_fine <= (1+eps)^2 H. Same RHS in both
    # systems: all modified currents have zero applied voltage.
    factor = (1 - eps) ** -2 - 1 if eps < 1 else None
    per_row = None
    if eps < 1:
        # H y = O.T is an observation's dual field. Expand its
        # first-order work on the changed physical trial, then bound
        # the remaining resolvent by 1/(1-eps)^2.
        Y = solve_triangular(L, observer.T / diag[:, None], lower=True)
        ny = np.linalg.norm(Y, axis=0)
        y = solve_triangular(L, Y, lower=True, trans="T") / diag[:, None]
        dy = np.sqrt(np.einsum("ir,ij,jr->r", y[jj], D, y[jj], optimize=True))
        first = dy * norm + (ny + dy) * delta
        remainder = (eps * ny + (1 + eps) * dy) * (eps * norm + (1 + eps) * delta) / (1 - eps) ** 2
        per_row = np.minimum(factor * ny * norm, first + remainder).tolist()
    return dict(
        worst_trial_relative_field_change=eps,
        maximum_solved_field_change_over_maximum_rate=delta / norm,
        upper_bound_relative_rate_change=factor,
        full_rate_operator_norm=norm,
        per_loop_resolved_voltage_change_bound_V=per_row,
    )


def refined_magnetic_gram(H, ix, change):
    """Update F.T F with self and mutual work of the changed fields."""
    raw = change["raw_columns"]
    jj = np.searchsorted(ix, raw)
    np.testing.assert_array_equal(ix[jj], raw)
    mutual = change["nominal_mutual_delta"][ix]
    refined = H.copy()
    refined[:, jj] += mutual
    refined[jj, :] += mutual.T
    refined[np.ix_(jj, jj)] += change["delta_field_gram"]
    return refined


def refine_solve(folder, output, *, compact_controls=False):
    """Re-solve with the signed field change and all mutual terms."""
    pr = {}

    def packet(stem, keys):
        return read_arrays(folder / (stem + "-20261125.npz"), pr, keys=keys)

    change, m = packet(
        "closed-exchange-refined-source-work",
        ["delta_field_gram", "nominal_mutual_delta", "raw_columns", "nominal_changed_gram"],
    )
    old, rm = packet("closed-exchange-switch", ["rate", "active_additions"])
    p, pm = packet("closed-exchange-P", ["cross", "self_work", "controls"])
    t, tm = packet("closed-exchange-T", ["cross", "self_work"])
    seed, sm = packet("cap-trace-switch-fine-refined-q64-i128-L72", ["work"])
    top, up = packet("closed-exchange-cap-check", ["observer_flux", "applied_V", "residual_V"])
    closed, cl = packet("closed-exchange-closed-check", ["observer_flux", "residual_V"])
    gram, gm = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram"],
    )
    assert all(a["geometry_sha256"] == m["geometry_sha256"] for a in (rm, pm, tm, sm, up, cl, gm))
    ix, H = resolved_current_energy(folder, pr)
    raw = change["raw_columns"]
    nc = len(p["controls"])
    B = (p["cross"] + t["cross"])[ix, nc:]
    K = (p["self_work"] + t["self_work"])[nc:, nc:]
    H = np.block([[H, B], [B.T, K]])
    nraw = len(p["cross"])
    # Verify the original P field on every changed pair, including
    # the 85 earlier sources, before updating a single matrix entry.
    orig = raw[raw < nraw]
    old_p = np.zeros((len(orig), len(orig)))
    for stem, prefix in poloidal_bands(72):
        bank, info = packet(stem, [prefix + "energy"])
        size = len(bank[prefix + "energy"]) - 83 * len(info["inherited_orders"])
        cols = field_columns(size, info["inherited_orders"], 128)[orig]
        old_p += bank[prefix + "energy"][np.ix_(cols, cols)]
    pair = p["cross"][orig, nc:]
    nominal = np.block([[old_p, pair], [pair.T, p["self_work"][nc:, nc:]]])
    np.testing.assert_allclose(nominal, change["nominal_changed_gram"], rtol=2e-8, atol=2e-12)
    rhs = np.vstack((-seed["work"][ix], np.zeros((len(K), seed["work"].shape[1]))))
    parent_size = len(ix)
    ix = np.r_[ix, np.arange(nraw, nraw + len(K))]
    refined = refined_magnetic_gram(H, ix, change)
    d = np.sqrt(refined.diagonal())
    unit = rm["voltage_unit"]
    L = cholesky(gram["physical_drive_gram"], lower=True)
    spaces = cl["spaces"]
    trials = [(name, k, False) for k, name in enumerate(spaces)]
    reference = closed["residual_V"][:, -1, -1]
    scope = refine_solve.__doc__
    if compact_controls:
        # Factorial comparison on one field and source rule. The two
        # retained cases must replay the archived refined solve.
        prior, ref = packet("closed-exchange-refined-source-switch", ["closed_V"])
        assert ref["spaces"] == spaces and ref["geometry_sha256"] == m["geometry_sha256"]
        reference = prior["closed_V"]
        trials = [
            (
                f"{name}, {'without' if remove else 'with'} quadrant returns",
                spaces.index(name),
                remove,
            )
            for name in ("tensor", "combined")
            for remove in (True, False)
        ]
        scope = "Independently retain or omit the 25 older quadrant and 64 newer sector returns on the source-refined switch."
    rates, cv, uv, eq, counts = [], [], [], [], []
    for _, k, remove_quadrant in trials:
        mask = old["active_additions"][k]
        take = np.r_[np.arange(parent_size), parent_size + np.flatnonzero(mask)]
        old_rate = old["rate"][k, ix[take]]
        assert (
            np.linalg.norm(H[np.ix_(take, take)] @ old_rate - rhs[take])
            / np.linalg.norm(rhs[take])
            < 1e-8
        )
        if remove_quadrant:
            # closed_shell_loads places the 25 quadrant returns after
            # 83 original + 5 compact + 15 meridional + 16 periodic.
            keep = (ix[take] < 119) | (ix[take] >= 144)
            assert np.count_nonzero(~keep) == 25
            take = take[keep]
        counts.append(len(take))
        A = refined[np.ix_(take, take)]
        scale = d[take]
        C = cholesky(A / np.outer(scale, scale), lower=True)
        x = cho_solve((C, True), rhs[take] / scale[:, None]) / scale[:, None]
        error = np.linalg.norm(A @ x - rhs[take]) / np.linalg.norm(rhs[take])
        if error > 1e-8:
            raise ArithmeticError("The unregularized refined-source solve failed its balance.")
        r = np.zeros_like(old["rate"][k])
        r[ix[take]] = x
        rates.append(r)
        cv.append(unit * (closed["observer_flux"] @ r))
        uv.append(top["applied_V"] + unit * (top["observer_flux"] @ r))
        eq.append(error)
    Z = unit_drive_operator(np.array(cv), L)
    shift = unit_drive_operator(np.array(cv) - reference[[k for _, k, _ in trials]], L)
    if compact_controls:
        np.testing.assert_allclose(shift[[1, 3]], 0, atol=1e-6)
    E = unit_drive_operator(top["applied_V"], L).reshape(5, 8, -1)
    R = unit_drive_operator(np.array(uv), L).reshape(len(rates), 5, 8, -1)
    write_packet(
        output,
        dict(rate=np.array(rates), closed_V=np.array(cv), upper_connected_V=np.array(uv)),
        dict(
            scope=scope,
            geometry_sha256=m["geometry_sha256"],
            spaces=[name for name, _, _ in trials],
            current_counts=counts,
            closed_paths=cl["paths"],
            upper_groups=up["groups"],
            linear_equation_relative=eq,
            maximum_resolve_change_per_loop_V=np.linalg.norm(shift, axis=-1).tolist(),
            per_loop_max_V=np.linalg.norm(Z, axis=-1).tolist(),
            held_four_max_rms_V=(np.linalg.svd(Z[:, 1:5], compute_uv=False)[..., 0] / 2).tolist(),
            upper_defect_over_applied=(
                np.linalg.svd(R, compute_uv=False)[..., 0]
                / np.linalg.svd(E, compute_uv=False)[:, 0]
            ).tolist(),
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "task",
        choices=(
            "assemble",
            "mutual",
            "bound",
            "parent-bound",
            "refine-solve",
            "compact-controls",
        ),
    )
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.task in ("refine-solve", "compact-controls"):
        refine_solve(args.folder, args.output, compact_controls=args.task == "compact-controls")
    elif args.task in ("assemble", "mutual"):
        assemble(args.folder, args.output, mutual=args.task == "mutual")
    else:
        bound(args.folder, args.output, parent=args.task == "parent-bound")
