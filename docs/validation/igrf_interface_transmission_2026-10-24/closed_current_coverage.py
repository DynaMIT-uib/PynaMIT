"""Measure the closed FAC coverage of the trial without a voltage fit.

The observable here is transported current density per du dv, not
magnetic energy, current density per square metre or a ribbon voltage.
Project the eight finite circuit currents on the entire present closed
FAC trace; do not constrain their upper or sheet fields. This gives an
optimistic source approximation test. Also measure balanced radial and
longitude enrichments from separable moments, without solving the ODE.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from closed_local_sources import labels_fourier
from experiments.igrf.closed_tube_currents import (
    local_return_factors,
    longitude_transport,
    meridional_transport,
)
from extend_longitude_potentials import write_packet
from kompe import MU0
from longitude_current_shell_work import physical_current_sources
from longitude_trajectory_fields import observed_history, step_response_columns
from numpy.polynomial.legendre import legvander
from scipy.linalg import qr, svd
from scipy.special import roots_legendre
from scripts.tools.check_igrf_boundary_field import current_flux_density
from scripts.tools.closed_ribbon_bundle import ClosedRibbonBundle
from scripts.tools.observe_coupled_fields import (
    INNER,
    OUTER,
    CurrentBasis,
    load_tube_geometry,
    read_arrays,
)


def panels(edges, order):
    """Return Gauss nodes and weights on physically split intervals."""
    x, w = roots_legendre(order)
    return (
        (edges[:-1, None] + np.diff(edges)[:, None] * (1 + x) / 2).ravel(),
        (np.diff(edges)[:, None] * w / 2).ravel(),
    )


def marginal_coverage(folder, history, weights, output):
    """Test the apex-integrated FAC without using any ribbon voltage."""
    pr = {}
    geo, c, bank, gh = physical_current_sources(folder, pr)
    s, meta = observed_history(folder, history, pr)
    _, wm = read_arrays(weights, pr, keys=[])
    assert wm["geometry_sha256"] == meta["geometry_sha256"] == gh
    parent, pm = observed_history(
        folder, folder / f"local-8x32-coupled-{meta['tag']}-{meta['source']}-20261119.npz", pr
    )
    assert pm["sha256"] == meta["parent"]
    targets = [ClosedRibbonBundle(**b) for b in wm["bundles"]]
    bs = bank[:5] + targets
    p, m = c["closed"]
    width = 2 * m + 1
    regular = c["regular"][: (p + 1) * width].reshape(p + 1, width, -1)
    ve = np.unique(
        np.r_[
            np.linspace(0, 2 * np.pi, 129),
            [
                (b.longitude + side * b.span / 2 + edge * b.dv) % (2 * np.pi)
                for b in bs
                for side in (-1, 1)
                for edge in (-1, 1)
            ],
        ]
    )
    save, rows = {}, []
    for radial, angular in ((10, 8), (18, 12)):
        v, wv = panels(ve, angular)
        phase = labels_fourier(v, m)
        a, wa = panels(np.linspace(0, np.pi / 2, 17), radial)
        alpha = (legvander(2 * np.sin(a) ** 2 - 1, p) @ regular.reshape(p + 1, -1)).reshape(
            len(a), width, -1
        )
        alpha[:, : len(c["logarithmic"])] += (
            2 * np.log(np.cos(a))[:, None, None] * c["logarithmic"]
        )
        native = np.zeros((len(v), 83))
        flux_chart = geo["closed"]["boundaries"][INNER]
        for angle, factor, coeff in zip(a, wa, alpha, strict=True):
            measure = current_flux_density(
                flux_chart, angle, v, radial_degree=0, longitude_degree=0, cap_profile="grazing"
            )
            native += factor * measure * (phase @ coeff)
        end = np.zeros((len(v), len(bs)))
        for j, b in enumerate(bs):
            delta = (v - b.longitude + np.pi) % (2 * np.pi) - np.pi
            z = (delta[:, None] + np.array([0.5, -0.5]) * b.span) / b.dv
            edge = 35 / 32 * np.maximum(1 - z * z, 0) ** 3 / b.dv
            end[:, j] = edge[:, 0] - edge[:, 1]
        np.testing.assert_allclose(wv @ end, 0, atol=5e-13)
        old_mer = np.zeros((len(v), 15))
        # Each complete cardinal cubic integrates to one apex spacing.
        dv = local_return_factors(INNER, v, 8, 32)[2]
        local = (OUTER - INNER) / 8 * np.tile(dv, (1, 5))
        field = np.column_stack((native, end[:, :5], old_mer, phase[:, 1:17], local))
        # New meridional returns contribute D_p(OUTER)-D_p(INNER)
        # identically zero, not a small number set to zero after a fit.
        assert field.shape[1] == len(s["old_current_ids"])
        ids = s["old_current_ids"]
        kept = np.isin(ids, s["both_retained"])
        X, V, _, _ = step_response_columns(s, meta)
        X0, V0, _, _ = step_response_columns(parent, pm)
        amp = meta["units"]["magnetic_scale_T"] * meta["units"]["reference_radius_m"] / MU0
        f, f0 = amp * field @ X[ids], amp * field @ X0[ids]
        j, j0 = amp * field @ V[ids], amp * field @ V0[ids]
        target = np.sqrt(wv)[:, None] * end[:, 5:]
        norm = np.linalg.norm(target, axis=0)
        raw = field[:, kept] / np.sqrt(s["mass"][ids[kept], ids[kept]])
        fit = []
        for order in (0, 16, 32, 64, 96):
            # Enlarge only the missing periodic sector. This optimistic
            # source projection does not measure energy or voltage.
            extra = labels_fourier(v, order)[:, 17:] if order else raw[:, :0]
            A = np.sqrt(wv)[:, None] * np.column_stack((raw, extra))
            Q, singular, _ = svd(A, full_matrices=False)
            for rcond in (1e-8, 1e-10, 1e-12):
                q = Q[:, singular > rcond * singular[0]]
                error = np.linalg.norm(target - q @ (q.T @ target), axis=0) / norm
                fit.append(
                    dict(
                        extra_longitude_order=order,
                        rcond=rcond,
                        rank=q.shape[1],
                        relative_unrepresented=error.tolist(),
                    )
                )
        label = f"q{angular}_"
        save.update(
            {
                label + "longitude": v,
                label + "weight": wv,
                label + "target_per_radian": end[:, 5:],
                label + "current_A_per_rad": f,
                label + "rate_A_per_rad_s": j,
                label + "old_current_A_per_rad": f0,
                label + "old_rate_A_per_rad_s": j0,
            }
        )
        rows.append(
            dict(
                radial=radial,
                angular=angular,
                fits=fit,
                rms_rate_A_per_rad_s=np.sqrt(wv @ (j * j) / (2 * np.pi)).tolist(),
                rms_rate_change_A_per_rad_s=np.sqrt(wv @ ((j - j0) ** 2) / (2 * np.pi)).tolist(),
            )
        )
    write_packet(
        output,
        save,
        dict(
            scope="Apex-integrated closed volume FAC per longitude on leg zero. "
            "Separating sheets remain in the evolution but are not interior volume FAC. "
            "Source-space L2 projection is not a voltage error bound or a new evolution.",
            geometry_sha256=gh,
            trajectory=meta["sha256"],
            original=pm["sha256"],
            bundles=wm["bundles"],
            rows=rows,
            provenance=pr,
        ),
        source=__file__,
    )


def measure(folder, output):
    """Compare FAC projections on two independent quadrature rules."""
    pr = {}

    def doc(name):
        p = folder / (name + ".json")
        raw = p.read_bytes()
        pr[str(p)] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    cfg = doc("coupled-regular-cap-n083-L096-20261118")
    geo = Path(cfg["geometry"])
    with geo.open("rb") as stream:
        pr[str(geo)] = hashlib.file_digest(stream, "sha256").hexdigest()
    assert cfg["geometry_sha256"] == pr[str(geo)]
    geom = load_tube_geometry(geo)
    cb = CurrentBasis(geom, **cfg["current_basis"])

    def rd(name, keys, day):
        return read_arrays(folder / (name + f"-202611{day}.npz"), pr, keys=keys)

    sp, sm = rd(
        "coupled-balanced-current-potential-response-space", ["basis", "broad_current"], 18
    )
    cp, cm = rd("coupled-broad-upper-connected-current-trial-and-parent-equations", ["P"], 18)
    assert (sm["sha256"], cm["sha256"]) == (cfg["coupled_space_sha256"], cfg["cap_trial_sha256"])
    ns = len(cp["P"])
    A = np.column_stack((sp["basis"][:ns, :37], sp["broad_current"], np.zeros((ns, 2)), cp["P"]))
    raw = cb.coordinates()
    P, M = cb.closed
    phases = 2 * M + 1
    C = (raw["regular"] @ A)[: (P + 1) * phases].reshape(P + 1, phases, 83)
    logs = raw["logarithmic"] @ A
    hist, hm = rd(
        "equilibrated-longitude-current-step-P192-k64-m80",
        ["current_ids", "both_retained", "mass"],
        19,
    )
    hist_ids = hist["current_ids"]
    kept = np.isin(hist_ids, hist["both_retained"])
    scale = np.sqrt(hist["mass"][hist_ids, hist_ids])
    note = doc("closed-circuit-physical-trial-sources-L192-k192-q32-20261119")
    assert note["geometry_sha256"] == hm["geometry_sha256"] == cfg["geometry_sha256"]
    indices = [0, 1, 2, 3, 4, 5, 6, 9]
    bs = [ClosedRibbonBundle(**note["bundles"][i]) for i in indices]
    # These split only the quadrature, never the trial functions.
    ae = np.unique(
        np.r_[
            INNER,
            OUTER,
            np.linspace(INNER, OUTER, 9),
            [b.apex - b.du for b in bs],
            [b.apex + b.du for b in bs],
        ]
    )
    angles = np.arcsin(np.sqrt((ae - INNER) / (OUTER - INNER)))
    ve = np.unique(
        np.r_[
            np.linspace(0, 2 * np.pi, 65),
            [
                (b.longitude + sgn * b.span / 2 + j * b.dv) % (2 * np.pi)
                for b in bs
                for sgn in (-1, 1)
                for j in (-1, 1)
            ],
        ]
    )
    rows = []
    for qu, qv in [(10, 12), (16, 16)]:
        a, wa = panels(angles, qu)
        u = INNER + (OUTER - INNER) * np.sin(a) ** 2
        du = (OUTER - INNER) * np.sin(2 * a)
        wu = wa * du
        v, wv = panels(ve, qv)
        V = labels_fourier(v, M)
        rho = np.column_stack(
            [35 / 32 * np.maximum(1 - ((u - b.apex) / b.du) ** 2, 0) ** 3 / b.du for b in bs]
        )
        end = np.empty((len(v), len(bs)))
        for i, b in enumerate(bs):
            v0, v1 = b.longitude + np.array([-0.5, 0.5]) * b.span
            z = (v[:, None] - np.array([v0, v1]) + np.pi) % (2 * np.pi) - np.pi
            ends = 35 / 32 * np.maximum(1 - (z / b.dv) ** 2, 0) ** 3 / b.dv
            end[:, i] = ends[:, 0] - ends[:, 1]
            # The endpoints and arc come from the same conserved I^v.
            vv, ww, _ = b.longitude_rule(48)[1]
            np.testing.assert_allclose(
                wv @ (end[:, i, None] * V[:, :21]), ww @ labels_fourier(vv, 10), atol=4e-12
            )
        target = rho[:, None, :] * end[None, :, :]
        L = legvander(2 * np.sin(a) ** 2 - 1, P)
        alpha = (L @ C.reshape(P + 1, -1)).reshape(len(a), phases, -1)
        alpha[:, : len(logs)] += 2 * np.log(np.cos(a))[:, None, None] * logs[None]
        basis = np.empty((len(u), len(v), kept.sum()))
        for i, (ui, ai) in enumerate(zip(u, a, strict=True)):
            flux = (
                current_flux_density(
                    geom["closed"]["boundaries"][INNER],
                    ai,
                    v,
                    radial_degree=0,
                    longitude_degree=0,
                    cap_profile="grazing",
                )[:, 0]
                / du[i]
            )
            parent = (V @ alpha[i]) * flux[:, None]
            mer = meridional_transport(ui, v, 2, 2)[1]
            lon = longitude_transport(ui, v, 8)[1]
            basis[i] = np.column_stack((parent, target[i, :, :5], mer, lon))[:, kept] / scale[kept]
        weight = np.sqrt(wu[:, None] * wv[None, :])
        exact = (weight[:, :, None] * target).reshape(-1, 8)
        measured = exact.T @ exact
        theory = (rho.T @ (wu[:, None] * rho)) * (end.T @ (wv[:, None] * end))
        np.testing.assert_allclose(measured, theory, rtol=1e-12, atol=5e-12)
        cols = basis.reshape(-1, kept.sum())
        cols *= weight.reshape(-1, 1)
        ranks = []
        for ix in (np.ones(sum(kept), bool), ~np.isin(hist_ids[kept], np.arange(83, 88))):
            q, r, piv = qr(cols[:, ix], mode="economic", pivoting=True)
            left, sv, _ = svd(r, full_matrices=False)
            cut = sv[0] * max(q.shape) * np.finfo(float).eps
            siz = int(sum(sv > cut))
            proj = q @ (left[:, :siz] @ (left[:, :siz].T @ (q.T @ exact)))
            rel = np.linalg.norm(exact - proj, axis=0) / np.linalg.norm(exact, axis=0)
            ranks.append(
                dict(
                    rank=siz,
                    number_of_columns=int(sum(ix)),
                    relative_unrepresented_L2=rel.tolist(),
                )
            )
            del q
        # Decompose the target FAC into radial and periodic factors.
        # For each nonzero m the radial trial spans w(u) and dI_p/du.
        # A zero phase has no FAC for these periodic test circuits.
        rad = meridional_transport(u, 0, 32, 0)[1]
        w = longitude_transport(u, 0, 1)[1][:, 0]
        ru = qr(np.sqrt(wu[:, None]) * np.column_stack((w, rad)), mode="economic")[0]
        rv = qr(np.sqrt(wv[:, None]) * labels_fourier(v, 120), mode="economic")[0]
        ru = ru.T @ (np.sqrt(wu[:, None]) * rho)
        rv = rv.T @ (np.sqrt(wv[:, None]) * end)
        combos = []
        for p, m in [
            (2, 2),
            (2, 8),
            (2, 32),
            (8, 8),
            (8, 32),
            (12, 48),
            (16, 64),
            (24, 80),
            (32, 96),
            (32, 120),
        ]:
            # Each nonzero Fourier mode has its own radial coefficients.
            fitted = (ru[: p + 2].T @ ru[: p + 2]) * (rv[1 : 2 * m + 1].T @ rv[1 : 2 * m + 1])
            left = measured - fitted
            cross = left[:5, 5:]
            after = np.diag(left)[5:] - np.sum(
                cross * np.linalg.solve(left[:5, :5], cross), axis=0
            )
            combos.append(
                dict(
                    radial_degree=p,
                    longitude_order=m,
                    trial_only_relative=np.sqrt(np.diag(left) / np.diag(measured)).tolist(),
                    with_five_local_patterns_relative=np.sqrt(
                        after / np.diag(measured)[5:]
                    ).tolist(),
                    longitude_only_relative=np.sqrt(
                        1
                        - np.sum(rv[1 : 2 * m + 1] ** 2, axis=0)
                        / np.sum(wv[:, None] * end**2, axis=0)
                    ).tolist(),
                    radial_only_relative=np.sqrt(
                        1 - np.sum(ru[: p + 2] ** 2, axis=0) / np.sum(wu[:, None] * rho**2, axis=0)
                    ).tolist(),
                )
            )
        rows.append(
            dict(
                orders=[qu, qv],
                nodes=[len(u), len(v)],
                physical_current_basis=ranks,
                separable_current_trials=combos,
            )
        )
    with output.open("x") as f:
        json.dump(
            dict(
                scope=__doc__,
                columns=indices,
                geometry_sha256=cfg["geometry_sha256"],
                trajectory_sha256=hm["sha256"],
                rows=rows,
                provenance=pr,
                executed_source=Path(__file__).read_text(),
                full_model_accepted=False,
            ),
            f,
            allow_nan=False,
            indent=2,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--marginal", nargs=2, type=Path, metavar=("HISTORY", "CIRCUITS"))
    a = p.parse_args()
    if a.marginal:
        marginal_coverage(a.folder, *a.marginal, a.output)
    else:
        measure(a.folder, a.output)
