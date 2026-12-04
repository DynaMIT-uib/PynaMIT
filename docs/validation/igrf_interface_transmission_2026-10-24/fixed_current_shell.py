"""Test the shell magnetic space on the currents of one coupled solve.

Hold the prescribed drive, transported FACs, sheets, geometry and
quadrature fixed. Refine only the meridional space of the toroidal
streamfunction. Compare all magnetic self/mutual work and the field
circulation around independently integrated finite current patches.
This is a shell test, not a time integration or a new gap model.
"""

import argparse
from pathlib import Path

import numpy as np
from apex_height_work import height_profiles, height_shell_load, nested_switch_load
from closed_shell_energy_bounds import shell_gram
from experiments.igrf.closed_tube_currents import spline_meridional_transport
from extend_longitude_potentials import write_packet
from grazing_current_contours import contour_load
from grazing_current_trials import full_trial
from localized_cap_currents import CapFootprints, cell_fourier_moments
from longitude_current_shell_work import physical_current_sources
from regular_cap_enrichment import parent_cap_sources
from scipy.interpolate import BSpline
from scipy.sparse import csr_array
from scripts.tools.observe_coupled_fields import OUTER, read_arrays
from scripts.tools.observe_interior_current_loops import shell_contour
from shell_current import shell_current_source, shell_scalar_bases
from surface_form import SurfaceForm, poisson_inverse
from surface_resolvent import prolong


def nested_shell_field(form, bases, load):
    """Restrict the physical load and solve with the same metric."""
    coarse = SurfaceForm(
        form.patch,
        form.q,
        form.dual,
        form.normal,
        form.weights,
        charts=form.charts,
        intervals=len(bases[0].c) - form.degree,
        m=(form.width - 1) // 2,
        degree=form.degree,
        bases=bases,
    )
    P = csr_array(prolong(np.eye(coarse.nodes), coarse.bases, form.bases))
    J0 = (P.T @ load.reshape(form.nodes, -1)).reshape(*coarse.shape, -1)
    psi0 = poisson_inverse(coarse, rtol=1e-11)[0](J0)
    return (P @ psi0.reshape(coarse.nodes, -1)).reshape(load.shape)


def compare(
    folder,
    output,
    solution,
    directions,
    budget,
    radius,
    panels,
    order,
    nv,
    quad,
    local_knots=False,
    frozen_knots=None,
    drive=None,
):
    """Compare nested shell fields without changing the solved rates."""
    pr = {}
    s, sm = read_arrays(solution, pr, keys=["old_indices"])
    _, pm = read_arrays(folder / "bisected-apex-switch-20261125.npz", pr, keys=[])
    y, ym = read_arrays(directions, pr, keys=["fine_currents", "apex_edges", "drives"])
    b, bm = read_arrays(
        budget,
        pr,
        keys=[
            "fixed_drive",
            "drives",
            "old_rates_by_load",
            "fine_rates",
            "source_family",
            "enclosed_by_load",
            "old_defect_by_family_and_load",
            "fine_defect",
        ],
    )
    geo, native, tubes, gh = physical_current_sources(folder, pr)
    assert gh == sm["geometry_sha256"] == ym["geometry_sha256"] == bm["geometry_sha256"]
    assert (
        pm["sha256"] == sm["baseline_sha256"]
        and sm["sha256"] == bm["solution_sha256"] == ym["solution_sha256"]
    )
    assert ym["sha256"] == bm["directions_sha256"]
    np.testing.assert_array_equal(b["drives"], y["drives"])
    ids = [i for i, p in enumerate(bm["paths"]) if p["radius"] == radius and p["apex"][1] <= OUTER]
    if not ids:
        raise ValueError("No wholly closed archived Ampère patches at that radius.")

    # Actual old rates from the drive and from the finer FAC load.
    # The extra probe is the physical current of the local patch family
    # alone. No magnetic contour or electric voltage defines its field.
    fixed = b["fixed_drive"] if drive is None else np.eye(len(b["fixed_drive"]))[drive]
    driven, induced = b["old_rates_by_load"] @ fixed
    local = np.where(b["source_family"] == 2, driven + induced, 0.0)
    physical = np.column_stack((driven, induced, local))
    idx = s["old_indices"]
    inherited = np.zeros((idx[-1] + 1, physical.shape[1]))
    inherited[idx] = physical[: len(idx)]
    low, count = pm["order"], pm["longitude_count"]
    coarse_edges = np.array(pm["coarse_edges"])
    old_edges, _, _, density = height_profiles(coarse_edges)
    np.testing.assert_array_equal(old_edges, sm["apex_edges"])
    fine_edges, A = y["apex_edges"], y["fine_currents"]
    source_order = (A.shape[1] - 1) // 2
    if order < source_order:
        raise ValueError("The shell must admit the prescribed source Fourier band.")
    dv = 2 * np.pi / count
    angle = cell_fourier_moments(dv * np.arange(count), dv, order, 0)[:, :, 0]
    full, _ = parent_cap_sources(folder, geo, native, pr)
    cap, cfg = full_trial(folder, low)
    cap = CapFootprints(
        geo, cap.patches[: -len(cfg["held_out_paths"])], bands=cap.bands, transfers=cap.transfers
    )
    source = shell_current_source(geo, full, radius, (panels[1], order, nv, quad))
    form = source.form
    old = nested_switch_load(
        source,
        radius,
        quad,
        tubes,
        cap,
        coarse_edges,
        old_edges,
        density,
        angle,
        pm["column_cell"],
        idx,
        inherited,
        physical,
        sm["old_count"],
        low,
        source_order,
    )
    fine = height_shell_load(
        form,
        radius,
        fine_edges,
        lambda u: spline_meridional_transport(u, 0, fine_edges, 0)[1],
        source_order,
        quad,
        A @ (b["fine_rates"] @ fixed)[:, None],
    )
    J = np.concatenate((old[:, :, :2], fine, old[:, :, 2:]), axis=-1)
    print("Same four traced current loads on the shell", radius, flush=True)

    # Exact knot insertion: J0 = P.T J, and both weak forms use the
    # same physical metric at the same points. No interpolation of J.
    closed, cap = shell_scalar_bases(panels[0], form.degree, radius)
    bases = [cap if kind == "cap" else closed for kind, _ in form.charts]
    base = nested_shell_field(form, bases, J)
    psi = poisson_inverse(form, rtol=1e-11)[0](J)
    delta = psi - base
    gram0 = J.reshape(-1, 4).T @ base.reshape(-1, 4)
    gram1 = J.reshape(-1, 4).T @ psi.reshape(-1, 4)
    gradient = form.gradient(delta)
    delta_gram = shell_gram(form.weights, gradient)
    # Add just the extra field generated by local patch currents.
    # Project in magnetic energy, not by fitting the measured loops.
    alpha = delta_gram[3, :3] / delta_gram[3, 3]
    labels = ["coarse", "coarse plus local-current field", "fine"]
    selected, refined, refinement_data = [], [], {}
    if local_knots:
        if panels[1] != 2 * panels[0]:
            raise ValueError("Local knot selection needs a once-bisected comparison space.")
        # Rank coarse intervals by the missing magnetic energy of the
        # total field, including mutual terms. No contour data enter.
        total = gradient[..., :3].sum(axis=-1)
        rings = np.einsum("qv,qvc,qvc->q", form.weights, total, total)
        energy = np.zeros(panels[0])
        for i, basis in enumerate(bases):
            ix = form.patch == i
            cells = np.searchsorted(np.unique(basis.t)[1:-1], form.q[ix])
            energy += np.bincount(cells, weights=rings[ix], minlength=panels[0])
        # The weak Ampère residual on interior closed-chart splines
        # is a smoothed current, not a pointwise current density.
        # Its longitude moments come directly from J and the coarse
        # field; neither the fine solution nor held-out loops enter.
        coarse_total = base[..., :3].sum(axis=-1, keepdims=True)
        residual = (
            J[..., :3].sum(axis=-1) - form.gradient_work(form.gradient(coarse_total))[..., 0]
        )
        moment = np.zeros(panels[0])
        for i, (chart, _) in enumerate(form.charts):
            if chart != "closed":
                continue
            fb = form.bases[i]
            j = np.arange(1, len(fb.c) - 1)  # exclude shared interface nodes
            centre = np.mean(fb.t[j[:, None] + np.arange(1, fb.k + 1)], axis=1)
            nodes = i * (len(fb.c) - 1) + (len(fb.c) - 1 - j if i < len(form.charts) // 2 else j)
            R = residual[nodes]
            longitude_power = R[:, 0] ** 2 + 2 * np.sum(R[:, 1:] ** 2, axis=1)
            cells = np.searchsorted(np.unique(bases[i].t)[1:-1], centre)
            moment += np.bincount(cells, weights=longitude_power, minlength=panels[0])
        for criterion, count in [
            (name, size)
            for name in ("energy", "current")
            for size in (panels[0] // 4, panels[0] // 2)
        ]:
            ranked = np.argsort(-(energy if criterion == "energy" else moment), kind="stable")
            chosen = ranked[:count]
            selected.append(np.sort(chosen).tolist())
            labels.append(f"coarse plus {count} {criterion}-selected meridional knots")
        refinement_data = dict(
            increment_energy_by_panel=energy, closed_current_moment_by_panel=moment
        )
    elif frozen_knots:
        _, pilot = read_arrays(frozen_knots, pr, keys=[])
        if (pilot["geometry_sha256"], pilot["radius"], pilot["panels"]) != (
            gh,
            radius,
            list(panels),
        ):
            raise ValueError(
                "Frozen meridional knots must belong to the same sphere and parent space."
            )
        selected = pilot["locally_bisected_intervals"]
        labels.extend(pilot["field_models"][3:])
    del gradient
    for chosen in selected:
        nested = []
        for old_basis, fine_basis in zip(bases, form.bases, strict=True):
            mid = np.unique(fine_basis.t)[1:-1:2]
            knots = np.sort(np.r_[old_basis.t, mid[chosen]])
            n = len(knots) - form.degree - 1
            nested.append(BSpline(knots, np.eye(n), form.degree))
        refined.append(nested_shell_field(form, nested, J[..., :3]))
    if refined:
        refinement_data["local_knot_work"] = np.stack(
            [J[..., :3].reshape(-1, 3).T @ field.reshape(-1, 3) for field in refined]
        )
    print("Computed nested magnetic fields; measuring finite patches", flush=True)
    knots = np.unique(form.bases[form.charts.index(("closed", 0))].t)
    lines = []
    for i in ids:
        p = bm["paths"][i]
        _, _, uv, w = shell_contour(
            geo, radius, p["leg"], p["apex"], p["longitude"], knots, p["edge_order"]
        )
        row = contour_load(form, radius, uv, w).ravel()
        coarse_line = row @ base.reshape(-1, 4)
        correction = row @ delta.reshape(-1, 4)
        lines.append(
            [
                coarse_line[:3],
                coarse_line[:3] + correction[3] * alpha,
                coarse_line[:3] + correction[:3],
                *(row @ field.reshape(-1, 3) for field in refined),
            ]
        )
    enclosed = (b["enclosed_by_load"][:, ids] @ fixed).T
    archived = (
        np.concatenate(
            (b["old_defect_by_family_and_load"].sum(axis=0), b["fine_defect"][None]), axis=0
        )
        @ fixed
    )
    write_packet(
        output,
        dict(
            indices=ids,
            fixed_drive=fixed,
            enclosed=enclosed,
            circulation=np.array(lines),
            archived_defect=archived[:, :, ids],
            coarse_work=gram0,
            fine_work=gram1,
            gradient_increment_work=delta_gram,
            local_field_coefficients=alpha,
            **refinement_data,
        ),
        dict(
            scope=__doc__,
            geometry_sha256=gh,
            step_sha256=bm["step_sha256"],
            radius=radius,
            paths=[bm["paths"][i] for i in ids],
            field_models=labels,
            locally_bisected_intervals=selected,
            frozen_from_sha256=pilot["sha256"] if frozen_knots else None,
            current_loads=[
                "old currents: upper drive",
                "old currents: finer FAC response",
                "finer FACs",
                "local patch family, both old loads",
            ],
            panels=panels,
            order=order,
            nv=nv,
            quadrature=quad,
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "output", "solution", "directions", "budget"):
        p.add_argument(name, type=Path)
    p.add_argument("--radius", type=float, required=True)
    p.add_argument("--panels", type=int, nargs=2, default=(48, 96))
    p.add_argument("--order", type=int, default=80)
    p.add_argument("--nv", type=int, default=288)
    p.add_argument("--quadrature", type=int, default=10)
    knots = p.add_mutually_exclusive_group()
    knots.add_argument(
        "--local-knots",
        action="store_true",
        help="Also test knots chosen by missing energy or by the weak Ampère residual.",
    )
    knots.add_argument(
        "--frozen-knots", type=Path, help="Use every knot set unchanged from a pilot packet."
    )
    p.add_argument(
        "--drive",
        type=int,
        choices=(0, 1, 2),
        help="Test an individual upper drive instead of their preselected combination.",
    )
    a = p.parse_args()
    compare(
        a.folder,
        a.output,
        a.solution,
        a.directions,
        a.budget,
        a.radius,
        a.panels,
        a.order,
        a.nv,
        a.quadrature,
        a.local_knots,
        a.frozen_knots,
        a.drive,
    )
