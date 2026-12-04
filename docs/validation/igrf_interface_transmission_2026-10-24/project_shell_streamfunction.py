"""Compare two shell field reconstructions in the same harmonics.

On a sphere of radius r, the toroidal streamfunction satisfies
-ΔΩ ψ = r² j_r. Project the native joined-chart solution onto real
geographic harmonics and compare it with the independently transported
current moments. Neither currents nor Faraday measurements are fitted.
"""

import argparse
from pathlib import Path

import numpy as np
from apex_height_work import height_profiles, height_shell_load, nested_switch_load
from experiments.igrf.closed_tube_currents import spline_meridional_transport
from extend_longitude_potentials import write_packet
from grazing_current_trials import full_trial
from kompe import SHBasis
from localized_cap_currents import CapFootprints, cell_fourier_moments
from longitude_current_shell_work import physical_current_sources
from regular_cap_enrichment import parent_cap_sources
from scripts.tools.check_igrf_spectral_energy import source_pairings
from scripts.tools.observe_coupled_fields import read_arrays
from shell_current import shell_current_source
from surface_form import fourier_values, poisson_inverse


def native_field(output, solution, currents, facs, shells, reference, index, rule):
    """Solve for six physical rate fields and replay their work."""
    inputs = {}
    folder = solution.parent
    s, sm = read_arrays(solution, inputs, keys=["old_indices"])
    _, parent = read_arrays(folder / "bisected-apex-switch-20261125.npz", inputs, keys=[])
    k, km = read_arrays(currents, inputs)
    y, ym = read_arrays(facs, inputs, keys=["fine_currents", "apex_edges"])
    b, bm = read_arrays(shells, inputs, keys=["radii", "weights"])
    ref, rm = read_arrays(reference, inputs, keys=["work", "indices"])
    geo, native, tubes, gh = physical_current_sources(folder, inputs)
    assert all(m["geometry_sha256"] == gh for m in (sm, km, ym, bm, rm))
    assert sm["sha256"] == km["solution_sha256"] and parent["sha256"] == sm["baseline_sha256"]
    assert km["sources_sha256"] == ym["sha256"] and km["radial_sha256"] == bm["sha256"]
    assert rm["response_sha256"] == km["sha256"] and list(rule) == rm["rule"]
    np.testing.assert_array_equal(ref["indices"], [index])
    r, dr = b["radii"][index], b["weights"][index]
    coarse = np.asarray(parent["coarse_edges"])
    edges, _, _, density = height_profiles(coarse)
    np.testing.assert_array_equal(edges, sm["apex_edges"])
    old, fine = k["old_physical_currents"], y["fine_currents"] @ k["fine_coefficients"]
    source_order = (fine.shape[1] - 1) // 2
    idx = s["old_indices"]
    inherited = np.zeros((idx[-1] + 1, old.shape[1]))
    inherited[idx] = old[: len(idx)]
    full, _ = parent_cap_sources(folder, geo, native, inputs)
    cap, cfg = full_trial(folder, parent["order"])
    cap = CapFootprints(
        geo, cap.patches[: -len(cfg["held_out_paths"])], bands=cap.bands, transfers=cap.transfers
    )
    dv = 2 * np.pi / parent["longitude_count"]
    moments = cell_fourier_moments(dv * np.arange(parent["longitude_count"]), dv, rule[1], 0)
    source = shell_current_source(geo, full, r, rule)
    form, q = source.form, rule[-1]
    J = nested_switch_load(
        source,
        r,
        q,
        tubes,
        cap,
        coarse,
        edges,
        density,
        moments[:, :, 0],
        parent["column_cell"],
        idx,
        inherited,
        old,
        sm["old_count"],
        parent["order"],
        source_order,
    )
    taps = y["apex_edges"]
    J += height_shell_load(
        form,
        r,
        taps,
        lambda u: spline_meridional_transport(u, 0, taps, 0)[1],
        source_order,
        q,
        fine,
    )
    psi = poisson_inverse(form, rtol=1e-11)[0](J)
    work = dr * (J.reshape(-1, old.shape[1]).T @ psi.reshape(-1, old.shape[1]))
    scale = np.sqrt(np.diag(ref["work"]))
    np.testing.assert_allclose((work - ref["work"]) / np.outer(scale, scale), 0, atol=2e-9)
    write_packet(
        output,
        dict(psi=psi, work=work, radius=r, weight=dr, drives=k["drives"]),
        dict(
            scope=native_field.__doc__,
            index=index,
            rule=rule,
            geometry_sha256=gh,
            step_sha256=km["step_sha256"],
            provenance=inputs,
        ),
        source=__file__,
    )


def common_modes(output, field, geographic, longitudes, order):
    """Integrate ψ Y dΩ and compare fields before squaring."""
    inputs = {}
    f, fm = read_arrays(field, inputs)
    j, jm = read_arrays(geographic, inputs)
    assert (
        fm["geometry_sha256"] == jm["geometry_sha256"] and fm["step_sha256"] == jm["step_sha256"]
    )
    # Geographic sources can be integrated in blocks. Match by the
    # physical shell index, never by its position inside a packet.
    (row,) = np.flatnonzero(j["indices"] == fm["index"])
    np.testing.assert_array_equal(j["drives"], f["drives"])
    r, dr = f["radius"].item(), f["weight"].item()
    np.testing.assert_equal(j["radii"][row], r)
    np.testing.assert_equal(j["weights"][row], dr)
    L = int(max(j["degree"]))
    sh = SHBasis(L, L, legendre_method="scipy")
    ell = np.asarray(sh.n)
    np.testing.assert_array_equal(j["degree"], ell)
    np.testing.assert_array_equal(j["order"], sh.m)
    geo, native, _, gh = physical_current_sources(geographic.parent, inputs)
    assert gh == fm["geometry_sha256"]
    full, _ = parent_cap_sources(geographic.parent, geo, native, inputs)
    # Keep the solved chart knots. Only the sampling grid changes;
    # the physical longitude modes come from ψ, not a new field solve.
    psi = f["psi"]
    if longitudes < psi.shape[1]:
        raise ValueError("The sampling grid must distinguish every native Fourier mode.")
    form = shell_current_source(geo, full, r, (fm["rule"][0], 0, longitudes, order)).form
    rings = (form.B @ psi.reshape(form.nodes, -1)).reshape(len(form.q), *psi.shape[1:])
    values = fourier_values(rings, longitudes)
    n = form.normal.reshape(-1, 3)
    w = form.weights.ravel() / r**2
    area = np.sum(w)
    # Y10 + Y20 is a geographic field of known unit coefficients,
    # sampled and analysed identically to ψ, including gauge removal.
    z = n[:, 2]
    v = np.column_stack((values.reshape(len(w), -1), z + (3 * z**2 - 1) / 2))
    v -= (w @ v) / area
    norms = 4 * np.pi / (2 * ell + 1)
    coeff = source_pairings(n, sh, w[:, None] * v, method="ducc") / norms[:, None]
    control = coeff[:, -1] - ((sh.m == 0) & ((ell == 1) | (ell == 2)))
    lam = ell * (ell + 1)
    zero, free = j["jr"][row].transpose(1, 0, 2)
    geographic_psi = r**2 * np.column_stack((zero, free - zero)) / lam[:, None]
    # Prefer the signed cross work AND a positive error norm: fields
    # of equal energy need not be equal even within one angular band.
    modes = np.column_stack((coeff[:, :-1], geographic_psi - coeff[:, :-1]))
    H = np.zeros((L + 1, modes.shape[1], modes.shape[1]))
    for degree in range(1, L + 1):
        at = ell == degree
        H[degree] = dr * (lam[at][0] * norms[at][0]) * (modes[at].T @ modes[at])
    write_packet(
        output,
        dict(
            common_field_difference_work=H,
            native_work=f["work"],
            degree=ell,
            order=sh.m,
            native_psi=coeff[:, :-1],
            geographic_psi=geographic_psi,
            manufactured_error=control,
            area=area,
            drives=f["drives"],
        ),
        dict(
            scope=common_modes.__doc__,
            geometry_sha256=gh,
            index=fm["index"],
            step_sha256=fm["step_sha256"],
            field_sha256=fm["sha256"],
            geographic_sha256=jm["sha256"],
            observation_rule=[longitudes, order],
            work_columns="native projected streamfunctions; geographic minus native in the same modes",
            provenance=inputs,
        ),
        source=__file__,
    )


def substitute_shell_work(output, step, circuits, fields):
    """Re-solve after replacing just the measured shell contributions.

    The parent rates and their changes span the original free solution.
    First remove only the high-mode tail of the native field; then use
    the independently reconstructed field on the same retained modes.
    The magnetic load and the held-out circuit observer never change.
    """
    from green_switch_iteration import magnetic_span_step

    inputs = {}
    k, km = read_arrays(
        step, inputs, keys=["upper_work", "poloidal_work", "toroidal_work", "span_coefficients"]
    )
    f, fm = read_arrays(circuits, inputs, keys=["fixed_drive", "poloidal_V", "toroidal_V"])
    assert fm["step_sha256"] == km["sha256"]
    x0, x1 = k["span_coefficients"][[0, -1]]
    X = np.column_stack((x0, x1 - x0))
    H = X.T @ (k["poloidal_work"] + k["toroidal_work"]) @ X
    U = X.T @ k["upper_work"]
    V = (f["poloidal_V"] + f["toroidal_V"])[1:]  # Skip the repeated control.
    R = np.column_stack((V[:, 0], V[:, -1] - V[:, 0]))
    n = len(H)
    add = np.tile(np.eye(n), (2, 1))  # Projected native + geographic minus native.
    differences, indices, cutoffs = [], [], []
    for field in fields:
        a, am = read_arrays(field, inputs, keys=["common_field_difference_work", "native_work"])
        assert am["step_sha256"] == km["sha256"]
        indices.append(am["index"])
        bands = a["common_field_difference_work"]
        cutoffs.append(len(bands) - 1)
        common = bands.sum(0)
        projected = common[:n, :n]
        native = a["native_work"]
        differences.append([projected - (native + native.T) / 2, add.T @ common @ add - projected])
    if len(set(indices)) != len(indices) or len(set(cutoffs)) != 1:
        raise ValueError("Use distinct shells at one common harmonic cutoff.")
    changes = np.array(differences)
    rates = [magnetic_span_step(H, U)]
    cases = [*changes, changes.sum(0)]  # Each shell separately, then all together.
    for tail, within in cases:
        rates.extend((magnetic_span_step(H + tail, U), magnetic_span_step(H + tail + within, U)))
    volts = R @ np.stack(rates)
    write_packet(
        output,
        dict(
            indices=indices,
            work_change=changes,
            projected_work=H,
            upper_work=U,
            rates=rates,
            circuit_V=volts,
            fixed_drive=f["fixed_drive"],
            original_free_V=V[:, -1],
            native_replay_V=volts[0] - V[:, -1],
        ),
        dict(
            scope=substitute_shell_work.__doc__,
            step_sha256=km["sha256"],
            degree=cutoffs[0],
            order="native, then [native band, geographic band] for each shell and jointly",
            provenance=inputs,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    n = sub.add_parser("native")
    for arg in ("output", "solution", "currents", "facs", "shells", "reference"):
        n.add_argument(arg, type=Path)
    n.add_argument("--index", required=True, type=int)
    n.add_argument("--rule", required=True, type=int, nargs=4)
    o = sub.add_parser("compare")
    for arg in ("output", "field", "geographic"):
        o.add_argument(arg, type=Path)
    o.add_argument("--longitudes", type=int, required=True)
    o.add_argument("--order", type=int, required=True)
    s = sub.add_parser("substitute")
    for arg in ("output", "step", "circuits"):
        s.add_argument(arg, type=Path)
    s.add_argument("fields", type=Path, nargs="+")
    opts = vars(p.parse_args())
    action = opts.pop("action")
    if action == "native":
        native_field(**opts)
    elif action == "compare":
        common_modes(**opts)
    else:
        substitute_shell_work(**opts)
