"""One zero-normal poloidal field for all physical gap currents.

For each spherical harmonic set s=r² Br/[l(l+1)], B_CF=s'/r.
Ampere gives -s'' + l(l+1)s/r² = -r j_DF with s=0 at both ends.
The positive Dirichlet form gives the field, its energy, every mutual
term and the vector potential A_t=-(s/r) n x grad_Omega Y. No separate
fit, singular-value threshold or legacy energy block is used.
"""

import argparse
from pathlib import Path

import numpy as np
from experiments.igrf.current_harmonics import shell_current_operator
from extend_longitude_potentials import write_packet
from kompe import SHBasis
from longitude_current_shell_work import physical_current_sources
from regular_cap_enrichment import parent_cap_sources
from regular_cap_weak_faraday import closed_rate_moments
from scipy.interpolate import BSpline
from scipy.linalg import cholesky, solve_triangular
from scipy.special import roots_legendre
from scripts.tools.closed_circuit_work import sampled_perimeter_moments
from scripts.tools.observe_coupled_faraday import observation_knots, ribbon_paths
from scripts.tools.observe_coupled_fields import INNER, OUTER, read_arrays


def radial_trial(panels, edges, order):
    """Clamped cubic splines in r; integrate singular sources in t."""
    knots = np.sort(OUTER - (OUTER - INNER) * np.linspace(0, 1, panels + 1) ** 2)
    knots[[0, -1]] = INNER, OUTER
    k = np.r_[[INNER] * 3, knots, [OUTER] * 3]
    # Dropping the two endpoint splines enforces s(inner)=s(outer)=0.
    b = BSpline(k, np.eye(len(k) - 4)[:, 1:-1], 3)
    t = np.sqrt(OUTER - np.unique(np.r_[knots, edges]))[::-1]
    x, w = roots_legendre(order)
    u = ((t[1:] + t[:-1])[:, None] + np.diff(t)[:, None] * x) / 2
    dr = (np.diff(t)[:, None] * w * u).ravel()
    return b, OUTER - u.ravel() ** 2, dr


def field_work(stiffness, loads):
    """Coefficients and energy factor of the same radial field."""
    L = cholesky(stiffness, lower=True)
    W = solve_triangular(L, loads, lower=True)
    return solve_triangular(L.T, W), W


def radial_prolongation(coarse, fine):
    """Embed a zero-endpoint radial spline exactly by knot insertion."""
    b = coarse
    for knot in np.setdiff1d(fine.t, coarse.t):
        b = b.insert_knot(knot)
    if not np.array_equal(b.t, fine.t):
        raise ValueError("The refined radial spline must contain the coarse knots.")
    # The two dropped endpoint coefficients are zero in both spaces.
    return b.c[1:-1]


def additional_radial_fields(stiffness, prolongation):
    """Energy-orthonormal radial fields missing from the coarse trial.

    K = L L.T.  The coarse coefficients span columns of L.T J in
    Euclidean energy coordinates.  The remaining QR columns give
    the complete fine-minus-coarse inverse, Phi Phi.T, for any load.
    No small energies are subtracted and no currents are selected.
    """
    L = cholesky(stiffness, lower=True)
    Q, _ = np.linalg.qr(L.T @ prolongation, mode="complete")
    return solve_triangular(L.T, Q[:, prolongation.shape[1] :])


def global_source_df(geo, h, radius, currents, order, longitudes):
    """Expand horizontal DF current on one sphere, including sheets."""
    op, _ = shell_current_operator(
        geo, h, radius, currents, order=order, longitudes=longitudes, method="ducc"
    )
    eye = np.eye(currents["regular"].shape[1])
    return np.column_stack([op(eye[:, j : j + 16])[2] for j in range(0, len(eye), 16)])


def physical_source_df(geo, h, radius, main, smooth, closed, footprints, rule):
    """Keep physical FACs and sheets in their common column order."""
    angular, longitudes, closed_order = rule
    _, dj = closed_rate_moments(
        geo, h, radius, np.eye(90), closed, closed_order, longitudes, angular
    )
    fields = [main, dj / np.sqrt(OUTER - radius), smooth]
    if footprints is not None:
        fields.append(footprints.shell_harmonics(h, radius, radial=False)[1])
    return np.column_stack(fields)


def assemble(
    folder,
    output,
    degree,
    panels,
    panel_order,
    angular,
    longitudes,
    *,
    footprints=None,
    footprint_settings=None,
    inherited_orders=(),
    first_degree=1,
    intermediate_degree=None,
):
    """Assemble all currents, including the separating sheets."""
    pr = {}
    geo, native, bundles, gh = physical_current_sources(folder, pr)

    def packet(stem, keys):
        a, m = read_arrays(folder / (stem + ".npz"), pr, keys=keys)
        assert m["geometry_sha256"] == gh
        return a, m

    full, fm = parent_cap_sources(folder, geo, native, pr)
    assert fm["geometry_sha256"] == gh
    _, pm = packet("regular-open-cap-common-switch-k64-m80-fine-20261125", [])
    _, hm = packet("coupled-regular-cap-n083-L096-20261118", [])
    finite, rm = packet(
        "five-closed-circuits-field-weights-r36-q40-20261119",
        ["degrees", "orders", "radii", "radial_flux"],
    )
    rows = full["regular"].shape[1]
    n = rows + 90 + (0 if footprints is None else footprints.count) + 83 * len(inherited_orders)
    h = SHBasis(degree, degree, min_degree=first_degree, legendre_method="scipy")
    ell = np.asarray(h.n)
    N = ell * (ell + 1)
    norm = 4 * np.pi / (2 * ell + 1)
    edges = [s for b in bundles[:5] for s in (b.apex - b.du, b.apex + b.du)]
    edges.extend(np.linspace(INNER, OUTER, 9)[1:-1])
    b, r, w = radial_trial(panels, edges, panel_order)
    V, D = b(r), b(r, nu=1)
    stiffness = D.T @ (w[:, None] * D)
    angular_form = V.T @ ((w / r**2)[:, None] * V)
    loads = np.zeros((V.shape[1], len(ell), n))
    for i, (radius, dr) in enumerate(zip(r, w, strict=True)):
        jf = global_source_df(geo, h, radius, full, angular, longitudes)
        source = physical_source_df(
            geo,
            h,
            radius,
            jf[:, :83],
            jf[:, 83:],
            bundles,
            footprints,
            (angular, longitudes, panel_order + 2),
        )
        # Separate source integration from the magnetic field cutoff.
        # Append alternative integrals of the SAME 83 inherited FACs
        # and sheets. Each comparison uses one copy, never both.
        for order in inherited_orders:
            jf = global_source_df(geo, h, radius, native, order, longitudes)
            source = np.column_stack((source, jf))
        # Only four cubic splines are nonzero on this radial panel.
        for j in np.flatnonzero(V[i]):
            loads[j] -= (radius * dr * V[i, j]) * source
        if i % 20 == 0:
            print("Common poloidal shell", i + 1, "/", len(r), flush=True)
    moments = []
    for region, leg, _, _, ub, vb in pm["paths"]:
        _, x, r, dl = ribbon_paths(
            geo, region, leg, ub, vb, observation_knots(hm["options"]), order=angular
        )
        inside = (r != INNER) & (r != OUTER)
        rr, mm = sampled_perimeter_moments(h, x[inside], r[inside], dl[inside])
        moments.append(b(rr).T @ (-mm[:, 1] / rr[:, None]))
    keep = (finite["degrees"] >= first_degree) & (finite["degrees"] <= degree)
    np.testing.assert_array_equal(finite["orders"][keep], h.m)
    for rr, m in zip(finite["radii"], finite["radial_flux"][:, :, keep], strict=True):
        moments.append(b(rr).T @ (m * N / rr[:, None] ** 2))
    moments = np.stack(moments)
    H = np.zeros((n, n))
    F = np.zeros((len(moments), n))
    intermediate = {}
    for lev in range(first_degree, degree + 1):
        ix = ell == lev
        mult = lev * (lev + 1)
        s, W = field_work(
            stiffness + mult * angular_form, loads[:, ix].reshape(len(stiffness), -1)
        )
        field = W.reshape(-1, n)
        H += norm[ix][0] * mult * (field.T @ field)
        F += moments[:, :, ix].reshape(len(moments), -1) @ s.reshape(-1, n)
        if lev == intermediate_degree:
            intermediate = dict(intermediate_energy=H.copy(), intermediate_flux=F.copy())
    write_packet(
        output,
        dict(energy=H, flux=F, **intermediate),
        dict(
            scope=__doc__,
            geometry_sha256=gh,
            trial_sha256=fm["sha256"],
            paths=pm["paths"],
            bundles=rm["bundles"],
            rule=[degree, panels, panel_order, angular, longitudes],
            inherited_orders=list(inherited_orders),
            field_degrees=[first_degree, degree],
            intermediate_degree=intermediate_degree,
            footprint_settings=footprint_settings,
            shells=len(w),
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "output"):
        p.add_argument(key, type=Path)
    for key in ("degree", "panels", "panel-order", "angular", "longitudes"):
        p.add_argument("--" + key, type=int, required=True)
    assemble(**vars(p.parse_args()))
