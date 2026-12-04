"""Measure magnetic flux through the five physical closed circuits.

At the gradient switch neither lower electric arc changes. Ideal
traced legs do no electric work. The *sum* of the two components of
magnetic flux rate must vanish. Evaluate them separately, without
using the work matrix, the computed voltage, or a time difference.
One circuit is represented; the other four are withheld.
"""

import argparse
from pathlib import Path

import numpy as np
from experiments.igrf.toroidal_energy import gap_shell_quadrature
from extend_longitude_potentials import write_packet
from grazing_current_observation import grouped_flux, physical_flux_rows
from grazing_current_trials import full_trial
from kompe import SHBasis
from localized_cap_currents import CapFootprints
from longitude_current_shell_work import physical_current_sources
from numpy.polynomial.legendre import legvander
from regular_cap_enrichment import regular_cap_modes
from scipy.special import roots_legendre
from scripts.tools.check_igrf_current_reconstruction import poloidal_green_array
from scripts.tools.check_igrf_spectral_energy import source_pairings
from scripts.tools.closed_ribbon_bundle import ClosedRibbonBundle
from scripts.tools.observe_coupled_fields import INNER, OUTER, read_arrays


def poloidal_weights(ell, radii, perimeter, radial):
    """Pair radial current-source samples with the curved perimeter.

    The supplied functional measures Br on the physical legs. For
    each degree, pull it back through the analytic Dirichlet Green
    map and the Chebyshev transform of sqrt(R-r) j_DF. No radial
    spline field, virtual work equation or measured E enters.
    """
    theta = np.pi * (np.arange(radial) + 0.5) / radial
    t = np.sqrt(OUTER - INNER) * (1 + np.cos(theta)) / 2
    transform = (2 / radial) * np.cos(np.arange(radial)[:, None] * theta) * t
    transform[0] /= 2
    levels = np.unique(ell)
    weights = np.zeros((radial, len(ell), len(radii)))
    for j, (rr, m) in enumerate(zip(radii, perimeter, strict=True)):
        green = poloidal_green_array(
            levels,
            radial,
            rr,
            source="independent-segments",
            current_field="zero-normal",
            quadrature_order=max(48, 2 * radial),
        )[:, 0]
        for k, degree in enumerate(levels):
            ix = ell == degree
            weights[:, ix, j] = (green[:, k] @ transform).T @ m[:, ix]
    return OUTER - t * t, weights


def radial_current_to_br(degrees, radii, lo, hi, order):
    """Dirichlet Green map from one panel's horizontal DF current to Br.

    For S=r² Br/[l(l+1)] the equation is -S''+l(l+1)S/r²=-r*j_DF.
    Response axes: observation radius, harmonic degree, source node.
    Split the kernel at each observation before integrating.
    """
    z, w = roots_legendre(order)
    coeff = ((2 * np.arange(order) + 1) / 2)[:, None] * legvander(z, order - 1).T * w
    q, qw = roots_legendre(max(32, 2 * order))
    r = np.asarray(radii)[:, None, None]
    span = np.sqrt(hi - lo)
    x = span * (z + 1) / 2
    turn = np.sqrt(hi - np.clip(r, lo, hi))
    left = np.concatenate((np.zeros_like(turn), turn), axis=1)
    width = np.concatenate((turn, span - turn), axis=1)
    u = left + width * ((q + 1) / 2)
    source = hi - u**2
    a, b = np.minimum(r, source)[..., None], np.maximum(r, source)[..., None]
    k = 2 * degrees + 1
    norm = degrees * (degrees + 1) / (k * (1 - (INNER / OUTER) ** k))
    kernel = (
        -(source / r**2)[..., None]
        * norm
        * a
        * (a / b) ** degrees
        * (1 - (INNER / a) ** k)
        * (1 - (b / OUTER) ** k)
    )
    # j ds = 2 (u*j) du: interpolate the bounded factor u*j, not j.
    shape = (legvander(2 * u / span - 1, order - 1) @ coeff) * x
    green = np.einsum("rbqd,rbqk,rbq->rdk", kernel, shape, width * qw, optimize=True)
    return hi - x**2, green


def panel_poloidal_weights(ell, radii, perimeter, edges, order, *, intervals=None):
    """Pull a curved perimeter back through the radial Green map."""
    edges = np.asarray(edges)
    if edges[0] != INNER or edges[-1] != OUTER or np.any(np.diff(edges) <= 0):
        raise ValueError("Use ordered source intervals spanning the gap.")
    degrees = np.unique(ell)
    bounds = np.column_stack((edges[:-1], edges[1:]))
    if intervals is not None:
        bounds = bounds[np.asarray(intervals)]
    z = (roots_legendre(order)[0] + 1) / 2
    rr = bounds[:, 1, None] - ((bounds[:, 1] - bounds[:, 0])[:, None] ** 0.5 * z) ** 2
    weights = np.zeros((len(bounds), order, len(ell), len(radii)))
    for i, (lo, hi) in enumerate(bounds):
        for j, (r, moment) in enumerate(zip(radii, perimeter, strict=True)):
            _, green = radial_current_to_br(degrees, r, lo, hi, order)
            for h, degree in enumerate(degrees):
                at = ell == degree
                weights[i, :, :, j][:, at] = green[:, h].T @ moment[:, at]
    return rr.ravel(), weights.reshape(-1, len(ell), len(radii))


def toroidal_weights(geo, h, radius, dr, probes, order):
    """Geographic inverse shell Laplacian tested by oriented legs."""
    N = np.asarray(h.n) * (h.n + 1)
    tor = np.zeros((len(N), len(probes)))
    for j, b in enumerate(probes):
        for x, dl, _ in b.shell_crossings(geo, radius, order):
            normal = x / np.linalg.norm(x, axis=1)[:, None]
            radial = np.sum(normal * dl, axis=1)
            tor[:, j] += source_pairings(x, h, radial[:, None], method="ducc")[:, 0]
    return (dr * radius**2 / N)[:, None] * tor


def measure(folder, output, component, degree, radial, path_rule):
    """Reconstruct one flux component on fixed, traced circuits."""
    pr = {}
    geo, native, bundles, gh = physical_current_sources(folder, pr)
    basis, modes, _ = regular_cap_modes(folder, geo, pr)
    global_sources = ((native, 128), (basis.coordinates(modes), 72))
    cap, settings = full_trial(folder, 80)
    trial = CapFootprints(
        geo, cap.patches[: -len(settings["held_out_paths"])], transfers=cap.transfers
    )
    local = grouped_flux(trial)
    pathfile = f"five-closed-circuits-field-weights-{path_rule}-20261119.npz"
    obs, meta = read_arrays(
        folder / pathfile, pr, keys=["degrees", "orders", "radii", "radial_flux"]
    )
    assert gh == meta["geometry_sha256"]
    probes = [ClosedRibbonBundle(**x) for x in meta["bundles"]]
    h = SHBasis(degree, degree, legendre_method="scipy")
    keep = obs["degrees"] <= degree
    np.testing.assert_array_equal(obs["degrees"][keep], h.n)
    np.testing.assert_array_equal(obs["orders"][keep], h.m)
    zeros = np.zeros((len(h.n), len(probes)))
    if component == "poloidal":
        radii, weights = poloidal_weights(
            h.n, obs["radii"], obs["radial_flux"][:, :, keep], radial
        )
        rules = ((r, zeros, p) for r, p in zip(radii, weights, strict=True))
    else:
        edges = [u for b in (*bundles[:5], *probes) for u in (b.apex - b.du, b.apex + b.du)]
        radii, weights = gap_shell_quadrature(radial, apex_edges=edges, min_panel_order=8)
        rules = (
            (r, toroidal_weights(geo, h, r, dr, probes, meta["arc_order"]), zeros)
            for r, dr in zip(radii, weights, strict=True)
            if r < max(b.apex + b.du for b in probes)
        )
    flux = np.zeros(
        (len(probes), native["count"] + 90 + global_sources[1][0]["count"] + trial.count)
    )
    for i, (r, T, P) in enumerate(rules):
        flux += physical_flux_rows(
            geo, h, r, T, P, global_sources, bundles, local, shell_rule=(72, 352, 12)
        )
        if i % 24 == 0:
            print("Closed-circuit", component, "shell", i + 1, "/", len(radii), flush=True)
    write_packet(
        output,
        dict(flux=flux),
        dict(
            scope=__doc__,
            component=component,
            degree=degree,
            radial=radial,
            path_rule=path_rule,
            bundles=meta["bundles"],
            geometry_sha256=gh,
            current_labels=settings["current_labels"],
            source_orders=dict(inherited=128, broad=72, local=80, longitude=352, closed_panel=12),
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("folder", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("component", choices=("poloidal", "toroidal"))
    p.add_argument("--degree", type=int, required=True)
    p.add_argument("--radial", type=int, required=True)
    p.add_argument("--path-rule", choices=("r20-q24", "r36-q40"), default="r36-q40")
    measure(**vars(p.parse_args()))
