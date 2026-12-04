"""Bracket the toroidal magnetic energy of closed FACs on one sphere.

Ampère fixes the curl, not the gradient part of a tangential field. A
primitive of the transported FAC gives a curl-admissible field b0.
Subtracting grad chi preserves curl, giving an upper energy bound.
Independently, the usual streamfunction gives a lower bound. This
checks the field reconstruction, not a ribbon voltage, a fitted
current or the energy balance of an evolving trajectory.
"""

import argparse
from pathlib import Path

import numpy as np
from apex_height_work import angular_band_factors
from experiments.igrf.closed_tube_currents import _apex_cubics
from extend_longitude_potentials import write_packet
from longitude_current_shell_work import physical_current_sources
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.observe_coupled_fields import read_arrays
from shell_current import shell_current_source


def closed_primitive(u, edges):
    """Integrate minus the FAC from u to the separator."""
    t = (OUTER - np.asarray(u)) / (OUTER - INNER)
    w = t**3 * (10 - 15 * t + 6 * t**2)
    cubics = _apex_cubics(tuple(edges))[2](OUTER - np.asarray(u))
    return np.column_stack((-w, w[:, None] - cubics))


def ampere_lift(form, radius, edges, profiles, modes):
    """Evaluate beta=-sign * integral_u^R FAC du' dv in Cartesian axes.

    The tangential trace vanishes at the closed/cap separator. At the
    turn the leg-current sign and the chart orientation both reverse.
    The traces agree: neither join introduces a line current.
    """
    nv = form.weights.shape[1]
    v = 2 * np.pi * np.arange(nv) / nv
    mv = v[:, None] * np.abs(modes)
    phase = np.where(modes > 0, np.cos(mv), np.sin(mv))
    b = np.zeros((*form.weights.shape, 3, len(modes)))
    signs = []
    for leg in (0, 1):
        rings = np.flatnonzero(form.patch == form.charts.index(("closed", leg)))
        q = form.q[rings]
        u = radius * OUTER / (OUTER - (OUTER - radius) * q**2)
        gradq, gradv = np.moveaxis(form.dual[rings], 2, 0)
        orient = np.sign(np.einsum("qvc,qvc->qv", np.cross(gradq, gradv), form.normal[rings]))
        sign = int(orient[0, 0]) * (1 - 2 * leg)
        if not sign or not np.all(orient == orient[0, 0]):
            raise ValueError("Closed chart folds or has inconsistent orientation.")
        signs.append(sign)
        beta = sign * closed_primitive(u, edges)[:, profiles]
        b[rings] = gradv[..., None] * (beta[:, None, :] * phase)[..., None, :]
    if signs[0] != signs[1]:
        raise ValueError("The two oriented primitives do not join at the field-line turn.")
    return b


def closed_load(form, radius, edges, profiles, modes, q):
    """Integrate test*j_r dA independently on both closed legs."""
    m = (form.width - 1) // 2
    radial, _ = angular_band_factors(form, radius, edges, min(abs(modes)), max(abs(modes)), q)
    load = np.zeros((*form.shape, len(modes)))
    load[:, np.where(modes > 0, modes, m - modes), np.arange(len(modes))] = (
        np.pi * radial[:, profiles]
    )
    return load


def shell_gram(weights, field):
    """Integrate all self and mutual terms on the physical sphere."""
    n = field.shape[-1]
    gram = np.zeros((n, n))
    for i in range(0, len(weights), 32):
        rows = slice(i, i + 32)
        a = field[rows].reshape(-1, n)
        gram += a.T @ (weights[rows, :, None, None] * field[rows]).reshape(-1, n)
    return gram


def evaluate(form, radius, edges, profiles, modes, psi, chi, source_order):
    """Measure both squared norms and the independent field difference.

    In the continuum upper - lower = ||b0-grad chi + n x grad psi||^2.
    Integrate both sides on a new rule, without re-solving psi or chi.
    """
    load = closed_load(form, radius, edges, profiles, modes, source_order)
    pairing = psi.reshape(-1, len(modes)).T @ load.reshape(-1, len(modes))
    b = ampere_lift(form, radius, edges, profiles, modes)
    b -= form.gradient(chi)
    upper = shell_gram(form.weights, b)
    rotated = form.gradient(psi, rotated=True)
    lower = pairing + pairing.T - shell_gram(form.weights, rotated)
    b += rotated
    field_difference = shell_gram(form.weights, b)
    return lower, upper, field_difference


def measure(folder, output, radius, rules, observations):
    """Re-solve four prescribed FACs and compare both bounds."""
    pr = {}
    geo, native, _, gh = physical_current_sources(folder, pr)
    _, parent = read_arrays(folder / "bisected-apex-switch-20261125.npz", pr, keys=[])
    assert parent["geometry_sha256"] == gh
    edges = np.array(parent["apex_edges"])
    last = len(edges) - 4
    profiles, modes = np.array([0, last, last // 2, last]), np.array([66, 66, -72, 80])
    results = []
    for k, m, nv, q in rules:
        form = shell_current_source(geo, native, radius, (k, m, nv, q)).form
        form.factor()
        load = closed_load(form, radius, edges, profiles, modes, 18)
        psi = form.solve(load)
        chi = form.solve(form.gradient_work(ampere_lift(form, radius, edges, profiles, modes)))
        del form
        row = []
        for v, order in observations:
            form = shell_current_source(geo, native, radius, (k, m, v, order)).form
            lower, upper, difference = evaluate(
                form, radius, edges, profiles, modes, psi, chi, source_order=26
            )
            del form
            row.append((lower, upper, difference))
            print(
                (k, m, nv, q),
                (v, order),
                "relative squared-energy gaps",
                np.diag(upper - lower) / np.diag(upper),
                flush=True,
            )
        results.append(row)
    lower, upper, difference = np.moveaxis(np.array(results), 2, 0)
    write_packet(
        output,
        dict(
            lower=lower, upper=upper, field_difference=difference, profiles=profiles, modes=modes
        ),
        dict(
            scope=__doc__,
            radius=radius,
            rules=rules,
            observations=observations,
            geometry_sha256=gh,
            source_order=[18, 26],
            apex_edges=edges.tolist(),
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--radius", type=float, required=True)
    p.add_argument("--rule", dest="rules", type=int, nargs=4, action="append", required=True)
    p.add_argument(
        "--observe", dest="observations", type=int, nargs=2, action="append", required=True
    )
    measure(**vars(p.parse_args()))
