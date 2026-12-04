"""Measure IGRF current interpolation before reconstructing its field.

On the first source interval [a,h], both rules interpolate
y=sqrt(h-r)*j_DF. One uses x=sqrt(h-r); the other uses the angle
atan2(sqrt(h-r),sqrt(r-a)), resolving both ends with the same samples.
Neither changes the conserved FAC, field-line geometry or Green kernel.
"""

import argparse
from pathlib import Path

import numpy as np
from closed_exchange_currents import closed_test_density
from closed_footprint_voltage import poloidal_perimeters
from closed_switch_work import unit_drive_operator
from experiments.igrf.current_harmonics import shell_current_operator
from extend_longitude_potentials import write_packet
from grazing_closed_flux import panel_poloidal_weights
from kompe import SHBasis
from longitude_current_shell_work import physical_current_sources
from numpy.polynomial.legendre import legvander
from regular_cap_weak_faraday import closed_meridian_rule, distributed_closed_fac
from scipy.linalg import cholesky, solve_triangular
from scipy.special import roots_legendre
from scripts.tools.check_igrf_boundary_field import _endpoint_series
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_loaded import source_profile
from scripts.tools.observe_coupled_fields import read_arrays


def interpolation_rule(lo, hi, order, target, *, both_ends):
    """Interpolate j_DF from open radial samples to interior targets."""
    z, w = roots_legendre(order)
    s = (z + 1) / 2
    x = np.sqrt(hi - lo) * (np.sin(np.pi * s / 2) if both_ends else s)
    xt = np.sqrt(hi - target)
    t = 2 / np.pi * np.arctan2(xt, np.sqrt(target - lo)) if both_ends else xt / np.sqrt(hi - lo)
    coefficients = ((2 * np.arange(order) + 1) / 2)[:, None] * legvander(z, order - 1).T * w
    return hi - x**2, (legvander(2 * t - 1, order - 1) @ coefficients) * x / xt[:, None]


def measure(folder, output, reference, path, orders, reference_order):
    """Observe the regular closed FAC on one fixed solved drive."""
    if max(orders) >= reference_order:
        raise ValueError("Use a finer independent reference rule.")
    pr = {}
    a, am = read_arrays(reference, pr)
    s, sm = read_arrays(
        folder / "bisected-apex-matched-m80-switch-20261126.npz", pr, keys=["rate", "old_indices"]
    )
    g, gm = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram"],
    )
    geo, native, _, gh = physical_current_sources(folder, pr)
    assert gh == am["geometry_sha256"] == gm["geometry_sha256"] == sm["geometry_sha256"]
    assert sm["sha256"] == am["solutions"][-1] and am["degree"] == sm["magnetic_degree"]
    i = a["paths"].tolist().index(path)
    q8, split = (a["rules"].tolist().index(rule) for rule in ([8, 0, 192], [8, 3, 192]))
    L = cholesky(g["physical_drive_gram"], lower=True)
    # Select the drive once, before choosing integration coordinates.
    defect = a["voltage_V"][split, -1, i].sum(0) - a["voltage_V"][q8, -1, i].sum(0)
    white = unit_drive_operator(defect[None], L)[0]
    drive = solve_triangular(L.T, white / np.linalg.norm(white))
    size = (native["degree"] + 1) * (2 * native["m"] + 1)
    selected = np.flatnonzero(s["old_indices"] < native["count"])
    regular = np.zeros((len(native["regular"]), 1))
    regular[:size, 0] = native["regular"][:size, s["old_indices"][selected]] @ (
        s["rate"][-1, selected] @ drive
    )
    # Six-family work identified the regular closed current. Set only
    # the other source amplitudes to zero, not any part of its field.
    source = dict(
        native, regular=regular, logarithmic=np.zeros((len(native["logarithmic"]), 1)), count=1
    )
    h = SHBasis(am["degree"], am["degree"], legendre_method="scipy")
    ell = np.asarray(h.n)
    lo, hi = am["source_interval"]
    rr, Br = poloidal_perimeters(geo, h, a["endpoints"].reshape(-1, 4), *am["perimeter_rule"])
    target, W = panel_poloidal_weights(
        ell, rr, Br, [lo, hi, OUTER], reference_order, intervals=[0]
    )
    circuit = sm["voltage_unit"] * (W[..., ::2] - W[..., 1::2])

    def sample(radii):
        current = []
        for r in radii:
            op, _ = shell_current_operator(
                geo, h, r, source, order=192, longitudes=am["longitudes"], method="ducc"
            )
            current.append(np.asarray(op(np.ones(1))[2]).reshape(-1))
        return np.asarray(current)

    exact = sample(target)
    direct = np.einsum("rhp,rh->p", circuit, exact)
    # Physical L²(dV) norm of the toroidal vector component of J.
    # dr = sqrt(h-a)*sqrt(h-r)*w on the reference Legendre nodes.
    angular = 4 * np.pi * ell * (ell + 1) / (2 * ell + 1)
    volume = target**2 * np.sqrt((hi - lo) * (hi - target)) * roots_legendre(reference_order)[1]
    norm2 = (volume[:, None] * angular) * exact**2
    voltages, errors, shell_errors = [], [], []
    for n in orders:
        for both in (False, True):
            nodes, project = interpolation_rule(lo, hi, n, target, both_ends=both)
            j = project @ sample(nodes)
            error2 = (volume[:, None] * angular) * (j - exact) ** 2
            voltages.append(np.einsum("rhp,rh->p", circuit, j))
            errors.append(np.sqrt(error2.sum() / norm2.sum()))
            shell_errors.append(np.sqrt(error2.sum(axis=1) / norm2.sum(axis=1)))
            if not both and [n, 0, 192] in a["rules"].tolist():
                saved = a["voltage_V"][a["rules"].tolist().index([n, 0, 192]), -1, :, 0] @ drive
                np.testing.assert_allclose(voltages[-1], saved, atol=2e-8, rtol=1e-11)
            print("Samples, two-ended, relative current error:", n, both, errors[-1], flush=True)
    write_packet(
        output,
        dict(
            paths=a["paths"],
            endpoints=a["endpoints"],
            drive=drive,
            orders=orders,
            radii=target,
            current_relative_error=np.reshape(errors, (-1, 2)),
            current_relative_error_per_shell=np.reshape(shell_errors, (-1, 2, len(target))),
            voltage_V=np.reshape(voltages, (-1, 2, len(direct))),
            reference_V=direct,
        ),
        dict(
            scope=measure.__doc__,
            geometry_sha256=gh,
            solution_sha256=sm["sha256"],
            drive_selected_on_path=path,
            source_interval=[lo, hi],
            degree=am["degree"],
            reference_order=reference_order,
            source_rule=[192, am["longitudes"]],
            radial_coordinates=["upper square root", "two-ended angle"],
            provenance=pr,
        ),
        source=__file__,
    )


def paired_work(folder, output, reference, radial_orders, angular_rules):
    """Integrate the cancelling closed FACs on the same traced lines.

    Use the solved drive, physical current coefficients and first
    source interval. Measure each family's signed poloidal work and also
    integrate their sum *before* applying the geographic perimeter test.
    This control excludes open currents, sheets and the rest of the gap.
    """
    pr = {}
    ref, rm = read_arrays(reference, pr)
    s, sm = read_arrays(
        folder / "bisected-apex-matched-m80-switch-20261126.npz", pr, keys=["rate", "old_indices"]
    )
    _, pm = read_arrays(folder / "bisected-apex-lowest-source-q8-20261126.npz", pr, keys=[])
    geo, native, _, gh = physical_current_sources(folder, pr)
    assert gh == rm["geometry_sha256"] == sm["geometry_sha256"] == pm["geometry_sha256"]
    assert sm["sha256"] == rm["solution_sha256"]
    path = rm["drive_selected_on_path"]
    i = ref["paths"].tolist().index(path)
    h = SHBasis(rm["degree"], rm["degree"], legendre_method="scipy")
    rr, Br = poloidal_perimeters(geo, h, ref["endpoints"][i], *pm["perimeter_rule"])
    lo, hi = rm["source_interval"]
    assert lo == INNER

    # Physical sources 0..82 are the mapped families; 83..87 are
    # compact return pairs and 88..172 the distributed closed returns.
    # Expand only the currents entering this particular comparison.
    indices = s["old_indices"]
    rates = s["rate"][-1, : len(indices)] @ ref["drive"]
    mapped = indices < native["count"]
    p, m = native["degree"], native["m"]
    size = (p + 1) * (2 * m + 1)
    regular = native["regular"][:size, indices[mapped]] @ rates[mapped]
    regular = regular.reshape(p + 1, 2 * m + 1)
    returned = (indices >= 88) & (indices < 173)
    distributed = np.zeros(85)
    distributed[indices[returned] - 88] = rates[returned]
    foot = geo["closed"]["boundaries"][INNER]
    voltage = np.zeros((len(radial_orders), len(angular_rules), 3))
    for j, q in enumerate(radial_orders):
        radii, W = panel_poloidal_weights(
            np.asarray(h.n), rr, Br, [lo, hi, OUTER], q, intervals=[0]
        )
        for k, (meridian, nlon) in enumerate(angular_rules):
            longitude = 2 * np.pi * np.arange(nlon) / nlon
            phase = source_profile("sheet", None, longitude, 0, m)
            for r, weights in zip(radii, W, strict=True):
                # Turning angle beta labels a conserved apex radius u.
                beta, wb = closed_meridian_rule(r, meridian, turn_panels=2)
                b = np.repeat(beta, nlon)
                v = np.tile(longitude, len(beta))
                apex = r + (OUTER - r) * np.sin(beta) ** 2
                u = np.repeat(apex, nlon)
                a = np.arctan2(np.sqrt(u - INNER), np.sqrt(OUTER - r) * np.cos(b))
                # Native amplitudes specify alpha; distributed returns
                # already specify FAC per du dv. Use that measure.
                F = (
                    _endpoint_series(foot["coefficients"][..., 6:], foot["orders"], a, v)[:, 0]
                    / u**2
                )
                x = (2 * apex - INNER - OUTER) / (OUTER - INNER)
                alpha = legvander(x, p) @ regular @ phase.T
                j_mapped = F * alpha.ravel()
                j_return = distributed_closed_fac(u, v) @ distributed
                P = (weights[:, 0] - weights[:, 1])[:, None]
                test = closed_test_density(geo, h, r, b, v, None, P)[:, 0]
                work = test * np.repeat(wb, nlon) * (2 * np.pi / nlon) * sm["voltage_unit"]
                voltage[j, k] += work @ np.column_stack((j_mapped, j_return, j_mapped + j_return))
            print(
                "Common closed FAC work (radial, meridian, longitude; V):",
                q,
                meridian,
                nlon,
                voltage[j, k],
                flush=True,
            )
    np.testing.assert_allclose(
        voltage[..., 2], voltage[..., :2].sum(axis=-1), rtol=1e-11, atol=2e-9
    )
    write_packet(
        output,
        dict(
            path=path,
            endpoints=ref["endpoints"][i],
            drive=ref["drive"],
            radial_orders=radial_orders,
            angular_rules=angular_rules,
            voltage_V=voltage,
            original_mapped_reference_V=ref["reference_V"][i],
        ),
        dict(
            scope=paired_work.__doc__,
            geometry_sha256=gh,
            solution_sha256=sm["sha256"],
            degree=rm["degree"],
            source_interval=[lo, hi],
            perimeter_rule=pm["perimeter_rule"],
            components=["mapped regular closed FAC", "85 distributed returns", "nodal sum"],
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "output", "reference"):
        p.add_argument(name, type=Path)
    p.add_argument("--path", type=int, required=True)
    p.add_argument("--orders", type=int, nargs="+", required=True)
    p.add_argument("--reference-order", type=int, required=True)
    a = p.parse_args()
    measure(a.folder, a.output, a.reference, a.path, a.orders, a.reference_order)
