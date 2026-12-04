"""Deterministic energy of one retained separating-sheet current.

Integrate int J_test.A over both curved sheet legs, including their
self cells and every cross-leg term. The free field plus its upper
image has zero tangential field on the outer sphere, so this is its
poloidal magnetic-energy bilinear form over the gap and lower ball
(mu0=1). A self-pairing is twice the stored magnetic energy.
No angular harmonic cutoff enters the source integral. A separate
harmonic radial Green calculation measures the truncation tail.
This diagnoses one current sector; it does not certify full Faraday.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from circuit_poloidal_tail import schmidt_moments
from kompe import SHBasis
from magnetic_fields import read_arrays
from poloidal_current_gram import radial_energy_factor
from poloidal_ribbon_flux import poloidal_kernel, unit_rule
from poloidal_source_integral import current_elements, periodic_current_elements, source_cell_rule
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import lsqr
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_loaded import source_profile
from scripts.tools.check_igrf_tube_field import tube_curve, tube_radius, tube_sheet_geometry
from steady_check import OUTER, read_steady
from volume_sources import saved_current_coordinates


def retained_sheet_test(h, geometry, longitude):
    """One unit of conserved current on each leg, with a Fejer envelope.

    Use the saved sheet's Fourier space. Equal amplitudes on the two
    legs close the test through the separator; their signed normal
    currents cancel. Verify exact membership in the retained space.
    """
    Q, L = saved_current_coordinates(h)
    m = int(h["current_longitude_degree"])
    width = 2 * m + 1
    orders = np.r_[0, np.repeat(np.arange(1, m + 1), 2)]
    active = np.any(Q[-2 * width :] != 0, axis=1).reshape(2, width).any(axis=0)
    sheet_m = int(orders[active].max())
    k = np.arange(1, sheet_m + 1)
    coefficients = np.zeros(width)
    coefficients[0] = 1 / (2 * np.pi)
    coefficients[1 : 2 * sheet_m + 1] = (
        (1 - k / (sheet_m + 1))[:, None]
        * np.column_stack((np.cos(k * longitude), np.sin(k * longitude)))
        / np.pi
    ).ravel()
    v = 2 * np.pi * np.arange(256) / 256
    sheet = tube_sheet_geometry(geometry["cap"])
    flux = (np.exp(1j * v[:, None] * sheet["orders"]) @ sheet["flux"]).real
    profile = source_profile("sheet", np.full_like(v, OUTER), v, 0, m) @ coefficients
    coefficients /= (2 * np.pi / len(v)) * (flux @ profile)
    target = np.zeros(Q.shape[0])
    target[-2 * width :] = np.tile(coefficients, 2)
    coordinates = lsqr(csr_matrix(Q), target, atol=1e-14, btol=1e-14, iter_lim=2 * Q.shape[1])[0]
    np.testing.assert_allclose(Q @ coordinates, target, atol=2e-12, rtol=2e-12)
    np.testing.assert_allclose(L @ coordinates, 0, atol=2e-12)
    return target, coordinates, coefficients


def sheet_pairing(geometry, regular, degree, m, rule):
    """Return free/image pairings with field zero as the current test.

    rule = (observer fraction, observer longitude, source cell, image).
    Periodic integration covers all observation longitudes. Each
    source rectangle splits at both the observed longitude and radius;
    Duffy coordinates integrate its coincident corners without a core.
    The four leg combinations remain separate until contraction.
    """
    order, longitudes, source_order, image_order = rule
    fractions, weights = unit_rule(order)
    v = 2 * np.pi * np.arange(longitudes) / longitudes
    image_rule = unit_rule(image_order)
    result = np.zeros((2, regular.shape[1]))
    log = np.zeros((1, regular.shape[1]))
    for f, wf in zip(fractions, weights, strict=True):
        labels = np.column_stack((np.zeros_like(v), v, np.full_like(v, f)))
        x, dx, qx = current_elements(
            geometry, "sheet", labels, regular[:, :1], log[:, :1], degree, m
        )
        for source, ws in source_cell_rule([[-np.pi, np.pi], [0, 1]], [0, f], source_order):
            y, dy, qy = periodic_current_elements(
                geometry, "sheet", source, regular, degree, m, len(v)
            )
            kernel = poloidal_kernel(
                x[:, None, :, None],
                dx[:, None, :, None],
                y[:, :, None],
                dy[:, :, None],
                image_rule,
            )
            result += (
                wf * (2 * np.pi / len(v)) * np.einsum("psijk,pia,psjb,s->kb", kernel, qx, qy, ws)
            )
    return result


def spectral_sheet_pairing(geometry, regular, degree, m, rule):
    """Independent Green energy, resolved by harmonic degree."""
    maximum, radial_order, longitudes = rule
    basis = SHBasis(maximum, maximum)
    ell = np.asarray(basis.n)
    x, w = unit_rule(radial_order)
    v = 2 * np.pi * np.arange(longitudes) / longitudes
    log = np.zeros((1, regular.shape[1]))
    shells = []
    for f in x:
        labels = np.column_stack((np.zeros_like(v), v, np.full_like(v, f)))
        points, tangent, flux = current_elements(
            geometry, "sheet", labels, regular, log, degree, m
        )
        r, dr = tube_radius("cap", 0, f)
        measure = (
            np.cross(tangent, points / r)[..., None]
            * flux[:, :, None, :]
            * (2 * np.pi / len(v) / abs(dr))
        )
        moments = schmidt_moments(
            basis, points.reshape(-1, 3), measure.reshape(-1, 3, regular.shape[1]), 1
        )
        shells.append(moments * ((2 * ell + 1) / (4 * np.pi * r**2 * ell * (ell + 1)))[:, None])
    shells = np.asarray(shells)
    by_degree = np.zeros((maximum + 1, regular.shape[1]))
    for ell_value in range(1, maximum + 1):
        values = shells[:, ell == ell_value]
        factor = radial_energy_factor(ell_value, x, w) @ values.reshape(len(x), -1)
        factor = factor.reshape(len(x) + 1, -1, regular.shape[1])
        by_degree[ell_value] = np.einsum("rk,rkf->f", factor[:, :, 0], factor)
    return by_degree


def main():
    """Compare source and harmonic energy for a retained sheet."""
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("history", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--time", type=float, nargs="+", required=True)
    parser.add_argument("--longitude", type=float, required=True)
    parser.add_argument(
        "--rule",
        type=int,
        nargs=4,
        action="append",
        required=True,
        metavar=("FRACTION", "LONGITUDE", "SOURCE", "IMAGE"),
    )
    parser.add_argument(
        "--spectral-rule", type=int, nargs=3, metavar=("DEGREE", "RADII", "LONGITUDE")
    )
    args = parser.parse_args()
    if args.output.exists() or min(np.asarray(args.rule).ravel()) < 2:
        parser.error("Use a fresh output and quadrature orders >=2.")
    if args.spectral_rule is not None and min(args.spectral_rule) < 2:
        parser.error("Use positive harmonic degree and quadrature orders >=2.")
    provenance = {}
    history, hr = read_arrays(args.history, provenance)
    h, geometry, parent = read_steady(Path(hr["options"]["reference"]))
    if hr["reference_sha256"] != parent["sha256"]:
        parser.error("History and reference identify different trials.")
    Q, _ = saved_current_coordinates(h)
    target, test, coefficients = retained_sheet_test(h, geometry, args.longitude)
    indices = [history["times"].tolist().index(t) for t in args.time]
    regular = np.column_stack((target, Q @ history["rate"][indices, -Q.shape[1] :].T))
    degree, m = int(h["current_degree"]), int(h["current_longitude_degree"])
    for path in (
        Path(__file__),
        Path(poloidal_kernel.__code__.co_filename),
        Path(current_elements.__code__.co_filename),
        Path(tube_curve.__code__.co_filename),
        Path(schmidt_moments.__code__.co_filename),
        Path(radial_energy_factor.__code__.co_filename),
        Path(parent["geometry"]),
        Path(hr["options"]["reference"]),
        Path(hr["options"]["reference"]).with_suffix(".json"),
    ):
        provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    report = dict(
        complete=False,
        full_model_accepted=False,
        scope="Retained sheet poloidal self-energy and sheet-only rate cross terms; no volume terms or new trajectory.",
        history_sha256=hr["sha256"],
        times_s=args.time,
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        axes=["free/image", "test self-pairing then saved-rate sheet contributions"],
        units="Audit units; multiply rate cross terms by rate_to_V, not the self-energy.",
        rate_to_V=MAGNETIC_SCALE_T * REFERENCE_RADIUS_M**2,
        test_coordinates=test.tolist(),
        sheet_fourier=coefficients.tolist(),
        rows=[],
        provenance=provenance,
        executed_source=Path(__file__).read_text(),
    )
    for rule in args.rule:
        start = perf_counter()
        value = sheet_pairing(geometry, regular, degree, m, rule)
        report["rows"].append(
            dict(rule=rule, pairings=value.tolist(), seconds=perf_counter() - start)
        )
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(
            "source rule",
            rule,
            "seconds",
            report["rows"][-1]["seconds"],
            "self",
            value[:, 0],
            "rate V",
            value[:, 1:] * report["rate_to_V"],
            flush=True,
        )
    if args.spectral_rule is not None:
        start = perf_counter()
        value = spectral_sheet_pairing(geometry, regular, degree, m, args.spectral_rule)
        report["spectral"] = dict(
            rule=args.spectral_rule,
            pairings_by_degree=value.tolist(),
            seconds=perf_counter() - start,
        )
        print(
            "spectral",
            args.spectral_rule,
            "seconds",
            report["spectral"]["seconds"],
            "self",
            value[:, 0].sum(),
            flush=True,
        )
    report["complete"] = True
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
