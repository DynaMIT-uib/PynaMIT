"""Reciprocal poloidal energy of closed FACs and separating sheets.

Integrate J_volume.A_sheet and J_sheet.A_volume independently, retaining
both legs and the upper image. The image makes the outer tangential
magnetic field zero; the energy includes the lower ball. These are two
evaluations of the same bilinear form, not two terms to add together.
The direct integral has no angular magnetic cutoff. An optional
solid-harmonic image-only control separates the two source quadratures
at an explicit harmonic degree. Neither rule softens or deletes sheets.
The closed test is regular; logarithmic volume sources are not covered.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from closed_circuit_work import regular_closed_coordinates
from magnetic_fields import read_arrays
from poloidal_ribbon_flux import poloidal_kernel, unit_rule
from poloidal_source_integral import (
    current_elements,
    periodic_current_elements,
    sheet_source_rule,
    source_cell_rule,
)
from scripts.tools.check_igrf_boundary_field import current_flux_density
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_loaded import source_profile
from scripts.tools.check_igrf_tube_field import tube_curve, tube_radius
from steady_check import OUTER, read_steady
from volume_sources import saved_current_coordinates


def closed_angle_rule(order):
    """Resolve both square-root endpoints of the closed apex radius.

    u=(r_apex-a)/(R-a)=sin(angle)**2=z**2*(3-2*z). Both sqrt(u)
    and sqrt(1-u) are smooth in z; the Jacobian cancels analytically.
    A degree-p current is polynomial of degree 3*p before the flux
    measure. No finite-width source or interface smoothing is used.
    """
    z, w = unit_rule(order)
    left, right = np.sqrt(3 - 2 * z), np.sqrt(1 + 2 * z)
    return np.arctan2(z * left, (1 - z) * right), 3 * w / (left * right)


def upper_image_moments(geometry, region, regular, degree, m, basis, rule):
    """Integrate solid-harmonic current moments, not pairwise kernels.

    M_lm = int (r/R)**l grad_Omega Y_lm . (dX/df cross rhat) dI df.
    With Schmidt harmonics the upper-image energy is
    sum_lm M_test*M_source / (4*pi*R*(l+1)**2), in audit units.
    This follows by substituting the endpoint primitive
    A_l(R)=(2*l+1)*M_lm/(4*pi*l*(l+1)*R**2) into the image part
    of the radial Green form. It includes no free-field energy.
    The harmonic cutoff and both source quadratures remain explicit.
    """
    from circuit_poloidal_tail import schmidt_moments

    if region not in ("closed", "sheet"):
        raise ValueError("Use regular closed currents or separating sheets.")
    order, longitudes = rule
    z, w = unit_rule(order)
    v = 2 * np.pi * np.arange(longitudes) / longitudes
    ell = np.asarray(basis.n)
    result = np.zeros((len(ell), regular.shape[1]))
    log = np.zeros((1, regular.shape[1]))
    angles = [(0, 1)] if region == "sheet" else zip(*closed_angle_rule(order), strict=True)
    for angle, wa in angles:
        for fraction, wf in zip(z, w, strict=True):
            labels = np.column_stack((np.full_like(v, angle), v, np.full_like(v, fraction)))
            x, dx, flux = current_elements(geometry, region, labels, regular, log, degree, m)
            r = tube_radius("cap" if region == "sheet" else "closed", angle, fraction)[0]
            measure = np.cross(dx, x / r)[..., None] * flux[:, :, None, :]
            measure *= wa * wf * (2 * np.pi / longitudes)
            moments = schmidt_moments(
                basis, x.reshape(-1, 3), measure.reshape(-1, 3, regular.shape[1]), 1
            )
            result += (r / OUTER) ** ell[:, None] * moments
    return result


def closed_cells_at_sheet(fraction, order):
    """Integrate regular closed FACs around a sheet observation radius.

    u=sin(angle)**2 is normalized apex radius, and u_turn=1-f**2.
    Below that apex the whole leg is below the observation sphere.
    Above it split the leg at its equal-radius fraction. Polynomial
    maps of u resolve the inner apex, shell turn and separating edge;
    their endpoint Jacobians are cancelled analytically. The cells
    cover the full closed volume, with no removed or shifted source.
    """
    turn = (1 - fraction) * (1 + fraction)
    for sector in range(3):
        centre = [1, 0, 0 if sector != 1 else 1]
        for nodes, weights in source_cell_rule(
            [[0, 1], [-np.pi, np.pi], [0, 1]], centre, order, panels=[1, 4, 1]
        ):
            q, v, t = nodes.T
            if sector == 0:
                sine = np.sqrt(turn) * q
                cosine = np.sqrt(1 - turn * q * q)
                da = np.sqrt(turn) / cosine
                f, df = t, 1
            else:
                sine = np.sqrt(turn + fraction**2 * q * q * (3 - 2 * q))
                cosine = fraction * (1 - q) * np.sqrt(1 + 2 * q)
                da = 3 * fraction * q / (sine * np.sqrt(1 + 2 * q))
                cut = fraction * q * np.sqrt(3 - 2 * q) / sine
                df = cut if sector == 1 else 1 - cut
                f = df * t + (0 if sector == 1 else cut)
            yield np.column_stack((np.arctan2(sine, cosine), v, f)), weights * da * df


def closed_sheet_integrand(
    geometry, volume, sheet, degree, m, angle, fraction, rule, *, reverse=False, by_cell=False
):
    """Integrate source work against one observer longitude ring.

    rule = (longitudes, source-cell order, image order). Return
    (free/image, volume field, sheet field), before outer angle and
    fraction integration. This exposes the local source error without
    changing a current or fitting any magnetic field. Image order zero
    computes only the free component; the physical image is separate.
    by_cell retains the source-cell axis to localize integration error.
    """
    longitudes, source_order, image_order = rule
    v = 2 * np.pi * np.arange(longitudes) / longitudes
    image_rule = unit_rule(image_order) if image_order else None
    result = []
    log_volume, log_sheet = np.zeros((1, volume.shape[1])), np.zeros((1, sheet.shape[1]))
    labels = np.column_stack((np.full_like(v, angle), v, np.full_like(v, fraction)))
    if reverse:
        x, dx, qx = current_elements(geometry, "sheet", labels, sheet, log_sheet, degree, m)
        cells = closed_cells_at_sheet(fraction, source_order)
    else:
        x, dx, qx = current_elements(geometry, "closed", labels, volume, log_volume, degree, m)
        # The sheet radius is R-(R-a)*f_sheet**2. This stable
        # expression gives the exact equal-radius source cut.
        cut = np.hypot(np.cos(angle), np.sin(angle) * fraction)
        cells = sheet_source_rule(cut, source_order)
    for source, weights in cells:
        if reverse:
            y, dy, qy = periodic_current_elements(
                geometry, "closed", source, volume, degree, m, len(v)
            )
        else:
            y, dy, qy = periodic_current_elements(
                geometry, "sheet", source, sheet, degree, m, len(v)
            )
        kernel = poloidal_kernel(
            x[:, None, :, None], dx[:, None, :, None], y[:, :, None], dy[:, :, None], image_rule
        )
        term = np.einsum("psijk,pia,psjb,s->kab", kernel, qx, qy, weights, optimize=True)
        result.append((2 * np.pi / len(v)) * (term.swapaxes(1, 2) if reverse else term))
    values = np.stack(result)
    return values if by_cell else values.sum(axis=0)


def closed_sheet_pairing(geometry, volume, sheet, degree, m, rule, *, reverse=False):
    """Integrate the ring work over observer angle and fraction.

    rule = (outer angle/fraction order, longitudes, source-cell order,
    image order). The closed-apex rule resolves both endpoints; the
    source rule splits on equal radii and retains all coincident cells.
    Return (free/image, volume field, sheet field) energy pairings.
    """
    z, w = unit_rule(rule[0])
    result = np.zeros((2 if rule[-1] else 1, volume.shape[1], sheet.shape[1]))
    angles = [(0, 1)] if reverse else zip(*closed_angle_rule(rule[0]), strict=True)
    for angle, wa in angles:
        for fraction, wf in zip(z, w, strict=True):
            result += (
                wa
                * wf
                * closed_sheet_integrand(
                    geometry, volume, sheet, degree, m, angle, fraction, rule[1:], reverse=reverse
                )
            )
    return result


def main():
    """Pair the original retained circuit with the saved sheet rates."""
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("history", "test-report", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument(
        "--rule",
        nargs=4,
        type=int,
        action="append",
        default=[],
        metavar=("OUTER", "LONGITUDE", "SOURCE", "IMAGE"),
    )
    parser.add_argument(
        "--free-rule",
        nargs=3,
        type=int,
        action="append",
        default=[],
        metavar=("OUTER", "LONGITUDE", "SOURCE"),
        help="Free-field integral only; pair with a separate image control.",
    )
    parser.add_argument(
        "--image-rule",
        nargs=3,
        type=int,
        action="append",
        default=[],
        metavar=("DEGREE", "OUTER", "LONGITUDE"),
        help="Separable image control; cross every closed rule with every sheet rule.",
    )
    parser.add_argument(
        "--slice",
        nargs=5,
        type=float,
        action="append",
        default=[],
        metavar=("ANGLE", "FRACTION", "LONGITUDES", "SOURCE", "IMAGE"),
        help="Local ring work before outer integration; IMAGE=0 omits the image.",
    )
    parser.add_argument(
        "--reverse",
        action="store_true",
        help="Observe the sheets and integrate the volume sources.",
    )
    args = parser.parse_args()
    if (
        args.output.exists()
        or not (args.rule or args.free_rule or args.image_rule or args.slice)
        or any(min(rule) < 2 for rule in args.rule + args.free_rule + args.image_rule)
    ):
        parser.error("Use a fresh output and quadrature orders >=2.")
    if any(
        not ((a == 0 if args.reverse else 0 < a < np.pi / 2) and 0 < f < 1)
        or any(x != int(x) for x in (nv, source, image))
        or min(nv, source) < 2
        or (image != 0 and image < 2)
        or (args.reverse and a != 0)
        for a, f, nv, source, image in args.slice
    ):
        parser.error(
            "Use chart-interior slices and integer quadrature orders >=2; IMAGE may be 0."
        )
    provenance = {}
    history, hr = read_arrays(args.history, provenance)
    reference = Path(hr["options"]["reference"])
    h, geometry, parent = read_steady(reference)
    definition = json.loads(args.test_report.read_text())
    if definition["history_sha256"] != hr["sha256"] or parent["sha256"] != hr["reference_sha256"]:
        parser.error("Test, history and reference must identify the same trial.")
    Q, L = saved_current_coordinates(h)
    degree, m = int(h["current_degree"]), int(h["current_longitude_degree"])
    k = np.arange(1, m + 1)
    phase = k * definition["test"]["longitude"]
    fourier = np.r_[
        1,
        (2 * (1 - k / (m + 1))[:, None] * np.column_stack((np.cos(phase), np.sin(phase)))).ravel(),
    ] / (2 * np.pi)
    test = regular_closed_coordinates(
        h, np.asarray(definition["test"]["radial_legendre"]), fourier
    )
    test = np.pad(test, (0, Q.shape[1] - len(test)))
    volume = (Q @ test)[:, None]
    size = (degree + 1) * (2 * m + 1)
    np.testing.assert_allclose(volume[size:], 0, atol=2e-12)
    np.testing.assert_allclose(L @ test, 0, atol=2e-12)
    times = definition["times_s"]
    indices = [history["times"].tolist().index(t) for t in times]
    sheet = Q @ history["rate"][indices, -Q.shape[1] :].T
    sheet[: 3 * size] = 0
    for path in (
        args.test_report,
        reference,
        reference.with_suffix(".json"),
        Path(parent["geometry"]),
        Path(__file__),
        Path(current_elements.__code__.co_filename),
        Path(poloidal_kernel.__code__.co_filename),
        Path(tube_curve.__code__.co_filename),
        Path(regular_closed_coordinates.__code__.co_filename),
        Path(saved_current_coordinates.__code__.co_filename),
        Path(current_flux_density.__code__.co_filename),
        Path(source_profile.__code__.co_filename),
        Path(read_arrays.__code__.co_filename),
        Path(read_steady.__code__.co_filename),
        Path(__file__).with_name("circuit_poloidal_tail.py"),
    ):
        provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    report = dict(
        complete=False,
        full_model_accepted=False,
        operator_changed=False,
        scope=__doc__,
        history_sha256=hr["sha256"],
        times_s=times,
        test=definition["test"],
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        axes=["reported components", "closed test", "sheet rates at saved times"],
        rate_to_V=MAGNETIC_SCALE_T * REFERENCE_RADIUS_M**2,
        provenance=provenance,
        executed_sources={
            name: Path(name).read_text() for name in provenance if name.endswith(".py")
        },
        rows=[],
    )
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if args.slice:
        report["slices"] = []
        for angle, fraction, nv, source, image in args.slice:
            rule = [int(nv), int(source), int(image)]
            started = perf_counter()
            cells = closed_sheet_integrand(
                geometry,
                volume,
                sheet,
                degree,
                m,
                angle,
                fraction,
                rule,
                reverse=args.reverse,
                by_cell=True,
            )
            value = cells.sum(axis=0)
            report["slices"].append(
                dict(
                    angle=angle,
                    fraction=fraction,
                    rule=rule,
                    components=["free", "image"] if image else ["free"],
                    work_density_V=(value * report["rate_to_V"]).tolist(),
                    cell_work_density_V=(cells * report["rate_to_V"]).tolist(),
                    seconds=perf_counter() - started,
                )
            )
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            print(
                "slice",
                angle,
                fraction,
                rule,
                "work density V",
                value * report["rate_to_V"],
                flush=True,
            )
    for rule in args.rule + [rule + [0] for rule in args.free_rule]:
        start = perf_counter()
        value = closed_sheet_pairing(
            geometry, volume, sheet, degree, m, rule, reverse=args.reverse
        )
        report["rows"].append(
            dict(
                rule=rule,
                components=["free", "image"] if rule[-1] else ["free"],
                pairing_V=(value * report["rate_to_V"]).tolist(),
                seconds=perf_counter() - start,
            )
        )
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(
            "rule",
            rule,
            "reverse",
            args.reverse,
            "seconds",
            report["rows"][-1]["seconds"],
            "work V",
            value.sum(axis=0) * report["rate_to_V"],
            flush=True,
        )
    if args.image_rule:
        from kompe import SHBasis

        moments = []
        report["image_timings"] = []
        report["image_pairings"] = []
        for rule in args.image_rule:
            started = perf_counter()
            basis = SHBasis(rule[0], rule[0])
            closed = upper_image_moments(geometry, "closed", volume, degree, m, basis, rule[1:])
            sheets = upper_image_moments(geometry, "sheet", sheet, degree, m, basis, rule[1:])
            moments.append((np.asarray(basis.n), closed, sheets))
            report["image_timings"].append(dict(rule=rule, seconds=perf_counter() - started))
            report["image_pairings"] = []
            for i, (ni, vi, _) in enumerate(moments):
                for j, (nj, _, sj) in enumerate(moments):
                    maximum = min(args.image_rule[i][0], args.image_rule[j][0])
                    ell = ni[ni <= maximum]
                    np.testing.assert_array_equal(ell, nj[nj <= maximum])
                    values = vi[ni <= maximum, :, None] * sj[nj <= maximum, None, :]
                    values /= (4 * np.pi * OUTER * (ell + 1) ** 2)[:, None, None]
                    by_degree = np.zeros((maximum + 1, volume.shape[1], sheet.shape[1]))
                    np.add.at(by_degree, ell.astype(int), values * report["rate_to_V"])
                    report["image_pairings"].append(
                        dict(
                            closed_rule=args.image_rule[i],
                            sheet_rule=args.image_rule[j],
                            degree=maximum,
                            pairing_V=by_degree.sum(axis=0).tolist(),
                            by_degree_V=by_degree.tolist(),
                        )
                    )
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            print(
                "image rule",
                rule,
                "seconds",
                perf_counter() - started,
                "work V",
                report["image_pairings"][-1]["pairing_V"],
                flush=True,
            )
    report["complete"] = True
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
