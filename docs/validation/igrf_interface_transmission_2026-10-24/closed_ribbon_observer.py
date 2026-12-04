"""Reobserve a closed dynamic ribbon without fitting Faraday.

Replace only the free lower potential in a saved total flux by its
source integral, leaving the reflected, upper and particular fields
untouched. Both lower endpoints and both field-line sides contribute
to the magnetic Stokes loop; ideality removes the latter only from the
electric voltage. Report signed voltages, not just relative errors.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from dynamic_ribbon_checks import coordinate_tangent
from kompe import SHBasis
from patch_grid import patch_grid
from potential_source_energy import lifting_sources
from scipy.special import roots_legendre
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_loaded import drive_amplitude
from scripts.tools.check_igrf_source_solve import spherical_arrays
from sources import boundary_values
from steady_check import INNER, OUTER, igrf_snapshot, read_steady, tube_jacobian
from weak_potential_energy import potential_sources

CLOSED_APEX_BOUNDS = OUTER + np.array([-0.075, -0.0125])


def lower_source_flux(points, dl, sources, charges, radius):
    """Integrate the exterior free field's vector potential on a loop.

    Write t=a/r, n=x/r, m=y/a, D=|n*t-m|. Integrating the point
    source's radial B over a polar cap gives the azimuthal vector
    potential A=t²(n cross m)/(4*pi*(D+1-t*n.m)). Its curl gives
    the full exterior free field. At r=a this reduces to the spherical
    perimeter kernel. Use chord differences also near the footprint.
    """
    r = np.linalg.norm(points, axis=1)
    n, t = points / r[:, None], radius / r
    m = sources / np.linalg.norm(sources, axis=1)[:, None]
    conormal = np.cross(dl, n)
    flux = np.zeros(charges.shape[1])
    for first in range(0, len(m), 8192):
        selected = slice(first, first + 8192)
        delta = m[None, selected] - n[:, None]
        half_chord2 = np.einsum("psc,psc->ps", delta, delta) / 2
        root = np.sqrt((1 - t[:, None]) ** 2 + 2 * t[:, None] * half_chord2)
        denominator = root + (1 - t[:, None]) + t[:, None] * half_chord2
        if np.any(denominator == 0):
            raise ValueError("Coincident point sources require an integrated source cell.")
        kernel = np.einsum("pc,psc->ps", conormal, delta)
        flux += (t**2 @ (kernel / denominator)) @ charges[selected]
    return flux / (4 * np.pi)


def lower_curve_flux(points, dl, sources, charges, radius, longitude, *, order):
    """Integrate source curves relative to a ribbon's longitude.

    Sources have axes (curve, uniform longitude, component); charges
    include the original longitude weight. Evaluate their Fourier
    interpolants at v+delta and integrate delta=+/-pi*t**4. Resolve
    the kernel cusp at a footprint without adding physical modes,
    moving sources or assigning a finite sheet width. Refine the source
    grid and this integration order independently.
    """
    n = sources.shape[1]
    z, w = roots_legendre(order)
    t, w = (z + 1) / 2, w / 2
    delta = np.r_[-np.pi * t**4, np.pi * t**4]
    weights = np.tile(4 * np.pi * t**3 * w, 2)
    phase = np.exp(1j * np.arange(n // 2 + 1)[:, None] * (longitude + delta))
    phase[0] *= 0.5
    if n % 2 == 0:
        phase[-1] *= 0.5
    result = np.zeros(charges.shape[-1])
    for first in range(0, len(sources), 32):
        values = np.concatenate(
            (sources[first : first + 32], charges[first : first + 32] * n / (2 * np.pi)), axis=-1
        )
        spectrum = np.fft.rfft(values, axis=1)
        shifted = (2 / n * (spectrum.transpose(0, 2, 1) @ phase).real).transpose(0, 2, 1)
        result += lower_source_flux(
            points,
            dl,
            shifted[..., :3].reshape(-1, 3),
            (shifted[..., 3:] * weights[None, :, None]).reshape(-1, charges.shape[-1]),
            radius,
        )
    return result


def ribbon_loop(
    geometry, longitude, knots, order, *, with_labels=False, apex_bounds=CLOSED_APEX_BOUNDS
):
    """Boundary of leg 1 minus leg 0, with area X_f cross X_u.

    For source integration, optionally return the common chart labels
    of the two legs in exactly the same segment order as the tangents.
    """
    u = apex_bounds
    z, w = roots_legendre(order)
    loop, ends, chart_labels = [], [], []
    for leg, sign in ((0, -1), (1, 1)):
        table, dl, _, _ = patch_grid(
            geometry, leg, u, (longitude, longitude + 0.1), knots, order=order
        )
        edge = table["labels"][:, 1] == longitude
        table, dl = {k: v[edge] for k, v in table.items()}, dl[edge]
        ends.append((table, dl))
        loop.append((table["points"], sign * dl))
        if with_labels and leg == 0:
            chart_labels.append(table["labels"])
        # Include both chart apex traces, with opposite signs. There is
        # no assumption about the vector potential on field-line sides.
        labels = table["labels"].copy()
        labels[:, 2] = 0
        x, J = tube_jacobian(geometry["closed"], labels)
        dq = coordinate_tangent(table, dl)
        loop.append((x[:, leg], -sign * np.einsum("pic,pi->pc", J[:, :2, leg], dq)))
        if with_labels and leg == 0:
            chart_labels.append(labels)
        for ui, direction in zip(u, (1, -1), strict=True):
            angle = np.arcsin(np.sqrt((ui - INNER) / (OUTER - INNER)))
            labels = np.column_stack(
                (np.full_like(z, angle), np.full_like(z, longitude), (z + 1) / 2)
            )
            x, J = tube_jacobian(geometry["closed"], labels)
            loop.append((x[:, leg], sign * direction * w[:, None] / 2 * J[:, 2, leg]))
            if with_labels and leg == 0:
                chart_labels.append(labels)
    result = ends, np.concatenate([x for x, _ in loop]), np.concatenate([d for _, d in loop])
    return (*result, np.concatenate(chart_labels)) if with_labels else result


def ribbon_path_parts(labels):
    """Identify either footprint arc or the off-sphere path."""
    # Only the footprint arc has f=1. Leg quadrature has open nodes;
    # the two opposite, internal apex traces both have f=0.
    return np.where(labels[:, 2] == 1, np.arange(2)[:, None], 2)


def main():
    """Replace the lower field and re-evaluate both endpoint laws."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument(
        "--source-rule", nargs=3, type=int, metavar=("PANEL", "LONGITUDES", "TIED"), required=True
    )
    parser.add_argument("--order", type=int, default=24)
    parser.add_argument("--electric-source-order", type=int, default=48)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file.")
    baseline = json.loads(args.baseline.read_text())
    history = Path(baseline["options"]["history"])
    hr = json.loads(history.with_suffix(".json").read_text())
    ref, energy = (Path(hr["options"][k]) for k in ("reference", "energy"))
    provenance = {}
    for path in (args.baseline, history, history.with_suffix(".json"), energy, Path(__file__)):
        with path.open("rb") as stream:
            provenance[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    if (
        provenance[str(history)] != baseline["history_sha256"]
        or any(
            provenance[str(p)] != baseline["provenance"][str(p)]
            for p in (energy, history.with_suffix(".json"))
        )
        or provenance[str(energy)] != hr["provenance"][str(energy)]
    ):
        parser.error("Baseline and trajectory inputs must be unchanged.")
    h, geometry, parent = read_steady(ref)
    if parent["sha256"] != hr["reference_sha256"]:
        parser.error("Different physical trial.")
    provenance[str(ref)] = parent["sha256"]
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    cases = [(0.7, 5), (4.6, 20)]
    with np.load(history) as saved:
        times = saved["times"].tolist()
        indexes = [times.index(time) for _, time in cases]
        rates, states = saved["rate"][indexes].T, saved["state"][indexes].T
    with np.load(energy) as saved:
        degree = int(saved["energy_degree"])
        chi = saved["lower_jump"] @ rates
    basis = SHBasis(degree, degree, legendre_method="scipy")
    ell = np.asarray(basis.n)
    lc = int(trial["upper_interface_start"])
    first = lc + trial["upper_potential_coordinates"].shape[-1]
    panel, longitudes, tied = args.source_rule
    field = igrf_snapshot()
    print("Preparing contracted lower sources", args.source_rule, flush=True)
    x, _, q, _ = potential_sources(
        trial,
        geometry,
        rates[:lc],
        order=panel,
        longitudes=longitudes,
        degree=None,
        radial_source="continuous",
    )
    y, _, s = lifting_sources(h, geometry, field, rates[first:], order=tied, longitudes=longitudes)
    sources = np.concatenate((x, y.reshape(-1, 3)))
    charges = np.concatenate((q, s.reshape(-1, len(cases))))
    intervals = int(trial["lower_interface_intervals"])
    knots = (np.arange(1, intervals) / intervals,) * 2
    unit = MAGNETIC_SCALE_T * REFERENCE_RADIUS_M**2
    rows = []
    for i, (longitude, time) in enumerate(cases):
        ends, points, dl = ribbon_loop(geometry, longitude, knots, args.order)
        r, n, _, G = spherical_arrays(points, basis)
        weight = np.einsum("pc,pck->pk", np.cross(dl, n), G)
        # A_lm = -r Br_lm / [l(l+1)] times n cross grad_Omega Y.
        truncated = unit * np.sum(
            weight * (INNER / r[:, None]) ** (ell + 1) * (chi[:, i] / (2 * ell + 1))
        )
        direct = unit * lower_source_flux(points, dl, sources, charges[:, i : i + 1], INNER).item()
        (baseline_row,) = [
            row
            for row in baseline["rows"]
            if row["region"] == "closed"
            and row["longitude"] == longitude
            and row["degree"] == degree
            and row["order"] == args.order
        ]
        ti = indexes[i]
        total = baseline_row["magnetic_flux_rate_V"][ti] + direct - truncated
        voltages = []
        for table, tangent in ends:
            _, E, _ = boundary_values(
                h,
                geometry,
                field,
                table,
                lower=True,
                source_order=args.electric_source_order,
                cap_m=int(h["cap_longitude_degree"]),
                amplitudes=states[:, i : i + 1],
                drive_scale=drive_amplitude(np.array([time])),
            )
            voltages.append(float(unit * np.sum(tangent * E[..., 0])))
        rows.append(
            dict(
                longitude=longitude,
                time_s=time,
                lower_free_harmonic_V=truncated,
                lower_free_source_V=direct,
                old_total_flux_rate_V=baseline_row["magnetic_flux_rate_V"][ti],
                corrected_total_flux_rate_V=total,
                start_voltage_V=voltages[0],
                end_voltage_V=voltages[1],
                start_change_V=voltages[0] - baseline_row["start_voltage_V"][ti],
                end_change_V=voltages[1] - baseline_row["end_voltage_V"][ti],
                old_defect_V=baseline_row["defect_V"][ti],
                corrected_defect_V=total + voltages[1] - voltages[0],
            )
        )
        print(rows[-1], flush=True)
    args.output.write_text(
        json.dumps(
            dict(
                history_sha256=hr["sha256"],
                options=vars(args),
                provenance=provenance,
                rows=rows,
                full_model_accepted=False,
            ),
            default=str,
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
