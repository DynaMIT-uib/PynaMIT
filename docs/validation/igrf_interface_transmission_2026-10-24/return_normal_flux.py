"""Observe the lower-surface Faraday term from normal magnetic rates.

In the source-free regular lower ball, a degree-l normal field scales
as z**(l-1) at radius za. Write S=int_0^1 (1-z) Br(za,n) dz.
Then Delta_Omega S=-Br(a,n) on mean-free fields and
A_t=-a n x grad_Omega S. This tests the surface normal field, not
the solution on either gap side. For FACs and sheets differentiate
the physical Biot-Savart normal field at interior points. The upper
regular continuation, including the compensating current image,
is smooth here and is evaluated from its own harmonic normal rate.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from closed_ribbon_observer import ribbon_loop
from kompe import SHBasis
from magnetic_fields import read_arrays
from poloidal_ribbon_flux import ribbon_current_flux
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_source_solve import spherical_arrays
from steady_check import INNER, OUTER, read_steady
from volume_sources import saved_current_coordinates

UNIT = MAGNETIC_SCALE_T * REFERENCE_RADIUS_M**2


def normal_primitive(point, dl, y, J, radial_rule):
    """Apply the inverse angular Laplacian to a physical normal field.

    Br(az,n) = n.(y x J)/(4 pi |azn-y|^3). Its angular derivative
    along dl x n gives the open-arc covector in the surface gauge.
    Map 1-z to the actual source distance; endpoints and physical
    distances are unchanged. No magnetic harmonic cutoff is needed.
    """
    n = point / np.linalg.norm(point)
    d = np.cross(dl, n)
    s = np.linalg.norm(y, axis=-1)
    delta = y / s[..., None] - n
    chord2 = np.sum(delta**2, axis=-1)
    scale = np.sqrt((s / INNER - 1) ** 2 + (s / INNER) * chord2)
    if np.any(scale == 0):
        raise ValueError("Coincident sources require integrated quadrature.")
    moment = np.cross(y, J)
    first = moment @ d
    second = 3 * INNER * (y @ d) * (moment @ n)
    total = np.zeros_like(s)
    for w, dw in zip(*radial_rule, strict=True):
        denom = 1 + scale - w
        height = scale * w / denom
        weight = dw * scale * (1 + scale) / denom**2
        z = 1 - height
        dist2 = ((s - INNER) + INNER * height) ** 2 + INNER * z * s * chord2
        total += height * weight * (first + z * second / dist2) / (dist2 * np.sqrt(dist2))
    return (-INNER / (4 * np.pi) * total)[..., None]


def main():
    """Integrate the regular and current-generated normal fields."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--arcs", type=Path, required=True)
    parser.add_argument(
        "--rule",
        type=int,
        nargs=5,
        required=True,
        metavar=("PATH", "ANGLE", "ALONG", "LONGITUDE", "NORMAL"),
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new report.")
    pr = {}
    hist, hr = read_arrays(args.history, pr)
    arc = json.loads(args.arcs.read_text())
    ref = Path(hr["options"]["reference"])
    h, g, parent = read_steady(ref)
    if hr["sha256"] != arc["history_sha256"] or hr["reference_sha256"] != parent["sha256"]:
        parser.error("Different trial or history.")
    pr[str(ref)] = parent["sha256"]
    times = sorted({r["time_s"] for r in arc["rows"]})
    ix = [hist["times"].tolist().index(t) for t in times]
    rates = hist["rate"][ix].T
    coords, log = saved_current_coordinates(h)
    jr = rates[-coords.shape[1] :]
    deg, m = int(h["current_degree"]), int(h["current_longitude_degree"])
    ep = Path(hr["options"]["energy"])
    with ep.open("rb") as f:
        pr[str(ep)] = hashlib.file_digest(f, "sha256").hexdigest()
    if pr[str(ep)] != hr["provenance"][str(ep)]:
        parser.error("Different regular magnetic trace.")
    with np.load(ep) as e:
        degree = int(e["energy_degree"])
        basis = SHBasis(degree, degree, legendre_method="scipy")
        ell = np.asarray(basis.n)[:, None]
        chi = e["lower_jump"] @ rates
        # The recorded regular potential ALREADY contains the upper
        # current image. Do not add a second image to the normal test.
        upper = e["upper_trace"] @ rates
        regular = (
            ell
            / INNER
            * (INNER / OUTER) ** ell
            * (upper - ell / (2 * ell + 1) * (INNER / OUTER) ** (ell + 1) * chi)
        )
    knots = (
        np.arange(1, int(h["trial_lower_interface_intervals"]))
        / int(h["trial_lower_interface_intervals"]),
    ) * 2
    rows = []
    for lo, hi, v in sorted({(*r["apex_bounds"], r["longitude"]) for r in arc["rows"]}):
        # Both outputs use positive (increasing apex radius) arc
        # orientation; reverse leg 0 only in the full ribbon sum.
        current = ribbon_current_flux(
            g,
            v,
            knots,
            coords @ jr,
            log @ jr,
            deg,
            m,
            args.rule,
            apex_bounds=(lo, hi),
            footprint_kernel=normal_primitive,
            by_path=True,
        )[:2].sum(axis=1)[:, 0, :]
        current[0] *= -1
        footprints = ribbon_loop(g, v, knots, 32, apex_bounds=(lo, hi))[0]
        reg = []
        for table, dl in footprints:
            _, n, _, G = spherical_arrays(table["points"], basis)
            weight = np.einsum("pc,pck->k", np.cross(dl, n), G)
            reg.append(-UNIT * INNER * weight @ (regular / (ell * (ell + 1))))
        for i, t in enumerate(times):
            rows.append(
                dict(
                    time_s=t,
                    longitude=v,
                    apex_bounds=[lo, hi],
                    current_normal_arc_V=current[:, i].tolist(),
                    regular_including_image_arc_V=np.asarray(reg)[:, i].tolist(),
                )
            )
        print(lo, hi, current, flush=True)
    for p in (args.arcs, Path(__file__), Path(ribbon_current_flux.__code__.co_filename)):
        pr[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    args.output.write_text(
        json.dumps(
            dict(
                history_sha256=hr["sha256"],
                rows=rows,
                rule=args.rule,
                provenance=pr,
                executed_source=Path(__file__).read_text(),
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
