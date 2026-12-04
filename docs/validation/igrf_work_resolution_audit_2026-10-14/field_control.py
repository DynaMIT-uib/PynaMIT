"""Compare energy-quadrature fields with the unprojected history fields.

Use the identical state and ODE rate in both reconstructions. This is
independent of the algebraic energy balance and of the endpoint law.
The manufactured alpha=1 current separately checks source quadrature
against analytic IGRF coefficients, including spurious high harmonics.
"""

import argparse
import hashlib
import json
import runpy
from pathlib import Path

import numpy as np
from kompe import SHBasis
from kompe.math import backend_context
from scripts.tools.check_igrf_current_reconstruction import factored_current
from scripts.tools.check_igrf_currents import OUTER
from scripts.tools.check_igrf_mapping import igrf_coefficients
from scripts.tools.check_igrf_ribbon_history import history_fields
from scripts.tools.check_igrf_source_solve import spherical_arrays
from scripts.tools.check_igrf_spectral_energy import energy_modes
from scripts.tools.check_igrf_tube_field import tube_radius


def main():
    """Check unchanged amplitudes against a second field inverse."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--maps", type=Path, nargs="+", required=True)
    parser.add_argument("--degrees", type=int, nargs="+", default=[24, 32, 48])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite a completed field check.")
    prepared, history = dict(np.load(args.prepared)), dict(np.load(args.history))
    helpers = runpy.run_path("docs/validation/igrf_ribbon_audit_2026-10-14/current_control.py")
    maximum, _, _, _, max_m = prepared["options"].astype(int)
    m, p, degree = (
        int(history[k]) for k in ("longitude_degree", "radial_degree", "normal_degree")
    )
    if p != 3 or max(args.degrees) > maximum:
        parser.error("The prepared sources must cover the requested field space.")
    raw, potential = helpers["source_indices"](p, p, longitude_degree=m, maximum_longitude=max_m)
    Q = history["coordinates"]
    coefficients = prepared["coefficients"] @ (prepared["coordinates"][raw].T @ Q)
    lower, upper = (
        prepared["lower_moments"][:, potential],
        prepared["upper_moments"][:, : 2 * m + 1],
    )
    normal = SHBasis(degree, degree, legendre_method="scipy")
    basis = SHBasis(maximum, maximum, legendre_method="scipy")
    n = np.asarray(basis.n)
    rows = []
    with backend_context("numpy"):
        for path in args.maps:
            maps = dict(np.load(path))
            np.testing.assert_array_equal(maps["source_degrees"], [p, m])
            for key in (
                k.removesuffix("_points")
                for k in maps
                if k.startswith("volume") and k.endswith("_points")
            ):
                table = {
                    k.removeprefix(key + "_"): v
                    for k, v in maps.items()
                    if k.startswith(key + "_")
                }
                direct, _ = history_fields(history, table, normal)
                region = "cap" if int(table["region"][0]) else "closed"
                radius = tube_radius(region, table["labels"][:, 0], table["labels"][:, 2])[0]
                for cutoff in args.degrees:
                    keep = n <= cutoff
                    current = dict(
                        basis=SHBasis(cutoff, cutoff, legendre_method="scipy"),
                        source="independent-segments",
                        current_field="free",
                        coefficients=coefficients[:, :, keep],
                        current_coordinates=Q,
                    )
                    _, radial, Y, gradient = spherical_arrays(table["points"], current["basis"])
                    rotated = np.cross(radial, gradient.transpose(2, 0, 1)).transpose(1, 2, 0)
                    modal = np.array(
                        [
                            energy_modes(
                                current,
                                degree,
                                r,
                                lower[keep],
                                upper[keep],
                                upper_degree=int(history["upper_degree"]),
                            )
                            for r in radius
                        ]
                    )
                    spectral = (
                        radial[..., None] * np.einsum("pk,pkj->pj", Y, modal[:, 0])[:, None]
                        + np.einsum("pck,pkj->pcj", gradient, modal[:, 1])
                        + np.einsum("pck,pkj->pcj", rotated, modal[:, 2])
                    )
                    row = dict(
                        maps=str(path),
                        region=region,
                        part=key,
                        degree=cutoff,
                        radii=radius.tolist(),
                    )
                    smooth = normal.coefficient_count + int(history["upper_degree"]) * (
                        int(history["upper_degree"]) + 2
                    )
                    groups = {
                        "smooth": slice(0, smooth),
                        "lower_potential": slice(smooth, smooth + lower.shape[1]),
                        "currents_and_upper_lifting": slice(smooth + lower.shape[1], None),
                    }
                    row["component_state_errors"] = {}
                    for name, columns in groups.items():
                        reference = direct[..., columns] @ history["state"][:, columns].T
                        defect = (spectral - direct)[..., columns] @ history["state"][:, columns].T
                        row["component_state_errors"][name] = float(
                            np.linalg.norm(defect) / np.linalg.norm(reference)
                        )
                    for quantity in ("state", "rate"):
                        reference = direct @ history[quantity].T
                        defect = (spectral - direct) @ history[quantity].T
                        row[quantity + "_relative_error"] = float(
                            np.linalg.norm(defect) / np.linalg.norm(reference)
                        )
                        row[quantity + "_point_errors"] = (
                            np.linalg.norm(defect, axis=(1, 2))
                            / np.linalg.norm(reference, axis=(1, 2))
                        ).tolist()
                    rows.append(row)
                    print(
                        region,
                        key,
                        cutoff,
                        row["state_relative_error"],
                        row["rate_relative_error"],
                        flush=True,
                    )
        # alpha=1 across every region must reproduce the analytic B0.
        width, size = 2 * max_m + 1, 4 * (2 * max_m + 1)
        alpha = np.zeros(prepared["coordinates"].shape[0])
        alpha[0] = 1
        alpha[[size, size + width, 2 * size, 2 * size + width]] = 0.5
        radii = np.array([1.04, 1.12, 1.37, 1.48, 1.4998])
        moments = factored_current(
            dict(
                source="independent-segments",
                coefficients=prepared["coefficients"] @ (prepared["coordinates"].T @ alpha),
            ),
            radii,
        )
        moments[:, 1:] /= np.sqrt(OUTER - radii)[:, None, None]
        c = np.zeros(len(n))
        c[n <= 13] = igrf_coefficients()[1]
        expected = np.zeros_like(moments)
        expected[:, 0] = (n + 1) * radii[:, None] ** (-n - 2) * c
        expected[:, 1] = -(radii[:, None] ** (-n - 2)) * c
        metric = (4 * np.pi / (2 * n + 1))[None] * np.array(
            [np.ones_like(n), n * (n + 1), n * (n + 1)]
        )
        error = np.sqrt(
            np.einsum("rck,rck,ck->r", moments - expected, moments - expected, metric)
            / np.einsum("rck,rck,ck->r", expected, expected, metric)
        )
    paths = [
        Path(__file__),
        args.prepared,
        args.history,
        *args.maps,
        *Path("scripts/tools").glob("check_igrf_*.py"),
    ]
    report = dict(
        fields=rows,
        manufactured_current=dict(radii=radii.tolist(), relative_error=error.tolist()),
        full_model_accepted=False,
        provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
