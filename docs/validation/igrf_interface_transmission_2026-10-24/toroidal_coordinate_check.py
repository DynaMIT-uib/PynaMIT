"""Isolate an auxiliary chart error using exact dipole current fields.

For alpha=1, b_phi=sin(theta)/r^2. A separating line current gives
b_phi=1/(R^2*r*sin(theta)) inside the closed belt and zero outside.
Their shell and whole-gap mixed energies are elementary integrals.
Compare the archived and current shell implementations on unchanged
traced geometry and physical current coordinates. This diagnoses the
Poisson trial, not a change of load law or dynamic-model acceptance.
"""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import shell_current
from current_basis import CapPolynomials
from scipy.sparse import csc_array
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_tube_field import prepare_tube_geometry


def dipole(points):
    """Independent axial dipole and its constant-alpha current field."""
    x = np.asarray(points)
    radius = np.linalg.norm(x, axis=-1)[..., None]
    B = 3 * x * x[..., 2, None] / radius**5 - np.array([0.0, 0.0, 1.0]) / radius**3
    return B, np.stack((np.cross(x, B), np.zeros_like(B)), axis=-1), None


def main():
    """Change the scalar trial, keeping the analytic fields fixed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-source", type=Path, required=True)
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or (args.plot and args.output.with_suffix(".png").exists()):
        parser.error("Preserve existing evidence; use a fresh output.")
    spec = importlib.util.spec_from_file_location("archived_shell_current", args.legacy_source)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    geometry = {
        region: prepare_tube_geometry(dipole, region, degree=20, along_degree=16, longitudes=4)
        for region in ("closed", "cap")
    }
    cap = CapPolynomials(2, 0, coordinate="angle")
    regular = np.zeros((11, 2))
    regular[0, 0] = 1
    regular[[4, 7], 0] = np.sqrt(cap.recurrences[0][2])
    regular[-2:, 1] = 1
    coordinates = dict(
        degree=2, m=0, regular=csc_array(regular), logarithmic=csc_array((1, 2)), cap_basis=cap
    )
    c = np.sqrt(1 - INNER / OUTER)
    exact_gap = np.array(
        [
            [8 * np.pi / 3 * (1 / INNER - 1 / OUTER), 8 * np.pi / OUTER**2 * (np.arctanh(c) - c)],
            [
                8 * np.pi / OUTER**2 * (np.arctanh(c) - c),
                4 * np.pi / OUTER**3 * (c - INNER / OUTER * np.arctanh(c)),
            ],
        ]
    )
    rows, shell_rows = [], []
    for name, module in (("old", old), ("colatitude", shell_current)):
        for intervals in (4, 8, 16, 32):
            H = module.toroidal_gap_form(
                geometry, coordinates, (intervals, 0, 8, 12), radial_order=16, poisson_rtol=1e-12
            )
            observed = H(np.eye(2))
            rows.append(
                dict(
                    coordinate=name,
                    intervals=intervals,
                    relative_energy_error=float(
                        np.linalg.norm(observed - exact_gap) / np.linalg.norm(exact_gap)
                    ),
                    gram=observed.tolist(),
                    error=(observed - exact_gap).tolist(),
                )
            )
        for distance in (1e-2, 1e-4, 1e-6, 1e-8):
            radius = OUTER - distance
            H, source = module.shell_toroidal_form(
                geometry, coordinates, radius, (16, 0, 8, 12), poisson_rtol=1e-12
            )
            c = np.sqrt(1 - radius / OUTER)
            exact = np.array(
                [
                    [8 * np.pi / (3 * radius**2), 4 * np.pi * c / (radius * OUTER**2)],
                    [4 * np.pi * c / (radius * OUTER**2), 4 * np.pi / OUTER**4 * np.arctanh(c)],
                ]
            )
            observed = H(np.eye(2))
            shell_rows.append(
                dict(
                    coordinate=name,
                    distance=distance,
                    radius=radius,
                    constant_alpha_energy_error=float(observed[0, 0] / exact[0, 0] - 1),
                    sheet_energy_error=float(observed[1, 1] / exact[1, 1] - 1),
                    relative_area_error=float(
                        source.form.weights.sum() / (4 * np.pi * radius**2) - 1
                    ),
                    relative_gram_error=float(
                        np.linalg.norm(observed - exact) / np.linalg.norm(exact)
                    ),
                )
            )
    paths = [
        Path(__file__),
        args.legacy_source,
        Path(shell_current.__file__),
        Path("scripts/tools/check_igrf_tube_field.py"),
        *(
            Path(__file__).parent / name
            for name in ("boundary_current.py", "surface_form.py", "current_basis.py")
        ),
    ]
    report = dict(
        scope=__doc__,
        gap_results=rows,
        shell_results=shell_rows,
        analytic_gap=exact_gap.tolist(),
        provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        legacy_source=args.legacy_source.read_text(),
        executed_source=Path(__file__).read_text(),
        full_model_accepted=False,
    )
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(gap=rows, shells=shell_rows)), flush=True)
    if args.plot:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        for name, label in (
            ("old", "Old cap coordinate"),
            ("colatitude", "Physical colatitude coordinate"),
        ):
            selected = [r for r in rows if r["coordinate"] == name]
            axes[0].loglog(
                [r["intervals"] for r in selected],
                [r["relative_energy_error"] for r in selected],
                "o-",
                label=label,
            )
            selected = [r for r in shell_rows if r["coordinate"] == name]
            axes[1].loglog(
                [r["distance"] for r in selected],
                [abs(r["constant_alpha_energy_error"]) for r in selected],
                "o-",
            )
        axes[0].set(
            xlabel="Scalar intervals per chart",
            ylabel="Relative whole-gap energy error",
            title="Same volume + sheet currents",
        )
        axes[1].set(
            xlabel="Distance below upper sphere (audit radius)",
            ylabel="Relative shell-energy error",
            title="Smooth constant-alpha field; 16 intervals",
        )
        axes[0].legend(fontsize=8)
        for ax in axes:
            ax.grid(True, which="both", alpha=0.2)
        fig.suptitle("Analytic dipole control — auxiliary coordinate, not new physics")
        fig.savefig(args.output.with_suffix(".png"), dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
