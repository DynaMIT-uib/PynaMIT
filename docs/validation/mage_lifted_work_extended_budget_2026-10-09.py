"""Extend the fixed-history work budget, retaining its original scales.

Only the potential projection changes the final energy evaluation.
Static radial field-integral differences apply to the new trajectory's
current coordinates, not the older trajectory used to first store them.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
from scripts.tools.check_boundary_lifting import lifted_history_samples, upper_history_extension


def totals(values):
    """Retain both totals and their signed difference."""
    values = np.asarray(values)
    return np.concatenate((values, values[..., 1:] - values[..., :1]), axis=-1)


def main():
    """Apply independent geometric integrals to one fixed history."""
    root = Path("docs/validation")
    names = [
        "mage_lifted_work_budget_2026-10-09.json",
        "mage_lifted_work_2026-10-09.json",
        "mage_lifted_work_projection6144_2026-10-09.json",
        "mage_lifted_work_projection8192_refinements_2026-10-09.json",
    ]
    paths = [root / name for name in names]
    base, work, middle, fine = [json.loads(path.read_text()) for path in paths]
    assert all(row["completed"] for row in (base, work, middle, fine))
    assert base["samples"] == work["samples"] == middle["samples"] == fine["samples"]
    source_hashes = {Path(row["path"]).name: row["sha256"] for row in work["sources"]}
    for report in (middle, fine):
        for row in report["sources"]:
            name = Path(row["path"]).name
            if name != "check_lifted_work.py":
                assert source_hashes[name] == row["sha256"]
        assert report["evaluated_integrals"] == ["potential"] and "balance" not in report
    for name in ("history", "upper_extension", "current_panels"):
        assert work["settings"][name] == middle["settings"][name] == fine["settings"][name]
    assert fine["potential"][-1]["quadrature_order"] == 2048
    assert fine["potential"][-1]["lift_degree"] == 5120
    controls = [
        row
        for row in base["controls"]
        if row["control"] not in ("regional_energy_quadrature", "lift_energy_degree")
    ]
    potential_paths = {
        "regional_energy_quadrature": (
            [row for row in fine["potential"] if row["lift_degree"] == 5120],
            "quadrature_order",
        ),
        "lift_energy_degree": (
            [row for row in fine["potential"] if row["quadrature_order"] == 2048],
            "lift_degree",
        ),
    }
    for name, (rows, key) in potential_paths.items():
        rows = sorted(rows, key=lambda row: row[key])
        assert len(rows) == 3
        increments = np.diff([totals(row["rate_W"]) for row in rows], axis=0)
        controls.append(
            dict(
                control=name,
                levels=[row[key] for row in rows],
                signed_increments_W=increments.tolist(),
                uncertainty_W=abs(increments).max(axis=0).tolist(),
            )
        )
    projection = np.array([totals(row["potential"][-1]["rate_W"]) for row in (work, middle, fine)])
    increments = np.diff(projection, axis=0)
    controls.append(
        dict(
            control="lower_projection_quadrature",
            levels=[4096, 6144, 8192],
            signed_increments_W=increments.tolist(),
            uncertainty_W=abs(increments).max(axis=0).tolist(),
        )
    )

    history = root / "mage_boundary_lifting_energy_refinement_2026-10-08.npz"
    extension = root / "mage_lifted_quadratic_E5120_2026-10-08.npz"
    geometry = root / "mage_corrected_sector6_2026-10-07.npz"
    radial = root / "mage_radial_energy_P512_2026-10-08.npz"
    data, samples, _, _, _ = lifted_history_samples(history, 5120, both_rate_limits=True)
    x, xd, _ = upper_history_extension(extension, history, samples, degree=192)
    assert samples == base["samples"]
    with np.load(geometry) as saved:
        np.testing.assert_array_equal(saved["current_indices"], data["current_indices"])
    U, J = data["Pu"].shape[1], len(data["current_indices"])
    j, jd = x[U : U + J], xd[U : U + J]
    rates, energies = [], []
    with np.load(radial) as saved:
        meta = json.loads(str(saved["metadata_json"]))
        assert meta["completed"]
        for row in meta["sources"]:
            name = Path(row["path"]).name
            if name in (geometry.name, "current32-sector6-field512-P512.npz"):
                assert source_hashes[name] == row["sha256"]
        for q in (4, 8, 12):
            rate, energy = [], []
            for p in (256, 512):
                delta = saved[f"Q{q}/P{p}/increment"]
                assert delta.shape == (J, J)
                rate.append(totals(np.einsum("ith,ij,jth->th", j, delta, jd)))
                energy.append(totals(np.einsum("ith,ij,jth->th", j, delta, j) / 2))
            rates.append(rate)
            energies.append(energy)
    rates, energies = np.asarray(rates), np.asarray(energies)
    controls.append(
        dict(
            control="current_radial_table",
            levels=[128, 256, 512],
            signed_increments_W=rates[-1].tolist(),
            signed_energy_increments_J=energies[-1].tolist(),
            uncertainty_W=abs(rates[-1]).max(axis=0).tolist(),
        )
    )
    # Difference integrals use a separate 512-panel rule. Their error
    # must not be silently identified with the absolute energy rule.
    errors = abs(np.diff(rates, axis=0)).max(axis=0).sum(axis=0)
    controls.append(
        dict(
            control="radial_difference_quadrature",
            levels=[4, 8, 12],
            rate_increments_W=rates.tolist(),
            uncertainty_W=errors.tolist(),
        )
    )
    uncertainty = np.sum([row["uncertainty_W"] for row in controls], axis=0)
    rate = np.asarray(base["magnetic_rate_W"]) + projection[-1] - projection[0]
    powers = np.asarray(base["boundary_power_W"])
    residual = rate + powers.sum(axis=0)
    scale = np.asarray(base["frozen_scales_W"])
    passed = (abs(residual) + uncertainty <= 0.001 * scale) & (uncertainty <= 0.0001 * scale)
    report = dict(
        completed=True,
        full_model_accepted=False,
        comparison_kind="fixed_history_diagnostic",
        scope="Nine controls on the same finite-field energy/work balance; not full G4.",
        samples=samples,
        states=base["states"],
        axes=base["axes"],
        magnetic_rate_W=rate.tolist(),
        boundary_power_W=powers.tolist(),
        boundary_terms=base["boundary_terms"],
        residual_W=residual.tolist(),
        uncertainty_W=uncertainty.tolist(),
        frozen_scales_W=scale.tolist(),
        residual_fraction=0.001,
        uncertainty_fraction=0.0001,
        controls=controls,
        passed_for_listed_controls=passed.tolist(),
        all_listed_checks_pass=bool(passed.all()),
        maximum_abs_residual_W=abs(residual).max(axis=0).tolist(),
        maximum_uncertainty_W=uncertainty.max(axis=0).tolist(),
        qualifications=[
            "The trajectory, current/potential coordinates, drive and boundary works are unchanged; no old trajectory pass is transferred.",
            "Radial changes use independently integrated geometric Gram differences with all regular/sheet cross terms. Potential and toroidal fields cancel exactly in this difference.",
            "Current-source and radial Green quadratures, direct-layer energy tails and the other equation/model gates remain separate.",
        ],
        sources=[],
    )
    for path in [*paths, history, extension, geometry, radial, Path(__file__)]:
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        report["sources"].append(dict(path=str(path), sha256=digest))
    (root / "mage_lifted_work_extended_budget_2026-10-09.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(
        "Maximum residual / uncertainty (W):",
        report["maximum_abs_residual_W"],
        report["maximum_uncertainty_W"],
    )
    print("All listed checks pass:", report["all_listed_checks_pass"])


if __name__ == "__main__":
    main()
