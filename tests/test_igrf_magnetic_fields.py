"""Reusable field definitions must not depend on an evolved solution."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.fixture
def fields_module(monkeypatch):
    """Load the experimental field-data boundary."""
    monkeypatch.syspath_prepend(
        str(Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24")
    )
    import magnetic_fields

    return magnetic_fields


@pytest.mark.parametrize("paired", [False, True])
def test_field_export_excludes_solution_and_survives_removed_ancestors(
    fields_module, tmp_path, monkeypatch, paired
):
    """Keep fields usable without the original experiment's state."""
    reference, energy, geometry, output = (
        tmp_path / f"{n}.npz" for n in ("reference", "energy", "geometry", "fields")
    )

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    np.savez(geometry, coordinates=[1.0, 2.0])
    np.savez(
        reference,
        trial_projection=np.eye(2),
        current_amplitudes=np.eye(3),
        steady=np.ones(5),
        D=np.full((5, 5), np.nan),
        f=np.ones(5),
        # This selects a physical tied potential, not a solved state.
        closed_log_steady_lifting=np.array(paired),
    )
    reference.with_suffix(".json").write_text(
        json.dumps(
            dict(
                sha256=digest(reference),
                geometry=str(geometry),
                provenance={str(geometry): digest(geometry)},
            )
        )
    )
    traces = dict(
        lower_jump=np.zeros((3, 5)),
        upper_trace=np.ones((3, 5)),
        current_normal=np.zeros((2, 3, 3)),
        energy_degree=1,
    )
    np.savez(energy, **traces, H=np.full((5, 5), np.nan))
    energy.with_suffix(".json").write_text(
        json.dumps(
            dict(
                sha256=digest(energy),
                reference_sha256=digest(reference),
                geometry_sha256=digest(geometry),
            )
        )
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "export",
            "--reference",
            str(reference),
            "--energy",
            str(energy),
            "--output",
            str(output),
        ],
    )
    fields_module.main()
    for p in (reference, energy):
        p.unlink()
        p.with_suffix(".json").unlink()
    arrays, report = fields_module.read_fields(output, {})
    assert set(arrays) == {
        "trial_projection",
        "current_amplitudes",
        "closed_log_steady_lifting",
        *traces,
    }
    assert bool(arrays["closed_log_steady_lifting"]) is paired
    for k, v in traces.items():
        np.testing.assert_array_equal(arrays[k], v)
    assert report["kind"] == "magnetic-fields"
    # New preparations reference field definitions, not an old solution.
    from magnetic_energy import load_potential_form

    form = tmp_path / "potential.npz"
    np.savez(form, gram=np.eye(2))
    form.with_suffix(".json").write_text(
        json.dumps(
            dict(
                sha256=digest(form),
                options=dict(fields=str(output), all_potentials=True),
                provenance={str(output): digest(output)},
            )
        )
    )
    values, _ = load_potential_form(
        form,
        arrays,
        report["reference_sha256"],
        report["geometry_sha256"],
        lower=True,
        reuse=False,
        provenance={},
    )
    np.testing.assert_array_equal(values["gram"], np.eye(2))
    np.savez(geometry, coordinates=[1.0, 3.0])
    with pytest.raises(ValueError, match="geometry"):
        fields_module.read_fields(output, {})


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("changed", [None, "fields", "geometry", "contents"])
def test_form_reader_checks_identity_without_old_solution(
    fields_module, tmp_path, legacy, changed
):
    """Read either recorded format, but reject changed physics/data."""
    path = tmp_path / "form.npz"
    np.savez(path, gram=np.eye(2))
    report = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    fields = dict(
        reference_sha256="physical-fields", geometry_sha256="chart", geometry="geometry.npz"
    )
    ref = "other" if changed == "fields" else fields["reference_sha256"]
    geo = "other" if changed == "geometry" else fields["geometry_sha256"]
    if legacy:
        report.update(
            options=dict(reference="absent-original.npz"),
            provenance={"absent-original.npz": ref, "geometry.npz": geo},
        )
    else:
        report.update(reference_sha256=ref, geometry_sha256=geo)
    path.with_suffix(".json").write_text(json.dumps(report))
    if changed == "contents":
        np.savez(path, gram=2 * np.eye(2))
    if changed:
        with pytest.raises(ValueError):
            fields_module.read_form(path, fields, {})
    else:
        arrays, _ = fields_module.read_form(path, fields, {})
        np.testing.assert_array_equal(arrays["gram"], np.eye(2))
