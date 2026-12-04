"""Return corrected potential energy work to physical state coordinates.

For the SAME saved state, chi=psi_DF(alpha)+chi_free below and
U=psi_DF(alpha)-chi_free above. Apply the exact source/refinement
adjoints to previously computed full self-energy work. Keep the FACs,
sheets and free potentials independent; there is no static elimination.
This checks their composition, not current/reflection energy or a new
dynamic trajectory. Coefficient norms are not physical error bounds.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from boundary_current import lower_current, upper_current
from current_basis import CurrentBasis
from experiments.igrf.spectral_energy import source_scalar_operator
from lower_work_fields import digest
from magnetic_fields import read_arrays
from steady_check import INNER, OUTER, igrf_snapshot, read_steady
from surface_form import SurfaceForm
from surface_resolvent import scalar_refinement_operator


def main():
    """Check actual current/free-scalar work without recomputing S."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Preserve completed evidence; use a fresh output.")
    started, provenance = perf_counter(), {}
    inputs = [read_arrays(path.with_suffix(".npz"), provenance) for path in args.work]
    first = inputs[0][1]
    name, state_path = first["options"]["boundary"], Path(first["options"]["solve"])
    upper = name == "upper"
    for _, report in inputs:
        if (
            report["state_sha256"] != first["state_sha256"]
            or report["options"]["boundary"] != name
        ):
            raise ValueError("Compare the same physical state and boundary.")
    state, report = read_arrays(state_path.with_suffix(".npz"), provenance)
    if report["sha256"] != first["state_sha256"]:
        raise ValueError("The saved state differs from the energy observation.")
    parent_path = Path(report["options"]["steady"])
    h, geometry, parent = read_steady(parent_path)
    geometry_path = Path(parent["geometry"])
    if (
        parent["geometry"] != report["geometry"]
        or digest(geometry_path) != report["provenance"][str(geometry_path)]
    ):
        raise ValueError("Changed physical geometry.")
    basis = CurrentBasis(geometry, **report["current_basis"])
    coordinates = basis.coordinates(primitive=True)
    k, m, nv, order, degree = report["options"][name + "_source"]
    boundary = (
        upper_current(geometry, coordinates, (k, m, nv, order), degree=degree)
        if upper
        else lower_current(
            h, geometry, coordinates, igrf_snapshot(), (k, m, nv, order), degree=degree
        )
    )
    boundary.form.factor()
    boundary.transform(basis.embedding)
    del h, geometry, coordinates
    source, source_free = source_scalar_operator(boundary)
    tied = source(state["amplitudes"])
    reference = state[name + "_source"][..., 1:].reshape(-1)[source_free]
    source_error = float(np.linalg.norm(tied - reference) / np.linalg.norm(reference))
    physical = boundary.form
    full = np.zeros((np.prod(physical.shape), 2))
    full[source_free] = np.column_stack((tied - reference, reference))
    gradients = physical.gradient(full.reshape(*physical.shape, 2))
    norms = np.einsum("qvcf,qvcf,qv->f", gradients, gradients, physical.weights)
    source_check = dict(
        coefficient_relative_error=source_error,
        coefficient_max_absolute_error=float(np.max(np.abs(tied - reference))),
        gradient_relative_error=float(np.sqrt(norms[0] / norms[1])),
    )
    rhs, _ = boundary.source_rhs(state["amplitudes"])
    batched = physical.solve(rhs)[..., 1:].reshape(-1)[source_free]
    source_check["batched_vs_single_relative_error"] = float(
        np.linalg.norm(batched - tied) / np.linalg.norm(tied)
    )
    source_check["gradient_error_squared"] = float(norms[0])
    print("Source reconstruction", source_check, flush=True)
    # Near-zero coefficients depend on cancellation in the batched
    # Poisson solve and in the equivalent band assembly. Report the
    # coefficient norm, but gate on the physical magnetic field.
    if source_check["gradient_relative_error"] > 1e-9:
        raise ArithmeticError("The recomputed tied potential differs from the saved source.")
    del full, gradients, batched, rhs
    ks, ms, ps = report["options"][name + "_scalar"]
    scalar = SurfaceForm(
        physical.patch,
        physical.q,
        physical.dual,
        physical.normal,
        physical.weights,
        charts=physical.charts,
        intervals=ks,
        m=ms,
        degree=ps,
    )
    paths = [
        Path(__file__),
        parent_path,
        parent_path.with_suffix(".json"),
        geometry_path,
        Path(source_scalar_operator.__code__.co_filename),
        Path(lower_current.__code__.co_filename),
        Path(CurrentBasis.__init__.__code__.co_filename),
        Path(SurfaceForm.__init__.__code__.co_filename),
        Path(scalar_refinement_operator.__code__.co_filename),
    ]
    provenance.update({str(path): digest(path) for path in paths})
    print(
        "Verified same physical source",
        dict(relative_error=source_error, seconds=perf_counter() - started),
        flush=True,
    )
    rows, current_work, free_work = [], [], []
    sign = -1 if upper else 1
    for path, (saved, energy_report) in zip(args.work, inputs, strict=True):
        # Only the scalar basis is used by refinement. Reusing these
        # rings does not replace the energy observation's quadrature.
        auxiliary = SurfaceForm(
            physical.patch,
            physical.q,
            physical.dual,
            physical.normal,
            physical.weights,
            charts=physical.charts,
            intervals=energy_report["options"]["intervals"],
            m=m,
            degree=degree,
        )
        np.testing.assert_array_equal(auxiliary.shape, saved["shape"])
        Esource, indices = scalar_refinement_operator(physical, auxiliary, saved["free"])
        np.testing.assert_array_equal(indices, source_free)
        Efree, free = scalar_refinement_operator(scalar, auxiliary, saved["free"])
        coefficients = state[name + "_scalar"].reshape(-1)[free]
        total = Esource(tied) + sign * Efree(coefficients)
        saved_total = Esource(reference) + sign * Efree(coefficients)
        np.testing.assert_allclose(saved_total, saved["coefficients"][:, 0], rtol=1e-9, atol=2e-17)
        trace_error = float(
            np.linalg.norm(total - saved["coefficients"][:, 0]) / np.linalg.norm(total)
        )
        work = saved["work"][:, 0]
        source_work = Esource.adjoint()(work)
        on_current = source.adjoint()(source_work)
        on_free = sign * Efree.adjoint()(work)
        energy = float(total @ work)
        paired = float(state["amplitudes"] @ on_current + coefficients @ on_free)
        current_work.append(on_current)
        free_work.append(on_free)
        rows.append(
            dict(
                control=str(path),
                auxiliary_intervals=energy_report["options"]["intervals"],
                total_energy=energy,
                current_pairing=float(state["amplitudes"] @ on_current),
                free_scalar_pairing=float(coefficients @ on_free),
                source_duality_error=float(
                    abs(tied @ source_work - state["amplitudes"] @ on_current)
                ),
                relative_total_pairing_error=abs(energy - paired) / abs(energy),
                relative_trace_reconstruction_error=trace_error,
                relative_energy_pairing_change_from_source=float(
                    abs((total - saved_total) @ work) / abs(saved_total @ work)
                ),
                # Both scalar symbols are <= radius*A. This bounds
                # the recomputed trace difference in the self-energy
                # norm without interpreting a coefficient norm as B.
                relative_self_energy_error_bound=float(
                    np.sqrt(
                        (OUTER if upper else INNER)
                        * source_check["gradient_error_squared"]
                        / abs(saved_total @ work)
                    )
                ),
            )
        )
        print("Composed potential work", rows[-1], flush=True)
        del auxiliary
    for row, wc, wf in zip(rows, current_work, free_work, strict=True):
        row["current_work_change_to_last"] = float(
            np.linalg.norm(wc - current_work[-1]) / np.linalg.norm(current_work[-1])
        )
        row["free_scalar_work_change_to_last"] = float(
            np.linalg.norm(wf - free_work[-1]) / np.linalg.norm(free_work[-1])
        )
    for path, expected in provenance.items():
        if digest(Path(path)) != expected:
            raise ValueError("Changed audit source or input: " + path)
    arrays = args.output.with_suffix(".npz")
    np.savez_compressed(arrays, current_work=current_work, free_work=free_work)
    result = dict(
        scope=__doc__,
        state_sha256=report["sha256"],
        boundary=name,
        controls=rows,
        source_reconstruction_relative_error=source_error,
        source_check=source_check,
        provenance=provenance,
        sha256=digest(arrays),
        elapsed_seconds=perf_counter() - started,
        executed_source=Path(__file__).read_text(),
        full_model_accepted=False,
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
