"""Benchmark the full-current shell energy, not an 18-direction matrix.

Prepare F* L^-1 F in all physical current coordinates and compare its
action with saved independent shell controls. Check every returned
current-work component through random full-space adjoint pairings,
and integrate physical gradients separately. These are component
checks; no free boundary scalar is removed and no dynamic trajectory
is accepted here. Prepared array sizes exclude Python/solver workspace.
"""

import argparse
import gc
import hashlib
import json
import types
import weakref
from pathlib import Path
from time import perf_counter

import numpy as np
from current_basis import CurrentBasis
from kompe.math import LinearMap
from scipy.sparse import issparse
from scipy.sparse.linalg import LinearOperator
from scripts.tools.check_igrf_tube_field import load_tube_geometry
from shell_current import shell_toroidal_form
from surface_form import poisson_inverse


def source_array_bytes(source):
    """Count numerical buffers, including shared profiles, once."""
    form = source.form
    arrays = [
        form.patch,
        form.q,
        form.dual,
        form.normal,
        form.weights,
        form.V,
        form.Vv,
        form.B,
        form.Bq,
        form.fixed,
        *(array for basis in form.bases for array in (basis.t, basis.c)),
        source.mass,
        source.net_source,
    ]
    arrays += [value for term in (*source.volume, *source.lines) for value in term]
    owners = {}
    for value in arrays:
        buffers = (value.data, value.indices, value.indptr) if issparse(value) else (value,)
        for array in buffers:
            if not isinstance(array, np.ndarray):
                continue
            while isinstance(array.base, np.ndarray):
                array = array.base
            owners[id(array)] = array.nbytes
    return sum(owners.values())


def operator_array_bytes(operator):
    """Inspect retained numerical arrays, not module globals."""
    pending, seen, owners = [operator], set(), {}
    while pending:
        value = pending.pop()
        if id(value) in seen:
            continue
        seen.add(id(value))
        if isinstance(value, np.ndarray):
            while isinstance(value.base, np.ndarray):
                value = value.base
            owners[id(value)] = value.nbytes
        elif issparse(value):
            pending.extend((value.data, value.indices, value.indptr))
        elif isinstance(value, (LinearMap, LinearOperator)):
            pending.extend(vars(value).values())
        elif isinstance(value, types.FunctionType):
            pending.extend(cell.cell_contents for cell in value.__closure__ or ())
            pending.extend(value.__defaults__ or ())
            pending.extend((value.__kwdefaults__ or {}).values())
        elif isinstance(value, types.MethodType):
            pending.append(value.__self__)
        elif isinstance(value, dict):
            pending.extend(value.values())
        elif isinstance(value, (tuple, list)):
            pending.extend(value)
    return sum(owners.values())


def main():
    """Use unchanged geometry, currents and completed shell controls."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--operator-reference", type=Path)
    parser.add_argument("--indices", type=int, nargs="+")
    parser.add_argument("--integrate", action="store_true")
    parser.add_argument("--probes", type=int, nargs="+", default=[17, 3, 10])
    parser.add_argument("--rtol", type=float, default=1e-11)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".parts").exists():
        parser.error("Preserve existing evidence; choose a new output.")
    parts = args.output.with_suffix(".parts")
    parts.mkdir()
    provenance = {}

    def checked(path, expected=None):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if expected is not None and digest != expected:
            raise ValueError("Changed validation input: " + str(path))
        provenance[str(path)] = digest

    reference = json.loads(args.reference.read_text())
    original_path = Path(reference["options"]["reference"])
    original = json.loads(original_path.read_text())
    state_path = Path(original["options"]["solve"])
    state = json.loads(state_path.read_text())
    geometry_path = Path(state["geometry"])
    checked(args.reference)
    checked(original_path, reference["provenance"][str(original_path)])
    checked(state_path, original["provenance"][str(state_path)])
    checked(geometry_path, state["provenance"][str(geometry_path)])
    checked(args.reference.with_suffix(".npz"), reference["sha256"])
    with np.load(args.reference.with_suffix(".npz")) as saved:
        amplitudes = saved["amplitudes"]
        reference_grams = saved["grams"]
        reference_gap = saved["gap_gram"] if args.integrate else None
    indices = args.indices
    if args.integrate:
        complete = list(range(len(reference_grams)))
        if indices is not None and indices != complete:
            parser.error("Whole-gap work requires every reference shell, in order.")
        if reference["radial_weights"] is None:
            parser.error("Whole-gap work requires a radial-integration reference.")
        indices = complete
    elif indices is None:
        indices = [0, 64, 127]
    geometry = load_tube_geometry(geometry_path)
    current = CurrentBasis(geometry, **original["current_basis"])
    coordinates = current.coordinates()
    rng = np.random.default_rng(3741)
    probe = rng.normal(size=current.count) / np.sqrt(current.count)
    selected = amplitudes[:, args.probes]
    # This fourth direction is not restricted to the saved 18 probes.
    values = np.column_stack((selected, probe))
    previous = None
    if args.operator_reference is not None:
        checked(args.operator_reference)
        previous = json.loads(args.operator_reference.read_text())
        if previous["state_sha256"] != reference["state_sha256"]:
            raise ValueError("Compare the same physical state and coordinates.")
    for path in (
        Path(__file__),
        Path(shell_toroidal_form.__code__.co_filename),
        Path(poisson_inverse.__code__.co_filename),
        Path(CurrentBasis.__init__.__code__.co_filename),
        Path(__file__).parent / "boundary_current.py",
        Path("scripts/tools/check_igrf_tube_field.py"),
    ):
        checked(path)
    started, rows, gap_forms = perf_counter(), [], []
    gap_work, gap_physical = np.zeros_like(values), np.zeros((values.shape[1],) * 2)
    rule = tuple(reference["options"][key] for key in ("intervals", "m", "longitudes", "order"))
    for index in indices:
        radius = reference["results"][index]["radius"]
        before = perf_counter()
        energy, source = shell_toroidal_form(
            geometry, coordinates, radius, rule, poisson_rtol=args.rtol
        )
        preparation = perf_counter() - before
        form = source.form
        before = perf_counter()
        operator_work = energy(values)
        operator_seconds = perf_counter() - before
        # Independent physical-field check, not another cached mass.
        inverse, storage = poisson_inverse(source.form, rtol=args.rtol)
        before = perf_counter()
        rhs, charge = source.source_rhs(values)
        rhs = rhs[..., : values.shape[1]]
        source_seconds = perf_counter() - before
        before = perf_counter()
        potential = inverse(rhs)
        inverse_seconds = perf_counter() - before
        before = perf_counter()
        work = source.source_adjoint(np.concatenate((potential, np.zeros_like(potential)), -1))
        adjoint_seconds = perf_counter() - before
        actual = amplitudes.T @ work[:, : len(args.probes)]
        exact = reference_grams[index][:, args.probes]
        scale = np.sqrt(np.diag(reference_grams[index]))
        reference_error = np.max(abs((actual - exact) / scale[:, None] / scale[args.probes]))
        gram = values.T @ work
        before = perf_counter()
        gradient = form.gradient(potential)
        physical = np.einsum("qvcf,qvcg,qv->fg", gradient, gradient, form.weights, optimize=True)
        applied = form.gradient_work(gradient).reshape(-1, len(values.T))
        loads = rhs.reshape(applied.shape).copy()
        applied[form.fixed], loads[form.fixed] = 0, 0
        residual = np.linalg.norm(applied - loads, axis=0) / np.linalg.norm(loads, axis=0)
        physical_seconds = perf_counter() - before
        energy_scale = np.sqrt(np.diag(physical))
        source_pairing = np.einsum("abf,abg->fg", rhs.conj(), potential)
        before = perf_counter()
        combination = values @ np.array([*np.linspace(0.3, 0.7, len(args.probes)), -0.2])
        combo_rhs = source.source_rhs(combination)[0][..., :1]
        combo_potential = inverse(combo_rhs)
        combo_work = source.source_adjoint(
            np.concatenate((combo_potential, np.zeros_like(combo_potential)), -1)
        )[:, 0]
        expected_work = work @ np.array([*np.linspace(0.3, 0.7, len(args.probes)), -0.2])
        combination_seconds = perf_counter() - before
        row = dict(
            index=index,
            radius=radius,
            current_count=current.count,
            scalar_shape=form.shape,
            preparation_seconds=preparation,
            operator_seconds=operator_seconds,
            source_seconds=source_seconds,
            inverse_seconds=inverse_seconds,
            adjoint_seconds=adjoint_seconds,
            combination_seconds=combination_seconds,
            physical_check_seconds=physical_seconds,
            source_array_bytes=source_array_bytes(source),
            inverse_storage=storage,
            prepared_array_bytes=source_array_bytes(source) + sum(storage.values()),
            retained_operator_array_bytes=operator_array_bytes(energy),
            direct_factor_allocated=hasattr(form, "factorization"),
            saved_control_scaled_error=float(reference_error),
            source_adjoint_scaled_error=float(
                np.max(abs((gram - source_pairing) / energy_scale[:, None] / energy_scale))
            ),
            physical_energy_scaled_error=float(
                np.max(abs((gram - physical) / energy_scale[:, None] / energy_scale))
            ),
            reciprocal_scaled_error=float(
                np.max(abs((gram - gram.T) / energy_scale[:, None] / energy_scale))
            ),
            combined_work_relative_error=float(
                np.linalg.norm(combo_work - expected_work) / np.linalg.norm(expected_work)
            ),
            explicit_composition_relative_error=float(
                np.linalg.norm(operator_work - work) / np.linalg.norm(work)
            ),
            recomputed_poisson_residuals=residual.tolist(),
            charge=charge.tolist(),
        )
        if previous is not None:
            previous_row = next(r for r in previous["results"] if r["index"] == index)
            if previous_row["radius"] != radius:
                raise ValueError("Compare identical physical shell radii.")
            old_path = args.operator_reference.with_suffix(".parts") / f"shell-{index:03d}.npz"
            checked(old_path, previous_row["sha256"])
            with np.load(old_path) as old:
                np.testing.assert_array_equal(old["values"], values)
                errors = np.linalg.norm(work - old["work"], axis=0)
                row["previous_full_work_relative_errors"] = (
                    errors / np.linalg.norm(old["work"], axis=0)
                ).tolist()
        references = [weakref.ref(x) for x in (source, form, form.dual, form.normal)]
        del source, inverse, form, rhs, potential, gradient, applied, loads
        gc.collect()
        row["preparation_geometry_released"] = all(ref() is None for ref in references)
        if not row["preparation_geometry_released"]:
            raise AssertionError("The repeated operator still retains preparation geometry.")
        before = perf_counter()
        after = energy(values[:, 0])
        row["geometry_free_single_action_seconds"] = perf_counter() - before
        row["geometry_free_action_relative_error"] = float(
            np.linalg.norm(after - operator_work[:, 0]) / np.linalg.norm(operator_work[:, 0])
        )
        path = parts / f"shell-{index:03d}.npz"
        np.savez_compressed(
            path,
            work=work,
            gram=gram,
            physical=physical,
            values=values,
            combination_work=combo_work,
            control_pairings=actual,
        )
        row["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        path.with_suffix(".json").write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
        rows.append(row)
        print(json.dumps(row), flush=True)
        if args.integrate:
            weight = reference["radial_weights"][index]
            gap_forms.append(weight * energy)
            gap_work += weight * operator_work
            gap_physical += weight * physical
        del energy
    integrated = None
    if args.integrate:
        # The standard LinearMap sum keeps every mixed current term;
        # no matrix of only the tested directions is used as an action.
        gap = sum(gap_forms[1:], gap_forms[0])
        before = perf_counter()
        actual_work = gap(values)
        elapsed = perf_counter() - before
        observed = amplitudes.T @ actual_work[:, : len(args.probes)]
        reference_scale = np.sqrt(np.diag(reference_gap))
        gram = values.T @ actual_work
        scale = np.sqrt(np.diag(gap_physical))
        integrated = dict(
            radial_order=len(gap_forms),
            current_count=current.count,
            retained_operator_array_bytes=operator_array_bytes(gap),
            action_seconds=elapsed,
            repeated_work_relative_error=float(
                np.linalg.norm(actual_work - gap_work) / np.linalg.norm(gap_work)
            ),
            saved_control_scaled_error=float(
                np.max(
                    abs(
                        (observed - reference_gap[:, args.probes])
                        / reference_scale[:, None]
                        / reference_scale[args.probes]
                    )
                )
            ),
            physical_energy_scaled_error=float(
                np.max(abs((gram - gap_physical) / scale[:, None] / scale))
            ),
            reciprocity_scaled_error=float(np.max(abs((gram - gram.T) / scale[:, None] / scale))),
            complete_current_energy=False,
            scope="Full toroidal sector only, at the reference radial rule. Eight-shell checks are composition controls, not adoption of that coarse quadrature for dynamics.",
        )
        path = parts / "gap.npz"
        np.savez_compressed(
            path, work=actual_work, gram=gram, physical=gap_physical, values=values
        )
        integrated["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        print("Whole-gap action", json.dumps(integrated), flush=True)
    for path, digest in provenance.copy().items():
        checked(Path(path), digest)
    report = dict(
        scope=__doc__,
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        provenance=provenance,
        state_sha256=reference["state_sha256"],
        selected_probes=[reference["probes"][i] for i in args.probes],
        results=rows,
        integrated=integrated,
        elapsed_seconds=perf_counter() - started,
        full_model_accepted=False,
        executed_source=Path(__file__).read_text(),
    )
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
