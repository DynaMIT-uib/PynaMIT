"""Measure new-current independence in the physical dissipation norm.

The projection uses EVERY old potential, FAC and sheet coordinate,
including its upper-boundary load, not just the lower potential block.
G=sym(D) includes lower Pedersen and upper passive-load dissipation;
the nonsymmetric Hall Schur complement is a different object.
No singular value is removed,
and no state or operator is modified. Source errors must be compared
with the small independent load, not only with the raw source norm.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve, lu_factor, lu_solve, solve_triangular


def residual_dual_norm(D, residual, indices, state):
    """Measure all combinations of tested loads, not separate columns.

    With G=sym(D), the work residual has squared dual norm r.T G^-1 r.
    Restrict G to the tested subspace and normalize by the reference
    dissipation. Diagonal equilibration is invertible; no weak direction
    is removed. Return the normalized norm and its Riesz coefficients.
    This diagnoses retained-work error, not untested physical equations.
    """
    G = D[np.ix_(indices, indices)]
    G = (G + G.T) / 2
    scale = np.sqrt(np.diag(G))
    factor = cho_factor(G / scale[:, None] / scale, lower=True)
    dual = solve_triangular(factor[0], residual / scale, lower=True)
    coefficients = cho_solve(factor, residual / scale) / scale
    power = float(state @ D @ state)
    if power <= 0:
        raise ValueError("Normalize work errors by positive reference dissipation.")
    return float(np.linalg.norm(dual) / np.sqrt(power)), coefficients


def current_complement_metrics(D, f, state, parent_state):
    """Project new loads off the full old space, without a cutoff.

    For test amplitudes v, its independent load has coordinates
    (-X v,v), X=G_old^-1 G_cross. Its physical squared norm is v^T S v,
    S=G_new-G_cross^T X. The dual work residual is the residual of the
    old solution against this independent test family, normalized by
    the old solution's dissipation. It is not a pointwise field error.
    """
    old = len(parent_state)
    G = (D + D.T) / 2
    Go, cross, Gn = G[:old, :old], G[:old, old:], G[old:, old:]
    old_factor = cho_factor(Go, lower=True)
    X = cho_solve(old_factor, cross)
    S = Gn - cross.T @ X
    factor = cho_factor(S, lower=True)
    scale = np.sqrt(np.diag(Gn))
    eigenvalues = np.linalg.eigvalsh(S / scale[:, None] / scale[None, :])
    parent_residual = D[:old, :old] @ parent_state + f[:old]
    new_residual = D[old:, :old] @ parent_state + f[old:]
    residual = new_residual - X.T @ parent_residual
    old_work = float(parent_state @ Go @ parent_state)
    if old_work <= 0:
        raise ValueError("The reference must have positive physical dissipation.")
    # Use the Cholesky factor directly; do not clip a negative norm.
    dual = np.linalg.norm(solve_triangular(factor[0], residual, lower=True)) / np.sqrt(old_work)
    change = state - np.r_[parent_state, np.zeros(len(state) - old)]
    # Independently solve by nonsymmetric block elimination. Coefficient
    # differences alone can exaggerate changes in overlapping bases;
    # measure the resulting load in the positive dissipation norm.
    response = lu_solve(lu_factor(D[:old, :old]), np.c_[D[:old, old:], -f[:old]])
    schur = D[old:, old:] - D[old:, :old] @ response[:, :-1]
    added = np.linalg.solve(schur, -f[old:] - D[old:, :old] @ response[:, -1])
    independent = np.r_[response[:, -1] - response[:, :-1] @ added, added]
    delta = independent - state
    load_change = np.hypot(
        np.linalg.norm(np.tril(old_factor[0]).T @ (delta[:old] + X @ delta[old:])),
        np.linalg.norm(np.tril(factor[0]).T @ delta[old:]),
    ) / np.sqrt(state @ G @ state)
    return dict(
        old_coordinate_count=old,
        added_coordinate_count=len(state) - old,
        projection_scope="all retained lower/upper potentials, FACs and sheets",
        normalized_complement_eigenvalues=eigenvalues.tolist(),
        independent_squared_norm_fraction=(np.diag(S) / np.diag(Gn)).tolist(),
        projection_relative_residual=float(np.linalg.norm(Go @ X - cross) / np.linalg.norm(cross)),
        old_state_new_test_work=new_residual.tolist(),
        old_state_complement_test_work=residual.tolist(),
        old_state_complement_dual_relative_work=float(dual),
        old_dissipation=old_work,
        new_dissipation=float(state @ G @ state),
        physical_field_change_dissipation=float(change @ G @ change),
        added_self_dissipation=float(state[old:] @ Gn @ state[old:]),
        added_coefficient_norm=float(np.linalg.norm(state[old:])),
        retained_coefficient_change_norm=float(np.linalg.norm(change[:old])),
        algebraic_steady_residual_norm=float(np.linalg.norm(D @ state + f)),
        forcing_norm=float(np.linalg.norm(f)),
        nonsymmetric_schur_condition=float(np.linalg.cond(schur)),
        independent_block_solve_coefficient_difference=float(
            np.linalg.norm(delta) / np.linalg.norm(state)
        ),
        independent_block_solve_load_difference=float(load_change),
        independent_block_solve_relative_residual=float(
            np.linalg.norm(D @ independent + f) / np.linalg.norm(f)
        ),
    )


def main():
    """Check one enrichment, or compare two with the same parent."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--parent", type=Path, help="Explicit retained trial for a single-state diagnostic."
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite diagnostic evidence.")
    if len(args.steady) not in (1, 2) or (len(args.steady) == 1 and args.parent is None):
        parser.error("Use two enriched states, or one state with an explicit --parent.")
    rows, systems, provenance = [], [], {}
    parent_path = None
    for path in args.steady:
        report = json.loads(path.with_suffix(".json").read_text())
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != report["sha256"]:
            parser.error(f"Changed steady artifact: {path}")
        reference = args.parent if args.parent is not None else Path(report["options"]["steady"])
        if parent_path is None:
            parent_path = reference
            parent_hash = hashlib.sha256(reference.read_bytes()).hexdigest()
            with np.load(reference) as saved:
                parent_D, parent_f, parent_state = saved["D"], saved["f"], saved["steady"]
        if reference != parent_path or (
            args.parent is None and report["parent_steady_sha256"] != parent_hash
        ):
            parser.error("Both solves must enrich the same retained problem.")
        with np.load(path) as saved:
            D, f, state = saved["D"], saved["f"], saved["steady"]
            if args.parent is not None:
                parent_report = json.loads(reference.with_suffix(".json").read_text())
                if (
                    parent_report["sha256"] != parent_hash
                    or parent_report["geometry"] != report["geometry"]
                ):
                    parser.error(
                        "The retained state must be unchanged and share the same geometry."
                    )
                with np.load(reference) as retained:
                    for key in retained.files:
                        if key.startswith("trial_") or key in (
                            "current_amplitudes",
                            "coordinates",
                            "lifting",
                        ):
                            np.testing.assert_array_equal(saved[key], retained[key])
        old = len(parent_state)
        np.testing.assert_array_equal(D[:old, :old], parent_D)
        np.testing.assert_array_equal(f[:old], parent_f)
        rows.append(
            dict(steady=str(path), **current_complement_metrics(D, f, state, parent_state))
        )
        systems.append((D, state))
        provenance[str(path)] = digest
        provenance[str(path.with_suffix(".json"))] = hashlib.sha256(
            path.with_suffix(".json").read_bytes()
        ).hexdigest()
    comparison = None
    if len(systems) == 2:
        (D0, a0), (D1, a1) = systems
        if D0.shape != D1.shape:
            parser.error("Compare the same added coordinate family at two numerical resolutions.")
        old = len(parent_state)
        change = a1 - a0
        comparison = dict(
            retained_coefficient_change_norm=float(np.linalg.norm(change[:old])),
            added_coefficient_change_norm=float(np.linalg.norm(change[old:])),
            physical_field_change_dissipation_using_second_matrix=float(change @ D1 @ change),
            relative_new_block_change=float(
                np.linalg.norm(D1[old:, old:] - D0[old:, old:]) / np.linalg.norm(D1[old:, old:])
            ),
            relative_cross_work_change=float(
                np.linalg.norm(D1[:old, old:] - D0[:old, old:]) / np.linalg.norm(D1[:old, old:])
            ),
            relative_reverse_work_change=float(
                np.linalg.norm(D1[old:, :old] - D0[old:, :old]) / np.linalg.norm(D1[old:, :old])
            ),
        )
    provenance[str(parent_path)] = parent_hash
    provenance[str(Path(__file__))] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        caveat=(
            "The cross-run field-change norm uses the second matrix for both coefficient "
            "vectors. It excludes any source-representation change between the runs."
            if comparison is not None
            else "This checks the assembled linear solve and physical dissipation norm, "
            "not independent boundary equations or magnetic energy."
        ),
        options={
            "steady": [str(p) for p in args.steady],
            "parent": str(parent_path),
            "output": str(args.output),
        },
        provenance=provenance,
        rows=rows,
        comparison=comparison,
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Saved independent-current diagnostic", args.output, flush=True)


if __name__ == "__main__":
    main()
