"""Re-solve a geometry-only endpoint-enriched subspace of fixed forms.

Retain all low closed polynomials, currents and upper coordinates.
--cap-degree optionally restricts both caps independently; otherwise
retain every cap coordinate.
The additional closed profiles are endpoint powers and logarithms with
their endpoint-interpolating line and retained low polynomials removed.
They are projected into the parent's closed polynomial space, not
claimed as exact singular profiles or fitted to the computed trajectory.
The parent can itself be compact; its saved embedding must contain
the requested trial space. Expand results back into those same parent
coordinates for independent field evaluation.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis
from kompe.math import backend_context
from scipy.linalg import cholesky, solve, solve_triangular
from scipy.sparse import block_diag, eye
from scripts.tools.check_mage_startup import held_startup
from scripts.tools.check_regional_traces import closed_endpoint_embedding

from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis


def main():
    """Restrict physical forms, re-solve, and independently audit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assembly", type=Path)
    parser.add_argument("forms", type=Path)
    parser.add_argument("--base-degree", type=int, default=384)
    parser.add_argument("--profile-pairs", type=int, choices=(2, 5), default=5)
    parser.add_argument("--cap-degree", type=int)
    parser.add_argument("--offsets", type=float, nargs="+", default=[0, 0.001, 0.01, 0.1, 0.5])
    parser.add_argument("--prefix", type=Path, required=True)
    args = parser.parse_args()
    assembly, forms = args.assembly, args.forms
    started = perf_counter()
    with np.load(assembly) as saved:
        meta = json.loads(str(saved["assembly_metadata_json"]))
        if meta["settings"].get("closed_coordinates", "integrated") != "integrated":
            raise NotImplementedError(
                "Polynomial endpoint embeddings require integrated closed coordinates."
            )
        inputs = {name: saved[name] for name in saved.files if name.startswith("input/")}
        time0 = saved["times"][:1]
        parent_embedding = saved["closed_embedding"] if "closed_embedding" in saved else None
        key = str(meta["settings"]["inner_degree"]) + "/"
        saved_traces = (saved[key + "Pu"], saved[key + "Pv"])
    initialization = meta.get("initialization", "reference-equilibrium")
    if initialization not in ("own-equilibrium", "reference-equilibrium"):
        raise ValueError("Unknown checkpoint initialization.")
    with np.load(forms) as cache:
        H, Pu, Pv, F = (cache[name] for name in ("H", "Pu", "Pv", "F"))
        work = [[cache[f"W{i}/{m}"] for m in range(meta["longitude_order"] + 1)] for i in range(2)]
        checksums = json.loads(str(cache["source_checksums_json"]))
        form_settings = json.loads(str(cache["settings"]))
        if json.loads(str(cache.get("current_reconstruction", "{}"))) != meta.get(
            "current_reconstruction", {}
        ):
            raise ValueError("The forms and checkpoint must use the same current reconstruction.")
        method = meta.get("current_reconstruction", {"method": "harmonic"})["method"]
        if str(cache.get("current_boundary_field", method)) != meta.get(
            "current_boundary_field", method
        ):
            raise ValueError("The forms and checkpoint must use the same current boundary field.")
        if form_settings.get("energy_array") is not None:
            raise ValueError("Reassemble forms made with an unlabelled energy override.")
        if "boundary_source_order" not in cache or int(cache["boundary_source_order"]) != meta.get(
            "boundary_source_order", meta["current_source_order"]
        ):
            raise ValueError("Reassemble cached forms with the declared boundary source order.")
    if checksums != meta["regional_refinement"]["source_sha256"]:
        raise ValueError("The forms must belong to the supplied assembly.")
    if any(
        not np.array_equal(trace, saved)
        for trace, saved in zip((Pu, Pv), saved_traces, strict=True)
    ):
        raise ValueError("The forms and checkpoint must use the same potential coordinates.")
    if (
        form_settings["energy_order"] != meta["regional_refinement"]["energy_order"]
        or form_settings["work_order"] != meta["regional_refinement"]["lower_work_order"]
    ):
        raise ValueError("The forms and checkpoint must use the same energy and work quadratures.")
    with np.load(form_settings["parent"]) as source:
        conductances = json.loads(str(source["assembly_metadata_json"]))["sheet_conductance_S"]
    if form_settings.get("response_conductance") is not None:
        conductances["response"] = form_settings["response_conductance"]
    if {k: v for k, v in conductances.items() if k != "meaning"} != {
        k: v for k, v in meta["sheet_conductance_S"].items() if k != "meaning"
    }:
        raise ValueError("The forms and checkpoint must use the same sheet conductances.")
    s, native = meta["settings"], meta["native"]
    if (
        s["trace_space"] != "regional"
        or s["outer_trace_space"] != "equatorial"
        or s["conductance_contrast"][1] != 0
        or s["enforce_footprint_continuity"]
    ):
        raise NotImplementedError("Use unconstrained regional traces and axisymmetric loads.")
    D, C, m = s["inner_degree"], s["cap_degree"], meta["longitude_order"]
    cap_degree = C if args.cap_degree is None else args.cap_degree
    if not 0 <= cap_degree <= C:
        parser.error("The requested cap degree must lie between zero and the parent's degree.")
    a, R, M = (native[k] for k in ("inner_radius_m", "outer_radius_m", "dipole_moment_T_m3"))
    currents = DipoleCurrentBasis(
        meta["current_degree"], m, inner_radius=a, outer_radius=R, dipole_moment=M
    )
    orders = np.asarray(currents.orders)
    embedding = np.asarray(currents.embedding.to_matrix())
    raw_phase = np.broadcast_to(orders[None, :, None], currents.raw_shape).ravel()
    current_phase = raw_phase[np.argmax(abs(embedding), axis=0)]
    assert not np.any(embedding * (raw_phase[:, None] != current_phase))
    phases = np.r_[np.arange(m + 1), -np.arange(1, m + 1)]
    grazing = np.r_[np.arange(s["grazing_order"] + 1), -np.arange(1, s["grazing_order"] + 1)]
    outer = SHBasis(s["outer_degree"], m)
    v_phase = np.r_[outer.cosine_order.ravel(), -outer.sine_order.ravel(), np.repeat(phases, 2)]
    u_phase = np.concatenate(
        [
            np.full(
                (D + 1 if parent_embedding is None else parent_embedding.shape[1])
                + 2 * (C + 1)
                + (1 if phase == 0 else 2),
                phase,
            )
            for phase in phases
        ]
    )
    labels = abs(np.r_[u_phase, current_phase, orders, grazing, v_phase])
    assert labels.size == H.shape[0]
    blocks = [np.flatnonzero(labels == phase) for phase in range(m + 1)]
    profiles = [(1.0, True), (1.5, False), (2.0, True), (2.5, False), (3.0, True)][
        : args.profile_pairs
    ]
    closed_embedding, Rfactor = closed_endpoint_embedding(
        D, args.base_degree, profile_pairs=args.profile_pairs
    )
    closed_map = np.asarray(closed_embedding)
    nesting_error = 0.0
    if parent_embedding is not None:
        # Both embeddings have orthonormal columns in the full closed
        # polynomial coordinates. Restrict forms, not a solved history.
        closed_map = parent_embedding.T @ closed_map
        nesting_error = float(np.linalg.norm(parent_embedding @ closed_map - closed_embedding))
        if nesting_error > 1e-10 * np.linalg.norm(closed_embedding):
            raise ValueError("The requested closed trial space must lie in the parent space.")
    potential_map = block_diag(
        [
            block_diag(
                (
                    eye(1 if phase == 0 else 2),
                    closed_map,
                    eye(C + 1, cap_degree + 1),
                    eye(C + 1, cap_degree + 1),
                )
            )
            for phase in phases
        ],
        format="csr",
    )
    T = block_diag((potential_map, eye(H.shape[0] - u_phase.size)), format="csr")
    trial_phase = np.r_[
        np.concatenate(
            [
                np.full(
                    closed_map.shape[1] + 2 * (cap_degree + 1) + (1 if phase == 0 else 2), phase
                )
                for phase in phases
            ]
        ),
        current_phase,
        orders,
        grazing,
        v_phase,
    ]
    print("Profile R condition", np.linalg.cond(Rfactor), "diagonal", np.diag(Rfactor), flush=True)
    offsets = np.asarray(args.offsets)
    if (
        not np.isfinite(offsets).all()
        or offsets[0] != 0
        or np.any(np.diff(offsets) <= 0)
        or offsets[-1] > np.diff(inputs["input/time_seconds"][:2])[0]
    ):
        parser.error("Offsets must increase from zero within the first held-input interval.")
    output = [np.empty((H.shape[0], len(offsets), 2)) for _ in range(4)]
    initial = np.empty((H.shape[0], 2))
    sizes, algebraic_residuals = [], []
    for phase, ids in enumerate(blocks):
        selected = np.flatnonzero(abs(trial_phase) == phase)
        E = T[ids][:, selected].toarray()
        metric = E.T @ H[np.ix_(ids, ids)] @ E
        L = cholesky(metric, lower=True)
        generators, reduced_work = [], []
        for row in work:
            W = E.T @ row[phase] @ E
            reduced_work.append(W)
            left = solve_triangular(L, W, lower=True)
            generators.append(solve_triangular(L, left.T, lower=True).T)
        drive = solve_triangular(L, E.T @ F[ids, 0], lower=True)
        z0 = solve(generators[0], -drive)
        z1 = solve(generators[1], -drive) if initialization == "own-equilibrium" else z0
        A = np.stack([solve_triangular(L.T, G @ L.T, lower=False) for G in generators])
        forcing = solve_triangular(L.T, drive, lower=False)
        init = np.column_stack([solve_triangular(L.T, value, lower=False) for value in (z0, z1)])
        result = held_startup(A, metric, forcing, init, offsets)
        # Verify the integrated equations in the actual trial space.
        # This is an algebraic check, not an independent PDE residual.
        residuals = []
        for load, W in enumerate(reduced_work):
            magnetic = metric @ result[2][:, 1:, load]
            boundary = W @ result[3][:, 1:, load]
            incoming = (E.T @ F[ids, 0])[:, None] * offsets[None, 1:]
            scale = (
                np.linalg.norm(magnetic, axis=0)
                + np.linalg.norm(boundary, axis=0)
                + np.linalg.norm(incoming, axis=0)
            )
            residuals.append(
                dict(
                    residual_norm=np.linalg.norm(magnetic - boundary - incoming, axis=0).tolist(),
                    physical_term_norm=scale.tolist(),
                    units="J/T",
                )
            )
        algebraic_residuals.append(residuals)
        initial[ids] = E @ init
        for target, value in zip(output, result, strict=True):
            target[ids] = (E @ value.reshape(E.shape[1], -1)).reshape(len(ids), len(offsets), 2)
        sizes.append(E.shape[1])
        print(
            "Solved",
            phase,
            "coordinates",
            E.shape[1],
            "seconds",
            perf_counter() - started,
            flush=True,
        )
    with forms.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    meta["closed_endpoint_trial"] = dict(
        forms=str(forms),
        forms_sha256=digest,
        base_degree=args.base_degree,
        cap_degree=cap_degree,
        profiles=profiles,
        projection_degree=D,
        profile_condition=float(np.linalg.cond(Rfactor)),
        integrated_algebraic_residual_by_phase_load_time=algebraic_residuals,
        offsets_seconds=offsets.tolist(),
        solved_coordinates=sum(sizes),
        expanded_coordinates=len(labels),
        parent_embedding_residual=nesting_error,
        meaning="Congruence of fixed H,W,F onto a geometry-only closed/cap subspace. All current/upper coordinates retained. No trajectory fitting, singular-value truncation, damping or changed equations.",
        driver=str(Path(__file__).resolve()),
    )
    metadata = json.dumps(meta)
    key = f"{D}/"
    # The continuation arrays contain entire zero Fourier blocks.
    # Lossless compression avoids duplicating gigabytes for each trial.
    np.savez_compressed(
        str(args.prefix) + "-checkpoint.npz",
        assembly_metadata_json=metadata,
        checkpoint_kind="startup-only",
        times=time0,
        **inputs,
        **({"closed_embedding": parent_embedding} if parent_embedding is not None else {}),
        **{
            key + "Pu": Pu,
            key + "Pv": Pv,
            key + "reference": initial[:, :1],
            key + "response": initial[:, 1:],
        },
    )
    np.savez(
        str(args.prefix) + "-startup.npz",
        source_metadata_json=metadata,
        initial=initial,
        offsets=offsets,
        **dict(zip(("states", "rates", "changes", "integrals"), output, strict=True)),
    )
    print("Saved", args.prefix, "seconds", perf_counter() - started, flush=True)


if __name__ == "__main__":
    with backend_context("numpy"):
        main()
