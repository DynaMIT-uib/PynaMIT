"""Joint closed-FAC correction with the surface scalar eliminated.

Vary every closed FAC in the selected Legendre/Fourier space, including
the old modes, rather than correcting new modes with the old ones fixed.
For each trial alpha, the physical Schur action is

    -Delta psi = jr(alpha),             K_CF = grad psi,
    (n cross grad test, R(K_CF + n cross grad chi)) = 0,
    D alpha = (K_CF,test, R(K_CF + n cross grad chi)).

Source/gradient adjoints avoid storing a field for every current mode.
Fixed geometry and both scalar factors are prepared once. A positive
axisymmetric Poisson approximation is ONLY a preconditioner; the full
IGRF geometry, nonsymmetric load and original forcing define D.

Cap FACs, separating sheets and upper loads remain fixed in this
conditional stage. Their equations must still be checked afterwards;
this is not a complete coupled equilibrium or a dynamic validation.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from circuit_sheet_work import lower_source_rings
from closed_hodge_check import CHARTS
from closed_local_sources import labels_fourier
from current_preconditioning import current_preconditioner
from lower_surface_closure import lower_resistance
from lower_work_fields import digest
from numpy.polynomial.legendre import legvander
from scipy.sparse.linalg import LinearOperator, gmres
from scripts.tools.check_igrf_boundary_field import current_flux_density
from steady_check import INNER, igrf_snapshot, read_steady
from surface_form import SurfaceForm


def current_flux(amplitudes, polynomial, modes, measure):
    """Transport one alpha to opposite signed endpoint fluxes."""
    radial = (polynomial @ amplitudes.reshape(polynomial.shape[1], -1)).reshape(
        len(polynomial), modes.shape[1], -1
    )
    return measure[..., None] * np.einsum("qmf,vm->qvf", radial, modes, optimize=True)


def current_work(potential, polynomial, modes, measure):
    """Apply the exact adjoint of transported normal current flux."""
    angular = np.einsum("qvf,qv,vm->qmf", potential, measure, modes, optimize=True)
    return (polynomial.T @ angular.reshape(len(polynomial), -1)).reshape(
        polynomial.shape[1], modes.shape[1], -1
    )


def main():
    """Prepare, solve jointly, and retain independent check inputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--surface", type=Path, required=True)
    parser.add_argument("--current-degree", type=int, required=True)
    parser.add_argument("--longitude-degree", type=int, required=True)
    parser.add_argument("--tolerance", type=float, default=1e-8)
    parser.add_argument(
        "--iterations", type=int, default=10, help="GMRES restart cycles of 50 steps."
    )
    parser.add_argument(
        "--verify-response", type=Path, help="Compare a saved physical current response."
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if any(args.output.with_suffix(suffix).exists() for suffix in (".json", ".npz", ".parts")):
        parser.error("Preserve completed evidence; choose a fresh output.")
    surface = json.loads(args.surface.read_text())
    for path, sha in surface["provenance"].items():
        if digest(Path(path)) != sha:
            parser.error("Changed surface input: " + path)
    if digest(args.surface.with_suffix(".npz")) != surface["sha256"]:
        parser.error("Changed surface coefficients.")
    control_path = Path(surface["options"]["control"])
    control = json.loads(control_path.read_text())
    validation = Path(control["options"]["validation"])
    state_path = Path(json.loads(validation.read_text())["options"]["steady"])
    h, geometry, parent = read_steady(state_path)
    k, m, nv, order = rule = control["inverse_rule"]
    degree = control["inverse_degree"]
    ks, ms, ps = (surface["options"][name] for name in ("intervals", "longitude_degree", "degree"))
    if not (
        args.current_degree >= int(h["current_degree"])
        and int(h["current_longitude_degree"]) <= args.longitude_degree <= m
    ):
        parser.error("Retain all old closed FACs and resolve the new longitude modes.")
    source_path = control_path.with_suffix(".parts") / "source.npz"
    with np.load(source_path) as saved:
        baseline_source = saved["source_coefficients"][..., 1:]
    with np.load(args.surface.with_suffix(".npz")) as saved:
        baseline_scalar = saved["coefficients"]
    paths = [
        args.surface,
        args.surface.with_suffix(".npz"),
        control_path,
        source_path,
        validation,
        state_path,
        state_path.with_suffix(".json"),
        Path(parent["geometry"]),
        Path(__file__),
        Path(SurfaceForm.solve.__code__.co_filename),
        Path(current_preconditioner.__code__.co_filename),
        Path(lower_source_rings.__code__.co_filename),
        Path(lower_resistance.__code__.co_filename),
        Path(current_flux_density.__code__.co_filename),
        Path(labels_fourier.__code__.co_filename),
        Path(read_steady.__code__.co_filename),
        Path("experiments/igrf/surface_scalar.py"),
        Path("src/pynamit/simulation/electrodynamics/ionospheric_closure.py"),
        *(Path(path) for path in surface["provenance"] if Path(path).suffix == ".py"),
    ]
    if args.verify_response:
        paths += [args.verify_response, args.verify_response.with_suffix(".npz")]
    provenance = {str(path): digest(path) for path in paths}
    options = {
        name: str(value) if isinstance(value, Path) else value
        for name, value in vars(args).items()
    }
    options["degrees"] = list(range(args.current_degree + 1))
    started = perf_counter()
    trial = {
        key.removeprefix("trial_"): value for key, value in h.items() if key.startswith("trial_")
    }
    v = 2 * np.pi * np.arange(nv) / nv
    field, rows, loads, measures, polynomials = igrf_snapshot(), [], [], [], []
    for patch, chart in enumerate(CHARTS):
        region, leg = chart
        for a, wa, q, dual, W, table in lower_source_rings(trial, geometry, chart, k, nv, order):
            rows.append((patch, q, dual, table["points"] / INNER, W))
            loads.append(lower_resistance(field, table["points"]))
            measures.append(
                current_flux_density(
                    geometry[region]["boundaries"][INNER],
                    a,
                    v,
                    radial_degree=0,
                    longitude_degree=0,
                    cap_profile="bounded",
                )[:, 0]
                * ((1 - 2 * leg) * wa * 2 * np.pi / nv)
                if region == "closed"
                else np.zeros(nv)
            )
            polynomials.append(legvander(2 * np.sin(a) ** 2 - 1, args.current_degree)[0])
        print("Prepared physical chart", chart, perf_counter() - started, flush=True)
    patch, q, dual, normal, weights = (np.array([row[i] for row in rows]) for i in range(5))
    R, measure, polynomial = np.array(loads), np.array(measures), np.array(polynomials)
    del rows, loads, measures, polynomials
    source = SurfaceForm(
        patch, q, dual, normal, weights, charts=CHARTS, intervals=k, m=m, degree=degree
    )
    scalar = SurfaceForm(
        patch, q, dual, normal, weights, charts=CHARTS, intervals=ks, m=ms, degree=ps
    )
    source.factor()
    print("Factored source Poisson", perf_counter() - started, flush=True)
    scalar.factor(R, rotated=True)
    print("Factored lower closure", perf_counter() - started, flush=True)
    modes = labels_fourier(v, args.longitude_degree)

    def response(alpha):
        """Eliminate only the free scalar, not any current equation."""
        psi = source.solve(source.flux_work(current_flux(alpha, polynomial, modes, measure)))
        Kcf = source.gradient(psi)
        chi = scalar.solve(-scalar.gradient_work(R @ Kcf, rotated=True))
        E = R @ (Kcf + scalar.gradient(chi, rotated=True))
        return psi, chi, E

    def work(E):
        """Pair current work through the Poisson adjoint."""
        hodge = source.solve(source.gradient_work(E))
        return current_work(source.values(hodge), polynomial, modes, measure).ravel()

    reference_check = None
    shape = args.current_degree + 1, 2 * args.longitude_degree + 1
    if args.verify_response:
        reference = json.loads(args.verify_response.read_text())
        if digest(args.verify_response.with_suffix(".npz")) != reference["sha256"]:
            raise ValueError("Changed reference response arrays.")
        reference_width = 2 * reference["options"]["longitude_degree"] + 1
        column = min(2, reference_width - 1)
        alpha = np.zeros(shape)
        alpha[reference["options"]["degrees"][0], column] = 1
        psi, chi, _ = response(alpha)
        with np.load(args.verify_response.with_suffix(".npz")) as saved:
            old_source = saved["current_response_coefficients"][..., column]
            old_scalar = saved["scalar_response_coefficients"][..., column]
        reference_check = dict(
            source_coefficients_relative=float(
                np.linalg.norm(psi[..., 0] - old_source) / np.linalg.norm(old_source)
            ),
            scalar_coefficients_relative=float(
                np.linalg.norm(chi[..., 0] - old_scalar) / np.linalg.norm(old_scalar)
            ),
        )
        print("Cached/streaming physical response", reference_check, flush=True)
    K = source.gradient(baseline_source[..., :1])
    K += source.gradient(baseline_source[..., 1:], rotated=True)
    K += scalar.gradient(baseline_scalar[..., None], rotated=True)
    E = R @ K
    # Correct the scalar's quadrature-level residual before eliminating
    # it. This is the same linear equation, with the same source state.
    scalar_shift = scalar.solve(-scalar.gradient_work(E, rotated=True))
    E += R @ scalar.gradient(scalar_shift, rotated=True)
    forcing = work(E)
    del K, E
    normal_power = np.einsum("qvc,qvcd,qvd->qv", normal, R, normal)
    reference_resistance = float(
        np.sum(weights * (np.trace(R, axis1=-2, axis2=-1) - normal_power)) / (2 * weights.sum())
    )
    preconditioner, conditions = current_preconditioner(
        source, polynomial, measure, args.longitude_degree, reference_resistance
    )
    print(
        "Prepared joint current solve",
        dict(
            coordinates=forcing.size,
            preconditioner_condition=max(conditions),
            seconds=perf_counter() - started,
        ),
        flush=True,
    )
    history, actions = [], 0
    parts = args.output.with_suffix(".parts")
    parts.mkdir(exist_ok=False)
    (parts / "inputs.json").write_text(
        json.dumps(dict(provenance=provenance, options=options), indent=2) + "\n"
    )

    def action(alpha):
        nonlocal actions
        result = work(response(alpha)[2])
        actions += 1
        if actions % 10 == 0:
            print("Joint current actions", actions, perf_counter() - started, flush=True)
        return result

    def progress(residual):
        history.append(float(residual))
        (parts / "history.json").write_text(json.dumps(history) + "\n")

    operator = LinearOperator((forcing.size, forcing.size), matvec=action, dtype=float)
    alpha, info = gmres(
        operator,
        -forcing,
        M=preconditioner,
        rtol=args.tolerance,
        atol=0,
        restart=50,
        maxiter=args.iterations,
        callback=progress,
        callback_type="pr_norm",
    )
    psi, chi, electric = response(alpha)
    residual = work(electric) + forcing
    source_coefficients = baseline_source.copy()
    source_coefficients[..., 0] += psi[..., 0]
    scalar_coefficients = baseline_scalar + scalar_shift[..., 0] + chi[..., 0]
    charge = current_flux(alpha, polynomial, modes, measure)
    net, absolute = float(charge.sum()), float(np.abs(charge).sum())
    for path, sha in provenance.items():
        if digest(Path(path)) != sha:
            raise ValueError("Changed joint-solve input: " + path)
    np.savez_compressed(
        args.output.with_suffix(".npz"),
        amplitudes=alpha,
        source_coefficients=source_coefficients,
        scalar_coefficients=scalar_coefficients,
        forcing=forcing,
        residual=residual,
    )
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        complete_coupled_solve=False,
        all_selected_closed_currents_free=True,
        options=options,
        source_rule=rule,
        source_degree=degree,
        scalar_rule=[ks, ms, ps],
        solver_info=int(info),
        current_coordinates=forcing.size,
        current_actions=actions,
        current_relative_residual=float(np.linalg.norm(residual) / np.linalg.norm(forcing)),
        preconditioned_residual_history=history,
        preconditioner_conditions=conditions,
        reference_resistance=reference_resistance,
        reference_response_check=reference_check,
        net_current=net,
        absolute_current=absolute,
        provenance=provenance,
        sha256=digest(args.output.with_suffix(".npz")),
        elapsed_seconds=perf_counter() - started,
        executed_source=Path(__file__).read_text(),
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        "Completed joint closed-current control",
        dict(
            solver_info=info,
            current_relative_residual=result["current_relative_residual"],
            seconds=result["elapsed_seconds"],
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
