"""Restore bounded cap-potential freedom without changing the FAC space.

The interface condition fixes the 1/t coefficient, not every coefficient
of P_p(2t-1)/t. Differences [P_p(2t-1)-(-1)^p]/t are bounded at t=0.
These potential fields add no FAC and preserve the imposed leading
transmission condition. Their existing magnetic maps can be reused.
Refine their Green energy pairing as well as the lower work; never
repair a nonpositive quadrature matrix by shifting its eigenvalues.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis
from kompe.math import backend_context
from scripts.tools.check_igrf_boundary_work import lower_loads
from scripts.tools.check_igrf_loaded import trajectory
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import (
    boundary_electric,
    differential_checks,
    energy_check,
    potential_field_array,
)
from scripts.tools.check_igrf_tube_field import tube_jacobian


def cap_residue_lifting(amplitudes):
    """Choose the cap potential's bounded part without altering FAC.

    Input axes are (leg, Legendre degree, Fourier mode, ...). Only
    r(v)=sum_p (-1)^p amplitudes_p(v) is fixed by the physical grazing
    condition. Use r(v)*(1-t^2)/t, t=sin(chart angle), for its potential
    lifting. This retains the 1/t residue, adds no constant term near
    grazing, and vanishes at the pole. It avoids extending a rotating
    footprint-tangent resistance ratio with nonzero polar density.

    1-t^2 = (2/3)P0(2t-1) - (1/2)P1(2t-1) - (1/6)P2(2t-1).
    Thus existing Green fields and every energy pairing remain usable.
    The difference is a bounded, zero-residue potential; independent
    lower potentials must approximate it. This is a lifting choice,
    not a change to the physical cap-current amplitudes or a proof of
    finite-space invariance. No transition width is introduced.
    """
    if amplitudes.shape[1] < 3:
        raise ValueError("The pole-vanishing lifting requires radial degree >= 2.")
    residue = np.einsum("p,lp...->l...", (-1.0) ** np.arange(amplitudes.shape[1]), amplitudes)
    profile = np.zeros(amplitudes.shape[1])
    profile[:3] = [2 / 3, -1 / 2, -1 / 6]
    return residue[:, None] * profile.reshape((1, -1) + (1,) * (amplitudes.ndim - 2))


def regular_cap_coordinates(embedding, potential_count, *, radial_degree, longitude_degree):
    """Add exactly the cap-potential modes with zero grazing residue.

    Columns in each leg are radial-major Fourier modes. The new
    potential amplitudes are independent magnetic coordinates, not
    extra volume currents or an exterior dynamical state.
    """
    width = 2 * longitude_degree + 1
    count = (radial_degree + 1) * width
    start = potential_count - 2 * count - 2 * width
    extra = np.zeros((len(embedding), 2 * radial_degree * width))
    for leg in (0, 1):
        for degree in range(1, radial_degree + 1):
            columns = (leg * radial_degree + degree - 1) * width + np.arange(width)
            rows = start + leg * count + np.arange(width)
            extra[rows, columns] = -((-1) ** degree)
            extra[rows + degree * width, columns] = 1
    return np.column_stack((embedding, extra))


def refine_potential_energy(saved, lower, basis):
    """Refine potential pairings; retain all current cross terms.

    This is deliberately NOT a full energy refinement. Current-field
    moments and volume integrals remain from the supplied history.
    Smooth SH self-energy is exact. Footprint potentials use their
    scalar jump below and scalar trace above, including the lower ball.
    """
    count = int(saved["potential_count"])
    smooth = 2 * basis.coefficient_count
    pair = np.zeros((count - smooth, count))
    upper = {
        k.removeprefix("samples_upper_"): v
        for k, v in saved.items()
        if k.startswith("samples_upper_")
    }
    for table, sign in ((lower, -1), (upper, 1)):
        x = table["points"]
        normal = x / np.linalg.norm(x, axis=-1)[:, None]
        B = np.concatenate(
            (potential_field_array(x, basis), table["footprint_potential"][:, :3]), axis=-1
        )
        Br = np.einsum("pc,pck->pk", normal, B)
        pair += sign * table["footprint_potential"][:, 3].T @ (table["weights"][:, None] * Br)
    H = saved["H"].copy()
    H[smooth:count, :smooth] = pair[:, :smooth]
    H[:smooth, smooth:count] = pair[:, :smooth].T
    H[smooth:count, smooth:count] = (pair[:, smooth:] + pair[:, smooth:].T) / 2
    return H, pair[:, smooth:] - pair[:, smooth:].T


def main():
    """Re-solve the enlarged space and check the same trajectory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True, help="Lower-work-refined NPZ")
    parser.add_argument("--loads", type=Path, required=True)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--probes", type=Path, required=True)
    parser.add_argument("--broad-probes", type=Path, required=True, help="JSON plus matching NPZ")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Refusing to overwrite an earlier experiment.")
    saved, lower, probes = (dict(np.load(p)) for p in (args.history, args.loads, args.probes))
    options = json.loads(args.history.with_suffix(".json").read_text())["control"]
    original = json.loads(Path(options["options"]).read_text())["options"]
    probe_options = json.loads(Path(options["probe_options"]).read_text())
    if not original["grazing_lifting"]:
        parser.error("This experiment requires grazing-lifted cap potentials.")
    broad = dict(np.load(args.broad_probes.with_suffix(".npz")))
    broad_options = json.loads(args.broad_probes.read_text())
    paths = [
        args.history,
        args.loads,
        args.geometry,
        args.probes,
        args.broad_probes,
        args.broad_probes.with_suffix(".npz"),
        args.history.with_suffix(".json"),
        Path(options["options"]),
        Path(options["probe_options"]),
        *Path("scripts/tools").glob("check_igrf_*.py"),
    ]
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    with np.load(args.geometry) as data:
        geometries = {
            r: dict(
                region=r,
                **{k: data[f"{r}_{k}"] for k in ("coefficients", "derivatives", "orders")},
            )
            for r in ("closed", "cap")
        }
    field = igrf_snapshot()
    with backend_context("numpy"):
        basis = SHBasis(
            original["normal_degree"], original["normal_degree"], legendre_method="scipy"
        )
        count = int(saved["potential_count"])
        T = regular_cap_coordinates(
            saved["evolution_coordinates"],
            count,
            radial_degree=original["radial_degree"],
            longitude_degree=original["longitude_degree"],
        )
        coarse_eigenvalue = np.linalg.eigvalsh(T.T @ saved["H"] @ T)[0]
        H, reciprocity = refine_potential_energy(saved, lower, basis)
        reduced_H, D, f = T.T @ H @ T, T.T @ saved["D"] @ T, T.T @ saved["f"]
        eigenvalues = np.linalg.eigvalsh(reduced_H)
        evolution = np.linalg.solve(reduced_H, -np.column_stack((D, f)))
        # trajectory requires a positive energy metric via Cholesky.
        state, rate = trajectory(
            dict(H=reduced_H, A=evolution[:, :-1], forcing=evolution[:, -1]), saved["times"]
        )
        state, rate = state @ T.T, rate @ T.T
        saved.update(
            H=H,
            H_gap=H - saved["H_ball"],
            state=state,
            rate=rate,
            evolution_coordinates=T,
            reduced_A=evolution[:, :-1],
            reduced_forcing=evolution[:, -1],
        )
        checks, _ = differential_checks(
            field,
            geometries,
            saved,
            normal_degree=original["normal_degree"],
            trace_degree=original["trace_degree"],
            radial_degree=original["radial_degree"],
            longitude_degree=original["longitude_degree"],
            order=probe_options["source_order"],
            step=probe_options["difference_step"],
            probe_fields=probes,
            lower_current_method="direct",
            footprint_potentials=True,
            transmission_lifting=True,
            grazing_lifting=True,
        )
        broad_checks = []
        for item in broad_options["checks"]:
            key = item["probe_key"]
            table = dict(
                points=broad[key + "_points"],
                sheet_current=broad[key + "_sheet_current"],
                footprint_potential=broad[key + "_footprint"],
            )
            K = lower_loads(table, basis, saved["coordinates"])
            _, E, _ = boundary_electric(field, table["points"], K, sheet_current=K)
            # At steady state dB/dt=0, so these broad probes need no B.
            # Dynamic Faraday uses the full magnetic probes above.
            stencil = (E @ state[0])[1:].reshape(2, 4, 3)
            derivative = (
                stencil[:, 0] - 8 * stencil[:, 1] + 8 * stencil[:, 2] - stencil[:, 3]
            ) / (12 * broad_options["difference_step"])
            _, jac = tube_jacobian(geometries[item["region"]], np.array([item["labels"]]))
            jac = jac[0, :, item["leg"]]
            normal = table["points"][0] / np.linalg.norm(table["points"][0])
            curl = (jac[1] @ derivative[0] - jac[0] @ derivative[1]) / (
                normal @ np.cross(jac[0], jac[1])
            )
            broad_checks.append(dict(item, steady_normal_faraday=float(curl)))
    np.savez_compressed(args.output.with_suffix(".npz"), **saved)
    report = dict(
        full_model_accepted=False,
        evolved_size=T.shape[1],
        coarse_energy_minimum_eigenvalue=float(coarse_eigenvalue),
        refined_energy_eigenvalues=eigenvalues.tolist(),
        potential_pair_reciprocity_norm=float(np.linalg.norm(reciprocity)),
        energy=energy_check(saved, state, rate, saved["times"]),
        checks=checks,
        broad_steady_checks=broad_checks,
        scope="Independent bounded cap-potential coordinates; lower work and potential Green pairings refined. Upper and current-containing energy quadratures held fixed.",
        provenance=provenance,
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            dict(
                size=T.shape[1],
                minimum_energy_eigenvalue=float(eigenvalues[0]),
                faraday=[
                    max(abs(np.asarray(c["faraday_defect"])))
                    for c in checks
                    if c["domain"] != "volume"
                ],
                broad_steady_maximum=max(abs(c["steady_normal_faraday"]) for c in broad_checks),
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
