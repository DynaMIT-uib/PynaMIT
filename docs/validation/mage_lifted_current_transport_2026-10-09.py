"""Check current and current-rate transport on connected lines.

Evaluate the actual current source used by the volume Ampere audit,
including the terminating mode's ordinary volume part. Compare alpha
along each connected segment and independently evaluate endpoint current
flux per dipole flux label. These are source/geometry identities, not an
independent validation of the curl of its magnetic reconstruction.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
from kompe import SphericalGrid
from scripts.tools.check_grazing_current import grazing_volume_current_operator

from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis


def main():
    """Retain both total histories, their rates, and the correction."""
    root = Path("docs/validation")
    output = root / "mage_lifted_current_transport_2026-10-09.json"
    if output.exists() or output.with_suffix(".npz").exists():
        raise FileExistsError(output)
    geometry = root / "mage_corrected_sector6_2026-10-07.npz"
    history = root / "mage_lifted_quadratic_E5120_2026-10-08.npz"
    with np.load(geometry) as saved:
        data = dict(saved)
    meta = json.loads(str(data["metadata_json"]))["source_metadata"]
    a, R, M = (
        meta["native"][k] for k in ("inner_radius_m", "outer_radius_m", "dipole_moment_T_m3")
    )
    with np.load(history) as saved:
        values = np.stack((saved["D192/base_state"], saved["D192/base_rate"]), axis=1)
        samples = json.loads(str(saved["metadata_json"]))["samples"]
    batch = values.shape[1:]
    U, J = data["Pu"].shape[1], len(data["current_indices"])
    currents = DipoleCurrentBasis(32, 6, inner_radius=a, outer_radius=R, dipole_moment=M)
    k, nj = currents.coefficient_count, len(currents.orders)
    coefficients = np.zeros((k + 2 * nj, np.prod(batch)))
    coefficients[data["current_indices"]] = values[U : U + J].reshape(J, -1)
    # Three named connectivity classes. The last cap/first closed
    # probe approach, but do not sit on, the separating flux surface.
    fc = a / R
    flux = np.r_[
        fc * np.tile([0.15, 0.55, 0.88, 0.999], 2),
        fc + (1 - fc) * np.array([0.001, 0.16, 0.5, 0.84]),
    ]
    phi = np.array([17, 133, 243, 311, 47, 183, 303, 71, 43, 157, 277, 347])
    first = np.arcsin(np.sqrt(flux))
    first[4:8] = np.pi - first[4:8]
    last = np.pi - first
    last[:8] = np.arcsin(np.sqrt(flux[:8] / fc))
    last[4:8] = np.pi - last[4:8]
    theta = first[:, None] + (last - first)[:, None] * np.linspace(0, 1, 9)
    radii = a * np.sin(theta) ** 2 / flux[:, None]
    radii[:, 0], radii[:, -1] = a, np.r_[np.full(8, R), np.full(4, a)]
    points = SphericalGrid(theta=np.rad2deg(theta.ravel()), phi=np.repeat(phi, theta.shape[1]))
    current = currents.current_operator(points, radii.ravel())(coefficients[:k])
    current += grazing_volume_current_operator(
        currents.orders, points, radii.ravel(), inner_radius=a, outer_radius=R
    )(coefficients[k + nj :])
    current = np.asarray(current).reshape((3,) + theta.shape + batch)
    current = np.concatenate((current, current[..., 1:] - current[..., :1]), axis=-1)
    B0 = M / radii**3 * np.stack((2 * np.cos(theta), np.sin(theta), np.zeros_like(theta)))
    alpha = (
        np.sum(current * B0[..., None, None, None], axis=0)
        / np.sum(B0**2, axis=0)[..., None, None, None]
    )
    parallel_error = current - B0[..., None, None, None] * alpha[None]
    drift = alpha - alpha[:, :1]
    # Endpoint flux is jr*r^2*|d cos(theta)/df|, in A per df dphi
    # (or A/s for the rate). Closed lines have two outward normals
    # -rhat; upper-terminated lines have -rhat and +rhat.
    flux_sides = current[0, :, [0, -1]].transpose(1, 0, 2, 3, 4).copy()
    jacobian = radii[:, [0, -1]] ** 3 / (2 * a * abs(np.cos(theta[:, [0, -1]])))
    orientation = np.column_stack((-np.ones(len(flux)), np.r_[np.ones(8), -np.ones(4)]))
    flux_sides *= (jacobian * orientation)[..., None, None, None]
    flux_error = flux_sides.sum(axis=1)
    # Fixed peak-in-time scales for this algebraic identity only;
    # Never divide by an instantaneous equilibrium rate or a difference.
    alpha_scale = abs(alpha[..., :2]).max(axis=(1, 3))
    alpha_scale = np.concatenate((alpha_scale, alpha_scale.max(axis=-1, keepdims=True)), axis=-1)
    flux_scale = abs(flux_sides[..., :2]).max(axis=(1, 3))
    flux_scale = np.concatenate((flux_scale, flux_scale.max(axis=-1, keepdims=True)), axis=-1)
    assert np.all(alpha_scale > 0) and np.all(flux_scale > 0)
    drift_fraction = abs(drift) / alpha_scale[:, None, :, None, :]
    flux_fraction = abs(flux_error) / flux_scale[:, :, None, :]
    report = dict(
        completed=True,
        full_model_accepted=False,
        scope=__doc__,
        samples=samples,
        states=["reference", "response", "correction"],
        quantities=["current", "current_rate"],
        flux_labels=flux.tolist(),
        longitude_deg=phi.tolist(),
        connectivity=["north_upper"] * 4 + ["south_upper"] * 4 + ["closed"] * 4,
        field_axes=["component", "segment", "position", "quantity", "sample", "state"],
        flux_axes=["segment", "endpoint", "quantity", "sample", "state"],
        maximum_alpha_transport_fraction=drift_fraction.max(axis=(0, 1, 3)).tolist(),
        maximum_flux_balance_fraction=flux_fraction.max(axis=(0, 2)).tolist(),
        maximum_perpendicular_current=np.max(abs(parallel_error), axis=(0, 1, 2, 4)).tolist(),
        identity_tolerance=1e-9,
        source_transport_identity_pass=bool(
            max(drift_fraction.max(), flux_fraction.max()) <= 1e-9
        ),
        qualifications=[
            "The current and its time derivative use the identical source map; no temporal differencing or inferred current from curl(B).",
            "Closed segments share alpha between their two footpoints; the north and south upper-terminated segments remain independent.",
            "These are ordinary off-sheet currents. Delta-sheet current at the separating surface and its grazing termination must not be counted as a pointwise alpha.",
            "Fixed current scales and 1e-9 tolerance test a construction identity, not a replacement or renormalization of the frozen physical equation budgets.",
            "No native sector beyond m=6, magnetic-source convergence, or singular electric reconstruction is qualified by this check.",
        ],
        sources=[],
    )
    for path in (
        geometry,
        history,
        Path(__file__),
        Path("scripts/tools/check_grazing_current.py"),
        Path("src/pynamit/simulation/electrodynamics/dipole_currents.py"),
    ):
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        report["sources"].append(dict(path=str(path), sha256=digest))
    output.write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(
        output.with_suffix(".npz"),
        current=current,
        alpha=alpha,
        outward_flux=flux_sides,
        theta=theta,
        radii=radii,
        alpha_scale=alpha_scale,
        flux_scale=flux_scale,
        metadata_json=json.dumps(report),
    )
    print(
        json.dumps(
            {k: v for k, v in report.items() if k.startswith("maximum_") or k.endswith("_pass")}
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
