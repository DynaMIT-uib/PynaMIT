"""Test the lifted lower boundary against independent global harmonics.

Project the actual regional potential rate to get the magnetic normal
rate. Independently integrate the sheet electric field by parts to get
its weak curl, including any jump contribution. Neither a temporal
difference nor the evolution's Galerkin equations supplies either side.
Saved current/image coefficients belong to the same enriched history.
This CPU audit covers one invariant m=6 sector, not all native loads.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis, SphericalGrid
from kompe.constants import MU0
from scripts.tools.check_grazing_current import grazing_toroidal_field
from scripts.tools.check_mage_reconstruction import regional_state_orders
from scripts.tools.check_normal_trace import sheet_electric_field
from scripts.tools.check_regional_traces import regional_potential_traces

from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis
from pynamit.simulation.electrodynamics.dipole_junction import _junction_toroidal_field
from pynamit.simulation.electrodynamics.field_line_induction import dipole_boundary_grid
from pynamit.simulation.electrodynamics.ionospheric_closure import conductance_to_resistance


def fourier_curl_moments(P, dP, sine, weights, electric, *, order, radius):
    """Integrate curl E against one nonzero real Fourier pair.

    P and dP are Schmidt Legendre values and theta derivatives, with
    (point,degree) axes. Weights integrate d(cos(theta)), not dOmega.
    Electric samples have (theta/phi,point,cos/sin,*batch) axes in V/m.
    Return unnormalized SH moments divided by pi, in T/s. This includes
    weak jump sources without differentiating a discontinuous E.
    """
    batch = electric.shape[3:]
    values = electric.reshape((2, len(sine), 2, -1))
    theta_test = dP.T * weights
    phi_test = P.T * (order * weights / sine)
    cosine = -theta_test @ values[1, :, 0] - phi_test @ values[0, :, 1]
    sine_phase = -theta_test @ values[1, :, 1] + phi_test @ values[0, :, 0]
    return np.stack((cosine, sine_phase), axis=1).reshape((P.shape[1], 2) + batch) / radius


def fourier_jump_moments(P, sine, jump, *, radius):
    """Weak curl moments of increasing-theta E_phi jumps.

    P has (interface,degree) axes; jump has (interface,cos/sin,*batch)
    axes, in V/m. Retain each interface separately. The coefficient
    of delta(theta-theta_interface) in curl_S(E) is jump/radius.
    Integrating with dOmega contributes sin(theta_interface). Like
    fourier_curl_moments, these are SH moments divided by pi, not
    normalized SH coefficients. This is an attribution, never a term
    to subtract from the physical Faraday residual.
    """
    batch = (1,) * (jump.ndim - 1)
    return (P * (sine / radius)[:, None]).reshape(P.shape + batch) * jump[:, None]


def main():
    """Refine integration of the same two physical sides."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orders", type=int, nargs=3, default=[4096, 6144, 8192])
    parser.add_argument(
        "--history",
        type=Path,
        default=Path("docs/validation/mage_lifted_quadratic_E5120_2026-10-08.npz"),
    )
    parser.add_argument(
        "--lower-flux",
        type=Path,
        default=Path("docs/validation/mage_lifted_lower_quadratic_E5120_2026-10-08.json"),
        help="Completed lower-boundary audit supplying the fixed harmonic normal-rate part.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        raise FileExistsError(args.output)
    if min(args.orders) < 1 or np.any(np.diff(args.orders) <= 0):
        parser.error("Use three increasing positive quadrature orders.")
    start = perf_counter()
    root = Path("docs/validation")
    geometry = root / "mage_corrected_sector6_2026-10-07.npz"
    history, remainder = args.history, args.lower_flux
    with np.load(geometry) as saved:
        data = dict(saved)
    meta = json.loads(str(data["metadata_json"]))["source_metadata"]
    settings, native = meta["settings"], meta["native"]
    assert settings["conductance_contrast"][1] == 0
    a, R, M = (native[k] for k in ("inner_radius_m", "outer_radius_m", "dipole_moment_T_m3"))
    with np.load(history) as saved:
        history_meta = json.loads(str(saved["metadata_json"]))
        state, rate = saved["D192/base_state"], saved["D192/base_rate"]
    rest = json.loads(remainder.read_text())
    assert rest["completed"] and history_meta["completed"]
    assert rest["samples"] == history_meta["samples"]
    assert rest["regional_normal_method"] == "circulation"
    assert Path(rest["quadratic_upper_extension"]) == history
    with history.open("rb") as stream:
        history_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    assert any(row["sha256"] == history_hash for row in rest["sources"])
    batch = state.shape[1:]
    state, rate = (v.reshape(len(v), -1) for v in (state, rate))
    U, J = data["Pu"].shape[1], len(data["current_indices"])
    currents = DipoleCurrentBasis(32, 6, inner_radius=a, outer_radius=R, dipole_moment=M)
    labels = regional_state_orders(
        currents, 128, 64, SHBasis(192, 6), currents.orders, equatorial=True, signed=True
    )[data["selected"]]
    lower = [np.flatnonzero(labels[:U] == m) for m in (6, -6)]
    _, gradient, _, _, _ = regional_potential_traces(
        SHBasis(6, 6),
        128,
        cap_degree=64,
        inner_radius=a,
        outer_radius=R,
        energy_degree=6,
        quadrature_order=8,
        cap_coordinates=settings["cap_coordinates"],
        closed_coordinates=settings["closed_coordinates"],
    )
    basis = SHBasis(3072, 6)
    legendre_rows = np.asarray(basis.index_pairs)[:, 1] == 6
    n = np.arange(6, 3073)
    normalization = (2 * n + 1) / 4
    source_basis = SHBasis(max(rest["normal_degrees"]), 6)
    phases = np.r_[source_basis.cosine_order.ravel(), -source_basis.sine_order.ravel()]
    with np.load(remainder.with_suffix(".npz")) as saved:
        fixed = np.stack(
            [
                saved["harmonic_normal_rate_coefficients"][
                    (phases == m) & (source_basis.n <= 3072)
                ]
                for m in (6, -6)
            ],
            axis=1,
        )
    etaP, etaH = conductance_to_resistance(
        *np.asarray([meta["sheet_conductance_S"][name] for name in ("reference", "response")]).T
    )
    etaP, etaH = (np.tile(v, batch[0]) for v in (etaP, etaH))
    magnetic, curls, manufactured = [], [], []
    for order in args.orders:
        grid = dipole_boundary_grid(currents, order, 1, closed_coordinate="sine")
        projection = np.zeros_like(fixed)
        curl = np.zeros_like(fixed)
        orthogonality = np.zeros(len(n))
        for first in range(0, grid.size, 128):
            part = slice(first, first + 128)
            points = SphericalGrid(theta=grid.theta[part], phi=0)
            theta = np.deg2rad(points.theta)
            P_all = np.asarray(basis.legendre(theta))
            dP = np.asarray(basis.legendre_derivative(theta, P_all))[:, legendre_rows]
            P = P_all[:, legendre_rows]
            del P_all
            weights = np.asarray(grid.area_weights[part]) / (2 * np.pi)
            profiles = (
                gradient(points)[1][:, data["inner_indices"][lower[1]]]
                * np.sin(theta)[:, None]
                / 6
            )
            values = np.stack([profiles @ rate[ids] for ids in lower], axis=1)
            projection += np.einsum("pn,pch,p->nch", P, values, weights, optimize=True)
            orthogonality += P.T @ (weights * P[:, 0])
            electric = []
            for phi in (0, 15):
                g = SphericalGrid(theta=points.theta, phi=phi)
                longitude = np.deg2rad(g.phi)
                toroidal = (
                    np.concatenate(
                        (
                            currents.toroidal_field_operator(
                                g, a, quadrature_order=256
                            ).to_array(),
                            _junction_toroidal_field(
                                currents.orders, theta, longitude, np.ones(g.size), R / a
                            ),
                            grazing_toroidal_field(
                                currents.orders, theta, longitude, np.ones(g.size), R / a
                            ),
                        ),
                        axis=-1,
                    )[..., data["current_indices"]]
                    @ state[U : U + J]
                )
                jump = toroidal[1:] - gradient(g)[..., data["inner_indices"]] @ state[:U]
                K = np.stack((-jump[1], jump[0])) / MU0
                E = sheet_electric_field(g, K, M, etaP, etaH)
                E[..., 1::2] /= (1 + settings["conductance_contrast"][0] * np.cos(theta))[:, None]
                electric.append(E)
            curl += fourier_curl_moments(
                P, dP, np.sin(theta), weights, np.stack(electric, axis=2), order=6, radius=a
            )
        error = abs(orthogonality * normalization - np.eye(1, len(n))[0]).max()
        assert error < 1e-10, error
        manufactured.append(float(error))
        normal = fixed + projection * (normalization * n * (n + 1) / (2 * n + 1))[:, None, None]
        magnetic.append(normal.reshape((len(n), 2) + batch))
        curls.append((curl * normalization[:, None, None]).reshape((len(n), 2) + batch))
        print("Whole-sphere lower Faraday", order, "seconds", perf_counter() - start, flush=True)
    sides = np.stack((magnetic, curls), axis=1)
    sides = np.concatenate((sides, sides[..., 1:] - sides[..., :1]), axis=-1)
    bands = []
    for low, high in ((1, 384), (385, 1536), (1537, 3072)):
        keep = (n >= low) & (n <= high)

        def rms(values, keep=keep):
            return np.sqrt(
                np.sum(
                    values[..., keep, :, :, :] ** 2 / (2 * n[keep, None, None, None] + 1), axis=-4
                )
            )

        residual = rms(sides[-1].sum(axis=0))
        uncertainty = rms(np.diff(sides, axis=0)).max(axis=0).sum(axis=0)
        scale = rms(sides[-1]).max(axis=(0, 2))
        bands.append(
            dict(
                degrees=[low, high],
                residual_rms_T_s=residual.tolist(),
                quadrature_uncertainty_T_s=uncertainty.tolist(),
                maximum_residual_rms_T_s=residual.max(axis=(0, 1)).tolist(),
                maximum_quadrature_uncertainty_T_s=uncertainty.max(axis=(0, 1)).tolist(),
                current_history_peak_side_scale_T_s=scale.tolist(),
            )
        )
    report = dict(
        completed=True,
        full_model_accepted=False,
        scope=__doc__,
        comparison_kind="fixed_history_diagnostic",
        samples=rest["samples"],
        states=["reference", "response", "correction"],
        phases=[6, -6],
        quadrature_orders=args.orders,
        manufactured_projection_error=manufactured,
        side_axes=["quadrature", "normal/curl", "degree", "phase", "sample", "state"],
        bands=bands,
        sources=[],
        qualification="Descriptive band norms and integration uncertainty only. These are not the frozen pilot scales; no equation acceptance is asserted. Current/image source controls remain separate.",
    )
    for path in (
        geometry,
        history,
        remainder,
        remainder.with_suffix(".npz"),
        Path(__file__),
        Path("scripts/tools/check_regional_traces.py"),
        Path("scripts/tools/check_normal_trace.py"),
    ):
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        report["sources"].append(dict(path=str(path), sha256=digest))
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(
        args.output.with_suffix(".npz"), physical_sides=sides, metadata_json=json.dumps(report)
    )
    print(
        json.dumps(
            [
                {
                    k: v
                    for k, v in row.items()
                    if k not in ("residual_rms_T_s", "quadrature_uncertainty_T_s")
                }
                for row in bands
            ]
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
