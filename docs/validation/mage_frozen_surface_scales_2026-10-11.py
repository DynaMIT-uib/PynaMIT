"""Evaluate the declared weak-Faraday scales on the original pilot.

Use the same frozen parent as the 2026-10-07 finite-area observers,
not the newer candidate's fields or residuals. For each real m=6
phase and degree band, take the peak-in-time RMS of the larger
physical side. The correction uses the larger TOTAL-solution scale.
This derives missing scale records; it changes no acceptance fraction.
"""

import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis, SphericalGrid
from kompe.constants import MU0
from scripts.tools.check_current_boundary import prepare_current_boundary_field
from scripts.tools.check_gap_reconstruction import potential_trace_operators
from scripts.tools.check_lifted_surface_modes import fourier_curl_moments
from scripts.tools.check_mage_reconstruction import regional_state_orders
from scripts.tools.check_normal_trace import sheet_electric_field
from scripts.tools.check_regional_traces import regional_potential_traces

from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis
from pynamit.simulation.electrodynamics.field_line_induction import dipole_boundary_grid
from pynamit.simulation.electrodynamics.ionospheric_closure import conductance_to_resistance


def main():
    """Keep all original samples, signed coefficients and both sides."""
    root = Path("docs/validation")
    pilot = root / "mage_observables_prepared_2026-10-07.json"
    subspaces = root / "mage_subspace_convergence_2026-10-07.json"
    output = root / "mage_frozen_surface_scales_2026-10-11.json"
    if output.exists() or output.with_suffix(".npz").exists():
        raise FileExistsError(output)
    start = perf_counter()
    observed, parent = (json.loads(p.read_text()) for p in (pilot, subspaces))
    assert observed["completed"] and parent["completed"]
    checkpoint = Path(parent["checkpoint"])
    meta = parent["source_metadata"]
    s, native = meta["settings"], meta["native"]
    a, R, M = (native[k] for k in ("inner_radius_m", "outer_radius_m", "dipole_moment_T_m3"))
    D, C, m = s["inner_degree"], s["cap_degree"], meta["longitude_order"]
    with np.load(checkpoint) as saved:
        Pu, Pv = saved[f"{D}/Pu"], saved[f"{D}/Pv"]
    with np.load(subspaces.with_suffix(".npz")) as saved:
        state = saved["original"][:, [v["history_index"] for v in parent["rate_samples"]]]
        rate = saved["original_rate"]
    batch = rate.shape[1:]
    state, rate = (v.reshape(len(v), -1) for v in (state, rate))
    currents = DipoleCurrentBasis(
        meta["current_degree"], m, inner_radius=a, outer_radius=R, dipole_moment=M
    )
    grazing = np.r_[np.arange(s["grazing_order"] + 1), -np.arange(1, s["grazing_order"] + 1)]
    labels = regional_state_orders(
        currents, D, C, SHBasis(s["outer_degree"], m), grazing, equatorial=True, signed=True
    )
    assert len(labels) == len(state)
    # This is extraction of the two fixed Fourier components, not a
    # filtered candidate. The axisymmetric load preserves each sector.
    assert s["conductance_contrast"][1] == 0
    state[abs(labels) != m] = 0
    rate[abs(labels) != m] = 0
    U, V = Pu.shape[1], Pv.shape[1]
    normal_basis = SHBasis(s["continuation"], m)
    normal, _ = potential_trace_operators(normal_basis, inner_radius=a, outer_radius=R)
    q = np.asarray(normal(np.stack((Pu @ rate[:U], Pv @ rate[-V:]))))[0]
    signs = np.r_[normal_basis.cosine_order.ravel(), -normal_basis.sine_order.ravel()]
    degrees = np.arange(m, 3073)
    magnetic = np.zeros((len(degrees), 2) + batch)
    for j, phase in enumerate((m, -m)):
        ids = np.flatnonzero(signs == phase)
        magnetic[normal_basis.n[ids] - m, j] = q[ids].reshape((len(ids),) + batch)
    _, gradient, _, _, _ = regional_potential_traces(
        SHBasis(m, m),
        D,
        cap_degree=C,
        inner_radius=a,
        outer_radius=R,
        energy_degree=m,
        quadrature_order=8,
        cap_coordinates=s["cap_coordinates"],
        closed_coordinates=s["closed_coordinates"],
    )
    boundary = Path(meta["inner_boundary_refinement"]["table"])
    with np.load(boundary) as saved:
        field = prepare_current_boundary_field(
            currents,
            SHBasis(int(saved["degree"]), m),
            saved["tangential"],
            quadrature_order=meta["boundary_source_order"],
            grazing_orders=grazing,
            singularities=True,
            current_map=state[U:-V],
        )
    etaP, etaH = conductance_to_resistance(
        *np.asarray([meta["sheet_conductance_S"][name] for name in ("reference", "response")]).T
    )
    etaP, etaH = (np.tile(v, batch[0]) for v in (etaP, etaH))
    basis = SHBasis(3072, m)
    selected = np.asarray(basis.index_pairs)[:, 1] == m
    normalization = (2 * degrees + 1) / 4
    orders = [4096, 6144, 8192]
    curls = []
    for order in orders:
        grid = dipole_boundary_grid(currents, order, 1, closed_coordinate="sine")
        curl = np.zeros((len(degrees), 2, state.shape[1]))
        for first in range(0, grid.size, 128):
            section = slice(first, first + 128)
            g = SphericalGrid(theta=grid.theta[section], phi=0)
            theta = np.deg2rad(g.theta)
            P_all = np.asarray(basis.legendre(theta))
            P = P_all[:, selected]
            dP = np.asarray(basis.legendre_derivative(theta, P_all))[:, selected]
            electric = []
            for phi in (0, 90 / m):
                points = SphericalGrid(theta=g.theta, phi=phi)
                jump = np.asarray(field(points, a).to_array())[1:] - gradient(points) @ state[:U]
                K = np.stack((-jump[1], jump[0])) / MU0
                E = sheet_electric_field(points, K, M, etaP, etaH)
                E[..., 1::2] /= (1 + s["conductance_contrast"][0] * np.cos(theta))[:, None]
                electric.append(E)
            curl += fourier_curl_moments(
                P,
                dP,
                np.sin(theta),
                np.asarray(grid.area_weights[section]) / (2 * np.pi),
                np.stack(electric, axis=2),
                order=m,
                radius=a,
            )
        curls.append((curl * normalization[:, None, None]).reshape((len(degrees), 2) + batch))
        print("Original-pilot weak scales", order, "seconds", perf_counter() - start, flush=True)
    sides = np.stack((np.broadcast_to(magnetic, (3,) + magnetic.shape), curls), axis=1)
    bands = []
    for lo, hi in ((1, 384), (385, 1536), (1537, 3072)):
        keep = (degrees >= lo) & (degrees <= hi)
        rms = np.sqrt(
            np.sum(sides[:, :, keep] ** 2 / (2 * degrees[keep, None, None, None] + 1), axis=2)
        )
        scale = rms[-1].max(axis=(0, 2))
        assert np.all(scale > 0)
        scale = np.concatenate((scale, scale.max(axis=-1, keepdims=True)), axis=-1)
        bands.append(
            dict(
                degrees=[lo, hi],
                frozen_scale_T_s=scale.tolist(),
                physical_side_rms_T_s=rms.tolist(),
            )
        )
    source_paths = [pilot, subspaces, subspaces.with_suffix(".npz"), checkpoint, boundary]
    # Verify the actual scale-defining inputs were already fixed by
    # the original finite-area pilot, not selected from the new result.
    for path in source_paths[1:]:
        assert any(
            Path(row["path"]).resolve() == path.resolve()
            and row["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
            for row in observed["sources"]
        ), path
    source_paths += [
        Path(__file__),
        Path("scripts/tools/check_current_boundary.py"),
        Path("scripts/tools/check_regional_traces.py"),
        Path("scripts/tools/check_lifted_surface_modes.py"),
        Path("scripts/tools/check_normal_trace.py"),
        Path("src/pynamit/simulation/electrodynamics/dipole_currents.py"),
    ]
    report = dict(
        completed=True,
        full_model_accepted=False,
        scope=__doc__,
        samples=parent["rate_samples"],
        phases=[m, -m],
        states=["reference", "response", "difference_of_totals"],
        quadrature_orders=orders,
        normal_degree=normal_basis.max_degree,
        bands=bands,
        elapsed_seconds=perf_counter() - start,
        sources=[
            dict(path=str(p.resolve()), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
            for p in source_paths
        ],
    )
    np.savez_compressed(
        output.with_suffix(".npz"), physical_sides=sides, metadata_json=json.dumps(report)
    )
    output.write_text(json.dumps(report, indent=2) + "\n")
    print([{k: b[k] for k in ("degrees", "frozen_scale_T_s")} for b in bands], flush=True)


if __name__ == "__main__":
    main()
