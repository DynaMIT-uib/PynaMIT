"""Exercise the public IGRF linkage workflow on a small system.

Pass a scratch directory and optionally the current basis.
Use "moments" to test just the upper current integration.

Use the bounded native 2020 synthesis. This is an integration and
storage check. The spatial resolution is too low for predictions.
"""

import json
import sys
from pathlib import Path

import numpy as np
import xarray as xr
from kompe import SHBasis
from kompe.constants import EARTH_RADIUS_M, MU0

from experiments.gap_native import common_surface as S
from experiments.gap_native import operators as O
from experiments.gap_native.fixed_igrf import FixedIGRF
from experiments.gap_native.igrf_pairing import RI, RM, fields
from pynamit import InputPreparation, Simulation
from pynamit.results.input_fields import evaluate_projected_input
from pynamit.simulation.electrodynamics.gap_alfven import gap_grazing_gradient
from pynamit.simulation.geometry import SimulationGeometry


def check_upper_moments():
    """Compare the public assembly with the paper quadrature."""
    field, _ = fields(fixed_igrf=True)
    items = O.gap_current_items(max_order=2, closed_count=4, cap_degree=4)
    top = O.gap_upper_boundary(
        field, items, RI, RM, cap_count=64, longitude_count=32, flux_weighted_sheets=True
    )
    top["gradient_map"] = gap_grazing_gradient(top, 32)
    basis = SHBasis(8, 8)
    density = np.sum(top["field"] ** 2, axis=0) / (MU0 * (1e6) ** 2)
    load = O.gap_alfven_load(top, density, max_order=4, load_degree=12, sheet_basis=basis)
    # The native experiment evaluates the currents directly and
    # integrates their moments with a separate harmonic recurrence.
    moments, stiffness = S.surface_moments(top, basis, 4, 12)
    expected = np.linalg.solve(stiffness, load["J"]).T @ moments
    for actual, target in ((load["K"], stiffness), (load["sheet_moments"], expected)):
        error = np.linalg.norm(actual - target) / np.linalg.norm(target)
        print("Relative error", error)
        assert error < 1e-10


def wind_inputs(*, degree=2):
    """Preserve the degree-two fitted wind under magnetic refinement."""
    inputs = InputPreparation(
        RM=RM,
        RI=RI,
        main_field_kind="igrf",
        Nmax=degree,
        Mmax=degree,
        Ncs=degree + 1 if degree > 2 else 4,
    )
    field = FixedIGRF((RI - EARTH_RADIUS_M) / 1e3)
    geometry = SimulationGeometry(
        inputs.geometry.horizontal_basis,
        inputs.model_grid,
        field,
        inputs.config,
        solid_harmonics=inputs.geometry.solid_harmonics,
        conductance_basis=inputs.geometry.conductance_basis,
    )
    inputs = InputPreparation.from_geometry(geometry)
    a = np.ones(inputs.model_grid.size)
    inputs.set_conductance(pedersen=a * 5, hall=a * 8, grid=inputs.model_grid)
    if degree == 2:
        inputs.set_neutral_wind(a * 20, a, grid=inputs.model_grid)
    else:
        # Project the resolved vector, since uniform components
        # on different grids would describe different winds.
        u = evaluate_projected_input(
            wind_inputs(), "u", 0.0, grid=inputs.model_grid, include_derived=False
        )
        inputs.set_neutral_wind(u["u_theta"], u["u_phi"], grid=inputs.model_grid)
    return inputs


def wind_simulation(current_basis="legendre"):
    """Evolve a short wind transient with the native IGRF provider."""
    sim = Simulation.from_inputs(wind_inputs())
    local = current_basis == "local"
    sim.evolve_inductive_gap(
        [0, 0.5, 2],
        upper_closure="common",
        alfven_speed=1e6,
        cap_degree=3,
        closed_count=4 if local else 3,
        current_basis=current_basis,
        radial_nodes_per_piece=8,
        stream_degree=8 if local else None,
        load_degree=24 if local else 8,
        max_order=1,
    )
    return sim


def trajectory(folder, current_basis="legendre"):
    """Reopen a wind run with either aligned current representation."""
    sim = wind_simulation(current_basis)
    local = current_basis == "local"
    ds = sim.results.inductive_gap
    assert ds.upper_closure == "common"
    assert ds.current_basis == current_basis
    if local:
        assert ds.load_basis == "spline" and ds.upper_cap_rows == 96
        assert ds.stream_degree == 8
    else:
        assert ds.load_basis == "jacobi"
    assert ds.rim_basis == "apex_flux"
    assert 6 < abs(ds.grazing_obliquity).max() < 8
    assert ds.grazing_treatment == "common_current"
    assert ds.load_order == 3
    np.testing.assert_array_equal(ds.upper_Br[0], 0.0)
    assert abs(ds.upper_Br[-1]).max() > 0
    total = (ds.area * ds.joule_heating).sum("point")
    cap = (ds.area * ds.joule_heating).where(~ds.closed_line).sum("point")
    np.testing.assert_allclose(total, ds.joule_power)
    np.testing.assert_allclose(total - cap, ds.closed_joule_power)
    np.testing.assert_allclose(2 * ds.magnetic_energy[0], 0.0, atol=1e-15)
    sim.save(folder / "simulation", artifact_storage="netcdf")
    saved = Simulation.from_directory(folder / "simulation").results.inductive_gap
    xr.testing.assert_identical(ds, saved)
    return dict(
        current_basis=ds.current_basis,
        load_basis=ds.load_basis,
        upper_cap_rows=int(ds.upper_cap_rows),
        angle_max_deg=float(abs(ds.grazing_obliquity).max()),
        time_s=ds.time.values.tolist(),
        upper_max_T=abs(ds.upper_Br).max("harmonic").values.tolist(),
        joule_W=ds.joule_power.values.tolist(),
        closed_W=ds.closed_joule_power.values.tolist(),
        alfven_W=ds.alfven_power.values.tolist(),
    )


if __name__ == "__main__":
    scratch = Path(sys.argv[1])
    if sys.argv[2:] == ["moments"]:
        check_upper_moments()
        sys.exit(0)
    output = json.dumps(trajectory(scratch, *sys.argv[2:]), indent=2, allow_nan=False)
    print(output)
    (scratch / "trajectory.json").write_text(output + "\n")
