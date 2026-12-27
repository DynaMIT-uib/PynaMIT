"""Small, fixed-conductance gap trajectories on the CPU.

Use the prepared basis for both magnetic continuation and equivalent
sheets. Currents are integrated on field-line footprints. The ordinary
model grid is only used when preparing samples.
"""

import os
from functools import partial

import numpy as np
import xarray as xr
from kompe import SHBasis, SphericalGrid
from kompe.constants import EARTH_RADIUS_M, MU0
from scipy.linalg import block_diag, cho_factor, cho_solve

from pynamit.geomagnetism import MainField
from pynamit.geomagnetism.field_lines import TracedMainField, separatrix_magnetic_latitude
from pynamit.geomagnetism.igrf_trace import IGRFTraceField
from pynamit.geomagnetism.open_flux import _apex_rim, _ApexRim, open_flux_per_longitude
from pynamit.results.input_fields import evaluate_projected_input
from pynamit.simulation.electrodynamics.gap_alfven import (
    gap_alfven_load,
    gap_grazing_gradient,
    gap_hemispheric_load,
    gap_upper_boundary,
    gap_upper_potential_forcing,
)
from pynamit.simulation.electrodynamics.gap_band import (
    band_boundary,
    band_cap_upper,
    crossing_constraints,
    crossing_load,
)
from pynamit.simulation.electrodynamics.gap_connector import (
    add_connector_energy,
    connector_limit,
    connector_return,
    connector_tests,
)
from pynamit.simulation.electrodynamics.gap_crossing_arcs import crossing_arcs
from pynamit.simulation.electrodynamics.gap_crossing_chart import crossing_chart
from pynamit.simulation.electrodynamics.gap_crossing_currents import (
    crossing_strips,
    crossing_tubes,
)
from pynamit.simulation.electrodynamics.gap_crossing_load import traced_crossing_load
from pynamit.simulation.electrodynamics.gap_currents import (
    gap_current_items,
    gap_current_primitives,
)
from pynamit.simulation.electrodynamics.gap_elements import CapElements
from pynamit.simulation.electrodynamics.gap_evolution import (
    gap_circuit_basis,
    gap_linkage_evolution,
    separate_rim_slopes,
)
from pynamit.simulation.electrodynamics.gap_grazing import (
    check_incoming_potential,
    oblique_grazing_curve,
)
from pynamit.simulation.electrodynamics.gap_inductance import gap_inductance, gap_radial_rule
from pynamit.simulation.electrodynamics.gap_ionosphere import (
    gap_ionosphere_currents,
    gap_ionosphere_rows,
    gap_ionospheric_forcing,
    gap_resistance_work,
    gap_sheet_tensors,
)
from pynamit.simulation.electrodynamics.gap_return import gap_return_integrals, gap_return_moments
from pynamit.simulation.electrodynamics.gap_shape import (
    shaped_boundary_voltage,
    shaped_gap_boundary,
)
from pynamit.simulation.electrodynamics.gap_shear import (
    check_rim_voltage,
    close_cap_rim,
    shear_return,
)
from pynamit.simulation.electrodynamics.gap_stream import eliminate_stream
from pynamit.simulation.electrodynamics.gap_tubes import (
    footprint_density,
    traced_tube_chart,
    tube_currents,
    tube_strip_currents,
)
from pynamit.simulation.electrodynamics.gap_volume import (
    crossing_inductance,
    crossing_sheet_patches,
    shaped_inductance,
    shaped_sheet_patches,
)
from pynamit.simulation.electrodynamics.ionospheric_closure import (
    electric_field_on_grid,
    joule_heating_from_current,
    perpendicular_resistance_tensor,
    wind_to_vector_E_tensor,
)
from pynamit.simulation.evolution import _boolean_option, _integer_option


def _driver_times(inputs, times):
    """Split at the knots of every piecewise-linear drive."""
    if times.ndim != 1 or not times.size or not np.isfinite(times).all():
        raise ValueError("Supply a finite vector of output times in seconds.")
    if times[0] < 0 or np.any(np.diff(times) <= 0):
        raise ValueError("Output times must be nonnegative and strictly increasing.")
    if inputs.config.alfven_speed is not None:
        raise ValueError("Specify alfven_speed only in evolve_inductive_gap.")
    if inputs.config.magnetic_boundary_shielding:
        raise ValueError("The gap uses an open magnetic exterior without shielding.")
    extra = set(inputs) - {"conductance", "u", "gap_boundary"}
    if extra:
        raise ValueError(f"Unsupported inductive gap inputs {sorted(extra)}.")
    if "conductance" not in inputs or inputs["conductance"].sizes["time"] != 1:
        raise ValueError("Gap evolution requires one fixed conductance sample.")
    knots = [np.array([0.0, times[-1]])]
    for key, dataset in inputs.items():
        t = dataset.time.values
        if t[0] > 0:
            raise ValueError(f"Provide {key} at t=0, including any initial zero.")
        knots.append(t[(t > 0) & (t < times[-1])])
    return np.unique(np.concatenate(knots))


def _wind_field(inputs, currents, times, *, full=False):
    """Return -u × B at R_I, retaining the radial part on request."""
    wind = evaluate_projected_input(
        inputs, "u", times, grid=currents["grid"], interpolation=True, include_derived=False
    )
    velocity = np.stack((wind["u_theta"], wind["u_phi"]))
    motional = wind_to_vector_E_tensor(currents["field"])
    return np.einsum("abp,bpt->apt", motional if full else motional[1:], velocity)


def _ionosphere_sampling(inputs, degree, order, columns, refinement):
    """Resolve K · E_wind and K · R K on the lower footprints.

    Use the degree of the product for the two latitude rules.
    In longitude the axial dipole preserves azimuthal order.
    Keep the magnetic shells and upper boundary independent.
    """
    work_degree = 2 * degree
    edge = 0
    synthesis = 0
    for key, source, components in (
        ("conductance", inputs.geometry.conductance_basis, 1),
        ("u", inputs.geometry.horizontal_basis, 2),
    ):
        if key not in inputs:
            continue
        if source.kind == "CS":
            edge = max(edge, source.root_basis.cells_per_edge)
            continue
        if source.kind != "SH":
            raise ValueError(f"Gap sampling requires an SH or CS basis for {key}.")

        synthesis += components * source.coefficient_count
        n, m = np.asarray(source.n), np.asarray(source.m)
        columns = max(columns, 2 * (int(m.max()) + 1))
        if key == "u":
            work_degree = max(work_degree, degree + int(n.max()))
            continue

        # Resistance depends nonlinearly on both log coordinates.
        # Allow ten harmonics of their spatial variation. Ignore
        # projection roundoff only for sizing this extra bandwidth.
        logs = inputs.input_series.get_entry("conductance", 0.0)
        floor = 1e-12 if source.root_basis.schmidt_quasi_normalized else 0.0
        active = np.any([np.abs(np.asarray(v)) > floor for v in logs.values()], axis=0)
        log_degree = int(n.max(where=active, initial=0))
        log_order = int(m.max(where=active, initial=0))
        harmonics = 10
        work_degree = max(work_degree, 2 * degree + harmonics * log_degree)
        columns = max(columns, 2 * order + harmonics * log_order + 2)

    # Each added sheet degree raises the work degree by two.
    cap, closed = gap_ionosphere_rows((work_degree + 1) // 2)
    return (
        refinement * max(cap, edge),
        refinement * max(closed, edge),
        refinement * max(columns, 4 * edge),
        synthesis,
    )


def _check_workspace(workspace):
    """Check dense allocations before building the circuits."""
    limit = int(os.environ.get("PYNAMIT_GAP_RSS_LIMIT", 768 * 2**20))
    if workspace > limit:
        raise MemoryError(
            f"Dense gap trajectory needs about {workspace / 2**20:.0f} MiB, "
            f"above the {limit / 2**20:g} MiB budget. Reduce resolution or output samples."
        )


def assemble_shaped_gap(
    inputs,
    output_times,
    flux,
    *,
    alfven_speed,
    magnetic_degree,
    magnetic_order=None,
    max_order,
    closed_count,
    cap_degree,
    stream_degree,
    load_degree,
    load_order=None,
    stream_order=None,
    intervals=12,
    radial_order=3,
    volume_rows=26,
    surface_rows=36,
    chart=None,
    shape_power=1,
    physical_stream=True,
    radiation="launch",
    magnetic_return="shear",
    elements: CapElements | None = None,
    cap_stream_degree=None,
):
    """Assemble circuits and wind forcing on a stationary two-cap gap.

    flux is one-cap Wb/rad sampled uniformly in apex longitude from
    zero. Its integral sets the size, not the nominal RM of the
    input grid. Keep one regular fold at each longitude. Use the
    same traced_tube_chart for different shapes of a fixed field.
    shape_power=2 is a control at unchanged connectivity.
    The sheet uses the unscaled apex polar factor by default.
    physical_stream=False uses the rescaled-coordinate factor.
    Match the shear load locally ("launch") or at the radial ends
    of the same magnetic paths ("asymptote"). The latter omits
    propagation and storage between launch and the outgoing line.
    With launch matching, magnetic_return="shear" uses the local
    transverse field and harmonic continuation without lobe paths.
    Use magnetic_return="lobes" to reproduce the path control.

    Optional CapElements(U, n) localize the shear boundary in the
    fixed band 0 <= tau**2 <= U. Use n regular current profiles and
    two voltage profiles per voltage cell, plus polar modes. To
    resolve a stationary contour with all three fields, use a
    shared current edge. For a curve varying with apex longitude,
    CapElements.from_flux(..., contour_flux=q0) maps the midpoint
    edge to q0 on the given enclosure. For example,
    use cap_degree=n+5, load_degree=2*elements.voltage_count+7 and
    elements.band_rows+20 rows on the surface and in the volume.
    Supply bounds covering the planned motion before assembly.
    Optional voltage breaks also split the local stream. Set
    cap_stream_degree to the number of smooth cap slopes retained
    alongside one integrated slope per voltage cell. The belt
    keeps stream_degree. All these slopes are condensed once.

    H dy/dt + D y = forcing. The physical amplitudes Q y contain
    the aligned items followed by the incremental stream in A.
    The induced upper flux is C y (Wb). The sampled lower sheet
    coefficients are lift @ Q @ y + offset. Use tube_strip_currents
    with tubes and the first len(items) amplitudes for signed A/rad.
    Supply fixed conductances and optional winds. Use evolve_shaped_gap
    for independent incident flux and voltage histories on this cut.
    """
    times = np.asarray(output_times, dtype=float)
    knots = _driver_times(inputs, times)
    if "gap_boundary" in inputs:
        raise ValueError(
            "Spherical gap_boundary data require the prepared sphere. "
            "Supply incident_flux and generator on the actual cut."
        )
    ri = inputs.config.RI
    rim = _apex_rim(inputs.main_field, ri, flux)
    magnetic_degree = _integer_option(magnetic_degree, name="magnetic_degree")
    max_order = _integer_option(max_order, name="max_order", minimum=0)
    closed_count = _integer_option(closed_count, name="closed_count")
    cap_degree = _integer_option(cap_degree, name="cap_degree")
    stream_degree = _integer_option(stream_degree, name="stream_degree")
    if cap_stream_degree is not None:
        cap_stream_degree = _integer_option(cap_stream_degree, name="cap_stream_degree")
        if elements is None:
            raise ValueError("A separate cap stream degree requires local elements.")
    load_degree = _integer_option(load_degree, name="load_degree")
    intervals = _integer_option(intervals, name="intervals")
    radial_order = _integer_option(radial_order, name="radial_order")
    volume_rows = _integer_option(volume_rows, name="volume_rows", minimum=4)
    surface_rows = _integer_option(surface_rows, name="surface_rows")
    physical_stream = _boolean_option(physical_stream, name="physical_stream")
    if load_order is not None:
        load_order = _integer_option(load_order, name="load_order", minimum=max_order)
    if magnetic_order is None:
        magnetic_order = magnetic_degree
    magnetic_order = _integer_option(magnetic_order, name="magnetic_order", minimum=max_order)
    if magnetic_order > magnetic_degree or (
        inputs.main_field.kind == "igrf" and magnetic_order != magnetic_degree
    ):
        raise ValueError("Use magnetic_order <= magnetic_degree, with equality for IGRF.")
    if stream_order is None:
        stream_order = magnetic_order
    stream_order = _integer_option(stream_order, name="stream_order", minimum=magnetic_order)
    if max_order > magnetic_degree or len(rim.longitude) <= 2 * max(stream_order, load_order or 0):
        raise ValueError(
            "Resolve current orders in the magnetic basis and all phases in longitude."
        )
    if volume_rows < closed_count or surface_rows < max(stream_degree, closed_count, load_degree):
        raise ValueError("Resolve the regular profiles in the shell and sheet quadratures.")
    if chart is None:
        field = inputs.main_field
        if field.kind == "igrf" and not getattr(field, "traced", False):
            field = TracedMainField(field, ri)
        chart = traced_tube_chart(field, ri, rim.longitude)
    field = chart["field"]
    if (
        field is not inputs.main_field and getattr(field, "base", None) is not inputs.main_field
    ) or chart["ri"] != ri:
        raise ValueError("The tube chart must use the input field and footprint radius.")
    basis = SHBasis(magnetic_degree, magnetic_order)
    # Use the actual rim for the reference radius even if no RM
    # was set during input preparation.
    # The shaped primitive evaluates each closed mode in its local
    # normalized flux coordinate. The scalar ratio is the reference
    # ratio used by the corresponding spherical basis.
    if elements is not None:
        if magnetic_return != "shear" or radiation != "launch":
            raise ValueError("Local elements require the matched shear boundary.")
        n = elements.count
        nv = elements.voltage_count
        if (
            cap_degree <= n
            or load_degree < 2 * nv + 2
            or surface_rows - elements.band_rows
            < max(4, load_degree - 2 * nv, cap_degree - n, cap_stream_degree or 0)
            or volume_rows - elements.band_rows < max(4, cap_degree - n)
        ):
            raise ValueError(
                "Reserve polar current, voltage and quadrature modes beyond the swept region."
            )
    items = gap_current_items(
        max_order,
        closed_count,
        cap_degree,
        current_basis="flux",
        radius_ratio=ri / rim.reference_radius,
        cap_profile="primitive",
        elements=elements,
    )
    b = shaped_gap_boundary(
        field,
        items,
        ri,
        rim,
        basis,
        alfven_speed=alfven_speed,
        rows=surface_rows,
        load_degree=load_degree,
        load_order=load_order,
        shape_power=shape_power,
        radiation=radiation,
        magnetic_return=magnetic_return,
        elements=elements,
    )
    tubes = tube_currents(chart, items, b, rows=max(40, 2 * closed_count + 4))
    v = shaped_inductance(
        chart, tubes, b, rows=volume_rows, intervals=intervals, order=radial_order
    )
    patches = partial(
        shaped_sheet_patches,
        chart,
        tubes,
        basis,
        rows=surface_rows,
        physical=physical_stream,
        stream_degree=stream_degree,
        stream_order=stream_order,
        cap_stream_degree=cap_stream_degree,
    )
    work, wind, projection, area = 0.0, 0.0, 0.0, 0.0
    for patch in patches():
        closure = evaluate_projected_input(inputs, "conductance", 0.0, grid=patch["grid"])
        R, _ = gap_sheet_tensors(patch["field"], closure["etaP"], closure["etaH"])
        work += gap_resistance_work(patch, R)
        if "u" in inputs:
            wind += gap_ionospheric_forcing(patch, _wind_field(inputs, patch, knots))
        projection += patch["stream_projection"]
        area += patch["area"].sum()
        del patch
    if "u" not in inputs:
        wind = np.zeros((len(work), len(knots)))
    lift, offset, D, forcing = eliminate_stream(
        projection,
        work,
        wind,
        stream_order=stream_order if cap_stream_degree is not None else None,
    )
    D[: len(items), : len(items)] += b["load"]["D"]
    n = len(basis.n)
    Q = separate_rim_slopes(block_diag(b["Q"], np.eye(n)), v["H"], items, n)
    H = Q.T @ v["H"] @ Q
    C = v["C"] @ Q
    interface = _interface(b["upper"], b["load"], items, alfven_speed)
    interface.update(
        neutral_edge_tests=b["upper"]["neutral_edge_tests"],
        inductive_voltage=b["line"],
        edge_inductive_voltage=b["rim_line"],
    )
    return dict(
        H=(H + H.T) / 2,
        D=Q.T @ D @ Q,
        forcing=Q.T @ forcing,
        Q=Q,
        C=C,
        F=C.T @ b["magnetic"]["G"],
        Br=v["Br"] @ Q,
        patches=patches,
        knots=knots,
        items=items,
        boundary=b,
        interface=interface,
        tubes=tubes,
        lift=lift,
        offset=offset,
        area=area,
        sheet_work=work,
        wind=wind,
        condition=v["condition"],
        exterior_condition=v["exterior_condition"],
    )


def _integrate_port(
    system, port, output_times, driver_times, generator, incident_flux, flux_factor=None
):
    """Add incident flux to linkage and generator to voltage work."""
    times = np.asarray(output_times, dtype=float)
    wind_times = system["knots"]
    drive = wind_times if driver_times is None else np.asarray(driver_times, dtype=float)
    for t in (drive, times):
        if t.ndim != 1 or not t.size or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
            raise ValueError("Supply finite, strictly increasing time vectors.")
    if drive[0] != 0 or drive[-1] < times[-1] or times[0] < 0 or times[-1] > wind_times[-1]:
        raise ValueError("Both histories must cover the trajectory starting at zero.")
    knots = np.union1d(wind_times, drive)
    # Keep the left slope at the end of the shorter drive history.
    knots = knots[knots <= min(drive[-1], wind_times[-1])]
    Q = system["Q"][: len(system["items"])]

    def interpolate(x, source, target, rows):
        if x is None:
            return np.zeros((rows, len(target)))
        x = np.asarray(x, dtype=float)
        if x.shape != (rows, len(source)) or not np.isfinite(x).all():
            raise ValueError(f"Supply {rows} finite coefficients per driver time.")
        return np.array([np.interp(target, source, row) for row in x])

    size = len(system["H"])
    flux = interpolate(incident_flux, drive, knots, system["F"].shape[1])
    forcing = interpolate(system["forcing"], wind_times, knots, size)
    if isinstance(generator, dict):
        if "band" not in port or set(generator) != {"potential", "edge_potential"}:
            raise ValueError("Supply potential and edge_potential on a lower coupling sphere.")
        _crossing_voltages(port, **generator)
        g = {}
        for name in ("", "edge_"):
            key = name + "potential"
            count = port[name + "values"].shape[1]
            g[key] = interpolate(generator[key], drive, knots, count)
        forcing += gap_interface_forcing(system, **g)
        samples = {k: interpolate(v, knots, times, len(v)) for k, v in g.items()}
    else:
        g = interpolate(generator, drive, knots, len(port["K"]))
        if "band" not in port:
            check_rim_voltage(port["neutral_edge_tests"], port["edge_values"].T @ g)
        forcing -= Q.T @ (port["J"].T @ g)
        samples = interpolate(g, knots, times, len(g))
    if flux_factor is not None:
        # The radial Green formulation stores external Br in tesla.
        flux /= flux_factor[:, None]
    state = gap_linkage_evolution(
        system["H"],
        system["F"],
        system["D"],
        knots,
        flux,
        forcing,
        times,
        initial_amplitudes=np.zeros(size),
        return_rates=True,
        resolve_fast_modes=bool(port.get("tau_tie")),
    )
    return state, samples


def evolve_shaped_gap(
    system, output_times, *, driver_times=None, generator=None, incident_flux=None
):
    """Evolve a fixed surface from zero initial self field.

    Supply independent histories as (coefficient, time) arrays on
    driver_times, defaulting to the assembly knots. generator is twice
    the incident shear voltage in the cap load basis (V). incident_flux
    is the imposed normal perturbation in the same decaying harmonic
    trace basis as C (Wb). It excludes the induced field and is distinct
    from the background open flux per longitude used to select tubes.

    The return includes incoming and outgoing voltage coefficients,
    the two scalar traces with the Faraday correction, the total flux
    and its derivative. All time axes are last. A constant initial
    imposed flux is already present at the start of the trajectory.
    """
    times = np.asarray(output_times, dtype=float)
    boundary = system["boundary"]
    port = system["interface"]
    state, g = _integrate_port(system, port, times, driver_times, generator, incident_flux)
    currents = system["Q"][: len(system["items"])] @ state["amplitudes"]
    total = state["external"] + system["C"] @ state["amplitudes"]
    rate = state["external_rate"] + system["C"] @ state["amplitude_rate"]
    voltage = shaped_boundary_voltage(boundary, currents, rate, reference=g)
    return dict(
        **state,
        time=times,
        aligned=currents,
        total_flux=total,
        total_flux_rate=rate,
        voltage=voltage,
        incoming=g / 2,
        outgoing=voltage["coefficients"] - g / 2,
    )


def _interface(upper, load, items, alfven_speed):
    """Use one work pairing for cap nodes and for both open edges."""
    return {
        "K": load["K"],
        "factor": load.get("factor"),
        "J": load["J"],
        "values": load["cap_values"],
        "edge_values": load["sheet_values"],
        "owner": load["owner"],
        "jr": upper["jr"],
        "area": upper["area"],
        "tau": upper["tau"],
        "branch": upper["branch"],
        "longitude": upper["longitude"],
        "theta": np.asarray(upper["grid"].theta),
        "phi": np.asarray(upper["grid"].phi),
        "edge_current": upper["edge_current"],
        "edge_weight": upper["sheet_weight"],
        "edge_branch": upper["sheet_branch"],
        "edge_longitude": upper["sheet_longitude"],
        "item_kind": np.array([item[0] for item in items]),
        "alfven_speed": float(alfven_speed),
    }


def _assemble_traced_cut(
    inputs,
    times,
    rim,
    rc,
    interval,
    speed,
    *,
    chart,
    alfven_speed,
    cap_degree,
    closed_count,
    load_degree,
    max_order,
    load_order,
    stream_degree,
    stream_order,
    radial_nodes_per_piece,
    radial_pieces,
    ionosphere_refinement,
    reconstruct,
):
    """Assemble paired crossings below a stationary traced OCB.

    Use current per label interval, including the physical flux
    Jacobian in the conversion to FAC. The apex longitude labels
    the same tube at both ends. The magnetic sphere is complete
    even when the wave ports occupy only part of it.
    """
    knots = _driver_times(inputs, times)
    ri = inputs.config.RI
    basis = inputs.geometry.poloidal_basis
    n = np.asarray(basis.n)
    degree, order = int(max(n)), int(max(abs(basis.m)))
    if inputs.main_field.kind == "igrf" and degree != order:
        raise ValueError("Use all magnetic orders for IGRF.")
    if not np.isfinite(alfven_speed) or alfven_speed <= 0:
        raise ValueError("Supply a positive finite upper Alfvén speed in m/s.")
    if speed is not None and (not np.isfinite(speed) or speed <= 0):
        raise ValueError("Supply a finite positive arc speed in m/s.")

    cap = _integer_option(cap_degree, name="cap_degree")
    closed = _integer_option(closed_count, name="closed_count")
    load_degree = _integer_option(load_degree, name="load_degree", minimum=cap + 2)
    m = _integer_option(order if max_order is None else max_order, name="max_order", minimum=0)
    if m > order:
        raise ValueError("max_order cannot exceed the magnetic order.")
    wave_order = _integer_option(
        m + 2 if load_order is None else load_order, name="load_order", minimum=m
    )
    stream = _integer_option(
        max(degree, closed, cap) if stream_degree is None else stream_degree, name="stream_degree"
    )
    stream_order = _integer_option(
        order if stream_order is None else stream_order, name="stream_order", minimum=order
    )
    refinement = _integer_option(ionosphere_refinement, name="ionosphere_refinement")
    intervals = _integer_option(
        6 if radial_pieces is None else radial_pieces, name="radial_pieces"
    )
    nodes = _integer_option(
        4 if radial_nodes_per_piece is None else radial_nodes_per_piece,
        name="radial_nodes_per_piece",
        minimum=2,
    )
    columns = len(rim.longitude)
    if columns <= 2 * max(wave_order, stream_order):
        raise ValueError("Resolve all stream and load orders in apex longitude.")
    rows = max(16, 2 * degree + 2, 2 * closed + 2, 2 * cap + 4)
    surface = max(rows, 2 * load_degree + 4, 2 * stream + 4)
    # The lower sheet integrates FAC and stream functions. Its
    # quadrature is independent of the upper voltage resolution.
    bottom = refinement * max(20, rows, 2 * stream + 4)
    field = inputs.main_field
    if chart is not None:
        traced = chart["field"]
        if traced is not field and getattr(traced, "base", None) is not field:
            raise ValueError("Use a traced chart of the input main field.")
        field = traced
    elif field.kind == "igrf" and not getattr(field, "traced", False):
        tracer = IGRFTraceField if type(field) is MainField else TracedMainField
        field = tracer(field, ri)
    chart = crossing_chart(field, ri, rc, rim, interval, speed, chart=chart)
    a, b = chart["tau_tie"], chart["tau_o"]
    items = gap_current_items(
        m,
        closed,
        cap,
        current_basis="flux",
        cap_profile="flux",
        radius_ratio=ri / rc,
        tau_o=b,
        tau_tie=a,
    )
    # Traced metrics mix Fourier orders. A voltage difference in
    # any resolved phase can drive a ribbon even if the lower FAC
    # truncation has no long legs of that order. The three sheet
    # amplitudes then enter Q only in their cancelling combination.
    if a and wave_order > m:
        edge = "sheet_fold_" if a < b else "sheet_"
        for k in range(m + 1, wave_order + 1):
            for phase in ("cos", "sin"):
                for name in ("sheet_tied", edge + "north", edge + "south"):
                    items.append((name, a, k, phase))
    tubes = crossing_tubes(chart, items)
    regions = len(tubes["regions"])
    size = len(items) + ((2 * regions - 1) * stream + 1) * (2 * stream_order + 1) - 1
    points = 2 * regions * columns * bottom
    active = 2 * columns * surface * (1 + int(a < b))
    modes = 2 * load_degree * (2 * wave_order + 1) * (1 + int(a < b))
    volume = len(items) + n.size * (nodes + 1)
    # Peak allocations occur at different stages. The wave solve
    # retains gradients only until the magnetic adjoint is built.
    # Count both gradient components for a reconstructed system.
    wave = 4 * modes**2 + active * (6 * modes + 6 * n.size + 2 * len(items))
    samples = modes * (3 if reconstruct else 1)
    sheet = (
        6 * volume**2
        + 12 * size**2
        + 4 * modes**2
        + active * (samples + 6 * n.size + 2 * len(items) + 10 * len(times))
        + points * (3 * size + len(items) + 10 * len(times) + 4 * len(knots))
    )
    _check_workspace(8 * max(wave, sheet))

    upper, load = traced_crossing_load(
        chart, items, alfven_speed, wave_order, load_degree, surface
    )
    Q = gap_circuit_basis(
        field, items, ri, rc, n.size, upper=upper, hemispheric=True, lobe_loss=load["D"]
    )
    arcs = connector = None
    if a:
        arcs = crossing_arcs(
            chart, items, basis, wave_order, rows=rows, intervals=intervals, order=nodes - 1
        )
        if wave_order:
            test = connector_tests(upper, wave_order)
            connector = dict(tests=test, path=arcs["edge_path"])
    line, edge, moments = shear_return(
        upper, load, basis, alfven_speed, wave_order, load_degree, connector=connector
    )
    if not reconstruct:
        del load["gradient"]
    H, F, traces = crossing_inductance(
        chart, tubes, basis, moments, arcs, Q, rows=rows, intervals=intervals, order=nodes - 1
    )
    scale = np.sqrt(H.diagonal())
    spectrum = np.linalg.eigvalsh(H / np.outer(scale, scale))
    if not np.all(np.isfinite(spectrum)) or spectrum[0] <= 0:
        raise ValueError("Refine the traced gap quadrature for positive circuit inductance.")

    interface = _interface(upper, load, items, alfven_speed)
    factor = rc**2 / (n * (n + 1))
    interface.update(
        inductive_voltage=line * factor,
        edge_inductive_voltage=edge * factor,
        labels=load["labels"],
        edge_theta=upper["sheet_grid"].theta,
        edge_phi=upper["sheet_grid"].phi,
    )
    for key in (
        "neutral_edge_tests",
        "band",
        "tau_o",
        "tau_tie",
        "edge_tau",
        "edge_name",
        "physical_tau",
        "edge_physical_tau",
        "edge_solve",
        "edge_response",
    ):
        if key in upper:
            interface[key] = upper[key]

    # Retain the physical sheet for the same field readout as a
    # dipole. Accumulate its free stream projection patch by patch.
    theta, phi, area, closed_mask, band = np.empty((5, points))
    field_array = np.empty((3, points))
    jr = np.empty((len(items), points))
    current = np.empty((2, size, points))
    projection = 0.0
    for j, p in enumerate(
        crossing_sheet_patches(
            chart, tubes, basis, rows=bottom, stream_degree=stream, stream_order=stream_order
        )
    ):
        r = slice(j * columns * bottom, (j + 1) * columns * bottom)
        theta[r], phi[r], area[r] = p["grid"].theta, p["grid"].phi, p["area"]
        closed_mask[r], band[r] = p["closed"], p["band"]
        field_array[:, r], jr[:, r], current[:, :, r] = p["field"], p["jr"], p["current"]
        projection += p["stream_projection"]
    grid = SphericalGrid(theta=theta, phi=phi)
    currents = dict(
        grid=grid,
        field=field_array,
        jr=jr,
        current=current,
        area=area,
        closed=closed_mask.astype(bool),
        band=band.astype(bool),
        stream_projection=projection,
    )
    closure = evaluate_projected_input(inputs, "conductance", 0.0, grid=grid)
    etaP, etaH = np.asarray(closure["etaP"]), np.asarray(closure["etaH"])
    resistance, pedersen = gap_sheet_tensors(field_array, etaP, etaH)
    work = gap_resistance_work(currents, resistance)
    wind = np.zeros((size, len(knots)))
    if "u" in inputs:
        wind = gap_ionospheric_forcing(currents, _wind_field(inputs, currents, knots))
    # The inverse projection enters the work twice. A ratio below
    # sqrt(eps) can lose the entire quadratic form in roundoff.
    lift, offset, D, forcing = eliminate_stream(
        projection, work, wind, rcond=np.sqrt(np.finfo(float).eps)
    )
    D[: len(items), : len(items)] += load["D"]
    attrs = dict(
        RI_m=ri,
        RM_m=rim.reference_radius,
        coupling_radius_m=rc,
        coupling_interval_s=float(interval),
        ground_radius_m=EARTH_RADIUS_M,
        alfven_speed_m_s=float(alfven_speed),
        tau_tie=a,
        tau_o=b,
        cap_degree=cap,
        closed_count=closed,
        max_order=m,
        load_degree=load_degree,
        load_order=wave_order,
        stream_degree=stream,
        stream_order=stream_order,
        radial_pieces=intervals,
        radial_nodes_per_piece=nodes,
        upper_longitudes=columns,
        upper_cap_rows=surface,
        longitudes=columns,
        shell_cap_rows=rows,
        cap_rows=bottom,
        upper_closure="shear",
        current_basis="tube_measure",
        cap_profile="flux",
        radial_coordinate="log_radius",
        arc_return="constant_apex_longitude",
        minimum_scaled_eigenvalue=float(spectrum[0]),
        scaled_condition=float(spectrum[-1] / spectrum[0]),
    )
    if speed is not None:
        attrs["arc_speed_m_s"] = float(speed)
    system = dict(
        H=H,
        D=Q.T @ D @ Q,
        Q=Q,
        F=F,
        forcing=Q.T @ forcing,
        knots=knots,
        external=np.zeros((len(n), len(knots))),
        currents=currents,
        resistance=resistance,
        pedersen=pedersen,
        etaP=etaP,
        wind=wind,
        items=items,
        upper_loss=load["D"],
        attrs=attrs,
        interface=interface,
        curve=None,
        lift=lift,
        offset=offset,
        circuit_traces=traces,
        crossing_chart=chart,
        tubes=tubes,
    )
    if reconstruct:
        system.update(upper=upper, load=load, etaH=etaH, arcs=arcs, field=field)
    return system


def assemble_gap(
    inputs,
    output_times,
    *,
    alfven_speed,
    cap_degree,
    closed_count,
    load_degree,
    max_order,
    load_order=None,
    ionosphere_refinement=1,
    stream_degree=None,
    stream_order=None,
    current_basis=None,
    radial_nodes_per_piece=None,
    radial_pieces=None,
    geometric_radial=False,
    radial_coordinate="crossing",
    cap_profile=None,
    reconstruct=False,
    upper_closure="shear",
    outer_radius=None,
    coupling_radius=None,
    coupling_interval=0.0,
    arc_speed=None,
    open_flux=None,
    chart=None,
):
    """Build the same physical operators for evolution and field probes.

    For a dipole or IGRF set coupling_radius (m) below the last
    closed apex RM to expose independent band and cap wave ports.
    A positive coupling_interval (s) ties arcs traversed within
    that time at the specified uniform arc_speed (m/s). Use
    the shear closure and global profiles. An omitted radius
    or coupling_radius=RM retains the ordinary solver.

    For a traced lower cut, open_flux can specify the outer
    rim per apex longitude. Optionally reuse a traced_tube_chart
    on the same grid. The two physical limits may vary with
    longitude. Each region must exist at all longitudes or none.
    Traced current amplitudes prescribe A per unit tube label
    and radian of apex longitude. Only the active wave patches
    have incoming voltages. The connector uses a return at
    constant apex longitude on the sphere.

    The trajectory only needs boundary moments. A reconstruction
    retains the volume sources and upper voltage tests as well.

    ``upper_closure`` selects the boundary of the open lines at R_M.
    ``"shear"`` uses independent cap loads, the current primitive,
    the minimum transverse magnetic field for the delivered current,
    and a decaying potential remainder. Include the normal component
    of the shear field in both the magnetic moments and voltage.
    The remaining choices are comparison and reconstruction tools.
    ``"common"`` is the original single Alfvén sheet on R_M, whose two
    halves share their value where the last closed line touches R_M,
    with crossing-cosine cap currents and separatrix line currents.
    ``"hemispheric"`` gives each cap its own Alfvén load
    (``gap_hemispheric_load``), cap currents regular in the flux
    coordinate (``FluxCapProfile``), a line current on the last open
    lines of each cap, which enters that cap's load at its edge, a line
    current on the last closed line, which runs between the hemispheres
    and enters neither load, and zero net current into each cap. It is
    available for the dipole. With ``"continued"``, use the same cap
    loads and replace the magnetic return by the equivalent sheet of
    inclined open currents (dipole or traced IGRF, see
    ``gap_return_integrals``). With ``"lobes"`` stretch each
    arc within its own lobe and solve the neutral rim currents
    algebraically through the load order, including any phases
    beyond the volume order. All two-cap models return data under
    ``interface`` (``gap_interface_state``). The electrical input
    ``incoming_potential`` is the open-circuit voltage of the cap
    loads. Separately, ``external_Br`` drives the magnetic linkage.
    It is the regular external field on R_M, excluding the field
    of the gap currents.
    """
    times = np.asarray(output_times, dtype=float)
    knots = _driver_times(inputs, times)
    RI = inputs.config.RI
    RM = inputs.config.RM if outer_radius is None else outer_radius
    rim = None
    if open_flux is not None:
        if coupling_radius is None or outer_radius is not None:
            raise ValueError("Specify a lower coupling radius with open_flux in assemble_gap.")
        columns = max(48, 4 * (int(max(abs(inputs.geometry.poloidal_basis.m))) + 2))
        if chart is not None:
            columns = len(chart["phi"])
        rim = _apex_rim(inputs.main_field, RI, open_flux, sphere_columns=columns)
        RM = rim.reference_radius
    if RM is None or not np.isfinite(RM) or RM <= RI:
        raise ValueError("Specify open_flux or a finite RM above RI.")
    rc = RM if coupling_radius is None else float(coupling_radius)
    if not np.isfinite(rc) or not RI < rc <= RM:
        raise ValueError("Require RI < coupling_radius <= RM in metres.")
    crossing = rc < RM
    if not crossing and (chart is not None or open_flux is not None):
        raise ValueError("Use assemble_shaped_gap for an open-flux boundary without a lower cut.")
    traced_cut = crossing and (
        inputs.main_field.kind == "igrf"
        or chart is not None
        or (rim is not None and not rim.spherical)
    )
    if current_basis is None:
        current_basis = "flux" if traced_cut or open_flux is not None else "legendre"
    tau_o, tau_tie = None, 0.0
    if crossing:
        if inputs.main_field.kind not in ("dipole", "igrf"):
            raise NotImplementedError("Crossing lines require a dipole or IGRF main field.")
        if "gap_boundary" in inputs:
            raise ValueError("Supply incident data at the cut, not a gap_boundary at RM.")
        if upper_closure != "shear" or cap_profile not in (None, "flux"):
            raise ValueError("A lower cut uses upper_closure='shear' and cap_profile='flux'.")
        cap_profile = "flux"
        if traced_cut:
            if current_basis != "flux" or geometric_radial or radial_coordinate != "crossing":
                raise ValueError("Use flux currents and the traced radial elements on this cut.")
            if rim is None:
                count = max(48, 4 * (int(max(abs(inputs.geometry.poloidal_basis.m))) + 2))
                phi = chart["phi"] if chart is not None else np.arange(count) * (360 / count)
                radii = np.full_like(phi, RM)
                density = open_flux_per_longitude(inputs.main_field, radii, phi)
                rim = _ApexRim(phi, radii, density, 2 * np.pi * np.mean(density))
            return _assemble_traced_cut(
                inputs,
                times,
                rim,
                rc,
                coupling_interval,
                arc_speed,
                chart=chart,
                alfven_speed=alfven_speed,
                cap_degree=cap_degree,
                closed_count=closed_count,
                load_degree=load_degree,
                max_order=max_order,
                load_order=load_order,
                stream_degree=stream_degree,
                stream_order=stream_order,
                radial_nodes_per_piece=radial_nodes_per_piece,
                radial_pieces=radial_pieces,
                ionosphere_refinement=ionosphere_refinement,
                reconstruct=reconstruct,
            )
        ocb = separatrix_magnetic_latitude(inputs.main_field, RI, RM)
        _, tau_o = band_boundary(inputs.main_field, RI, rc, ocb)
        if coupling_interval != 0 and arc_speed is None:
            raise ValueError("Specify arc_speed in m/s for the short-arc connector.")
        if arc_speed is not None:
            tau_tie = connector_limit(rc, tau_o, coupling_interval, arc_speed)
    elif coupling_interval != 0 or arc_speed is not None:
        raise ValueError("Short arcs require a coupling_radius below RM.")
    if "gap_boundary" in inputs:
        if not np.isclose(RM, inputs.config.RM, rtol=1e-10, atol=0):
            raise ValueError("Spherical gap_boundary data require a cut at the prepared RM.")
        rc = RM = inputs.config.RM
    if not np.isfinite(alfven_speed) or alfven_speed <= 0:
        raise ValueError("Supply a positive finite upper Alfvén speed in m/s.")
    if upper_closure not in ("common", "hemispheric", "continued", "lobes", "shear"):
        raise ValueError("Choose 'shear', 'lobes', 'continued', 'hemispheric' or 'common'.")
    shear = upper_closure == "shear"
    shared_rim = upper_closure in ("shear", "lobes")
    voltage_correction = shared_rim or upper_closure == "continued"
    hemispheric = upper_closure != "common"
    if cap_profile is None:
        cap_profile = "primitive" if shear else ("flux" if hemispheric else "crossing")
    if cap_profile not in (("flux", "primitive") if hemispheric else ("crossing",)):
        raise ValueError(
            "Two cap loads use 'flux' or 'primitive', the common load uses 'crossing'."
        )
    basis = inputs.geometry.poloidal_basis
    n = np.asarray(basis.n)
    degree = int(n.max())
    order = int(np.max(basis.m))
    if max_order is None:
        max_order = order
    max_order = _integer_option(max_order, name="max_order", minimum=0)
    if max_order > order:
        raise ValueError("max_order cannot exceed the magnetic order.")
    cap_degree = _integer_option(cap_degree, name="cap_degree")
    closed_count = _integer_option(closed_count, name="closed_count")
    load_degree = _integer_option(load_degree, name="load_degree")
    if crossing and tau_tie < tau_o and load_degree < cap_degree + 3:
        raise ValueError("Resolve both band edges with load_degree >= cap_degree + 3.")
    refinement = _integer_option(ionosphere_refinement, name="ionosphere_refinement")
    if radial_nodes_per_piece is None:
        # On the top piece R_M - r scales as z^4. Even a product
        # of two degree-p profiles in normalized height times dr
        # can then contain z^(8p+3). Local splines have their own
        # pieces at the knots and are at most cubic on each.
        # Keep the usual 16-point rule for low degrees and splines.
        radial_nodes_per_piece = 16 if current_basis == "local" else max(16, 4 * closed_count)
    radial_nodes_per_piece = _integer_option(
        radial_nodes_per_piece, name="radial_nodes_per_piece", minimum=2
    )
    if stream_degree is not None:
        stream_degree = _integer_option(stream_degree, name="stream_degree")
        if stream_order is None:
            stream_order = order
        stream_order = _integer_option(stream_order, name="stream_order", minimum=order)
    elif stream_order is not None:
        raise ValueError("Specify stream_degree when setting stream_order.")
    field = inputs.main_field
    if load_order is None:
        load_order = max_order + (2 if field.kind == "igrf" else 0)
    load_order = _integer_option(load_order, name="load_order", minimum=max_order)
    # There are two sets of cap profiles and one combined rim.
    # The potential basis has 2N-1 tests per phase before gauge
    # removal. Dipole phases decouple exactly.
    orders = load_order if field.kind == "igrf" else max_order
    if hemispheric:
        if not voltage_correction and field.kind != "dipole":
            raise NotImplementedError("The hemispheric closure is implemented for the dipole.")
        # Each cap has load_degree voltage functions per phase (one
        # fewer at m = 0, where the cap is neutral) against
        # cap_degree + 1 current profiles and the edge current.
        if load_degree < cap_degree + 2:
            raise ValueError("Use load_degree >= cap_degree + 2 for the hemispheric load.")
    else:
        tests = (2 * load_degree - 1) * (2 * orders + 1)
        patterns = (2 * cap_degree + 3) * (2 * max_order + 1)
        if tests < patterns:
            raise ValueError("Increase load_degree to resolve the cap and rim currents.")
    reference = None
    columns = 4 * order + 2
    if field.kind == "igrf":
        if degree != order:
            raise ValueError("IGRF requires every magnetic order through Nmax.")
        columns = max(32, 2 * (degree + 2), 4 * max_order)
    elif field.kind != "dipole":
        raise ValueError("Use a dipole or IGRF background for inductive gap evolution.")

    # Estimate dense K, loads, input synthesis, sampled histories
    # and the augmented exponential before constructing shells.
    cap_rows, closed_rows, ion_columns, synthesis = _ionosphere_sampling(
        inputs, degree, order, columns, refinement
    )
    if stream_degree is not None:
        ion_columns += 2 * refinement * (stream_order - order)
        cap_rows = max(cap_rows, refinement * (stream_degree + 2))
        closed_rows = max(closed_rows, refinement * (stream_degree + 2))
    upper_rows, shell_rows, shell_closed_rows = 64, 28, 48
    if crossing:
        shell_rows = max(shell_rows, 2 * (cap_degree + 2))
        upper_rows = max(upper_rows, 2 * load_degree)
        cap_rows = max(cap_rows, refinement * shell_rows)
    if current_basis == "local":
        # Sample the same piecewise profiles on both spheres and
        # through the volume. The lower refinement stays independent.
        shell_rows = max(shell_rows, 8 * (cap_degree + 1))
        shell_closed_rows = max(shell_closed_rows, 8 * closed_count)
        upper_rows = max(upper_rows, shell_rows)
        cap_rows = max(cap_rows, refinement * shell_rows)
        closed_rows = max(closed_rows, refinement * shell_closed_rows)
    upper_columns = max(columns, 4 * load_order)
    # Resolve products with the magnetic test harmonics.
    upper_rows = max(upper_rows, (degree + load_degree + 2) // 2)
    # Match local voltage functions to local cap currents.
    # A high Legendre mode can be poorly resolved by a spline
    # with the same number of coefficients as a global polynomial.
    local_load = field.kind == "igrf" and current_basis == "local" and not hemispheric
    if local_load:
        # Resolve the work of local voltage profiles independently
        # of the shell quadrature and the aligned current basis.
        upper_rows = max(upper_rows, 4 * load_degree)
    load_count = (2 * load_degree - 1) * (2 * load_order + 1) - 1
    if hemispheric:
        load_count = 2 * load_degree * (2 * load_order + 1) - 2
    points = 2 * (cap_rows + closed_rows) * ion_columns
    count = (2 * max_order + 1) * (closed_count + 2 * cap_degree + 4 + hemispheric) + n.size
    panels = 1
    if crossing:
        panels = 2 + int(0 < tau_tie < tau_o)
        points = 2 * (panels * cap_rows + closed_rows) * ion_columns
        per_phase = closed_count + 2 * (cap_degree + 2)
        if tau_tie:
            per_phase += cap_degree + 2
        if tau_tie < tau_o:
            per_phase += 2 * (cap_degree + 3)
            load_count *= 2
        count = (2 * max_order + 1) * per_phase + n.size
    # The radial rule subdivides at each interior spline knot.
    # Each new knot can add at most one piece. Allow for the dense
    # cumulative integrals and two copies of the shell moments.
    split = 3.0
    if radial_coordinate == "flux" and radial_pieces is None:
        radial_pieces = 1
    if radial_pieces is not None:
        radial_pieces = _integer_option(radial_pieces, name="radial_pieces")
    pieces = radial_pieces or max(1, int(np.ceil(degree * (RM - RI) / (split * RI))))
    if current_basis == "local":
        pieces += max(0, closed_count - 4)
    if crossing and 0 < tau_tie < tau_o:
        # Upper bound on the additional geometric panels in sigma.
        pieces += max(0, int(np.ceil(np.log(1 / (4 * tau_tie)) / np.log(4))))
    shells = pieces * radial_nodes_per_piece
    workspace = 8 * (
        6 * shells**2
        + 2 * shells * (count - n.size) * n.size
        + 4 * count * points
        + 18 * count**2
        + 2 * max_order * (4 * count + 5 * knots.size + 6 * times.size)
        + points * (synthesis + 4 * knots.size + 10 * times.size)
        + load_count * (2 * load_count + 2 * upper_rows * upper_columns)
        + load_count * n.size
    )
    if crossing:
        # Gradients, lifted fields, work arrays and trace readout.
        active = 2 * upper_columns * (upper_rows + 2) * (1 + int(tau_tie < tau_o))
        # Band and cap lifts are formed on disjoint point sets.
        work_arrays = 10 if tau_tie < tau_o else 18
        workspace += 8 * active * (work_arrays * load_count + 2 * count + 6 * times.size)
    if voltage_correction:
        workspace += 8 * (8 if shear else 2) * (upper_rows + 1) * upper_columns * n.size
    if stream_degree is not None:
        streams = ((2 * panels + 1) * stream_degree + 1) * (2 * stream_order + 1) - 1
        sheet_count = count - n.size + streams
        workspace += 8 * (4 * max(0, streams - n.size) * points + 8 * sheet_count**2)
    _check_workspace(workspace)

    if field.kind == "igrf":
        reference = MainField(kind="dipole", epoch=field.epoch)
        field = TracedMainField(field, RI)
    external = np.zeros((n.size, knots.size))
    g = np.zeros_like(external)
    if "gap_boundary" in inputs:
        boundary = inputs.input_series.get_entry("gap_boundary", knots, interpolation=True)
        external = np.asarray(boundary["external_Br"])
        g = np.asarray(boundary["incoming_potential"])
        # Finite work needs zero slope along B where the lines graze:
        # across the fold of the common sheet, and per unit flux at
        # the edge of each cap for the hemispheric loads.
        check_incoming_potential(field, RM, basis, g)
    items = gap_current_items(
        max_order,
        closed_count,
        cap_degree,
        current_basis=current_basis,
        cap_profile=cap_profile,
        radius_ratio=RI / rc,
        tau_o=tau_o,
        tau_tie=tau_tie,
    )
    # Match a narrow cap current to the line current it approaches.
    flux_weighted_sheets = field.kind == "igrf"
    if crossing:
        upper = band_cap_upper(
            field,
            RI,
            rc,
            ocb,
            items=items,
            tau_tie=tau_tie,
            band_count=upper_rows,
            cap_count=upper_rows,
            longitude_count=upper_columns,
        )
    else:
        upper = gap_upper_boundary(
            field,
            items,
            RI,
            RM,
            cap_count=upper_rows,
            longitude_count=upper_columns,
            flux_weighted_sheets=flux_weighted_sheets,
        )
    curve = None
    if reference is not None:
        curve = oblique_grazing_curve(field, upper)
        # Differentiate positions through the fold. The two
        # one-sided electric fields remain independent.
        upper["gradient_map"] = gap_grazing_gradient(upper, upper_columns)
    # Only aligned currents deliver charge to the upper sheet.
    fac = slice(0, len(items))
    density = np.sum(upper["field"] ** 2, axis=0) / (MU0 * alfven_speed**2)
    connector = None
    if hemispheric:
        if crossing:
            load = crossing_load(field, items, upper, alfven_speed, load_order, load_degree)
            crossing_constraints(upper, load, items, load_order)
            connector = connector_return(field, basis, upper, load_order)
        else:
            load = gap_hemispheric_load(
                upper,
                density,
                load_degree=load_degree,
                max_order=load_order,
                sheet_basis=None if voltage_correction else basis,
            )
            if shared_rim:
                close_cap_rim(upper, load, items, load_order)
        if shear:
            if not crossing:
                load["factor"] = cho_factor(load["K"])
            bulk, edge, moments = shear_return(
                upper, load, basis, alfven_speed, load_order, load_degree, connector=connector
            )
            # W and V use the reference sphere. The radial Green
            # solver tests against physical gradients (one factor 1/R).
            load["sheet_moments"] = moments / rc
        elif voltage_correction:
            bulk, edge = gap_return_integrals(field, upper, basis, separate_lobes=shared_rim)
            load["sheet_moments"] = gap_return_moments(upper, bulk, edge)
    else:
        load = gap_alfven_load(
            upper,
            density,
            load_degree=load_degree,
            max_order=load_order,
            sheet_basis=basis,
            local_profiles=local_load,
            retain_values=False,
        )
    upper_loss = load["D"]
    upper_moments = load["sheet_moments"]
    interface = None
    if hemispheric:
        # Crossings of the open lines on R_M and the two cap edges.
        interface = _interface(upper, load, items, alfven_speed)
        interface.update(
            edge_theta=np.asarray(upper["sheet_grid"].theta),
            edge_phi=np.asarray(upper["sheet_grid"].phi),
        )
        if voltage_correction:
            # Phi = w + R_M^2 I dot(B_r) / [l(l+1)]. Reuse the same
            # moments for the adjoint after projecting the currents.
            scale = rc**2 / (n * (n + 1))
            bulk *= scale
            edge *= scale
            interface.update(inductive_voltage=bulk, edge_inductive_voltage=edge)
        if shared_rim:
            interface["neutral_edge_tests"] = upper["neutral_edge_tests"]
        if crossing:
            interface["labels"] = load["labels"]
            for key in (
                "band",
                "tau_o",
                "tau_tie",
                "edge_tau",
                "edge_name",
                "edge_solve",
                "edge_response",
            ):
                if key in upper:
                    interface[key] = upper[key]
    if not reconstruct:
        del load
    Q = gap_circuit_basis(
        field,
        items,
        RI,
        rc,
        n.size,
        upper=upper,
        hemispheric=hemispheric,
        lobe_loss=upper_loss if shared_rim else None,
    )
    radial = gap_radial_rule(
        RI,
        rc,
        degree,
        nodes_per_piece=radial_nodes_per_piece,
        split=split,
        items=items,
        pieces=radial_pieces,
        geometric=geometric_radial,
        coordinate=radial_coordinate,
    )
    magnetic = gap_inductance(
        field,
        items,
        RI,
        rc,
        basis,
        equivalent_degree=degree,
        cap_count=shell_rows,
        closed_count=shell_closed_rows,
        longitude_count=columns,
        reference_field=reference,
        flux_weighted_sheets=flux_weighted_sheets,
        radial_rule=radial,
        upper_moments=upper_moments,
    )
    if tau_tie:
        add_connector_energy(
            magnetic,
            field,
            items,
            RI,
            rc,
            basis,
            tau_tie,
            nodes_per_piece=radial_nodes_per_piece,
            longitude_count=columns,
            connector=connector,
        )
    if cap_profile == "primitive":
        Q = separate_rim_slopes(Q, magnetic["H"], items, n.size)
    H = Q.T @ magnetic["H"] @ Q
    F = Q.T @ magnetic["F"]
    if connector is not None:
        # Work on the narrow ribbons is small compared to either
        # leg. Use the independently integrated Stokes rows.
        columns_loop = np.nonzero(Q[connector["rows"]])[1]
        work = connector["work"] @ Q
        H[columns_loop] = work
        H[:, columns_loop] = work.T
        F[columns_loop] = connector["incident"][: len(columns_loop)]
    # Keep the two magnetic traces. Shell sources and the full
    # circuit matrices are no longer needed during time evolution.
    P_inner, P_outer = magnetic["P_inner"], magnetic["P_outer"]
    if reconstruct:
        # Keep the radial Green sources without a second energy matrix.
        for key in ("H", "F", "toroidal", "poloidal"):
            del magnetic[key]
    else:
        del magnetic
    scale = np.sqrt(np.diag(H))
    spectrum = np.linalg.eigvalsh(H / np.outer(scale, scale))
    if spectrum[0] <= 0:
        raise ValueError("Gap inductance is not positive definite on the independent circuits.")

    # The lower stream and the volume quadrature both need dense
    # samples. Allocate the stream only after releasing the shells.
    currents = gap_ionosphere_currents(
        field,
        items,
        RI,
        rc,
        basis,
        equivalent_degree=degree,
        cap_count=cap_rows,
        closed_count=closed_rows,
        longitude_count=ion_columns,
        reference_field=reference,
        flux_weighted_sheets=flux_weighted_sheets,
        stream_degree=stream_degree,
        stream_order=stream_order,
        keep_coordinates=reconstruct,
    )
    grid = currents["grid"]
    closure = evaluate_projected_input(inputs, "conductance", 0.0, grid=grid)
    etaP, etaH = np.asarray(closure["etaP"]), np.asarray(closure["etaH"])
    resistance, pedersen = gap_sheet_tensors(currents["field"], etaP, etaH)
    D = gap_resistance_work(currents, resistance)
    forcing = np.zeros((len(D), knots.size))
    if "u" in inputs:
        forcing = gap_ionospheric_forcing(currents, _wind_field(inputs, currents, knots))
    wind = forcing.copy()
    lift = offset = None
    if stream_degree is not None:
        lift, offset, D, forcing = eliminate_stream(
            currents["stream_projection"],
            D,
            forcing,
            closure_projection=currents["closure_projection"],
            rcond=np.sqrt(np.finfo(float).eps) if crossing else None,
        )
    D[fac, fac] += upper_loss
    D = Q.T @ D @ Q

    # Generator voltage does work against the delivered current.
    # Incident magnetic flux enters only through F in the linkage.
    if "gap_boundary" in inputs:
        cap = basis.scalar_evaluation_operator(upper["grid"], persist=False)
        rim = basis.scalar_evaluation_operator(upper["sheet_grid"], persist=False)
        forcing[fac] += gap_upper_potential_forcing(upper, cap.matmat(g), rim.matmat(g))
    attrs = dict(
        RI_m=RI,
        RM_m=RM,
        ground_radius_m=EARTH_RADIUS_M,
        alfven_speed_m_s=float(alfven_speed),
        cap_degree=cap_degree,
        closed_count=closed_count,
        max_order=max_order,
        load_degree=load_degree,
        load_order=load_order,
        load_basis="spline" if local_load else "jacobi",
        upper_closure=upper_closure,
        cap_profile=cap_profile,
        current_basis=current_basis,
        circuit_basis="rim_slopes" if cap_profile == "primitive" else "closed_first",
        radial_pieces=radial["edges"].size - 1,
        radial_spacing="geometric" if geometric_radial else "linear",
        radial_coordinate=radial_coordinate,
        rim_basis="apex_flux" if flux_weighted_sheets else "fourier",
        upper_longitudes=upper_columns,
        radial_nodes=radial["radius"].size,
        radial_nodes_per_piece=radial_nodes_per_piece,
        shell_cap_rows=shell_rows,
        shell_closed_rows=shell_closed_rows,
        upper_cap_rows=upper_rows,
        ionosphere_refinement=refinement,
        cap_rows=cap_rows,
        closed_rows=closed_rows,
        longitudes=ion_columns,
        shell_longitudes=columns,
        minimum_scaled_eigenvalue=float(spectrum[0]),
        scaled_condition=float(spectrum[-1] / spectrum[0]),
    )
    if crossing:
        attrs.update(
            coupling_radius_m=rc,
            coupling_interval_s=float(coupling_interval),
            tau_o=tau_o,
            tau_tie=tau_tie,
            ocb_latitude_deg=ocb,
            grazing_latitude_deg=upper["grazing_latitude"],
        )
        if arc_speed is not None:
            attrs["arc_speed_m_s"] = float(arc_speed)
    if stream_degree is not None:
        attrs.update(stream_degree=stream_degree, stream_order=stream_order)
    system = dict(
        H=H,
        F=F,
        D=D,
        Q=Q,
        forcing=Q.T @ forcing,
        external=external,
        knots=knots,
        currents=currents,
        wind=wind,
        items=items,
        resistance=resistance,
        pedersen=pedersen,
        etaP=etaP,
        lift=lift,
        offset=offset,
        P_inner=P_inner,
        P_outer=P_outer,
        upper_loss=upper_loss,
        attrs=attrs,
        curve=curve,
        interface=interface,
    )
    if connector is not None:
        # Preserve the small normal flux of the ribbon also in
        # field readout and the inductive part of the port voltage.
        interior = Q.T @ P_inner
        exterior = Q.T @ P_outer
        exterior[columns_loop] = connector["trace"]
        interior[columns_loop] = connector["trace"] * (RI / rc) ** n
        system["circuit_traces"] = interior, exterior
    if interface is not None and "gap_boundary" in inputs:
        cap = basis.scalar_evaluation_operator(upper["grid"], persist=False)
        rim = basis.scalar_evaluation_operator(upper["sheet_grid"], persist=False)
        interface["reference_potential"] = np.asarray(cap.matmat(g))
        interface["edge_reference_potential"] = np.asarray(rim.matmat(g))
    if reconstruct:
        system.update(
            field=field,
            reference=reference,
            magnetic=magnetic,
            upper=upper,
            load=load,
            generator=g,
            etaH=etaH,
        )
    return system


def gap_interface_state(
    system, y, knot=None, *, upper_Br_rate=None, potential=None, edge_potential=None
):
    """Return the state of the open-line interface on R_M.

    On a lower sphere, pass the same sampled generator potential
    and edge_potential as in gap_interface_forcing. The voltage
    jump fixes an instantaneous transfer between the two edges
    of each OCB. Only active crossings enter the wave interface.
    The band mask and edge_name distinguish the electrical sides.
    The inner edge is shared at zero interval. The two OCB edges
    may have different incoming voltages.

    For independent circuit amplitudes ``y`` (columns allowed) of a
    system assembled with two cap loads, evaluate at
    the cap crossings on R_M and on the two cap edges
    (``system["interface"]``):

    * ``current``: radial current density delivered through R_M, A/m^2,
      positive outward. Per unit flux this is the field-aligned
      current that leaves the gap along each open line.
    * ``edge_current``: line current on the last open lines of each
      cap, A per radian of magnetic longitude, positive outward.
      Shear and lobes include neutral pairs through load order.
      The corresponding change of the passing current is opposite
      on each leg, leaving its total current in the gap unchanged.
    * ``load_potential``, ``edge_load_potential``: the voltage drop phi
      across the load, -div_perp(Sigma_A grad_perp phi) = current
      with Sigma_A d_n phi = edge_current, gauge fixed per cap.
    * ``potential``, ``edge_potential``: Phi = Phi_ref + phi, adding
      the open-circuit potential of the outside at driver knot
      ``knot`` when present.

    In the matched shear model the outgoing wave carries
    Phi - Phi_ref / 2 and the incoming wave Phi_ref / 2. This
    convention refers to the load voltage, which does not determine
    the rotational electric field. The caller must also account for
    magnetic driving and edge work when coupling to an outer model.

    For shear, continued and lobes this is the load voltage w.
    Give the rate of the *total* upper radial field in harmonic order
    (T/s, same trailing axes as y) to also get ``scalar_potential`` and
    ``edge_scalar_potential``. These give the gradient part of E_t on
    each cap. Faraday fixes the rotational part from the same rate.
    """
    interface = system.get("interface")
    if interface is None:
        raise ValueError("Interface data require two independent cap loads.")
    aligned = interface["jr"].shape[0]
    currents = (system["Q"] @ np.asarray(y))[:aligned]
    if potential is None and edge_potential is None:
        return _cap_voltages(interface, currents, upper_Br_rate, knot)
    if "band" not in interface or knot is not None:
        raise ValueError("Use sampled voltages on a lower cut without a driver knot.")
    drive = _crossing_voltages(interface, potential, edge_potential)
    if drive["potential"].shape[1:] != currents.shape[1:]:
        raise ValueError("Supply one voltage sample per state.")
    return _cap_voltages(interface, currents, upper_Br_rate, drive=drive)


def _crossing_voltages(port, potential, edge_potential):
    """Require an open-circuit sample for every active point."""
    bulk, edge = np.asarray(potential), np.asarray(edge_potential)
    if (
        bulk.ndim not in (1, 2)
        or bulk.shape[0] != len(port["area"])
        or edge.shape != (len(port["edge_weight"]), *bulk.shape[1:])
        or bulk.dtype.kind not in "iuf"
        or edge.dtype.kind not in "iuf"
        or not np.isfinite(bulk).all()
        or not np.isfinite(edge).all()
    ):
        raise ValueError("Supply finite voltages for all crossings and edges.")
    if port["tau_tie"] == 0:
        south, north = np.split(edge[port["edge_name"] == "inner"], 2)
        if not np.allclose(south, north, rtol=1e-12, atol=1e-12):
            raise ValueError("Supply a single band voltage at the grazing fold.")
    return {"potential": bulk, "edge_potential": edge}


def _cap_voltages(interface, currents, rate, knot=None, *, drive=None):
    """Match the local load and add the reciprocal induction voltage.

    The voltage operator and the total trace rate are in dual units.
    The spherical Green integral uses T/s and the tube chart Wb/s.
    """
    rhs = interface["J"] @ currents
    if interface["factor"] is None:
        coefficients = np.linalg.solve(interface["K"], rhs)
    else:
        coefficients = cho_solve(interface["factor"], rhs)
    edge_current = interface["edge_current"].T @ currents
    if drive is not None and "edge_solve" in interface:
        tests = interface["neutral_edge_tests"]
        transfer = -cho_solve(interface["edge_solve"], tests @ drive["edge_potential"])
        directions = tests / interface["edge_weight"]
        edge_current += directions.T @ transfer
        coefficients += interface["edge_response"] @ transfer
    state = {
        "coefficients": coefficients,
        "current": interface["jr"].T @ currents,
        "edge_current": edge_current,
        "load_potential": interface["values"].T @ coefficients,
        "edge_load_potential": interface["edge_values"].T @ coefficients,
    }
    if rate is not None:
        if "inductive_voltage" not in interface:
            raise ValueError("This closure has no inductive voltage correction.")
        rate = np.asarray(rate)
        if rate.shape != (interface["inductive_voltage"].shape[1], *currents.shape[1:]):
            raise ValueError("Supply a total upper_Br_rate in harmonic order for each state.")
    for name, reference in (("", "reference_potential"), ("edge_", "edge_reference_potential")):
        potential = state[name + "load_potential"]
        if knot is not None and reference in interface:
            value = interface[reference][:, knot]
            potential = potential + (value if potential.ndim == 1 else value[:, None])
        if drive is not None:
            potential = potential + drive[name + "potential"]
        state[name + "potential"] = potential
        if rate is not None:
            state[name + "scalar_potential"] = (
                potential + interface[name + "inductive_voltage"] @ rate
            )
        if "band" in interface:
            incoming = (
                np.zeros_like(potential) if drive is None else 0.5 * drive[name + "potential"]
            )
            state[name + "incoming"] = incoming
            state[name + "outgoing"] = incoming + state[name + "load_potential"]
    return state


def gap_interface_forcing(system, potential, edge_potential):
    """Return the circuit forcing of an outside open-circuit potential.

    ``potential`` (V) at the cap crossings and ``edge_potential`` at
    the edges of ``system["interface"]`` give the current-conjugate
    open-circuit voltage (w_ref for the continued return), which may
    differ between caps except that shear and lobes need equal edge
    voltages in the resolved neutral modes. An imposed jump would
    require a separate algebraic current offset. Trailing axes
    are allowed. The result,
    -<j_i, Phi_ref> in watt per unit amplitude of each independent
    circuit, replaces or adds to ``system["forcing"]``. This is how an
    outer model drives the gap in two-way coupling. A current source
    J_src on the open lines corresponds to Phi_ref = Y_A^-1 J_src.
    On a lower sphere, use both sides of the OCB in edge order.
    The open-circuit voltages may jump. Pass these same samples
    to gap_interface_state to recover the edge current transfer.
    Since Phi_ref is only paired with currents, each cap's constant
    does no work.
    """
    interface = system.get("interface")
    if interface is None:
        raise ValueError("Interface data require two independent cap loads.")
    potential, edge_potential = np.asarray(potential), np.asarray(edge_potential)
    if "band" in interface:
        _crossing_voltages(interface, potential, edge_potential)
    elif "neutral_edge_tests" in interface:
        check_rim_voltage(
            interface["neutral_edge_tests"],
            edge_potential.reshape(len(interface["edge_weight"]), -1),
        )
    work = interface["jr"] @ (
        potential * interface["area"].reshape((-1,) + (1,) * (potential.ndim - 1))
    ) + interface["edge_current"] @ (
        edge_potential * interface["edge_weight"].reshape((-1,) + (1,) * (edge_potential.ndim - 1))
    )
    aligned = interface["jr"].shape[0]
    return -(system["Q"][:aligned].T @ work)


def ionosphere_fields(inputs, system, times, y, *, full=False):
    """Recover the physical sheet, wind-frame heating and model E."""
    currents = system["currents"]
    sheet = y
    if system["lift"] is not None:
        # Algebraic stream currents can respond at zero linkage.
        offset = np.array([np.interp(times, system["knots"], row) for row in system["offset"]])
        sheet = system["lift"] @ y + offset
    K = currents["current"].transpose(0, 2, 1) @ sheet
    resistance = system["resistance"]
    if full:
        # The radial row comes from the same perpendicular Ohm law.
        # This stays regular where B0 has no radial component.
        B0 = currents["field"]
        unit = B0 / np.linalg.norm(B0, axis=0)
        resistance = perpendicular_resistance_tensor(system["etaP"], system["etaH"], unit)[:, 1:]
    E = electric_field_on_grid(K, resistance[..., None])
    heating = joule_heating_from_current(K, system["etaP"][:, None], system["pedersen"][..., None])
    if "u" in inputs:
        E += _wind_field(inputs, currents, times, full=full)
    return sheet, K, E, heating


def _assemble_tube_gap(inputs, times, rim, options):
    """Resolve sheet, volume and load quadratures on one curved cut."""
    if (
        options.get("current_basis") != "flux"
        or options.get("cap_profile") not in (None, "primitive")
        or options.get("geometric_radial", False)
        or options.get("radial_coordinate", "crossing") != "crossing"
    ):
        raise ValueError(
            "A shaped cut uses flux currents, primitive caps and its own radial elements."
        )
    basis = inputs.geometry.poloidal_basis
    n, m = int(max(basis.n)), int(max(abs(basis.m)))

    def count(name, default=None, minimum=1):
        x = options.get(name)
        return _integer_option(default if x is None else x, name=name, minimum=minimum)

    order = count("max_order", m, 0)
    load_order = count("load_order", order + 2, order)
    stream_order = count("stream_order", m, m)
    load_degree = count("load_degree")
    closed = count("closed_count")
    cap = count("cap_degree")
    stream = count("stream_degree", max(n, closed, cap))
    if load_degree < cap + 2:
        raise ValueError("Use load_degree >= cap_degree + 2 for the hemispheric load.")
    if count("ionosphere_refinement", 1) != 1:
        raise ValueError(
            "The shaped integrals share the longitude samples. Refine open_flux instead."
        )
    intervals = count("radial_pieces", 12)
    nodes = count("radial_nodes_per_piece", 4, 2)
    rows = max(26, 2 * n + 2, 2 * closed)
    surface = max(36, 2 * stream + 2, 2 * load_degree + 2, rows)
    columns = len(rim.longitude)
    points = surface * columns
    # Condense the volume one interval at a time. Only one of the
    # four sheet patches is materialized when evaluating the fields.
    aligned = (2 * order + 1) * (closed + 2 * cap + 5)
    magnetic = len(basis.n)
    load = 2 * load_degree * (2 * load_order + 1) - 2
    sheet = aligned + (3 * stream + 1) * (2 * stream_order + 1) - 1
    size = aligned + (1 + nodes) * magnetic
    _check_workspace(
        8
        * (
            4 * size**2
            + 8 * sheet**2
            + 3 * load**2
            + 12 * (aligned + magnetic) ** 2
            + points * (4 * sheet + 2 * load + 12 * magnetic + 48 * len(times))
        )
    )
    system = assemble_shaped_gap(
        inputs,
        times,
        rim,
        alfven_speed=options["alfven_speed"],
        magnetic_degree=n,
        magnetic_order=m,
        max_order=order,
        load_degree=load_degree,
        load_order=load_order,
        cap_degree=cap,
        closed_count=closed,
        stream_degree=stream,
        stream_order=stream_order,
        intervals=intervals,
        radial_order=nodes - 1,
        volume_rows=rows,
        surface_rows=surface,
    )
    H = system["H"]
    scale = np.sqrt(H.diagonal())
    spectrum = np.linalg.eigvalsh(H / np.outer(scale, scale))
    if spectrum[0] <= 0:
        raise ValueError("Gap inductance is not positive definite on the independent circuits.")
    system["attrs"] = dict(
        RI_m=inputs.config.RI,
        ground_radius_m=EARTH_RADIUS_M,
        alfven_speed_m_s=float(options["alfven_speed"]),
        cap_degree=cap,
        closed_count=closed,
        max_order=order,
        load_degree=load_degree,
        load_order=load_order,
        load_basis="jacobi",
        stream_order=stream_order,
        stream_degree=stream,
        upper_closure="shear",
        current_basis="flux",
        cap_profile="primitive",
        circuit_basis="rim_slopes",
        radial_pieces=intervals,
        radial_nodes_per_piece=nodes,
        radial_coordinate="log_polar_radius",
        upper_cap_rows=surface,
        upper_longitudes=columns,
        shell_cap_rows=rows,
        longitudes=columns,
        minimum_scaled_eigenvalue=float(spectrum[0]),
        scaled_condition=float(spectrum[-1] / spectrum[0]),
    )
    return system


def _shaped_footprints(inputs, system, times, y, longitude):
    """Recover sheet traces one patch at a time."""
    offset = np.array([np.interp(times, system["knots"], row) for row in system["offset"]])
    sheet = system["lift"] @ y + offset
    variables = []
    for patch in system["patches"]():
        grid = patch["grid"]
        closure = evaluate_projected_input(inputs, "conductance", 0.0, grid=grid)
        etaP, etaH = np.asarray(closure["etaP"]), np.asarray(closure["etaH"])
        resistance, pedersen = gap_sheet_tensors(patch["field"], etaP, etaH)
        K = patch["current"].transpose(0, 2, 1) @ sheet
        E = electric_field_on_grid(K, resistance[..., None])
        heating = joule_heating_from_current(K, etaP[:, None], pedersen[..., None])
        if "u" in inputs:
            E += _wind_field(inputs, patch, times)
        jr = footprint_density(system["items"], longitude, patch, y)
        closed = np.full(len(jr), patch["closed"])
        variables.append((grid.theta, grid.phi, patch["area"], closed, jr, E[0], E[1], heating))
        del patch
    return (sheet, *(np.concatenate(v) for v in zip(*variables, strict=True)))


def _record_bands(trajectory, widths, longitude, maps, aligned):
    """Count the physical footprint line once in each signed strip."""
    trajectory.coords["ocb_half_width"] = ("ocb_half_width", widths, {"units": "degree"})
    trajectory.coords["ocb_hemisphere"] = ["north", "south"]
    trajectory.coords["ocb_longitude"] = ("ocb_longitude", longitude, {"units": "degree"})
    unit = {"units": "A rad-1", "positive": "outward"}
    for name, matrix in maps.items():
        dims = ("time", "ocb_hemisphere")
        if name != "line":
            dims += ("ocb_half_width",)
        trajectory[f"ocb_{name}_current"] = (
            (*dims, "ocb_longitude"),
            np.moveaxis(matrix @ aligned, -1, 0),
            unit,
        )
    band = (
        trajectory.ocb_open_current + trajectory.ocb_closed_current + trajectory.ocb_line_current
    )
    trajectory["ocb_band_current"] = band.assign_attrs(unit)


def evolve_gap(
    inputs,
    output_times,
    *,
    open_flux=None,
    ocb_half_widths=None,
    driver_times=None,
    generator=None,
    incident_flux=None,
    **options,
):
    """Integrate from rest with a fixed set of open tubes."""
    times = np.asarray(output_times, dtype=float)
    RI = inputs.config.RI
    basis = inputs.geometry.poloidal_basis
    n = np.asarray(basis.n)
    RM = inputs.config.RM
    rim = None
    native = generator is not None or incident_flux is not None
    if driver_times is not None and not native:
        raise ValueError("Supply generator or incident_flux with driver_times.")
    if native and "gap_boundary" in inputs:
        raise ValueError("Supply either gap_boundary or generator and incident_flux.")
    if (native or open_flux is not None) and options.get("upper_closure", "shear") != "shear":
        raise ValueError("Open flux and native incident histories require the shear closure.")
    if open_flux is not None:
        columns = max(
            48 if inputs.main_field.kind == "igrf" else 16, 4 * (int(max(abs(basis.m))) + 2)
        )
        if options.get("chart") is not None:
            columns = len(options["chart"]["phi"])
        rim = _apex_rim(inputs.main_field, RI, open_flux, sphere_columns=columns)
        RM = rim.reference_radius
        if options.get("stream_degree") is None:
            options["stream_degree"] = max(
                int(n.max()), options["cap_degree"], options["closed_count"]
            )
    if options.get("current_basis") is None:
        lower = options.get("coupling_radius") is not None and options["coupling_radius"] != RM
        use_flux = open_flux is not None or (
            lower and (inputs.main_field.kind == "igrf" or options.get("chart") is not None)
        )
        options["current_basis"] = "flux" if use_flux else "legendre"
    shaped = rim is not None and not rim.spherical
    # Keep the same finite current space as a spherical rim deforms.
    # Legacy SH drivers are defined on the prepared sphere only.
    if shaped and "gap_boundary" in inputs:
        raise ValueError(
            "Spherical gap_boundary data require the prepared RM. "
            "Supply generator and incident_flux on a shaped cut."
        )
    cut = options.get("coupling_radius")
    crossing = cut is not None and cut != RM
    if crossing:
        # A shaped last returning apex still meets a spherical port.
        shaped = False
    tubes = open_flux is not None and "gap_boundary" not in inputs and not crossing
    if tubes and (
        options.get("coupling_interval", 0) != 0 or options.get("arc_speed") is not None
    ):
        raise ValueError("Short arcs require a coupling_radius below RM.")
    if tubes:
        system = _assemble_tube_gap(inputs, times, rim, options)
        if not shaped:
            system["attrs"]["RM_m"] = RM
    else:
        if (
            crossing
            and rim is not None
            and (not rim.spherical or inputs.main_field.kind == "igrf")
        ):
            system = assemble_gap(inputs, times, open_flux=rim, **options)
        else:
            system = assemble_gap(inputs, times, outer_radius=RM, **options)
        RM = system["attrs"].get("coupling_radius_m", system["attrs"]["RM_m"])
    interface = system["interface"]
    H, F, D = system["H"], system["F"], system["D"]
    factor = RM**2 / (n * (n + 1))
    g = None
    if tubes or native:
        state, g = _integrate_port(
            system,
            interface,
            times,
            driver_times,
            generator,
            incident_flux,
            flux_factor=None if tubes else factor,
        )
    else:
        state = gap_linkage_evolution(
            H,
            F,
            D,
            system["knots"],
            system["external"],
            system["forcing"],
            times,
            initial_amplitudes=np.zeros(H.shape[0]),
            resolve_fast_modes=crossing and bool(interface["tau_tie"]),
            return_rates=interface is not None and "inductive_voltage" in interface,
        )
    y = system["Q"] @ state["amplitudes"]
    drive = None
    if crossing and g is not None:
        drive = (
            g
            if isinstance(g, dict)
            else {name + "potential": interface[name + "values"].T @ g for name in ("", "edge_")}
        )
    aligned = y[: len(system["items"])]
    shift = inputs.geometry.solid_harmonics.regular_reference_shift_factors
    if tubes:
        b = system["boundary"]
        sheet, theta, phi, area, closed, jr, Etheta, Ephi, heating = _shaped_footprints(
            inputs, system, times, y, rim.longitude
        )
        load_work = b["load"]["D"] @ aligned
        # The imposed trace extends through the interior as the
        # regular solid harmonic with that normal flux on the cut.
        potential = b["magnetic"]["regular_potential"] @ state["external"]
        Br = system["Br"] @ state["amplitudes"]
        Br -= (n / RM**2 * (RI / RM) ** (n - 1))[:, None] * potential
    else:
        currents = system["currents"]
        grid = currents["grid"]
        theta, phi = np.asarray(grid.theta), np.asarray(grid.phi)
        area, closed = currents["area"], currents["closed"]
        sheet, _, (Etheta, Ephi), heating = ionosphere_fields(inputs, system, times, y)
        jr = currents["jr"].T @ aligned
        load_work = system["upper_loss"] @ aligned
        if "circuit_traces" in system:
            interior, exterior = system["circuit_traces"]
            inner = interior.T @ state["amplitudes"]
        else:
            inner = system["P_inner"].T @ y
        Br = (n * (n + 1) / RI)[:, None] * inner
        Br += np.asarray(shift(RM, RI))[:, None] * state["external"]
    ground = np.asarray(shift(RI, EARTH_RADIUS_M))[:, None] * Br
    space = ("time", "point")
    harmonics = ("time", "harmonic")
    trajectory = xr.Dataset(
        data_vars={
            "amplitude": (("time", "circuit"), state["amplitudes"].T),
            "linkage": (("time", "circuit"), state["linkage"].T),
            "magnetic_energy": ("time", state["energy"], {"units": "J"}),
            "Br": (harmonics, Br.T, {"units": "T"}),
            "ground_Br": (harmonics, ground.T, {"units": "T"}),
            "jr": (
                space,
                jr.T,
                {"units": "A m-2", "long_name": "radial volume current excluding rims"},
            ),
            "E_theta": (space, Etheta.T, {"units": "V m-1"}),
            "E_phi": (space, Ephi.T, {"units": "V m-1"}),
            "joule_heating": (space, heating.T, {"units": "W m-2"}),
            "joule_power": ("time", area @ heating, {"units": "W"}),
            "closed_joule_power": ("time", (area * closed) @ heating, {"units": "W"}),
            "alfven_power": ("time", np.sum(aligned * load_work, axis=0), {"units": "W"}),
        },
        coords={
            "time": ("time", times, {"units": "s", "time_origin": inputs.config.t0}),
            "theta": ("point", theta, {"units": "degree"}),
            "phi": ("point", phi, {"units": "degree"}),
            "area": ("point", area, {"units": "m2"}),
            "closed_line": ("point", closed),
            "degree": ("harmonic", n),
            "order": ("harmonic", np.asarray(basis.m)),
            "harmonic": ("harmonic", np.arange(n.size), {"basis": "geometry.poloidal_basis"}),
        },
        attrs=system["attrs"],
    )
    trajectory.attrs.update(termination="linear" if shaped else "sphere", reference_radius_m=RM)
    if rim is not None:
        trajectory.attrs["open_flux_Wb"] = rim.total
        trajectory.coords["apex_longitude"] = (
            "apex_longitude",
            rim.longitude,
            {"units": "degree"},
        )
        trajectory["open_flux_per_longitude"] = (
            "apex_longitude",
            rim.density,
            {"units": "Wb rad-1"},
        )
        trajectory["last_returning_apex"] = ("apex_longitude", rim.radius, {"units": "m"})
    if ocb_half_widths is not None:
        widths = np.atleast_1d(np.asarray(ocb_half_widths, dtype=float))
        if "crossing_chart" in system:
            chart = system["crossing_chart"]
            maps = crossing_strips(chart, system["tubes"], widths)
            longitude = chart["phi"]
        elif tubes:
            maps = tube_strip_currents(system["tubes"], widths)
            longitude = rim.longitude
        else:
            edge = separatrix_magnetic_latitude(inputs.main_field, RI, system["attrs"]["RM_m"])
            maps = gap_current_primitives(currents, system["items"], edge, widths)
            longitude = np.degrees(currents["sheet_longitude"][: maps["line"].shape[1]])
        _record_bands(trajectory, widths, longitude, maps, aligned)
    if system["lift"] is not None:
        trajectory["stream_amplitude"] = (
            ("time", "stream"),
            sheet[aligned.shape[0] :].T / (RI if tubes else 1),
            {"units": "A m-1"},
        )
    curve = system.get("curve")
    if curve is not None:
        trajectory.coords["grazing_theta"] = ("rim", curve["grid"].theta, {"units": "degree"})
        trajectory.coords["grazing_phi"] = ("rim", curve["grid"].phi, {"units": "degree"})
        trajectory["grazing_obliquity"] = ("rim", curve["angle"], {"units": "degree"})
    trajectory.attrs["grazing_treatment"] = "common_current" if interface is None else "cap_edges"
    if tubes:
        flux = state["external"] + system["C"] @ state["amplitudes"]
        rate = state["external_rate"] + system["C"] @ state["amplitude_rate"]
        boundary = _cap_voltages(interface, aligned, rate)
        trajectory.coords["crossing_radius"] = (
            "crossing",
            b["upper"]["surface"]["radius"],
            {"units": "m"},
        )
        if shaped:
            # dW_lm is a flux two-form per solid angle. Divide by
            # physical area using the same chart as the current work.
            upper = b["upper"]
            jac = (upper["solid_angle"] / upper["area"])[:, None]
            for name, c, unit in (("upper_Bn", flux, "T"), ("upper_Bn_rate", rate, "T s-1")):
                normal = jac * (b["magnetic"]["flux"] @ c)
                trajectory[name] = (("time", "crossing"), normal.T, {"units": unit})
        else:
            trajectory["upper_Br"] = (harmonics, (flux / factor[:, None]).T, {"units": "T"})
            trajectory["upper_Br_rate"] = (
                harmonics,
                (rate / factor[:, None]).T,
                {"units": "T s-1"},
            )
    else:
        scale = (n * (n + 1) / RM)[:, None]
        if "circuit_traces" in system:
            outer = exterior.T @ state["amplitudes"]
        else:
            outer = system["P_outer"].T @ y
        top = state["external"] + scale * outer
        trajectory["upper_Br"] = (harmonics, top.T, {"units": "T"})
        if interface is None:
            return trajectory
        flux = factor[:, None] * top
        rate = None
        if "inductive_voltage" in interface:
            if "circuit_traces" in system:
                induced = exterior.T @ state["amplitude_rate"]
            else:
                induced = system["P_outer"].T @ (system["Q"] @ state["amplitude_rate"])
            rate = state["external_rate"] + scale * induced
            trajectory["upper_Br_rate"] = (harmonics, rate.T, {"units": "T s-1"})
        boundary = _cap_voltages(interface, aligned, rate, drive=drive)
        if crossing:
            trajectory.attrs["grazing_treatment"] = "connector" if interface["tau_tie"] else "band"
            trajectory.coords["footprint_band"] = ("point", currents["band"])
            trajectory.coords["crossing_band"] = ("crossing", interface["band"])
            trajectory.coords["crossing_tau"] = ("crossing", interface["tau"])
            trajectory.coords["edge_band"] = ("edge", interface["edge_name"] != "cap")
            trajectory.coords["edge_inner"] = ("edge", interface["edge_name"] == "inner")
            trajectory.coords["edge_tau"] = ("edge", interface["edge_tau"])
            if "crossing_chart" in system:
                chart = system["crossing_chart"]
                trajectory.coords["crossing_apex_tau"] = ("crossing", interface["physical_tau"])
                trajectory.coords["edge_apex_tau"] = ("edge", interface["edge_physical_tau"])
                trajectory.coords["apex_longitude"] = (
                    "apex_longitude",
                    chart["phi"],
                    {"units": "degree"},
                )
                for name, key in (("last_returning_apex", "rim"), ("last_tied_apex", "tie")):
                    trajectory[name] = ("apex_longitude", chart[key] * RI, {"units": "m"})
            trajectory.coords["crossing_longitude"] = (
                "crossing",
                np.degrees(interface["longitude"]),
                {"units": "degree"},
            )
            for prefix, dim in (("", "crossing"), ("edge_", "edge")):
                for wave in ("incoming", "outgoing"):
                    key = prefix + wave
                    trajectory[key + "_potential"] = (
                        ("time", dim),
                        boundary[key].T,
                        {"units": "V"},
                    )
            phi = boundary["coefficients"]
            trajectory["alfven_power"] = (
                "time",
                np.sum(phi * (interface["K"] @ phi), axis=0),
                {"units": "W"},
            )
        if rate is not None:
            rate = factor[:, None] * rate
    for name in ("", "edge_"):
        reference = interface.get(name + "reference_potential")
        if crossing:
            continue
        if g is not None:
            voltage = interface[name + "values"].T @ g
        elif reference is not None:
            voltage = np.array([np.interp(times, system["knots"], row) for row in reference])
        else:
            continue
        boundary[name + "potential"] = boundary[name + "potential"] + voltage
        if rate is not None:
            boundary[name + "scalar_potential"] += voltage
    wind = np.array([np.interp(times, system["knots"], row) for row in system["wind"]])
    trajectory["wind_power"] = ("time", np.sum(sheet * wind, axis=0), {"units": "W"})
    # The current-paired voltage accounts for both caps and both
    # open edges. Its net work includes any incident voltage.
    outward = (boundary["current"] * boundary["potential"]).T @ interface["area"]
    outward += (boundary["edge_current"] * boundary["edge_potential"]).T @ interface["edge_weight"]
    trajectory["net_alfven_power"] = ("time", outward, {"units": "W", "positive": "outward"})
    trajectory["upper_flux"] = (harmonics, flux.T, {"units": "Wb"})
    if rate is not None:
        trajectory["upper_flux_rate"] = (harmonics, rate.T, {"units": "Wb s-1"})
        x = state["amplitudes"]
        trajectory["magnetic_energy_rate"] = (
            "time",
            np.sum(x * (H @ state["amplitude_rate"]), axis=0),
            {"units": "W"},
        )
        trajectory["incident_magnetic_power"] = (
            "time",
            -np.sum(x * (F @ state["external_rate"]), axis=0),
            {"units": "W"},
        )
    if g is not None and not isinstance(g, dict):
        incoming = g / 2
        outgoing = incoming + boundary["coefficients"]
        for name, v in (("incoming", incoming), ("outgoing", outgoing)):
            trajectory[name + "_voltage"] = (("time", "load_mode"), v.T, {"units": "V"})
            trajectory[name + "_power"] = (
                "time",
                np.sum(v * (interface["K"] @ v), axis=0),
                {"units": "W"},
            )
    _record_interface(trajectory, interface, boundary, shaped, rate is not None)
    return trajectory


def _record_interface(trajectory, interface, boundary, shaped, has_rate):
    """Record local normal current and both voltages on each branch."""
    crossing, edge = ("time", "crossing"), ("time", "edge")
    trajectory["upper_jn" if shaped else "upper_jr"] = (
        crossing,
        boundary["current"].T,
        {"units": "A m-2", "long_name": "outward current density at the cut"},
    )
    trajectory["upper_potential"] = (
        crossing,
        boundary["potential"].T,
        {"units": "V", "long_name": "current-conjugate voltage on open lines"},
    )
    trajectory["edge_current"] = (
        edge,
        boundary["edge_current"].T,
        {"units": "A rad-1", "long_name": "line current on the last open lines"},
    )
    trajectory["edge_potential"] = (edge, boundary["edge_potential"].T, {"units": "V"})
    if has_rate:
        trajectory["upper_scalar_potential"] = (
            crossing,
            boundary["scalar_potential"].T,
            {"units": "V"},
        )
        trajectory["edge_scalar_potential"] = (
            edge,
            boundary["edge_scalar_potential"].T,
            {"units": "V"},
        )
    trajectory.coords["crossing_theta"] = ("crossing", interface["theta"], {"units": "degree"})
    trajectory.coords["crossing_phi"] = ("crossing", interface["phi"], {"units": "degree"})
    trajectory.coords["crossing_area"] = ("crossing", interface["area"], {"units": "m2"})
    trajectory.coords["crossing_branch"] = ("crossing", interface["branch"])
    trajectory.coords["edge_longitude"] = (
        "edge",
        np.rad2deg(interface["edge_longitude"]),
        {"units": "degree", "long_name": "magnetic longitude"},
    )
    trajectory.coords["edge_weight"] = ("edge", interface["edge_weight"], {"units": "rad"})
    trajectory.coords["edge_branch"] = ("edge", interface["edge_branch"])
    if "band" in interface:
        trajectory["upper_potential"].attrs["long_name"] = "current-conjugate wave voltage"
        trajectory["edge_current"].attrs["long_name"] = "line current into each wave sheet"
