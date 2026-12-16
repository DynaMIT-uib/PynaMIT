"""Small, fixed-conductance gap trajectories on the CPU.

Use the prepared basis for both magnetic continuation and equivalent
sheets. Currents are integrated on field-line footprints. The ordinary
model grid is only used when preparing samples.
"""

import os

import numpy as np
import xarray as xr
from kompe.constants import EARTH_RADIUS_M, MU0

from pynamit.geomagnetism import MainField
from pynamit.geomagnetism.field_lines import TracedMainField
from pynamit.results.input_fields import evaluate_projected_input
from pynamit.simulation.electrodynamics.gap_alfven import (
    gap_alfven_load,
    gap_grazing_gradient,
    gap_upper_boundary,
    gap_upper_potential_forcing,
)
from pynamit.simulation.electrodynamics.gap_currents import gap_current_items
from pynamit.simulation.electrodynamics.gap_evolution import (
    gap_circuit_basis,
    gap_linkage_evolution,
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
from pynamit.simulation.electrodynamics.gap_stream import eliminate_stream
from pynamit.simulation.electrodynamics.ionospheric_closure import (
    electric_field_on_grid,
    joule_heating_from_current,
    perpendicular_resistance_tensor,
    wind_to_vector_E_tensor,
)
from pynamit.simulation.evolution import _integer_option


def _driver_times(inputs, times):
    """Split at the knots of every piecewise-linear drive."""
    if times.ndim != 1 or not times.size or not np.isfinite(times).all():
        raise ValueError("Supply a finite vector of output times in seconds.")
    if times[0] < 0 or np.any(np.diff(times) <= 0):
        raise ValueError("Output times must be nonnegative and strictly increasing.")
    if inputs.config.RM is None or inputs.config.alfven_speed is not None:
        raise ValueError("Set finite RM and specify alfven_speed only in evolve_inductive_gap.")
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
    current_basis="legendre",
    radial_nodes_per_piece=None,
    reconstruct=False,
):
    """Build the same physical operators for evolution and field probes.

    The trajectory only needs boundary moments. A reconstruction
    retains the volume sources and upper voltage tests as well.
    """
    times = np.asarray(output_times, dtype=float)
    knots = _driver_times(inputs, times)
    RI, RM = inputs.config.RI, inputs.config.RM
    if not np.isfinite(alfven_speed) or alfven_speed <= 0:
        raise ValueError("Supply a positive finite upper Alfvén speed in m/s.")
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
    local_load = field.kind == "igrf" and current_basis == "local"
    if local_load:
        # Resolve the work of local voltage profiles independently
        # of the shell quadrature and the aligned current basis.
        upper_rows = max(upper_rows, 4 * load_degree)
    load_count = (2 * load_degree - 1) * (2 * load_order + 1) - 1
    points = 2 * (cap_rows + closed_rows) * ion_columns
    count = (2 * max_order + 1) * (closed_count + 2 * cap_degree + 4) + n.size
    # The radial rule subdivides at each interior spline knot.
    # Each new knot can add at most one piece. Allow for the dense
    # cumulative integrals and two copies of the shell moments.
    split = 3.0
    pieces = max(1, int(np.ceil(degree * (RM - RI) / (split * RI))))
    if current_basis == "local":
        pieces += max(0, closed_count - 4)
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
    if stream_degree is not None:
        streams = (3 * stream_degree + 1) * (2 * stream_order + 1) - 1
        sheet_count = count - n.size + streams
        workspace += 8 * (4 * max(0, streams - n.size) * points + 8 * sheet_count**2)
    limit = int(os.environ.get("PYNAMIT_GAP_RSS_LIMIT", 768 * 2**20))
    if workspace > limit:
        raise MemoryError(
            f"Dense gap trajectory needs about {workspace / 2**20:.0f} MiB, "
            f"above the {limit / 2**20:g} MiB budget. Reduce resolution or output samples."
        )

    if field.kind == "igrf":
        reference = MainField(kind="dipole", epoch=field.epoch)
        field = TracedMainField(field, RI)
    external = np.zeros((n.size, knots.size))
    g = np.zeros_like(external)
    if "gap_boundary" in inputs:
        boundary = inputs.input_series.get_entry("gap_boundary", knots, interpolation=True)
        external = np.asarray(boundary["external_Br"])
        g = np.asarray(boundary["incoming_potential"])
        check_incoming_potential(field, RM, basis, g)
    items = gap_current_items(max_order, closed_count, cap_degree, current_basis=current_basis)
    # Match a narrow cap current to the line current it approaches.
    flux_weighted_sheets = field.kind == "igrf"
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
    if not reconstruct:
        del load
    Q = gap_circuit_basis(field, items, RI, RM, n.size, upper=upper)
    radial = gap_radial_rule(
        RI, RM, degree, nodes_per_piece=radial_nodes_per_piece, split=split, items=items
    )
    magnetic = gap_inductance(
        field,
        items,
        RI,
        RM,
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
    H = Q.T @ magnetic["H"] @ Q
    F = Q.T @ magnetic["F"]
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
        RM,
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
    lift = offset = None
    if stream_degree is not None:
        lift, offset, D, forcing = eliminate_stream(
            currents["stream_projection"],
            D,
            forcing,
            closure_projection=currents["closure_projection"],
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
        upper_closure="common",
        current_basis=current_basis,
        circuit_basis="closed_first",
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
    )
    if reconstruct:
        system.update(
            field=field,
            reference=reference,
            items=items,
            magnetic=magnetic,
            upper=upper,
            load=load,
            generator=g,
            etaH=etaH,
        )
    return system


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


def evolve_gap(inputs, output_times, **options):
    """Integrate the gap linkages from zero initial self field."""
    times = np.asarray(output_times, dtype=float)
    system = assemble_gap(inputs, times, **options)
    H, F, D = system["H"], system["F"], system["D"]
    state = gap_linkage_evolution(
        H,
        F,
        D,
        system["knots"],
        system["external"],
        system["forcing"],
        times,
        initial_amplitudes=np.zeros(H.shape[0]),
    )
    currents = system["currents"]
    grid = currents["grid"]
    RI, RM = inputs.config.RI, inputs.config.RM
    basis = inputs.geometry.poloidal_basis
    n = np.asarray(basis.n)
    y = system["Q"] @ state["amplitudes"]
    sheet, _, E, heating = ionosphere_fields(inputs, system, times, y)
    aligned = y[: currents["jr"].shape[0]]
    jr = currents["jr"].T @ aligned
    upper_loss = system["upper_loss"]
    P_inner, P_outer = system["P_inner"], system["P_outer"]
    curve = system["curve"]
    load_work = upper_loss @ aligned
    # Total radial perturbation at R_I and in the source-free interior.
    Br = (n * (n + 1) / RI)[:, None] * (P_inner.T @ y)
    upper_Br = state["external"]
    shift = inputs.geometry.solid_harmonics.regular_reference_shift_factors
    Br += np.asarray(shift(RM, RI))[:, None] * upper_Br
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
            "E_theta": (space, E[0].T, {"units": "V m-1"}),
            "E_phi": (space, E[1].T, {"units": "V m-1"}),
            "joule_heating": (space, heating.T, {"units": "W m-2"}),
            "joule_power": ("time", currents["area"] @ heating, {"units": "W"}),
            "closed_joule_power": (
                "time",
                (currents["area"] * currents["closed"]) @ heating,
                {"units": "W"},
            ),
            "alfven_power": ("time", np.sum(aligned * load_work, axis=0), {"units": "W"}),
        },
        coords={
            "time": ("time", times, {"units": "s", "time_origin": inputs.config.t0}),
            "theta": ("point", np.asarray(grid.theta), {"units": "degree"}),
            "phi": ("point", np.asarray(grid.phi), {"units": "degree"}),
            "area": ("point", currents["area"], {"units": "m2"}),
            "closed_line": ("point", currents["closed"]),
            "degree": ("harmonic", n),
            "order": ("harmonic", np.asarray(basis.m)),
            "harmonic": ("harmonic", np.arange(n.size), {"basis": "geometry.poloidal_basis"}),
        },
        attrs=system["attrs"],
    )
    if system["lift"] is not None:
        trajectory["stream_amplitude"] = (
            ("time", "stream"),
            sheet[aligned.shape[0] :].T,
            {"units": "A m-1"},
        )
    if curve is not None:
        trajectory.coords["grazing_theta"] = ("rim", curve["grid"].theta, {"units": "degree"})
        trajectory.coords["grazing_phi"] = ("rim", curve["grid"].phi, {"units": "degree"})
        trajectory["grazing_obliquity"] = ("rim", curve["angle"], {"units": "degree"})
    trajectory.attrs["grazing_treatment"] = "common_current"
    # Include the field of the solved currents in the upper flux.
    top = (n * (n + 1) / RM)[:, None] * (P_outer.T @ y)
    trajectory["upper_Br"] = (harmonics, (top + upper_Br).T, {"units": "T"})
    return trajectory
