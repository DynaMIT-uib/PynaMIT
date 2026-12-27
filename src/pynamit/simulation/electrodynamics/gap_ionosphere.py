"""Ionospheric coupling of the gap circuits: D_ion and wind forcing.

Every circuit drives a sheet current K on the inner sphere R_I.
A particular sheet closes the field-aligned currents. The free
current ``K = -rhat x grad_Omega f`` uses a harmonic stream or a
continuous stream with independent slopes in each region. The
height-integrated Ohm's law of the existing closure is
``E = R K + E_wind``, with ``R`` from
``resistance_tensor_on_grid``. The ionospheric terms of the
evolution equation are then

* ``D_ij = <K_i, R K_j>_I``, the Pedersen-Hall work. Its symmetric part
  is the Pedersen work, positive semidefinite; its antisymmetric part
  is the Hall work, which vanishes for every state;
* ``s_i = -<K_i, E_wind>_I``, with ``E_wind = -u x B``
  (``wind_to_vector_E_tensor``; for separately weighted winds
  ``electric_field_from_weighted_winds``) or any other imposed field.

``<a, b>_I`` integrates a.b over R_I with physical area. The quadrature
is the footprint quadrature of ``gap_shell_quadrature`` on R_I: the cap
rules and the closed-line rules of both hemispheres. The parts meet at
the separatrix footprints, where the closure sheets jump, and at the
equator.

The quadrature must resolve the products of circuits with the
resistances and winds: in longitude, the sum of two circuit orders and
the azimuthal structure of the data; in latitude, the equivalent
currents and the latitudinal structure of the data.
"""

import numpy as np
from kompe import SphericalGrid

from pynamit.simulation.electrodynamics.gap_inductance import (
    _pulled_back,
    _rotated_harmonic_blocks,
    closed_current_measures,
    gap_cap_footprints,
    gap_closure_sheet,
    gap_closure_sheet_by_subtraction,
    gap_shell_quadrature,
    sheet_measures,
)
from pynamit.simulation.electrodynamics.gap_stream import (
    footprint_current_map,
    stream_currents,
    stream_projection,
)
from pynamit.simulation.electrodynamics.ionospheric_closure import (
    electric_field_on_grid,
    hall_geometry_tensor,
    pedersen_geometry_tensor,
    resistance_tensor_on_grid,
)


def gap_ionosphere_rows(equivalent_degree):
    """Return cap and closed rows per hemisphere for lower work.

    Each added degree raises the degree of sheet products by two.
    Add a Gauss row on each interval above the tested degree-80
    rule. The footprint coordinates make this a resolution choice,
    not a polynomial exactness guarantee.
    """
    extra = max(0, int(equivalent_degree) - 80)
    return 64 + extra, 48 + extra


def gap_ionosphere_currents(
    main_field,
    items,
    inner_radius,
    outer_radius,
    sh_basis,
    *,
    equivalent_degree,
    cap_count=None,
    closed_count=None,
    longitude_count=None,
    reference_field=None,
    flux_weighted_sheets=False,
    stream_degree=None,
    stream_order=None,
    keep_coordinates=False,
):
    """Return the sheet current of every circuit on the inner sphere.

    The circuits are the ``items`` followed by the equivalent currents
    of the mean-free ``sh_basis`` up to ``equivalent_degree``, as in
    ``gap_inductance``. Returns a dictionary with the quadrature
    ``grid`` (model coordinates), its physical ``area`` (m^2), the main
    ``field`` (3, nodes) in tesla, ``jr`` (items, nodes) in A/m^2
    and ``current`` (2, circuits, nodes) in A/m per unit amplitude
    with (theta, phi) components in the model frame.
    ``closed`` marks both footprints of lines closing below R_M.
    When outer_radius is a lower coupling sphere, this includes
    the crossing closed lines, also marked separately by ``band``.
    Coincident edge currents enter through their sum at R_I.
    For local profiles the integrated closure uses spline moments.
    ``jr`` always gives the physical point values.
    ``equivalent_index`` holds the harmonic of every equivalent current.

    Specify stream_degree to replace the equivalent rows by a
    continuous stream with independent slopes on the two caps
    and the belt. Then closure_projection and stream_projection
    map the particular and free currents to magnetic harmonics.
    stream_order can include more longitude modes in the sheet
    than in the magnetic field.

    The default latitude counts follow ``gap_ionosphere_rows``.
    Choose more longitudes for data with azimuthal structure in the
    dipole frame.

    Traced footprints without the product structure (IGRF) need
    ``reference_field``, a centered dipole. The regional calculation
    integrates charge conservation in this chart. With a smooth
    stream the closure uses ``gap_closure_sheet_by_subtraction``.
    """
    if not sh_basis.omits_constant_mode():
        raise ValueError("Use a mean-free spherical-harmonic basis.")
    degree = np.asarray(sh_basis.n)
    cap_rows, closed_rows = gap_ionosphere_rows(min(equivalent_degree, degree.max()))
    if cap_count is None:
        cap_count = cap_rows
    if closed_count is None:
        closed_count = closed_rows
    max_order = max(item[2] for item in items)
    if longitude_count is None:
        longitude_count = 2 * (max_order + int(np.max(sh_basis.m))) + 2
    caps = gap_cap_footprints(
        main_field,
        items,
        inner_radius,
        outer_radius,
        cap_count,
        longitude_count,
        flux_weighted_sheets=flux_weighted_sheets,
    )
    parts, sheets = gap_shell_quadrature(
        main_field, items, inner_radius, outer_radius, inner_radius, caps, closed_count
    )
    if reference_field is not None:
        base = gap_cap_footprints(
            reference_field, items, inner_radius, outer_radius, cap_count, longitude_count
        )
        reference = gap_shell_quadrature(
            reference_field, items, inner_radius, outer_radius, inner_radius, base, closed_count
        )
    grid = SphericalGrid(
        theta=np.concatenate([p["grid"].theta for p in parts]),
        phi=np.concatenate([p["grid"].phi for p in parts]),
    )
    area = inner_radius**2 * np.concatenate([p["solid_angle"].ravel() for p in parts])
    field = np.concatenate([p["field"].reshape(3, -1) for p in parts], axis=1)
    equivalent = np.flatnonzero(degree <= equivalent_degree)
    measures = closed_current_measures(items, parts, caps["separatrix_latitude"])
    coordinates = {}
    if stream_degree is not None or keep_coordinates:
        edge = np.sqrt(1 - inner_radius / outer_radius)
        labels = reference[0] if reference_field is not None else parts
        maps = [
            footprint_current_map(part, label["rule"], edge)
            for part, label in zip(parts, labels, strict=True)
        ]
        if keep_coordinates:
            # The current map P = J/det J and gradient map J^(-T)
            # preserve voltage times current through any curve.
            (a, b), (c, d) = np.concatenate(maps, axis=2)
            coordinates["gradient_map"] = np.array([[d, -c], [-b, a]])
            coordinates["label_x"] = np.concatenate([p["rule"]["x"] for p in labels])
    projection = closure_projection = None
    if stream_degree is not None:
        if stream_degree < 1 or equivalent.size != degree.size:
            raise ValueError("Use positive stream degree and retain all magnetic harmonics.")
        order = int(np.max(sh_basis.m)) if stream_order is None else stream_order
        if order < np.max(sh_basis.m) or 2 * order >= longitude_count:
            raise ValueError("Resolve all stream and magnetic orders in longitude.")
        # The two inner closed parts share one stream across the
        # equator. Each other part has independent slopes.
        count = ((len(parts) - 1) * stream_degree + 1) * (2 * order + 1) - 1
        current = np.empty((2, len(items) + count, area.size))
        labels, lines = measures, sheets
        if reference_field is not None:
            _, labels, lines = _pulled_back(labels, sheets, *reference)
        stream_currents(maps, labels, lines, inner_radius, edge, stream_degree, order, current)
        moments = stream_projection(sh_basis, grid, area / inner_radius**2, current)
        closure_projection, projection = np.split(moments, [len(items)], axis=1)
    else:
        if reference_field is None:
            closure = gap_closure_sheet(measures, sheets, inner_radius, "inner")
        else:
            closure = gap_closure_sheet_by_subtraction(
                measures, sheets, *reference, inner_radius, "inner"
            )
        current = np.concatenate([k.reshape(2, len(items), -1) for k in closure], axis=2)
    if stream_degree is None and equivalent.size:
        # Equivalent currents K = -rhat x grad_Omega Y_k.
        field_aligned = current
        current = np.empty((2, len(items) + equivalent.size, area.size))
        current[:, : len(items)] = field_aligned
        for rows, harmonics in _rotated_harmonic_blocks(sh_basis, grid):
            current[:, len(items) :, rows] = -harmonics[:, :, equivalent].transpose(0, 2, 1)
    size = [part["grid"].size for part in parts]
    closed = np.ones(len(parts), dtype=bool)
    closed[[0, -1]] = False
    if len(parts) > 4:
        band = closed.copy()
        middle = len(parts) // 2
        band[middle - 1 : middle + 1] = False
        coordinates["band"] = np.repeat(band, size)
    return {
        "grid": grid,
        "area": area,
        **coordinates,
        "closed": np.repeat(closed, size),
        "field": field,
        "jr": np.concatenate([p["jr"].reshape(len(items), -1) for p in parts], axis=1),
        "current": current,
        "equivalent_index": equivalent,
        **sheet_measures(sheets),
        "stream_projection": projection,
        "closure_projection": closure_projection,
    }


def gap_sheet_tensors(field, etaP, etaH):
    """Return the horizontal resistance R and Pedersen geometry P.

    Use the local field (r, theta, phi) in tesla on both footprints.
    R = etaP P + etaH H governs the voltage. Only etaP P heats
    the sheet. Both tensors stay finite at a horizontal field.
    """
    br, bt, bp = field / np.linalg.norm(field, axis=0)
    pedersen = pedersen_geometry_tensor(bt, bp, br)
    resistance = resistance_tensor_on_grid(etaP, etaH, pedersen, hall_geometry_tensor(br))
    return np.asarray(resistance), np.asarray(pedersen)


def gap_ionospheric_action(currents, basis, etaP, etaH, fac, equivalent):
    """Return R K and D_ion y for selected columns of amplitudes.

    Use gap_ionosphere_currents with equivalent_degree=0 for the FAC
    closure sheets. Pass fac in raw item order and equivalent for
    every harmonic of the mean-free basis. Each has one column per
    state. Synthesize K, apply the Pedersen and Hall resistances and
    project the electric field in blocks of points. No matrix of all
    equivalent currents at all points is needed.

    Return the tangential E (south, east) in V/m with axes
    (component, point, state), and its work on each circuit in
    raw item then equivalent order, W per unit amplitude.
    """
    if currents["equivalent_index"].size or not basis.omits_constant_mode():
        raise ValueError("Supply only FAC closures and a mean-free equivalent basis.")
    resistance, _ = gap_sheet_tensors(currents["field"], etaP, etaH)
    K = currents["current"]
    fac, equivalent = np.asarray(fac), np.asarray(equivalent)
    if (
        fac.ndim != 2
        or fac.shape[0] != K.shape[1]
        or equivalent.shape != (basis.n.size, fac.shape[1])
    ):
        raise ValueError("Supply one column per state for both current spaces.")
    electric = np.empty((2, K.shape[2], fac.shape[1]), dtype=np.result_type(K, fac, equivalent))
    work = np.zeros((fac.shape[0] + equivalent.shape[0], fac.shape[1]), dtype=electric.dtype)
    for rows, harmonics in _rotated_harmonic_blocks(basis, currents["grid"]):
        closure = K[:, :, rows]
        current = closure.transpose(0, 2, 1) @ fac - harmonics @ equivalent
        electric[:, rows] = electric_field_on_grid(current, resistance[:, :, rows, None])
        weighted = electric[:, rows] * currents["area"][None, rows, None]
        work[: fac.shape[0]] += (closure @ weighted).sum(axis=0)
        work[fac.shape[0] :] -= (harmonics.transpose(0, 2, 1) @ weighted).sum(axis=0)
    return electric, work


def gap_ionospheric_load(currents, etaP, etaH):
    """Return the load ``D_ij = <K_i, R K_j>_I`` of all circuit pairs.

    In ohm per unit amplitude squared. ``etaP`` and ``etaH`` are the
    Pedersen and Hall resistances (ohm) at the quadrature nodes of
    ``currents`` (``gap_ionosphere_currents``), or scalars;
    ``conductance_to_resistance`` converts conductances. The symmetric
    part of D is the Pedersen work and the antisymmetric part the Hall
    work.
    """
    resistance, _ = gap_sheet_tensors(currents["field"], etaP, etaH)
    return gap_resistance_work(currents, resistance)


def gap_resistance_work(currents, resistance):
    """Integrate K_i · R K_j using the local (theta, phi) tensor."""
    current = currents["current"]
    # Integrate one electric component at a time. Keep only a
    # latitude block of the trial fields in working memory.
    work = np.zeros((current.shape[1], current.shape[1]))
    for start in range(0, current.shape[2], 1024):
        points = slice(start, start + 1024)
        K = current[:, :, points]
        for a in range(2):
            weighted = resistance[a, :, points] * currents["area"][points]
            field = np.einsum("bp,bjp->jp", weighted, K)
            work += K[a] @ field.T
    return work


def gap_ionospheric_forcing(currents, electric_field):
    """Return ``s_i = -<K_i, E>_I`` in watt per unit amplitude.

    ``electric_field`` is the imposed field at the quadrature nodes of
    ``currents``, either (r, theta, phi) or (theta, phi) components in
    the model frame, in V/m, with optional trailing time axes.
    For winds, ``E = -u x B`` from
    ``wind_to_vector_E_tensor(currents["field"])``.
    """
    field = np.asarray(electric_field)
    tangential = field[1:] if field.shape[0] == 3 else field
    work = np.einsum("aip,p,ap...->i...", currents["current"], currents["area"], tangential)
    return -work
