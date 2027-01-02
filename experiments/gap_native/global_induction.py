"""Cold whole-line induction with one global magnetic projection.

Currents flow from each ionospheric endpoint towards its apex
or the physical termination. Magnetic energy is minimized over
a continuous gradient field in all space. The freely varying
ionospheric stream is an independent current, with all mutual
terms retained. All matrices are real until a frequency is used.
"""

import numpy as np
from kompe.constants import MU0
from numpy.polynomial import legendre

from experiments.gap_native.global_fields import (
    RE,
    RI,
    geometry,
    gradients,
    harmonics,
    medium,
    sheet,
)
from experiments.gap_native.lower_lines import lower_fractions


def _tr(a):
    return a.swapaxes(-2, -1)


def current_trial(line, order, *, travel_time=False):
    """Integrate polarization currents from the free end of a leg.

    A cell has constant voltage tests. Order = cell count permits
    any current linear inside each cell. Otherwise use Legendre
    tests in normalized apex angle or accumulated transit time.
    Normalize in kinetic energy per ray. The first two columns
    give the top current exactly. Zero pairs keep just this
    through current, independent of the interior mass density.
    """
    if order == 0:
        shape = (*line["knots"][:, 1:].shape, 2, 2)
        return np.broadcast_to(np.eye(2), shape), np.zeros(shape)
    C = line["C"]
    nr, nc = C.shape[:2]
    if not 1 <= order <= nc:
        raise ValueError("Use at most one profile pair per cell.")
    if order == nc:
        v = np.eye(nc)[None, ...]
    elif travel_time:
        dt = line["transit"]
        x = (2 * np.cumsum(dt, axis=1) - dt) / dt.sum(axis=1, keepdims=True) - 1
        v = legendre.legvander(x, order - 1)
    else:
        x = (np.arange(nc + 1) / nc) ** 2
        if "grid" in line:
            x = line["grid"]
        v = legendre.legvander(x[1:] + x[:-1] - 1, order - 1)[None, ...]
    voltage = (v[:, :, None, :, None] * np.eye(2)[None, None, :, None, :]).reshape(
        -1, nc, 2, 2 * order
    )
    root = np.linalg.cholesky(C)
    tests = (_tr(root) @ voltage).reshape(nr, 2 * nc, -1)
    q = np.linalg.qr(tests, mode="reduced")[0]
    slope = np.zeros((nr, nc, 2, 2 + 2 * order))
    slope[:, :, :, 2:] = root @ q.reshape(nr, nc, 2, 2 * order)
    mean = np.cumsum(slope[:, ::-1], axis=1)[:, ::-1] - 0.5 * slope
    mean[:, :, :, :2] = np.eye(2)
    return mean, slope


def span_energy(leg, space, mean, slope, start, stop):
    """Integrate magnetic work and kinetic stiffness on a subspan.

    start and stop are cell fractions in [0,1] along outward l.
    Current interpolation stays linear in the parent cell. Keep
    the scalar potential moments until all spans have been added.
    """
    nr, nc = mean.shape[:2]
    ni = mean.shape[-1]
    npot = space["low"].shape[1]
    gram = np.zeros((npot, npot))
    L = np.zeros((nr, ni, ni))
    B = np.zeros((nr, ni, npot))
    A = np.zeros_like(L)
    width = np.broadcast_to(stop - start, (nr, nc))
    shift = np.broadcast_to((1 - start - stop) / 2, (nr, nc))
    # Limit temporaries even for fine spherical test spaces.
    batch = max(1, 5000000 // (nc * 3 * npot))
    for i in range(0, nr, batch):
        sl = slice(i, i + batch)
        f = width[sl]
        if not f.any():
            continue
        vol = f * leg["area"][sl] * leg["length"][sl] / RI
        if "shell_rule" in space:
            from experiments.gap_native.surface_modes import direct_shell_work

            base = space.get("base", space)
            m = base["low"].shape[1]
            g, linear, mass = direct_shell_work(
                base,
                leg["theta"][sl],
                leg["phi"][sl],
                vol * leg["weight"][sl, None],
                ray=(
                    leg["knots"][sl],
                    leg["apex"][sl],
                    np.broadcast_to(start, (nr, nc))[sl],
                    np.broadcast_to(stop, (nr, nc))[sl],
                ),
            )
            gram[:m, :m] += MU0 * RI * mass
        elif "shell_edges" in space:
            from experiments.gap_native.surface_modes import shell_loads

            g = shell_loads(
                space.get("base", space),
                leg["radius"][sl] / RI,
                leg["theta"][sl],
                leg["phi"][sl],
                vol * leg["weight"][sl, None],
                (leg["knots"][sl], leg["apex"][sl]),
            )
        elif space.get("magnetic_labels"):
            from experiments.gap_native.global_fields import label_harmonics

            g = label_harmonics(
                space["base"],
                leg["radius"][sl] / RI,
                leg["sigma"][sl],
                leg["label_phi"][sl],
                leg["dual"][sl],
            )
        else:
            g = gradients(
                space.get("base", space), leg["radius"][sl] / RI, leg["theta"][sl], leg["phi"][sl]
            )
        if "flux_modes" in space:
            if leg["opened"]:
                from experiments.gap_native.angular_basis import flux_gradients

                g = flux_gradients(
                    space,
                    g,
                    leg["radius"][sl] / RI,
                    leg["sigma"][sl],
                    leg["dual"][sl],
                    leg["profiles"][sl],
                )
            else:
                g = np.pad(g, ((0, 0), (0, 0), (0, 0), (0, npot - g.shape[-1])))
        elif "cap_modes" in space:
            from experiments.gap_native.spatial_caps import cap_gradients

            g = cap_gradients(space, leg, sl, g)
        z = np.sqrt(MU0 * RI * vol)[..., None, None]
        x = mean[sl] + shift[sl, ..., None, None] * slope[sl]
        h = z * leg["H"][sl]
        H = (h @ x).reshape(len(f), 3 * nc, ni)
        dH = (h @ (slope[sl] * f[..., None, None] / np.sqrt(12))).reshape(H.shape)
        P = (z * g).reshape(len(f), 3 * nc, npot)
        L[sl] = _tr(H) @ H + _tr(dH) @ dH
        B[sl] = -_tr(H) @ P
        if "shell_rule" in space:
            moment = (z * linear.reshape(*f.shape, 3, m)).reshape(len(f), 3 * nc, m)
            B[sl, :, :m] -= _tr(dH) @ moment
        if "C" in leg["line"]:
            V = (
                np.sqrt(f)[..., None, None]
                * np.linalg.solve(np.linalg.cholesky(leg["line"]["C"][sl]), slope[sl])
            ).reshape(len(f), 2 * nc, ni)
            A[sl] = _tr(V) @ V
        PW = (P * np.sqrt(leg["weight"][sl])[:, None, None]).reshape(-1, npot)
        if "shell_edges" in space:
            from experiments.gap_native.surface_modes import shell_work

            gram += shell_work(space.get("base", space), PW)
        else:
            gram += PW.T @ PW
    return L, B, gram, A


def assemble(
    chart,
    *,
    rows=12,
    cells=24,
    order=4,
    degree=3,
    radial=4,
    rm=2.98 * RE,
    cut=None,
    snapshot=None,
    case="day",
    scale_m=140e3,
    omit_below=None,
    terminal_speed=1e6,
    pressure_pa=0.0,
    pedersen=5.0,
    hall=8.0,
    conductance=None,
    speed=100.0,
    wind_order=1,
    incoming=None,
    cap_modes=0,
    vacuum_degree=32,
    max_order=None,
    travel_time=False,
    sample_apex=None,
    light_background=False,
    arc_top=None,
    plasmapause=None,
    flux_modes=None,
    separatrix=None,
    sheet_panels=None,
    magnetic_labels=False,
    fast_modes=None,
    surface_modes=None,
    trace_modes=None,
    regular_current=False,
    surface_kernel="polynomial",
    radial_shells=None,
    radial_quadrature=None,
    zonal_excess=None,
    equatorial_knots=(),
    closed_rows=None,
    sheet_order=None,
    adapted_stream=False,
):
    """Build the reciprocal magnetic and inertial forms in SI.

    cut (m) partitions the quadrature only. rm (m) determines
    connectivity and the outgoing upper load. A positive pressure
    enables the optional approximate interchange and sound load.
    incoming(side, q, phi) gives the real pair of incoming voltage
    components in V at the terminal. q is the cap label, phi in radians.
    With paired returns this voltage is a series generator. Its
    amplitude is distinct from the total incoming characteristic.
    The prescribed wind remains active unless speed=0.
    Optional conductance(theta, phi) overrides both constants with
    Pedersen and Hall arrays in S at geographic footpoints in degrees.
    fast_modes=(count, order) replaces the delay on divergence-free
    terminal currents by an outgoing transverse fast response.
    The default is the original two-component shear termination.
    radial_shells=K replaces geographic radial polynomials with
    Green profiles on K log-radius shells. An array
    of edges from 0 to 1 specifies fractions of the log-radius
    interval instead. The radial argument sets the cap order.
    radial_quadrature sets the Gauss count for direct integration of
    the Green gradients against the linear current on each subcell.
    Omitting it retains the original shell-average calculation.
    surface_modes=(maximum degree, radial count) adds decaying
    harmonics to the magnetic projection near the sheet at RI.
    surface_kernel="free_space" uses the exact exterior radial
    dependence of the sheet Green function in geographic harmonics.
    The optional additional moments are independent volume tests.
    trace_modes=(degree, order) prepares a separate interior
    field reconstruction from all the currents by reciprocity.
    cap_modes=p adds p profiles at orders 0..p on each open patch.
    flux_modes=(count, order) adds even and odd C² flux tests in
    matched geometry. The order is the largest azimuthal mode.
    separatrix (m) divides the cap quadrature at the remote rim.
    sheet_panels=(closed, overlap, returning, escaping) assigns
    independent spline intervals per hemisphere to the RI stream.
    zonal_excess(theta, phi) gives extra magnetic east conductance
    in S on closed stiff rays with zero wind. Use geographic degrees.
    adapted_stream=True adds one integrated excess profile per real
    longitude harmonic, an alternative to extra equatorial knots.
    equatorial_knots adds symmetric pairs of sheet spline knots
    at ±sin(apex latitude) inside the first closed interval.
    closed_rows optionally refines closed quadrature without moving the
    terminal rays on which a measured exterior trace is supplied.
    regular_current=True uses one cubic across the magnetic equator
    and matches the IGRF derivatives for a smooth through current.
    Supply the original chart from global_fields.background.
    magnetic_labels=True evaluates the global magnetic harmonics
    at signed apex angle and longitude in place of geographic angles.
    vacuum_degree controls their continuation outside the plasma.
    max_order limits the azimuthal order of global harmonics.
    sheet_order independently limits the local spline stream in
    magnetic longitude. The default follows max_order.
    order counts transverse voltage profile pairs per leg.
    order=0 keeps only constant through currents. Both material
    and displacement polarization vanish on the retained legs.
    The prescribed exterior impedance and delays still apply.
    travel_time=True spaces the line tests in Alfvén travel time.
    sample_apex adds zero-weight probe rays at apex radii in metres.
    These enter local observables, leaving the variational space
    and the weighted physical response unchanged.
    light_background uses the cap mass prescription on every ray
    as a control for the density jump at RM. The light control
    continues as r^-3 beyond 3 RE in the extended region.
    arc_top (m) retains short exterior arcs on the same leg basis
    with the vacuum continuation outside this larger sphere. Supply
    the residual two-port return time to solve.
    plasmapause=(inner, outer) specifies a density scenario in apex
    metres. The filled fraction declines smoothly from one to zero.
    It is independent of the numerical and magnetic boundaries.
    """
    if zonal_excess is not None and (order != 0 or speed != 0 or not callable(zonal_excess)):
        raise ValueError("Use a callable zonal excess with stiff lines and zero wind.")
    if adapted_stream and (zonal_excess is None or sheet_panels is None or not regular_current):
        raise ValueError("The adapted stream requires a regular sheet and zonal excess.")
    if len(equatorial_knots) and (sheet_panels is None or not regular_current):
        raise ValueError("Equatorial knots require the regular sheet spline.")
    if (
        isinstance(order, bool)
        or not isinstance(order, (int, np.integer))
        or not 0 <= order <= cells
    ):
        raise ValueError("Use zero to one profile pair per cell.")
    if order == 0 and pressure_pa:
        raise ValueError("Use a cold apex for stiff lines.")
    max_order = degree if max_order is None else max_order
    if sheet_order is None:
        sheet_order = max_order
    elif (
        sheet_panels is None
        or not isinstance(sheet_order, int)
        or isinstance(sheet_order, bool)
        or not 0 <= sheet_order < len(chart["phi"]) / 2
    ):
        raise ValueError("Use a resolved nonnegative sheet order with local spline panels.")
    if regular_current:
        if sheet_panels is None:
            raise ValueError("Use local sheet panels for regular equatorial currents.")
        if chart["field"].kind == "igrf":
            from experiments.gap_native.weak_fold import match_fold

            chart = match_fold(chart, regular_current=True)
    if sample_apex is not None and pressure_pa > 0:
        raise ValueError("Off-grid samples require the cold apex junction.")
    if cut is not None and not RI <= cut <= rm:
        raise ValueError("Use RI <= cut <= RM.")
    if not (
        np.isfinite(terminal_speed)
        and terminal_speed > 0
        and np.isfinite(pressure_pa)
        and pressure_pa >= 0
        and 0 <= max_order <= degree
        and len(chart["phi"]) > 2 * max_order
    ):
        raise ValueError(
            "Resolve the angular order and supply a positive terminal speed and nonnegative pressure."
        )
    if arc_top is None and (separatrix is not None or flux_modes is not None):
        raise ValueError("Flux tests and split cap quadrature require a matched arc.")
    if flux_modes is not None:
        if not (
            isinstance(flux_modes, tuple)
            and len(flux_modes) == 2
            and all(isinstance(n, int) for n in flux_modes)
            and flux_modes[0] >= 1
            and 0 <= flux_modes[1] <= vacuum_degree
        ):
            raise ValueError("Use (positive profile count, nonnegative resolved order).")
    if plasmapause is not None:
        if (
            light_background
            or np.shape(plasmapause) != (2,)
            or not 1.6 * RE <= plasmapause[0] < plasmapause[1] <= 4 * RE
            or plasmapause[1] < (arc_top if arc_top is not None else rm)
        ):
            raise ValueError("Specify a 1.6 to 4 RE fill interval covering the upper radius.")
    if arc_top is not None:
        if not RI < rm < arc_top <= 4 * RE or cap_modes or pressure_pa:
            raise ValueError("Use rm < arc_top <= 4 RE with smooth harmonics and cold legs.")
        if order and not light_background and plasmapause is None:
            raise ValueError("Use one continuous mass prescription for matched arcs.")
        from experiments.gap_native.matched_arc import terminal_impedance, vacuum_remainder

        space = harmonics(degree, radial, arc_top, max_order=max_order)
        space.update(rm=rm, arc_top=arc_top)
    else:
        space = harmonics(degree, radial, rm, max_order=max_order)
    if radial_quadrature is not None and not (
        radial_shells is not None and isinstance(radial_quadrature, int) and radial_quadrature >= 2
    ):
        raise ValueError(
            "Direct integration requires radial shells and at least two Gauss points."
        )
    if radial_shells is not None:
        from experiments.gap_native.surface_modes import shell_space

        if surface_modes is not None or cap_modes or magnetic_labels:
            raise ValueError("Use geographic harmonics alone or with matched flux tests.")
        space = shell_space(space, radial_shells)
        if radial_quadrature is not None:
            from pynamit.simulation.electrodynamics.gap_inductance import _unit_gauss

            space.pop("shell_mass")
            space["shell_rule"] = _unit_gauss(radial_quadrature)
    if surface_kernel != "polynomial" and (surface_modes is None or magnetic_labels):
        raise ValueError("Use the free-space kernel with geographic surface modes.")
    if surface_modes is not None:
        from experiments.gap_native.surface_modes import surface_space

        if sheet_panels is None or not isinstance(surface_modes, tuple) or len(surface_modes) != 2:
            raise ValueError("Supply (maximum degree, radial count) with local sheet panels.")
        space = surface_space(space, *surface_modes, kernel=surface_kernel)
    if magnetic_labels and flux_modes is None:
        raise ValueError("Magnetic angular coordinates require matched flux tests.")
    if flux_modes is not None:
        from experiments.gap_native.angular_basis import flux_stream
        from experiments.gap_native.spatial_caps import cap_space

        space = cap_space(
            chart,
            dict(space, flux_modes=flux_modes, magnetic_labels=magnetic_labels),
            flux_modes[0],
            vacuum_degree,
        )
    elif cap_modes:
        from experiments.gap_native.spatial_caps import cap_space, cap_stream

        space = cap_space(chart, space, cap_modes, vacuum_degree)
    k, m = space["low"].shape
    if sheet_panels is not None:
        from experiments.gap_native.weak_stream import (
            conductance_stream,
            sheet_projection,
            sheet_splines,
            sheet_stream,
        )

        if flux_modes is None or separatrix is None or not arc_top < separatrix < np.inf:
            raise ValueError(
                "Use a matched flux basis with a remote separatrix for local sheet tests."
            )
        spline = sheet_splines(
            space,
            separatrix,
            sheet_panels,
            regular_current=regular_current,
            equatorial_knots=equatorial_knots,
        )
        space["sheet_spline"] = spline
        profile = None
        if adapted_stream:
            profile = conductance_stream(
                chart, rm, rows if closed_rows is None else closed_rows, zonal_excess
            )
            space["sheet_profile"] = profile
        Q = sheet_projection(chart, space, spline, sheet_order, profile=profile)
        space["stream_projection"] = Q
        k = Q.shape[1]
    if trace_modes is not None:
        from kompe import SHBasis

        from experiments.gap_native.surface_modes import line_moments

        if (
            sheet_panels is None
            or not isinstance(trace_modes, tuple)
            or len(trace_modes) != 2
            or not all(isinstance(i, int) for i in trace_modes)
            or not 0 <= trace_modes[1] <= trace_modes[0] <= vacuum_degree
            or trace_modes[0] < 1
            or 2 * trace_modes[1] >= len(chart["phi"])
        ):
            raise ValueError("Resolve trace degree and order on the vacuum and local sheet grids.")
        basis = space["interior_basis"]
        mask = (np.asarray(basis.n) <= trace_modes[0]) & (np.asarray(basis.m) <= trace_modes[1])
        space["trace_projection"] = Q[mask]
        space["trace_basis"] = SHBasis(*trace_modes)
    # χ carries H_p = -grad χ below RI. Subtracting grad ψ
    # inside gives the square of χ + ψ(RI), including cross work.
    inner = MU0 * RI * space["inner"]
    H0 = np.zeros((m + k, m + k))
    H0[:m, :m] = MU0 * RI * space["vacuum"]
    if sheet_panels is not None:
        dual = Q.T * inner
        H0[m:, m:] = dual @ Q
        H0[m:, :m] = dual @ space["projection"] @ space["low"]
    elif "inner_gram" in space:
        H0[m:, m:] = MU0 * RI * space["inner_gram"]
        H0[m:, :m] = H0[m:, m:] @ space["low"]
    else:
        H0[m:, :m] = inner[:, None] * space["low"]
        H0[m:, m:] = np.diag(inner)
    H0[:m, m:] = H0[m:, :m].T
    R0 = np.zeros((k, k))
    f0 = np.zeros(k)
    legs = []
    for opened in (False, True):
        for side in (1, -1):
            leg = geometry(
                chart,
                rm,
                rows if opened or closed_rows is None else closed_rows,
                cells,
                opened,
                side,
                sample_apex=sample_apex,
                arc_top=arc_top,
                flux_modes=flux_modes,
                separatrix=separatrix,
                magnetic_labels=magnetic_labels,
            )
            if order == 0:
                line = dict(knots=leg["knots"], apex=leg["apex"], polar=np.zeros_like(leg["apex"]))
            else:
                line = medium(
                    leg,
                    snapshot=snapshot,
                    case=case,
                    scale_m=scale_m,
                    omit_below=omit_below,
                    light_background=light_background,
                    plasmapause=plasmapause,
                )
                if arc_top is not None:
                    knots = leg["knots"][0]
                    line["grid"] = (knots[0] - knots) / (knots[0] - knots[-1])
            leg["line"] = line
            if flux_modes is not None:
                extra = flux_stream(leg, chart, space)
            elif cap_modes:
                extra = cap_stream(leg, chart, space)
            mean, slope = current_trial(line, order, travel_time=travel_time)
            spans = None
            if cut is None:
                L, B, G, A = span_energy(leg, space, mean, slope, 0.0, 1.0)
            else:
                split = lower_fractions(line, cut)
                low = span_energy(leg, space, mean, slope, 0.0, split)
                high = span_energy(leg, space, mean, slope, split, 1.0)
                # Two independent integrations. The first two tests
                # are the constant through currents on this leg.
                spans = [
                    (
                        block[0][:, :2].copy(),
                        block[1][:, :2].copy(),
                        np.einsum("ij,ijkl->ikl", fraction, slope),
                    )
                    for block, fraction in ((low, split), (high, 1 - split))
                ]
                L, B, G, A = (x + y for x, y in zip(low, high, strict=True))
            H0[:m, :m] += G
            if arc_top is not None and opened:
                H0[:m, :m] += vacuum_remainder(chart, leg, space)
            p, h = pedersen, hall
            if conductance is not None:
                p, h = conductance(leg["sheet"]["theta"], leg["sheet"]["phi"])
                if np.shape(p) != leg["q"].shape or np.shape(h) != leg["q"].shape:
                    raise ValueError("Supply one conductance pair per footpoint.")
            foot = sheet(
                space["basis"],
                leg["sheet"],
                pedersen=p,
                hall=h,
                speed=speed,
                wind_order=wind_order,
                stream=sheet_stream(chart, leg, spline, sheet_order, profile=profile)
                if sheet_panels is not None
                else None,
            )
            if zonal_excess is not None and not opened:
                from experiments.gap_native.short_arcs import add_zonal_response

                foot = add_zonal_response(foot, zonal_excess(foot["theta"], foot["phi"]))
            foot["polar"] = line["polar"]
            if sheet_panels is None and (cap_modes or flux_modes is not None):
                foot["stream"] = np.concatenate((foot["stream"], extra), axis=-1)
            S = foot["stream"]
            end = mean[:, 0] + 0.5 * slope[:, 0]
            X = foot["jump"] @ end
            R = foot["R"] * foot["area"][:, None, None]
            wind = foot["emf"] * foot["area"][:, None]
            w = leg["weight"]
            if regular_current:
                # Contract the rays first. A matrix per ray would cost
                # more than 25 GB for the full degree-16 IGRF study.
                R0 += S.reshape(-1, k).T @ ((w[:, None, None] * R) @ S).reshape(-1, k)
            else:
                R0 += np.einsum("i,ijk->jk", w, _tr(S) @ R @ S)
            f0 += np.einsum("i,ijk,ij->k", w, S, wind)
            D = _tr(X) @ R @ X
            drive = (_tr(X) @ wind[..., None])[..., 0]
            terminal = source = phi = None
            if opened:
                phi = np.tile(np.radians(chart["phi"]), len(w) // len(chart["phi"]))
                terminal = MU0 * terminal_speed * np.linalg.inv(leg["top"])
                D[:, :2, :2] += terminal
                # V = Z I + 2 V_in. I points out of the domain.
                if incoming is not None:
                    voltage = np.asarray(incoming(side, leg["q"], phi))
                    if (
                        voltage.shape != (len(w), 2)
                        or not np.isrealobj(voltage)
                        or not np.isfinite(voltage).all()
                    ):
                        raise ValueError("Provide a finite real pair of voltages per cap ray.")
                    source = -2.0 * voltage
                    drive[:, :2] += source
            legs.append(
                dict(
                    L=L,
                    B=B,
                    A=A,
                    D=D,
                    forward=_tr(X) @ R @ S,
                    back=_tr(S) @ R @ X,
                    f=drive,
                    source=source,
                    w=w,
                    foot=foot,
                    X=X,
                    end=end,
                    spans=spans,
                    terminal=terminal,
                    terminal_speed=terminal_speed,
                    terminal_area=leg["top_area"],
                    terminal_phi=phi,
                    drift=leg["drift"],
                    end_angle=leg["knots"][:, -1].copy(),
                    q=leg["q"],
                    apex=leg["apex"],
                    side=side,
                )
            )
            if trace_modes is not None:
                legs[-1]["moments"] = line_moments(leg, mean, space["trace_basis"])
    if radial_shells is not None and radial_quadrature is None:
        from experiments.gap_native.surface_modes import finish_shells

        finish_shells(space, H0, legs)
    if arc_top is not None:
        terminal_impedance(legs[2:])
    sound = None
    if pressure_pa:
        from experiments.gap_native.global_sound import prepare_apex

        sound = prepare_apex(
            chart, rows, rm, snapshot, pressure_pa, cells=128, case=case, scale_m=scale_m
        )
    model = dict(space=space, cut=cut, H=H0, R=R0, f=f0, legs=legs, sound=sound)
    if fast_modes is not None:
        from experiments.gap_native.fast_exterior import fast_channels

        model["fast"] = fast_channels(legs[2:], fast_modes)
    return model


def with_reference(model, voltage, current):
    """Drive the exterior by a known terminal pair at one frequency.

    Both arrays have axes (north/south, ray, q/phi). V is minus
    the transverse electric covector in volts, I the outward jump
    current in A per label area. The reference must use these exact
    labels, cuts and magnetic continuation. A raw magnetic trace
    includes the potential field and is not the jump current.

    Replace V=Z_ext I by V−V0=Z_ext (I−I0). This retains the
    response to a changed ionosphere without returning the known
    background twice. Reuse all matrices of the undriven model.
    """
    voltage, current = np.asarray(voltage), np.asarray(current)
    caps = model["legs"][2:]
    shape = (2, len(caps[0]["w"]), 2)
    if any(x.shape != shape or not np.all(np.isfinite(x)) for x in (voltage, current)):
        raise ValueError("Supply finite terminal voltage and current on both cap grids.")
    legs = model["legs"][:2]
    for leg, v0, i0 in zip(caps, voltage, current, strict=True):
        if leg["source"] is not None:
            raise ValueError("Assemble without an incoming generator for reference forcing.")
        source = (leg["terminal"] @ i0[..., None])[..., 0] - v0
        f = leg["f"].astype(complex)
        f[:, :2] += source
        legs.append(dict(leg, f=f, source=source, reference=(v0.copy(), i0.copy())))
    return dict(model, legs=legs)


def terminal_fields(model, solution):
    """Recover total V and I on both cap grids for reference forcing."""
    current = np.stack([x[:, :2] for x in solution["current"][2:]])
    voltage = []
    for j, (leg, i) in enumerate(zip(model["legs"][2:], current, strict=True)):
        v = (leg["terminal"] @ i[..., None])[..., 0]
        if "return_voltage" in solution:
            v += solution["return_voltage"][j]
        if leg["source"] is not None:
            v -= leg["source"]
        voltage.append(v)
    return np.stack(voltage), current


def _local_response(leg, s, *, compliance=False):
    """Map minus the global unknowns and a unit drive to I.

    The last two columns give the compliance at the common apex.
    Cap compliance is needed only for coupled terminals.
    """
    Z = leg["D"] + s * leg["L"] + leg["A"] / s
    rhs = np.concatenate((s * leg["B"], leg["forward"], leg["f"][..., None]), axis=-1)
    if leg["terminal"] is None or compliance:
        apex = np.broadcast_to(np.eye(Z.shape[-1], 2), Z.shape[:2] + (2,))
        rhs = np.concatenate((rhs, apex), axis=-1)
    scale = np.sqrt(np.abs(Z.diagonal(axis1=1, axis2=2)))
    return (
        np.linalg.solve(Z / scale[:, None, :] / scale[:, :, None], rhs / scale[:, :, None])
        / scale[:, :, None]
    )


def _paired_terminals(legs, s, return_time, *, fast=None):
    """Connect paired cap rays by a lossless shear delay.

    For terminal Z = L Lᵀ use u = Lᵀ I, v = L⁻¹ V. A returning
    wave b gives v = u + 2 b. The wave leaving this port is
    a = u + b. A prescribed generator voltage is in series with
    this passive element. Each leg's q and phi axes are paired in
    the power-normalized frame. Infinite time means escape.
    """
    t = np.asarray(return_time)
    if t.shape != legs[0]["q"].shape or not np.isrealobj(t) or not np.all(t >= 0):
        raise ValueError("Give nonnegative travel seconds per cap ray, or +inf for escape.")
    delay = np.zeros(t.shape, complex)
    keep = np.isfinite(t)
    delay[keep] = np.exp(-s * t[keep])
    d = delay[:, None, None]

    roots, free, coupling, outgoing, reflection = [], [], [], [], []
    for leg in legs:
        L = np.linalg.cholesky(leg["terminal"])
        local = _local_response(leg, s, compliance=True)
        X = local[:, :, :-2]
        P = local[:, :, -2:] @ (2 * L)
        # Local currents X - P b, outgoing wave a = a0 + R b.
        roots.append(L)
        free.append(X)
        coupling.append(P)
        launch = _tr(L) @ X[:, :2]
        if "reference" in leg:
            # Only the current increment launches an additional wave.
            launch[:, :, -1] -= (_tr(L) @ leg["reference"][1][..., None])[..., 0]
        outgoing.append(launch)
        reflection.append(np.eye(2) - _tr(L) @ P[:, :2])
    # b_N = d a_S and b_S = d a_N. Eliminate b_S locally.
    n, south = outgoing
    rn, rs = reflection
    bn = np.linalg.solve(np.eye(2) - d**2 * (rs @ rn), d * (south + d * (rs @ n)))
    bs = d * (n + rn @ bn)
    waves = [bn, bs]
    if fast is not None:
        from experiments.gap_native.fast_exterior import separate_return

        waves = separate_return(fast, s, legs[0]["w"], d, outgoing, reflection, waves)
    currents = [X - P @ b for X, P, b in zip(free, coupling, waves, strict=True)]
    voltages = [2 * L @ b for L, b in zip(roots, waves, strict=True)]
    return currents, voltages


def _ray_responses(model, legs, s, return_time):
    """Solve apex and exterior junctions for the load columns."""
    Y = 0
    if model["sound"] is not None:
        from experiments.gap_native.global_sound import apex_admittance

        Y = apex_admittance(model["sound"], s)
    n, south = (_local_response(leg, s) for leg in legs[:2])
    # I_N + I_S = Y V at each apex, including rank-deficient Y.
    both = n[:, :2] + south[:, :2]
    V = np.linalg.solve(both[:, :, -2:] + Y, both[:, :, :-2])
    responses = [x[:, :, :-2] - x[:, :, -2:] @ V for x in (n, south)]
    if return_time is None and "fast" in model:
        return_time = np.full_like(legs[2]["q"], np.inf)
    if return_time is None:
        responses.extend(_local_response(leg, s) for leg in legs[2:])
    else:
        paired, voltage = _paired_terminals(legs[2:], s, return_time, fast=model.get("fast"))
        responses.extend(paired)
    return responses, V, voltage if return_time is not None else None


def _active(model, delay):
    """Remove only zero-weight samples from the current solve."""
    legs = []
    for leg in model["legs"]:
        use = leg["w"] > 0
        if use.all():
            legs.append(leg)
            continue
        subset = {
            key: leg[key][use] for key in ("q", "w", "L", "D", "A", "B", "forward", "back", "f")
        }
        if leg["terminal"] is not None:
            subset["terminal"] = leg["terminal"][use]
        if "reference" in leg:
            subset["reference"] = tuple(x[use] for x in leg["reference"])
        legs.append(dict(leg, **subset))
    # The two orientations share the same terminal quadrature.
    use = model["legs"][2]["w"] > 0
    active = dict(model, legs=legs)
    if "fast" in model:
        active["fast"] = [(u[use], freq) for u, freq in model["fast"]]
    return active, None if delay is None else np.asarray(delay)[use]


def _frequency(model, s, delay):
    if np.ndim(s) != 0 or not np.isfinite(s) or s.real <= 0:
        raise ValueError("Supply a finite Laplace frequency with Re(s)>0.")
    if "arc_top" in model["space"] and delay is None:
        raise ValueError("Supply the residual travel time beyond the matched legs.")
    if delay is not None and np.shape(delay) != model["legs"][2]["w"].shape:
        raise ValueError("Supply one delay in seconds per terminal ray.")
    return complex(s)


def _condense(model, s, delay, columns, *, trial=None, include_sheet=True):
    """Contract the same ray response for every global solve.

    With columns=None retain the maps for direct recovery. A
    magnetic trial matrix selects input columns only. Keep all
    output tests and divide magnetic rows by s in this case so
    the residual measures missing magnetic work.
    """
    s = _frequency(model, s, delay)
    m = model["space"]["low"].shape[1]
    legs = model["legs"]
    loads = [leg["B"] for leg in legs]
    if trial is None:
        k = m
        matrix = s * model["H"]
        factor = s
    else:
        k = trial.shape[1]
        width = k + (len(model["f"]) if include_sheet else 0)
        matrix = np.empty((len(model["H"]), width), complex)
        matrix[:, :k] = model["H"][:, :m] @ trial
        if include_sheet:
            matrix[:, k:] = model["H"][:, m:]
        matrix[m:] *= s
        loads = [(B.reshape(-1, m) @ trial).reshape(*B.shape[:2], k) for B in loads]
        factor = 1.0
    if include_sheet:
        matrix[m:, k:] += model["R"]
    rhs = np.r_[np.zeros(m), model["f"]].astype(complex)
    width = matrix.shape[1]
    size = width if columns is None else columns
    for i in range(0, width, size):
        j = min(width, i + size)
        stream = slice(max(0, i - k), max(0, j - k))
        batch = [
            dict(leg, B=b[:, :, i:j], forward=leg["forward"][:, :, stream])
            for leg, b in zip(legs, loads, strict=True)
        ]
        response, apex, voltage = _ray_responses(model, batch, s, delay)
        for leg, x in zip(legs, response, strict=True):
            # Test the line field and the sheet voltage separately.
            # Hall rotation makes back different from forward.T.
            y = (x * leg["w"][:, None, None]).reshape(-1, j - i + 1).view(float)
            for rows, test, scale in (
                (slice(0, m), leg["B"], factor),
                (slice(m, None), _tr(leg["back"]), 1.0),
            ):
                work = (test.reshape(len(y), -1).T @ y).view(complex)
                matrix[rows, i:j] -= scale * work[:, :-1]
                if i == 0:
                    rhs[rows] -= scale * work[:, -1]
        if columns is None:
            return matrix, rhs, response, apex, voltage
        del response, apex, voltage
    return matrix, rhs


def condense(model, s, *, return_time=None):
    """Eliminate currents and retain maps for repeated recovery.

    Supply one-way travel seconds beyond the retained legs for
    paired caps. Unmatched caps radiate independently by default.
    """
    return _condense(model, s, return_time, None)


def angular_system(model, s, return_time, *, columns=320):
    """Assemble the global system in batches without saving maps."""
    if not isinstance(columns, int) or columns < 1:
        raise ValueError("Use a positive number of columns.")
    return _condense(model, s, return_time, columns)


def angular_state(model, s, return_time, z):
    """Recover currents and voltages for a solved z=(ψ,χ)."""
    s = _frequency(model, s, return_time)
    if np.shape(z) != (len(model["H"]),):
        raise ValueError("Supply the full magnetic and stream vector.")
    m = model["space"]["low"].shape[1]
    legs = []
    for leg in model["legs"]:
        # Reapply only the solved linear combination of the loads.
        f = leg["f"] - s * (leg["B"] @ z[:m]) - leg["forward"] @ z[m:]
        legs.append(dict(leg, f=f, B=leg["B"][:, :, :0], forward=leg["forward"][:, :, :0]))
    response, apex, voltage = _ray_responses(model, legs, s, return_time)
    state = dict(z=z, current=[x[..., 0] for x in response], apex=apex[..., 0])
    if voltage is not None:
        state["return_voltage"] = [v[..., 0] for v in voltage]
    return state


def _solve_scaled(global_form, rhs):
    scale = np.sqrt(abs(global_form.diagonal()))
    return np.linalg.solve(global_form / np.outer(scale, scale), rhs / scale) / scale


def recover(global_form, rhs, responses, V, voltage, *, keep=None):
    """Solve on selected global tests and reconstruct the rays.

    The rays are independent of angular degree before condensation.
    Restrict both trial and test columns before inverting the Schur
    complement. A truncated full solution would fail the work identity.
    """
    if keep is not None:
        keep = np.asarray(keep)
        if keep.dtype != bool or keep.shape != rhs.shape or not keep.any():
            raise ValueError("Supply a nonempty Boolean selection of global unknowns.")
        global_form = global_form[np.ix_(keep, keep)]
        rhs = rhs[keep]
    z = _solve_scaled(global_form, rhs)
    if keep is not None:
        full = np.zeros(len(keep), dtype=complex)
        full[keep] = z
        z = full
    coeff = np.r_[-z, 1.0]
    state = dict(z=z, current=[x @ coeff for x in responses], apex=V @ coeff)
    if voltage is not None:
        state["return_voltage"] = [v @ coeff for v in voltage]
    return state


def solve(model, s, *, return_time=None):
    """Solve in batches, then recover every ray including probes."""
    s = _frequency(model, s, return_time)
    active, delay = _active(model, return_time)
    matrix, rhs = angular_system(active, s, delay)
    return angular_state(model, s, return_time, _solve_scaled(matrix, rhs))


def diagnose(model, solution, s):
    """Check work and magnetic stationarity using uncondensed fields.

    With a reference pair, open is incremental passive work and
    injected includes the cross work with both reference fields.
    In either convention open minus injected is net outward power.
    """
    z = solution["z"]
    m = model["space"]["low"].shape[1]
    psi, chi = z[:m], z[m:]
    # With a complex Earth load the terminal work is Re(s z* H(s) z).
    # Keep the real magnetic diagnostic separate from that power.
    potential = np.vdot(z, model["H"] @ z)
    magnetic = potential.real
    grad = model["H"][:m] @ z
    power = heat = polar = out = injected = 0.0
    sheets = []
    for j, (leg, x) in enumerate(zip(model["legs"], solution["current"], strict=True)):
        foot = leg["foot"]
        w = leg["w"]
        K = (leg["X"] @ x[..., None])[..., 0] + foot["stream"] @ chi
        sheets.append(K / RI)
        area = w * foot["area"]
        power += np.vdot(K, area[:, None] * foot["emf"]).real
        heat += np.vdot(K, area[:, None] * (foot["R"] @ K[..., None])[..., 0]).real
        if "reference" in leg:
            v0, i0 = leg["reference"]
            delta = x[:, :2] - i0
            drop = (leg["terminal"] @ delta[..., None])[..., 0]
            if "return_voltage" in solution:
                drop += solution["return_voltage"][j - 2]
            out += np.vdot(delta, w[:, None] * drop).real
            injected -= (
                np.vdot(x[:, :2], w[:, None] * v0).real + np.vdot(i0, w[:, None] * drop).real
            )
        elif leg["terminal"] is not None:
            if "return_voltage" in solution:
                out += np.vdot(x[:, :2], w[:, None] * solution["return_voltage"][j - 2]).real
            if leg["source"] is not None:
                injected += np.vdot(x[:, :2], w[:, None] * leg["source"]).real
            out += np.vdot(x[:, :2], w[:, None] * (leg["terminal"] @ x[:, :2, None])[..., 0]).real
        b = np.einsum("rij,ri->j", leg["B"], x * w[:, None])
        grad += b
        magnetic += (
            np.vdot(x, w[:, None] * (leg["L"] @ x[..., None])[..., 0]).real
            + 2 * np.vdot(psi, b).real
        )
        polar += np.vdot(x, w[:, None] * (leg["A"] @ x[..., None])[..., 0]).real
    jump = solution["current"][0][:, :2] + solution["current"][1][:, :2]
    gas = np.vdot(solution["apex"], jump * model["legs"][0]["w"][:, None]).real
    residual = power + injected - heat - out - s.real * magnetic - (1 / s).real * polar - gas
    if np.iscomplexobj(model["H"]):
        residual += s.imag * potential.imag
    # Dual norm also works when symmetry makes the projection zero.
    norm2 = np.vdot(grad, np.linalg.solve(model["H"][:m, :m], grad)).real
    div = np.sqrt(max(norm2, 0) / max(magnetic, 1e-30))
    return dict(
        wind=power,
        injected=injected,
        joule=heat,
        open=out,
        magnetic=magnetic,
        kinetic=polar / abs(s) ** 2,
        gas=gas,
        div=div,
        error=abs(residual) / max(abs(power) + abs(injected), 1e-30),
        sheet=sheets,
    )


def exchange(model, solution, s):
    """Reconstruct exchange at the cut independently from both ends.

    I is the power-dual current (A per label area) in the chosen
    particular-field gauge. V (volts) is minus the transverse
    field contracted with each physical label derivative.
    Retain the common magnetic potential when coupling the spans.
    Only actual crossings appear in the output.
    """
    if model["cut"] is None:
        raise ValueError("Assemble with an exchange radius first.")
    m = model["space"]["low"].shape[1]
    psi, chi = solution["z"][:m], solution["z"][m:]
    terminal, _ = terminal_fields(model, solution)
    groups = []
    for j, (leg, x) in enumerate(zip(model["legs"], solution["current"], strict=True)):
        foot = leg["foot"]

        # Potential drops from Faraday's law use the projected field
        # including its mutual interaction with every other current.
        def integrate(span, x=x):
            L, B, dI = span
            return s * ((L @ x[..., None])[..., 0] + B @ psi), (dI @ x[..., None])[..., 0]

        drop_lo, change_lo = integrate(leg["spans"][0])
        drop_hi, change_hi = integrate(leg["spans"][1])
        base = (leg["end"] @ x[..., None])[..., 0]
        K = (foot["jump"] @ base[..., None])[..., 0] + foot["stream"] @ chi
        voltage = foot["emf"] - (foot["R"] @ K[..., None])[..., 0]
        v0 = (_tr(foot["jump"]) @ voltage[..., None])[..., 0] * foot["area"][:, None]
        if leg["terminal"] is None:
            v1 = solution["apex"]
            take = leg["apex"] > model["cut"]
        else:
            v1 = terminal[j - 2]
            take = np.ones(len(x), bool)
        below = np.stack((v0 - drop_lo, base - change_lo))
        above = np.stack((v1 + drop_hi, x[:, :2] + change_hi))
        # A non-crossing line terminates at its apex. An apex
        # symmetry node with zero current is not a cut trace.
        below, above = below[:, take], above[:, take]
        norm = np.linalg.norm(below, axis=(1, 2)) + np.linalg.norm(above, axis=(1, 2))
        error = 2 * np.linalg.norm(above - below, axis=(1, 2)) / np.maximum(norm, 1e-30)
        groups.append(
            dict(ix=np.flatnonzero(take), voltage=below[0], current=below[1], error=error)
        )
    return groups
