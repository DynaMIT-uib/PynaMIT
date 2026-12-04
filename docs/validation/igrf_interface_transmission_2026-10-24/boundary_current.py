"""Cached physical current sources on both gap boundaries.

Lower: K = grad(psi_CF) + n cross grad(psi_DF).
Upper: g = -grad(psi_CF) - n cross grad(psi_DF).
In each case -Delta psi equals the transported volume or line source.
The DF sources are the prescribed transmission terms, not new unknowns.

Keep the source maps and their exact adjoints together. Only geometry,
quadrature and scalar Poisson factors are cached; no field for every
unit current is stored. The mean-free inverse, logarithmic product
quadrature and sheet traces are the same as the streaming observers.
These experimental preparations are an explicit SciPy/NumPy boundary.
"""

import numpy as np
from circuit_sheet_work import lower_source_rings, lower_source_rule
from closed_hodge_check import CHARTS as LOWER_CHARTS
from closed_hodge_check import dual_vectors, splines
from closed_local_sources import labels_fourier
from kompe.math import LinearMap
from numpy.polynomial.legendre import legvander
from scipy.sparse import csc_array, hstack
from scipy.special import roots_legendre
from scripts.tools.check_igrf_boundary_field import current_flux_density
from scripts.tools.check_igrf_source_solve import footprint_transmission_factor
from scripts.tools.check_igrf_tube_field import tube_jacobian, tube_sheet_geometry
from steady_check import INNER, OUTER
from surface_form import SurfaceForm
from upper_chart_hodge import CHARTS as UPPER_CHARTS
from upper_current_integrity import grazing_line_sources


def source_coordinates(h, *, closed=None):
    """Keep saved sources and optionally add omitted closed modes.

    Unknowns remain ordered as saved regular currents, saved logarithmic
    currents, then new closed Legendre/Fourier modes. Coordinate
    constraints and transmission liftings are unchanged. No cap or sheet
    freedom is frozen when the closed space is enlarged.
    """
    P, M = int(h["current_degree"]), int(h["current_longitude_degree"])
    regular = csc_array(h["current_amplitudes"])
    raw_log = h["closed_log_amplitudes"]
    log_width = 2 * int(h["closed_log_longitude_degree"]) + 1
    if raw_log.shape[0] != 5 * log_width or np.any(raw_log[log_width:] != 0):
        raise ValueError("Retain closed-only logarithmic source coordinates.")
    old_count = regular.shape[1] + raw_log.shape[1]
    added = np.empty(0, dtype=int)
    if closed is not None:
        p, m = closed
        if p < P or m < M:
            raise ValueError("An extension must retain every saved closed mode.")
        indices = np.arange((p + 1) * (2 * m + 1)).reshape(p + 1, 2 * m + 1)
        added = np.setdiff1d(indices.ravel(), indices[: P + 1, : 2 * M + 1].ravel())
    count = old_count + len(added)
    regular = hstack(
        (regular, csc_array((regular.shape[0], count - regular.shape[1]))), format="csc"
    )
    logarithmic = hstack(
        (
            csc_array((log_width, h["current_amplitudes"].shape[1])),
            csc_array(raw_log[:log_width]),
            csc_array((log_width, len(added))),
        ),
        format="csc",
    )
    lifting = hstack(
        (
            csc_array(h["lifting"]),
            csc_array((h["lifting"].shape[0], count - h["lifting"].shape[1])),
        ),
        format="csc",
    )
    extra = (
        None
        if closed is None
        else csc_array(
            (np.ones(len(added)), (added, old_count + np.arange(len(added)))),
            shape=((closed[0] + 1) * (2 * closed[1] + 1), count),
        )
    )
    return dict(
        regular=regular,
        logarithmic=logarithmic,
        lifting=lifting,
        extra=extra,
        closed=closed,
        added=added,
        count=count,
        old_count=old_count,
        degree=P,
        m=M,
        log_m=(log_width - 1) // 2,
        log_lifting=bool(h.get("closed_log_steady_lifting", False)),
    )


def _source_load_operator(source):
    """Prepare F and F* without retaining unrelated field geometry.

    Only scalar evaluations, physical source measures and their
    coefficient maps enter the weak loads. The returned shaped map
    has (scalar node, Fourier mode, CF/DF) output axes. Its transpose
    includes the same mean removal and every line source. Precompute
    the two integrated source rows, not a matrix of unit-current fields.
    """
    form = source.form
    shape, count = form.shape, source.count
    volume, B, V = tuple(source.volume), form.B, form.V
    mass, area = source.mass[..., 0], source.area
    lines, charge = [], np.zeros((2, count))
    for part, _, P, phases, measure, coordinates, _ in volume:
        integrated = np.einsum("qpm,vm,qv->pm", P, phases, measure, optimize=True)
        charge[part] += coordinates.T @ integrated.ravel()
    for part, chart, q, profile, coordinates in source.lines:
        patch = form.charts.index(chart)
        rows = patch * (form.local_count - 1) + np.arange(form.local_count)
        if patch < len(form.charts) // 2:
            rows = rows[::-1]
        lines.append((part, rows, form.bases[patch](q), profile, coordinates))
        charge[part] += coordinates.T @ profile.sum(axis=0)

    def action(amplitudes):
        amplitudes = np.asarray(amplitudes).reshape(count, -1)
        fields = amplitudes.shape[1]
        rhs = np.zeros((*shape, 2, fields), dtype=np.result_type(amplitudes, float))
        for part, _, P, phases, measure, coordinates, values in volume:
            raw = (coordinates @ amplitudes).reshape(P.shape[1], phases.shape[1], fields)
            meridional = np.einsum("qpm,pmf->qmf", P, raw, optimize=True)
            flux = np.einsum("qmf,vm->qvf", meridional, phases, optimize=True) * measure[..., None]
            angular = np.einsum("qvf,vm->qmf", flux, V, optimize=True)
            rhs[..., part, :] += (values.T @ angular.reshape(len(measure), -1)).reshape(
                *shape, fields
            )
        for part, rows, values, profile, coordinates in lines:
            flux = profile @ (coordinates @ amplitudes)
            rhs[rows, :, part] += values[:, None, None] * (V.T @ flux)
        rhs -= mass[..., None, None] * (charge @ amplitudes / area)[None, None]
        return rhs.reshape(-1, fields)

    def adjoint(potentials):
        potentials = np.asarray(potentials).reshape(*shape, 2, -1)
        fields = potentials.shape[-1]
        meridional = (B @ potentials.reshape(shape[0], -1)).reshape(B.shape[0], shape[1], -1)
        value = np.einsum("qmf,vm->qvf", meridional, V, optimize=True).reshape(
            B.shape[0], len(V), 2, fields
        )
        work = np.zeros((count, fields), dtype=np.result_type(potentials, float))
        for part, rings, P, phases, measure, coordinates, _ in volume:
            angular = np.einsum(
                "qvf,qv,vm->qmf", value[rings, :, part], measure, phases, optimize=True
            )
            raw = np.einsum("qpm,qmf->pmf", P, angular, optimize=True)
            work += coordinates.T @ raw.reshape(-1, fields)
        for part, rows, values, profile, coordinates in lines:
            trace = V @ np.einsum("i,imf->mf", values, potentials[rows, :, part])
            work += coordinates.T @ (profile.T @ trace)
        mean = np.einsum("nm,nmpf->pf", mass, potentials) / area
        return work - charge.T @ mean

    return (
        LinearMap(
            (2 * int(np.prod(shape)), count),
            np.dtype(float),
            lambda x: action(x)[:, 0],
            lambda x: adjoint(x)[:, 0],
            action,
            adjoint,
            output_shape=(*shape, 2),
        ),
        charge,
    )


class BoundaryCurrent:
    """One boundary's source reconstruction and physical work adjoint.

    Volume terms are (CF/DF, rings, meridional profiles, Fourier values,
    integrated flux measure, coefficient map). Profiles retain their
    polynomial and phase axes, including the polar envelope. Lines are
    (CF/DF, chart, q, integrated line profiles, coefficient map).
    CF=0 and DF=1. All fields retain a final batch axis.
    """

    def __init__(self, form, volume, lines, count, sign):
        self.form, self.lines, self.count, self.sign = form, lines, count, sign
        self.volume = [(*term, form.B[term[1]]) for term in volume]
        self.mass = form.flux_work(form.weights[..., None])
        self.area = form.weights.sum()
        self.source_load, self.net_source = _source_load_operator(self)

    def source_rhs(self, amplitudes):
        """Weak CF/DF sources for the mean-free Green inverse."""
        amplitudes = np.asarray(amplitudes).reshape(self.count, -1)
        rhs = self.source_load(amplitudes)
        return rhs.reshape(*self.form.shape, -1), self.net_source @ amplitudes

    def source_adjoint(self, potentials):
        """Transpose source_rhs, including both source means."""
        return self.source_load.adjoint()(potentials.reshape(*self.form.shape, 2, -1))

    def current(self, amplitudes):
        """Reconstruct K or g, with all tied transmission sources."""
        rhs, charge = self.source_rhs(amplitudes)
        potential = self.form.solve(rhs)
        cf, df = np.split(potential, 2, axis=-1)
        current = self.sign * (self.form.gradient(cf) + self.form.gradient(df, rotated=True))
        return current, potential, charge

    def work(self, electric):
        """Pair every current test with E, without unit fields."""
        rhs = np.concatenate(
            (self.form.gradient_work(electric), self.form.gradient_work(electric, rotated=True)),
            axis=-1,
        )
        return self.sign * self.source_adjoint(self.form.solve(rhs))

    def transform(self, embedding):
        """Change current coordinates in both source and adjoint."""
        self.volume = [(*term[:-2], term[-2] @ embedding, term[-1]) for term in self.volume]
        self.lines = [(*term[:-1], term[-1] @ embedding) for term in self.lines]
        self.count = embedding.shape[1]
        self.source_load, self.net_source = _source_load_operator(self)


def boundary_work_operator(boundary, scalar, tensor):
    """Retain currents and free scalars in physical boundary work.

    Local state is (FAC/sheet amplitudes, free scalar coefficients).
    The supplied scalar uses the boundary's physical quadrature rings;
    omit only its pole/gauge entries, returned alongside the LinearMap.
    K or g = J_source(alpha) + n cross grad(chi), E = tensor @ (K or g).
    Return work against BOTH kinds of tests. This is the uncondensed
    operator for dynamics, not the scalar equilibration used at steady
    state. The current-tied scalar sources and their work stay intact.

    Boundary source/Poisson and scalar-gradient operations are reused.
    The adjoint transposes the supplied tensor, retaining Hall signs
    and raw quadrature. Forcing is separate: pair the prescribed drive
    with boundary.work and scalar.gradient_work on the same rings.
    These preparations and applications are an explicit CPU boundary.
    """
    total = int(np.prod(scalar.shape))
    free = np.setdiff1d(np.arange(total), scalar.fixed)
    count = boundary.count + len(free)

    def action(values, *, transpose=False):
        values = np.asarray(values).reshape(count, -1)
        J, _, _ = boundary.current(values[: boundary.count])
        chi = np.zeros((total, values.shape[-1]), dtype=values.dtype)
        chi[free] = values[boundary.count :]
        J += scalar.gradient(chi.reshape(*scalar.shape, -1), rotated=True)
        E = (tensor.swapaxes(-1, -2) if transpose else tensor) @ J
        return np.concatenate(
            (boundary.work(E), scalar.gradient_work(E, rotated=True).reshape(total, -1)[free])
        )

    return (
        LinearMap(
            (count, count),
            np.dtype(float),
            lambda x: action(x)[:, 0],
            lambda x: action(x, transpose=True)[:, 0],
            action,
            lambda x: action(x, transpose=True),
        ),
        free,
    )


def equilibrate_boundary(boundary, scalar, tensor, amplitudes, *, drive=None):
    """Eliminate free scalar rows; retain every current work equation.

    K (or g) = J_source + n cross grad(chi), E = tensor J + drive.
    Solve integral (n cross grad(test)).E = 0 for chi. At the upper
    boundary chi is minus the magnetic-potential trace in audit units.
    This is static condensation, not filtering E or fixing any FAC.
    """
    current, source, charge = boundary.current(amplitudes)
    electric = tensor @ current
    if drive is not None:
        electric += drive[..., None]
    chi = scalar.solve(-scalar.gradient_work(electric, rotated=True))
    correction = scalar.gradient(chi, rotated=True)
    return current + correction, electric + tensor @ correction, source, chi, charge


def lower_current(h, geometry, coordinates, field, rule, *, degree=3):
    """Prepare lower FACs, sheets and their tied DF sources."""
    intervals, m, nv, order = rule
    P, M = coordinates["degree"], coordinates["m"]
    width, size = 2 * M + 1, (P + 1) * (2 * M + 1)
    raw, logs, lifting = (coordinates[k] for k in ("regular", "logarithmic", "lifting"))
    lift_width, lift_size = lifting.shape[0] // 10, 4 * (lifting.shape[0] // 10)
    v, dv = 2 * np.pi * np.arange(nv) / nv, 2 * np.pi / nv
    V, Vlog = labels_fourier(v, M), labels_fourier(v, coordinates["log_m"])
    trial = {k.removeprefix("trial_"): x for k, x in h.items() if k.startswith("trial_")}
    rows, volume, lines = [], [], []
    for patch, chart in enumerate(LOWER_CHARTS):
        region, leg = chart
        cap, sign = region == "cap", 1 - 2 * leg
        rings = list(lower_source_rings(trial, geometry, chart, intervals, nv, order))
        a, wa = (np.array([row[i] for row in rings]) for i in (0, 1))
        flux, kappa = [], []
        for angle, _, q, dual, W, table in rings:
            rows.append((patch, q, dual, table["points"] / INNER, W))
            flux.append(
                current_flux_density(
                    geometry[region]["boundaries"][INNER],
                    angle,
                    v,
                    radial_degree=0,
                    longitude_degree=0,
                    cap_profile="grazing",
                )[:, 0]
            )
            kappa.append(
                footprint_transmission_factor(
                    field, table["points"], table["surface_jacobian"][:, 1]
                )
            )
        select = slice(len(rows) - len(rings), len(rows))
        flux, kappa = np.asarray(flux) * (sign * dv), np.asarray(kappa)
        measure = flux * wa[:, None]
        t = 2 * np.sin(a) - 1 if cap else 2 * np.sin(a) ** 2 - 1
        orders = np.r_[0, np.repeat(np.arange(1, M + 1), 2)]
        envelope = np.cos(a[:, None]) ** orders if cap else np.ones((1, 1))
        region_index = 1 + leg if cap else 0
        profiles = legvander(t, P)[..., None] * envelope[:, None, :]
        if cap and "cap_basis" in coordinates:
            values = coordinates["cap_basis"].values(a)
            profiles = np.zeros((len(a), P + 1, width))
            profiles[:, : values.shape[1], : values.shape[2]] = values
        volume.append(
            (0, select, profiles, V, measure, raw[region_index * size : (region_index + 1) * size])
        )
        if cap:
            volume.append(
                (
                    1,
                    select,
                    legvander(t, 3)[..., None] * envelope[:, None, :lift_width],
                    V[:, :lift_width],
                    measure * kappa,
                    lifting[leg * lift_size : (leg + 1) * lift_size],
                )
            )
        else:
            wlog = lower_source_rule(trial, chart, intervals, order)[2]
            logarithmic = flux * wlog[:, None]
            volume.append((0, select, np.ones((len(a), 1, 1)), Vlog, logarithmic, logs))
            if coordinates["log_lifting"]:
                volume.append(
                    (1, select, np.ones((len(a), 1, 1)), Vlog, logarithmic * kappa, logs)
                )
            if coordinates["extra"] is not None:
                p, mf = coordinates["closed"]
                volume.append(
                    (
                        0,
                        select,
                        legvander(t, p)[..., None],
                        labels_fourier(v, mf),
                        measure,
                        coordinates["extra"],
                    )
                )
            continue
        labels = np.column_stack((np.zeros(nv), v, np.ones(nv)))
        x, J = tube_jacobian(geometry["cap"], labels)
        sheet = tube_sheet_geometry(geometry["cap"])
        F = (np.exp(1j * v[:, None] * sheet["orders"]) @ sheet["flux"]).real
        kappa = footprint_transmission_factor(field, x[:, leg], J[:, 1, leg])
        profile = (sign * dv * F)[:, None] * V
        lines.append(
            (0, chart, 0.0, profile, raw[3 * size + leg * width : 3 * size + (leg + 1) * width])
        )
        lines.append(
            (
                1,
                chart,
                0.0,
                profile[:, :lift_width] * kappa[:, None],
                lifting[2 * lift_size + leg * lift_width : 2 * lift_size + (leg + 1) * lift_width],
            )
        )
    form = SurfaceForm(
        *(np.array([row[i] for row in rows]) for i in range(5)),
        charts=LOWER_CHARTS,
        intervals=intervals,
        m=m,
        degree=degree,
    )
    return BoundaryCurrent(form, volume, lines, coordinates["count"], 1)


def upper_current(geometry, coordinates, rule, *, degree=3):
    """Prepare both caps and the single shared upper sheet line."""
    intervals, m, nv, order = rule
    P, M = coordinates["degree"], coordinates["m"]
    width, size = 2 * M + 1, (P + 1) * (2 * M + 1)
    raw = coordinates["regular"]
    v, dv = 2 * np.pi * np.arange(nv) / nv, 2 * np.pi / nv
    V = labels_fourier(v, M)
    edges = np.unique(splines(intervals, degree).t)
    z, w = roots_legendre(order)
    q = ((edges[1:] + edges[:-1])[:, None] + np.diff(edges)[:, None] * z).ravel() / 2
    wq = (np.diff(edges)[:, None] * w).ravel() / 2
    rows, volume = [], []
    for patch, chart in enumerate(UPPER_CHARTS):
        leg = chart[1]
        flux = []
        for value, weight in zip(q, wq, strict=True):
            a = value * np.pi / 2
            labels = np.column_stack((np.full(nv, a), v, np.zeros(nv)))
            x, J = tube_jacobian(geometry["cap"], labels)
            jac = J[:, :2, leg].copy()
            jac[:, 0] *= np.pi / 2
            dual, area = dual_vectors(jac)
            rows.append((patch, value, dual, x[:, leg] / OUTER, area * weight * dv))
            flux.append(
                current_flux_density(
                    geometry["cap"]["boundaries"][OUTER],
                    a,
                    v,
                    radial_degree=0,
                    longitude_degree=0,
                    cap_profile="grazing",
                )[:, 0]
            )
        select = slice(len(rows) - len(q), len(rows))
        measure = np.array(flux) * ((1 - 2 * leg) * wq * np.pi / 2 * dv)[:, None]
        orders = np.r_[0, np.repeat(np.arange(1, M + 1), 2)]
        envelope = np.cos(q[:, None] * np.pi / 2) ** orders
        profiles = legvander(2 * np.sin(q * np.pi / 2) - 1, P)[..., None] * envelope[:, None, :]
        if "cap_basis" in coordinates:
            values = coordinates["cap_basis"].values(q * np.pi / 2)
            profiles = np.zeros((len(q), P + 1, width))
            profiles[:, : values.shape[1], : values.shape[2]] = values
        volume.append((0, select, profiles, V, measure, raw[(1 + leg) * size : (2 + leg) * size]))
    _, divergence, curl = grazing_line_sources(geometry, M, nv)
    sheet_difference = raw[3 * size : 3 * size + width] - raw[3 * size + width :]
    lines = [
        (part, UPPER_CHARTS[0], 0.0, profile, sheet_difference)
        for part, profile in enumerate((divergence, curl))
    ]
    form = SurfaceForm(
        *(np.array([row[i] for row in rows]) for i in range(5)),
        charts=UPPER_CHARTS,
        intervals=intervals,
        m=m,
        degree=degree,
    )
    return BoundaryCurrent(form, volume, lines, coordinates["count"], -1)
