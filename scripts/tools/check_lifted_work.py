"""Independent energy/work audit of the quadratic-enriched m=6 history.

Integrate fields, not the saved evolution metric or work matrix.
Potential energy includes both lifts and the direct regional sheet.
Current energy includes regular, paired and terminating fields with all
cross terms. Fourier orthogonality reduces setup to one real phase;
both phases of the actual histories are retained. This CPU validation
experiment is not a Simulation API or release gate.

--potential-only refines that field integral without repeating unchanged
current and boundary integrals. It does not report an energy balance.

The current field uses a finite SH poloidal reconstruction and a radial
Hermite table, unlike the untruncated source-layer ribbon evaluator.
Refine that cutoff separately from quadrature. No energy comparison
alone certifies their field tails or the full Faraday equations.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis, SphericalGrid
from kompe.basis import BasisSubset
from kompe.constants import MU0
from scripts.tools.check_boundary_lifting import lifted_history_samples, upper_history_extension
from scripts.tools.check_current_boundary import current_boundary_potential
from scripts.tools.check_gap_reconstruction import poloidal_field_interpolator
from scripts.tools.check_grazing_current import (
    grazing_poloidal_coefficients,
    grazing_toroidal_field,
)
from scripts.tools.check_mage_impedance import reference_fields
from scripts.tools.check_mage_reconstruction import regional_state_orders
from scripts.tools.check_mage_work import sheet_power
from scripts.tools.check_regional_traces import (
    _surface_curl_energy,
    equatorial_potential_traces,
    equatorial_quadratic_traces,
    regional_potential_traces,
)

from pynamit.simulation.electrodynamics.dipole_currents import (
    DipoleCurrentBasis,
    _dipole_energy_quadrature,
)
from pynamit.simulation.electrodynamics.dipole_junction import (
    _junction_neumann_coefficients,
    _junction_toroidal_field,
)
from pynamit.simulation.electrodynamics.field_line_induction import dipole_boundary_grid


def current_phase_energy(
    currents, basis, poloidal, radial_edges, *, order, source_order, angular_order, radial_order
):
    """Integrate one real current phase, with both sheet families.

    poloidal(r) supplies the positive-current phase's (Br,B_cf)
    coefficients in the negative SH phase, shaped (Nr,Ndegree,Nvolume).
    This convention is the dipole current's quarter-turn in longitude,
    not a potential-coordinate sign convention. The returned physical
    Gram acts on positive-phase volume coordinates, paired sheet,
    then terminating sheet. The negative current phase has the same
    Gram and is longitude-orthogonal; callers retain both histories.

    Use positive volume quadrature and exact longitude integration.
    The toroidal field is sampled at two quadrature phases; its square
    is averaged. The poloidal part uses independent SH orthogonality.
    No saved magnetic metric, load, or evolution matrix enters here.
    """
    a, R = currents.inner_radius, currents.outer_radius
    raw = np.broadcast_to(currents.orders[None, :, None], currents.raw_shape).ravel()
    phases = raw[np.argmax(abs(currents.embedding.to_matrix()), axis=0)]
    columns = np.flatnonzero(phases == order)
    signed = np.r_[basis.cosine_order.ravel(), -basis.sine_order.ravel()]
    rows = np.flatnonzero(signed == -order)
    n = np.asarray(basis.n)[rows]
    norms = 4 * np.pi / (2 * n + 1)
    gram = np.zeros((columns.size + 2, columns.size + 2))
    for r, dr, grid in _dipole_energy_quadrature(radial_edges, 0, angular_order, radial_order):
        points = SphericalGrid(
            theta=np.tile(grid.theta, 2), phi=np.repeat([0, 90 / order], grid.size)
        )
        theta, phi = np.deg2rad(points.theta), np.deg2rad(points.phi)
        rho = np.full(points.size, r / a)
        field = np.concatenate(
            (
                currents.toroidal_field_operator(
                    points, r, quadrature_order=source_order
                ).to_array()[..., columns],
                _junction_toroidal_field(np.array([order]), theta, phi, rho, R / a),
                grazing_toroidal_field(np.array([order]), theta, phi, rho, R / a),
            ),
            axis=-1,
        ).reshape(3, 2, grid.size, -1)
        gram += (
            r**2
            * dr
            / (2 * MU0)
            * np.einsum("cqpi,cqpj,p->ij", field, field, grid.area_weights, optimize=True)
        )
        selected, value, derivative, angular, phase = _junction_neumann_coefficients(
            basis, np.array([order]), np.array([r / a]), R / a, source_order
        )
        # The paired sheet contains only one latitude parity. Preserve
        # its absent harmonics as exact zeros, not shifted row indices.
        locations = np.searchsorted(rows, selected)
        paired_r, paired_t = np.zeros((len(rows), 1)), np.zeros((len(rows), 1))
        paired_r[locations] = -derivative[0, :, None] * phase
        paired_t[locations] = (angular[0] - a / r * value[0])[:, None] * phase
        br, bt = poloidal(np.array([r]))
        gr, gt = grazing_poloidal_coefficients(
            basis,
            np.array([order]),
            np.array([r]),
            inner_radius=a,
            outer_radius=R,
            quadrature_order=source_order,
        )
        br = np.concatenate((br[0], paired_r, gr[0, rows]), axis=-1)
        bt = np.concatenate((bt[0], paired_t, gt[0, rows]), axis=-1)
        weight = r**2 * dr / MU0 * norms
        gram += br.T @ (weight[:, None] * br)
        gram += bt.T @ ((weight * n * (n + 1))[:, None] * bt)
    return gram


def lifted_potential_gram(degrees, lower, upper, lift, free_regional, *, a, R):
    """Physical potential energy, including every lift cross term.

    Coefficients use real Schmidt harmonics. Replace only the free-space
    regional self-energy by its direct integral; retain its coupling
    to both lifts, the finite-gap image and independent upper field.
    The same bilinear form measures energy and its time derivative.
    """
    n = np.asarray(degrees)
    norms = 4 * np.pi / (2 * n + 1) / MU0
    u, v = lower + lift[0], upper + lift[1]
    uu = a**3 * n / (2 * n + 1) * (n + 1 + n * (a / R) ** (2 * n + 1)) * norms
    uv = -(a**3) * n * (a / R) ** (n - 1) * norms
    vv = R**3 * n * norms
    free_weight = a**3 * n * (n + 1) / (2 * n + 1) * norms
    return (
        u.T @ (uu[:, None] * u)
        + v.T @ (vv[:, None] * v)
        + u.T @ (uv[:, None] * v)
        + v.T @ (uv[:, None] * u)
        + free_regional
        - lower.T @ (free_weight[:, None] * lower)
    )


def energy_work_budget(report, frozen_scales):
    """Combine six controls on one completed field reconstruction.

    Keep both totals and their difference, and estimate errors in each
    physical power term before adding them. This does not qualify the
    Green table, projection, source integrals or direct-field tail.
    The supplied scales belong to a frozen pilot, not this history.
    """
    if not report["completed"] or report["states"] != ["reference", "response"]:
        raise ValueError("Use a completed energy/work report with both total states.")
    scale = np.asarray(frozen_scales, dtype=float)
    if scale.shape != (2,) or not np.all(np.isfinite(scale) & (scale > 0)):
        raise ValueError("Supply positive finite frozen scales for both total states.")
    scale = np.r_[scale, scale.max()]

    def totals(values):
        values = np.asarray(values)
        if values.shape[-2:] != (len(report["samples"]), 2) or not np.isfinite(values).all():
            raise ValueError("Keep finite power terms for every sample and both totals.")
        return np.concatenate((values, values[..., 1:] - values[..., :1]), axis=-1)

    potential, current = report["potential"], report["current"]
    degree = max(r["lift_degree"] for r in potential)
    quadrature = max(r["quadrature_order"] for r in potential)
    field, angular, radial = (
        max(r[key] for r in current) for key in ("field_degree", "angular_order", "radial_order")
    )
    paths = {
        "boundary_quadrature": (report["boundary"], "order", "power_W"),
        "regional_energy_quadrature": (
            [r for r in potential if r["lift_degree"] == degree],
            "quadrature_order",
            "rate_W",
        ),
        "lift_energy_degree": (
            [r for r in potential if r["quadrature_order"] == quadrature],
            "lift_degree",
            "rate_W",
        ),
        "current_angular_quadrature": (
            [r for r in current if r["field_degree"] == field and r["radial_order"] == radial],
            "angular_order",
            "rate_W",
        ),
        "current_radial_quadrature": (
            [r for r in current if r["field_degree"] == field and r["angular_order"] == angular],
            "radial_order",
            "rate_W",
        ),
        "current_field_degree": (
            [r for r in current if r["angular_order"] == angular and r["radial_order"] == radial],
            "field_degree",
            "rate_W",
        ),
    }
    controls, anchors = [], {}
    for name, (rows, key, term) in paths.items():
        rows = sorted(rows, key=lambda r: r[key])
        levels = [r[key] for r in rows]
        if len(rows) != 3 or not np.all(np.diff(levels) > 0):
            raise ValueError(f"{name} requires three distinct increasing levels.")
        values = np.array([totals(r[term]) for r in rows])
        increments = np.diff(values, axis=0)
        error = abs(increments).max(axis=0)
        if term == "power_W":
            error = error.sum(axis=0)
        anchors[name] = values[-1]
        controls.append(
            dict(
                control=name,
                levels=levels,
                signed_increments_W=increments.tolist(),
                uncertainty_W=error.tolist(),
            )
        )
    for names in (
        ("regional_energy_quadrature", "lift_energy_degree"),
        ("current_angular_quadrature", "current_radial_quadrature", "current_field_degree"),
    ):
        for name in names[1:]:
            np.testing.assert_array_equal(anchors[names[0]], anchors[name])
    rate = anchors["regional_energy_quadrature"] + anchors["current_field_degree"]
    powers = anchors["boundary_quadrature"]
    residual = rate + powers.sum(axis=0)
    np.testing.assert_array_equal(residual[:, :2], report["balance"]["residual_W"])
    uncertainty = np.sum([c["uncertainty_W"] for c in controls], axis=0)
    passed = (abs(residual) + uncertainty <= 0.001 * scale) & (uncertainty <= 0.0001 * scale)
    return dict(
        controls=controls,
        frozen_scales_W=scale.tolist(),
        magnetic_rate_W=rate.tolist(),
        boundary_power_W=powers.tolist(),
        residual_W=residual.tolist(),
        uncertainty_W=uncertainty.tolist(),
        passed_for_listed_controls=passed.tolist(),
        all_checks_pass_for_listed_controls=bool(passed.all()),
        maximum_residual_plus_uncertainty_fraction=float(
            ((abs(residual) + uncertainty) / scale).max()
        ),
        maximum_uncertainty_fraction=float((uncertainty / scale).max()),
        qualification="Six controls on the finite field only; not the Green/source/projection errors or the independent direct-source energy gate.",
    )


def main():
    """Measure both total histories without re-solving them."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path)
    parser.add_argument("--upper-extension", type=Path, required=True)
    parser.add_argument("--projection-order", type=int, default=4096)
    parser.add_argument("--potential-only", action="store_true")
    parser.add_argument("--potential-orders", type=int, nargs="+", default=[512, 1024, 2048])
    parser.add_argument("--lift-degrees", type=int, nargs="+", default=[2048, 4096, 5120])
    parser.add_argument("--boundary-orders", type=int, nargs="+", default=[512, 1024, 2048])
    parser.add_argument("--current-panels", type=int, default=32)
    parser.add_argument("--current-angular-orders", type=int, nargs="+", default=[128, 192, 256])
    parser.add_argument("--current-radial-orders", type=int, nargs="+", default=[4, 8, 12])
    parser.add_argument("--current-field-degrees", type=int, nargs="+", default=[512])
    parser.add_argument(
        "--current-table",
        type=Path,
        default=Path("simulation/validation-gap-2026-10-07/current32-sector6-field512-P512.npz"),
    )
    parser.add_argument("--interpolation-degree", type=int, choices=(3, 5), default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    for levels in (
        args.potential_orders,
        args.lift_degrees,
        args.boundary_orders,
        args.current_angular_orders,
        args.current_radial_orders,
        args.current_field_degrees,
    ):
        if min(levels) < 1 or np.any(np.diff(levels) <= 0):
            parser.error("Use positive, increasing quadrature orders and cutoffs.")
    if max(args.lift_degrees) != 5120 or min(args.projection_order, args.current_panels) < 1:
        parser.error("Use the lift-degree-5120 candidate and positive quadrature controls.")
    if not 6 <= min(args.current_field_degrees) <= max(args.current_field_degrees) == 512:
        parser.error("Current-field degrees must resolve m=6 and end at the saved degree 512.")
    started = perf_counter()
    data, samples, _, _, sources = lifted_history_samples(
        args.history, 5120, both_rate_limits=True
    )
    x, xd, extra = upper_history_extension(args.upper_extension, args.history, samples, degree=192)
    if not np.array_equal(extra["extra_degree"], [-1, -1]):
        raise ValueError("This audit requires the quadratic-enriched candidate.")
    sources.append(args.upper_extension)
    meta = json.loads(str(data["metadata_json"]))["source_metadata"]
    settings, native = meta["settings"], meta["native"]
    if settings["conductance_contrast"][1] != 0:
        raise ValueError("Exact two-phase power quadrature requires axisymmetric loads.")
    a, R, M = (native[k] for k in ("inner_radius_m", "outer_radius_m", "dipole_moment_T_m3"))
    m, count = 6, len(samples) * 2
    x, xd = (v.reshape(len(v), count) for v in (x, xd))
    X = np.concatenate((x, xd), axis=1)
    Xe = np.concatenate(
        [extra[name].reshape(2, count) for name in ("extra_state", "extra_rate")], axis=1
    )
    currents = DipoleCurrentBasis(32, m, inner_radius=a, outer_radius=R, dipole_moment=M)
    U, V = data["Pu"].shape[1], data["Pv"].shape[1]
    uids, jids = data["inner_indices"], data["current_indices"]
    J = len(jids)
    all_labels = regional_state_orders(
        currents, 128, 64, SHBasis(192, m), currents.orders, equatorial=True, signed=True
    )
    labels = all_labels[data["selected"]]
    cu, su = (np.flatnonzero(labels[:U] == phase) for phase in (m, -m))
    cj, sj = (np.flatnonzero(labels[U : U + J] == phase) for phase in (m, -m))
    nv = SHBasis(192, m).coefficient_count + 2 * len(currents.orders)
    vids = data["selected"][-V:] - (len(all_labels) - nv)
    _, gradient, _, _, _ = regional_potential_traces(
        SHBasis(m, m),
        128,
        cap_degree=64,
        inner_radius=a,
        outer_radius=R,
        energy_degree=m,
        quadrature_order=8,
        cap_coordinates=settings["cap_coordinates"],
        closed_coordinates=settings["closed_coordinates"],
    )
    basis = SHBasis(5120, m)
    signed = np.r_[basis.cosine_order.ravel(), -basis.sine_order.ravel()]
    rows = np.flatnonzero(abs(signed) == m)
    n = np.asarray(basis.n)[rows]
    Pu = np.zeros((len(rows), U))
    latitude = np.zeros((len(rows) // 2, len(cu)))
    grid = dipole_boundary_grid(currents, args.projection_order, 1, closed_coordinate="sine")
    legendre_orders = np.asarray(basis.index_pairs)[:, 1]
    for first in range(0, grid.size, 128):
        part = slice(first, first + 128)
        points = SphericalGrid(theta=grid.theta[part], phi=0)
        theta = np.deg2rad(points.theta)
        legendre = np.asarray(basis.legendre(theta))[:, legendre_orders == m]
        # Recover the scalar latitude profile from its sine-phase
        # azimuthal gradient, then project with the SH area norm.
        scalar = gradient(points)[1][:, uids[su]] * np.sin(theta)[:, None] / m
        latitude += legendre.T @ (
            np.asarray(grid.area_weights[part])[:, None] / (2 * np.pi) * scalar
        )
    latitude *= ((2 * np.arange(m, 5121) + 1) / 4)[:, None]
    Pu[: len(latitude), cu], Pu[len(latitude) :, su] = latitude, latitude
    lower = Pu @ X[:U]
    projected, upper_gradient, _ = equatorial_potential_traces(
        basis, 192, outer_radius=R, energy_degree=5120, columns=vids
    )
    cusp, cusp_gradient = equatorial_quadratic_traces(basis, 192, m)
    upper = np.asarray(projected)[rows] @ X[-V:] + np.asarray(cusp)[rows] @ Xe
    del projected, cusp
    boundary_table = Path(
        "simulation/validation-gap-2026-10-07/current32-sector6-boundary5120-G192.npz"
    )
    with np.load(boundary_table) as table:
        volume = table["tangential"]
        if not np.array_equal(table["current_indices"], jids[: volume.shape[-1]]):
            raise ValueError("The boundary table must retain the candidate's current ordering.")
        p = current_boundary_potential(
            currents,
            basis,
            volume,
            quadrature_order=int(table["source_order"]),
            grazing_orders=currents.orders,
        )
        k = volume.shape[-1]
        columns = np.r_[np.arange(k), k + jids[k:] - currents.coefficient_count]
        lift = p[:, rows][..., columns] @ X[U : U + J]
    del volume, p
    report = dict(
        completed=False,
        full_model_accepted=False,
        scope=__doc__,
        evaluated_integrals=(
            ["potential"] if args.potential_only else ["potential", "current", "boundary"]
        ),
        samples=samples,
        states=["reference", "response"],
        axes=["sample", "total_state"],
        settings={
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        representation=dict(
            current_degree=32,
            lower_closed_degree=128,
            lower_cap_degree=64,
            upper_degree=192,
            extra_upper_coordinates="two independent quadratic cusps",
            current_field="SH poloidal field from the named solenoidal Hermite table; analytic toroidal field",
            longitude="Both real m=6 phases; exact two-phase quadratic integrals for axisymmetric loads",
        ),
        sources=[],
        boundary=[],
        potential=[],
        current=[],
    )
    paths = [
        *sources,
        boundary_table,
        Path(__file__),
        Path("scripts/tools/check_mage_work.py"),
        Path("scripts/tools/check_regional_traces.py"),
        Path("scripts/tools/check_grazing_current.py"),
    ]
    for path in paths:
        with path.open("rb") as stream:
            report["sources"].append(
                dict(
                    path=str(path.resolve()),
                    sha256=hashlib.file_digest(stream, "sha256").hexdigest(),
                )
            )

    def save():
        args.output.write_text(json.dumps(report, indent=2) + "\n")

    def energy_terms(gram):
        return dict(
            energy_J=(np.diag(gram)[:count] / 2).reshape(-1, 2).tolist(),
            rate_W=np.diag(gram[:count, count:]).reshape(-1, 2).tolist(),
        )

    input_basis = SHBasis(meta["input_degree"], meta["input_order"])
    voltage, magnetic = (
        data["input/voltage_coefficients"].copy(),
        data["input/tangential_magnetic_coefficients/linear"].copy(),
    )
    voltage[input_basis.m != m], magnetic[:, input_basis.m != m] = 0, 0
    reference = dict(basis=input_basis, voltage=voltage, magnetic={"linear": magnetic})
    intervals = np.repeat([sample["input_interval_index"] for sample in samples], 2)
    conductances = np.array(
        [meta["sheet_conductance_S"][name] for name in ("reference", "response")]
    )
    etaP, etaH = np.tile(
        (conductances / (conductances**2).sum(axis=1)[:, None]).T, (1, len(samples))
    )
    for order in [] if args.potential_only else args.boundary_orders:
        grid = dipole_boundary_grid(currents, order, 1, closed_coordinate="sine")
        powers = np.zeros((4, count))
        for first in range(0, grid.size, 64):
            part = slice(first, first + 64)
            points = SphericalGrid(
                theta=np.tile(grid.theta[part], 2),
                phi=np.repeat([0, 90 / m], len(grid.theta[part])),
            )
            theta, phi = np.deg2rad(points.theta), np.deg2rad(points.phi)
            direction = np.stack((2 * np.cos(theta), np.sin(theta), np.zeros_like(theta)))
            magnitude = abs(M) / R**3 * np.linalg.norm(direction, axis=0)
            h = np.sign(M) * direction / np.linalg.norm(direction, axis=0)
            fields = []
            for r in (a, R):
                rho = np.full(points.size, r / a)
                T = (
                    np.concatenate(
                        (
                            currents.toroidal_field_operator(
                                points, r, quadrature_order=256
                            ).to_array(),
                            _junction_toroidal_field(currents.orders, theta, phi, rho, R / a),
                            grazing_toroidal_field(currents.orders, theta, phi, rho, R / a),
                        ),
                        axis=-1,
                    )[..., jids]
                    @ x[U : U + J]
                )
                grad = (
                    gradient(points)[..., uids] @ x[:U]
                    if r == a
                    else upper_gradient(points) @ x[-V:] + cusp_gradient(points) @ Xe[:, :count]
                )
                fields.append(T[1:] - grad)
            bi, bm = fields
            K = np.stack((np.zeros_like(bi[0]), -bi[1], bi[0])) / MU0
            profile = np.ones((points.size, count))
            profile[:, 1::2] = (1 + settings["conductance_contrast"][0] * np.cos(theta))[:, None]
            pedersen, hall = sheet_power(K, h, etaP / profile, etaH / profile)
            speed = magnitude / np.sqrt(MU0 * native["load_mass_density_kg_m3"])
            if native["boris_speed_m_s"] is not None:
                speed /= np.sqrt(1 + (speed / native["boris_speed_m_s"]) ** 2)
            Z = MU0 * speed * np.stack((abs(h[0]), np.ones_like(theta)))
            G = np.stack((bm[1], -bm[0])) / MU0
            Eref, Bref = reference_fields(reference, points, R, "linear")
            drive = Eref[1:] - Z[..., None] * np.stack((Bref[2], -Bref[1])) / MU0
            load = np.sum(G * Z[..., None] * G, axis=0)
            forcing = np.sum(G * drive[..., intervals], axis=0)
            powers += np.einsum(
                "cph,p->ch",
                np.stack((a * a * pedersen, a * a * hall, R * R * load, R * R * forcing)),
                np.tile(grid.area_weights[part], 2) / 2,
            )
        report["boundary"].append(
            dict(
                order=order,
                terms=["Pedersen", "Hall", "upper load", "upper drive"],
                power_W=powers.reshape(4, -1, 2).tolist(),
            )
        )
        print("Boundary power", order, perf_counter() - started, flush=True)
        save()

    def paired_gradient(points):
        G = np.asarray(gradient(points))[..., uids[cu]]
        return np.concatenate((G @ X[cu], G @ X[su]), axis=-1)

    phase_columns = [np.array([], int)] * m + [np.arange(2 * X.shape[1])]
    for order in args.potential_orders:
        free = (
            _surface_curl_energy(
                paired_gradient,
                phase_columns,
                inner_radius=a,
                outer_radius=R,
                quadrature_order=order,
                closed_coordinates=settings["closed_coordinates"],
            )[m]
            * a**3
            / MU0
        )
        free = free[: 2 * count, : 2 * count] + free[2 * count :, 2 * count :]
        for degree in args.lift_degrees if order == args.potential_orders[-1] else [5120]:
            keep = n <= degree
            gram = lifted_potential_gram(
                n[keep], lower[keep], upper[keep], lift[:, keep], free, a=a, R=R
            )
            report["potential"].append(
                dict(quadrature_order=order, lift_degree=degree, **energy_terms(gram))
            )
            print("Potential energy", order, degree, perf_counter() - started, flush=True)
            save()

    if args.potential_only:
        report["completed"] = True
        report["elapsed_seconds"] = perf_counter() - started
        save()
        return

    field_table = args.current_table
    with np.load(field_table) as table:
        field_basis = SHBasis(int(table["degree"]), m)
        signed = np.r_[field_basis.cosine_order.ravel(), -field_basis.sine_order.ravel()]
        keep = np.flatnonzero(signed == -m)
        nodes = table["radii"]
        columns = table["current_indices"]
        selected = np.flatnonzero(np.isin(columns, jids[cj[:-2]]))
        if not np.array_equal(columns[selected], jids[cj[:-2]]):
            raise ValueError("Keep the canonical positive current-phase ordering.")
        if "harmonic_indices" in table:
            np.testing.assert_array_equal(table["harmonic_indices"], keep)
            br, bt = (table[name][:, :, selected] for name in ("radial", "tangential"))
        else:
            br, bt = (table[name][:, keep][:, :, selected] for name in ("radial", "tangential"))
        source_order = int(table["source_order"])
    ell = np.asarray(field_basis.n)[keep]
    poloidal = poloidal_field_interpolator(
        BasisSubset(field_basis, keep), nodes, br, bt, degree=args.interpolation_degree
    )
    del br, bt
    with field_table.open("rb") as stream:
        report["sources"].append(
            dict(
                path=str(field_table.resolve()),
                sha256=hashlib.file_digest(stream, "sha256").hexdigest(),
            )
        )

    edges = a + (R - a) * (1 - np.cos(np.pi * np.linspace(0, 1, args.current_panels + 1))) / 2
    rules = [(q, args.current_radial_orders[-1]) for q in args.current_angular_orders]
    rules += [(args.current_angular_orders[-1], q) for q in args.current_radial_orders[:-1]]
    rules = [(512, angular, radial) for angular, radial in rules]
    rules += [
        (degree, args.current_angular_orders[-1], args.current_radial_orders[-1])
        for degree in args.current_field_degrees[:-1]
    ]
    for degree, angular, radial in rules:
        selected_basis = SHBasis(degree, m)

        def selected_poloidal(r, keep=ell <= degree):
            return tuple(value[:, keep] for value in poloidal(r))

        H = current_phase_energy(
            currents,
            selected_basis,
            selected_poloidal,
            edges,
            order=m,
            source_order=source_order,
            angular_order=angular,
            radial_order=radial,
        )
        gram = sum(X[U + ids].T @ H @ X[U + ids] for ids in (cj, sj))
        report["current"].append(
            dict(
                field_degree=degree,
                angular_order=angular,
                radial_order=radial,
                panels=args.current_panels,
                **energy_terms(gram),
            )
        )
        print("Current energy", degree, angular, radial, perf_counter() - started, flush=True)
        save()
    potential = report["potential"][-1]
    current = next(
        row
        for row in report["current"]
        if row["field_degree"] == 512
        and row["angular_order"] == args.current_angular_orders[-1]
        and row["radial_order"] == args.current_radial_orders[-1]
    )
    rate = np.asarray(potential["rate_W"]) + current["rate_W"]
    power = np.asarray(report["boundary"][-1]["power_W"])
    report["balance"] = dict(
        magnetic_rate_W=rate.tolist(),
        residual_W=(rate + power.sum(axis=0)).tolist(),
        energy_J=(np.asarray(potential["energy_J"]) + current["energy_J"]).tolist(),
        qualification="No automatic gate pass: quadrature, field tails and frozen-scale uncertainty must be assessed separately.",
    )
    report["completed"] = True
    report["elapsed_seconds"] = perf_counter() - started
    save()


if __name__ == "__main__":
    main()
