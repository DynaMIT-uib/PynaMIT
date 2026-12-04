"""Check magnetic energy and boundary work on complete native histories.

Read experimental regional checkpoints. Integrate actual magnetic fields
and boundary powers, never the saved H or work matrices. Retain both
total solutions and both rates at input knots. The magnetic energy
includes the regular field below the sheet, the gap potential field,
volume currents, and both sheet families. The boundary is memoryless;
there is no exterior storage or synchronization energy release.

Quadrature convergence of a fixed finite reconstruction is not its
harmonic-tail convergence, nor a substitute for independent Faraday.
This CPU diagnostic changes no states, initial conditions or input.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis, SphericalGrid
from kompe.constants import MU0
from kompe.math import backend_context
from scripts.tools.check_current_boundary import prepare_current_boundary_field
from scripts.tools.check_gap_reconstruction import (
    continuous_current_energy,
    current_field_energy,
    poloidal_field_interpolator,
    potential_trace_operators,
    prepare_current_layer_field,
)
from scripts.tools.check_mage_footprints import history_samples
from scripts.tools.check_mage_impedance import reference_fields
from scripts.tools.check_regional_traces import (
    equatorial_potential_traces,
    regional_potential_traces,
    regional_sheet_energy,
)

from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis
from pynamit.simulation.electrodynamics.field_line_induction import dipole_boundary_grid


def sheet_power(K, direction, etaP, etaH):
    """Return separate Pedersen/Hall power densities in W/m².

    K has (3,point,history) axes in A/m. direction has (3,point)
    axes; resistances broadcast over (point,history). Use the full
    perpendicular law, not an inverse involving 1/Br.
    """
    parallel = np.einsum("cp,cph->ph", direction, K)
    perpendicular = K - direction[..., None] * parallel[None]
    return (
        etaP * np.sum(K * perpendicular, axis=0),
        etaH * np.sum(K * np.cross(K, direction[..., None], axis=0), axis=0),
    )


def potential_gram(basis, u, v, free_inner, outer_tail, *, a, R):
    """Complete physical potential Gram from independent tail integrals.

    u,v have (Nsh,Nfields) axes in T. free_inner replaces the finite
    inner free-space sum, not its image or cross-boundary terms.
    Potential/current cross energy is zero by solenoidality and the
    current field's zero normal traces. No state metric is read.
    """
    values = np.stack((u, v))
    energy = potential_trace_operators(basis, inner_radius=a, outer_radius=R)[1]
    gram = values.reshape(-1, u.shape[1]).T @ energy(values).reshape(-1, u.shape[1])
    n = basis.n
    norms = np.asarray(
        4 * np.pi * basis.scalar_smoothness_operator().diagonal() ** 2 / (n * (n + 1))
    )
    free_weight = a**3 / MU0 * norms * n * (n + 1) / (2 * n + 1)
    return gram - u.T @ (free_weight[:, None] * u) + free_inner + outer_tail


def main():
    """Integrate a fixed history at independent quadratures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--potential-orders", type=int, nargs="+", required=True)
    parser.add_argument(
        "--current-refinements",
        type=float,
        nargs="+",
        required=True,
        help="Factors for the saved current-energy panels/angular/radial orders; rounded orders are recorded explicitly.",
    )
    parser.add_argument("--boundary-orders", type=int, nargs="+", required=True)
    parser.add_argument("--outer-energy-degree", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for levels in (args.potential_orders, args.current_refinements, args.boundary_orders):
        if not np.isfinite(levels).all() or levels[0] < 1 or np.any(np.diff(levels) <= 0):
            parser.error(
                "Quadrature orders and refinement factors must be positive and strictly increasing."
            )
    started = perf_counter()
    with np.load(args.checkpoint) as saved:
        meta = json.loads(str(saved["assembly_metadata_json"]))
        s, native = meta["settings"], meta["native"]
        current_rules = np.array(
            [
                [
                    round(s[name] * factor)
                    for name in ("energy_panels", "energy_angular", "energy_radial")
                ]
                for factor in args.current_refinements
            ]
        )
        if np.any(np.all(np.diff(current_rules, axis=0) == 0, axis=1)):
            parser.error("Current refinement factors must give distinct rounded quadrature rules.")
        if (
            s["trace_space"] != "regional"
            or s["outer_trace_space"] != "equatorial"
            or any(
                name in saved for name in ("state_embedding", "current_embedding", "inner_log/P")
            )
        ):
            raise NotImplementedError("Use untransformed regional/equatorial coordinates.")
        if meta["model_assumptions"]["neutral_wind"] != "Zero in the reference and response":
            raise NotImplementedError("This audit currently checks the zero-wind cases.")
        key = str(s["inner_degree"]) + "/"
        samples, states, rates = history_samples(saved, key)
        count = states.shape[1] * 2
        X = np.concatenate(
            (states.reshape(states.shape[0], -1), rates.reshape(rates.shape[0], -1)), axis=1
        )
        Pu, Pv = saved[key + "Pu"], saved[key + "Pv"]
        nu, nv = Pu.shape[1], Pv.shape[1]
        u, v = Pu @ X[:nu], Pv @ X[-nv:]
        closed_embedding = saved["closed_embedding"] if "closed_embedding" in saved else None
        input_basis = SHBasis(meta["input_degree"], meta["input_order"])
        reference = dict(
            basis=input_basis,
            voltage=saved["input/voltage_coefficients"],
            magnetic={"linear": saved["input/tangential_magnetic_coefficients/linear"]},
        )
    a, R, M = (native[k] for k in ("inner_radius_m", "outer_radius_m", "dipole_moment_T_m3"))
    m = meta["longitude_order"]
    longitude_count = max(
        meta["longitude_quadrature_points"], 2 * m + 1, m + meta["input_order"] + 1
    )
    basis = SHBasis(s["continuation"], m)
    small = SHBasis(max(1, m), m)
    _, grad_u, _, _, _ = regional_potential_traces(
        small,
        s["inner_degree"],
        cap_degree=s["cap_degree"],
        cap_coordinates=s.get("cap_coordinates", "integrated"),
        closed_coordinates=s.get("closed_coordinates", "integrated"),
        inner_radius=a,
        outer_radius=R,
        energy_degree=small.max_degree,
        quadrature_order=8,
        closed_embedding=closed_embedding,
    )
    _, grad_v, upper_tail = equatorial_potential_traces(
        basis, s["outer_degree"], outer_radius=R, energy_degree=args.outer_energy_degree
    )
    upper_tail = X[-nv:].T @ upper_tail @ X[-nv:]
    currents = DipoleCurrentBasis(
        meta["current_degree"], m, inner_radius=a, outer_radius=R, dipole_moment=M
    )
    g = s["grazing_order"]
    grazing = np.r_[np.arange(g + 1), -np.arange(1, g + 1)]
    reconstruction = meta.get("current_reconstruction", {"method": "harmonic"})
    boundary_method = meta.get("current_boundary_field", reconstruction["method"])
    if boundary_method not in ("harmonic", "layers"):
        raise ValueError("Unknown saved current boundary field.")
    layer_field = None
    if reconstruction["method"] == "layers":
        layer_field = prepare_current_layer_field(
            currents,
            grazing_orders=grazing,
            **{key: value for key, value in reconstruction.items() if key != "method"},
        )
    elif reconstruction["method"] == "harmonic":
        field_basis = SHBasis(meta["current_field_degree"], m)
        with np.load(meta["table"]) as table:
            poloidal = poloidal_field_interpolator(
                field_basis, table["radii"], table["radial"], table["tangential"]
            )
    else:
        raise ValueError("Unknown saved current reconstruction.")
    inner_table_path = (
        meta["inner_boundary_refinement"]["table"]
        if "inner_boundary_refinement" in meta
        else s["boundary_table"]
    )
    boundary_fields = {}
    for path in dict.fromkeys((inner_table_path, s["boundary_table"])):
        if boundary_method == "layers":
            boundary_fields[path] = layer_field
            continue
        with np.load(path) as table:
            boundary_fields[path] = prepare_current_boundary_field(
                currents,
                SHBasis(int(table["degree"]), m),
                table["tangential"],
                quadrature_order=meta["boundary_source_order"],
                grazing_orders=grazing,
                singularities=True,
            )
    report = dict(
        completed=False,
        meaning=__doc__,
        checkpoint=str(args.checkpoint.resolve()),
        source_metadata=meta,
        samples=samples,
        states=["reference", "response"],
        axes=["sample", "state"],
        longitude_quadrature_points=longitude_count,
        settings={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        potential=[],
        current=[],
        boundary=[],
    )
    for order in args.potential_orders:
        free = regional_sheet_energy(
            grad_u,
            s["inner_degree"],
            m,
            coefficients=X[:nu],
            cap_degree=s["cap_degree"],
            inner_radius=a,
            outer_radius=R,
            quadrature_order=order,
            closed_count=None if closed_embedding is None else closed_embedding.shape[1],
            closed_coordinates=s.get("closed_coordinates", "integrated"),
        )
        gram = potential_gram(basis, u, v, free, upper_tail, a=a, R=R)
        report["potential"].append(
            dict(
                order=order,
                energy_J=(np.diag(gram)[:count] / 2).reshape(-1, 2).tolist(),
                rate_W=np.diag(gram[:count, count:]).reshape(-1, 2).tolist(),
            )
        )
        print("Potential energy", order, perf_counter() - started, flush=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    for factor, (panels, angular, radial) in zip(
        args.current_refinements, current_rules, strict=True
    ):
        panels, angular, radial = int(panels), int(angular), int(radial)
        edges = a + (R - a) * (1 - np.cos(np.pi * np.linspace(0, 1, panels + 1))) / 2
        if layer_field is None:
            gram = continuous_current_energy(
                currents,
                field_basis,
                poloidal,
                edges,
                source_order=meta["current_source_order"],
                angular_order=angular,
                radial_order=radial,
                grazing_orders=grazing,
                coefficients=X[nu:-nv],
            )
        else:
            gram = current_field_energy(
                layer_field,
                currents,
                edges,
                angular_order=angular,
                radial_order=radial,
                coefficients=X[nu:-nv],
            )
        report["current"].append(
            dict(
                factor=factor,
                panels=panels,
                angular_order=angular,
                radial_order=radial,
                energy_J=(np.diag(gram)[:count] / 2).reshape(-1, 2).tolist(),
                rate_W=np.diag(gram[:count, count:]).reshape(-1, 2).tolist(),
            )
        )
        print("Current energy", factor, perf_counter() - started, flush=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    states = states.reshape(states.shape[0], -1)
    conductances = np.array(
        [meta["sheet_conductance_S"][name] for name in ("reference", "response")]
    )
    etaP, etaH = (conductances / (conductances**2).sum(axis=1)[:, None]).T
    etaP, etaH = np.tile(etaP, len(samples)), np.tile(etaH, len(samples))
    intervals = np.repeat([sample["input_interval_index"] for sample in samples], 2)
    for order in args.boundary_orders:
        grid = dipole_boundary_grid(
            currents,
            order,
            longitude_count,
            closed_coordinate="sine" if s.get("closed_coordinates") == "sine-graded" else "cosine",
        )
        powers = np.zeros((4, count))
        for start in range(0, grid.size, 24 * longitude_count):
            part = slice(start, start + 24 * longitude_count)
            points = SphericalGrid(theta=grid.theta[part], phi=grid.phi[part])
            theta, phi = np.deg2rad(points.theta), np.deg2rad(points.phi)
            B0 = M / R**3 * np.stack((2 * np.cos(theta), np.sin(theta), np.zeros_like(theta)))
            magnitude = np.linalg.norm(B0, axis=0)
            h = B0 / magnitude
            bi = (
                boundary_fields[inner_table_path](points, a)(states[nu:-nv])[1:]
                - grad_u(points) @ states[:nu]
            )
            K = np.stack((np.zeros_like(bi[0]), -bi[1], bi[0])) / MU0
            profile = np.ones((points.size, count))
            profile[:, 1::2] = (
                1
                + s["conductance_contrast"][0] * np.cos(theta)
                + s["conductance_contrast"][1] * np.sin(theta) * np.cos(phi)
            )[:, None]
            pedersen, hall = sheet_power(K, h, etaP / profile, etaH / profile)
            speed = magnitude / np.sqrt(MU0 * native["load_mass_density_kg_m3"])
            if native["boris_speed_m_s"] is not None:
                speed /= np.sqrt(1 + (speed / native["boris_speed_m_s"]) ** 2)
            Z = MU0 * speed * np.stack((abs(h[0]), np.ones_like(theta)))
            bm = (
                boundary_fields[s["boundary_table"]](points, R)(states[nu:-nv])[1:]
                - grad_v(points) @ states[-nv:]
            )
            G = np.stack((bm[1], -bm[0])) / MU0
            Eref, Bref = reference_fields(reference, points, R, "linear")
            drive = Eref[1:] - Z[..., None] * np.stack((Bref[2], -Bref[1])) / MU0
            load = np.sum(G * Z[..., None] * G, axis=0)
            forcing = np.sum(G * drive[..., intervals], axis=0)
            powers += np.einsum(
                "cph,p->ch",
                np.stack((a * a * pedersen, a * a * hall, R * R * load, R * R * forcing)),
                grid.area_weights[part],
            )
        report["boundary"].append(
            dict(
                order=order,
                power_W=powers.reshape(4, -1, 2).tolist(),
                terms=["Pedersen", "Hall", "upper load", "upper drive"],
            )
        )
        print("Boundary work", order, perf_counter() - started, flush=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    energy = np.asarray(report["potential"][-1]["energy_J"]) + np.asarray(
        report["current"][-1]["energy_J"]
    )
    rate = np.asarray(report["potential"][-1]["rate_W"]) + np.asarray(
        report["current"][-1]["rate_W"]
    )
    powers = np.asarray(report["boundary"][-1]["power_W"])
    first_rate = np.asarray(report["potential"][0]["rate_W"]) + np.asarray(
        report["current"][0]["rate_W"]
    )
    first_power = np.asarray(report["boundary"][0]["power_W"])
    scales = np.maximum(abs(first_rate).max(axis=0), abs(first_power.sum(axis=0)).max(axis=0))
    residual = rate + powers.sum(axis=0)
    report["balance"] = dict(
        energy_J=energy.tolist(),
        magnetic_rate_W=rate.tolist(),
        residual_W=residual.tolist(),
        frozen_scales_W=scales.tolist(),
        scope="Independent power balance of the saved finite reconstruction, not its harmonic-tail or full Faraday validation.",
    )
    if min(len(report[name]) for name in ("potential", "current", "boundary")) >= 3:
        uncertainty = np.zeros_like(rate)
        for name in ("potential", "current", "boundary"):
            term = "power_W" if name == "boundary" else "rate_W"
            increment = abs(np.diff([row[term] for row in report[name][-3:]], axis=0)).max(axis=0)
            uncertainty += increment.sum(axis=0) if name == "boundary" else increment
        report["balance"].update(
            uncertainty_W=uncertainty.tolist(),
            passed=(
                (abs(residual) + uncertainty <= 0.001 * scales) & (uncertainty <= 0.0001 * scales)
            ).tolist(),
        )
    report["completed"] = True
    report["elapsed_seconds"] = perf_counter() - started
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with backend_context("numpy"):
        main()
