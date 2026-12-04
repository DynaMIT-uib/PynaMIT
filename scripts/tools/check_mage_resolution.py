"""Independent nested regional-space solves of the same native problem.

CPU convergence experiment on an experimental regional checkpoint, not
an ordinary Simulation result. Assemble energy and both boundary works,
retain both Fourier phases, and re-solve each nested
potential space. --degrees refines the closed region; --cap-degree
independently refines both caps. Preserve the native fit, current space,
upper potential, boundary load, and the declared initialization.
Compare common magnetic metrics and archive both totals and their rates.
--reuse-assembly reuses physical forms, not a previous solution.
An explicitly changed --energy-order rebuilds only the lower potential
energy, retaining the same boundary work, forcing and current energy.
Changing --work-order instead rebuilds boundary work while reusing the
unchanged magnetic energy. The two integration errors can be isolated.
For direct layers, changing --current-energy-* reassembles only the
current Gram and reuses the boundary work and forcing.
--current-energy-audit consumes the physical Gram and provenance saved
by check_current_energy.py, then re-solves both complete histories.
It preserves the current coordinates and both boundary traces.
No fitted residual, smoothing or eigenmode removal.
--response-conductance PEDERSEN HALL is an explicit load control
in siemens. It rebuilds work, preserving the reference load, magnetic
energy and incoming forcing. The unchanged latitude contrast multiplies
both response conductances.

--current-field layers reassembles current energy from direct Neumann
flux layers. By default new assemblies evaluate the SAME Neumann
field's boundary traces with the harmonic/analytic-tail formula: the
volume double-layer quadrature is ill-conditioned near junctions on
the spheres. --current-boundary layers makes an experimental direct
boundary comparison, not a release-qualified choice for all traces.
All cross terms are retained.
Layer and current-energy quadrature controls are saved and inherited
by subsequent solves and electric/work audits. This is a re-solve,
not an evaluation-only relabelling of the old current field.

With --endpoint-base-degree, assemble the compact endpoint trial
directly: --degrees is then its independently refined polynomial
projection cutoff, not the number of evolved closed coordinates.
--startup-offsets saves an exact held-input startup checkpoint/replay,
without constructing a full-history dense evolution operator.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis, SphericalGrid
from kompe.constants import MU0
from kompe.math import as_linear_map, backend_context
from scipy.linalg import cholesky, eigvalsh, solve, solve_triangular
from scripts.tools.check_current_boundary import prepare_current_boundary_field
from scripts.tools.check_gap_reconstruction import (
    current_field_energy,
    prepare_current_layer_field,
)
from scripts.tools.check_mage_impedance import reference_fields
from scripts.tools.check_mage_startup import held_startup
from scripts.tools.check_regional_traces import (
    closed_endpoint_embedding,
    equatorial_potential_traces,
    regional_potential_traces,
    regional_sheet_energy,
)

from pynamit.simulation.electrodynamics.alfven import alfven_impedance_operator
from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis
from pynamit.simulation.electrodynamics.field_line_induction import dipole_boundary_grid
from pynamit.simulation.electrodynamics.ionospheric_closure import (
    conductance_to_resistance,
    perpendicular_resistance_tensor,
)
from pynamit.workflows.mage.gap import evolve_gap_history


def main():
    """Refine potentials with inputs and current spaces held fixed."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("--degrees", type=int, nargs="+", default=[192, 288, 384])
    p.add_argument("--energy-order", type=int, default=2048)
    p.add_argument("--work-order", type=int, default=3200)
    p.add_argument("--upper-work-order", type=int)
    p.add_argument("--current-field", choices=("harmonic", "layers"))
    p.add_argument("--current-boundary", choices=("harmonic", "layers"))
    p.add_argument("--flux-order", type=int)
    p.add_argument("--sheet-order", type=int)
    p.add_argument("--image-order", type=int)
    p.add_argument("--image-degree", type=int)
    p.add_argument("--current-energy-panels", type=int)
    p.add_argument("--current-energy-angular", type=int)
    p.add_argument("--current-energy-radial", type=int)
    p.add_argument("--current-energy-audit", type=Path)
    p.add_argument("--prefix", type=Path, required=True)
    p.add_argument("--reuse-assembly", type=Path)
    p.add_argument("--inner-table", type=Path)
    p.add_argument("--cap-degree", type=int)
    p.add_argument("--closed-coordinates", choices=("integrated", "sine-graded"))
    p.add_argument("--endpoint-base-degree", type=int)
    p.add_argument("--profile-pairs", type=int, choices=(2, 5), default=5)
    p.add_argument("--startup-offsets", type=float, nargs="+")
    p.add_argument(
        "--initialization",
        choices=("own-equilibrium", "reference-equilibrium"),
        help="Inherit the parent by default. Own-equilibrium starts each load in its own steady state; reference-equilibrium deliberately switches the response load at t0.",
    )
    p.add_argument("--response-conductance", type=float, nargs=2, metavar=("PEDERSEN", "HALL"))
    args = p.parse_args()
    if min(args.degrees) < 0 or min(args.energy_order, args.work_order) < 1:
        p.error("Use nonnegative degrees and positive quadrature orders.")
    started = perf_counter()
    old = np.load(args.parent)
    if "closed_embedding" in old:
        raise NotImplementedError("Use a full regional parent for this refinement experiment.")
    meta = json.loads(str(old["assembly_metadata_json"]))
    boundary_source_order = meta.get("boundary_source_order", meta["current_source_order"])
    # Checkpoints written before this choice existed used the same
    # reference equilibrium for both loads. Preserve that experiment.
    if args.initialization is None:
        args.initialization = meta.get("initialization", "reference-equilibrium")
    if args.initialization not in ("own-equilibrium", "reference-equilibrium"):
        raise ValueError("Unknown checkpoint initialization.")
    meta["initialization"] = args.initialization
    if "meaning" in meta["sheet_conductance_S"]:
        meta["sheet_conductance_S"]["meaning"] = (
            "Two fixed loads, each initialized at its own equilibrium; no initial load switch"
            if args.initialization == "own-equilibrium"
            else "Instantaneous load change for a numerical step-response audit, not a slow-forcing assumption"
        )
    if args.response_conductance is not None:
        if not np.isfinite(args.response_conductance).all() or args.response_conductance[0] <= 0:
            p.error("Use finite response conductances with positive Pedersen conductance.")
        meta["sheet_conductance_S"]["response"] = args.response_conductance
    s, native = meta["settings"], meta["native"]
    previous_field = meta.get("current_reconstruction", {"method": "harmonic"})
    if previous_field["method"] not in ("harmonic", "layers"):
        raise ValueError("Unknown saved current reconstruction.")
    if args.current_field is None:
        args.current_field = previous_field["method"]
    if args.current_boundary is None:
        args.current_boundary = meta.get("current_boundary_field", previous_field["method"])
    if args.current_boundary not in ("harmonic", "layers"):
        raise ValueError("Unknown saved current boundary field.")
    if args.current_field == "harmonic" and args.current_boundary != "harmonic":
        p.error("Use harmonic boundary traces with the harmonic volume field.")
    if args.current_energy_audit is not None and args.current_field != "harmonic":
        p.error("The current-energy audit uses a harmonic Green field, not direct layers.")
    meta["current_boundary_field"] = args.current_boundary
    layer_settings = None
    if args.current_field == "layers":
        layer_settings = {}
        for name, option, default in (
            ("flux_order", "flux_order", 32),
            ("surface_order", "sheet_order", 160),
            ("image_order", "image_order", 64),
            ("image_degree", "image_degree", 192),
        ):
            value = getattr(args, option)
            layer_settings[name] = previous_field.get(name, default) if value is None else value
        layer_settings["reflections"] = 12
        meta["current_reconstruction"] = dict(method="layers", **layer_settings)
        for key, option in (
            ("energy_panels", "current_energy_panels"),
            ("energy_angular", "current_energy_angular"),
            ("energy_radial", "current_energy_radial"),
        ):
            if getattr(args, option) is not None:
                s[key] = getattr(args, option)
        if (
            min(
                *layer_settings.values(),
                *(s[k] for k in ("energy_panels", "energy_angular", "energy_radial")),
            )
            < 1
        ):
            p.error("Layer and current-energy quadrature controls must be positive.")
    elif previous_field["method"] == "layers":
        p.error("A layer checkpoint has no harmonic current-energy block to inherit.")
    elif any(
        getattr(args, name) is not None
        for name in (
            "flux_order",
            "sheet_order",
            "image_order",
            "image_degree",
            "current_energy_panels",
            "current_energy_angular",
            "current_energy_radial",
        )
    ):
        p.error("Layer quadrature controls require --current-field layers.")
    if args.upper_work_order is not None:
        if args.upper_work_order < 1:
            p.error("Upper work order must be positive.")
        s["boundary_order"] = args.upper_work_order
    # Without a separate lower refinement, both boundaries use the
    # explicitly saved common table and quadrature.
    if "inner_boundary_refinement" not in meta:
        meta["inner_boundary_refinement"] = dict(
            table=s["boundary_table"], boundary_order=s["boundary_order"]
        )
    parent_coordinates = s.get("closed_coordinates", "integrated")
    if args.closed_coordinates is None:
        args.closed_coordinates = parent_coordinates
    s["closed_coordinates"] = args.closed_coordinates
    if args.closed_coordinates != "integrated" and args.endpoint_base_degree is not None:
        p.error("The compact polynomial endpoint embedding requires integrated coordinates.")
    if args.inner_table is not None:
        meta["inner_boundary_refinement"]["table"] = str(args.inner_table)
    m = meta["longitude_order"]
    a, R, M = [native[name] for name in ("inner_radius_m", "outer_radius_m", "dipole_moment_T_m3")]
    oldkey = str(s["inner_degree"]) + "/"
    C = s["cap_degree"] if args.cap_degree is None else args.cap_degree
    if C < s["cap_degree"] or max(args.degrees) < s["inner_degree"]:
        p.error("The largest space must contain the parent's regional space.")
    D = max(args.degrees)
    closed_embedding = None
    closed_count = D + 1
    if args.endpoint_base_degree is not None:
        if len(args.degrees) != 1:
            p.error("A compact endpoint solve uses one projection degree per assembly.")
        closed_embedding, profile_R = closed_endpoint_embedding(
            D, args.endpoint_base_degree, profile_pairs=args.profile_pairs
        )
        closed_count = closed_embedding.shape[1]
    offsets = None if args.startup_offsets is None else np.asarray(args.startup_offsets)
    if offsets is not None and (
        not np.isfinite(offsets).all()
        or offsets[0] != 0
        or np.any(np.diff(offsets) <= 0)
        or offsets[-1] > np.diff(old["input/time_seconds"][:2])[0]
    ):
        p.error("Startup offsets must increase from zero within the first held-input interval.")
    if (
        s["conductance_contrast"][1] != 0
        or s["enforce_footprint_continuity"]
        or s["outer_trace_space"] != "equatorial"
    ):
        raise NotImplementedError(
            "Use axisymmetric loads, unconstrained regional inner traces and equatorial outer traces."
        )
    sources = {}
    for role, path in (
        ("parent", args.parent),
        ("inner_boundary", Path(meta["inner_boundary_refinement"]["table"])),
        ("outer_boundary", Path(s["boundary_table"])),
    ):
        with path.open("rb") as stream:
            sources[role] = hashlib.file_digest(stream, "sha256").hexdigest()
    basis = SHBasis(s["continuation"], m)
    currents = DipoleCurrentBasis(
        meta["current_degree"], m, inner_radius=a, outer_radius=R, dipole_moment=M
    )
    orders = np.asarray(currents.orders)
    grazing = np.r_[np.arange(s["grazing_order"] + 1), -np.arange(1, s["grazing_order"] + 1)]
    layer_field = (
        None
        if layer_settings is None
        else prepare_current_layer_field(currents, grazing_orders=grazing, **layer_settings)
    )
    k = currents.coefficient_count
    nc = k + orders.size + grazing.size
    phases = np.r_[np.arange(m + 1), -np.arange(1, m + 1)]
    embedding = np.asarray(currents.embedding.to_matrix())
    raw_phase = np.broadcast_to(orders[None, :, None], currents.raw_shape).ravel()
    current_phase = raw_phase[np.argmax(abs(embedding), axis=0)]
    assert not np.any(embedding * (raw_phase[:, None] != current_phase))
    outer = SHBasis(s["outer_degree"], m)
    v_phase = np.r_[outer.cosine_order.ravel(), -outer.sine_order.ravel(), np.repeat(phases, 2)]
    u_phase = np.concatenate(
        [np.full(closed_count + 2 * (C + 1) + (1 if phase == 0 else 2), phase) for phase in phases]
    )
    signed = np.r_[u_phase, current_phase, orders, grazing, v_phase]
    labels = abs(signed)
    nu, nv, size = u_phase.size, v_phase.size, signed.size
    parent_nu = old[oldkey + "Pu"].shape[1]

    def indices(degree, cap_degree=C):
        """Exact injection of nested polynomial coordinates."""
        keep = []
        start = 0
        for phase in phases:
            g = 1 if phase == 0 else 2
            keep.extend(range(start, start + g + degree + 1))
            for hemisphere in range(2):
                cap_start = start + g + D + 1 + hemisphere * (C + 1)
                keep.extend(range(cap_start, cap_start + cap_degree + 1))
            start += g + D + 1 + 2 * (C + 1)
        assert start == nu
        return np.r_[keep, np.arange(nu, size)].astype(int)

    blocks = [np.flatnonzero(labels == phase) for phase in range(m + 1)]
    rebuild_energy = rebuild_work = args.reuse_assembly is None
    rebuild_forcing = args.reuse_assembly is None
    rebuild_current_energy = layer_field is not None and args.reuse_assembly is None
    if args.reuse_assembly is not None:
        with np.load(args.reuse_assembly) as cache:
            settings = json.loads(str(cache["settings"]))
            cached_field = json.loads(str(cache.get("current_reconstruction", "{}")))
            changed_field = cached_field != meta.get("current_reconstruction", {})
            saved_boundary = str(cache.get("current_boundary_field", args.current_field))
            # Harmonic boundary traces do not depend on the volume
            # layer quadrature. Reuse their work and forcing while
            # independently refining the actual current-energy field.
            if changed_field and not (
                cached_field.get("method") == args.current_field == "layers"
                and saved_boundary == args.current_boundary == "harmonic"
            ):
                raise ValueError("Cached forms must use the same current reconstruction.")
            rebuild_forcing = saved_boundary != args.current_boundary
            parent_settings = json.loads(str(old["assembly_metadata_json"]))["settings"]
            saved_upper_order = settings.get("upper_work_order")
            if saved_upper_order is None:
                saved_upper_order = parent_settings["boundary_order"]
            if saved_upper_order != s["boundary_order"]:
                raise ValueError("Reassemble forms when upper-work quadrature changes.")
            if layer_field is not None:
                # Resolve omitted controls against the same parent,
                # rather than comparing None with an explicit value.
                rebuild_current_energy = changed_field or any(
                    s[key]
                    != (parent_settings[key] if settings.get(option) is None else settings[option])
                    for key, option in (
                        ("energy_panels", "current_energy_panels"),
                        ("energy_angular", "current_energy_angular"),
                        ("energy_radial", "current_energy_radial"),
                    )
                )
            if settings.get("energy_array") is not None:
                raise ValueError("Reassemble forms made with an unlabelled energy override.")
            cached_sources = json.loads(str(cache.get("source_checksums_json", "{}")))
            parent_sources = meta.get("regional_refinement", {}).get("source_sha256")
            # The parent's own assembly cache names its input parent,
            # not the checkpoint it subsequently produced. Reuse it
            # only when provenance AND the actual saved forms agree.
            parent_assembly = (
                cached_sources == parent_sources
                and all(
                    cached_sources[role] == sources[role]
                    for role in ("inner_boundary", "outer_boundary")
                )
                and D == s["inner_degree"]
                and C == s["cap_degree"]
                and all(
                    np.array_equal(cache[name], old[oldkey + name]) for name in ("H", "Pu", "Pv")
                )
            )
            if cached_sources != sources and not parent_assembly:
                raise ValueError("Cached forms must match the parent and both boundary tables.")
            if (
                settings.get("current_energy_audit") is not None
                and args.current_energy_audit is None
                and not parent_assembly
            ):
                raise ValueError(
                    "Retain the explicit current-energy audit when reusing its forms."
                )
            # The parent's own verified H already contains its audited
            # current energy. Inherit that matrix and provenance when
            # refining a nested state space; applying the old audit
            # again would incorrectly require its earlier parent.
            if (
                "boundary_source_order" not in cache
                or int(cache["boundary_source_order"]) != boundary_source_order
            ):
                raise ValueError(
                    "Reassemble cached forms with the declared boundary source order."
                )
            if not (
                max(settings["degrees"]) == D
                and (settings.get("cap_degree") or s["cap_degree"]) == C
                and settings.get("endpoint_base_degree") == args.endpoint_base_degree
                and settings.get("profile_pairs", 5) == args.profile_pairs
                and settings.get("closed_coordinates", "integrated") == args.closed_coordinates
            ):
                raise ValueError("Cached forms must match the maximum state space.")
            H, Pu, Pv, F = (cache[k] for k in ("H", "Pu", "Pv", "F"))
            work = [[cache[f"W{i}/{phase}"] for phase in range(m + 1)] for i in range(2)]
            rebuild_energy = settings["energy_order"] != args.energy_order
            rebuild_work = (
                settings["work_order"] != args.work_order
                or settings.get("response_conductance") != args.response_conductance
                or saved_boundary != args.current_boundary
            )
    if rebuild_work:
        outer_continuation, grad_v, _ = equatorial_potential_traces(
            basis,
            s["outer_degree"],
            outer_radius=R,
            energy_degree=s.get("outer_energy_degree", s.get("energy_degree")),
        )
        np.testing.assert_allclose(outer_continuation, old[oldkey + "Pv"], rtol=0, atol=0)
        if args.reuse_assembly is None:
            Pv = outer_continuation
    if args.reuse_assembly is None:
        H = np.zeros((size, size))
        H[nu:, nu:] = old[oldkey + "H"][parent_nu:, parent_nu:]
    if rebuild_current_energy:
        edges = a + (R - a) * (1 - np.cos(np.pi * np.linspace(0, 1, s["energy_panels"] + 1))) / 2
        H[nu : nu + nc, nu : nu + nc] = current_field_energy(
            layer_field,
            currents,
            edges,
            angular_order=s["energy_angular"],
            radial_order=s["energy_radial"],
        )
        print("Common-field current energy", perf_counter() - started, flush=True)
    if args.current_energy_audit is not None:
        # This is the same independently assembled magnetic energy,
        # not an arbitrary matrix override. Bind it to this exact
        # parent/current space and retain its field reconstruction.
        with np.load(args.current_energy_audit) as audit:
            energy_report = json.loads(str(audit["metadata_json"]))
            if energy_report["sha256"]["checkpoint"] != sources["parent"]:
                raise ValueError(
                    "The current-energy audit must qualify this exact parent checkpoint."
                )
            if (
                energy_report["current_coordinates"] != currents.coordinate_convention
                or energy_report["current_degree"] != currents.degree
                or energy_report["max_order"] != m
                or not np.array_equal(energy_report["grazing_orders"], grazing)
                or audit["H"].shape != (nc, nc)
            ):
                raise ValueError(
                    "The current-energy audit must preserve every current coordinate."
                )
            with Path(energy_report["table"]).open("rb") as stream:
                table_hash = hashlib.file_digest(stream, "sha256").hexdigest()
            if table_hash != energy_report["sha256"]["table"]:
                raise ValueError("The audited volume field table has changed.")
            field_settings = energy_report["field_settings"]
            if (
                energy_report["evaluated_field_degree"] != field_settings["degree"]
                or energy_report["evaluated_radial_panels"] != field_settings["panels"]
            ):
                raise ValueError(
                    "Use the full audited table for a re-solved field reconstruction."
                )
            H[nu : nu + nc, nu : nu + nc] = audit["H"]
        meta.update(
            table=energy_report["table"],
            current_field_degree=field_settings["degree"],
            radial_table_panels=field_settings["panels"],
            green_quadrature_order=field_settings["green_order"],
            current_source_order=field_settings["source_order"],
            energy_evaluation="Current Gram qualified by a full-space energy audit; its Green table is retained for volume evaluation.",
            current_energy_audit=energy_report,
        )
        s.update({"energy_" + k: v for k, v in energy_report["energy_quadrature"].items()})
        s["table"] = energy_report["table"]
        rebuild_current_energy = True
        print("Audited current energy loaded", perf_counter() - started, flush=True)
    if rebuild_energy or rebuild_work:
        inner_continuation, grad_u, _, _, _ = regional_potential_traces(
            basis,
            D,
            inner_radius=a,
            outer_radius=R,
            energy_degree=basis.max_degree,
            quadrature_order=s["trace_quadrature"],
            cap_degree=C,
            closed_embedding=closed_embedding,
            cap_coordinates=s.get("cap_coordinates", "integrated"),
            closed_coordinates=args.closed_coordinates,
        )
        if args.reuse_assembly is None:
            Pu = inner_continuation
        # A quadrature refinement needs the physical gradients, not a
        # freshly rounded copy of unchanged cached continuations.
        print("Continuations", Pu.shape, Pv.shape, "seconds", perf_counter() - started, flush=True)
    if rebuild_energy:
        H[:nu, :nu] = regional_sheet_energy(
            grad_u,
            D,
            m,
            inner_radius=a,
            outer_radius=R,
            quadrature_order=args.energy_order,
            cap_degree=C,
            closed_count=closed_count,
            closed_coordinates=args.closed_coordinates,
        )
        n = basis.n
        norms = 4 * np.pi / (2 * n + 1)
        image = a**3 / MU0 * n * n / (2 * n + 1) * (a / R) ** (2 * n + 1) * norms
        H[:nu, :nu] += Pu.T @ (image[:, None] * Pu)
        cross = -(a**3) / MU0 * n * (a / R) ** (n - 1) * norms
        H[:nu, -nv:] = Pu.T @ (cross[:, None] * Pv)
        H[-nv:, :nu] = H[:nu, -nv:].T
        print("Magnetic energy", size, "seconds", perf_counter() - started, flush=True)
    if rebuild_work:
        work = [[np.zeros((ids.size, ids.size)) for ids in blocks] for _ in range(2)]
        if rebuild_forcing:
            F = np.zeros((size, old["input/time_seconds"].size))
        reference = {
            "basis": SHBasis(meta["input_degree"], meta["input_order"]),
            "voltage": old["input/voltage_coefficients"],
            "magnetic": {"linear": old["input/tangential_magnetic_coefficients/linear"]},
        }
        for radius, tablepath, order in (
            (a, meta["inner_boundary_refinement"]["table"], args.work_order),
            (R, s["boundary_table"], s["boundary_order"]),
        ):
            field = layer_field if args.current_boundary == "layers" else None
            if field is None:
                with np.load(tablepath) as table:
                    bb = SHBasis(int(table["degree"]), m)
                    field = prepare_current_boundary_field(
                        currents,
                        bb,
                        table["tangential"],
                        quadrature_order=boundary_source_order,
                        grazing_orders=grazing,
                        singularities=True,
                    )
            if radius == a:
                active = np.arange(nu + nc)
            else:
                active = np.arange(nu, size)
            active_groups = [np.flatnonzero(labels[active] == phase) for phase in range(m + 1)]
            positions = [
                np.searchsorted(ids, active[group])
                for ids, group in zip(blocks, active_groups, strict=True)
            ]
            rotations = []
            for phase, group in enumerate(active_groups):
                if not phase:
                    rotations.append(None)
                    continue
                signs = signed[active[group]]
                cos, sin = np.flatnonzero(signs > 0), np.flatnonzero(signs < 0)
                assert cos.size == sin.size
                mate = np.empty(group.size, dtype=int)
                mate[cos], mate[sin] = sin, cos
                rotations.append((mate, np.where(signs > 0, -1, 1)))
            grid = dipole_boundary_grid(
                currents,
                order,
                1,
                closed_coordinate="sine" if args.closed_coordinates == "sine-graded" else "cosine",
            )
            for first in range(0, grid.size, 128):
                part = slice(first, first + 128)
                points = SphericalGrid(theta=grid.theta[part], phi=0)
                B = field(points, radius).to_array()
                t = np.deg2rad(points.theta)
                direction = np.stack((2 * np.cos(t), np.sin(t), np.zeros_like(t)))
                weight = radius**2 * np.asarray(grid.area_weights[part])
                if radius == a:
                    grad = grad_u(points)
                    K = (
                        np.concatenate(
                            (np.stack((grad[1], -grad[0])), np.stack((-B[2], B[1]))), axis=-1
                        )
                        / MU0
                    )
                    direction *= np.sign(M) / np.linalg.norm(direction, axis=0)
                    tensors = [
                        np.asarray(
                            perpendicular_resistance_tensor(
                                *conductance_to_resistance(*meta["sheet_conductance_S"][name]),
                                direction,
                            )
                        )[1:, 1:]
                        for name in ("reference", "response")
                    ]
                    tensors[1] /= 1 + s["conductance_contrast"][0] * np.cos(t)
                    E = [np.einsum("cdp,dpj->cpj", tensor, K, optimize=True) for tensor in tensors]
                else:
                    grad = grad_v(points)
                    K = (
                        np.concatenate(
                            (
                                np.stack((np.zeros_like(B[0]), B[2], -B[1])),
                                np.stack((np.zeros_like(grad[0]), -grad[1], grad[0])),
                            ),
                            axis=-1,
                        )
                        / MU0
                    )
                    Z = alfven_impedance_operator(
                        M / R**3 * direction,
                        native["load_mass_density_kg_m3"],
                        np.broadcast_to([[1.0], [0.0], [0.0]], direction.shape),
                        boris_speed=native["boris_speed_m_s"],
                    )
                    E = [np.asarray(Z(K))] * 2
                    if rebuild_forcing:
                        # Exact longitude integral of test times input;
                        # their bandlimits need not match.
                        longitude_count = m + max(m, reference["basis"].max_order) + 1
                        phi = 360 * np.arange(longitude_count) / longitude_count
                        samples = SphericalGrid(
                            theta=np.repeat(points.theta, phi.size), phi=np.tile(phi, points.size)
                        )
                        e_ref, b_ref = reference_fields(reference, samples, R, "linear")
                        e_ref, b_ref = (
                            v.reshape(3, points.size, phi.size, -1) for v in (e_ref, b_ref)
                        )
                        incoming = e_ref - Z(
                            np.stack((np.zeros_like(b_ref[0]), b_ref[2], -b_ref[1])) / MU0
                        )
                        phi = np.deg2rad(phi)
                for phase, group in enumerate(active_groups):
                    G = K[..., group]
                    local = positions[phase]
                    for i in range(2):
                        W = -np.einsum("cpi,cpj,p->ij", G, E[i][..., group], weight, optimize=True)
                        if phase:
                            mate, sign = rotations[phase]
                            W = (W + sign[:, None] * W[np.ix_(mate, mate)] * sign[None, :]) / 2
                        work[i][phase][np.ix_(local, local)] += W
                    # Refining lower work does not change the incoming
                    # forcing or its fixed upper quadrature. A changed
                    # boundary field DOES change the test trace in F.
                    if radius == R and rebuild_forcing:
                        cos = np.mean(incoming * np.cos(phase * phi)[None, None, :, None], axis=2)
                        drive = -np.einsum("cpi,cpt,p->it", G, cos, weight, optimize=True)
                        if phase:
                            sin = np.mean(
                                incoming * np.sin(phase * phi)[None, None, :, None], axis=2
                            )
                            quarter = G[..., mate] * sign
                            drive -= np.einsum(
                                "cpi,cpt,p->it", quarter, sin, weight, optimize=True
                            )
                        F[active[group]] += drive
                if first == 0 or first // 128 % 16 == 0 or first + 128 >= grid.size:
                    print(
                        "Boundary work",
                        radius,
                        first + points.size,
                        grid.size,
                        "seconds",
                        perf_counter() - started,
                        flush=True,
                    )
    if rebuild_energy or rebuild_work or rebuild_current_energy:
        cache = {
            "H": H,
            "Pu": Pu,
            "Pv": Pv,
            "F": F,
            "settings": json.dumps(vars(args), default=str),
            "source_checksums_json": json.dumps(sources),
            "boundary_source_order": boundary_source_order,
            "current_reconstruction": json.dumps(meta.get("current_reconstruction", {})),
            "current_boundary_field": args.current_boundary,
        }
        cache.update(
            {
                f"W{i}/{phase}": value
                for i, row in enumerate(work)
                for phase, value in enumerate(row)
            }
        )
        np.savez_compressed(str(args.prefix) + "-matrices.npz", **cache)

    if closed_embedding is None and args.closed_coordinates == parent_coordinates:
        common = indices(s["inner_degree"], s["cap_degree"])
        H0 = old[oldkey + "H"]
        common_u = common[common < nu]
        for phase in range(m + 1):
            j = np.flatnonzero(abs(u_phase[common_u]) == phase)
            L = cholesky(H0[np.ix_(j, j)], lower=True)
            delta = H[np.ix_(common_u[j], common_u[j])] - H0[np.ix_(j, j)]
            scaled = solve_triangular(L, solve_triangular(L, delta, lower=True).T, lower=True).T
            limits = (
                eigvalsh(scaled, subset_by_index=[0, 0])[0],
                eigvalsh(scaled, subset_by_index=[len(j) - 1] * 2)[0],
            )
            print("Common metric relative extremes", phase, limits, flush=True)
    times, inputs = old["times"], old["input/time_seconds"]
    held = np.searchsorted(inputs[1:], times, side="right").clip(max=len(inputs) - 2)
    for degree in args.degrees:
        keep = indices(degree) if closed_embedding is None else np.arange(size)
        nuc = keep.size - nc - nv
        key = str(degree) + "/"
        names = ("reference", "response", "reference_rate", "response_rate")
        out = {name: np.zeros((keep.size, times.size)) for name in names}
        A = [np.zeros((keep.size, keep.size)) for _ in range(2)] if offsets is None else None
        f = np.zeros((keep.size, inputs.size))
        if offsets is not None:
            startup = [np.empty((keep.size, offsets.size, 2)) for _ in range(4)]
            startup_initial = np.empty((keep.size, 2))
            algebraic_residuals = []
        for phase, ids in enumerate(blocks):
            selected = np.flatnonzero(labels[keep] == phase)
            physical = keep[selected]
            position = np.searchsorted(ids, physical)
            L = cholesky(H[np.ix_(physical, physical)], lower=True)
            generators = []
            for i in range(2):
                W = work[i][phase][np.ix_(position, position)]
                left = solve_triangular(L, W, lower=True)
                generators.append(solve_triangular(L, left.T, lower=True).T)
            drive = solve_triangular(L, F[physical], lower=True)
            initial = [solve(generators[0], -drive[:, 0])]
            initial.append(
                solve(generators[1], -drive[:, 0])
                if args.initialization == "own-equilibrium"
                else initial[0]
            )
            if offsets is not None:
                initial_pair = np.column_stack(
                    [solve_triangular(L.T, value, lower=False) for value in initial]
                )
                operators = np.stack(
                    [solve_triangular(L.T, G @ L.T, lower=False) for G in generators]
                )
                forcing = solve_triangular(L.T, drive[:, 0], lower=False)
                metric = H[np.ix_(physical, physical)]
                result = held_startup(operators, metric, forcing, initial_pair, offsets)
                residuals = []
                for load in range(2):
                    magnetic = metric @ result[2][:, 1:, load]
                    boundary = (
                        work[load][phase][np.ix_(position, position)] @ result[3][:, 1:, load]
                    )
                    incoming = F[physical, :1] * offsets[None, 1:]
                    residuals.append(
                        dict(
                            residual_norm=np.linalg.norm(
                                magnetic - boundary - incoming, axis=0
                            ).tolist(),
                            physical_term_norm=(
                                np.linalg.norm(magnetic, axis=0)
                                + np.linalg.norm(boundary, axis=0)
                                + np.linalg.norm(incoming, axis=0)
                            ).tolist(),
                            units="J/T",
                        )
                    )
                algebraic_residuals.append(residuals)
                startup_initial[selected] = initial_pair
                for target, value in zip(startup, result, strict=True):
                    target[selected] = value
                print("Startup solved", degree, phase, perf_counter() - started, flush=True)
                continue
            for i, name in enumerate(("reference", "response")):
                generator = generators[i]
                z = np.asarray(
                    evolve_gap_history(as_linear_map(generator), inputs, drive, initial[i], times)
                )
                out[name][selected] = solve_triangular(L.T, z, lower=False)
                out[name + "_rate"][selected] = solve_triangular(
                    L.T, generator @ z + drive[:, held], lower=False
                )
                A[i][np.ix_(selected, selected)] = solve_triangular(
                    L.T, generator @ L.T, lower=False
                )
            f[selected] = solve_triangular(L.T, drive, lower=False)
            print(
                "Evolved degree, |m|",
                degree,
                phase,
                "seconds",
                perf_counter() - started,
                flush=True,
            )
        report = json.loads(json.dumps(meta))
        report["settings"]["inner_degree"] = degree
        report["settings"]["cap_degree"] = C
        report["settings"]["trace_energy_order"] = args.energy_order
        report["inner_boundary_refinement"]["boundary_order"] = args.work_order
        report["inner_boundary_refinement"]["method"] = (
            "Direct volume-layer formula at both boundaries; Green tables are unused provenance."
            if args.current_boundary == "layers"
            else "Harmonic Neumann boundary trace plus analytic singular tails; volume reconstruction is specified separately."
        )
        report["inner_boundary_refinement"].pop("validation", None)
        report["regional_refinement"] = {
            "parent": str(args.parent),
            "source_sha256": sources,
            "driver": __file__,
            "maximum_degree": D,
            "energy_order": args.energy_order,
            "lower_work_order": args.work_order,
            "method": "Direct physical energy and both boundary works; exact nested regional spaces, both real Fourier phases; each equilibrium and history re-solved.",
        }
        if layer_field is not None or args.current_energy_audit is not None:
            report["regional_refinement"]["current_energy_reassembled"] = rebuild_current_energy
            report["regional_refinement"]["current_energy_quadrature"] = {
                name: s[name] for name in ("energy_panels", "energy_angular", "energy_radial")
            }
        if args.closed_coordinates != parent_coordinates:
            report["regional_refinement"]["method"] = (
                "Replaced the closed trial coordinate and reassembled physical energy, boundary work and forcing. Both equilibria and histories re-solved; no nested-parent comparison or changed boundary physics."
            )
        if args.reuse_assembly is not None:
            report["regional_refinement"].update(
                reused_forms=str(args.reuse_assembly),
                lower_potential_energy_reassembled=rebuild_energy,
                boundary_work_reassembled=rebuild_work,
                forcing_reassembled=rebuild_forcing,
            )
        if closed_embedding is not None:
            report["closed_endpoint_trial"] = dict(
                base_degree=args.endpoint_base_degree,
                profile_pairs=args.profile_pairs,
                projection_degree=D,
                profile_condition=float(np.linalg.cond(profile_R)),
                solved_coordinates=size,
                meaning="Direct compact assembly of H,W,F. Polynomial projection degree is independent of the parent forms. All caps, currents and upper traces retained; no fitted profile or changed equation.",
            )
            report["regional_refinement"]["method"] = report["closed_endpoint_trial"]["meaning"]
        if offsets is not None:
            report["startup_algebraic_residual_by_phase_load_time"] = algebraic_residuals
        data = {
            name: old[name] for name in old.files if "/" not in name or name.startswith("input/")
        }
        data["assembly_metadata_json"] = json.dumps(report)
        if closed_embedding is not None:
            data["closed_embedding"] = closed_embedding
        if offsets is not None:
            data.update(
                {
                    "checkpoint_kind": "startup-only",
                    "times": times[:1],
                    key + "Pu": Pu,
                    key + "Pv": Pv,
                    key + "H": H,
                    key + "reference": startup_initial[:, :1],
                    key + "response": startup_initial[:, 1:],
                }
            )
            np.savez_compressed(str(args.prefix) + "-checkpoint.npz", **data)
            np.savez(
                str(args.prefix) + "-startup.npz",
                source_metadata_json=json.dumps(report),
                initial=startup_initial,
                offsets=offsets,
                **dict(zip(("states", "rates", "changes", "integrals"), startup, strict=True)),
            )
            print("Saved startup", args.prefix, perf_counter() - started, flush=True)
            continue
        data.update({key + name: value for name, value in out.items()})
        data.update(
            {
                key + "Pu": Pu[:, keep[:nuc]],
                key + "Pv": Pv,
                key + "H": H[np.ix_(keep, keep)],
                key + "A0": A[0],
                key + "A1": A[1],
                key + "forcing": f,
            }
        )
        path = str(args.prefix) + f"-D{degree}-assembly.npz"
        np.savez_compressed(path, **data)
        print(path, "seconds", perf_counter() - started, flush=True)


if __name__ == "__main__":
    with backend_context("numpy"):
        main()
