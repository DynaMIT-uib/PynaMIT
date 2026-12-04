"""Independently integrate magnetic energy of frozen startup fields.

Use the actual saved states, instantaneous response rates and mean
magnetic changes. Contract fields before applying the Newton kernel;
do not build or solve a larger state-space problem. This checks the
magnetic metric along named fields, not its operator norm on every
possible direction. Optional current refinements check quadrature of
the saved finite field, not its unresolved harmonic tail. Neither
check is energy/work balance of a complete native history.
No equations or states change.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis
from kompe.constants import MU0
from kompe.math import backend_context
from scripts.tools.check_gap_reconstruction import (
    continuous_current_energy,
    current_field_energy,
    poloidal_field_interpolator,
    prepare_current_layer_field,
)
from scripts.tools.check_mage_footprints import startup_samples
from scripts.tools.check_regional_traces import regional_potential_traces, regional_sheet_energy

from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis


def main():
    """Compare kernel quadratures with the saved inner metric."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("startup", type=Path)
    parser.add_argument("--orders", type=int, nargs="+", required=True)
    parser.add_argument(
        "--current-refinements",
        type=int,
        nargs="+",
        help="Also multiply the saved current-energy panels and angular/radial orders by each factor, keeping the field table fixed.",
    )
    parser.add_argument("--offsets", type=float, nargs="+", default=[0, 0.001, 0.01, 0.1])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.orders) < 1 or not np.isfinite(args.offsets).all():
        parser.error("Use positive quadrature orders and finite saved offsets.")
    started = perf_counter()
    with np.load(args.checkpoint) as saved, np.load(args.startup) as replay:
        meta = json.loads(str(saved["assembly_metadata_json"]))
        s, native = meta["settings"], meta["native"]
        if s["trace_space"] != "regional" or any(
            name in saved for name in ("state_embedding", "current_embedding", "inner_log/P")
        ):
            raise NotImplementedError("Use the untransformed regional checkpoint ordering.")
        key = str(s["inner_degree"]) + "/"
        samples, states, rates = startup_samples(saved, key, replay, integrated=False)
        _, _, changes = startup_samples(saved, key, replay)
        offsets = np.array([sample["offset_seconds"] for sample in samples])
        if not np.isin(args.offsets, offsets).all():
            parser.error("Select exact offsets present in the startup replay; no interpolation.")
        Pu = saved[key + "Pu"]
        closed_embedding = saved["closed_embedding"] if "closed_embedding" in saved else None
        nu = Pu.shape[1]
        inner_metric = saved[key + "H"][:nu, :nu].copy()
        columns, labels = [], []
        current_columns = []
        nv = saved[key + "Pv"].shape[1]
        for t in args.offsets:
            i = int(np.flatnonzero(offsets == t)[0])
            for load, name in enumerate(("reference", "response")):
                columns.append(states[:nu, i, load])
                current_columns.append(states[nu:-nv, i, load])
                labels.append(dict(quantity="state", units="T", load=name, offset_seconds=t))
            # Both own-equilibrium solutions are stationary while the
            # first input is held. Do not normalize roundoff-sized
            # derivatives into fictitious physical test fields.
            if meta.get("initialization", "reference-equilibrium") == "own-equilibrium":
                continue
            columns.append(rates[:nu, i, 1])
            current_columns.append(rates[nu:-nv, i, 1])
            labels.append(dict(quantity="rate", units="T/s", load="response", offset_seconds=t))
            if t > 0:
                columns.append(changes[:nu, i, 1] / t)
                current_columns.append(changes[nu:-nv, i, 1] / t)
                labels.append(
                    dict(quantity="mean change", units="T/s", load="response", offset_seconds=t)
                )
        X = np.stack(columns, axis=1)
        if args.current_refinements is not None:
            if min(args.current_refinements) < 1:
                parser.error("Current quadrature refinements must be positive integers.")
            current_X = np.stack(current_columns, axis=1)
            current_H = saved[key + "H"][nu:-nv, nu:-nv]
            current_expected = current_X.T @ current_H @ current_X
            current_scales = np.sqrt(np.diag(current_expected))
            if not np.isfinite(current_scales).all() or np.any(current_scales <= 0):
                raise ValueError("Selected current fields must have nonzero magnetic norms.")
            current_X /= current_scales
            current_expected /= current_scales[:, None] * current_scales[None, :]
            del current_H
        a, R = native["inner_radius_m"], native["outer_radius_m"]
        m = meta["longitude_order"]
        basis = SHBasis(s["continuation"], m)
        u = Pu @ X
        del Pu
        # Remove only the finite-gap image. The independent integral
        # below includes the whole free-space inner potential field,
        # regular below and decaying above, with no harmonic cutoff.
        image = (
            a**3
            / MU0
            * basis.n**2
            / (2 * basis.n + 1) ** 2
            * 4
            * np.pi
            * (a / R) ** (2 * basis.n + 1)
        )
        expected = X.T @ (inner_metric @ X) - u.T @ (image[:, None] * u)
        scales = np.sqrt(np.diag(expected))
        if not np.isfinite(scales).all() or np.any(scales <= 0):
            raise ValueError("Selected fields must have a nonzero positive magnetic norm.")
        X /= scales
        expected /= scales[:, None] * scales[None, :]
        # The reference is stationary on this initial held interval.
        # Retain its roundoff-sized rate norm, but do not magnify that
        # numerical equilibrium residue into an order-one test field.
        reference_rates = rates[:nu, :, 0]
        reference_rate_norm = np.einsum(
            "is,is->s", reference_rates, inner_metric @ reference_rates
        )
        del inner_metric

    small = SHBasis(max(1, m), m)
    _, gradient, _, _, _ = regional_potential_traces(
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
    report = dict(
        completed=False,
        requested_orders=args.orders,
        requested_current_refinements=args.current_refinements,
        checkpoint=str(args.checkpoint.resolve()),
        startup=str(args.startup.resolve()),
        source_metadata=meta,
        meaning=__doc__,
        fields=labels,
        normalization="Each field has unit squared norm in the saved free-space inner-potential metric; cross terms retain their signs.",
        dimensional_norm_scales=scales.tolist(),
        saved_normalized_gram=expected.tolist(),
        reference_rate_squared_norm_J_s2=reference_rate_norm.tolist(),
        reference_rate_offsets_seconds=offsets.tolist(),
        checks=[],
    )
    print("Prepared", len(labels), "physical fields", perf_counter() - started, flush=True)
    previous = None
    for order in args.orders:
        gram = np.asarray(
            regional_sheet_energy(
                gradient,
                s["inner_degree"],
                m,
                coefficients=X,
                cap_degree=s["cap_degree"],
                inner_radius=a,
                outer_radius=R,
                quadrature_order=order,
                closed_count=None if closed_embedding is None else closed_embedding.shape[1],
                closed_coordinates=s.get("closed_coordinates", "integrated"),
            )
        )
        difference = gram - expected
        item = dict(
            quadrature_order=order,
            normalized_gram=gram.tolist(),
            difference_from_saved=difference.tolist(),
            max_absolute_difference=float(np.max(abs(difference))),
        )
        if previous is not None:
            item["difference_from_previous"] = (gram - previous).tolist()
            item["max_absolute_increment"] = float(np.max(abs(gram - previous)))
        report["checks"].append(item)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        previous = gram
        print(
            "Order",
            order,
            "max normalized metric difference",
            item["max_absolute_difference"],
            "seconds",
            perf_counter() - started,
            flush=True,
        )
    if args.current_refinements is not None:
        currents = DipoleCurrentBasis(
            meta["current_degree"],
            m,
            inner_radius=a,
            outer_radius=R,
            dipole_moment=native["dipole_moment_T_m3"],
        )
        g = s["grazing_order"]
        grazing_orders = np.r_[np.arange(g + 1), -np.arange(1, g + 1)]
        reconstruction = meta.get("current_reconstruction", {"method": "harmonic"})
        layer_field = None
        if reconstruction["method"] == "layers":
            layer_field = prepare_current_layer_field(
                currents,
                grazing_orders=grazing_orders,
                **{key: value for key, value in reconstruction.items() if key != "method"},
            )
        elif reconstruction["method"] == "harmonic":
            basis = SHBasis(meta["current_field_degree"], m)
            with np.load(meta["table"]) as table:
                poloidal = poloidal_field_interpolator(
                    basis, table["radii"], table["radial"], table["tangential"]
                )
        else:
            raise ValueError("Unknown saved current reconstruction.")
        report["current_energy"] = dict(
            meaning="Quadrature of the SAME finite field reconstruction, including volume/paired/grazing cross terms. Not field-cutoff convergence or full energy/work balance.",
            dimensional_norm_scales=current_scales.tolist(),
            saved_normalized_gram=current_expected.tolist(),
            checks=[],
        )
        previous = None
        for factor in args.current_refinements:
            panels, angular, radial = (
                s[name] * factor for name in ("energy_panels", "energy_angular", "energy_radial")
            )
            edges = a + (R - a) * (1 - np.cos(np.pi * np.linspace(0, 1, panels + 1))) / 2
            if layer_field is None:
                gram = continuous_current_energy(
                    currents,
                    basis,
                    poloidal,
                    edges,
                    source_order=meta["current_source_order"],
                    angular_order=angular,
                    radial_order=radial,
                    grazing_orders=grazing_orders,
                    coefficients=current_X,
                )
            else:
                gram = current_field_energy(
                    layer_field,
                    currents,
                    edges,
                    angular_order=angular,
                    radial_order=radial,
                    coefficients=current_X,
                )
            gram = np.asarray(gram)
            item = dict(
                panels=panels,
                angular_order=angular,
                radial_order=radial,
                normalized_gram=gram.tolist(),
                difference_from_saved=(gram - current_expected).tolist(),
                max_absolute_difference=float(abs(gram - current_expected).max()),
            )
            if previous is not None:
                item["max_absolute_increment"] = float(abs(gram - previous).max())
            previous = gram
            report["current_energy"]["checks"].append(item)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            print(
                "Current energy refinement",
                factor,
                "difference",
                item["max_absolute_difference"],
                "seconds",
                perf_counter() - started,
                flush=True,
            )
    report["completed"] = True
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with backend_context("numpy"):
        main()
