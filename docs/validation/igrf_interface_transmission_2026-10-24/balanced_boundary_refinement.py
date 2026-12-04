"""Nested FAC and potential refinement of the fixed IGRF benchmark.

Refine bounded cap currents and interface residues together with both
boundary potentials. Every parent field is retained exactly. No ribbon
or reference solution defines the added functions. Closed-current and
geometry accuracy remain separate controls, not implicit acceptance.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from cap_longitude_refinement import extend_cap_currents
from experiments.igrf.boundary_geometry import upper_potential_traces
from interface_current_refinement import extend_interface_currents
from lower_work_fields import digest
from potential_refinement import refine_longitude_trial
from steady_check import chart_quadrature, read_steady
from upper_refinement import extended_coordinates, upper_embedding


def refined_trial(
    h,
    geometry,
    *,
    cap_degree,
    cap_longitude,
    interface_longitude,
    lower_longitude,
    upper_longitude,
):
    """Return a nested physical trial and explicit coordinate groups."""
    fine, keep, _, _ = extend_interface_currents(geometry, h, interface_longitude)
    cap, _, _, cap_keep, _ = extend_cap_currents(geometry, fine, cap_degree, cap_longitude)
    state = np.zeros(
        len(cap_keep) + 2 * (cap["cap_coordinates"].shape[1] - fine["cap_coordinates"].shape[1])
    )
    state[cap_keep] = fine["steady"]
    fine = dict(cap, steady=state)
    keep = cap_keep[keep]
    # The closed logarithmic FAC and its tied transmission field share
    # the same footprint longitude as the cap residues and sheets.
    # Extend that trace too; otherwise interface refinement leaves a
    # second, lower cutoff hidden in the opposite-side current family.
    if "closed_log_amplitudes" in fine:
        old_width = 2 * int(fine["closed_log_longitude_degree"]) + 1
        width = 2 * interface_longitude + 1
        if width > old_width:
            old_log = fine["closed_log_amplitudes"]
            extra = width - old_width
            log = np.zeros((5 * width, old_log.shape[1] + extra))
            log[:old_width, : old_log.shape[1]] = old_log[:old_width]
            log[old_width:width, old_log.shape[1] :] = np.eye(extra)
            fine.update(
                closed_log_amplitudes=log,
                closed_log_longitude_degree=np.array(interface_longitude),
                steady=np.r_[fine["steady"], np.zeros(extra)],
            )
    old = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    if (
        lower_longitude < old["lower_interface_longitude_degree"]
        or upper_longitude < old["upper_interface_longitude_degree"]
    ):
        raise ValueError("A nested comparison cannot reduce either potential space.")
    trial = dict(old)
    if lower_longitude > old["lower_interface_longitude_degree"]:
        trial, _ = refine_longitude_trial(old, lower_longitude)
    error = 0.0
    if upper_longitude > old["upper_interface_longitude_degree"]:
        trial["upper_interface_longitude_degree"] = np.array(upper_longitude)
        retained = upper_embedding(old, trial)
        sample = chart_quadrature(
            geometry, "upper", order=48, longitudes=128, coordinate="endpoint_mu"
        )
        gradient = upper_potential_traces(trial, geometry, sample)[1]
        trial["upper_potential_coordinates"], error = extended_coordinates(
            gradient, sample["weights"], old["upper_potential_coordinates"], retained
        )
        del gradient, sample

    lower = int(old["upper_interface_start"])
    upper = old["upper_potential_coordinates"].shape[-1]
    new_lower = int(trial["upper_interface_start"])
    new_upper = trial["upper_potential_coordinates"].shape[-1]
    potential_keep = np.r_[
        np.arange(lower),
        new_lower + np.arange(upper),
        new_lower + new_upper + np.arange(len(fine["steady"]) - lower - upper),
    ]
    keep = potential_keep[keep]
    state = np.zeros(len(fine["steady"]) + new_lower - lower + new_upper - upper)
    state[potential_keep] = fine["steady"]
    fine.update({"trial_" + k: v for k, v in trial.items()})
    fine["steady"] = state
    added = np.setdiff1d(np.arange(len(state)), keep)
    groups = dict(
        current=added[added >= new_lower + new_upper],
        lower_potential=np.arange(lower, new_lower),
        upper_potential=new_lower + np.arange(upper, new_upper),
    )
    np.testing.assert_array_equal(np.sort(np.concatenate(list(groups.values()))), added)
    np.testing.assert_array_equal(fine["steady"][keep], h["steady"])
    np.testing.assert_array_equal(fine["steady"][added], 0)
    return fine, keep, groups, error


def main():
    """Prepare the same coupled trial for crossed refinement cases."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument("--cap-degree", type=int, default=20)
    parser.add_argument("--cap-longitude", type=int, default=24)
    parser.add_argument("--interface-longitude", type=int, default=24)
    parser.add_argument("--lower-longitude", type=int, default=40)
    parser.add_argument("--upper-longitude", type=int, default=36)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Preserve completed preparations; choose a new output.")
    h, geometry, parent = read_steady(args.steady)
    functions = (
        extend_cap_currents,
        extend_interface_currents,
        refine_longitude_trial,
        extended_coordinates,
        upper_potential_traces,
    )
    paths = [
        args.steady,
        args.steady.with_suffix(".json"),
        Path(parent["geometry"]),
        Path(__file__),
        *(Path(f.__code__.co_filename) for f in functions),
    ]
    provenance = {str(p): digest(p) for p in paths}
    started = perf_counter()
    fine, keep, groups, error = refined_trial(
        h,
        geometry,
        **{
            k: getattr(args, k)
            for k in (
                "cap_degree",
                "cap_longitude",
                "interface_longitude",
                "lower_longitude",
                "upper_longitude",
            )
        },
    )
    arrays = args.output.with_suffix(".npz")
    for p, expected in provenance.items():
        if digest(Path(p)) != expected:
            raise ValueError(f"Changed trial input: {p}")
    np.savez_compressed(
        arrays,
        **fine,
        retained=keep,
        **{"added_" + name: values for name, values in groups.items()},
    )
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        preparation_only=True,
        steady=str(args.steady),
        steady_sha256=parent["sha256"],
        geometry=parent["geometry"],
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        counts={name: len(values) for name, values in groups.items()},
        old_count=len(h["steady"]),
        new_count=len(fine["steady"]),
        upper_coordinate_error=error,
        arrays_sha256=digest(arrays),
        provenance=provenance,
        executed_source=Path(__file__).read_text(),
        elapsed_seconds=perf_counter() - started,
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        {
            k: result[k]
            for k in (
                "counts",
                "old_count",
                "new_count",
                "upper_coordinate_error",
                "elapsed_seconds",
            )
        },
        flush=True,
    )


if __name__ == "__main__":
    main()
