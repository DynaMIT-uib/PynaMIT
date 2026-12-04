"""Separate changes of the magnetic response and its flux measurement.

The electric law and normal traces used to measure a given history do
not depend on the toroidal shell rule. Changing that rule changes only
the toroidal flux through the circuit. Keep its mutual with every
volume and sheet current. For a pair of trajectories report both
orders of changing the history and the measurement.

Pass the eight-circuit transient record and the output JSON path.
"""

import argparse
import hashlib
import json
from itertools import permutations
from pathlib import Path

import numpy as np
from scripts.tools.observe_coupled_fields import read_arrays


def compare(record_path):
    """Measure each trajectory with each toroidal flux rule."""
    directory = record_path.parent
    provenance = {}
    physical, record = read_arrays(record_path.with_suffix(".npz"), provenance)
    geometry = record["geometry_sha256"]
    circuits = record["circuits"]
    n_retained = record["retained_count"]
    rules = {r["toroidal_rule"]: r["history"] for r in record["rows"]}

    def read(name):
        values, meta = read_arrays(directory / f"{name}-20261119.npz", provenance)
        if meta["geometry_sha256"] != geometry:
            raise ValueError("Circuit, history and shell integrals must have identical geometry.")
        return values, meta

    flux = {}
    for rule in rules:
        bank, meta = read(f"all-103-physical-toroidal-current-fields-{rule}")
        indices = [meta["circuits"].index(c) for c in circuits]
        flux[rule] = bank["perimeter_toroidal"][indices]
    low, _ = read("free-boundaries-and-closed-currents-L024-q9")
    # Native currents, five smooth returns, low potentials on both
    # spheres, fifteen meridional currents, then the high potentials.
    meridional_start = 88 + 2 * len(low["degrees"])
    mixed = np.r_[:88, meridional_start : meridional_start + 15]

    crossed = {}
    for rule, name in rules.items():
        history, meta = read(name)
        if meta["sha256"] != record["trajectories"][name]:
            raise ValueError("Physical circuit record refers to another trajectory.")
        t = history["times"]
        duration = np.r_[np.ones(len(t)), np.diff(t)]
        units = meta["units"]
        to_milli = 1e3 * units["magnetic_scale_T"] * units["reference_radius_m"] ** 2
        for row in (r for r in record["rows"] if r["history"] == name):
            added = row["added"]
            k = f"m{added}_"
            pre = history[k + "pre_rate"][mixed]
            induced_current = (
                np.column_stack(
                    (history[k + "rate"][mixed], np.diff(history[k + "state"][mixed], axis=1))
                )
                - pre * duration
            )
            signed = physical[f"{rule}-m{added}_physical"]
            native = signed[:, 1:] - signed[:, :1] * duration
            np.testing.assert_allclose(native[:, 0], row["signed_switch_mV"], atol=1e-9)
            for observer in rules:
                crossed[rule, observer, added] = (
                    native + to_milli * (flux[observer] - flux[rule]) @ induced_current
                )

    result = []
    for a, b in permutations(rules, 2):
        for added in sorted({r["added"] for r in record["rows"]}):
            aa, ab, ba, bb = (crossed[i, j, added] for i, j in ((a, a), (a, b), (b, a), (b, b)))
            net = bb - aa
            history_at_old, observer_on_new = ba - aa, bb - ba
            observer_on_old, history_at_new = ab - aa, bb - ab
            for total in (history_at_old + observer_on_new, observer_on_old + history_at_new):
                np.testing.assert_allclose(total, net, atol=5e-12, rtol=1e-12)
            item = dict(old=a, new=b, added=added)
            for group, selection in (
                ("retained", slice(None, n_retained)),
                ("withheld", slice(n_retained, None)),
            ):
                item[group] = {
                    key: np.sqrt(np.mean(values[selection] ** 2, axis=0)).tolist()
                    for key, values in (
                        ("old_history_old_observer", aa),
                        ("old_history_new_observer", ab),
                        ("new_history_old_observer", ba),
                        ("new_history_new_observer", bb),
                    )
                }
            item["signed_history_change_at_old_observer"] = history_at_old.tolist()
            item["signed_observer_change_on_new_history"] = observer_on_new.tolist()
            item["signed_observer_change_on_old_history"] = observer_on_old.tolist()
            item["signed_history_change_at_new_observer"] = history_at_new.tolist()
            result.append(item)
    return dict(
        scope=__doc__,
        geometry_sha256=geometry,
        circuits=circuits,
        retained_count=n_retained,
        times_s=t.tolist(),
        columns="instantaneous induced mV; then successive integrated mWb",
        trajectories=record["trajectories"],
        comparisons=result,
        provenance=provenance,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        full_model_accepted=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    config = parser.parse_args()
    result = compare(config.input)
    with config.output.open("x") as stream:
        json.dump(result, stream, allow_nan=False, indent=2)
