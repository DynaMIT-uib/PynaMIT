"""Compare two source-flux rules with the same saved lower-patch loops.

The electric circulation and ODE rates are fixed. The intermediate
result replaces only the free lower potential; the final result also
replaces the magnetic flux of the volume and sheet currents.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def read_strips(paths, patch_path, patch, provenance):
    """Index each observation by its physical patch."""
    result = {}
    for path in paths:
        current = json.loads(path.read_text())
        potential_path = Path(current["options"]["potential_report"])
        potential = json.loads(potential_path.read_text())
        for report, name in ((current, path), (potential, potential_path)):
            provenance[str(name)] = hashlib.sha256(name.read_bytes()).hexdigest()
            if (
                report["history_sha256"] != patch["history_sha256"]
                or report["times"] != patch["times"]
            ):
                raise ValueError(f"Different trajectory or times: {name}")
        if (
            potential["provenance"][str(patch_path)] != provenance[str(patch_path)]
            or current["provenance"][str(potential_path)] != provenance[str(potential_path)]
        ):
            raise ValueError("Patch or potential report has changed.")
        longitude = float(np.mean(potential["longitude_bounds"]))
        potentials = {tuple(r["apex_bounds"]): r for r in potential["rows"]}
        for row in current["rows"]:
            bounds = tuple(row["apex_bounds"])
            key = (longitude, potential["leg"], bounds)
            if key in result:
                raise ValueError(f"Repeated patch: {key}")
            result[key] = (potentials[bounds], row)
    return result


def main():
    """Retain signed values; do not cancel opposite patches or times."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patch-report", type=Path, required=True)
    for name in ("base", "fine"):
        parser.add_argument("--" + name, nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh report.")
    patch = json.loads(args.patch_report.read_text())
    provenance = {
        str(args.patch_report): hashlib.sha256(args.patch_report.read_bytes()).hexdigest()
    }
    base = read_strips(args.base, args.patch_report, patch, provenance)
    fine = read_strips(args.fine, args.patch_report, patch, provenance)
    selected = max((r["perimeter_order"], r["source_order"]) for r in patch["rows"])
    original = {
        (r["longitude"], r["leg"], tuple(r["apex_bounds"])): r
        for r in patch["rows"]
        if (r["perimeter_order"], r["source_order"]) == selected
    }
    if base.keys() != fine.keys() or not fine.keys() <= original.keys():
        parser.error("Different physical patches in the three observations.")
    rows = []
    for key, (pot, src) in sorted(fine.items()):
        old = original[key]
        E = np.asarray(old["circulation_V"])
        for r in (*base[key], pot, src):
            np.testing.assert_allclose(r["circulation_V"], E, atol=2e-11, rtol=0)
        harmonic = np.asarray(old["magnetic_flux_rate_V"])
        np.testing.assert_allclose(pot["original_flux_rate_V"], harmonic, atol=2e-10, rtol=1e-11)
        P = np.asarray(pot["source_resolved_flux_rate_V"])
        B = np.asarray(src["source_resolved_flux_rate_V"])
        residual = E + B
        np.testing.assert_allclose(residual, src["faraday_defect_V"], atol=2e-11, rtol=0)
        rows.append(
            dict(
                longitude=key[0],
                leg=key[1],
                apex_bounds=key[2],
                circulation_V=E,
                harmonic_flux_rate_V=harmonic,
                direct_flux_rate_V=B,
                harmonic_residual_V=E + harmonic,
                potential_only_residual_V=E + P,
                direct_residual_V=residual,
                base_direct_residual_V=E + base[key][1]["source_resolved_flux_rate_V"],
                potential_flux_change_V=P - harmonic,
                current_flux_change_V=B - P,
                direct_rule_change_V=B - base[key][1]["source_resolved_flux_rate_V"],
                perimeter_scale_V=old["normalization_V"],
                net_induction_scale_V=np.maximum(abs(E), abs(B)),
            )
        )
    report = dict(
        history_sha256=patch["history_sha256"],
        times_s=patch["times"],
        patch_count=len(rows),
        harmonic_degree=patch["reconstruction_degree"],
        perimeter_source_rule=selected,
        provenance=provenance,
        rows=rows,
        scope=__doc__,
    )
    args.output.write_text(
        json.dumps(report, default=lambda a: a.tolist(), indent=2, allow_nan=False) + "\n"
    )
    for name in ("harmonic_residual_V", "direct_residual_V", "direct_rule_change_V"):
        print(name, "maximum in mV:", 1000 * np.max(np.abs([r[name] for r in rows])), flush=True)


if __name__ == "__main__":
    main()
