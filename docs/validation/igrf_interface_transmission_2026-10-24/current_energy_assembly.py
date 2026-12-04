"""Combine toroidal and poloidal energy on all saved currents.

The original low-degree current term is the free particular field; its
image is supplied by the original trace arrays in magnetic_forms. Above
that cutoff each added Gram already includes the current's image.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from lower_work_fields import digest
from magnetic_fields import read_form


def main():
    """Check the trial and harmonic coverage before assembly."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--toroidal", type=Path, required=True)
    parser.add_argument("--poloidal-bands", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Use a fresh output.")
    base = json.loads(args.base.with_suffix(".json").read_text())
    provenance = {
        str(args.base): digest(args.base),
        str(args.base.with_suffix(".json")): digest(args.base.with_suffix(".json")),
        str(Path(__file__)): digest(Path(__file__)),
    }
    if provenance[str(args.base)] != base["sha256"]:
        parser.error("Changed base current field.")
    with np.load(args.base) as d:
        pol = d["current_poloidal_energy"]
        last = int(d["bands"][-1, 1])
    tor, _ = read_form(args.toroidal, base, provenance)
    tor = tor["current_toroidal_energy"]
    tail = np.zeros_like(pol)
    for path in args.poloidal_bands:
        data, report = read_form(path, base, provenance)
        lo, hi = report["rule"][:2]
        if (
            lo != last + 1
            or hi < lo
            or data["current_with_image"].shape != pol.shape
            or tor.shape != pol.shape
        ):
            parser.error(
                "Bands must cover consecutive degrees above the base field on all currents."
            )
        last = hi
        tail += data["current_with_image"]
    # Keep the source references to synthesize the original
    # resolved traces. Do not label the energy-only bands as trace data.
    sources = base["options"]["sources"]
    for name in sources:
        provenance[name] = base["provenance"][name]
    np.savez_compressed(
        args.output,
        current_energy=tor + pol + tail,
        current_poloidal_energy=pol,
        current_toroidal_energy=tor,
        current_with_image_tail=tail,
    )
    args.output.with_suffix(".json").write_text(
        json.dumps(
            dict(
                scope=__doc__,
                reference_sha256=base["reference_sha256"],
                geometry_sha256=base["geometry_sha256"],
                options=dict(
                    sources=sources,
                    base=str(args.base),
                    toroidal=str(args.toroidal),
                    poloidal_bands=[str(p) for p in args.poloidal_bands],
                ),
                highest_current_energy_degree=last,
                provenance=provenance,
                sha256=digest(args.output),
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
