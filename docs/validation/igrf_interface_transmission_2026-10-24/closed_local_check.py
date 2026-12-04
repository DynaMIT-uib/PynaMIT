"""Compare equal-size FAC spaces on identical field lines.

Voltage is the global surface Hodge scalar, with no imposed conjugate
equality. Compare both pulled-back E components, not only a voltage
moment or the best ring. Direct Green holdouts reevaluate the current
loads independently of both the work-mesh interpolation and Poisson
source assembly. Nothing in this observer alters either equilibrium.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from closed_hodge_check import (
    UNIT,
    chart_samples,
    closed_voltage_check,
    endpoints,
    interpolate_chart,
    surface_poisson,
)
from closed_local_sources import direct_closed_gradients
from lower_work_fields import digest
from scipy.signal import resample
from scripts.tools.check_igrf_source_solve import boundary_electric
from sources import boundary_values
from steady_check import OUTER, igrf_snapshot, read_steady
from steady_mapping_spectrum import endpoint_tables


def ring_electric_fields(surface, paths, samples):
    """Interpolate total work fields separately at each closed foot."""
    fields = []
    for leg, (table, _, _) in enumerate(paths):
        take = (surface["region"][0] == 0) & (surface["leg"][0] == leg)
        a = surface["labels"][0, take, 0]
        E = interpolate_chart(
            a,
            surface["electric"][:, take].swapaxes(0, 1),
            table["labels"][:1, 0],
            "closed",
            surface["panels"],
            12,
        )[0]
        fields.append(resample(E, samples, axis=0))
    return np.stack(fields)


def main():
    """Measure the voltage and slopes at three preselected rings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--rule", nargs=4, type=int, required=True)
    parser.add_argument("--green-checks", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Preserve earlier reports; use a fresh output.")
    meta = json.loads((args.run / "results.json").read_text())
    for name in ("surface", "states"):
        if digest(args.run / (name + ".npz")) != meta[name + "_sha256"]:
            parser.error("Changed coupled comparison.")
    with np.load(args.run / "surface.npz") as z:
        surface = dict(z)
    with np.load(args.run / "states.npz") as z:
        states, columns = z["states"], z["columns"]
    surface["panels"] = surface["labels"].shape[1] // (4 * meta["work_rule"]["lower_order"])
    h, geometry, ref = read_steady(Path(meta["steady"]))
    if ref["sha256"] != meta["reference_sha256"]:
        parser.error("Changed reference solve.")
    k, m, nv, order = args.rule
    samples = chart_samples(surface, geometry, k, nv, order, 12)
    coeff = surface_poisson(samples, k, m, nv, source="electric")
    _, summary = closed_voltage_check(coeff, geometry, k, m, nv, order)
    field = igrf_snapshot()
    retained = states.copy()
    retained[columns, 1:] = 0
    v = 2 * np.pi * np.arange(256) / 256

    def rms(x):
        return np.sqrt(np.mean(x * x, axis=0)).tolist()

    records, arrays = [], {}
    for ring, offset in enumerate((-0.25, -0.075, -0.0125)):
        u = OUTER + offset
        src = endpoints(coeff, geometry, u, v, k, m)
        paths = endpoint_tables(geometry, u, v, cap_leg=1)
        fields = ring_electric_fields(surface, paths, len(v))
        observed = [
            UNIT * (np.stack((du, dv), axis=1) @ E)
            for (_, du, dv), E in zip(paths, fields, strict=True)
        ]
        delta = observed[0] - observed[1]
        cf, df = (src[key][0] - src[key][1] for key in ("cf", "df"))
        voltage = src["voltage"][0] - src["voltage"][1]
        record = dict(
            apex_offset=offset,
            voltage_rms_V=rms(voltage),
            slope_rms=rms(delta),
            cf_slope_rms=rms(cf),
            df_slope_rms=rms(df),
            hodge_remainder_rms=rms(cf + df - delta),
        )
        arrays.update({f"ring{ring}_{key}": val for key, val in src.items()})
        arrays[f"ring{ring}_total"] = np.stack(observed)
        if args.green_checks:
            # Odd indices are halfway between original work longitudes.
            indices = 2 * (np.arange(12) * 128 // 12) + 5

            def direct(index, paths=paths):
                pair = []
                for table, du, dv in paths:
                    t = {key: value[index : index + 1] for key, value in table.items()}
                    _, E, _ = boundary_values(
                        h,
                        geometry,
                        field,
                        t,
                        lower=True,
                        source_order=32,
                        cap_m=int(h["cap_longitude_degree"]),
                        amplitudes=retained,
                    )
                    gradients = direct_closed_gradients(
                        geometry, t, 40, int(h["current_longitude_degree"])
                    )
                    poly, local = np.split(gradients, 2, axis=-1)
                    new = np.stack(
                        [(local if j != 2 else poly) @ states[columns, j] for j in (1, 2, 3)],
                        axis=-1,
                    )
                    E[..., 1:] += boundary_electric(field, t["points"], new, sheet_current=new)[1]
                    pair.append(UNIT * (np.stack((du[index], dv[index])) @ E[0]))
                return pair

            with ThreadPoolExecutor(max_workers=4) as pool:
                exact = np.array(list(pool.map(direct, indices))).swapaxes(0, 1)
            arrays[f"ring{ring}_green"] = exact
            arrays["green_indices"] = indices
            diff = exact[0] - exact[1] - delta[indices]
            record["green_minus_interpolated_rms"] = rms(diff)
            record["green_endpoint_disagreement_rms"] = [
                rms(x - y[indices]) for x, y in zip(exact, observed, strict=True)
            ]
        records.append(record)
        print(
            "Ring",
            offset,
            "voltage RMS mV",
            1000 * np.array(record["voltage_rms_V"]),
            "slope RMS",
            np.array(record["slope_rms"])[0],
            flush=True,
        )
    np.savez_compressed(args.output.with_suffix(".npz"), coefficients=coeff, **arrays)
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                cases=meta["cases"],
                rule=args.rule,
                reference_sha256=meta["reference_sha256"],
                surface_sha256=meta["surface_sha256"],
                states_sha256=meta["states_sha256"],
                closed_voltage=summary,
                rings=records,
                full_model_accepted=False,
                executed_source=Path(__file__).read_text(),
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
