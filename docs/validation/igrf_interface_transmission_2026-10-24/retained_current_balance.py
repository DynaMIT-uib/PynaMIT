"""Compare measured closed-current Faraday work on a re-solved history.

The electric and toroidal terms have no poloidal cutoff. Keep them
fixed while summing independent poloidal observations through each
degree. Report the electric and magnetic discrepancies separately.
All signs below orient the current from leg 1 to leg 0 in the gap.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from lower_work_fields import digest


def main():
    """Require one trajectory and one spatial current before summing."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("matrix", "electric", "toroidal", "poloidal", "previous", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output.")
    records = {n: json.loads(p.read_text()) for n, p in vars(args).items() if n != "output"}
    times = records["matrix"]["times"]
    test = records["matrix"]["test"]
    history = records["matrix"]["history_sha256"]
    for name, r in records.items():
        # Coefficients define the test exactly. Integrated lobe fluxes
        # are diagnostics and may differ in the last bit across BLASes.
        if any(
            r["test"][k] != test[k]
            for k in ("radial_legendre", "fejer_order", "longitude", "projection_sha256")
        ):
            parser.error(f"Different physical current in {name}.")
        if name != "previous" and (r["history_sha256"] != history or r["times"] != times):
            parser.error(f"Different states/rates in {name}.")
    if records["previous"]["times_s"] != times:
        parser.error("Compare identical sample times.")
    rows = records["matrix"]["work_V"]
    E = -np.array(records["electric"]["electric_V"])
    T = -np.array(records["toroidal"]["toroidal_V"])
    P = -np.array(records["poloidal"]["action_by_degree_V"])
    E0, M0 = -np.array(rows["electric"]), -np.array(rows["magnetic"])
    part = np.cumsum(P.sum(axis=1), axis=0)
    M = T + part[-1]
    old = np.array(records["previous"]["direct_signed_residual_V"])
    result = dict(
        scope=__doc__,
        history_sha256=history,
        times_s=times,
        test=test,
        assembly_electric_V=E0,
        assembly_magnetic_V=M0,
        independent_sheet_electric_V=E,
        independent_magnetic_V=M,
        electric_minus_assembled_V=E - E0,
        magnetic_minus_assembled_V=M - M0,
        toroidal_minus_assembled_V=T + rows["toroidal"],
        direct_signed_residual_V=E + M,
        residual_percent_of_abs_electric=100 * (E + M) / abs(E),
        previous_history_sha256=records["previous"]["history_sha256"],
        previous_signed_residual_V=old,
        residual_by_poloidal_cutoff_V={
            degree: E + T + part[degree]
            for degree in (96, 128, 192, 256, 320, 352, 368, 384)
            if degree < len(P)
        },
        poloidal_rule=records["poloidal"]["rule"],
        toroidal_rule=records["toroidal"]["rule"],
        electric_rule=records["electric"]["rule"],
        input_sha256={str(p): digest(p) for n, p in vars(args).items() if n != "output"},
        full_model_accepted=False,
    )
    args.output.write_text(
        json.dumps(result, default=lambda a: a.tolist(), indent=2, allow_nan=False) + "\n"
    )
    print("Faraday residual (mV)", 1000 * (E + M), flush=True)


if __name__ == "__main__":
    main()
