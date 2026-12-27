"""Cold line-tied toroidal frequencies with both lower legs loaded.

Use the PLASMON comparison from boris_resonance. Only the mass
along the leg changes. No fit to the three published frequencies.
"""

import json
from pathlib import Path

import numpy as np
from scipy.constants import c, mu_0

from experiments.gap_native.boris_igrf import RE, RI, _leg
from experiments.gap_native.boris_resonance import OBSERVED_MHZ, fundamental, traced
from experiments.gap_native.lower_density import mass_density
from pynamit import InputPreparation
from pynamit.geomagnetism.igrf_trace import IGRFTraceField
from pynamit.simulation.electrodynamics.gap_tubes import traced_tube_chart


def frequencies(chart, L, cells):
    """Return mHz at every longitude for the two analytic profiles."""
    columns = len(chart["phi"])
    r0 = RI / RE
    tau = np.full(columns, np.sqrt(1 - r0 / L))
    derivative = np.column_stack((r0 / (2 * tau * L**2), np.zeros(columns)))
    compliance = []
    inertia = {"day": [], "night": []}
    for side in (1, -1):
        leg = _leg(dict(chart, r0=1.0), side, tau, derivative, cells)
        metric = leg["metric"][..., 0, 0]
        dl = leg["length"] / cells
        value = dl / metric
        compliance.append((0.5 * (value[:, 1:] + value[:, :-1]))[:, ::-side])
        for case, blocks in inertia.items():
            rho = mass_density(L, leg["radius"] / RE, case=case)
            M = dl * metric * (mu_0 * rho / leg["B"] ** 2 + 1 / c**2)
            M[:, 0] *= 0.5
            blocks.append(M[:, ::-side])

    # Only free nodes carry inertia. Include both half weights
    # at the apex and keep both final springs to the fixed ends.
    C = np.concatenate(compliance, axis=1)
    values = {}
    for case, (north, south) in inertia.items():
        mass = np.column_stack((north[:, 1:-1], north[:, -1] + south[:, 0], south[:, 1:-1]))
        values[case] = np.array(
            [fundamental(x[1:-1], m, x[[0, -1]]) for x, m in zip(C, mass, strict=True)]
        )
    return values


def study():
    """Use identical shell radii, longitude samples and field epoch."""
    inputs = InputPreparation(
        Nmax=3, Mmax=3, Ncs=4, RI=RI, RM=4 * RE, main_field_kind="igrf", main_field_epoch=2010.0
    )
    field = IGRFTraceField(inputs.main_field, RI)
    chart = traced_tube_chart(field, RI, np.arange(48) * 7.5)
    result = {}
    for L, observed in OBSERVED_MHZ.items():
        row = {"observed_mHz": observed}
        prev = {}
        for n in [384, 768, 1536]:
            data = frequencies(chart, L, n)
            # Repeat the earlier massless leg solve at this resolution.
            C, mass, ends = traced(chart, L, 1.5, n)
            inertia = mass[..., 0] / c**2 + mass[..., 1]
            data["empty"] = np.array([fundamental(*x) for x in zip(C, inertia, ends, strict=True)])
            for case, f in data.items():
                info = {
                    "min_med_max_mHz": np.percentile(f, [0, 50, 100]).tolist(),
                    "median_change_percent": 100 * (np.median(f) / np.median(data["empty"]) - 1),
                }
                if prev:
                    info["max_relative_refinement"] = float(np.max(abs(prev[case] / f - 1)))
                row[f"{case}_{n}"] = info
            prev = data
        result[L] = row
    return result


if __name__ == "__main__":
    folder = Path(__file__).resolve().parents[2] / "output/gap-lower-inertia-2026-12-27"
    folder.mkdir(exist_ok=True, parents=True)
    (folder / "resonance.json").write_text(json.dumps(study(), indent=2, allow_nan=False) + "\n")
