"""Cold toroidal field-line resonance check in the PLASMON L range.

Compare with the approximate daytime frequencies in Lichtenberger
et al. (2013), Fig. 4, doi:10.1051/swsc/2013045. Treat these as
fundamental modes for this check. No parameter is fit to these data.
This is a single-line test of the inertia and magnetic stiffness,
with perfectly conducting ends and a massless lower gap.
"""

import json
from pathlib import Path

import numpy as np
from scipy.constants import c, mu_0
from scipy.linalg import eigh_tridiagonal

from experiments.gap_native.boris_density import mass_density
from experiments.gap_native.boris_igrf import RE, RI, _leg
from pynamit import InputPreparation
from pynamit.geomagnetism.igrf_trace import IGRFTraceField
from pynamit.simulation.electrodynamics.gap_tubes import traced_tube_chart

OBSERVED_MHZ = {2.4: 25.0, 3.2: 15.0, 3.7: 10.0}


def fundamental(compliance, inertia, ends):
    """Return the lowest frequency in mHz, with massless end spans.

    Each segment contributes compliance integral dl/M and each node
    inertia integral M dl/a². The common 1/mu_0 factor cancels.
    """
    if np.any(inertia <= 0) or np.any(compliance <= 0) or np.any(ends <= 0):
        raise ValueError("Use positive segment, terminal and inertia weights.")
    spring = 1 / compliance
    diag = np.r_[1 / ends[0], spring] + np.r_[spring, 1 / ends[1]]
    off = -spring / np.sqrt(inertia[:-1] * inertia[1:])
    w2 = eigh_tridiagonal(diag / inertia, off, eigvals_only=True, select="i", select_range=(0, 0))[
        0
    ]
    return 1e3 * np.sqrt(w2) / (2 * np.pi)


def dipole(L, rc, light_speed, ion_mass, cells=512):
    """Solve in u = sin(magnetic latitude) with uniform stiffness.

    Dimensionless L and rc are in Earth radii. The equatorial
    dipole field at one Earth radius is 31.2 microtesla. Setting
    ion_mass=0 gives an upper bound within this model.
    """
    a = np.sqrt(1 - rc / L)
    b = np.sqrt(1 - RI / (RE * L))
    u = np.linspace(-a, a, cells + 1)
    h = 2 * a / cells
    r = L * (1 - u**2)
    rho = ion_mass * mass_density(L, np.maximum(r, rc))
    mass = (
        (L * RE) ** 2 * h * (mu_0 * rho * r**6 / (3.12e-5) ** 2 + (1 + 3 * u**2) / light_speed**2)
    )
    mass[[0, -1]] *= 0.5
    return fundamental(np.full(cells, h), mass, np.full(2, b - a))


def traced(chart, L, rc, cells):
    """Project onto a meridional voltage gradient at each longitude.

    Use the same line coefficients as the coupled study. Keep
    both static end compliances to the conducting shell even when
    the inertia below the cut is omitted.
    """
    columns = len(chart["phi"])

    def legs(r):
        tau = np.full(columns, np.sqrt(1 - r / L))
        derivative = np.column_stack((r / (2 * tau * L**2), np.zeros(columns)))
        return [
            _leg(dict(chart, r0=r * RE / RI), side, tau, derivative, cells) for side in [1, -1]
        ]

    def compliance(part):
        dz = part["length"] / part["metric"][..., 0, 0] / cells
        return (dz[:, 1:] + dz[:, :-1]) / 2

    arc = legs(rc)
    ends = np.stack(
        [
            compliance(full).sum(axis=1) - compliance(upper).sum(axis=1)
            for full, upper in zip(legs(RI / RE), arc, strict=True)
        ],
        axis=-1,
    )
    stiffness = np.column_stack((compliance(arc[0])[:, ::-1], compliance(arc[1])))
    mass = []
    for side, part in zip((1, -1), arc, strict=True):
        r = part["radius"] / RE
        rho = mass_density(L, np.maximum(r, rc))
        plasma = mu_0 * rho / part["B"] ** 2
        ds = part["length"] * part["metric"][..., 0, 0] / cells
        ds[:, [0, -1]] *= 0.5
        mass.append(np.stack((ds, ds * plasma), axis=-1)[:, ::-side])
    m = np.concatenate((mass[0], mass[1][:, 1:]), axis=1)
    m[:, cells] += mass[1][:, 0]
    return stiffness, m, ends


def study():
    """Compare three published L shells with a 2010 IGRF ring."""
    inputs = InputPreparation(
        Nmax=3, Mmax=3, Ncs=4, RI=RI, RM=4 * RE, main_field_kind="igrf", main_field_epoch=2010.0
    )
    field = IGRFTraceField(inputs.main_field, RI)
    chart = traced_tube_chart(field, RI, np.arange(48) * 7.5)
    result = {}
    for L, observed in OBSERVED_MHZ.items():
        case = {"observed_mHz": observed}
        for rc, cells in [(1.5, 96), (1.5, 192), (1.32, 192)]:
            compliance, mass, ends = traced(chart, L, rc, cells)
            report = {}
            for name, v, ions in [
                ("ceiling", 1e6, 0),
                ("limited", 1e6, 1),
                ("physical", c, 1),
                ("heavy", c, 2),
            ]:
                inertia = mass[..., 0] / v**2 + mass[..., 1] * ions
                f = np.array(
                    [fundamental(*row) for row in zip(compliance, inertia, ends, strict=True)]
                )
                report[name] = dict(
                    dipole=dipole(L, rc, v, ions),
                    igrf_min_med_max=np.percentile(f, [0, 50, 100]).tolist(),
                )
            case[f"rc{rc}_cells{cells}"] = report
        result[L] = case
    return result


if __name__ == "__main__":
    folder = Path(__file__).resolve().parents[2] / "output/gap-boris-igrf-2026-12-26"
    folder.mkdir(exist_ok=True, parents=True)
    (folder / "resonance.json").write_text(json.dumps(study(), indent=2, allow_nan=False) + "\n")
