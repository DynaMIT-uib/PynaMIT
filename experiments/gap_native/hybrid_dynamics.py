"""Hybrid toroidal pairing in the full model on a deformed dipole.

The reviewer's decisive intermediate test. The field is a centered
dipole plus an axial octupole (north-south symmetric), with traced
geometry (``TracedMainField``). Its shells are axisymmetric, so the
exact pairing applies on them and serves as the reference for the
pairing by subtraction (centered-dipole reference shells). H is
assembled with each toroidal part on the same radial rule; compared:
the relative energy over all circuit combinations (and the item
composition of the worst one), positive definiteness, the slowest
decay time, the instantaneous current response to an external jump
(Delta y, in the energy norm of the exact H) and band RMS changes of
driven responses (neutral wind and external field; ionospheric load
only). The residual radial field of the jump is no diagnostic: the
jump conserves every linkage, so it vanishes over the caps in both
models.

Run from the repository root::

    export PYTHONPATH=src:../kompe/src
    python -m experiments.gap_native.hybrid_dynamics [16 32] [degree=80]
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
from kompe.constants import EARTH_RADIUS_M, MU0

from experiments.gap_native import operators as O
from pynamit.geomagnetism import MainField
from pynamit.geomagnetism.field_lines import TracedMainField
from pynamit.simulation.electrodynamics.gap_inductance import (
    gap_cap_footprints,
    gap_shell_quadrature,
    shell_current_pairing,
    shell_current_pairing_by_subtraction,
)

RESULTS = Path(__file__).parent / "results" / "hybrid_dynamics_2026-12-11.json"
OCTUPOLE = 0.10  # octupole relative to the dipole at the surface


class Octupole:
    """Centered dipole plus an axial octupole; the rest delegated."""

    def __init__(self, ratio=OCTUPOLE):
        self.base = MainField(kind="dipole", epoch=2020, B0=O.BE)
        self.ratio = ratio

    def __getattr__(self, name):
        """Delegate to the dipole."""
        return getattr(self.__dict__["base"], name)

    def _extra(self, radius, theta):
        """Return the octupole's (B_r, B_theta) in tesla.

        From the internal potential a (a/r)^4 g P_3(cos theta):
        B_r = 4 (a/r)^5 g P_3 and B_theta = -(a/r)^5 g dP_3/dtheta.
        """
        t = np.deg2rad(np.asarray(theta, dtype=float))
        c, s = np.cos(t), np.sin(t)
        scale = O.BE * self.ratio * (EARTH_RADIUS_M / np.asarray(radius, dtype=float)) ** 5
        return 2.0 * scale * (5 * c**3 - 3 * c), 1.5 * scale * (5 * c**2 - 1) * s

    def field_components(self, r, theta, phi):
        """Return the dipole's components plus the octupole's."""
        Br, Bt, Bp = self.base.field_components(r, theta, phi)
        extra = self._extra(r, theta)
        return Br + extra[0], Bt + extra[1], Bp

    def evaluate(self, grid, radius):
        """Return the field on a grid, dipole plus octupole."""
        B = np.array(self.base.evaluate(grid, radius), dtype=float)
        extra = self._extra(radius, grid.theta)
        return np.stack((B[0] + extra[0], B[1] + extra[1], B[2]))


def toroidal_parts(system, reference, longitudes, cap_count=56, closed_count=48):
    """Return exact and hybrid toroidal inductances (radial rule)."""
    field, items, outer = system["field"], system["items"], system["outer_radius"]
    rule = system["inductance"]["radial_rule"]
    caps = gap_cap_footprints(field, items, O.RI, outer, cap_count, longitudes)
    base = gap_cap_footprints(reference, items, O.RI, outer, cap_count, longitudes)
    exact, hybrid = 0.0, 0.0
    for radius, weight in zip(rule["radius"], rule["weight"], strict=True):
        parts, sheets = gap_shell_quadrature(field, items, O.RI, outer, radius, caps, closed_count)
        ref_parts, ref_sheets = gap_shell_quadrature(
            reference, items, O.RI, outer, radius, base, closed_count
        )
        exact = exact + MU0 * weight * shell_current_pairing(parts, sheets, radius)
        pairing = shell_current_pairing_by_subtraction(
            parts, sheets, ref_parts, ref_sheets, radius
        )
        hybrid = hybrid + MU0 * weight * pairing
    return exact, hybrid


def compare(system, exact, hybrid):
    """Return energy, mode, shielding and response differences."""
    n, Q = len(system["items"]), system["Q"]

    def with_toroidal(toroidal):
        change = np.zeros((Q.shape[0], Q.shape[0]))
        change[:n, :n] = toroidal - system["inductance"]["toroidal"]
        return system["H"] + Q.T @ change @ Q

    H_e, H_h = with_toroidal(exact), with_toroidal(hybrid)
    io = O.ionospheric_load(system, (5.0, 8.0), (5.0, 8.0))
    D = io["D"]
    masks = O.bands(system)
    band = masks["closed"] | masks["caps"]
    e = O.external_field(system, 1.0e-8, travelling=False)
    wind_E, wind_s = O.neutral_wind(system, 100.0)
    drivers = {
        "neutral wind": (wind_s, wind_E, None),
        "external": (np.zeros(Q.shape[1]), None, O.external_field(system, 1.0e-8)),
    }

    def observe(H):
        local = dict(system, H=H)
        rates = np.linalg.eigvals(np.linalg.solve(H, D)).real
        jump = -np.linalg.solve(H, system["F"] @ e)
        fields = {}
        for name, (forcing, wind, external) in drivers.items():
            for period in (30.0, 120.0, 600.0):
                y = O.respond(local, D, 2 * np.pi / period, forcing, external)
                fields[(name, period)] = O.fields(local, io, y, wind, external)
        return 1.0 / rates.min(), jump, fields

    reference, trial = observe(H_e), observe(H_h)
    values, vectors = np.linalg.eig(np.linalg.solve(H_e, H_h))
    energy = values.real - 1.0
    # The combination with the largest energy error, in raw items: its
    # energy shares by item and the toroidal fraction of its energy.
    worst = np.real(vectors[:, np.argmax(np.abs(energy))])
    raw = Q @ worst
    share = raw**2 * np.diag(Q @ H_e @ Q.T)
    share = share / share.sum()
    top = np.argsort(share)[::-1][:6]
    items = system["items"] + [("equivalent", k, 0, "") for k in range(Q.shape[0] - n)]
    composition = {str(items[k]): float(share[k]) for k in top}
    toroidal = np.zeros((Q.shape[0], Q.shape[0]))
    toroidal[:n, :n] = exact
    toroidal_share = float(worst @ (Q.T @ toroidal @ Q) @ worst / (worst @ H_e @ worst))
    scaling = 1.0 / np.sqrt(np.diag(H_e))
    jump_error = trial[1] - reference[1]
    jump_error = np.sqrt(jump_error @ H_e @ jump_error / (reference[1] @ H_e @ reference[1]))
    out = {
        "largest entry": float(np.max(np.abs(H_h - H_e)) / np.max(np.abs(H_e))),
        "Jacobi-scaled": float(np.max(np.abs(scaling[:, None] * (H_h - H_e) * scaling[None, :]))),
        "energy error min": float(energy.min()),
        "energy error max": float(energy.max()),
        "smallest eigenvalue, scaled": float(
            np.linalg.eigvalsh(scaling[:, None] * H_h * scaling[None, :]).min()
        ),
        "slowest time": float(trial[0] / reference[0] - 1.0),
        "external jump, Delta y": float(jump_error),
        "worst combination, toroidal share of its energy": toroidal_share,
        "stored against exact": float(
            np.max(np.abs(exact - system["inductance"]["toroidal"]))
            / np.max(np.abs(system["inductance"]["toroidal"]))
        ),
    }
    out["worst combination, energy shares"] = composition
    for (name, period), value in trial[2].items():
        ref = reference[2][(name, period)]
        for q in ("E", "br"):
            size = O.band_rms(system, ref[q], band)
            out[f"{name} {period:.0f} s {q}"] = O.band_rms(system, value[q] - ref[q], band) / size
    return out


def main(argv=()):
    """Run the comparison per longitude count and print it.

    Arguments: longitude counts, and ``degree=N`` for the harmonic
    degree of the model (80 by default).
    """
    degree = next((int(a.split("=")[1]) for a in argv if a.startswith("degree=")), 80)
    counts = tuple(int(a) for a in argv if "=" not in a) or (16, 32)
    # Steps of 1 % of the radius: the shell-tangent closed lines nearest
    # tangency rise less than a metre above their shell.
    field = TracedMainField(Octupole(), O.RI, step=1e-2)
    reference = MainField(kind="dipole", epoch=2020, B0=O.BE)
    clock = time.perf_counter()
    system = O.build(field=field, degree=degree)
    print(f"model built in {time.perf_counter() - clock:.0f} s", flush=True)
    out = {}
    for count in counts:
        clock = time.perf_counter()
        exact, hybrid = toroidal_parts(system, reference, count)
        row = compare(system, exact, hybrid)
        row["seconds"] = time.perf_counter() - clock
        out[str(count)] = row
        cells = ", ".join(
            f"{k} {v:.1e}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()
        )
        print(f"{count} longitudes: {cells}", flush=True)
    RESULTS.write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    main(sys.argv[1:])
