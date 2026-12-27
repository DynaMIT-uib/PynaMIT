"""Separate the cap pole, finite current and separatrix sheets.

Use the existing work equations and rim identity. Attribute changes
of the wind current to the original magnetic integrals including all
cross terms. Currents in the four groups separately need not balance.
"""

import json
import sys
from pathlib import Path

import numpy as np
from kompe import SHBasis
from kompe.constants import EARTH_RADIUS_M, MU0
from numpy.polynomial import legendre
from scipy.linalg import solve

from experiments.gap_native import common_pole as P
from experiments.gap_native import order_study as S
from experiments.gap_native import rim_identity as R
from experiments.gap_native.igrf_pairing import RI, RM, fields
from experiments.gap_native.rim_dipole import OMEGA
from pynamit.simulation.electrodynamics import gap_inductance as G

GROUPS = ("pole", "regular", "line", "closed")


def separate(fac, p, c):
    """Write each cap numerator as a + z q and keep both sheets.

    Return columns in the original item basis so that the same
    Green operator can act on each one. Each longitude phase has
    the common factor (1-z²)^(m/2) on both cap profiles.
    """
    basis = P.cap_coordinates(p, c)
    phases = fac.reshape(-1, len(basis))
    coeff = solve(basis, phases.T).T
    parts = np.zeros((*phases.shape, len(GROUPS)), dtype=fac.dtype)
    parts[:, :c, 3] = phases[:, :c]
    parts[:, -2:, 2] = phases[:, -2:]
    for first in (c, c + p + 1):
        regular = slice(first + 1, first + p + 1)
        parts[:, first, 0] = coeff[:, first]
        parts[:, :, 1] += coeff[:, regular] @ basis[:, regular].T
    return parts.reshape(len(fac), -1), coeff


def band_currents(field, heights, longitude, coeff, p, c):
    """Integrate the outward pole and finite currents in A/rad.

    The factor z in the magnetic flux cancels the inverse z
    exactly. Keep the first term and the polynomial remainder
    separate even for an arbitrarily thin band.
    """
    scale = RM + field.apex.RE * 1e3 - EARTH_RADIUS_M
    t, w = G._unit_gauss(24)
    end = np.sqrt(heights / (scale + heights))
    z = end[:, None] * t
    h = scale * z**2 / (1 - z**2)
    _, flux = G.apex_surface(
        field, RM + np.repeat(h.ravel(), len(longitude)), np.tile(np.rad2deg(longitude), z.size)
    )
    weight = 2 * scale * end[:, None] * w / (1 - z**2) ** 2
    measure = weight[:, :, None] * flux.reshape(*z.shape, -1)
    modes = legendre.legvander(2 * z - 1, p - 1) * np.sqrt(2 * np.arange(p) + 1)
    values = np.zeros((2, len(heights), 2, len(longitude)), complex)
    for j, phase in enumerate(coeff):
        m = (j + 1) // 2
        angle = np.sin if j and j % 2 == 0 else np.cos
        angular = (1 - z**2)[:, :, None] ** (m / 2) * angle(m * longitude)
        for leg, first in enumerate((c + p + 1, c)):
            area = (-1) ** leg * measure * angular
            q = modes @ phase[first + 1 : first + 1 + p]
            values[0, :, leg] += area.sum(axis=1) * phase[first]
            values[1, :, leg] += np.einsum("htj,ht->hj", area, z * q)
    return values


def response(D, force, trace, omega, rhs=None):
    """Solve the constrained work equations for several loads.

    The columns of rhs are changes of magnetic forcing from
    individual sources. Use the same trace condition for each.
    """
    A = D + 1j * omega * trace["H"]
    modes = R.longitude_modes(trace["longitude"], 6)
    voltage = trace["prediction"][0]
    if omega < 0:
        voltage = voltage.conj()
    C = (modes @ (trace["direct"] - voltage)).reshape(-1, len(D))
    scale = np.sqrt(D.diagonal())
    loads = force[:, None] if rhs is None else np.column_stack((force, rhs))
    _, x, _ = R.solve_wind(A / np.outer(scale, scale), loads / scale[:, None], C / scale)
    return x / scale[:, None]


def lower_panels(base, n, count):
    """Localize the change in the magnetic trace at the ionosphere."""
    rule = G.gap_radial_rule(RI, RM, 16, nodes_per_piece=count)
    subtotal = []
    for i, (r, w) in enumerate(zip(rule["radius"], rule["weight"], strict=True)):
        source = np.load(base / f"source-{i}.npy")
        if i % count == 0:
            subtotal.append(np.zeros_like(source))
        subtotal[-1] += source * (MU0 * w * r * (RI / r) ** n / (2 * n + 1))
    return np.stack(subtotal)


def magnetic_change(start, end, count):
    """Separate the two volume terms and their sheet couplings."""
    T = np.load(end / "toroidal.npy") - np.load(start / "toroidal.npy")
    V = np.load(end / "magnetic-16.npy") - np.load(start / "magnetic-16.npy") - T
    with np.load(start / "traces.npz") as old, np.load(end / "traces.npz") as new:
        inner = new["inner"] - old["inner"]
        outer = new["outer"] - old["outer"]
    n = SHBasis(16, 16).n
    with np.load(start / "load-12-48.npz") as load:
        upper = RM**2 * (outer @ load["moment"].T)
    weight = RI**2 * 4 * np.pi * n * (n + 1) / (2 * n + 1)
    lower = inner * weight
    panels = lower_panels(end, n, count + 4) - lower_panels(start, n, count)
    panels *= weight
    return T, V, upper, lower, panels


def magnetic_loads(Q, x, parts, T, V, upper, lower, panels):
    """Apply the changes in H to the separated current sources."""
    nf = Q.shape[1]
    sources = {}
    for label, work in (("toroidal", T), ("poloidal", V)):
        values = Q.T @ (work @ parts)
        for name, value in zip(GROUPS, values.T, strict=True):
            sources[f"{label}_{name}"] = np.r_[value, np.zeros(len(x) - nf)]
    # Retain both orientations of each mutual term.
    fac = parts.sum(axis=1)
    sources["upper"] = np.r_[Q.T @ ((upper + upper.T) @ fac), np.zeros(len(x) - nf)]
    sources["lower"] = np.r_[Q.T @ (lower @ x[nf:]), lower.T @ fac]
    count = len(sources)
    for i, panel in enumerate(panels):
        sources[f"panel_{i}"] = np.r_[Q.T @ (panel @ x[nf:]), panel.T @ fac]
    return sources, count


def compare(earlier, later, lower, output, count):
    """Resolve the change of the first kilometre in apex height.

    For the change of the toroidal matrix T, the exact forcing
    on the finer equations is -i omega (T_new - T_old) x_old.
    All remaining changes are poloidal, including the traces.
    """
    with np.load(lower / "reduced.npz") as data:
        D, f = data["D"], data["f"]
    with np.load(earlier[0] / "maps.npz") as data:
        Q = S.balanced(data["net"])
    nf = Q.shape[1]
    with np.load(later[0] / "maps.npz") as data:
        np.testing.assert_array_equal(Q, S.balanced(data["net"]))
    change = magnetic_change(earlier[1], later[1], count)
    field, _ = fields(fixed_igrf=True)
    with np.load(earlier[0] / "trace.npz") as old, np.load(later[0] / "trace.npz") as new:
        bands = new["bands"]
        np.testing.assert_array_equal(bands, old["bands"])
        reports = []
        delta = new["H"] - old["H"]
        for omega in OMEGA:
            x = response(D, f, old, omega)[:, 0]
            fac = Q @ x[:nf]
            parts, coefficients = separate(fac, 28, 8)
            sources, whole = magnetic_loads(Q, x, parts, *change)
            loads = np.column_stack(list(sources.values()))
            states = response(D, f, new, omega, -1j * omega * loads)
            y = states[:, 0]
            difference = y - x
            terms = dict(zip(sources, states[:, 1:].T, strict=True))
            terms["toroidal"] = sum(terms[f"toroidal_{k}"] for k in GROUPS)
            terms["poloidal_volume"] = sum(terms[f"poloidal_{k}"] for k in GROUPS)
            terms["poloidal"] = terms["poloidal_volume"] + terms["upper"] + terms["lower"]
            terms["trace"] = difference - terms["toroidal"] - terms["poloidal"]
            terms["full"] = difference
            result = {}
            for key, value in terms.items():
                band = R.longitude_rms(bands @ value) / R.longitude_rms(bands @ y)
                result[key] = band.tolist()
            pole, regular = band_currents(
                field, old["heights"], old["longitude"], coefficients, 28, 8
            )
            direct = bands @ x
            result["bands_A_rad"] = {
                "pole": R.longitude_rms(pole).tolist(),
                "regular": R.longitude_rms(regular).tolist(),
                "total": R.longitude_rms(direct).tolist(),
                "relative_error": (
                    R.longitude_rms(pole + regular - direct) / R.longitude_rms(direct)
                ).tolist(),
            }
            result["reconstruction"] = np.linalg.norm(parts.sum(axis=1) - fac) / np.linalg.norm(
                fac
            )
            target = delta @ x
            result["load_error"] = np.linalg.norm(
                loads[:, :whole].sum(axis=1) - target
            ) / np.linalg.norm(target)
            result["panel_error"] = np.linalg.norm(
                loads[:, whole:].sum(axis=1) - sources["lower"]
            ) / np.linalg.norm(sources["lower"])
            reports.append(result)
            print([(key, max(result[key][-1])) for key in terms])
    output.with_suffix(".json").write_text(json.dumps(reports, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    start, a, end, b, lower, output = map(Path, sys.argv[1:7])
    compare((start, a), (end, b), lower, output, int(sys.argv[7]))
