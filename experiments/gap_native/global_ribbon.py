"""All-space dipole ribbon inductance from the radial Green function.

Fix the meridional return at RC. A second, movable sphere splits
the particular magnetic field H_p into two disjoint curls with
opposite sheet currents on the split. Each part produces magnetic
flux on both sides. The summed inductance requires their mutual term.
Lengths are in metres, the three currents in A and inductances in H.
"""

import json
from pathlib import Path

import numpy as np
from kompe import SHBasis
from kompe.constants import MU0
from numpy.polynomial import legendre
from scipy.special import assoc_legendre_p_all, roots_legendre

from experiments.gap_native.lower_linkage import ORDERS, RC, RI, RM
from pynamit.geomagnetism import MainField
from pynamit.geomagnetism.open_flux import _apex_rim, open_flux_per_longitude
from pynamit.simulation.electrodynamics.gap_crossing_arcs import crossing_arcs
from pynamit.simulation.electrodynamics.gap_crossing_chart import crossing_chart
from pynamit.simulation.electrodynamics.gap_currents import gap_current_items


def projected_span(m, degree, inner, outer, *, nodes=52):
    """Compute the three-profile Gram matrices and boundary moments.

    For q=(1−RC/L)/(1−RC/RM), L=r/sin²(theta), take
    H_p = h(q) cos(m phi) grad phi inside this span. Each h is
    the primitive of a shifted Legendre polynomial, zero at q=1.
    Keep the same q, h and physical endpoints on every span.
    """
    if not (RC <= inner < outer <= RM and 0 <= m <= degree and nodes >= 2):
        raise ValueError("Resolve m and choose a nonempty radial span within the ribbon.")
    z, w = roots_legendre(nodes)
    u, weights = (1 + z) / 2, w / 2
    # Integrate in t=sqrt(1-r/RM), the maximum sin(latitude).
    a, b = np.sqrt(1 - np.array([outer, inner]) / RM)
    t = a + (b - a) * u
    r = RM * (1 - t**2)
    dr = 2 * RM * t * (b - a) * weights
    x = t[:, None] * u
    q = (1 - RC * (1 - x * x) / r[:, None]) / (1 - RC / RM)
    h = np.stack((q - 1, q * (q - 1), q * (q - 1) * (2 * q - 1)), axis=-1)
    area = 2 * t[:, None] * weights / (1 - x * x)
    raw = MU0 * np.pi * (1 if m else 2) * np.einsum("r,rx,rxi,rxj->ij", dr, area, h, h)

    # Use real sine harmonics of unit L² norm on the whole sphere.
    # The longitudinal derivative supplies m. Only even latitude
    # parity overlaps the symmetric ribbon. The m=0 source is zero.
    n = np.arange(m, degree + 1, 2)
    p = assoc_legendre_p_all(degree, m, x, norm=True)[0, n, m] / np.sqrt(np.pi)
    f = m * np.pi * np.einsum("nrx,rx,rxj->rnj", p, area, h)
    outward = ((r[:, None] / outer) ** n * dr[:, None])[..., None]
    inward = ((inner / r[:, None]) ** (n + 1) * dr[:, None])[..., None]

    # Integrate the triangle r <= s <= outer, avoiding the cusp
    # of G_n(r,s) = (r/s)^n / ((2n+1)s) on the diagonal. Interpolate
    # only the smooth source moments, never the radial Green kernel.
    v = a + (t[:, None] - a) * u
    s = RM * (1 - v**2)
    ds = 2 * RM * v * (t[:, None] - a) * weights
    phi = legendre.legvander(z, nodes - 1)
    analysis = (phi.T * weights) * (2 * np.arange(nodes) + 1)[:, None]
    evaluation = legendre.legvander(2 * u[:, None] * u - 1, nodes - 1)
    g = np.einsum("ijr,rnk->ijnk", evaluation @ analysis, f, optimize=True)
    kernel = (r[:, None, None] / s[..., None]) ** n / (2 * n + 1)
    potential = np.einsum("ij,ijn,ijnk->ink", ds / s, kernel, g)
    half = MU0 * np.einsum("r,rni,rnj->ij", dr, f, potential)
    removed = half + half.T
    return dict(
        raw=raw,
        removed=removed,
        H=raw - removed,
        n=n,
        inner=(inward * f).sum(axis=0),
        outer=(outward * f).sum(axis=0),
    )


def split_ribbon(m, degree, cut, *, nodes=52):
    """Restore mutual linkage between individually projected spans."""
    low = projected_span(m, degree, RC, cut, nodes=nodes)
    high = projected_span(m, degree, cut, RM, nodes=nodes)
    # The raw cross product vanishes because supports are disjoint.
    # Across the cut the kernel separates into two radial moments.
    cross = -MU0 / cut * (low["outer"].T / (2 * low["n"] + 1)) @ high["inner"]
    local = low["H"] + high["H"]
    return dict(H=local + cross + cross.T, local=local, cross=cross, low=low["H"], high=high["H"])


def native(degree):
    """Return native all-tied profile blocks in the same conventions."""
    field = MainField(B0=3e-5)
    longitude = np.arange(32) * 360 / 32
    rim = _apex_rim(field, RI, open_flux_per_longitude(field, RM, longitude))
    chart = crossing_chart(field, RI, RC, rim, 100.0, 1e6)
    items = gap_current_items(
        max(ORDERS),
        2,
        2,
        current_basis="flux",
        cap_profile="flux",
        radius_ratio=RI / RC,
        tau_o=chart["tau_o"],
        tau_tie=chart["tau_tie"],
    )
    selected = [i for i in items if i[0] == "tied" and i[2] in ORDERS and i[3] == "cos"]
    arc = crossing_arcs(
        chart, selected, SHBasis(degree, max(ORDERS)), max(ORDERS), rows=28, intervals=10, order=4
    )
    return {m: arc["H"][3 * j : 3 * j + 3, 3 * j : 3 * j + 3] for j, m in enumerate(ORDERS)}


def study():
    """Check angular convergence, radial accuracy and moving cuts."""
    result = {}
    for degree in (8, 16, 28, 48):
        reference = native(degree)
        data = {}
        for m in ORDERS:
            H = projected_span(m, degree, RC, RM)
            A = H["H"]
            norm = np.linalg.norm(A)
            cuts = {}
            for fraction in (0.05, 0.25, 0.5, 0.75, 0.95):
                joined = split_ribbon(m, degree, RC + fraction * (RM - RC))
                cuts[fraction] = dict(
                    error=np.linalg.norm(joined["H"] - A) / norm,
                    without_mutual=np.linalg.norm(joined["local"] - A) / norm,
                    profile1_without_mutual=joined["local"][1, 1] / A[1, 1] - 1,
                    cross=joined["cross"].tolist(),
                )
            fine = projected_span(m, degree, RC, RM, nodes=72)
            data[m] = dict(
                H=A.tolist(),
                native=reference[m].tolist(),
                raw=H["raw"].tolist(),
                native_error=np.linalg.norm(A - reference[m]) / norm,
                quadrature_change=np.linalg.norm(A - fine["H"]) / norm,
                cuts=cuts,
            )
        result[degree] = data
    return result


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2] / "output/gap-global-energy-2026-12-27"
    root.mkdir(exist_ok=True, parents=True)
    (root / "ribbon.json").write_text(json.dumps(study(), indent=2, allow_nan=False) + "\n")
