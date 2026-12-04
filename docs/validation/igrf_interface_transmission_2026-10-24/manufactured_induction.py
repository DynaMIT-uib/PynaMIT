"""Exact induction with a logarithmic footprint and a FAC sheet.

Dimensionless Cartesian benchmark: mu0=1, B0=e_z, -pi<x<pi,
periodic x, unit length in y, a potential lower half-space z<0 and
an ideal force-free gap 0<z<depth. No IGRF coordinates are used.

Let a=exp(-rate*t), S=sum sin(nx)/n and
A(x,z)=sum exp(-n*abs(z))*sin(nx)/n**2. The closed expressions
use log and the dilogarithm, not a truncated harmonic expansion.
Then b=(-a*A_z,T,a*A_x), with
T=a*(rate*A(x,0)-2*pedersen*S)/hall in the gap and T=0 below.
At z=0, K=(-T,2*a*S). The sheet law is
E_x=pedersen*K_x+hall*K_y, E_y=-hall*K_x+pedersen*K_y.
In the gap E_x=E_x(0)+z*rate*T, E_y=rate*a*A, E_z=0.
These fields satisfy the sheet law, ideality and Faraday exactly.

S jumps at x=0: this supplies a vertical FAC sheet. A_x diverges
logarithmically only at (x,z)=(0,0); T_x has an integrable logarithm
throughout the gap. Neither singularity is softened. The upper load
is E_t=impedance*g+drive, g=-e_z cross b. The prescribed manufactured
drive is calculated from the exact fields, not from a numerical solve.

This validates a boundary-loaded singular dynamic example, not IGRF
geometry, a closed/open junction, or the IGRF discretization.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.special import roots_legendre, spence, zeta


def potential(x, z):
    """Return A, A_x and upper-side -A_z, including one-sided traces.

    Li2(w)=spence(1-w); see DLMF 25.12.7--9. At the exact footprint
    A_x is undefined. Callers integrate on split, open quadrature rules.
    """
    one_minus_w = -np.expm1(-np.abs(z) + 1j * np.asarray(x))
    logarithm = -np.log(one_minus_w)
    return spence(one_minus_w).imag, logarithm.real, logarithm.imag


def fields(x, z, time, *, rate=0.7, pedersen=0.4, hall=0.8, below=False):
    """Physical b, E and volume j, in Cartesian component order.

    At z=0 choose below=True for the lower magnetic trace. The electric
    trace is the same on both sides. The delta current on x=0 is given
    separately by [b_y]; j here is only the ordinary volume density.
    """
    x, z = np.broadcast_arrays(x, z)
    a = np.exp(-rate * time)
    A, Ax, S_z = potential(x, z)
    A0, L, S = potential(x, 0.0)
    T = a * (rate * A0 - 2 * pedersen * S) / hall
    b = np.stack(((-1 if below else 1) * a * S_z, np.zeros_like(T) if below else T, a * Ax), -1)
    E = np.stack(
        (
            -pedersen * T + 2 * hall * a * S + (0 if below else z * rate * T),
            rate * a * A,
            np.zeros_like(T),
        ),
        -1,
    )
    j = np.zeros_like(b)
    if not below:
        j[..., 2] = a * (rate * L + pedersen) / hall
    return b, E, j


def energy(time, depth, *, rate=0.7, pedersen=0.4, hall=0.8):
    """Complete magnetic energy per period and unit y length.

    Parseval sums integrate the lower half-space, gap potential field
    and gap FAC field. The poloidal and toroidal vectors are orthogonal
    in this example; this does NOT test nonzero IGRF cross energies.
    Li3(exp(-2*depth)) is evaluated by its independent integral.
    """
    reflected = quad(lambda s: spence(1 - s) / s, 0, np.exp(-2 * depth), epsabs=1e-13)[0]
    fac_norm = (
        rate**2 * zeta(4) - 4 * rate * pedersen * zeta(3) + 4 * pedersen**2 * zeta(2)
    ) / hall**2
    return np.pi * np.exp(-2 * rate * time) / 2 * (2 * zeta(3) - reflected + depth * fac_norm)


def check(order, *, time=0.3, depth=0.8, impedance=1.2):
    """Independent volume energy, boundary power and ribbon integrals.

    x=+/-pi*s**2 and z=depth*s**2 resolve the corner by a change of
    integration variable. No cutoff, core radius or field modification.
    The lower half-space uses exp(z)=1-s**2, without a finite bottom.
    """
    z, w = roots_legendre(order)
    s, weights = (z + 1) / 2, w / 2
    x = np.r_[-np.pi * s**2, np.pi * s**2]
    wx = np.tile(2 * np.pi * s * weights, 2)
    rate = 0.7
    total = 0.0
    for below in (False, True):
        heights = np.log1p(-(s**2)) if below else depth * s**2
        wz = 2 * s / (1 - s**2) * weights if below else 2 * depth * s * weights
        b = fields(x[:, None], heights[None, :], time, below=below)[0]
        total += np.einsum("ijc,ijc,i,j->", b, b, wx, wz) / 2
    upper_b, upper_E, _ = fields(x, depth, time)
    lower_b, lower_E, _ = fields(x, 0, time)
    below_b = fields(x, 0, time, below=True)[0]
    K = np.cross([0, 0, 1], lower_b - below_b)
    g = -np.cross([0, 0, 1], upper_b)
    drive = upper_E - impedance * g
    loss = np.einsum("pc,pc,p->", K, lower_E, wx)
    outward = np.einsum("pc,pc,p->", g, upper_E, wx)
    absorbed = impedance * np.einsum("pc,pc,p->", g, g, wx)
    input_power = -np.einsum("pc,pc,p->", drive, g, wx)
    exact = energy(time, depth)
    # A vertical x-z ribbon crosses the FAC sheet. E_z=0, and its
    # oriented flux is -integral b_y dx dz. No endpoint law is used
    # to compute that magnetic flux independently.
    ribbon_terms = []
    for left, right in ((-0.6, 0.4), (0.1, 0.8)):
        edges = [left, 0, right] if left < 0 < right else [left, right]
        voltage, flux_rate = 0.0, 0.0
        for a, b in zip(edges[:-1], edges[1:], strict=True):
            xx, ww = (a + b) / 2 + (b - a) / 2 * z, (b - a) / 2 * w
            B, E0, _ = fields(xx, 0, time)
            E1 = fields(xx, depth, time)[1]
            voltage += ww @ (E0[:, 0] - E1[:, 0])
            flux_rate += rate * depth * (ww @ B[:, 1])
        ribbon_terms.append(
            dict(
                voltage=float(voltage),
                flux_rate=float(flux_rate),
                residual=float(voltage + flux_rate),
            )
        )
    return dict(
        order=order,
        time=time,
        energy=float(total),
        exact_energy=float(exact),
        relative_energy_error=float((total - exact) / exact),
        sheet_loss=float(loss),
        upper_outward_power=float(outward),
        upper_absorbed_power=float(absorbed),
        upper_input_power=float(input_power),
        relative_energy_balance=float((-2 * rate * exact + loss + outward) / (2 * rate * exact)),
        ribbons=ribbon_terms,
    )


def main():
    """Save the exact-history quadrature checks without overwriting."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Preserve existing evidence; use a fresh output.")
    rows = [check(order, time=t) for order in (12, 24, 48, 96) for t in (0.0, 0.3, 1.0)]
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                exact_manufactured_trajectory=True,
                numerical_igrf_trajectory=False,
                rows=rows,
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    for row in rows:
        print(
            row["order"], row["time"], row["relative_energy_error"], row["relative_energy_balance"]
        )


if __name__ == "__main__":
    main()
