"""Select a global magnetic rate from unresolved native boundary work.

The approximate inverse only selects a trial. Its amplitude and mixed
work must be computed with the original coupled energy and load.
Neither a field-line voltage nor a local patch enters this step.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solveh_banded
from scipy.special import roots_legendre
from scripts.tools.observe_coupled_energy import (
    INNER,
    OUTER,
    load_tube_geometry,
    read_arrays,
    sphere_form,
)


def separated_self_response(form, radius, work, *, upper, order):
    """Invert the magnetic self energy of a separated chart metric.

    For lambda=l(l+1)>0 the lower and upper inverse symbols are
    (2l+1)/(r lambda) and (l+1)/(r lambda), respectively. Both equal
    (1/lambda + c/(1+sqrt(1+4lambda)))/r, with c=4 below and 2 above.
    A Poisson solve and positive shifted sphere solves implement this
    identity. The constant is a gauge, not a damped eigenmode.

    Average the diagonal metric components in longitude and omit the
    mixed derivative *in this preconditioner only*. All chart knots,
    pole conditions and Fourier modes remain. Input and returned
    columns both omit the single physical gauge and nonconstant poles.
    """
    nodes, width = form.shape
    m = (width - 1) // 2
    free = np.setdiff1d(np.arange(nodes * width), form.fixed)
    g = np.zeros(nodes * width)
    g[free] = work
    g = g.reshape(nodes, width)
    g[0, 0] = -g[:, 0].sum()  # Work on a constant must vanish.

    B, D = form.B, form.Bq
    area = form.weights
    M = B.T @ B.multiply((area.sum(axis=1) / radius**2)[:, None])
    meridian, longitude = np.moveaxis(form.dual, 2, 0)
    Kq = D.T @ D.multiply(np.einsum("qvc,qvc,qv->q", meridian, meridian, area)[:, None])
    Kv = B.T @ B.multiply(np.einsum("qvc,qvc,qv->q", longitude, longitude, area)[:, None])

    def lower_band(matrix):
        # Store diagonals in SciPy's Hermitian lower-band convention.
        band = np.zeros((form.degree + 1, matrix.shape[0]))
        for j in range(len(band)):
            d = matrix.diagonal(-j)
            band[j, : len(d)] = d
        return band

    def solve(band, rhs):
        scale = np.sqrt(band[0])
        a = np.zeros_like(band)
        for j in range(len(a)):
            n = len(scale) - j
            a[j, :n] = band[j, :n] / (scale[j:] * scale[:n])
        return solveh_banded(a, rhs / scale[:, None], lower=True) / scale[:, None]

    # 1/(1+sqrt(1+4λ)) = integral cos²θ/(1+4λ sin²θ) dx,
    # with θ=πx/2, 0<x<1. Use x=u⁴ to resolve the narrow peak
    # at x=0 for fine chart modes, without truncating the integral.
    z, w = roots_legendre(order)
    u = (1 + z) / 2
    theta = np.pi * u**4 / 2
    beta = 4 * np.sin(theta) ** 2
    weight = (2 if upper else 4) * 2 * w * u**3 * np.cos(theta) ** 2
    result = np.zeros_like(g)
    for k in range(m + 1):
        indices = slice(1, -1) if k else slice(None)
        phases = [k, m + k] if k else [0]
        mass = lower_band(M[indices, indices])
        stiffness = lower_band((Kq + k**2 * Kv)[indices, indices])
        if k:
            mass *= 0.5
            stiffness *= 0.5
        rhs = g[indices][:, phases]
        value = np.zeros_like(rhs)
        # Only the zonal Poisson problem has a nullspace. Fix its
        # first pole, but keep that pole in the shifted mass problems.
        i = int(k == 0)
        value[i:] = solve(stiffness[:, i:], rhs[i:])
        for b, wgt in zip(beta, weight, strict=True):
            value += wgt * solve(mass + b * stiffness, rhs)
        result[indices, phases] = value / radius
    result[:, 0] -= result[0, 0]
    return result.ravel()[free]


def main():
    """Write one trial from every work row of the specified boundary."""
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("equations", "trajectory", "output"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--orders", type=int, nargs=2, default=(80, 160))
    args = p.parse_args()
    dst = args.output
    if dst.suffix != ".npz" or dst.exists() or dst.with_suffix(".json").exists():
        p.error("Choose a fresh NPZ trial path.")
    if not 0 < args.orders[0] < args.orders[1]:
        p.error("Use increasing positive integration orders.")
    provenance = {}
    data, info = read_arrays(args.equations, provenance)
    _, tr = read_arrays(args.trajectory, provenance)
    if info["trajectory_sha256"] != tr["sha256"]:
        raise ValueError("Use work from the supplied trajectory.")
    gp = Path(tr["geometry"])
    with gp.open("rb") as stream:
        gh = hashlib.file_digest(stream, "sha256").hexdigest()
    if info["geometry_sha256"] != gh or tr["geometry_sha256"] != gh:
        raise ValueError("The native boundary geometry has changed.")
    provenance[str(gp)] = gh
    side = info["side"]
    k, m, d = tr["options"][side + "_scalar"]
    rule = tr["controls"]["energy"]["scalar_self"]
    form = sphere_form(
        load_tube_geometry(gp),
        upper=side == "upper",
        intervals=k,
        m=m,
        degree=d,
        order=rule["order"],
        longitudes=rule["longitudes"],
    )
    residual = data["residual"]
    trials = [
        separated_self_response(
            form, OUTER if side == "upper" else INNER, -residual, upper=side == "upper", order=o
        )
        for o in args.orders
    ]
    action = -np.array([x @ residual for x in trials])
    if np.any(action <= 0):
        raise ArithmeticError("The trial must have positive work against the negative residual.")
    with dst.open("xb") as stream:
        np.savez_compressed(stream, trial=trials[-1][:, None], coarse=trials[0])
    with dst.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    provenance[str(Path(__file__))] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    out = dict(
        scope=__doc__,
        side=side,
        trajectory_sha256=tr["sha256"],
        geometry_sha256=gh,
        space_sha256=info["space_sha256"],
        equation_sha256=info["sha256"],
        orders=args.orders,
        negative_residual_work=action.tolist(),
        order_change_relative=float(
            np.linalg.norm(trials[1] - trials[0]) / np.linalg.norm(trials[1])
        ),
        sha256=sha,
        provenance=provenance,
        full_model_accepted=False,
    )
    with dst.with_suffix(".json").open("x") as stream:
        json.dump(out, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(dst, flush=True)


if __name__ == "__main__":
    main()
