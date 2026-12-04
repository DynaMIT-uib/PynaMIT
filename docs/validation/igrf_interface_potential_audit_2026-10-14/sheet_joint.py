"""Independent joint-coordinate sheet integral; no nested error test."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from numpy.polynomial import chebyshev as cheb
from scipy.integrate import cubature
from scipy.optimize import minimize_scalar
from scripts.tools.check_igrf_boundary_field import radial_current_kernel
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_sheet_field import sheet_curve
from scripts.tools.check_igrf_tube_field import tube_sheet_geometry

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
if args.output.exists():
    parser.error("Refusing to overwrite a joint integral.")

d = np.load("docs/validation/igrf_interface_potential_audit_2026-10-14/sheet-failure.npz")
data = np.load("docs/validation/igrf_trace_audit_2026-10-13/geometry.npz")
g = dict(region="cap", **{k: data["cap_" + k] for k in ("coefficients", "derivatives", "orders")})
g["boundaries"] = {INNER: dict(coefficients=data["cap_inner"])}
sheet = tube_sheet_geometry(g)
p = d["points"]
width = 25
tmax = np.sqrt(OUTER - INNER)


def field(nodes):
    """Evaluate the full sheet kernel at paired t/longitude nodes."""
    t, v = nodes.T
    phase = np.exp(1j * v[:, None] * sheet["orders"])
    c = np.einsum("rlvc,nv->nrlc", sheet["coefficients"], phase).real
    ct = np.einsum("rlvc,nv->nrlc", sheet["derivatives"], phase).real
    z = 2 * t / tmax - 1
    q = np.einsum("nr,nrlc->nlc", cheb.chebvander(z, c.shape[1] - 1), c)
    qt = np.einsum("nr,nrlc->nlc", cheb.chebvander(z, ct.shape[1] - 1), ct)
    norm = np.linalg.norm(q, axis=-1)[..., None]
    n = q / norm
    x = (OUTER - t * t)[:, None, None] * n
    xt = (
        -2 * t[:, None, None] * n
        + (OUTER - t * t)[:, None, None] * (qt - n * np.sum(n * qt, axis=-1)[..., None]) / norm
    )
    delta = p[None, None] - x[:, :, None]
    kernel = np.cross(xt[:, :, None], delta) / np.linalg.norm(delta, axis=-1)[..., None] ** 3
    # Exact radial returns at each source longitude. A constant t
    # density integrates to the same term, with no inner tolerance.
    for signs, radius in ((np.ones(c.shape[1]), INNER), ((-1.0) ** np.arange(c.shape[1]), OUTER)):
        qend = np.einsum("r,nrlc->nlc", signs, c)
        endpoint = radius * qend / np.linalg.norm(qend, axis=-1)[..., None]
        returns = radial_current_kernel(p, endpoint.reshape(-1, 3), radius)
        kernel -= 4 * np.pi * returns.reshape(len(p), len(t), 2, 3).transpose(1, 2, 0, 3) / tmax
    flux = np.real(phase @ sheet["flux"])
    profile = np.column_stack(
        [np.ones(len(v))] + [f(m * v) for m in range(1, 13) for f in (np.cos, np.sin)]
    )
    return (
        np.einsum("nlpc,l,n,nk->npclk", kernel, [-1.0, 1.0], flux, profile) / (4 * np.pi)
    ).reshape(len(t), len(p), 3, 2 * width)


lon = 20 * 2 * np.pi / 64
phase = np.exp(1j * sheet["orders"] * lon)
c = np.einsum("rlvc,v->rlc", sheet["coefficients"], phase).real
ct = np.einsum("rlvc,v->rlc", sheet["derivatives"], phase).real
closest = minimize_scalar(
    lambda t: np.linalg.norm(sheet_curve(c, ct, t)[0][0] - p[0]) ** 2,
    bounds=(0, tmax),
    method="bounded",
).x
splits = np.concatenate(
    [np.column_stack((np.zeros(64), np.arange(64) * 2 * np.pi / 64)), np.array([[closest, lon]])]
)
start = perf_counter()
print("start", closest, flush=True)
result = cubature(
    field,
    [0.0, 0.0],
    [tmax, 2 * np.pi],
    rule="gk15",
    atol=2e-10,
    rtol=2e-8,
    points=splits,
    max_subdivisions=10000,
)
print(
    result.status,
    result.subdivisions,
    perf_counter() - start,
    result.error.max(),
    np.max(result.error / (2e-10 + 2e-8 * abs(result.estimate))),
    flush=True,
)
np.savez_compressed(
    args.output,
    value=result.estimate,
    error=result.error,
    status=result.status,
    subdivisions=result.subdivisions,
)
if result.status != "converged":
    raise RuntimeError("Independent joint quadrature did not converge.")
