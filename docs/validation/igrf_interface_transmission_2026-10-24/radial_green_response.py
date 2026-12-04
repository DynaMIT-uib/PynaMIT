"""Eliminate the radial magnetic field using its Dirichlet Green map.

At fixed degree, -s''+l(l+1)s/r²=-r*j_DF, s(inner)=s(outer)=0.
The source on each interval is x*j_DF interpolated in x=sqrt(hi-r).
No separate radial field representation, smoothing or fit is needed.
Across disjoint intervals the kernel separates into an inner and an
outer factor. Integrate the two triangles within each interval.
"""

import argparse
from pathlib import Path

import numpy as np
from common_poloidal_field import radial_prolongation, radial_trial
from extend_longitude_potentials import write_packet
from numpy.polynomial.legendre import legvander
from scipy.interpolate import BarycentricInterpolator
from scipy.special import roots_legendre
from scripts.tools.observe_coupled_fields import read_arrays


def green_response(degree, edges, current, quadrature, *, field_knots=()):
    """Return source work, radial samples/weights and the field s,s'.

    current[interval,node,m,field] contains j_DF. The returned dual
    has identical axes. Dotting it with another physical current
    gives mutual work including the Schmidt angular norm (no 1/2).
    The volume field has B_r=l(l+1)s/r² and B_CF=s'/r.
    """
    ell = degree
    n = ell * (ell + 1)
    k = 2 * ell + 1
    inner, outer = edges[0], edges[-1]
    ref = np.sqrt(inner * outer)
    D = k * (-np.expm1(k * np.log(inner / outer)))
    norm = 4 * np.pi * n / k

    def u(r):
        return r * (r / ref) ** ell * (-np.expm1(k * np.log(inner / r)))

    def v(r):
        return (ref / r) ** ell * (-np.expm1(k * np.log(r / outer)))

    z, w = roots_legendre(current.shape[1])
    transform = ((2 * np.arange(len(z)) + 1) / 2)[:, None] * legvander(z, len(z) - 1).T * w
    g, wg = roots_legendre(quadrature)
    # For volume comparisons, also split at the spline field knots.
    # Keep the original source interpolant, including its own x=0.
    cuts = np.unique(np.r_[edges, field_knots])
    owner = np.searchsorted(edges[1:], (cuts[:-1] + cuts[1:]) / 2)
    hi = edges[1:][owner]
    span = np.sqrt(np.diff(edges))[owner]
    start = np.sqrt(hi - cuts[1:])
    width = np.sqrt(hi - cuts[:-1]) - start
    x = start[:, None] + width[:, None] * (1 + g) / 2
    r = hi[:, None] - x * x

    def load_weights(t):
        """Coefficients of -2r (x j) dx before quadrature weights."""
        extra = (slice(None),) + (None,) * (t.ndim - 1)
        radius = hi[extra] - t * t
        shape = legvander(2 * t / span[extra] - 1, len(z) - 1) @ transform
        return -(radius * span[extra])[..., None] * shape * (1 + z)

    def to_source_intervals(integral):
        result = np.zeros((len(current), *integral.shape[1:]))
        np.add.at(result, owner, integral)
        return result

    F = (width[:, None] * wg / 2)[..., None] * load_weights(x)
    left = to_source_intervals(np.einsum("ig,igq->iq", u(r), F))
    right = to_source_intervals(np.einsum("ig,igq->iq", v(r), F))
    lower = np.einsum("iq,iqmd->imd", left, current)
    upper = np.einsum("iq,iqmd->imd", right, current)
    below = np.zeros_like(lower)
    above = np.zeros_like(upper)
    below[1:] = np.cumsum(lower[:-1], axis=0)
    above[:-1] = np.cumsum(upper[:0:-1], axis=0)[::-1]

    # For every observation x, lower radii have x' in [x,span].
    # At higher radii x' is in [0,x]. Neither crosses the kernel kink.
    def partial(first, width, radial_shape):
        t = first[..., None] + width[..., None] * (1 + g) / 2
        weight = width[..., None] * wg / 2
        return np.einsum(
            "igp,igpq->igq", weight * radial_shape(hi[:, None, None] - t * t), load_weights(t)
        )

    low = partial(x, span[:, None] - x, u)
    high = partial(np.zeros_like(x), x, v)
    half = np.einsum("ig,igq,igb->iqb", v(r), F, low, optimize=True)
    local = to_source_intervals(half + half.swapaxes(1, 2))
    dual = (
        right[:, :, None, None] * below[:, None]
        + left[:, :, None, None] * above[:, None]
        + np.einsum("iqb,ibmd->iqmd", local, current)
    ) * (norm / D)

    # Different check: reconstruct the physical field, not its work
    # against the source. Endpoint terms cancel in ds/dr by continuity
    # of G at r=s. Include signed cross energies between all fields.
    A = below[owner, None] + np.einsum("igq,iqmd->igmd", low, current[owner])
    B = above[owner, None] + np.einsum("igq,iqmd->igmd", high, current[owner])
    up = (r / ref) ** ell * ((ell + 1) + ell * (inner / r) ** k)
    vp = -((ref / r) ** ell) / r * (ell + (ell + 1) * (r / outer) ** k)
    S = (v(r)[..., None, None] * A + u(r)[..., None, None] * B) / D
    Sp = (vp[..., None, None] * A + up[..., None, None] * B) / D
    dr = width[:, None] * wg * x
    return dual, r, dr, S, Sp, owner


def volume_work(degree, r, dr, S, Sp, owner):
    """Integrate radial and horizontal magnetic work per interval."""
    n = degree * (degree + 1)
    magnetic = (
        4
        * np.pi
        * n
        / (2 * degree + 1)
        * (
            np.einsum("ig,igmd,igme->ide", dr, Sp, Sp, optimize=True)
            + n * np.einsum("ig,igmd,igme->ide", dr / r**2, S, S, optimize=True)
        )
    )
    result = np.zeros((owner[-1] + 1, *magnetic.shape[1:]))
    np.add.at(result, owner, magnetic)
    return result


def read_spectrum(f, fm, a, am, packets, pr):
    """Join disjoint radial samples of exactly the same currents."""
    nr, nm, nd = len(a["source_radii"]), len(f["degree"]), f["drives"].shape[1]
    source = np.empty((nr, nm, nd))
    seen = []
    for part in packets:
        p, pm = read_arrays(part, pr)
        assert (
            pm["solution_sha256"] == fm["solution_sha256"] and pm["radial_sha256"] == am["sha256"]
        )
        for key in ("degree", "order", "drives"):
            np.testing.assert_array_equal(p[key], f[key])
        np.testing.assert_array_equal(p["radii"], a["source_radii"][p["indices"]])
        seen.extend(p["indices"])
        source[p["indices"]] = p["df"]
    np.testing.assert_array_equal(sorted(seen), np.arange(nr))
    return source


def prepare(output, field, radial, packets):
    """Compute the full Green work on the same three switch currents."""
    pr = {}
    f, fm = read_arrays(
        field,
        pr,
        keys=[
            "degree",
            "order",
            "drives",
            "gram_by_degree",
            "coarse_radial_field",
            "additional_field",
        ],
    )
    a, am = read_arrays(
        radial, pr, keys=["source_radii", "radial_edges", "degrees", "radial_fields"]
    )
    assert am["sha256"] == fm["radial_sha256"]
    order = am["source_order"]
    source = read_spectrum(f, fm, a, am, packets, pr)
    nr, _, nd = source.shape
    dual = np.empty_like(source)
    coarse, fine = (radial_trial(panels, [], 10)[0] for panels in am["panels"])
    J = radial_prolongation(coarse, fine)
    volume, work, errors = [], [], []
    for j, ell in enumerate(a["degrees"]):
        at = np.flatnonzero(f["degree"] == ell)
        current = source[:, at].reshape(-1, order, len(at), nd)
        paired, r, dr, S, Sp, owner = green_response(
            int(ell), a["radial_edges"], current, 32, field_knots=fine.t
        )
        dual[:, at] = paired.reshape(nr, len(at), nd)
        volume.append(volume_work(ell, r, dr, S, Sp, owner))
        work.append(np.einsum("iqmd,iqme->de", current, paired))
        # Field-energy error is local and nonnegative for any one
        # drive. Unlike subtraction of total works, it locates the
        # unresolved field even when signs cancel across radii.
        X = f["coarse_radial_field"][:, at]
        norm = 4 * np.pi * ell * (ell + 1) / (2 * ell + 1)
        Xfine = np.einsum("ab,bmd->amd", J, X) + np.einsum(
            "ab,bmd->amd", a["radial_fields"][j], f["additional_field"][:, at]
        ) / np.sqrt(norm)
        gap = []
        for b, coeff in ((coarse, X), (fine, Xfine)):
            s = np.einsum("iga,amd->igmd", b(r), coeff, optimize=True)
            sp = np.einsum("iga,amd->igmd", b(r, nu=1), coeff, optimize=True)
            gap.append(volume_work(ell, r, dr, S - s, Sp - sp, owner))
        errors.append(gap)
    write_packet(
        output,
        dict(
            source_dual=dual,
            volume_work_by_degree_and_interval=volume,
            field_error_by_degree_and_interval=errors,
            source_work_by_degree=work,
            reference_by_degree=f["gram_by_degree"][:, -1],
            degree=f["degree"],
            order=f["order"],
            degrees=a["degrees"],
            radial_edges=a["radial_edges"],
            drives=f["drives"],
        ),
        dict(
            scope=prepare.__doc__,
            geometry_sha256=fm["geometry_sha256"],
            solution_sha256=fm["solution_sha256"],
            radial_sha256=am["sha256"],
            field_sha256=fm["sha256"],
            source_order=order,
            field_quadrature=32,
            provenance=pr,
        ),
        source=__file__,
    )


def source_interpolation(old, new):
    """Evaluate the same polynomial x*j on a different Gauss grid."""
    z, _ = roots_legendre(old)
    zz, _ = roots_legendre(new)
    cardinal = BarycentricInterpolator(z, np.eye(old), rng=0)(zz)
    return cardinal * ((1 + z)[None, :] / (1 + zz)[:, None])


def refine_interval(output, field, radial, packets, refined, folder):
    """Change only one source interval and retain its global field.

    At common interpolation nodes, use the old current and its two
    successive measured changes as separate fields. Their Gram keeps
    interference with every other interval. The circuits are outputs;
    neither the source currents nor the boundary drive are re-fitted.
    """
    from closed_footprint_voltage import poloidal_perimeters
    from grazing_closed_flux import panel_poloidal_weights
    from kompe import SHBasis
    from longitude_current_shell_work import physical_current_sources

    pr = {}
    f, fm = read_arrays(field, pr, keys=["degree", "order", "drives", "radial_gram"])
    a, am = read_arrays(radial, pr, keys=["source_radii", "radial_edges", "degrees", "paths"])
    assert am["sha256"] == fm["radial_sha256"]
    source = read_spectrum(f, fm, a, am, packets, pr)
    edges, orders = a["radial_edges"], [am["source_order"]]
    changes = []
    for path in refined:
        p, pm = read_arrays(path, pr)
        assert (
            pm["solution_sha256"] == fm["solution_sha256"] and pm["radial_sha256"] == am["sha256"]
        )
        for key in ("degree", "order", "drives"):
            np.testing.assert_array_equal(p[key], f[key])
        interval = int(p["intervals"].item())
        if not changes:
            target = interval
        elif interval != target:
            raise ValueError("Both source refinements must cover the same interval.")
        q = pm["source_order"]
        if q <= orders[-1]:
            raise ValueError("Source orders must increase.")
        rr = (
            edges[interval + 1]
            - (np.sqrt(np.diff(edges)[interval]) * (1 + roots_legendre(q)[0]) / 2) ** 2
        )
        np.testing.assert_array_equal(rr, p["radii"])
        orders.append(q)
        changes.append(p["df"])
    nd = source.shape[-1]
    old, middle, new = orders
    lift = source_interpolation(old, new)
    baseline = source.reshape(len(edges) - 1, old, -1, nd)
    first = np.einsum("ba,amd->bmd", lift, baseline[target], optimize=True)
    second = np.einsum("ba,amd->bmd", source_interpolation(middle, new), changes[0], optimize=True)
    delta = np.stack((second - first, changes[1] - second))
    gram, volume = [], []
    for ell in a["degrees"]:
        at = np.flatnonzero(f["degree"] == ell)
        current = np.zeros((len(edges) - 1, new, len(at), 3 * nd))
        current[:, :, :, :nd] = np.einsum("ba,iamd->ibmd", lift, baseline[:, :, at], optimize=True)
        current[target, :, :, nd:] = np.concatenate((delta[0][:, at], delta[1][:, at]), axis=-1)
        W, r, dr, S, Sp, owner = green_response(int(ell), edges, current, max(32, new + 16))
        gram.append(np.einsum("iqmd,iqme->de", current, W))
        volume.append(volume_work(ell, r, dr, S, Sp, owner))
    geo, _, _, gh = physical_current_sources(folder, pr)
    obs, om = read_arrays(
        folder / "bisected-apex-poloidal-traces-20261126.npz", pr, keys=["paths", "endpoints"]
    )
    assert gh == fm["geometry_sha256"] == om["geometry_sha256"]
    ends = obs["endpoints"][[list(obs["paths"]).index(k) for k in a["paths"]]]
    L = int(max(f["degree"]))
    h = SHBasis(L, L, legendre_method="scipy")
    rr, perimeter = poloidal_perimeters(geo, h, ends.reshape(-1, 4), 96, 48)
    _, weights = panel_poloidal_weights(f["degree"], rr, perimeter, edges, new, intervals=[target])
    _, sm = read_arrays(
        folder / "bisected-apex-compact-incremental-switch-20261126.npz", pr, keys=[]
    )
    assert sm["sha256"] == fm["solution_sha256"]
    volts = sm["voltage_unit"] * np.einsum(
        "amp,jamd->jpd", weights[:, :, ::2] - weights[:, :, 1::2], delta
    )
    write_packet(
        output,
        dict(
            work_by_degree=gram,
            volume_by_degree_and_interval=volume,
            original_work=f["radial_gram"][-1],
            orders=orders,
            interval=target,
            radial_edges=edges,
            degrees=a["degrees"],
            paths=a["paths"],
            signed_perimeter_changes_V=volts,
            drives=f["drives"],
        ),
        dict(
            scope=refine_interval.__doc__,
            geometry_sha256=gh,
            solution_sha256=fm["solution_sha256"],
            radial_sha256=am["sha256"],
            field_sha256=fm["sha256"],
            work_blocks=["original source", "first source change", "second source change"],
            field_quadrature=max(32, new + 16),
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("output", "field", "radial"):
        p.add_argument(name, type=Path)
    p.add_argument("packets", type=Path, nargs="+")
    p.add_argument("--refine-interval", type=Path, nargs=2, metavar=("MIDDLE", "FINE"))
    p.add_argument("--folder", type=Path)
    a = p.parse_args()
    if a.refine_interval:
        if a.folder is None:
            p.error("--refine-interval needs the geometry evidence --folder")
        refine_interval(a.output, a.field, a.radial, a.packets, a.refine_interval, a.folder)
    else:
        prepare(a.output, a.field, a.radial, a.packets)
