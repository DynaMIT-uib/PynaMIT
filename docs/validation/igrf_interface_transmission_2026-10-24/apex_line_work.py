"""Curl-free-return work as a function of one closed field-line label.

At fixed apex longitude define G(u)=p_1-p_0 + int_line A_bdot.dl,
with the magnetic path going from footprint 1 to footprint 0. Thus
G(hi)-G(lo) is the previously observed complete CF circuit, not a
pointwise residual based on subtracting large surface return terms.
The two legs share their apex. No field line terminates radially.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from circuit_sheet_work import sheet_electric_fields
from closed_hodge_check import endpoints, surface_poisson
from closed_ribbon_observer import lower_source_flux
from kompe import SHBasis
from magnetic_fields import read_arrays
from poloidal_ribbon_flux import poloidal_path_flux, unit_rule
from potential_source_energy import lifting_sources
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_source_solve import spherical_arrays
from steady_check import (
    INNER,
    OUTER,
    igrf_snapshot,
    load_tube_geometry,
    read_steady,
    tube_jacobian,
)
from toroidal_ribbon_flux import toroidal_line_work
from volume_sources import saved_current_coordinates
from weak_potential_energy import potential_sources

UNIT = MAGNETIC_SCALE_T * REFERENCE_RADIUS_M**2
CENTERS = np.array([1.45625, 1.4875])
LONGITUDE = 0.7


def apex_grid():
    """Nested open full-domain nodes plus exact translated endpoints."""
    k = np.arange(1, 64)
    global_nodes = INNER + (OUTER - INNER) * np.sin(k * np.pi / 128) ** 2
    offsets = 0.012 * np.arange(-8, 9) / 8
    return np.unique(np.r_[global_nodes, (CENTERS[:, None] + offsets).ravel()])


def prepare(history, refined, output):
    """Contract the exact saved states and rates once per field rule."""
    source = {}
    hist, hr = read_arrays(history, source)
    ref = Path(hr["options"]["reference"])
    h, g, parent = read_steady(ref)
    if hr["reference_sha256"] != parent["sha256"]:
        raise ValueError("Different current trial.")
    ix = [hist["times"].tolist().index(t) for t in (5, 20)]
    states, rates = hist["state"][ix].T, hist["rate"][ix].T
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    regs, logs = saved_current_coordinates(h)
    current = rates[-regs.shape[1] :]
    lower = rates[: int(trial["upper_interface_start"])]
    panel, nlon, tied = (24, 768, 112) if refined else (20, 512, 96)
    x, _, q, _ = potential_sources(
        trial, g, lower, order=panel, longitudes=nlon, degree=None, radial_source="continuous"
    )
    y, _, s = lifting_sources(h, g, igrf_snapshot(), current, order=tied, longitudes=nlon)
    ep = Path(hr["options"]["energy"])
    with ep.open("rb") as f:
        source[str(ep)] = hashlib.file_digest(f, "sha256").hexdigest()
    if source[str(ep)] != hr["provenance"][str(ep)]:
        raise ValueError("Different magnetic form.")
    with np.load(ep) as e:
        degree = int(e["energy_degree"])
        ell = np.asarray(SHBasis(degree, degree).n)[:, None]
        chi = e["lower_jump"] @ rates
        imposed = (
            e["upper_trace"] @ rates
            - OUTER * (e["current_normal"][1] @ current) / (ell + 1)
            - (ell / (2 * ell + 1) * (INNER / OUTER) ** (ell + 1)) * chi
        )
    sheet = (96, 40, 224, 8) if refined else (48, 32, 144, 6)
    samples, _ = sheet_electric_fields(h, g, states, *sheet)
    C = surface_poisson(
        ((ch, qc, d, n, w, E.sum(axis=2)) for ch, qc, d, n, w, _, E in samples),
        *sheet[:3],
        source="electric",
    )
    geo = Path(parent["geometry"])
    np.savez(
        output,
        x=np.concatenate((x, y.reshape(-1, 3))),
        q=np.concatenate((q, s.reshape(-1, len(ix)))),
        regular=regs @ current,
        log=logs @ current,
        imposed=imposed,
        electric=C,
    )
    with output.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    output.with_suffix(".json").write_text(
        json.dumps(
            dict(
                sha256=digest,
                history_sha256=hr["sha256"],
                reference_sha256=parent["sha256"],
                geometry=str(geo),
                geometry_sha256=parent["provenance"][str(geo)],
                refined=refined,
                degree=degree,
                storage_degree=int(h["current_degree"]),
                radial_degree=parent["closed_degree"],
                fourier_order=int(h["current_longitude_degree"]),
                sheet=sheet,
                lower_rule=[panel, nlon, tied],
                times=[5, 20],
            ),
            indent=2,
        )
        + "\n"
    )


def closed_line(g, u, v, order):
    """Cartesian nodes and oriented elements on both traced legs."""
    f, w = unit_rule(order)
    a = np.arcsin(np.sqrt((u - INNER) / (OUTER - INNER)))
    labels = np.column_stack((np.full_like(f, a), np.full_like(f, v), f))
    x, J = tube_jacobian(g["closed"], labels)
    dl = J[:, 2] * w[:, None, None] * np.array([1, -1])[None, :, None]
    return x.transpose(1, 0, 2), dl.transpose(1, 0, 2), labels


def line_work(g, u, data, meta):
    """Measure endpoint work and the magnetic line integrals."""
    v = LONGITUDE
    deg, m = meta["storage_degree"], meta["fourier_order"]
    reg, log = data["regular"], data["log"]
    refined = meta["refined"]
    tor = (36, 36, 112) if refined else (24, 24, 80)
    pol = (32, 24, 32, 96, 16) if refined else (22, 18, 18, 72, 12)
    basis = SHBasis(meta["degree"], meta["degree"], legendre_method="scipy")
    ell = np.asarray(basis.n)
    p = -endpoints(data["electric"], g, u, np.array([v]), *meta["sheet"][:2])["voltage"][:, 0]
    electric = p[1] - p[0]
    x, dl, _ = closed_line(g, u, v, 48)
    x, dl = x.reshape(-1, 3), dl.reshape(-1, 3)
    lower = UNIT * lower_source_flux(x, dl, data["x"], data["q"], INNER)
    weight = np.zeros(len(ell))
    for st in range(0, len(x), 16):
        part = slice(st, st + 16)
        r, n, _, grad = spherical_arrays(x[part], basis)
        dg = np.einsum("pc,pck->pk", np.cross(dl[part], n), grad)
        weight -= UNIT * ((r[:, None] / OUTER) ** ell * dg / (ell + 1)).sum(axis=0)
    other = weight @ data["imposed"]
    toroidal = UNIT * toroidal_line_work(
        g, u, v, reg, log, deg, m, path_order=tor[0], source_order=tor[1], longitude_order=tor[2]
    ).sum(axis=0)
    x, dl, labels = closed_line(g, u, v, pol[0])
    free, image = poloidal_path_flux(g, v, x, dl, labels, reg, log, deg, m, pol[1:]).sum(
        axis=(0, 1)
    )
    magnetic = lower + other + toroidal + free + image
    return dict(
        apex_radius=float(u),
        electric_V=electric.tolist(),
        magnetic_V=magnetic.tolist(),
        line_balance_V=(electric + magnetic).tolist(),
        lower_V=lower.tolist(),
        regular_V=other.tolist(),
        toroidal_V=toroidal.tolist(),
        poloidal_V=free.tolist(),
        image_V=image.tolist(),
    )


def main():
    """Prepare fields or observe selected lines."""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--history", type=Path)
    source.add_argument("--fields", type=Path)
    parser.add_argument("--refined", action="store_true")
    parser.add_argument("--nodes", type=int, nargs="+")
    parser.add_argument(
        "--global-order",
        type=int,
        help="Use open cosine-grid indices 1..N-1 instead of indices into apex_grid().",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output.")
    if args.history:
        if args.nodes or args.global_order is not None:
            parser.error("Choose line samples after preparing the fields.")
        if args.output.suffix != ".npz" or args.output.with_suffix(".json").exists():
            parser.error("Use a fresh .npz field prefix.")
        prepare(args.history, args.refined, args.output)
        return
    if not args.nodes or args.refined:
        parser.error("Select line indices from apex_grid().")
    pr = {}
    data, meta = read_arrays(args.fields, pr)
    geo = Path(meta["geometry"])
    if hashlib.sha256(geo.read_bytes()).hexdigest() != meta["geometry_sha256"]:
        parser.error("Changed geometry.")
    g = load_tube_geometry(geo)
    rows = []
    if args.global_order is None:
        grid = apex_grid()
        if min(args.nodes) < 0 or max(args.nodes) >= len(grid):
            parser.error("Invalid apex_grid index.")
        radii = grid[args.nodes]
    else:
        if min(args.nodes) <= 0 or max(args.nodes) >= args.global_order:
            parser.error("Use only interior global-grid nodes.")
        radii = (
            INNER
            + (OUTER - INNER)
            * np.sin(np.asarray(args.nodes) * np.pi / (2 * args.global_order)) ** 2
        )
    for u in radii:
        rows.append(line_work(g, u, data, meta))
        print(u, rows[-1]["line_balance_V"], flush=True)
    for f in (
        line_work,
        poloidal_path_flux,
        toroidal_line_work,
        lower_source_flux,
        endpoints,
        potential_sources,
        lifting_sources,
        sheet_electric_fields,
    ):
        path = Path(f.__code__.co_filename)
        pr[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    args.output.write_text(
        json.dumps(
            dict(
                fields=meta,
                longitude=LONGITUDE,
                rows=rows,
                provenance=pr,
                executed_source=Path(__file__).read_text(),
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
