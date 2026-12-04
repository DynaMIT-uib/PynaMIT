"""Measure electric boundary work for the same 119 physical currents.

The extra solid-harmonic boundary potentials cover degrees 129--192,
already present in the magnetic field. Compute their test and trial
work from the local physical load, including both Hall orientations.
Cartesian tensor moments through twice the field degree suffice for
the product of two rotated-gradient solid-harmonic currents.
"""

import argparse
import hashlib
import json
from functools import partial
from pathlib import Path

import numpy as np
from closed_hodge_check import dual_vectors
from experiments.igrf.closed_tube_currents import (
    closed_return_current,
    longitude_transport,
    meridional_return_current,
)
from kompe import SHBasis
from scripts.tools.check_igrf_spectral_energy import source_pairings
from scripts.tools.closed_ribbon_bundle import ClosedRibbonBundle
from scripts.tools.observe_coupled_fields import (
    CHARTS,
    INNER,
    OUTER,
    UPPER_CHARTS,
    boundary_electric,
    boundary_quadrature,
    igrf_snapshot,
    load_tube_geometry,
    meridian,
    read_arrays,
    splines,
    upper_meridian,
)
from surface_form import fourier_values


def ring_sheet_current(tab, flat, spline, m, nv, charts, coordinate, region, radius):
    """Synthesize the native gradient and rotated-gradient traces."""
    n = flat.shape[-1] // 2
    nc = len(spline.c)
    width = 2 * m + 1
    chart = charts.index((region, int(tab["leg"][0])))
    part = flat[chart * (nc - 1) : chart * (nc - 1) + nc]
    if chart < len(charts) // 2:
        part = part[::-1]
    u, du = coordinate(tab["labels"][::nv, 0], region)
    coeff = part.reshape(nc, -1)
    value = (spline(u) @ coeff).reshape(len(u), width, 2 * n)
    da = (spline(u, 1) @ coeff).reshape(value.shape) * du[:, None, None]
    dv = np.zeros_like(value)
    freq = np.arange(1, m + 1)[None, :, None]
    dv[:, 1 : m + 1] = freq * value[:, m + 1 :]
    dv[:, m + 1 :] = -freq * value[:, 1 : m + 1]
    da = fourier_values(da, nv).reshape(-1, 2 * n)
    dv = fourier_values(dv, nv).reshape(-1, 2 * n)
    dual = dual_vectors(tab["surface_jacobian"])[0]
    grad = dual[:, 0, :, None] * da[:, None, :] + dual[:, 1, :, None] * dv[:, None, :]
    return grad[:, :, :n] + np.cross((tab["points"] / radius)[..., None], grad[:, :, n:], axis=1)


def measure(folder, side, q, nv, local, out):
    """Integrate the load against current and harmonic fields."""
    pr = {}

    def read(n, keys, day=19):
        return read_arrays(folder / (n + f"-202611{day}.npz"), pr, keys=keys)

    def meta(path):
        raw = path.read_bytes()
        pr[str(path)] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    source = meta(folder / "coupled-regular-cap-n083-L096-20261118.json")
    compact = meta(folder / "closed-circuit-physical-trial-sources-L192-k192-q32-20261119.json")
    native, nm = read(f"coupled-83-native-{side}-current-and-magnetic-traces", ["hodge"], 18)
    path = Path(source["geometry"])
    with path.open("rb") as f:
        pr[str(path)] = hashlib.file_digest(f, "sha256").hexdigest()
    gh = pr[str(path)]
    assert source["geometry_sha256"] == nm["geometry_sha256"] == compact["geometry_sha256"] == gh
    assert nm["trajectory_sha256"] == source["sha256"]
    geo = load_tube_geometry(path)
    field = igrf_snapshot()
    upper = side == "upper"
    R = OUTER if upper else INNER
    charts, coord = (UPPER_CHARTS, upper_meridian) if upper else (CHARTS, meridian)
    k, m, _, _, d = nm["source_rule"]
    spline = splines(k, d)
    flat = native["hodge"].reshape(*native["hodge"].shape[:2], -1)
    Y = SHBasis(192, 192, legendre_method="scipy")
    Z = SHBasis(384, 384, min_degree=0, legendre_method="scipy")
    left = np.zeros((len(Y.n), 119))
    right = np.zeros_like(left)
    tensor = np.zeros((len(Z.n), 3, 3))
    drive = np.zeros(len(Y.n))
    area = 0.0

    def load(pt):
        n = pt / R
        tan = np.eye(3)[None] - n[:, :, None] * n[:, None, :]
        if upper:
            _, E, aff = boundary_electric(field, pt, np.cross(n[..., None], tan, axis=1))
        else:
            _, E, aff = boundary_electric(field, pt, tan, sheet_current=tan)
        return tan @ E, aff

    def pair(pt, vec):
        return source_pairings(pt, Y, vec, vector=True, method="ducc")[1] / R

    for count, (tab, w) in enumerate(
        boundary_quadrature(
            source["options"], geo, upper=upper, order=q, longitudes=nv, harmonic_degree=384
        ),
        1,
    ):
        pt = tab["points"]
        region = "cap" if tab["region"][0] else "closed"
        T, aff = load(pt)
        area += w.sum()
        tensor += source_pairings(
            pt, Z, w[:, None] * T.reshape(len(pt), 9), method="ducc"
        ).reshape(-1, 3, 3)
        if upper:
            drive += pair(pt, w[:, None, None] * aff[:, :, None])[:, 0]
        currents = [(0, ring_sheet_current(tab, flat, spline, m, nv, charts, coord, region, R))]
        if not upper and region == "closed":
            currents.extend(
                (
                    (88, meridional_return_current(tab, 2, 2)),
                    (
                        103,
                        closed_return_current(
                            tab, partial(longitude_transport, order=8), direction="longitude"
                        ),
                    ),
                )
            )
        for first, cur in currents:
            for j in range(0, cur.shape[-1], 12):
                v = w[:, None, None] * cur[:, :, j : j + 12]
                sl = slice(first + j, first + j + v.shape[-1])
                F = pair(pt, T @ v)
                left[:, sl] += F
                right[:, sl] += F if upper else pair(pt, T.swapaxes(1, 2) @ v)
        if count % 8 == 0:
            print(side, q, count, flush=True)
    if not upper:
        for i, args in enumerate(compact["bundles"][:5]):
            for tab, dl, _ in ClosedRibbonBundle(**args).boundary_arcs(geo, local):
                pts = tab["points"]
                T, _ = load(pts)
                K = dl[:, :, None]
                left[:, 83 + i] += pair(pts, T @ K)[:, 0]
                right[:, 83 + i] += pair(pts, T.swapaxes(1, 2) @ K)[:, 0]

    previous, om = read(
        f"free-harmonic-surface-work-moments-{side}-L128-q{q}",
        [
            "degrees",
            "orders",
            "harmonic_test_current",
            "current_test_harmonic_T",
            "drive",
            "tensor",
            "tensor_degrees",
            "tensor_orders",
        ],
    )
    # Re-evaluate all old L128 moments with the new spatial rule. Keep
    # signed discrepancies separate from addition of higher harmonics.
    ids = np.r_[np.arange(88), 88 + (np.arange(3)[:, None] * 7 + np.arange(5)).ravel()]
    low = Y.n <= 128
    zt = Z.n <= 256
    np.testing.assert_array_equal(Y.m[low], previous["orders"])
    np.testing.assert_array_equal(Z.m[zt], previous["tensor_orders"])

    def error(a, b):
        return (
            float(np.linalg.norm(a - b) / np.linalg.norm(b))
            if np.any(b)
            else float(np.linalg.norm(a))
        )

    controls = dict(
        area_relative=float(abs(area / (4 * np.pi * R**2) - 1)),
        original_left_relative=error(left[low, :103], previous["harmonic_test_current"][:, ids]),
        original_right_relative=error(
            right[low, :103], previous["current_test_harmonic_T"][:, ids]
        ),
        tensor_relative=error(tensor[zt], previous["tensor"]),
        drive_relative=error(drive[low], previous["drive"]),
    )
    if not upper:
        arcs, am = read(
            "longitude-closed-boundary-electric-work-" + ("coarse" if q == 5 else "fine"),
            ["harmonic_test_new", "new_test_harmonic"],
        )
        assert am["geometry_sha256"] == gh
        controls["periodic_left_relative"] = error(left[low, 103:], arcs["harmonic_test_new"])
        controls["periodic_right_relative"] = error(right[low, 103:], arcs["new_test_harmonic"].T)
    with out.with_suffix(".npz").open("xb") as f:
        np.savez_compressed(
            f,
            degrees=Y.n,
            orders=Y.m,
            tensor_degrees=Z.n,
            tensor_orders=Z.m,
            harmonic_test_current=left,
            current_test_harmonic_T=right,
            tensor=tensor,
            drive=drive,
        )
    with out.with_suffix(".npz").open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    with out.open("x") as f:
        json.dump(
            dict(
                scope=__doc__,
                geometry_sha256=gh,
                sha256=sha,
                side=side,
                rule=[q, nv, local],
                control=controls,
                provenance=pr,
                executed_source=Path(__file__).read_text(),
                full_model_accepted=False,
            ),
            f,
            indent=2,
            allow_nan=False,
        )
    print(out, controls, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("side", choices=["lower", "upper"])
    p.add_argument("order", type=int)
    p.add_argument("longitudes", type=int)
    p.add_argument("local_order", type=int)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    measure(a.folder, a.side, a.order, a.longitudes, a.local_order, a.output)
