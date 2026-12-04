"""Measure the upper-boundary work of three independent rotation drives.

For v = v* axis x n the tangential drive is k Br grad_Omega(n.axis),
k=v*/L. With g=grad_S C+n x grad_S D its work is equivalently
-integral(C div_S E + D curl_S E) dS. Only the CF scalar through L+1
and the DF scalar through L can see a degree-L main field. This is an
identity for this prescribed drive, not a bandwidth limit on g or Zg.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from closed_hodge_check import dual_vectors
from experiments.igrf.boundary_work import rotation_drive_derivatives
from experiments.igrf.surface_scalar import fourier, splines
from extend_longitude_potentials import write_packet
from kompe import SHBasis, gauss_legendre_grid
from scripts.tools.check_igrf_mapping import igrf_coefficients
from scripts.tools.check_igrf_spectral_energy import source_pairings, source_synthesis
from scripts.tools.observe_coupled_fields import (
    OUTER,
    UPPER_CHARTS,
    boundary_quadrature,
    load_tube_geometry,
    read_arrays,
    upper_meridian,
)


def measure(folder, output, *, order, longitudes):
    """Measure native and harmonic work by two surface identities."""
    pr = {}
    config = folder / "coupled-regular-cap-n083-L096-20261118.json"
    raw = config.read_bytes()
    cfg = json.loads(raw)
    pr[str(config)] = hashlib.sha256(raw).hexdigest()
    path = Path(cfg["geometry"])
    with path.open("rb") as stream:
        pr[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    source, meta = read_arrays(
        folder / "coupled-83-native-upper-current-and-magnetic-traces-20261118.npz",
        pr,
        keys=["hodge"],
    )
    assert pr[str(path)] == cfg["geometry_sha256"] == meta["geometry_sha256"]
    assert meta["trajectory_sha256"] == cfg["sha256"]
    geo = load_tube_geometry(path)
    main, coefficients = igrf_coefficients()
    br_modes = coefficients * (main.n + 1) * OUTER ** (-main.n - 2)
    rate = 100 / cfg["units"]["reference_radius_m"]

    # Gradients below are angular (unit sphere), not per physical metre.
    def radial_field(pts):
        br = source_synthesis(pts, main, br_modes[:, None], method="ducc")[:, 0]
        grad = source_synthesis(
            pts, main, np.stack((br_modes, 0 * br_modes))[:, :, None], vector=True, method="ducc"
        )[:, :, 0]
        return br, grad

    # Low-degree moments for *all* free spherical-harmonic coordinates.
    # Measure beyond the analytic cutoff directly from gradients,
    # and independently by scalar integration by parts.
    Y = SHBasis(24, 24, legendre_method="scipy")
    gl = gauss_legendre_grid(26)
    th, ph = np.deg2rad(gl.theta), np.deg2rad(gl.phi)
    normal = np.column_stack((np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)))
    area = OUTER**2 * gl.area_weights
    br, grad = radial_field(normal)
    div, curl = rotation_drive_derivatives(normal, br, grad, OUTER, rate)
    by_parts = -source_pairings(
        normal, Y, area[:, None] * np.column_stack((div, curl)), method="direct"
    )
    tangent = np.eye(3) - normal[..., None] * normal[:, None]
    # Normalize the drive strength over the physical upper sphere.
    e_gram = rate**2 * np.einsum("p,p,pij->ij", gl.area_weights, br**2, tangent) / (4 * np.pi)
    curl_gram = curl.T @ (gl.area_weights[:, None] * curl) / (4 * np.pi)
    direct = (
        source_pairings(
            normal, Y, (rate * area * br)[:, None, None] * tangent, vector=True, method="direct"
        )
        / OUTER
    )
    harmonic = by_parts.reshape(len(Y.n), 2, 3).transpose(1, 0, 2)
    relative_harmonic = np.linalg.norm(harmonic - direct) / np.linalg.norm(direct)
    assert relative_harmonic < 5e-12
    forbidden = [
        np.linalg.norm(a[Y.n > cut]) / np.linalg.norm(a)
        for a, cut in zip(direct, (14, 13), strict=True)
    ]
    assert max(forbidden) < 3e-12

    # The physical native scalar functions are joined in traced upper
    # charts, not harmonics. Integrate them as they are. The direct rule
    # differentiates each physical trace; the other differentiates the
    # imposed field, so their quadrature errors differ.
    native = source["hodge"]
    k, m, _, _, degree = meta["source_rule"]
    spline = splines(k, degree)
    nodes = len(spline.c)
    nv = longitudes
    V, Vv = fourier(2 * np.pi * np.arange(nv) / nv, m)
    nodal = np.zeros((2, *native.shape[:3], 3))

    def moment(values, radial, phase):
        rings = values.reshape(len(radial), nv, -1).transpose(0, 2, 1) @ phase
        return (radial.T @ rings.transpose(0, 2, 1).reshape(len(radial), -1)).reshape(
            nodes, 2 * m + 1, 2, 3
        )

    for tab, w in boundary_quadrature(cfg["options"], geo, upper=True, order=order, longitudes=nv):
        pt = tab["points"]
        n = pt / np.linalg.norm(pt, axis=1)[:, None]
        br, grad = radial_field(pt)
        div, curl = rotation_drive_derivatives(n, br, grad, OUTER, rate)
        aa = tab["labels"][::nv, 0]
        u, du = upper_meridian(aa, "cap")
        B = spline(u)
        Ba = spline(u, 1) * du[:, None]
        chart = UPPER_CHARTS.index(("cap", int(tab["leg"][0])))
        inds = np.arange(nodes) + chart * (nodes - 1)
        if chart == 0:
            inds = inds[::-1]
        dual = dual_vectors(tab["surface_jacobian"])[0]

        nodal[1, inds] -= moment(w[:, None] * np.column_stack((div, curl)), B, V)
        for tangent, radial, phase in ((dual[:, 0], Ba, V), (dual[:, 1], B, Vv)):
            J = np.column_stack((tangent, np.cross(n, tangent)))
            nodal[0, inds] += moment((rate * w * br)[:, None] * J, radial, phase)
    native_work = np.einsum("knvci,nvcj->kcji", nodal, native, optimize=True)
    full_difference = np.linalg.norm(native_work[0] - native_work[1]) / np.linalg.norm(
        native_work[0]
    )
    # No numerical truncation of a native scalar is used in either path.
    save = dict(
        native_direct=native_work[0],
        native_parts=native_work[1],
        harmonic=harmonic,
        harmonic_direct=direct,
        degrees=Y.n,
        orders=Y.m,
        tangential_E_RMS_gram=e_gram,
        radial_rate_RMS_gram=curl_gram,
    )
    write_packet(
        output,
        save,
        dict(
            scope=__doc__,
            geometry_sha256=pr[str(path)],
            rule=[order, nv],
            axes=["x", "y", "z"],
            units="Normalized work per original 100 m/s rotation, before the imposed step amplitude.",
            native_relative_integration_by_parts=float(full_difference),
            harmonic_relative_integration_by_parts=float(relative_harmonic),
            forbidden_relative=forbidden,
            provenance=pr,
        ),
        source=__file__,
    )
    print(
        "Upper rotation work: direct vs scalar (native, harmonic)",
        full_difference,
        relative_harmonic,
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--rule", nargs=2, type=int, required=True, metavar=("GAUSS", "LONGITUDES"))
    a = p.parse_args()
    measure(a.folder, a.output, order=a.rule[0], longitudes=a.rule[1])
