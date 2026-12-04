"""Measure the same finite ribbons on every nested coupled IGRF history.

Move the bare lower-sheet pairing onto the five physical test circuits
before applying it to the 103 native scalar fields. This independent
transpose is economical for many current histories; it changes neither
the solve nor the observation. The remaining 41 fields use the same
finite angular band as their evolution. Report voltage and flux
separately, and keep time-integrated residuals in flux units.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from experiments.igrf.spectral_energy import potential_modes
from experiments.igrf.surface_scalar import splines
from extend_longitude_potentials import write_packet
from finite_ribbon_balance import represented_lower_scalar
from kompe import SHBasis
from longitude_trajectory_fields import (
    baseline_current_normals,
    free_boundary_scalars,
    observed_history,
    physical_history,
    step_response_columns,
)
from scipy.special import roots_legendre
from scripts.tools.check_igrf_spectral_energy import source_synthesis
from scripts.tools.check_igrf_tube_field import tube_jacobian
from scripts.tools.closed_ribbon_bundle import ClosedRibbonBundle, perimeter_harmonics
from scripts.tools.observe_coupled_fields import (
    CHARTS,
    INNER,
    OUTER,
    load_tube_geometry,
    meridian,
    read_arrays,
)
from surface_form import fourier_work


def native_lower_rows(folder, bundles, geometry_hash, rule, pr):
    """Pair each circuit's kernel with the native sheet scalars."""
    degree, nv, order, arc_order = rule
    cfg = folder / "coupled-regular-cap-n083-L096-20261118.json"
    raw = cfg.read_bytes()
    pr[str(cfg)] = hashlib.sha256(raw).hexdigest()
    path = Path(json.loads(raw)["geometry"])
    with path.open("rb") as stream:
        pr[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    assert pr[str(path)] == geometry_hash
    geo = load_tube_geometry(path)
    original, om = read_arrays(
        folder / "coupled-83-native-lower-current-and-magnetic-traces-20261118.npz",
        pr,
        keys=["hodge"],
    )
    other, em = read_arrays(
        folder / "physical-lower-return-potentials-all-wide-and-meridional-currents-20261119.npz",
        pr,
        keys=["lower_chi"],
    )
    assert om["geometry_sha256"] == em["geometry_sha256"] == geometry_hash
    k, m, _, _, spline_degree = om["source_rule"]
    assert (k, m) == (em["lower_rule"]["intervals"], em["lower_rule"]["m"])
    scalars = np.concatenate(
        (original["hodge"][:, :, 1], other["lower_chi"][:, :, :5], other["lower_chi"][:, :, 10:]),
        axis=-1,
    )
    basis = SHBasis(degree, degree, legendre_method="scipy")
    # 1 / [(2l+1) * Schmidt norm squared] = 1/(4*pi).
    kernel = np.zeros((len(basis.n), len(bundles)))
    for i, bundle in enumerate(bundles):
        for t, dl, omega in ClosedRibbonBundle(**bundle).boundary_arcs(geo, arc_order):
            kernel[:, i] += perimeter_harmonics(t["points"], dl, omega, basis)[0][2] / (4 * np.pi)
    shape = splines(k, spline_degree)
    count = len(shape.c)
    weights = np.zeros((*scalars.shape[:2], len(bundles) + 1))
    integral = np.zeros(len(bundles) + 1)
    z, wz = roots_legendre(order)
    q_edges = np.unique(shape.t)
    longitudes = np.arange(nv) * (2 * np.pi / nv)
    for region in ("closed", "cap"):
        edges = (
            np.arcsin(q_edges * np.sqrt(INNER / (OUTER - (OUTER - INNER) * q_edges**2)))
            if region == "closed"
            else 2 * np.arcsin(np.sqrt(q_edges / 2))
        )
        edges[[0, -1]] = 0.0, np.pi / 2
        half = np.diff(edges) / 2
        a = ((edges[:-1] + half)[:, None] + half[:, None] * z).ravel()
        da = (half[:, None] * wz).ravel()
        for start in range(0, len(a), 48):
            angles = a[start : start + 48]
            B = shape(meridian(angles, region)[0])
            aa, vv = np.broadcast_arrays(angles[:, None], longitudes[None, :])
            labels = np.column_stack((aa.ravel(), vv.ravel(), np.ones(aa.size)))
            points, jac = tube_jacobian(geo[region], labels)
            for leg in (0, 1):
                cross = np.cross(jac[:, 0, leg], jac[:, 1, leg])
                ds = (
                    np.repeat(da[start : start + len(angles)], nv)
                    * (2 * np.pi / (nv * INNER**2))
                    * np.linalg.norm(cross, axis=1)
                )
                values = source_synthesis(points[:, leg], basis, kernel, method="ducc")
                load = ds[:, None] * np.column_stack((values, np.ones(len(ds))))
                integral += load.sum(0)
                load = fourier_work(load.reshape(len(angles), nv, -1), m)
                patch = CHARTS.index((region, leg))
                indices = np.arange(count)
                if patch < len(CHARTS) // 2:
                    indices = indices[::-1]
                weights[patch * (count - 1) + indices] += (
                    B.T @ load.reshape(len(angles), -1)
                ).reshape(count, 2 * m + 1, -1)
    # The physical kernel has no monopole. Remove a quadrature mean,
    # not a fitted constant from a trajectory or an observed voltage.
    value = weights.reshape(-1, len(integral)).T @ scalars.reshape(-1, scalars.shape[-1])
    return value[:-1] - np.outer(integral[:-1] / integral[-1], value[-1]), integral


def compare(folder, field, poloidal, toroidal, output, rule):
    """Compare nested histories and unrestricted instantaneous rates."""
    pr = {}
    w, wm = read_arrays(field, pr)
    pol, pm = read_arrays(poloidal, pr)
    T, tm = read_arrays(toroidal, pr, keys=["k48-m48_flux"])
    gh = wm["geometry_sha256"]
    assert pm["geometry_sha256"] == tm["geometry_sha256"] == gh
    assert pm["field_weights"] == wm["sha256"] and pm["bundles"] == wm["bundles"]
    assert all(row["bundles"] == wm["bundles"] and len(row["paths"]) == 12 for row in tm["rows"])

    def read(stem, keys):
        data, meta = read_arrays(folder / (stem + "-20261119.npz"), pr, keys=keys)
        assert meta["geometry_sha256"] == gh
        return data

    ell, az = w["degrees"], w["orders"]
    normal = baseline_current_normals(read, ell, az)
    local = read(
        "local-8x32-poloidal-energy-and-ribbon-flux-L192-fine", ["source_normal", "orders"]
    )
    np.testing.assert_array_equal(local["orders"], az)
    normal = np.concatenate((normal, local["source_normal"]), axis=-1)
    partner = read("physical-normal-partner-potentials-25-128", ["orders", "free_potentials"])
    native, kernel_integral = native_lower_rows(folder, wm["bundles"], gh, rule, pr)
    correction = native - w["bare_lower_arc"] @ represented_lower_scalar(read, ell, az)
    zero_normal = pol["zero_normal_flux_by_degree"].sum(1) + T["k48-m48_flux"][12:]
    n = normal.shape[-1]
    signed, fields, rows = [], [], []
    full_rates = {}
    for tag in ("k48-m48", "k64-m80"):
        for quad in ("coarse", "fine"):
            path = folder / f"local-8x32-coupled-{tag}-{quad}-20261119.npz"
            s, sm = observed_history(folder, path, pr)
            assert sm["geometry_sha256"] == gh
            unit = 1e3 * sm["units"]["magnetic_scale_T"] * sm["units"]["reference_radius_m"] ** 2
            for case in (
                key.removesuffix("_transform") for key in s if key.endswith("_transform")
            ):
                h = physical_history(s, case)
                x, v, _, dt = step_response_columns(h, sm)
                ids = np.r_[h["current_ids"], h["local_current_ids"]]
                assert len(ids) == n
                j, jdot = x[ids], v[ids]
                phi = free_boundary_scalars(h, sm, ell, az, np.column_stack((x, v)), partner)
                ph, pv = np.split(phi, 2, axis=-1)
                br = normal @ jdot
                for side, r in enumerate((INNER, OUTER)):
                    br[side] += potential_modes(ell, r, pv[0], -pv[1])[0]
                E = (w["electric_current"] @ j + w["electric_potential"] @ ph[0]) * dt * unit
                H = np.einsum("bsh,sht->bt", w["normal_flux"], br) * dt * unit
                P = zero_normal @ jdot * dt * unit
                bare = correction @ jdot[:103] * dt * unit
                total = E + H + P + bare
                fields.append([E, H, P, bare])
                signed.append(total)
                if quad == "fine" and case == "u8_v32_paired":
                    path = folder / (
                        "local-8x32-all-boundary-harmonics-and-physical-ribbons-"
                        + tag
                        + "-fine-20261119.npz"
                    )
                    control, cm = read_arrays(path, pr)
                    assert cm["trajectory_sha256"] == sm["sha256"] and cm["geometry_sha256"] == gh
                    np.testing.assert_array_equal(control["orders"], az)
                    for q in (5, 9):
                        required = control[f"q{q}_required_normal"]
                        rates = control[f"q{q}_full_current_rate"]
                        free_flux = (
                            np.einsum("bsh,sht->bt", w["normal_flux"], required) * unit * dt
                        )
                        key = f"{tag}_q{q}"
                        full_rates[key + "_normal_only"] = E + free_flux + P + bare
                        full_rates[key + "_full"] = (
                            E
                            + free_flux
                            + (zero_normal @ rates + correction @ rates[:103]) * unit * dt
                        )
                rows.append(
                    dict(
                        shell=tag,
                        source=quad,
                        case=case,
                        trajectory=sm["sha256"],
                        half_second_mV=total[:, 2].tolist(),
                    )
                )
    write_packet(
        output,
        dict(
            signed=np.stack(signed),
            fields=np.stack(fields),
            native_lower=native,
            native_correction=correction,
            kernel_integral=kernel_integral,
            **full_rates,
        ),
        dict(
            scope=__doc__,
            geometry_sha256=gh,
            bundles=wm["bundles"],
            rule=rule,
            rows=rows,
            fields=[
                "electric",
                "total normal field",
                "zero-normal volume field",
                "native lower correction",
            ],
            columns="steady; 0+, 0.5, 5, 20 s (mV); three interval balances (mWb)",
            rate_control="Full two-sphere normal rates through 192 and recoupled current rates at the saved fields. Not a new trajectory.",
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "field", "poloidal", "toroidal", "output"):
        p.add_argument(name, type=Path)
    p.add_argument(
        "--rule",
        nargs=4,
        required=True,
        type=int,
        metavar=("DEGREE", "LONGITUDES", "PANEL", "ARC"),
    )
    a = p.parse_args()
    compare(a.folder, a.field, a.poloidal, a.toroidal, a.output, a.rule)
