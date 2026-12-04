"""Show added FAC and magnetic-field change on a closed IGRF leg.

Use coordinates of the actual field-line chart, not geographic latitude.
The FAC panel contains only the new currents. The normal magnetic-field
panel contains the entire change between two separately solved models.
"""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from experiments.igrf.closed_tube_currents import local_longitude_transport
from extend_longitude_potentials import write_packet
from global_current_refinement import added_longitude_transport
from kompe import MU0, SHBasis
from longitude_trajectory_fields import observed_history
from scripts.tools.check_igrf_spectral_energy import source_synthesis
from scripts.tools.check_igrf_tube_field import tube_jacobian
from scripts.tools.observe_coupled_fields import INNER, OUTER, load_tube_geometry, read_arrays


def compare(folder, tag, destination, *, periodic=False):
    """Plot the half-second induced fields with matched provenance."""
    pr = {}

    def meta(path):
        raw = path.read_bytes()
        pr[str(path)] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    cfg = meta(folder / "coupled-regular-cap-n083-L096-20261118.json")
    geom = Path(cfg["geometry"])
    with geom.open("rb") as stream:
        pr[str(geom)] = hashlib.file_digest(stream, "sha256").hexdigest()
    assert pr[str(geom)] == cfg["geometry_sha256"]
    bank = meta(folder / "closed-circuit-physical-trial-sources-L128-k144-q24-20261119.json")
    geo = load_tube_geometry(geom)
    u_edge = np.linspace(INNER, OUTER, 97)
    v_edge = np.linspace(0, 2 * np.pi, 289)
    U, V = np.meshgrid(
        (u_edge[1:] + u_edge[:-1]) / 2, (v_edge[1:] + v_edge[:-1]) / 2, indexing="ij"
    )
    u, v = U.ravel(), V.ravel()
    angle = np.arcsin(np.sqrt((u - INNER) / (OUTER - INNER)))
    x, jac = tube_jacobian(geo["closed"], np.column_stack((angle, v, np.ones_like(v))))
    area = np.linalg.norm(np.cross(jac[:, 0], jac[:, 1]), axis=-1)
    du_da = (OUTER - INNER) * np.sin(2 * angle)
    if periodic:
        _, fac = added_longitude_transport(u, v, order=16)
        prefix, key = "periodic-FAC-m9-16", "periodic_current_ids"
        markers = meta(folder / "five-closed-circuits-field-weights-r36-q40-20261119.json")[
            "bundles"
        ]
    else:
        _, fac = local_longitude_transport(u, v, 8, 32)
        prefix, key = "local-8x32", "local_current_ids"
        markers = [bank["bundles"][i] for i in (5, 6, 9)]
    basis = SHBasis(192, 192, legendre_method="scipy")
    save = dict(
        apex_edges=u_edge, longitude_edges=v_edge, lower_points=x[:, 0].reshape(*U.shape, 3)
    )
    cases = []
    for label in ("coarse", "fine"):
        stem = f"{prefix}-coupled-{tag}-{label}-20261119"
        s, tr = observed_history(folder, folder / (stem + ".npz"), pr)
        b, mm = read_arrays(
            folder / (stem.replace("coupled", "independent-boundaries-currents") + ".npz"),
            pr,
            keys=["degrees", "orders", "both_Br_nT"],
        )
        parent = (
            f"global-meridional-3x3-independent-boundaries-currents-{tag}-{label}"
            if periodic
            else f"P192-same-history-boundaries-{tag}"
        )
        baseline, bm = read_arrays(
            folder / f"{parent}-20261119.npz", pr, keys=["orders", "both_Br_nT"]
        )
        np.testing.assert_array_equal(baseline["orders"], basis.m)
        b0 = baseline["both_Br_nT"][0, :, 1] - baseline["both_Br_nT"][0, :, 0]
        assert bm["trajectory_sha256"] == tr["parent" if periodic else "parent_history_sha256"]
        assert mm["trajectory_sha256"] == tr["sha256"] and mm["geometry_sha256"] == pr[str(geom)]
        np.testing.assert_array_equal(b["orders"], basis.m)
        assert tr["times_s"][1] == 0.5
        indices = np.searchsorted(s["both_retained"], s[key])
        np.testing.assert_array_equal(s["both_retained"][indices], s[key])
        dj = s["both_state"][indices, 1] - s["both_state"][indices, 0]
        # jr dS = I_v du dv on leg 0. Convert dS from chart-angle
        # units before applying b0/(mu0 r0) to get amperes per m².
        transported = fac @ dj
        unit = tr["units"]["magnetic_scale_T"] / (MU0 * tr["units"]["reference_radius_m"])
        jr = (1e9 * unit * transported * du_da / area[:, 0]).reshape(U.shape)
        br = b["both_Br_nT"][0, :, 1] - b["both_Br_nT"][0, :, 0] - b0
        value = 1e3 * source_synthesis(x[:, 0], basis, br[:, None], method="ducc")[:, 0]
        take = np.arange(127, len(u), 5401)
        direct = 1e3 * source_synthesis(x[take, 0], basis, br[:, None], method="direct")[:, 0]
        np.testing.assert_allclose(value[take], direct, rtol=3e-8, atol=1e-8)
        jr_key = "periodic_jr_nA_m2" if periodic else "local_jr_nA_m2"
        save[label + "_" + jr_key] = jr
        save[label + "_difference_Br_pT"] = value.reshape(U.shape)
        cases.append(
            dict(
                history=tr["sha256"],
                source_rule=label,
                peak_abs_added_FAC_nA_m2=float(abs(jr).max()),
                peak_abs_Br_difference_pT=float(abs(value).max()),
            )
        )
    figures = (jr_key, "difference_Br_pT")
    agreement = {
        k: float(
            np.linalg.norm(save["fine_" + k] - save["coarse_" + k])
            / np.linalg.norm(save["fine_" + k])
        )
        for k in figures
    }
    write_packet(
        destination,
        save,
        dict(
            scope=__doc__,
            geometry_sha256=pr[str(geom)],
            rule=tag,
            current_family=prefix,
            model_time_s=0.5,
            leg=0,
            cases=cases,
            relative_source_rule_change=agreement,
            provenance=pr,
        ),
        source=__file__,
    )
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.8), layout="constrained", sharex=True)
    for ax, key, title, unit, scale in zip(
        axes,
        figures,
        (
            "A   Added field-aligned current: radial component",
            "B   Change in total radial magnetic response",
        ),
        ("fA m⁻²", "fT"),
        (1e6, 1e3),
        strict=True,
    ):
        data = scale * save["fine_" + key]
        limit = np.max(abs(data))
        cb = ax.pcolormesh(
            np.degrees(v_edge),
            u_edge,
            data,
            cmap="RdBu_r",
            vmin=-limit,
            vmax=limit,
            rasterized=True,
        )
        for p in markers:
            ax.plot(
                np.degrees(p["longitude"]),
                p["apex"],
                "o",
                ms=4,
                markerfacecolor="white",
                markeredgecolor="#202b2e",
                lw=0,
            )
        if not periodic:
            ax.axvline(90, color="#4e5c61", lw=0.8, ls="--")
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_ylabel("Apex radius ($R_0$)")
        fig.colorbar(cb, ax=ax, label=unit, pad=0.012)
    axes[-1].set(xlabel="Apex longitude (degrees)", xticks=np.arange(0, 361, 45), xlim=(0, 360))
    fig.savefig(destination.with_suffix(".png"), dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("tag", choices=["k48-m48", "k64-m80"])
    p.add_argument("output", type=Path)
    p.add_argument(
        "--periodic", action="store_true", help="Show the added m=9–16 FAC and total field change."
    )
    a = p.parse_args()
    compare(a.folder, a.tag, a.output, periodic=a.periodic)
