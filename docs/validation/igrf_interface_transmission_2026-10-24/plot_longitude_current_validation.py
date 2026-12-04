"""Show boundary fields and local checks of one IGRF step."""

import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from kompe import SHBasis
from scripts.tools.check_igrf_spectral_energy import source_synthesis
from scripts.tools.check_igrf_tube_field import tube_jacobian
from scripts.tools.observe_coupled_fields import INNER, OUTER, load_tube_geometry, read_arrays


def geographic(x):
    """Return longitude and geocentric latitude in degrees."""
    return np.degrees(np.arctan2(x[:, 1], x[:, 0])), np.degrees(
        np.arctan2(x[:, 2], np.hypot(x[:, 0], x[:, 1]))
    )


def figures(folder):
    """Plot the two boundary fields and independent physical checks."""
    p = {}

    def report(n):
        file = folder / (n + "-20261119.json")
        raw = file.read_bytes()
        p[str(file)] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    key = "k64-m80"
    tr = report("equilibrated-longitude-current-step-" + key)
    b, br = read_arrays(
        folder / ("longitude-step-resolved-boundary-fields-and-currents-" + key + "-20261119.npz"),
        p,
        keys=[
            "both_Br_nT",
            "degrees",
            "orders",
            "both_k64-m80_volume_line",
            "both_k64-m80_volume_fac",
            "both_k64-m80_volume_sheet",
        ],
    )
    ribbon, rr = read_arrays(
        folder / ("longitude-step-independent-fifteen-physical-ribbons-" + key + "-20261119.npz"),
        p,
        keys=["both_q64_induced", "parent_q64_induced", "both_q48_induced"],
    )
    en = report("longitude-step-total-and-induced-energy-" + key)
    assert all(r["trajectory_sha256"] == tr["sha256"] for r in (br, rr, en))
    geom = report("closed-circuit-physical-trial-sources-L192-k192-q32")
    cfg = json.loads((folder / "coupled-regular-cap-n083-L096-20261118.json").read_text())
    gp = Path(cfg["geometry"])
    with gp.open("rb") as f:
        p[str(gp)] = hashlib.file_digest(f, "sha256").hexdigest()
    assert p[str(gp)] == geom["geometry_sha256"] == tr["geometry_sha256"]
    g = load_tube_geometry(gp)
    Y = SHBasis(192, 192, legendre_method="scipy")
    np.testing.assert_array_equal(b["degrees"], Y.n)
    np.testing.assert_array_equal(b["orders"], Y.m)
    # Cell-centred geographic grid; no blurring or polar extrapolation.
    lon = -180 + 360 * (np.arange(512) + 0.5) / 512
    lat = -90 + 180 * (np.arange(256) + 0.5) / 256
    v, t = np.meshgrid(np.radians(lon), np.radians(lat))
    xyz = np.column_stack(
        tuple(a.ravel() for a in (np.cos(v) * np.cos(t), np.sin(v) * np.cos(t), np.sin(t)))
    )
    change = (b["both_Br_nT"][:, :, -1] - b["both_Br_nT"][:, :, 0]).T
    values = source_synthesis(xyz, Y, change, method="ducc").reshape(len(lat), len(lon), 2)
    anchors = np.arange(20, len(xyz), 17313)
    direct = source_synthesis(xyz[anchors], Y, change, method="direct")
    np.testing.assert_allclose(direct, values.reshape(-1, 2)[anchors], rtol=2e-8, atol=2e-10)
    seq = np.linspace(0, 2 * np.pi, 721)

    def interface(frac):
        chart = np.column_stack((np.full_like(seq, np.pi / 2), seq, np.full_like(seq, frac)))
        return tube_jacobian(g["closed"], chart)[0]

    def curve(ax, x, **kw):
        ll, la = geographic(x)
        la = la.copy()
        la[np.r_[False, abs(np.diff(ll)) > 180]] = np.nan
        ax.plot(ll, la, **kw)

    fig, axs = plt.subplots(2, 1, figsize=(9.0, 6.6), layout="constrained")
    for side, ax in enumerate(axs):
        val = values[:, :, side]
        vmax = abs(val).max()
        mesh = ax.imshow(
            val,
            origin="lower",
            extent=(-180, 180, -90, 90),
            aspect="auto",
            interpolation="nearest",
            cmap="RdBu_r",
            vmin=-vmax,
            vmax=vmax,
        )
        fig.colorbar(mesh, ax=ax, shrink=0.86, pad=0.02, label="Change in radial field (nT)")
        sc = interface(1 - side)
        for j in range(2 if side == 0 else 1):
            curve(ax, sc[:, j], color="#242424", linestyle="--", lw=0.9)
        if not side:
            for j, idx in enumerate((5, 6, 9)):
                c = geom["bundles"][idx]
                ang = np.arcsin(np.sqrt((c["apex"] - INNER) / (OUTER - INNER)))
                pts = tube_jacobian(g["closed"], np.array([[ang, c["longitude"], 1.0]]))[0][0]
                ll, la = geographic(pts)
                ax.scatter(
                    ll,
                    la,
                    s=29,
                    marker=["o", "s", "^"][j],
                    facecolors="none",
                    edgecolors="#181818",
                    lw=1,
                    label=f"C{idx}",
                )
            ax.legend(
                loc="lower left",
                ncols=3,
                framealpha=0.80,
                fontsize=8,
                handletextpad=0.15,
                columnspacing=0.6,
            )
        ax.set(
            xlim=(-180, 180),
            ylim=(-90, 90),
            xticks=np.arange(-180, 181, 60),
            yticks=np.arange(-90, 91, 45),
            ylabel="Geocentric latitude (°)",
            title=(
                "A   Ionosphere: both ends of the three closed test circuits"
                if not side
                else "B   Upper boundary: the grazing curve"
            ),
        )
    axs[1].set_xlabel("Geographic longitude (°)")
    fig.suptitle("Radial-field response at 20 s after the upper-boundary step", fontsize=14)

    def save(figure, stem):
        with (folder / (stem + "-20261119.png")).open("xb") as f:
            figure.savefig(f, dpi=155, format="png")
        plt.close(figure)

    save(fig, "longitude-step-resolved-radial-fields")
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.4), layout="constrained")
    ax, bx, cx, dx = axes.ravel()
    xx = np.arange(12)
    for c, marker, lab in [("parent", "o", "Original"), ("both", "s", "Enriched")]:
        vals = ribbon[c + "_q64_induced"]
        ax.plot(xx, vals[:12, 0], marker, ms=5, label=lab, alpha=0.85)
        broad = np.asarray(
            next(r for r in tr["rows"] if r["case"] == c)["withheld_rms_mV_then_mWb"][:4]
        )
        bx.plot(tr["times_s"], broad, marker + "-", ms=5, label=lab)
    ax.axhline(0, color=".5", lw=0.75)
    ax.legend(frameon=False, ncols=2, fontsize=8)
    ax.set(
        title="A   Signed switch-on error on 12 thin ribbons",
        xlabel="Prespecified ribbon number",
        ylabel="Faraday imbalance (mV)",
        xticks=xx,
        xticklabels=xx + 1,
    )
    bx.set(
        title="B   Response on three withheld 250 km circuits",
        yscale="log",
        ylabel="Faraday RMS (mV)",
        xlabel="Time after step (s)",
        xticks=[0, 5, 10, 15, 20],
    )
    bx.legend(frameon=False, fontsize=8)
    settings = report("complete-volume-ampere-enclosures-" + key)["path_settings"]
    pick = np.array([r["edge_order"] == 8 for r in settings])
    cross = np.array([r["apex"][0] < OUTER < r["apex"][1] for r in settings])[pick]
    lhs = b["both_k64-m80_volume_line"][pick, :4]
    rhs = (b["both_k64-m80_volume_fac"] + b["both_k64-m80_volume_sheet"])[pick, :4]
    for sel, marker, label in ((~cross, ".", "One side"), (cross, "x", "Crosses sheet")):
        cx.scatter(
            rhs[sel, 1], 1e3 * (lhs[sel, 1] - rhs[sel, 1]), s=19, marker=marker, label=label
        )
    cx.axhline(0, color=".5", lw=0.75)
    cx.set(
        title="C   Ampère test on 96 interior loops at 0.5 s",
        xlabel="Transported volume + sheet current (A)",
        ylabel="Magnetic circulation − current (mA)",
    )
    cx.legend(frameon=False, fontsize=8)
    row = next(r for r in en["cases"] if r["case"] == "both")
    res = next(r for r in row["field_measurements"] if r["rule"] == tr["rule"])
    a = np.arange(3)
    for off, k, title in (
        (-0.18, "imbalance_J", "Total"),
        (0.18, "induced_imbalance_J", "Perturbation only"),
    ):
        dx.bar(a + off, res[k], 0.36, label=title)
    dx.set(
        title="D   Field-energy change minus boundary input",
        ylabel="Energy imbalance (J)",
        xlabel="Integration interval (s)",
        xticks=a,
        xticklabels=["0–0.5", "0.5–5", "5–20"],
    )
    dx.legend(frameon=False, fontsize=8)
    for ax in axes.ravel():
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color=".91")
        ax.set_axisbelow(True)
    fig.suptitle(
        "One enriched IGRF trajectory: local Faraday, current, and energy tests", fontsize=14
    )
    save(fig, "longitude-step-local-and-global-validation")
    return dict(
        trajectory_sha256=tr["sha256"],
        geometry_sha256=tr["geometry_sha256"],
        provenance=p,
        max_map_abs_nT=np.max(abs(values), axis=(0, 1)).tolist(),
        geographic_grid=[len(lat), len(lon)],
        direct_synthesis_max_nT=float(abs(direct - values.reshape(-1, 2)[anchors]).max()),
    )


if __name__ == "__main__":
    folder = Path(__file__).parent
    results = figures(folder)
    with (folder / "longitude-step-plotted-physical-fields-20261119.json").open("x") as f:
        json.dump(results, f, indent=2)
