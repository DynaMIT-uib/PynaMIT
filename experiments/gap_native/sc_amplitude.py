"""Compare amplitudes on 24 October 2011 without gain or lag fits."""

import datetime as dt

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

from experiments.gap_native.sc_earth import PROFILES, SPHERE, feedback, induced
from experiments.gap_native.sc_ground import (
    _positions,
    contrast,
    definitive,
    ground_rows,
    minute_means,
    observations,
    rates,
    rms,
    score,
)
from experiments.gap_native.sc_native import native_ground, remix_caps
from experiments.gap_native.sc_replay import (
    EPOCH,
    RE,
    TIMES,
    assemble,
    background,
    conductances,
    discretization,
    dong_fields,
    reference,
    replay,
    terminals,
    tie_snapshot,
)
from pynamit.workflows.mage.gamera import _geographic_grid_in_sm

MINUTE = np.arange(29, 34) * 60
RAPID = np.arange(1800, 1981)


def drivers(chart, archive):
    """Use one weak Neumann continuation for all current responses."""
    mesh, fine = terminals(chart), terminals(chart, rows=36)
    b, e = dong_fields(np.vstack((mesh.xyz, fine.xyz)), TIMES, archive)
    db, quad = np.split(b, [len(mesh.xyz)], axis=1)
    v, i, _ = reference(mesh, db, e[:, : len(mesh.xyz)], quadrature=(fine, quad))
    return v, i


def forward(archive, output):
    """Save independent controls before reading any station records."""
    output.mkdir(parents=True, exist_ok=True)
    chart = background("igrf", 24, epoch=EPOCH)
    v, i = drivers(chart, archive)
    (tie,) = archive.glob("11OcA_sech_tie*nc")
    sheet = conductances(tie)

    def build(mapping, degree=6, order=4, mass=False):
        return assemble(
            chart,
            **discretization(degree, order),
            order=2 if mass else 0,
            speed=0,
            snapshot=tie_snapshot(tie, index=149) if mass else None,
            conductance=mapping,
            trace_modes=(48, 11),
        )

    base = build(sheet)
    for name, voltage, current in (("stiff", v, i), ("jump", 0 * v, i), ("voltage", v, 0 * i)):
        # Both reference terms excite the complete current system.
        np.savez(output / f"{name}.npz", **replay(base, TIMES, voltage, current))
    for name, profile in PROFILES.items():
        np.savez(output / f"return_{name}.npz", **feedback(base, TIMES, v, i, profile))
    np.savez(output / "return_8.npz", **feedback(base, TIMES, v, i, PROFILES["BC"], degree=8))
    controls = dict(
        tie31=conductances(tie, 185),
        tie33=conductances(tie, 197),
        unfloored=conductances(tie, floor=False),
        uniform=None,
        remix=remix_caps(archive, sheet),
        fine=sheet,
        mass=sheet,
    )
    for name, mapping in controls.items():
        model = build(mapping, 12, 7) if name == "fine" else build(mapping, mass=name == "mass")
        np.savez(output / f"{name}.npz", **replay(model, TIMES, v, i))


def station_fields(output, archive, coords):
    """Return station NED in nT. CHIMP is an independent prediction."""
    regular, n = ground_rows(coords, vertical=True)
    perfect, _ = ground_rows(coords, SPHERE, vertical=True)
    irregular = (regular - perfect) / (SPHERE / RE) ** (2 * n + 1)
    native = native_ground(archive / "storm2.deltab.h5", coords)
    idx = np.isin(native["times"], TIMES)
    np.testing.assert_array_equal(native["times"][idx], TIMES)
    fields = {"CHIMP": (TIMES, native["xyz"][..., idx])}
    runs = {"MAGE": dict(times=TIMES, br=native["br"][idx])}
    for key in (
        "stiff",
        "jump",
        "voltage",
        "tie31",
        "tie33",
        "unfloored",
        "uniform",
        "remix",
        "fine",
        "mass",
        "return_Quebec",
        "return_BC",
        "return_8",
    ):
        with np.load(output / f"{key}.npz") as run:
            runs[key] = dict(run)
    np.testing.assert_allclose(
        runs["stiff"]["br"], runs["jump"]["br"] + runs["voltage"]["br"], atol=1e-10
    )
    for key, run in runs.items():
        t, br = run["times"], run["br"].T
        primary = regular @ br
        if "induced" in run:
            fields[key] = t, primary + irregular @ run["induced"].T
            continue
        fields[key] = t, primary
        if key in ("stiff", "MAGE"):
            fields[key + "_perfect"] = t, perfect @ br
        for name, profile in PROFILES.items():
            knots, secondary = induced(run, profile)
            fields[key + "_" + name] = knots, interp1d(t, primary)(knots) + irregular @ secondary.T
    return fields


def compare(archive, iaf, seconds, output):
    """Score signed changes on the fixed spacecraft clock."""
    minute, rapid = definitive(iaf), observations(iaf, seconds)
    coords = np.column_stack([minute["coords"], rapid["coords"]])
    _, lon, rho, z = _positions(coords)
    lat, _ = _geographic_grid_in_sm(
        np.degrees(np.arctan2(z, rho)),
        np.degrees(lon),
        dt.datetime(2011, 10, 24, 18, 25, tzinfo=dt.timezone.utc),
    )
    fields = station_fields(output, archive, coords)
    split = len(minute["codes"])
    measured = (
        np.diff(minute["xyz"][..., np.isin(minute["seconds"], MINUTE)], axis=-1) / 60,
        rates(rapid["seconds"], rapid["xyz"], RAPID),
    )
    rows = []
    traces = [{"observed": x} for x in measured]
    for delay in (45, 40, 50):
        for name, (t, b) in fields.items():
            if delay != 45 and name not in ("stiff", "stiff_BC", "stiff_Quebec", "CHIMP"):
                continue
            label = name if delay == 45 else f"{name}_{delay}s"
            traces[0][label] = np.diff(minute_means(t, b[:split], delay), axis=-1) / 60
            traces[1][label] = rates(t + delay, b[split:], RAPID)
    for j, (dataset, values, latitude) in enumerate(
        zip((minute, rapid), traces, np.split(lat, [split]), strict=True)
    ):
        centers = RAPID if j else MINUTE[:-1] + 30
        all_sites = np.ones(len(latitude), bool)
        groups = dict(
            all=all_sites,
            low=abs(latitude) < 30,
            mid=(abs(latitude) >= 30) & (abs(latitude) < 60),
            high=abs(latitude) >= 60,
        )
        if not j:
            groups["minute_only"] = ~np.isin(dataset["codes"], rapid["codes"])
        windows = {"full": np.ones(len(centers), bool)}
        if j:
            windows.update(first=abs(centers - 1840) <= 30, second=abs(centers - 1930) <= 30)
        for band, sites in groups.items():
            for window, use in windows.items():
                for component, axes in (("H", slice(2)), ("Z", slice(2, 3))):
                    chosen = {k: x[sites, axes][..., use] for k, x in values.items()}
                    obs = chosen["observed"]
                    for key, x in chosen.items():
                        r = score(obs, x, centers[use])
                        paired = contrast(obs, chosen["stiff"], x)
                        rows.append(
                            dict(
                                cadence="20s" if j else "minute",
                                band=band,
                                sites=len(obs),
                                window=window,
                                component=component,
                                model=key,
                                measured=rms(obs),
                                **r,
                                spread=paired["spread"],
                                better=paired["better_sites"],
                            )
                        )
    return pd.DataFrame(rows), traces
