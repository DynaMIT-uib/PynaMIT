"""Physical nulls and independent induction checks for a dipole."""

from time import perf_counter

import numpy as np

from experiments.gap_native.angular_maps import map_values, probes
from experiments.gap_native.angular_study import grid_options
from experiments.gap_native.global_fields import RI, background, interior_coefficients
from experiments.gap_native.global_induction import assemble, condense, diagnose, recover, solve
from experiments.gap_native.matched_study import delays
from experiments.gap_native.weak_static import (
    axis_wave,
    closed_fac,
    closed_slope,
    extrapolate,
    static_sheet,
)
from experiments.gap_native.weak_study import COARSE, FINE, ROOT, closed_moments, degree_mask


def axis_model(*, panels=COARSE, hall=8.0, degree=6, rows=48, vacuum=32, cells=64):
    """Use a meridional generator and one filled dipole medium."""
    options = dict(
        grid_options("budget"),
        max_order=0,
        flux_modes=(2, 0),
        sheet_panels=panels,
        degree=degree,
        rows=rows,
        vacuum_degree=vacuum,
        cells=cells,
    )
    return assemble(
        background("dipole", 4),
        **options,
        hall=hall,
        speed=0,
        incoming=axis_wave,
        sample_apex=probes(),
    )


def low_frequency(model, step=5e-5):
    """Separate the static intercept, Kφ/s and j∥/s² coefficients."""
    delay = delays(model)
    currents = []
    sheets = []
    errors = []
    for s in step * np.array([1.0, 2.0, 4.0]):
        state = solve(model, s, return_time=delay)
        d = diagnose(model, state, s)
        currents.append(map_values(model, state, s, longitude_bins=4)["fac"][8:29, 0].real / s)
        sheets.append(np.concatenate(d["sheet"]).real)
        errors.append(d["error"])
    dc, slope = extrapolate(sheets, step)
    first, second = extrapolate(currents, step)
    legs = model["legs"]
    area = np.concatenate([a["w"] * a["foot"]["area"] for a in legs])
    latitude = np.concatenate([a["side"] * np.arccos(np.sqrt(RI / a["apex"])) for a in legs])
    i = (np.arange(len(area)) < sum(len(leg["w"]) for leg in legs[:2])) & (area > 0)
    static = static_sheet(latitude)
    static_error = np.sqrt(
        np.sum(area[:, None] * (dc - static) ** 2) / np.sum(area[:, None] * static**2)
    )
    edges = np.linspace(-np.pi / 2, np.pi / 2, 38)[8:30]
    return dict(
        latitude=latitude[i],
        area=area[i],
        dc=dc[i, 1],
        slope=slope[i, 1],
        analytic=closed_slope(latitude[i]),
        edges=edges,
        first=first,
        second=second,
        normal=np.diff(np.sign(edges) * (np.sqrt(1 + 3 * np.sin(edges) ** 2) - 1)),
        fac=1e9 * closed_fac(edges),
        static_error=static_error,
        work=errors,
    )


def hall_control(hall):
    """Check the ground field sign under Hall reversal."""
    model = axis_model(hall=hall, rows=36)
    s = (1 + 2j * np.pi) / 60
    state = solve(model, s, return_time=delays(model))
    fac = map_values(model, state, s, longitude_bins=4)["fac"][:, 0]
    ground = interior_coefficients(model["space"], state["z"])
    return fac, ground


def transient_degrees(panels, rows, cells, vacuum):
    """Compare weak and cell FAC under magnetic refinement."""
    start = perf_counter()
    model = axis_model(degree=32, panels=panels, rows=rows, cells=cells, vacuum=vacuum)
    time = delays(model)
    degrees = np.arange(4, 33, 2)
    values = []
    for period in (60, 10, 5):
        s = (1 + 2j * np.pi) / period
        system = condense(model, s, return_time=time)
        for n in degrees:
            keep = degree_mask(model["space"], n, len(model["f"]))
            state = recover(*system, keep=keep)
            d = diagnose(model, state, s)
            a = map_values(model, state, s, longitude_bins=4)
            w = closed_moments(model, state, s, d["sheet"])
            values.append(
                dict(
                    fac=a["fac"][8:29, 0],
                    weak=w["weak"][:, 0],
                    east=w["K"][:, 0, 1],
                    rim=a["rim"][0, 0, -1, 0],
                    work=d["error"],
                )
            )
    result = {k: np.stack([x[k] for x in values]) for k in values[0]}
    return dict(
        degrees=degrees,
        elapsed=perf_counter() - start,
        **{k: v.reshape(3, len(degrees), -1) for k, v in result.items()},
    )


def run():
    """Save the asymptotic tests and the Hall sweep."""
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, kw in [
        ("old", dict(panels=None)),
        ("compact", {}),
        ("half", {}),
        ("fine", dict(panels=FINE, degree=10, rows=60, vacuum=48, cells=96)),
        ("vacuum", dict(panels=FINE, degree=10, rows=60, vacuum=64, cells=96)),
    ]:
        start = perf_counter()
        model = axis_model(**kw)
        build = perf_counter() - start
        a = low_frequency(model, step=5e-5 if name == "half" else 1e-4)
        a.update(unknowns=len(model["H"]), build=build)
        if name in ("compact", "fine", "vacuum"):
            # Test actual frequencies as well as the Taylor coefficient.
            periods = np.array([60000.0, 6000.0, 600.0, 60.0, 10.0, 5.0])
            signal = []
            delay = delays(model)
            start = perf_counter()
            for s in (1 + 2j * np.pi) / periods:
                state = solve(model, s, return_time=delay)
                signal.append(map_values(model, state, s, longitude_bins=4)["fac"][8:29, 0])
            a.update(response=signal, periods=periods, elapsed=perf_counter() - start)

        normal = a["normal"]
        error = np.sqrt(
            np.average((a["second"] - a["fac"]) ** 2, weights=normal)
            / np.average(a["fac"] ** 2, weights=normal)
        )
        print(name, "relative FAC coefficient error", error, flush=True)
        np.savez_compressed(ROOT / ("axis-" + name + ".npz"), **a)
    for name, options in [("basic", (COARSE, 60, 64, 48)), ("resolved", (FINE, 90, 96, 64))]:
        np.savez_compressed(ROOT / f"degrees-{name}.npz", **transient_degrees(*options))
    hall = np.array([0.0, 0.01, 0.02, 8.0, -8.0])
    fac, ground = zip(*(hall_control(h) for h in hall), strict=True)
    np.savez_compressed(ROOT / "hall.npz", hall=hall, fac=fac, ground=ground)


if __name__ == "__main__":
    run()
