"""Magnetic sources of local closed FACs in the actual IGRF geometry.

Integrate the two lower return currents and both curved volume legs.
Split at the physical spline knots, not at the positions of test loops.
The DF tangential source generates the poloidal field. Separate radial
source moments give an independent measurement of toroidal ribbon flux;
they do not replace the native shell field used in the evolution.
"""

import argparse
import hashlib
import json
from functools import partial
from pathlib import Path

import numpy as np
from experiments.igrf.closed_tube_currents import (
    closed_return_trace,
    closed_shell_source_moments,
    local_longitude_transport,
)
from kompe import SHBasis
from scipy.fft import dct
from scipy.special import roots_legendre
from scripts.tools.observe_coupled_fields import INNER, OUTER, load_tube_geometry


def source_quadrature(d, radial_cells, longitude_cells, order):
    """Integrate d(beta) dv on the actual support at r = R − d²."""
    r = OUTER - d**2
    u = np.linspace(INNER, OUTER, radial_cells + 1)[1:-1]
    u = u[u > r]
    turning = np.arctan2(np.sqrt(u - r), np.sqrt(OUTER - u))
    edges = np.unique(np.r_[np.linspace(0, np.pi / 2, 9), turning])
    nodes, weights = roots_legendre(order)

    def panels(knots):
        half = 0.5 * np.diff(knots)
        return ((knots[:-1] + half)[:, None] + half[:, None] * nodes).ravel(), (
            half[:, None] * weights
        ).ravel()

    beta, wb = panels(edges)
    v, wv = panels(np.linspace(0, np.pi / 2, longitude_cells // 4 + 1))
    b, v = (a.ravel() for a in np.broadcast_arrays(beta[:, None], v[None, :]))
    return b, v, np.outer(wb, wv).ravel()


def generate(folder, output, cell_grid, band, radial, order, component):
    """Store radial coefficients and physical magnetic scalar traces."""
    inputs = {}
    config = folder / "coupled-regular-cap-n083-L096-20261118.json"
    raw = config.read_bytes()
    inputs[str(config)] = hashlib.sha256(raw).hexdigest()
    cm = json.loads(raw)
    geometry_file = Path(cm["geometry"])
    for path in (
        geometry_file,
        Path("experiments/igrf/closed_tube_currents.py"),
        Path("scripts/tools/check_igrf_spectral_energy.py"),
        Path(__file__),
    ):
        with path.open("rb") as stream:
            inputs[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    assert inputs[str(geometry_file)] == cm["geometry_sha256"]
    geometry = load_tube_geometry(geometry_file)
    basis = SHBasis(band, band, legendre_method="scipy")
    nu, nv = cell_grid
    transport = partial(local_longitude_transport, radial_cells=nu, longitude_cells=nv)
    gap = np.sqrt(OUTER - INNER)
    trace = closed_return_trace(
        geometry, basis, transport, "longitude", *source_quadrature(gap, nu, nv, order)
    )
    n = trace.shape[-1]
    z = 0.5 * gap * (1 + np.cos(np.pi * (np.arange(radial) + 0.5) / radial))
    with output.with_suffix(".npy").open("xb") as stream:
        # Allocate the final array once and transform narrow harmonic
        # slabs. The full radial FAC does not need a second disk copy.
        samples = np.empty((len(z), len(basis.n), n))
        for k, d in enumerate(z):
            nodes = source_quadrature(d, nu, nv, order)
            moments = closed_shell_source_moments(
                geometry, basis, transport, d, *nodes, components=(component,)
            )
            samples[k] = moments[0 if component == "radial" else 1]
            if k % 16 == 0:
                print(f"source shell {k + 1}/{radial}", flush=True)
        for start in range(0, len(basis.n), 384):
            slab = samples[:, start : start + 384]
            slab[:] = dct(slab, type=2, axis=0) / radial
        samples[0] *= 0.5
        np.save(stream, samples)
    traces = output.with_name(output.stem + "-traces.npz")
    with traces.open("xb") as stream:
        np.savez(stream, degrees=basis.n, orders=basis.m, chi_U=trace)
    for path in (output.with_suffix(".npy"), traces):
        with path.open("rb") as stream:
            inputs[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    with output.open("x") as stream:
        json.dump(
            dict(
                scope=__doc__,
                geometry_sha256=cm["geometry_sha256"],
                grid=cell_grid,
                component=component,
                degree=band,
                radial=radial,
                panel_order=order,
                provenance=inputs,
                executed_source=Path(__file__).read_text(),
                full_model_accepted=False,
            ),
            stream,
            indent=2,
            allow_nan=False,
        )
    print(output, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--grid", nargs=2, type=int, required=True, metavar=("APEX", "LONGITUDE"))
    parser.add_argument("--degree", type=int, required=True)
    parser.add_argument("--radial", type=int, required=True)
    parser.add_argument("--order", type=int, required=True)
    parser.add_argument("--component", choices=("radial", "df"), default="df")
    a = parser.parse_args()
    generate(a.case, a.output, a.grid, a.degree, a.radial, a.order, a.component)
