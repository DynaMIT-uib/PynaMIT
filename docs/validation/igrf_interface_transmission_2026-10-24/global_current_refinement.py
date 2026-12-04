"""A nested global FAC refinement on the same closed IGRF field lines.

Extend the existing meridional polynomial/Fourier trial from (2,2) to
(3,3). The 13 additional directions comprise new apex, new longitude,
and mixed orders. No measurement chooses their positions or shapes.
The same transported return and its apex derivative define the two
ionospheric sheet currents and the volume FAC, respectively.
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
    longitude_transport,
    meridional_transport,
)
from kompe import SHBasis
from scipy.fft import dct
from scipy.special import roots_legendre
from scripts.tools.observe_coupled_fields import INNER, OUTER, load_tube_geometry


def extension_modes():
    """Return the extra apex degrees and signed longitude orders."""
    p = np.repeat(np.arange(4), 7)
    m = np.tile([0, 1, -1, 2, -2, 3, -3], 4)
    keep = (p == 3) | (abs(m) == 3)
    return keep, np.column_stack((p[keep], m[keep]))


def transport(apex, longitude):
    """Apex return and FAC per du dv in the extended global trial."""
    keep, _ = extension_modes()
    return tuple(a[..., keep] for a in meridional_transport(apex, longitude, 3, 3))


def added_longitude_transport(apex, longitude, *, order):
    """Add the FAC Fourier pairs above order eight."""
    return tuple(a[..., 16:] for a in longitude_transport(apex, longitude, order))


def sources(folder, directory, radial, meridian_order, nv, *, longitude_order=None):
    """Prepare the actual radial and poloidal sources at degree 192."""
    pr = {}
    cfg = folder / "coupled-regular-cap-n083-L096-20261118.json"
    raw = cfg.read_bytes()
    pr[str(cfg)] = hashlib.sha256(raw).hexdigest()
    cm = json.loads(raw)
    path = Path(cm["geometry"])
    for source in (
        path,
        Path(__file__),
        Path("experiments/igrf/closed_tube_currents.py"),
        Path("scripts/tools/check_igrf_spectral_energy.py"),
    ):
        with source.open("rb") as f:
            pr[str(source)] = hashlib.file_digest(f, "sha256").hexdigest()
    assert pr[str(path)] == cm["geometry_sha256"]
    geo = load_tube_geometry(path)
    basis = SHBasis(192, 192, legendre_method="scipy")
    if longitude_order is None:
        _, labels = extension_modes()
        current, direction = transport, "apex"
        parent, trial = [2, 2], [3, 3]
        scope = __doc__
    else:
        if longitude_order <= 8:
            raise ValueError("The existing periodic FAC already includes orders 1 through 8.")
        modes = np.arange(9, longitude_order + 1)
        labels = np.column_stack((modes, -modes)).ravel()
        current, direction = partial(added_longitude_transport, order=longitude_order), "longitude"
        parent, trial = 8, longitude_order
        scope = (
            "Nested periodic FACs with the same normalized apex density and both lower returns."
        )
    rule = [radial, meridian_order, nv]
    geometry_hash = cm["geometry_sha256"]
    key = hashlib.sha256(
        json.dumps([labels.tolist(), rule, pr], sort_keys=True).encode()
    ).hexdigest()
    mu, w = roots_legendre(meridian_order)
    b, v = (
        a.ravel()
        for a in np.broadcast_arrays((mu[:, None] + 1) * np.pi / 4, 2 * np.pi * np.arange(nv) / nv)
    )
    weight = np.repeat(w * np.pi / 4 * (2 * np.pi / nv), nv)
    trace = closed_return_trace(geo, basis, current, direction, b, v, weight)
    gap = np.sqrt(OUTER - INNER)
    radii = gap * (1 + np.cos(np.pi * (np.arange(radial) + 0.5) / radial)) / 2
    directory.mkdir(exist_ok=True)
    for i, r in enumerate(radii):
        shell = directory / f"shell-{i:03d}.npz"
        if shell.exists():
            with np.load(shell) as z:
                assert str(z["key"]) == key
        else:
            jr, df = closed_shell_source_moments(geo, basis, current, r, b, v, weight)
            with shell.open("xb") as f:
                np.savez(f, key=key, jr=jr, df=df)
        if i % 16 == 0:
            print(f"Global FAC sources: shell {i + 1}/{radial}", flush=True)
    for component in ("df", "jr"):
        target = directory / (component + ".npy")
        trace_file = directory / (component + "-traces.npz")
        data = np.empty((radial, len(basis.n), len(labels)))
        for i in range(radial):
            with np.load(directory / f"shell-{i:03d}.npz") as z:
                assert str(z["key"]) == key
                data[i] = z[component]
        for i in range(0, len(basis.n), 384):
            block = data[:, i : i + 384]
            block[:] = dct(block, type=2, axis=0) / radial
        data[0] *= 0.5
        with target.open("xb") as f:
            np.save(f, data)
        with trace_file.open("xb") as f:
            np.savez(f, chi_U=trace, degrees=basis.n, orders=basis.m)
        related = dict(pr)
        for f in (target, trace_file):
            with f.open("rb") as stream:
                related[str(f)] = hashlib.file_digest(stream, "sha256").hexdigest()
        with (directory / (component + ".json")).open("x") as stream:
            json.dump(
                dict(
                    scope=scope,
                    geometry_sha256=geometry_hash,
                    degree=192,
                    modes=labels.tolist(),
                    parent=parent,
                    trial=trial,
                    direction=direction,
                    rule=rule,
                    component=component,
                    provenance=related,
                    executed_source=Path(__file__).read_text(),
                ),
                stream,
                indent=2,
            )
    print("Prepared both global FAC source components.", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("directory", type=Path)
    p.add_argument(
        "--longitude-order", type=int, help="Extend periodic instead of meridional FACs."
    )
    p.add_argument(
        "--rule", required=True, type=int, nargs=3, metavar=("RADII", "MERIDIAN", "LONGITUDES")
    )
    a = p.parse_args()
    sources(a.folder, a.directory, *a.rule, longitude_order=a.longitude_order)
