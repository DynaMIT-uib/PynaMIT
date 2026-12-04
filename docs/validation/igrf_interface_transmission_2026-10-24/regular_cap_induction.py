"""Independent Faraday switch test for the regular upper-connected FACs.

A pure-gradient upper step changes neither boundary normal rate at
switch-on. The current rates then see the full zero-normal magnetic
energy. This is an instantaneous consequence of the two boundary laws,
not an elimination of the surface dynamics at later times.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from experiments.igrf.current_harmonics import shell_current_operator
from extend_longitude_potentials import write_packet
from finite_ribbon_balance import radial_path_weights
from kompe import SHBasis
from longitude_current_shell_work import physical_current_sources
from numpy.polynomial.chebyshev import chebvander
from regular_cap_magnetic_work import cap_sources
from scipy.fft import dct
from scripts.tools.closed_circuit_work import sampled_perimeter_moments
from scripts.tools.observe_coupled_faraday import observation_knots, ribbon_paths
from scripts.tools.observe_coupled_fields import INNER, OUTER, load_tube_geometry, read_arrays


def file_sha(path):
    """Identify the exact input to a subsequent magnetic solve."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def radial_sources(folder, coverage, directory, degree, radii, order, longitudes):
    """Expand j_r and t j_DF in harmonics and radial Chebyshev modes.

    t=sqrt(R-r). Project the physical current along the IGRF direction
    on each sphere; there is no radial FAC assumption. The regular
    additions have no prescribed magnetic potential jump or residue.
    Their field's boundary normals are *not* assumed to be zero.
    """
    pr = {}
    geo, _, _, gh = physical_current_sources(folder, pr)
    src, labels, coverage_sha = cap_sources(geo, gh, coverage, pr)
    np.testing.assert_array_equal(src["lifting"], 0)
    code = Path(__file__).read_text()
    for func in (cap_sources, shell_current_operator):
        path = Path(func.__code__.co_filename)
        pr[str(path)] = file_sha(path)
    basis = SHBasis(degree, degree, legendre_method="scipy")
    rule = [radii, order, longitudes]
    key = hashlib.sha256(
        json.dumps([pr, degree, rule, gh, coverage_sha], sort_keys=True).encode()
    ).hexdigest()
    directory.mkdir(exist_ok=True)
    eye = np.eye(src["count"])
    t = np.sqrt(OUTER - INNER) * (1 + np.cos(np.pi * (np.arange(radii) + 0.5) / radii)) / 2
    for i, u in enumerate(t):
        target = directory / f"shell-{i:03d}.npz"
        if target.exists():
            with np.load(target) as saved:
                assert str(saved["key"]) == key and saved["t"] == u
        else:
            op, _ = shell_current_operator(
                geo, basis, OUTER - u * u, src, order=order, longitudes=longitudes, method="ducc"
            )
            jr, _, df = op(eye)
            tmp = target.with_suffix(".partial")
            with tmp.open("wb") as f:
                np.savez(f, key=key, t=u, jr=jr, df=u * df)
            tmp.replace(target)
        if i % 8 == 0:
            print("Volume current shell", i + 1, "/", radii, flush=True)
    for part in ("df", "jr"):
        target = directory / (part + ".npy")
        trace = directory / (part + "-traces.npz")
        info = directory / (part + ".json")
        if info.exists():
            manifest = json.loads(info.read_text())
            assert manifest["key"] == key
            for f in (target, trace):
                assert file_sha(f) == manifest["provenance"][str(f)]
            continue
        a = np.empty((radii, len(basis.n), len(eye)))
        for i in range(radii):
            with np.load(directory / f"shell-{i:03d}.npz") as data:
                a[i] = data[part]
        for i in range(0, len(basis.n), 256):
            b = a[:, i : i + 256]
            b[:] = dct(b, axis=0, type=2) / radii
        a[0] /= 2
        with target.open("xb") as f:
            np.save(f, a)
        with trace.open("xb") as f:
            np.savez_compressed(
                f, chi_U=np.zeros((2, len(basis.n), len(eye))), degrees=basis.n, orders=basis.m
            )
        with info.open("x") as f:
            json.dump(
                dict(
                    scope=radial_sources.__doc__,
                    key=key,
                    source_coverage_sha256=coverage_sha,
                    geometry_sha256=gh,
                    modes=labels.tolist(),
                    component=part,
                    degree=degree,
                    rule=rule,
                    executed_source=code,
                    provenance={**pr, str(target): file_sha(target), str(trace): file_sha(trace)},
                ),
                f,
                indent=2,
            )
    print("Saved physical cap sources:", directory, flush=True)


def perimeters(folder, directory, output, path_order):
    """Integrate the vector potential of the actual zero-normal field.

    A_t = -r B_r (n x grad_Omega Y)/N and A_r = r² j_r Y/N.
    At either boundary B_r=0 and dl_r=0, so the boundary arcs give
    exactly zero in these coordinates. Include the entire curved legs.
    """
    pr = {}
    manifest = directory / "df.json"
    radial = directory / "jr.json"
    d, j = (json.loads(f.read_text()) for f in (manifest, radial))
    assert d["key"] == j["key"]
    df, jr = [np.load(directory / (name + ".npy"), mmap_mode="r") for name in ("df", "jr")]
    for f, meta in ((directory / "df.npy", d), (directory / "jr.npy", j)):
        pr[str(f)] = file_sha(f)
        assert pr[str(f)] == meta["provenance"][str(f)]
    pr.update({str(f): file_sha(f) for f in (manifest, radial)})
    old, cm = read_arrays(folder / "coupled-regular-cap-n083-L096-20261118.npz", pr, keys=[])
    del old
    geometry = Path(cm["geometry"])
    pr[str(geometry)] = file_sha(geometry)
    assert pr[str(geometry)] == d["geometry_sha256"] == cm["geometry_sha256"]
    geo = load_tube_geometry(geometry)
    knots = observation_knots(cm["options"])
    _, rm = read_arrays(
        folder / "full-103-native-toroidal-flux-on-the-original-twelve-k48-rad80-20261119.npz",
        pr,
        keys=[],
    )
    grids, gm = read_arrays(
        folder / "five-closed-circuits-field-weights-r36-q40-20261119.npz",
        pr,
        keys=["degrees", "orders", "radii", "radial_flux"],
    )
    assert gm["geometry_sha256"] == rm["geometry_sha256"] == d["geometry_sha256"]
    basis = SHBasis(d["degree"], d["degree"], legendre_method="scipy")
    ell = np.asarray(basis.n)
    N = ell * (ell + 1)
    keep = grids["degrees"] <= d["degree"]
    np.testing.assert_array_equal(grids["orders"][keep], basis.m)
    nr, nh, n = jr.shape
    assert df.shape == jr.shape and nh == len(ell)
    pol, tor = [], []
    for region, leg, _, _, ub, vb in rm["paths"]:
        _, x, r, dl = ribbon_paths(geo, region, leg, ub, vb, knots, order=path_order)
        inside = (r != INNER) & (r != OUTER)
        r, m = sampled_perimeter_moments(basis, x[inside], r[inside], dl[inside])
        weights = dict(radii=[r], radial_flux=[-r[:, None] * m[:, 1] / N])
        p = radial_path_weights(weights, ell, nr)[0]
        t = 2 * np.sqrt((OUTER - r) / (OUTER - INNER)) - 1
        h = chebvander(t, nr - 1).T @ ((r**2)[:, None] * m[:, 0] / N)
        pol.append(p.ravel() @ df.reshape(-1, n))
        tor.append(h.ravel() @ jr.reshape(-1, n))
    finite = radial_path_weights(
        dict(radii=grids["radii"], radial_flux=grids["radial_flux"][:, :, keep]), ell, nr
    )
    write_packet(
        output,
        dict(
            sharp_poloidal=np.stack(pol),
            sharp_harmonic_toroidal=np.stack(tor),
            finite_poloidal=finite.reshape(len(finite), -1) @ df.reshape(-1, n),
            source_labels=d["modes"],
        ),
        dict(
            scope=perimeters.__doc__,
            geometry_sha256=d["geometry_sha256"],
            paths=rm["paths"],
            bundles=gm["bundles"],
            path_order=path_order,
            source_key=d["key"],
            provenance=pr,
        ),
        source=__file__,
    )
    print("Measured 12 sharp and five finite circuits:", output, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    cmds = p.add_subparsers(required=True)
    s = cmds.add_parser("sources")
    s.set_defaults(action=radial_sources)
    for name in ("folder", "coverage", "directory"):
        s.add_argument(name, type=Path)
    for name in ("degree", "radii", "order", "longitudes"):
        s.add_argument("--" + name, type=int, required=True)
    o = cmds.add_parser("perimeters")
    o.set_defaults(action=perimeters)
    for name in ("folder", "directory", "output"):
        o.add_argument(name, type=Path)
    o.add_argument("--path-order", type=int, required=True)
    options = vars(p.parse_args())
    options.pop("action")(**options)
