"""Measure periodic FAC flux through twelve independent IGRF ribbons.

Use A=-r Br (n cross grad Y)/[l(l+1)] + r² jr Y n/[l(l+1)].
Both boundary arcs and every traced leg enter. Preserve the separate
potential, volume poloidal and toroidal contributions and their harmonic
bands. These smooth closed currents have no separating sheet.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis
from numpy.polynomial.chebyshev import chebvander
from scripts.tools.check_igrf_source_solve import spherical_arrays
from scripts.tools.closed_circuit_work import perimeter_flux_weights, sampled_perimeter_moments
from scripts.tools.observe_coupled_faraday import observation_knots, ribbon_paths
from scripts.tools.observe_coupled_fields import INNER, OUTER, load_tube_geometry, read_arrays


def observe(folder, q, out, *, local_source=None, radial_source=None):
    """Integrate the vector potential around each full perimeter."""
    pr = {}

    def doc(path):
        raw = path.read_bytes()
        pr[str(path)] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    cfg = doc(folder / "coupled-regular-cap-n083-L096-20261118.json")
    idx = doc(
        folder / "complete-measured-poloidal-work-and-fixed-circuit-flux-through192-20261119.json"
    )
    if (local_source is None) != (radial_source is None):
        raise ValueError("Local magnetic flux needs both physical source components.")
    if local_source is None:
        src, sm = read_arrays(folder / "longitude-mean-return-sources-L192-r128-20261119.npz", pr)
        jr, df = np.moveaxis(src["jr_sqrtRminusR_jdf"], 1, 0)
    else:

        def source(path, component):
            meta = doc(path)
            kind = meta.get("component", "df")
            assert kind == component or (component == "radial" and kind == "jr")
            coeff = path.with_suffix(".npy")
            trace = path.with_name(path.stem + "-traces.npz")
            for f in [coeff, trace]:
                with f.open("rb") as stream:
                    pr[str(f)] = hashlib.file_digest(stream, "sha256").hexdigest()
                assert pr[str(f)] == meta["provenance"][str(f)]
            with np.load(trace) as z:
                arrays = {k: z[k] for k in z.files}
            return np.load(coeff, mmap_mode="r"), arrays, meta

        df, src, sm = source(local_source, "df")
        jr, control, rm = source(radial_source, "radial")
        trial = "modes" if "modes" in sm else "grid"
        assert rm["geometry_sha256"] == sm["geometry_sha256"] and rm[trial] == sm[trial]
        assert df.shape == jr.shape
        for k in ("degrees", "orders", "chi_U"):
            np.testing.assert_array_equal(src[k], control[k])
    solid, hm = read_arrays(
        folder / "coupled-solid-potential-ribbon-moments-L256-20261118.npz",
        pr,
        keys=["degrees", "orders", f"rule_{2 * q if q == 48 else 192}"],
    )
    geom = Path(cfg["geometry"])
    with geom.open("rb") as f:
        pr[str(geom)] = hashlib.file_digest(f, "sha256").hexdigest()
    gh = pr[str(geom)]
    assert (
        gh
        == cfg["geometry_sha256"]
        == sm["geometry_sha256"]
        == idx["geometry_sha256"]
        == hm["geometry_sha256"]
    )
    assert hm["paths"] == idx["paths"]
    geo = load_tube_geometry(geom)
    kn = observation_knots(cfg["options"])
    ell = src["degrees"]
    small = ell <= 96
    lower_basis = SHBasis(96, 96, legendre_method="scipy")
    h = SHBasis(192, 192, min_degree=97, legendre_method="scipy")
    np.testing.assert_array_equal(lower_basis.m, src["orders"][small])
    np.testing.assert_array_equal(h.m, src["orders"][~small])
    np.testing.assert_array_equal(solid["orders"][solid["degrees"] <= 192], src["orders"])
    nr = len(df)
    groups = ((1, 24), (25, 64), (65, 96), (97, 128), (129, 160), (161, 192))
    ans = np.empty((len(groups), 3, 12, df.shape[-1]))
    replay = []
    for i, (reg, leg, _, _, ub, vb) in enumerate(idx["paths"]):
        _, x, r, dl = ribbon_paths(geo, reg, leg, ub, vb, kn, order=q)
        radii, moments = sampled_perimeter_moments(lower_basis, x, r, dl)
        trace, low = perimeter_flux_weights(
            lower_basis, radii, moments, source_order=nr, green_order=320
        )
        scalar = solid[f"rule_{2 * q if q == 48 else 192}"][i, 0][:, solid["degrees"] <= 192]
        replay.append(float(abs(trace - scalar[:, small]).max()))
        # A_r carries the toroidal field. Spherical boundary arcs have
        # identically zero radial tangent, not a small angle to average.
        n = h.n * (h.n + 1)
        high_jr = np.zeros((nr, len(n)))
        inside = np.flatnonzero((r != INNER) & (r != OUTER))
        for k in range(0, len(inside), 24):
            sl = inside[k : k + 24]
            _, normal, y, _ = spherical_arrays(x[sl], h, include_gradient=False)
            dr = np.einsum("pi,pi->p", dl[sl], normal)
            z = 2 * np.sqrt((OUTER - r[sl]) / (OUTER - INNER)) - 1
            high_jr += chebvander(z, nr - 1).T @ ((r[sl] ** 2 * dr)[:, None] * y / n[None, :])
        path = (
            folder
            / "measured-poloidal-current-band-097-192-20261119.parts"
            / f"perimeter-q{q}-path{i:02d}.npy"
        )
        with path.open("rb") as f:
            pr[str(path)] = hashlib.file_digest(f, "sha256").hexdigest()
        assert pr[str(path)] == idx["prepared_sha256"][str(path)]
        # These are geometric Green weights for any source coefficients,
        # not the response of the old magnetic trajectory.
        high_df = np.load(path, mmap_mode="r")[:nr]
        for b, (lo, hi) in enumerate(groups):
            at = (ell >= lo) & (ell <= hi)
            ans[b, 0, i] = np.einsum("sh,shf->f", scalar[:, at], src["chi_U"][:, at, :])
            which = small if hi <= 96 else ~small
            sub = (ell[which] >= lo) & (ell[which] <= hi)
            wr, wd = (low[:, 0], low[:, 1]) if hi <= 96 else (high_jr, high_df)
            for k, (W, coeff) in enumerate(((wr, jr), (wd, df))):
                C = np.asarray(coeff[:, at])
                ans[b, 1 + k, i] = np.einsum("nh,nhf->f", W[:, sub], C, optimize=True)
        print("Perimeter", i + 1, flush=True)
    with out.with_suffix(".npz").open("xb") as f:
        np.savez_compressed(f, flux=ans, bands=groups)
    with out.with_suffix(".npz").open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    with out.open("x") as f:
        json.dump(
            dict(
                scope=__doc__,
                sha256=sha,
                geometry_sha256=gh,
                paths=idx["paths"],
                bands=groups,
                axes="band, potential/toroidal/poloidal, path, phase; dimensionless magnetic flux",
                path_order=q,
                low_harmonic_geometric_replay_max=replay,
                provenance=pr,
                executed_source=Path(__file__).read_text(),
                full_model_accepted=False,
            ),
            f,
            indent=2,
            allow_nan=False,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("order", type=int, choices=(48, 64))
    p.add_argument("output", type=Path)
    p.add_argument("--local-source", type=Path)
    p.add_argument("--radial-source", type=Path)
    a = p.parse_args()
    observe(
        a.folder, a.order, a.output, local_source=a.local_source, radial_source=a.radial_source
    )
