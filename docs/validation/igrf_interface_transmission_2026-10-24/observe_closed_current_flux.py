"""Test a saved induction trajectory with an independent closed current.

Integrate its volume FAC and both lower sheet returns against the actual
vector potential A_r = r² j_r Y/N, A_t = -r Br (n × grad Y)/N, N=l(l+1).
This is flux from the observed field: the test current's magnetic field,
energy row and time derivative are never used. With d=sqrt(R-r),
dr=-2d dd, and the horizontal source is stored as d*j_DF.

Check three compact circuits whose directly traced perimeters measure
unit lower/upper solid harmonics and radial
Chebyshev currents. Report the signed three flux terms and both external
work and magnetic flux in mV, not only their cancellation.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from experiments.igrf.spectral_energy import (
    poloidal_flux_spline,
    poloidal_green_array,
    potential_modes,
    potential_traces_from_normal,
)
from numpy.polynomial.chebyshev import chebvander
from scipy.special import roots_legendre
from scripts.tools.check_igrf_currents import INNER, OUTER


def observe(folder, file, trial, order):
    """Compare the integrated magnetic flux with lower electric work."""
    provenance = {}

    def packet(stem, keys=None):
        path = folder / (stem + "-20261119.npz")
        meta = path.with_suffix(".json")
        raw = meta.read_bytes()
        info = json.loads(raw)
        provenance[str(meta)] = hashlib.sha256(raw).hexdigest()
        with path.open("rb") as f:
            provenance[str(path)] = hashlib.file_digest(f, "sha256").hexdigest()
        if provenance[str(path)] != info["sha256"]:
            raise ValueError(f"Data differ from their recorded calculation: {path}")
        with np.load(path) as data:
            return {k: data[k] for k in (data.files if keys is None else keys)}, info

    state, sm = packet("actual-radial-and-angular-induced-field-sources-for-independent-loops")
    e, em = packet("both-lower-electric-returns-of-longitude-current-tests")
    assert sm["trajectory_sha256"] == em["trajectory_sha256"]
    compacts = trial == "compact"
    if compacts:
        # Physical circuit IDs, not their positions in this packet.
        selected = [0, 5, 9]
        names = [f"circuit {i}" for i in selected]
        test, tm = packet("closed-circuit-physical-trial-sources-L128-k144-q24")
        direct, dm = packet("closed-circuit-field-energy-and-independent-flux-L128")
        np.testing.assert_array_equal(direct["degrees"], test["degrees"])
        np.testing.assert_array_equal(direct["orders"], test["orders"])
        reference = np.take(direct.pop("scalar_weights")[1], selected, axis=-1)
        ks = [0, 3, 8]
        reference_radial = np.take(direct.pop("source_weights")[1, ks, 0], selected, axis=-1)
        assert tm["geometry_sha256"] == dm["geometry_sha256"]
        source = np.take(test.pop("jr_sqrtRminusR_jdf"), selected, axis=-1)
        chi = np.take(test["chi_U"][0], selected, axis=-1)
        _, emap = packet("physical-voltages-on-retained-and-held-out-250km-currents", [])
        idx = [emap["circuit_indices"].index(i) for i in selected]
        electric = e["compact_direct_arc_mV"][idx]
        electric_error = e["Q12_compact_mV"][idx] - electric
    else:
        test, tm = packet("longitude-mean-return-sources-" + trial)
        names = tm["coordinates"]
        source = test.pop("jr_sqrtRminusR_jdf")
        chi = test["chi_U"][0]
        electric = e["Q12_electric_mV"]
        electric_error = electric - e["Q9_electric_mV"]
    assert sm["geometry_sha256"] == tm["geometry_sha256"] == em["geometry_sha256"]
    degrees = test["degrees"]
    L = int(degrees.max())
    at = state["degrees"] <= L
    np.testing.assert_array_equal(degrees, state["degrees"][at])
    np.testing.assert_array_equal(test["orders"], state["orders"][at])
    actual = np.flatnonzero(at)
    normal = state["physical_total_normal"]
    free_chi, free_upper = potential_traces_from_normal(state["degrees"], normal)
    current = state.pop("radial_DF_sources")
    low = {}

    # Split all Green integrals at the five compact current supports.
    bundle_cfg = folder / "closed-circuit-physical-trial-sources-L128-k144-q24-20261119.json"
    catalog = bundle_cfg.read_bytes()
    provenance[str(bundle_cfg)] = hashlib.sha256(catalog).hexdigest()
    edges = [
        u
        for b in json.loads(catalog)["bundles"][:5]
        for u in (b["apex"] - b["du"], b["apex"] + b["du"])
    ]
    knots = np.unique(np.sqrt(OUTER - np.r_[INNER, edges, OUTER]))
    x, w = roots_legendre(order)
    width = np.diff(knots)
    d = ((knots[:-1, None] + knots[1:, None] + width[:, None] * x) / 2).ravel()
    twice_dd = (width[:, None] * w).ravel()
    r = OUTER - d**2
    z = 2 * d / np.sqrt(OUTER - INNER) - 1
    vt = chebvander(z, len(source) - 1)
    vs = chebvander(z, len(current) - 1)
    for lo, hi in ((1, 13), (14, 24)):
        keep = (state["degrees"] >= lo) & (state["degrees"] <= hi)
        ll = state["degrees"][keep]
        spline, _, _ = poloidal_flux_spline(ll, state[f"low_{lo}_radii"], state[f"low_{lo}_field"])
        br = (ll * (ll + 1))[None, :, None] * spline(r) / r[:, None, None] ** 2
        for degree in range(lo, hi + 1):
            low[degree] = br[:, ll == degree]

    flux = np.zeros((L, 3, len(names), len(sm["columns"])))
    if compacts:
        scalar = np.zeros_like(reference)
        radial = np.zeros_like(reference_radial)
    unit = 1e3 * sm["units"]["reference_radius_m"] ** 2 * sm["units"]["magnetic_scale_T"]
    unit_chi, unit_upper = np.array([[1.0, 0.0]]), np.array([[0.0, 1.0]])
    # All azimuthal orders of a degree share a radial kernel.
    for ls in np.array_split(np.arange(1, L + 1), (L + 7) // 8):
        hi = ls[ls > 24]
        if len(hi):
            green = poloidal_green_array(
                hi,
                len(current),
                r,
                source="independent-segments",
                current_field="zero-normal",
                quadrature_order=192,
            )
        for degree in ls:
            sel = np.flatnonzero(degrees == degree)
            ix = actual[sel]
            nh, nt, ns = len(ix), len(names), normal.shape[-1]
            omega, N = 4 * np.pi / (2 * degree + 1), degree * (degree + 1)
            test_jr, test_df = [
                (vt @ source[:, k][:, sel].reshape(len(source), -1)).reshape(len(r), nh, nt)
                for k in (0, 1)
            ]
            state_jr = (vs @ current[:, 0][:, ix].reshape(len(current), -1)).reshape(
                len(r), nh, ns
            )
            if degree <= 24:
                br = low[degree]
            else:
                g = green[:, 0, np.searchsorted(hi, degree)]
                br = (g @ current[:, 1][:, ix].reshape(len(current), -1)).reshape(len(r), nh, ns)
            # Add the harmonic field of the two normal traces.
            ell = np.array([degree])
            pots = np.stack([potential_modes(ell, rad, unit_chi, unit_upper)[0, 0] for rad in r])
            br = (
                br
                + pots[:, 0, None, None] * free_chi[ix]
                + pots[:, 1, None, None] * free_upper[ix]
            )
            wt_r = omega * twice_dd * d * r**4 / N
            wt_p = -omega * twice_dd * r**3
            flux[degree - 1, 0] = test_jr.reshape(-1, nt).T @ (
                wt_r[:, None, None] * state_jr
            ).reshape(-1, ns)
            flux[degree - 1, 1] = test_df.reshape(-1, nt).T @ (wt_p[:, None, None] * br).reshape(
                -1, ns
            )
            flux[degree - 1, 2] = -omega * INNER**2 * chi[sel].T @ normal[0, ix]
            if compacts:
                pot_a = potential_modes(ell, INNER, unit_chi, unit_upper)[0, 0]
                for side in (0, 1):
                    scalar[side, sel] = np.einsum("r,rht->ht", wt_p * pots[:, side], test_df)
                    scalar[side, sel] -= omega * INNER**2 * pot_a[side] * chi[sel]
                for j, k in enumerate(ks):
                    radial[j, sel] = np.einsum("r,rht->ht", wt_r * vs[:, k], test_jr)
    flux *= unit
    rows = []
    data = dict(
        flux_by_degree_mV=flux, electric_mV=electric, electric_rule_difference_mV=electric_error
    )
    for cut in (8, 16, 24, 32, 48, 64, 80, 96, 112, 128):
        if cut > L:
            continue
        parts = flux[:cut].sum(axis=0)
        imbalance = parts.sum(axis=0) + electric
        rows.append(
            dict(
                degree=cut,
                faraday_mV=imbalance.tolist(),
                rms_across_phases_mV=np.sqrt(np.mean(imbalance**2, axis=0)).tolist(),
            )
        )
    controls = []
    if compacts:
        for predicted, observed, tags in [
            (scalar, reference, ["lower chi", "upper U"]),
            (radial, reference_radial, [f"radial T{k}" for k in ks]),
        ]:
            for tag, pred, obs in zip(tags, predicted, observed, strict=True):
                for cut in (8, 24, 64, 128):
                    idg = degrees <= cut
                    controls.append(
                        dict(
                            field=tag,
                            degree=cut,
                            relative_L2_each_circuit=(
                                np.linalg.norm((pred - obs)[idg], axis=0)
                                / np.linalg.norm(obs[idg], axis=0)
                            ).tolist(),
                            peak_abs_each_circuit=np.abs((pred - obs)[idg]).max(axis=0).tolist(),
                        )
                    )
        data.update(
            scalar_control=scalar,
            scalar_perimeter=reference,
            radial_control=radial,
            radial_perimeter=reference_radial,
        )
    dest = file.with_suffix(".npz")
    with dest.open("xb") as f:
        np.savez_compressed(f, **data)
    with dest.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    with file.open("x") as f:
        json.dump(
            dict(
                scope=__doc__,
                geometry_sha256=sm["geometry_sha256"],
                trajectory_sha256=sm["trajectory_sha256"],
                columns=sm["columns"],
                tests=names,
                source=trial,
                radial_panel_order=order,
                radial_points=len(r),
                flux_terms=[
                    "radial A on both FAC legs",
                    "tangential A on both FAC legs",
                    "tangential A on both lower returns",
                ],
                electric_quadrature_peak_change_mV=float(abs(electric_error).max()),
                rows=rows,
                controls=controls,
                provenance=provenance,
                sha256=digest,
                executed_source=Path(__file__).read_text(),
                full_model_accepted=False,
            ),
            f,
            indent=2,
            allow_nan=False,
        )
    print(file, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("case", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("trial", choices=["compact", "L96-r64", "L128-r96"])
    ap.add_argument("order", type=int, help="Gauss order in each apex-support panel")
    args = ap.parse_args()
    observe(args.case, args.output, args.trial, args.order)
