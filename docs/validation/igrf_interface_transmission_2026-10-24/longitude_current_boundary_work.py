"""Electric work of the periodic closed-FAC returns on both footprints.

Evaluate the same thin-sheet constitutive law on both sides of each
bilinear pairing. The Hall term is not symmetric. New closed currents
have no upper load or impressed electric field. Test the integrated
operator against an independently sampled physical electric history.
"""

import argparse
import hashlib
import json
from functools import partial
from pathlib import Path

import numpy as np
from experiments.igrf.closed_tube_currents import (
    closed_return_current,
    local_longitude_transport,
    longitude_transport,
    meridional_return_current,
)
from kompe import SHBasis
from longitude_harmonic_boundary_work import ring_sheet_current
from scipy.special import roots_legendre
from scripts.tools.check_igrf_source_solve import boundary_electric
from scripts.tools.check_igrf_spectral_energy import source_pairings
from scripts.tools.check_igrf_tube_field import tube_jacobian
from scripts.tools.closed_ribbon_bundle import ClosedRibbonBundle
from scripts.tools.observe_coupled_faraday import observation_knots, ribbon_paths
from scripts.tools.observe_coupled_fields import (
    CHARTS,
    INNER,
    OUTER,
    hodge_fields,
    igrf_snapshot,
    load_tube_geometry,
    meridian,
    read_arrays,
    splines,
)


def integrate(
    folder,
    dest,
    segments,
    order,
    longitudes,
    local,
    *,
    local_grid=None,
    band=128,
    global_meridional=False,
    longitude_order=None,
):
    """Keep both Hall orientations, electric controls and line tests."""
    pr = {}

    def packet(stem, day=19):
        return read_arrays(folder / (stem + f"-202611{day}.npz"), pr)

    def report(stem):
        f = folder / (stem + ".json")
        raw = f.read_bytes()
        pr[str(f)] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    cfg = report("coupled-regular-cap-n083-L096-20261118")
    src = report("closed-circuit-physical-trial-sources-L128-k144-q24-20261119")
    sharp = report("twelve-physical-circuits-with-finite-and-native-sheet-observers-20261119")[
        "paths"
    ]
    f = Path(cfg["geometry"])
    with f.open("rb") as fp:
        pr[str(f)] = hashlib.file_digest(fp, "sha256").hexdigest()
    gh = pr[str(f)]
    assert gh == src["geometry_sha256"] == cfg["geometry_sha256"]
    geo = load_tube_geometry(f)
    field = igrf_snapshot()
    currents, cm = packet("coupled-83-native-lower-current-and-magnetic-traces", 18)
    assert cm["geometry_sha256"] == gh
    k, m, _, _, degree = cm["source_rule"]
    hodge = currents["hodge"].reshape(*currents["hodge"].shape[:2], -1)
    bank = [ClosedRibbonBundle(**s) for s in src["bundles"]]
    Y = SHBasis(band, band, legendre_method="scipy")
    periodic = partial(longitude_transport, order=8)
    direction = "longitude"
    extended = global_meridional or longitude_order is not None
    if extended:
        from global_current_refinement import added_longitude_transport, extension_modes
        from global_current_refinement import transport as meridional_extension

        if local_grid is not None or (global_meridional and longitude_order is not None):
            raise ValueError("The global trial already retains the previous 8 by 32 currents.")
        monitors = report("five-closed-circuits-field-weights-r36-q40-20261119")
        assert monitors["geometry_sha256"] == gh
        bank.extend(ClosedRibbonBundle(**s) for s in monitors["bundles"])
        local_return = partial(local_longitude_transport, radial_cells=8, longitude_cells=32)
        if global_meridional:
            n, parents = len(extension_modes()[1]), 144
            transport, direction = meridional_extension, "apex"
        else:
            if longitude_order <= 8:
                raise ValueError(
                    "The retained periodic space already includes orders 1 through 8."
                )
            n, parents = 2 * (longitude_order - 8), 157
            transport = partial(added_longitude_transport, order=longitude_order)
    elif local_grid is None:
        transport = periodic
        n, parents = 16, 103
    else:
        nu, nv = local_grid
        transport = partial(local_longitude_transport, radial_cells=nu, longitude_cells=nv)
        n, parents = (nu - 3) * (nv // 4 - 3), 119
    oldnew = np.zeros((parents, n))
    newold = oldnew.T.copy()
    W = np.zeros((n, n))
    harmonic_new = np.zeros((len(Y.n), n))
    new_harmonic = harmonic_new.T.copy()
    x, w = roots_legendre(order)
    compact_edges = [u for b in bank[:5] for u in (b.apex - b.du, b.apex + b.du)]
    if local_grid is not None or extended:
        compact_edges.extend(np.linspace(INNER, OUTER, (8 if extended else nu) + 1)[1:-1])
    breaks = np.unique(
        np.r_[
            np.linspace(0, np.pi / 2, segments + 1),
            np.arcsin(np.sqrt((np.asarray(compact_edges) - INNER) / (OUTER - INNER))),
        ]
    )
    angle = ((breaks[1:] + breaks[:-1])[:, None] + np.diff(breaks)[:, None] * x).ravel() / 2
    aw = (np.diff(breaks)[:, None] * w).ravel() / 2
    turns = 2 * np.pi * np.arange(longitudes) / longitudes
    if local_grid is not None:
        # Integrands vanish outside this fixed quadrant.
        turns = turns[turns < np.pi / 2]
    turn_weight = 2 * np.pi / longitudes

    def load(tab):
        return closed_return_current(tab, transport, direction=direction)

    def tensor(pt):
        n = pt / INNER
        tangent = np.eye(3)[None, :, :] - n[:, :, None] * n[:, None, :]
        _, R, _ = boundary_electric(field, pt, tangent, sheet_current=tangent)
        return tangent @ R

    # Accumulate harmonic work on larger groups than the native Hodge
    # evaluation. This keeps its spatial integration grid unchanged.
    points = []
    forward = []
    adjoint = []
    for ii in np.array_split(np.arange(len(angle)), (len(angle) + 2) // 3):
        aa, vv = (z.ravel() for z in np.broadcast_arrays(angle[ii, None], turns[None, :]))
        weight = np.repeat(aw[ii] * turn_weight, len(turns))
        labels = np.column_stack((aa, vv, np.ones(len(aa))))
        xyz, jac = tube_jacobian(geo["closed"], labels)
        for leg in (0, 1):
            pt = xyz[:, leg]
            J = jac[:, :2, leg]
            area = weight * np.linalg.norm(np.cross(J[:, 0], J[:, 1]), axis=1)
            tab = dict(
                points=pt,
                region=np.zeros(len(pt), int),
                leg=np.full(len(pt), leg),
                surface_jacobian=J,
                labels=labels,
            )
            if extended:
                native = ring_sheet_current(
                    tab,
                    hodge,
                    splines(k, degree),
                    m,
                    longitudes,
                    CHARTS,
                    meridian,
                    "closed",
                    INNER,
                )
            else:
                _, cf, df = hodge_fields(
                    hodge,
                    tab,
                    k,
                    m,
                    charts=CHARTS,
                    coordinate=meridian,
                    radius=INNER,
                    degree=degree,
                )
                native = cf + df
            other = [
                native,
                np.stack([b.lower_current(tab) for b in bank[:5]], axis=2),
                meridional_return_current(tab, 2, 2),
            ]
            if local_grid is not None or extended:
                other.append(closed_return_current(tab, periodic, direction="longitude"))
            if extended:
                other.append(closed_return_current(tab, local_return, direction="longitude"))
            if longitude_order is not None:
                other.append(closed_return_current(tab, meridional_extension, direction="apex"))
            old = np.concatenate(other, axis=-1).reshape(-1, parents)
            new = load(tab)
            R = tensor(pt)
            Rnew = area[:, None, None] * (R @ new)
            Rtnew = area[:, None, None] * (R.swapaxes(1, 2) @ new)
            oldnew += old.T @ Rnew.reshape(-1, n)
            newold += Rtnew.reshape(-1, n).T @ old
            W += new.reshape(-1, n).T @ Rnew.reshape(-1, n)
            points.append(pt)
            forward.append(Rnew)
            adjoint.append(Rtnew)
        if len(points) >= 24 or ii[-1] == len(angle) - 1:
            xyz = np.concatenate(points)
            for samples, matrix in ((forward, harmonic_new), (adjoint, new_harmonic.T)):
                matrix += (
                    source_pairings(xyz, Y, np.concatenate(samples), vector=True, method="ducc")[1]
                    / INNER
                )
                samples.clear()
            points.clear()
    # Integrate compact interactions on their actual support.
    # Keep the difference from the full-grid rule as a control.
    to_compact = np.zeros((len(bank), n))
    from_compact = to_compact.T.copy()
    for i, b in enumerate(bank):
        for tab, dl, _ in b.boundary_arcs(geo, local):
            j = load(tab)
            R = tensor(tab["points"])
            to_compact[i] += np.einsum("pc,pcj->j", dl, R @ j)
            from_compact[:, i] += np.einsum("pc,pcj->j", dl, R.swapaxes(1, 2) @ j)
    compact_change = [
        np.linalg.norm(oldnew[83:88] - to_compact[:5]) / np.linalg.norm(to_compact[:5]),
        np.linalg.norm(newold[:, 83:88] - from_compact[:, :5])
        / np.linalg.norm(from_compact[:, :5]),
    ]
    oldnew[83:88] = to_compact[:5]
    newold[:, 83:88] = from_compact[:, :5]
    # Only closed lower arcs contribute to these twelve voltages.
    narrow = np.zeros((len(sharp), n))
    for i, (region, leg, _, _, ub, vb) in enumerate(sharp):
        if region != "closed":
            continue
        arcs = ribbon_paths(
            geo, region, leg, ub, vb, observation_knots(cfg["options"]), order=local
        )[0]
        for upper, tab, dl in arcs:
            assert not upper
            narrow[i] += np.einsum("pc,pcj->j", dl, tensor(tab["points"]) @ load(tab))
    comparison = {}
    if local_grid is None and not extended and band == 128:
        # Test on measured electric fields from both saved histories.
        state, sm = packet("actual-radial-and-angular-induced-field-sources-for-independent-loops")
        independent, im = packet("both-lower-electric-returns-of-longitude-current-tests")
        assert sm["trajectory_sha256"] == im["trajectory_sha256"] and sm["geometry_sha256"] == gh
        unit = 1e3 * sm["units"]["magnetic_scale_T"] * sm["units"]["reference_radius_m"] ** 2
        observed = unit * (
            newold @ state["electric_state_mixed"] + new_harmonic @ state["electric_lower_free"]
        )
        comparison["lower_electric_history_max_difference_mV"] = float(
            abs(observed - independent["Q12_electric_mV"]).max()
        )
    data = dict(
        old_test_new=oldnew,
        new_test_old=newold,
        new_test_new=W,
        harmonic_test_new=harmonic_new,
        new_test_harmonic=new_harmonic,
        compact_voltage=to_compact,
        narrow_voltage=narrow,
        degrees=Y.n,
        orders=Y.m,
    )
    if comparison:
        data["measured_electric_mV"] = observed
    with dest.with_suffix(".npz").open("xb") as fp:
        np.savez_compressed(fp, **data)
    with dest.with_suffix(".npz").open("rb") as fp:
        digest = hashlib.file_digest(fp, "sha256").hexdigest()
    with dest.open("x") as fp:
        json.dump(
            dict(
                scope=__doc__,
                geometry_sha256=gh,
                sha256=digest,
                rule=[segments, order, longitudes, local],
                **comparison,
                local_grid=local_grid,
                global_meridional=global_meridional,
                longitude_order=longitude_order,
                degree=band,
                longitude_self_Hall_relative=float(np.linalg.norm(W - W.T) / np.linalg.norm(W)),
                compact_support_relative_work_changes=compact_change,
                min_symmetric_electric_work=float(np.linalg.eigvalsh((W + W.T) / 2)[0]),
                provenance=pr,
                executed_source=Path(__file__).read_text(),
                full_model_accepted=False,
            ),
            fp,
            indent=2,
            allow_nan=False,
        )
    print(dest, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("rule", nargs=4, type=int)
    p.add_argument("--local-grid", nargs=2, type=int)
    p.add_argument("--global-meridional", action="store_true")
    p.add_argument(
        "--longitude-order", type=int, help="Add periodic FACs to the 157-current trial."
    )
    p.add_argument("--degree", type=int, default=128)
    a = p.parse_args()
    integrate(
        a.folder,
        a.dest,
        *a.rule,
        local_grid=a.local_grid,
        band=a.degree,
        global_meridional=a.global_meridional,
        longitude_order=a.longitude_order,
    )
