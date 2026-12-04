"""Test the lower Faraday closure in geographic spherical harmonics.

Keep the magnetic rate and source currents fixed. Change only
dK = n cross grad_S(dchi), dE = R dK with the original load.
Choose dchi to cancel the physical Faraday moments through degree L.
No native work row or sharp-loop voltage enters this solve. Test other
degrees and actual oriented perimeters. This is not a trajectory.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis
from scipy.sparse.linalg import LinearOperator, gmres
from scipy.special import roots_legendre
from scripts.tools.observe_coupled_faraday import (
    igrf_snapshot,
    load_tube_geometry,
    observation_knots,
    patch_grid,
)
from scripts.tools.observe_coupled_fields import boundary_quadrature, hodge_fields

# isort: split
from lower_surface_closure import lower_resistance
from scripts.tools.check_igrf_currents import INNER
from scripts.tools.check_igrf_spectral_energy import source_pairings


class ToroidalHarmonics:
    """Unit-norm toroidal harmonics in Kompe's real Schmidt ordering."""

    def __init__(self, degree):
        self.basis = SHBasis(degree, degree, legendre_method="scipy")
        ell, m = np.asarray(self.basis.n), np.asarray(self.basis.m)
        self.norm = 4 * np.pi / (2 * ell + 1)
        self.grad_norm = np.sqrt(ell * (ell + 1) * self.norm)
        self.cosines = np.size(self.basis.cosine_degree)
        self.packed = m * (2 * degree + 1 - m) // 2 + ell
        self.size = (degree + 1) * (degree + 2) // 2
        # A complex m>0 harmonic includes its negative-m conjugate.
        phase = (-1.0) ** m
        weight = np.sqrt(np.where(m == 0, 1, 2))
        self.to_complex, self.to_real = phase / weight, phase * weight

    def field(self, u, shape):
        """Synthesize theta/phi components on Gauss–Legendre rings."""
        from ducc0.sht import synthesis_2d

        osc = u * self.to_complex
        k, j = self.packed, self.cosines
        alm = np.zeros((2, self.size), dtype=complex)
        alm[1, k[:j]] = osc[:j]
        alm[1, k[j:]] -= 1j * osc[j:]
        return synthesis_2d(
            alm=alm,
            spin=1,
            lmax=self.basis.max_degree,
            geometry="GL",
            ntheta=shape[0],
            nphi=shape[1],
            nthreads=1,
        )

    def pair(self, field, pixel_area):
        """Integrate a tangential field against each unit mode."""
        from ducc0.sht import adjoint_synthesis_2d

        a = adjoint_synthesis_2d(
            map=field,
            spin=1,
            lmax=self.basis.max_degree,
            geometry="GL",
            ringfactor=pixel_area,
            nthreads=1,
        )[1, self.packed]
        j = self.cosines
        return self.to_real * np.r_[a[:j].real, -a[j:].imag]


def lower_load_grid(rings, resistance):
    """Project the three-component load onto theta/phi on GL rings."""
    z, wz = roots_legendre(rings)
    z = z[::-1]
    s = np.sqrt(1 - z**2)
    nphi = 2 * rings
    phi = 2 * np.pi * np.arange(nphi) / nphi
    cp, sp = np.cos(phi), np.sin(phi)
    n = np.stack(np.broadcast_arrays(s[:, None] * cp, s[:, None] * sp, z[:, None]), axis=-1)
    et = np.stack(np.broadcast_arrays(z[:, None] * cp, z[:, None] * sp, -s[:, None]), axis=-1)
    ep = np.broadcast_to(np.stack((-sp, cp, np.zeros_like(cp)), axis=-1), n.shape)
    frame = np.stack((et, ep), axis=-1).reshape(-1, 3, 2)
    points = INNER * n.reshape(-1, 3)
    projected = np.empty((len(points), 2, 2))
    for i in range(0, len(points), 8192):
        j = slice(i, i + 8192)
        projected[j] = frame[j].swapaxes(1, 2) @ resistance(points[j]) @ frame[j]
    return projected.reshape(rings, nphi, 2, 2).transpose(2, 3, 0, 1), wz[::-1] * (
        2 * np.pi / nphi
    )


def apply_load(source, test, u, tensor, area):
    """Test the loaded current against the toroidal harmonics."""
    current = source.field(u, tensor.shape[-2:])
    electric = np.einsum("ijab,jab->iab", tensor, current)
    return test.pair(electric, area)


def complete_scalar(space, defect, tensor, area, *, tolerance):
    r"""Solve int T_i . R T_j u_j = a² ||Y_i||² F_i / ||grad Y_i||.

    T_i = n cross grad_Omega(Y_i) / ||grad Y_i||. The minus sign in
    the weak curl cancels the minus on the correction to the original
    defect. No shift at the magnetic equator or Hall symmetrization.
    """
    b = INNER**2 * (space.norm / space.grad_norm) * defect
    A = LinearOperator(
        (len(b), len(b)), matvec=lambda u: apply_load(space, space, u, tensor, area), dtype=float
    )
    history = []
    u, info = gmres(
        A,
        b,
        rtol=tolerance,
        atol=0,
        restart=80,
        maxiter=80,
        callback=history.append,
        callback_type="pr_norm",
    )
    if info:
        raise ArithmeticError(f"Conditional boundary solve did not converge: {info=}.")
    return u, dict(
        iterations=len(history),
        relative_work_residual=float(np.linalg.norm(A @ u - b) / np.linalg.norm(b))
        if np.any(b)
        else 0,
    )


def patch_functionals(geometry, options, observed, space, resistance, order):
    """Integrate dl . R T_i/a on the held-out lower patch boundaries."""
    knots = observation_knots(options)
    half = observed["options"]["longitude_width"] / 2
    labels, rows = [], []
    # Adjacent strips share the same oriented edges.
    for lon in observed["options"]["longitudes"]:
        for leg in (0, 1):
            bounds = {
                tuple(r["apex_bounds"])
                for r in observed["patches"]
                if not r["upper"] and r["leg"] == leg and r["longitude"] == lon
            }
            edges = np.array(sorted({e for pair in bounds for e in pair}))
            table, dl, incidence, cells = patch_grid(
                geometry, leg, edges, (lon - half, lon + half), knots, order=order
            )
            weights = np.einsum("pi,pij->pj", dl, resistance(table["points"]))
            indices = [j for j, (i, k) in enumerate(cells) if (edges[i], edges[k]) in bounds]
            measure = weights[..., None] * incidence[:, None, indices]
            moments = source_pairings(
                table["points"], space.basis, measure, vector=True, method="ducc"
            )[1]
            rows.extend(moments.T / (INNER * space.grad_norm))
            labels.extend(
                [False, leg, lon, [edges[cells[j][0]], edges[cells[j][1]]]] for j in indices
            )
    return labels, np.array(rows)


def native_curl(scalars, space, geometry, options, resistance, rule):
    """Observe curl(R n cross grad chi) on independent quadrature."""
    k, m, p = options["lower_scalar"]
    potentials = np.concatenate((np.zeros_like(scalars), scalars), axis=-1)
    integral = np.zeros((len(space.norm), scalars.shape[-1]))
    for tab, area in boundary_quadrature(
        options,
        geometry,
        upper=False,
        order=rule[0],
        longitudes=rule[1],
        harmonic_degree=space.basis.max_degree,
    ):
        current = hodge_fields(potentials, tab, k, m, degree=p)[2]
        electric = resistance(tab["points"]) @ current
        integral += source_pairings(
            tab["points"],
            space.basis,
            (area / INNER**2)[:, None, None] * electric,
            vector=True,
            method="ducc",
        )[1]
    return -integral / (INNER * space.norm[:, None])


def main():
    """Compare fitted moments and independent physical perimeters."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--faraday", type=Path, nargs="+", required=True)
    parser.add_argument("--degrees", type=int, nargs="+", required=True)
    parser.add_argument("--time", type=float, required=True)
    parser.add_argument("--path-orders", type=int, nargs="+", default=[12, 24])
    parser.add_argument("--observe-degree", type=int, required=True)
    parser.add_argument(
        "--native-scalars",
        type=Path,
        help="Start from this fixed-rate native scalar control rather than the saved state.",
    )
    parser.add_argument(
        "--curl-rule",
        type=int,
        nargs=2,
        action="append",
        metavar=("ORDER", "LONGITUDES"),
        help="Independent chart quadrature for the native increment.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (
        args.output.exists()
        or args.output.suffix != ".json"
        or min(args.degrees) < 1
        or max(args.degrees) > args.observe_degree
        or min(args.path_orders) < 2
        or bool(args.native_scalars) != bool(args.curl_rule)
        or (args.native_scalars and args.output.with_suffix(".npz").exists())
    ):
        parser.error("Choose a fresh JSON output and resolved harmonic/path orders.")
    provenance = {}

    def digest(path):
        with path.open("rb") as f:
            provenance[str(path)] = hashlib.file_digest(f, "sha256").hexdigest()
        return provenance[str(path)]

    cases = []
    for path in args.faraday:
        digest(path)
        rep = json.loads(path.read_text())
        data = path.with_suffix(".npz")
        trpath = Path(rep["options"]["trajectory"]).with_suffix(".json")
        digest(trpath)
        tr = json.loads(trpath.read_text())
        geom = Path(tr["geometry"])
        if not (
            digest(data) == rep["sha256"]
            and tr["sha256"] == rep["trajectory_sha256"]
            and digest(geom) == rep["provenance"][str(geom)] == tr["provenance"][str(geom)]
        ):
            raise ValueError("The field, trajectory and geometry must match.")
        at = rep["times_s"].index(args.time)
        q = max(rep["options"]["orders"])
        with np.load(data) as ar:
            keep = ar["weak_faraday_degrees"] <= args.observe_degree
            degrees = ar["weak_faraday_degrees"][keep]
            orders = ar["weak_faraday_orders"][keep]
            br = ar[f"weak_faraday_q{q}_upper0_normal_rate"][keep, at]
            curl = ar[f"weak_faraday_q{q}_upper0_curl"][keep, at]
        cases.append((tr, rep, br, curl, path))
        if any(tr[k] != cases[0][0][k] for k in ("geometry", "options", "units")) or any(
            rep["options"][k] != cases[0][1]["options"][k]
            for k in ("longitudes", "offsets", "longitude_width")
        ):
            raise ValueError("The lower boundary and physical paths must be the same.")
        if len(cases) == 1:
            wide = ToroidalHarmonics(args.observe_degree)
        np.testing.assert_array_equal(degrees, wide.basis.n)
        np.testing.assert_array_equal(orders, wide.basis.m)
    tr, rep = cases[0][:2]
    geo, field = load_tube_geometry(Path(tr["geometry"])), igrf_snapshot()

    def resistance(x):
        return lower_resistance(field, x)

    unit = tr["units"]["magnetic_scale_T"] * tr["units"]["reference_radius_m"] ** 2
    labels, paths = [], []
    for order in args.path_orders:
        keys, A = patch_functionals(geo, tr["options"], rep, wide, resistance, order)
        if labels and labels != keys:
            raise ValueError("The physical contours changed.")
        labels = keys
        paths.append(unit * A)
    # Independent finer grid also resolves the untested harmonic tail.
    fine, fine_area = lower_load_grid(2 * args.observe_degree + 11, resistance)
    histories = [
        dict(
            directions=t["dimension"],
            trajectory_sha256=t["sha256"],
            magnetic_observation=o["options"]["magnetic"],
            observer=str(p),
            solutions=[],
        )
        for t, o, _, _, p in cases
    ]
    curls = {}
    if args.native_scalars:
        digest(args.native_scalars)
        document = json.loads(args.native_scalars.read_text())
        meta = document["scalar_increments"]
        archive = Path(meta["path"])
        if digest(archive) != meta["sha256"]:
            raise ValueError("Changed fixed-rate native scalar coordinates.")
        columns = []
        with np.load(archive) as ar:
            for (hist, o, _, _, _), record in zip(cases, histories, strict=True):
                ref = next(
                    h for h in document["histories"] if h["trajectory_sha256"] == hist["sha256"]
                )
                at = ref["times_s"].index(args.time)
                np.testing.assert_array_equal(ref["times_s"], o["times_s"])
                columns.append(ar[f"n{hist['dimension']:03d}_lower"][..., at])
                obs = {
                    json.dumps(z["path"]): z["increment_V"][at]
                    for z in ref["rows"]
                    if z["kind"] == "patch"
                }
                record["native_starting_voltage_V"] = [obs[json.dumps(path)] for path in labels]
        for order, nlon in args.curl_rule:
            print("Observing physical native curl", order, nlon, flush=True)
            curl_key = f"curl_q{order}_v{nlon}"
            curls[curl_key] = native_curl(
                np.stack(columns, axis=-1), wide, geo, tr["options"], resistance, (order, nlon)
            )
        for j, (hist, o, br, curl, p) in enumerate(cases):
            cases[j] = (hist, o, br, curl + curls[curl_key][:, j], p)
    for L in args.degrees:
        space = ToroidalHarmonics(L)
        keep = degrees <= L
        np.testing.assert_array_equal(degrees[keep], space.basis.n)
        np.testing.assert_array_equal(orders[keep], space.basis.m)
        tensor, area = lower_load_grid(L + max(16, L // 2), resistance)
        for (_, _, br, curl, _), result in zip(cases, histories, strict=True):
            before = br + curl
            u, stats = complete_scalar(space, before[keep], tensor, area, tolerance=1e-9)
            dcurl = (
                -wide.grad_norm
                / (INNER**2 * wide.norm)
                * apply_load(space, wide, u, fine, fine_area)
            )
            bands = []
            for cut in sorted(
                {
                    x
                    for x in (12, 24, 48, 80, 128, L, args.observe_degree)
                    if x <= args.observe_degree
                }
            ):
                sel = degrees <= cut
                bands.append(
                    dict(
                        degree=cut,
                        **{
                            k: tr["units"]["magnetic_scale_T"]
                            * float(np.sqrt(np.dot(wide.norm[sel] / (4 * np.pi), v[sel] ** 2)))
                            for k, v in (
                                ("original_rms_T_s", before),
                                ("completed_rms_T_s", before + dcurl),
                                ("magnetic_rms_T_s", br),
                            )
                        },
                    )
                )
            result["solutions"].append(
                dict(
                    degree=L,
                    **stats,
                    bands=bands,
                    added_voltage_V=[(A[:, keep] @ u).tolist() for A in paths],
                )
            )
            print("lower conditional solve", result["directions"], L, stats, flush=True)
    for file in (
        __file__,
        lower_resistance.__code__.co_filename,
        source_pairings.__code__.co_filename,
        patch_grid.__code__.co_filename,
        igrf_snapshot.__code__.co_filename,
        hodge_fields.__code__.co_filename,
        boundary_quadrature.__code__.co_filename,
    ):
        digest(Path(file))
    if curls:
        spec = args.output.with_suffix(".npz")
        np.savez_compressed(spec, degrees=degrees, orders=orders, **curls)
        digest(spec)
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                time_s=args.time,
                patches=labels,
                path_orders=args.path_orders,
                native_scalar_control=str(args.native_scalars) if args.native_scalars else None,
                native_curl_rules=args.curl_rule,
                histories=histories,
                provenance=provenance,
                full_model_accepted=False,
            ),
            indent=1,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
