"""Test boundary Faraday with the FACs, sheets and magnetic rate fixed.

For a saved state form the full residual r = H xdot + W x + f. On each
sphere separately solve W_chi,chi dchi = -r_chi in the original free
scalar space. The resulting load increment comes only from
dK = n cross grad(dchi). No observed electric voltage or normal flux
is used to choose dchi. This answers whether the resolved scalar rows
imply the measured boundary Faraday law, independently of inverting
the current rows. It is not an evolution or a full compatible state.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scripts.tools.observe_coupled_fields import CHARTS
from scripts.tools.observe_work_defect_voltage import (
    igrf_snapshot,
    load_tube_geometry,
    loop_voltages,
    read_arrays,
    step_work,
)

# isort: split
from circuit_sheet_work import lower_source_rings
from fractional_igrf_check import sphere_form
from lower_surface_closure import lower_resistance
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_source_solve import boundary_electric
from surface_form import SurfaceForm


def boundary_forms(geometry, field, trial, options, upper):
    """Use the frozen work quadrature, including lower source knots."""
    name, radius = ("upper", OUTER) if upper else ("lower", INNER)
    k, m, nv, order, degree = options[name + "_source"]
    ks, ms, ps = options[name + "_scalar"]
    if upper:
        source = sphere_form(
            geometry, upper=True, intervals=k, m=m, degree=degree, order=order, longitudes=nv
        )
    else:
        rows = [
            (patch, q, dual, tab["points"] / INNER, W)
            for patch, chart in enumerate(CHARTS)
            for _, _, q, dual, W, tab in lower_source_rings(trial, geometry, chart, k, nv, order)
        ]
        source = SurfaceForm(
            *(np.asarray([r[i] for r in rows]) for i in range(5)),
            charts=CHARTS,
            intervals=k,
            m=m,
            degree=degree,
        )
        del rows
    form = SurfaceForm(
        source.patch,
        source.q,
        source.dual,
        source.normal,
        source.weights,
        charts=source.charts,
        intervals=ks,
        m=ms,
        degree=ps,
    )
    n = form.normal.reshape(-1, 3)
    R = np.empty((len(n), 3, 3))
    drive = np.empty_like(n) if upper else None
    for start in range(0, len(n), 16384):
        j = slice(start, start + 16384)
        if upper:
            # g = -n cross b. These three b give the projected unit g.
            magnetic = np.cross(n[j, ..., None], np.eye(3)[None], axis=1)
            _, R[j], drive[j] = boundary_electric(field, radius * n[j], magnetic)
        else:
            R[j] = lower_resistance(field, radius * n[j])
    return (
        source,
        form,
        R.reshape(*form.weights.shape, 3, 3),
        None if drive is None else drive.reshape(*form.weights.shape, 3),
    )


def scalar_increment(form, tensor, residual):
    """Solve the free rows and check by direct integration of dE."""
    free = np.setdiff1d(np.arange(np.prod(form.shape)), form.fixed)
    rhs = np.zeros((np.prod(form.shape), residual.shape[1]))
    rhs[free] = -residual
    chi = form.solve(rhs.reshape(*form.shape, -1))
    remaining = np.empty_like(residual)
    # Do not retain the fields of every time on the whole work grid.
    for j in range(residual.shape[1]):
        dE = tensor @ form.gradient(chi[..., j : j + 1], rotated=True)
        applied = form.gradient_work(dE, rotated=True).reshape(-1)[free]
        remaining[:, j] = residual[:, j] + applied
    return chi, remaining


def main():
    """Apply each boundary factor once across matched trajectories."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trajectory", type=Path, nargs="+", required=True)
    ap.add_argument("--faraday", type=Path, nargs="+", required=True)
    ap.add_argument(
        "--save-scalars",
        action="store_true",
        help="Also save the free-scalar increments for independent spatial observation.",
    )
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if (
        len(args.trajectory) != len(args.faraday)
        or args.output.suffix != ".json"
        or args.output.exists()
        or (args.save_scalars and args.output.with_suffix(".npz").exists())
    ):
        ap.error("Supply matched trajectory/loop pairs and a new JSON output.")
    provenance, records = {}, []

    def metadata(path):
        data = path.read_bytes()
        provenance[str(path)] = hashlib.sha256(data).hexdigest()
        return json.loads(data)

    for path, loopfile in zip(args.trajectory, args.faraday, strict=True):
        saved, tr = read_arrays(path, provenance)
        obs = metadata(loopfile)
        if obs["trajectory_sha256"] != tr["sha256"]:
            raise ValueError("The physical paths do not belong to this trajectory.")
        np.testing.assert_array_equal(saved["times"], obs["times_s"])
        init = Path(metadata(path.parent / "inputs.json")["solve"]).with_suffix(".npz")
        seed, _ = read_arrays(init, provenance)
        cols = [
            read_arrays(path.parent / f"direction-{i:03d}.npz", provenance)[0]
            for i in range(1, tr["dimension"] + 1)
        ]
        V, HV, WV = (np.column_stack([c[k] for c in cols]) for k in ("V", "HV", "WV"))
        gamma = tr["controls"]["drive_scale"]
        z, dz, r, _ = step_work(
            V, HV, WV, seed["scale"], seed["state"], seed["residual"], gamma, saved["times"]
        )
        nt = len(saved["times"])
        for actual, expected in (
            (V @ z[:, :nt] + gamma * seed["state"][:, None], saved["state"]),
            (V @ dz[:, :nt], saved["rate"]),
        ):
            rel = np.linalg.norm(
                seed["scale"][:, None] * (actual - expected), axis=0
            ) / np.linalg.norm(seed["scale"][:, None] * expected, axis=0)
            if max(rel) > 1e-10:
                raise ValueError("Cannot replay the original trajectory.")
        # At 0.5 s verify the entire electric scalar row independently
        # with the original source, free scalar, conductances and drive.
        work = WV @ z[:, 1] + gamma * seed["residual"]
        del cols, V, HV, WV
        records.append(
            dict(
                saved=saved,
                tr=tr,
                obs=obs,
                residual=r,
                work=work,
                scale=seed["scale"],
                offset=len(saved["amplitudes"]),
                native={},
                checks={},
            )
        )
    parent = records[0]["tr"]
    gp = Path(parent["geometry"])
    prep = Path(parent["options"]["steady"])
    for p in (gp, prep):
        with p.open("rb") as stream:
            provenance[str(p)] = hashlib.file_digest(stream, "sha256").hexdigest()
    for rec in records:
        tr = rec["tr"]
        if (
            tr["options"] != parent["options"]
            or tr["current_basis"] != parent["current_basis"]
            or any(tr["provenance"][str(p)] != provenance[str(p)] for p in (gp, prep))
            or rec["obs"]["provenance"][str(gp)] != provenance[str(gp)]
        ):
            raise ValueError(
                "Boundary factors may only be shared on the same geometry, state space and load."
            )
    with np.load(prep) as z:
        trial = {
            k.removeprefix("trial_"): z[k]
            for k in (
                "trial_lower_interface_intervals",
                "trial_lower_closed_knots",
                "trial_lower_cap_knots",
            )
            if k in z
        }
    geometry, field = load_tube_geometry(gp), igrf_snapshot()
    for upper, name in enumerate(("lower", "upper")):
        source, form, R, drive = boundary_forms(
            geometry, field, trial, parent["options"], bool(upper)
        )
        print("Factoring unchanged", name, "scalar rows", form.shape, flush=True)
        form.factor(R, rotated=True)
        free = np.setdiff1d(np.arange(np.prod(form.shape)), form.fixed)
        for rec in records:
            d, tr = rec["saved"], rec["tr"]
            start = rec["offset"]
            sl = slice(start, start + len(free))
            scale = rec["scale"][sl]
            rec["offset"] = sl.stop
            scale_diff = float(np.max(abs(form.scale[free] / scale - 1)))
            if scale_diff > 1e-7:
                raise ArithmeticError("Scalar diagonal disagrees with the original work operator.")
            old = d[name + "_source"][..., 0, 1]
            K = (1 - 2 * upper) * (
                source.gradient(old[..., 0, None])
                + source.gradient(old[..., 1, None], rotated=True)
            )
            K += form.gradient(d[name + "_scalar"][..., 1:2], rotated=True)
            E = R @ K
            if upper:
                E += tr["controls"]["drive_scale"] * drive[..., None]
            actual = form.gradient_work(E, rotated=True).reshape(-1)[free]
            unit = tr["units"]["magnetic_scale_T"] * tr["units"]["reference_radius_m"] ** 2
            work_difference = unit * (actual - rec["work"][sl])
            del K, E
            res = rec["residual"][sl]
            chi, rem = scalar_increment(form, R, res)
            rec["checks"][name] = dict(
                diagonal_max_relative=scale_diff,
                electric_row_replay_L1_V=float(np.linalg.norm(work_difference, 1)),
                original_scalar_rows_L1_V=(unit * abs(res).sum(0)).tolist(),
                remaining_scalar_rows_L1_V=(unit * abs(rem).sum(0)).tolist(),
            )
            # First field replays the physical load. Only the free
            # scalar changes in the others: source increments are zero.
            nf = chi.shape[-1] + 1
            native = rec["native"]
            src = np.zeros((*d[name + "_source"].shape[:-1], nf))
            src[..., 0] = d[name + "_source"][..., 0]
            native[name + "_source"] = src
            native[name + "_scalar"] = np.concatenate((d[name + "_scalar"][..., :1], chi), axis=-1)
            native[name + "_scalar_rate"] = np.zeros_like(native[name + "_scalar"])
            print(name, tr["dimension"], rec["checks"][name], flush=True)
        del source, form, R, drive
    histories = []
    for rec in records:
        if rec["offset"] != len(rec["scale"]):
            raise ValueError("Unconsumed state rows.")
        tr = rec["tr"]
        rows = loop_voltages(rec["native"], rec["obs"], tr, geometry, field)
        histories.append(
            dict(
                trajectory_sha256=tr["sha256"],
                directions=tr["dimension"],
                times_s=rec["obs"]["times_s"],
                checks=rec["checks"],
                rows=rows,
            )
        )
    for fn in (
        main,
        loop_voltages,
        step_work,
        lower_source_rings,
        lower_resistance,
        boundary_electric,
        SurfaceForm.factor,
        sphere_form,
    ):
        p = Path(fn.__code__.co_filename)
        provenance[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    scalar_arrays = {}
    if args.save_scalars:
        scalar_path = args.output.with_suffix(".npz")
        np.savez_compressed(
            scalar_path,
            **{
                f"n{rec['tr']['dimension']:03d}_{name}": rec["native"][name + "_scalar"][..., 1:]
                for rec in records
                for name in ("lower", "upper")
            },
        )
        with scalar_path.open("rb") as stream:
            scalar_arrays = dict(
                path=str(scalar_path), sha256=hashlib.file_digest(stream, "sha256").hexdigest()
            )
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                histories=histories,
                scalar_increments=scalar_arrays,
                qualification="The L1 voltage bounds apply to native scalar test coefficients of absolute value at most one. They are not pointwise bounds. The current rows are not imposed on these diagnostic pairs. Report instantaneous corrections in V and actual interval integrals in Wb separately.",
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
