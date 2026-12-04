"""Independent loops and interfaces of the conditional scalar solve.

No matrix row supplies a test value. Evaluate the physical boundary law
from the unchanged source-current inverse and the new free current.
This is a lower-boundary control, not a coupled or dynamic solution.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from check import paired_table
from closed_hodge_check import hodge_fields, splines
from kompe.constants import MU0
from lower_surface_closure import scalar_current
from lower_work_fields import digest
from patch_grid import patch_grid
from potential_space_check import normal_current_flux
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_loaded import source_profile
from scripts.tools.check_igrf_source_solve import boundary_electric
from steady_check import (
    INNER,
    OUTER,
    igrf_snapshot,
    read_steady,
    tube_jacobian,
    tube_sheet_geometry,
)
from steady_patch_checks import patch_balances


def path_knots(*spaces):
    """Map actual scalar spline breaks to patch chart coordinates."""
    q = np.unique(np.concatenate([splines(k, degree).t for k, degree in spaces]))[1:-1]
    return q, np.sqrt(q * (2 - q))


def main():
    """Observe fixed paths independently of the surface solve."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--surface", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--orders", type=int, nargs="+", default=[12, 24])
    args = parser.parse_args()
    if min(args.orders) < 2:
        parser.error("Use quadrature orders at least two.")
    report_path, out = args.surface, args.output
    if out.exists():
        raise FileExistsError(out)
    report = json.loads(report_path.read_text())
    if digest(report_path.with_suffix(".npz")) != report["sha256"]:
        raise ValueError("Changed scalar coefficients")
    for path, sha in report["provenance"].items():
        if digest(Path(path)) != sha:
            raise ValueError("Changed input: " + path)
    control_path = Path(report["options"]["control"])
    control = json.loads(control_path.read_text())
    validation = Path(control["options"]["validation"])
    state_path = Path(json.loads(validation.read_text())["options"]["steady"])
    h, g, _ = read_steady(state_path)
    source_path = control_path.with_suffix(".parts") / "source.npz"
    with np.load(source_path) as z:
        C = z["source_coefficients"]
    with np.load(report_path.with_suffix(".npz")) as z:
        scalar = z["coefficients"]
    source = np.stack((C[..., 1], C[..., 2]), axis=-1)
    k, m = control["inverse_rule"][:2]
    p = control["inverse_degree"]
    ks, ms, ps = (report["options"][s] for s in ("intervals", "longitude_degree", "degree"))
    field = igrf_snapshot()

    def fields(table):
        """Apply the physical load to the source and free currents."""
        _, cf, df = hodge_fields(source, table, k, m, degree=p)
        K = cf[..., 0] + df[..., 0] + scalar_current(scalar, table, ks, ms, degree=ps)
        _, E, drive = boundary_electric(
            field, table["points"], K[..., None], sheet_current=K[..., None]
        )
        return K, E[..., 0] + drive

    knots = path_knots((k, p), (ks, ps))
    edges = OUTER + np.array([-0.075, -0.0125, 0.0125, 0.075])
    patches, paths = {}, {}
    for order in args.orders:
        for longitude in (0.7, 4.6):
            bounds = (longitude - np.pi / 48, longitude + np.pi / 48)
            for leg in (0, 1):
                table, dl, incidence, cells = patch_grid(g, leg, edges, bounds, knots, order=order)
                K, E = fields(table)
                for column, (i, j) in enumerate(cells):
                    use = incidence[:, column] != 0
                    flux = np.array(
                        [
                            normal_current_flux(h, g, leg, edges[[i, j]], bounds, order=qq)
                            for qq in (24, 48)
                        ]
                    )
                    patches.setdefault(str(order), []).append(
                        dict(
                            longitude=longitude,
                            leg=leg,
                            apex_bounds=edges[[i, j]].tolist(),
                            **patch_balances(
                                table["points"][use],
                                dl[use] * incidence[use, column, None],
                                E[use],
                                K[use],
                                flux,
                            ),
                        )
                    )
                # The ribbon uses the same longitude/apex interval
                # on both legs. Ideality removes its parallel arcs.
                tab, ds, _, _ = patch_grid(
                    g, leg, edges[:2], (longitude, longitude + 0.1), knots, order=order
                )
                use = tab["labels"][:, 1] == longitude
                tab = {key: v[use] for key, v in tab.items()}
                _, electric = fields(tab)
                paths[(order, longitude, leg)] = float(
                    np.einsum("pc,pc->", electric, ds[use])
                    * MAGNETIC_SCALE_T
                    * REFERENCE_RADIUS_M**2
                )
            print("Paths", order, longitude, flush=True)
    ribbons = [
        dict(
            order=o,
            longitude=v,
            leg_voltages_V=[paths[o, v, leg] for leg in (0, 1)],
            mismatch_V=paths[o, v, 1] - paths[o, v, 0],
        )
        for o in args.orders
        for v in (0.7, 4.6)
    ]
    angles = np.array([0.04, 0.02, 0.01, 0.005, 0.0025, 0.00125, 0.000625])
    v = np.arange(128) * 2 * np.pi / 128
    table, J = paired_table(g, angles, v, lower=True)
    table["surface_jacobian"] = J[:, :2]
    K, E = fields(table)
    shape = (2, 2, len(angles), len(v), 3)
    K, E, x = K.reshape(shape), E.reshape(shape), table["points"].reshape(shape)
    labels = np.column_stack((np.zeros_like(v), v, np.ones_like(v)))
    seam, J = tube_jacobian(g["cap"], labels)
    length = np.linalg.norm(J[:, 1], axis=-1)
    t = J[:, 1] / length[..., None]
    first = (
        int(h["trial_upper_interface_start"]) + h["trial_upper_potential_coordinates"].shape[-1]
    )
    count = h["current_amplitudes"].shape[1]
    raw = h["current_amplitudes"] @ h["steady"][first : first + count]
    M = int(h["current_longitude_degree"])
    width = 2 * M + 1
    density = (
        source_profile("sheet", np.full_like(v, OUTER), v, 0, M)
        @ raw[-2 * width :].reshape(2, width).T
    )
    sheet = tube_sheet_geometry(g["cap"])
    F = (np.exp(1j * v[:, None] * sheet["orders"]) @ sheet["flux"]).real
    interfaces = []
    for leg in (0, 1):
        jump = np.einsum("vc,avc->av", t[:, leg], E[1, leg] - E[0, leg])
        nu = np.cross(t[:, leg], seam[:, leg] / INNER)
        nu *= np.sign(np.einsum("vc,vc->v", nu, x[1, leg, 0] - seam[:, leg]))[:, None]
        kjump = np.einsum("vc,avc->av", nu, K[1, leg] - K[0, leg])
        endpoint = (1 - 2 * leg) * F * density[:, leg] / length[:, leg]
        interfaces.append(
            dict(
                leg=leg,
                angles=angles.tolist(),
                max_E_t_jump_V_per_m=(
                    np.max(abs(jump), axis=1) * MAGNETIC_SCALE_T * REFERENCE_RADIUS_M
                ).tolist(),
                rms_E_t_jump_V_per_m=(
                    np.sqrt(np.mean(jump**2, axis=1)) * MAGNETIC_SCALE_T * REFERENCE_RADIUS_M
                ).tolist(),
                max_current_jump_defect_A_per_m=(
                    np.max(abs(kjump + endpoint), axis=1) * MAGNETIC_SCALE_T / MU0
                ).tolist(),
                max_distances_m=(
                    np.max(np.linalg.norm(x[:, leg] - seam[:, leg], axis=-1), axis=(0, 2))
                    * REFERENCE_RADIUS_M
                ).tolist(),
            )
        )
    paths_used = [
        Path(__file__),
        report_path,
        report_path.with_suffix(".npz"),
        source_path,
        Path(hodge_fields.__code__.co_filename),
        Path(scalar_current.__code__.co_filename),
        Path(boundary_electric.__code__.co_filename),
        Path(patch_grid.__code__.co_filename),
        Path(patch_balances.__code__.co_filename),
        Path(normal_current_flux.__code__.co_filename),
        Path(paired_table.__code__.co_filename),
    ]
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        coupled_solve=False,
        physical_source="Saved source-current inverse",
        executed_source=Path(__file__).read_text(),
        options={"surface": str(report_path), "output": str(out), "orders": args.orders},
        scalar_solve=str(report_path),
        patches=patches,
        ribbons=ribbons,
        interfaces=interfaces,
        provenance={str(x): digest(x) for x in paths_used},
    )
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            dict(
                max_loop_V={
                    o: max(abs(r["circulation_V"]) for r in rows) for o, rows in patches.items()
                },
                ribbons=ribbons,
                interfaces=interfaces,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
