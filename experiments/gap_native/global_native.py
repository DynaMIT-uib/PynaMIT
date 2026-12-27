"""Sheet and ribbon magnetic work at the ionospheric sphere.

A unit sheet stream Y drives K = rhat x grad Y at RI. A unit
closed ribbon has particular H = (q²-q) f(phi) grad phi, where
q = (1-RI/L)/(1-RI/apex_m), L is the apex radius and phi its
longitude in radians. All matrix elements are in henries.
"""

import numpy as np
from kompe.constants import MU0

from pynamit.simulation.electrodynamics.gap_crossing_arcs import crossing_arcs
from pynamit.simulation.electrodynamics.gap_crossing_chart import _grid
from pynamit.simulation.electrodynamics.gap_currents import ClosedFluxProfile
from pynamit.simulation.electrodynamics.gap_inductance import _unit_gauss
from pynamit.simulation.electrodynamics.gap_tubes import _direction
from pynamit.simulation.electrodynamics.gap_volume import _basis_values


def ribbon_reference(chart, basis, apex_m, max_order=1, *, rows=24, intervals=8, order=3):
    """Evaluate the native magnetic Gram blocks at a fixed RI.

    Use the traced_tube_chart of RI. The arc phase order is zero
    followed by cosine and sine at each positive order. Rows of
    mutual_H are in Kompe's Schmidt convention. sheet_H gives
    the sheet diagonal. No intervening current-carrying gap is
    needed in the native arc problem.
    """
    ri = chart["ri"]
    if not (np.isfinite(apex_m) and apex_m > ri):
        raise ValueError("Apex radius must exceed RI.")
    n = np.asarray(basis.n)
    if not basis.schmidt_quasi_normalized or np.min(n) < 1:
        raise ValueError("Use Schmidt harmonics without the angular constant.")
    if max_order < 0 or 2 * max_order >= len(chart["phi"]):
        raise ValueError("Resolve the arc phases on the apex longitude grid.")
    tau = np.full(len(chart["phi"]), np.sqrt(1 - ri / apex_m))
    belt = dict(chart, r0=1.0, physical_tie=tau, physical_o=tau)
    labels = [(0, "cos")] + [(m, p) for m in range(1, max_order + 1) for p in ("cos", "sin")]
    profile = ClosedFluxProfile(1, ri / apex_m)
    items = [("tied", profile, m, p) for m, p in labels]
    arc = crossing_arcs(belt, items, basis, max_order, rows=rows, intervals=intervals, order=order)
    # K = rhat x grad Y implies dW/dI_sheet = -int Y B_r dS.
    # The radial field of the arc is n(n+1)C/RI² in this basis.
    factor = 4 * np.pi * n * (n + 1) / (2 * n + 1)
    return dict(
        labels=labels,
        sheet_H=MU0 * ri * factor / (2 * n + 1),
        mutual_H=-factor[:, None] * arc["C"],
        arc_H=arc["H"],
    )


def path_mutual(chart, basis, apex_m, labels, *, rows=20):
    """Integrate the sheet vector potential against closed paths.

    This uses a field-line quadrature distinct from the radial
    shells of crossing_arcs. Both legs and both surface returns
    are needed. Radius in _direction is dimensionless r/RI.
    """
    ri, phi = chart["ri"], np.radians(chart["phi"])
    n = np.asarray(basis.n)
    phase = np.column_stack([(np.cos if p == "cos" else np.sin)(m * phi) for m, p in labels])
    a = np.sqrt(1 - ri / apex_m)
    t, w = _unit_gauss(rows)
    q = t**2
    lam = np.arcsin(a * t)
    matrix = np.zeros((len(n), len(labels)))

    def work(side, r, angle, dr, da, current):
        # A = mu0 (RI/r)^(n+1) (rhat x grad_Omega Y)/(2n+1)
        # projected onto dx = r de + e dr along a directed path.
        r, angle = [np.broadcast_to(v[:, None], (rows, len(phi))) for v in (r, angle)]
        e, er, ea, _ = _direction(chart, side, r, angle)
        de = (er * dr[:, None, None] + ea * da[:, None, None]).reshape(-1, 3)
        unit = e.reshape(-1, 3)
        grid = _grid(unit)
        _, grad = _basis_values(basis, grid)
        lon = np.radians(grid.phi)
        east = np.column_stack((-np.sin(lon), np.cos(lon), np.zeros_like(lon)))
        south = np.cross(east, unit)
        tangent = np.sum(de * east, axis=1)[:, None] * grad[0]
        tangent -= np.sum(de * south, axis=1)[:, None] * grad[1]
        tangent *= r.reshape(-1, 1) ** (-n)
        return tangent.T @ (current[:, None, None] * phase).reshape(-1, len(labels))

    for side in (-1, 1):
        # The cut carries side*h along increasing q at fixed phi.
        matrix += work(
            side, np.ones(rows), lam, np.zeros(rows), a / np.cos(lam), side * w * (q**2 - q)
        )
        # Along increasing distance from the footprint to the apex
        # each leg carries -side * dh/dq dq dphi.
        for u, weight in zip(t, w, strict=True):
            angle = lam * (1 - u)
            r = (np.cos(angle) / np.cos(lam)) ** 2
            dr = 2 * lam * r * np.tan(angle)
            current = -side * weight * w * 2 * t * (2 * q - 1)
            matrix += work(side, r, angle, dr, -lam, current)
    return matrix * (MU0 * ri * 2 * np.pi / len(phi) / (2 * n + 1))[:, None]


def projected_ribbon(model, longitude, labels):
    """Condense the magnetic potential on the whole-line grid.

    Recover the joint magnetic Gram matrix of the sheet harmonics
    and closed ribbons. Leave the open and closed plasma at rest.
    Their geometric volume still enters the potential test space.
    """
    k, m = model["space"]["low"].shape
    H = model["H"]
    phi = np.radians(longitude)
    phases = np.column_stack([(np.cos if p == "cos" else np.sin)(j * phi) for j, p in labels])
    rhs = np.zeros((m, len(labels)))
    raw = np.zeros((len(labels), len(labels)))
    for leg in model["legs"][:2]:
        # (D_q x t)/area = side * RI grad(phi). The parent
        # magnetic form integrates the physical volume already.
        q = leg["q"][:, None] ** 2
        h = leg["side"] * (q * q - q) * np.tile(phases, (len(q) // len(phi), 1))
        rhs += leg["B"][:, 0].T @ (leg["w"][:, None] * h)
        raw += h.T @ ((leg["w"] * leg["L"][:, 0, 0])[:, None] * h)
    sources = np.column_stack((H[:m, m:], rhs))
    screen = sources.T @ np.linalg.solve(H[:m, :m], sources)
    return dict(
        sheet_H=H[m:, m:] - screen[:k, :k],
        mutual_H=-screen[:k, k:],
        arc_H=raw - screen[k:, k:],
        raw=raw,
    )


def block_errors(projected, reference):
    """Compare self and mutual blocks in Frobenius norm."""
    errors = {}
    for name in ["sheet_H", "mutual_H", "arc_H"]:
        ref = reference[name]
        if name == "sheet_H":
            ref = np.diag(ref)
        errors[name] = np.linalg.norm(projected[name] - ref) / np.linalg.norm(ref)
    return errors


def energy_error(projected, reference, *, omit_mutual=False):
    """Bound relative magnetic energy error on the joint test space."""
    from scipy.linalg import eigvalsh

    a = reference["mutual_H"]
    H = np.block([[np.diag(reference["sheet_H"]), a], [a.T, reference["arc_H"]]])
    b = projected["mutual_H"]
    if omit_mutual:
        b = np.zeros_like(b)
    trial = np.block([[projected["sheet_H"], b], [b.T, projected["arc_H"]]])
    return np.max(np.abs(eigvalsh(trial - H, H)))


def projection_study(chart, apex_m):
    """Check the actual induction assembly against crossing_arcs."""
    from kompe import SHBasis

    from experiments.gap_native.global_induction import assemble

    degree = 3
    basis = SHBasis(degree, degree)
    longitude = chart["phi"]
    ref = ribbon_reference(chart, basis, apex_m, intervals=16)
    check = ribbon_reference(chart, basis, apex_m, intervals=8)
    data = dict(
        degree=degree,
        columns=len(longitude),
        native_refinement=block_errors(check | dict(sheet_H=np.diag(check["sheet_H"])), ref),
        sheet_H=ref["sheet_H"].tolist(),
        mutual_H=ref["mutual_H"].tolist(),
        arc_H=ref["arc_H"].tolist(),
        cases=[],
        angular={},
    )
    for rows, cells, radial in [
        (12, 12, 4),
        (12, 24, 4),
        (12, 48, 4),
        (20, 48, 4),
        (20, 96, 4),
        (20, 96, 6),
        (20, 96, 8),
        (20, 160, 8),
    ]:
        model = assemble(
            chart, rows=rows, cells=cells, degree=degree, radial=radial, order=1, rm=apex_m
        )
        projected = projected_ribbon(model, longitude, ref["labels"])
        data["cases"].append(
            dict(
                rows=rows,
                cells=cells,
                radial=radial,
                errors=block_errors(projected, ref),
                worst_energy=energy_error(projected, ref),
                worst_without_mutual=energy_error(projected, ref, omit_mutual=True),
                raw_arc_diagonal=np.diag(projected["raw"]).tolist(),
                projected_arc_diagonal=np.diag(projected["arc_H"]).tolist(),
            )
        )
    # More harmonics in the projection can lower the arc energy
    # even at fixed current. Retain the original 15 sheet modes.
    for n in (5, 8, 10):
        refined = ribbon_reference(chart, SHBasis(n, n), apex_m, intervals=8)
        target = dict(ref, arc_H=refined["arc_H"])
        data["angular"][n] = dict(
            arc_H=target["arc_H"].tolist(),
            worst_energy=energy_error(projected, target),
            arc_relative=block_errors(projected, target)["arc_H"],
        )
    return data


if __name__ == "__main__":
    import json
    from pathlib import Path

    from kompe import SHBasis

    from experiments.gap_native.global_fields import background
    from pynamit import InputPreparation
    from pynamit.geomagnetism.igrf_trace import IGRFTraceField
    from pynamit.simulation.electrodynamics.gap_crossing_chart import _join_apices
    from pynamit.simulation.electrodynamics.gap_tubes import traced_tube_chart

    RI, RM = 6500e3, 2.98 * 6371.2e3
    results = dict(path=[])
    harmonics = SHBasis(4, 4)
    inputs = InputPreparation(
        Nmax=3, Mmax=3, Ncs=4, RI=RI, RM=RM, main_field_kind="igrf", main_field_epoch=2020.0
    )
    field = IGRFTraceField(inputs.main_field, RI)
    for columns, radial, latitude in [(24, 10, 20), (32, 14, 32)]:
        raw = traced_tube_chart(
            field, RI, np.arange(columns) * 360 / columns, radial=radial, latitude=latitude
        )
        for joined in (False, True):
            grid = dict(raw, tables=_join_apices(raw, RI)) if joined else raw
            ref = ribbon_reference(grid, harmonics, RM)
            mutual = path_mutual(grid, harmonics, RM, ref["labels"])
            err = np.linalg.norm(ref["mutual_H"] - mutual) / np.linalg.norm(mutual)
            results["path"].append(
                dict(columns=columns, radial=radial, latitude=latitude, joined=joined, error=err)
            )
            print(columns, "joined" if joined else "unjoined", "relative error", err)
            print("Native mutual H, cosine modes of degrees 1 and 2", ref["mutual_H"][:5])

    for kind in ("dipole", "igrf"):
        results[kind] = projection_study(background(kind, 24), RM)
        print(kind, results[kind]["cases"][-1])
    target = Path(__file__).resolve().parents[2] / "output/gap-global-energy-2026-12-27"
    target.mkdir(parents=True, exist_ok=True)
    (target / "native.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
