"""Change only source quadrature on selected geographic shells.

Re-solve all measured rate directions with their full mutual work.
The source-family multiplier and actual released-FAC rule must both
match. A uniform refinement is not the same as refining one family
twice. The observing field, drive and all other shells stay fixed.
"""

import argparse
from pathlib import Path

import numpy as np
from extend_longitude_potentials import write_packet
from green_switch_iteration import magnetic_span_step
from scripts.tools.observe_coupled_fields import read_arrays


def verify(output, step, energy, observation, solve, shells, *, refinement):
    """Substitute each selected shell separately, then all together."""
    pr = {}
    k, km = read_arrays(step, pr, keys=["poloidal_work", "span_coefficients"])
    e, em = read_arrays(energy, pr, keys=["energy_by_shell", "radii"])
    o, om = read_arrays(observation, pr, keys=["total_V", "fixed_drive", "ring_offsets"])
    a, am = read_arrays(solve, pr, keys=["drives", "degree", "rate_coefficients"])
    assert km["sha256"] == em["step_sha256"] == om["step_sha256"] == am["step_sha256"]
    assert am["energy_sha256"] == em["sha256"] and am["circuits_sha256"] == om["sha256"]
    native, reference = em["source_rules"]
    base = np.asarray(native[1])
    target = [refinement, np.ceil(refinement * base).astype(int).tolist()]
    if (
        native[0] != 1
        or reference[1] != np.ceil(reference[0] * base).astype(int).tolist()
        or refinement <= reference[0]
    ):
        raise ValueError("Start with a common base rule and increase quadrature for all sources.")
    if reference != [om["source_refinement"], om["released_fac_quadrature"]]:
        raise ValueError("The saved solve and observation must share the source rule.")
    x0, x1 = k["span_coefficients"][[0, -1]]
    X = np.column_stack((x0, x1 - x0))
    lift = np.tile(np.eye(X.shape[1]), (2, 1))
    original = lift.T @ e["energy_by_shell"] @ lift
    H = X.T @ k["poloidal_work"] @ X + original.sum(axis=0)
    v0, v1 = o["total_V"][-1].swapaxes(0, 1)
    V = np.column_stack((v0, v1 - v0))
    first = a["rate_coefficients"][-1, 1]
    indices, changes = [], []
    for idx, lo, hi in shells:
        i = int(idx)
        if i in indices:
            raise ValueError("A physical shell cannot be substituted twice.")
        indices.append(i)
        fields, grids = [], []
        for path, rule in ((lo, reference), (hi, target)):
            b, bm = read_arrays(
                Path(path),
                pr,
                keys=["indices", "degree", "order", "weights", "radii", "jr", "drives"],
            )
            if [bm["source_refinement"], bm["released_fac_quadrature"]] != rule:
                raise ValueError(f"{path} does not use the stated rule for all current families.")
            assert bm["step_sha256"] == km["sha256"] and bm["radial_sha256"] == km["radial_sha256"]
            np.testing.assert_array_equal(b["drives"], a["drives"])
            row = b["indices"].tolist().index(i)
            ell, r, dr = b["degree"], b["radii"][row], b["weights"][row]
            assert r == e["radii"][i] and ell.max() == a["degree"][-1] == am["observer_degree"]
            grids.append((ell, b["order"], dr))
            j0, j1 = b["jr"][row].swapaxes(0, 1)
            fields.append(np.column_stack((j0, j1 - j0)))
        for left, right in zip(*grids, strict=True):
            np.testing.assert_array_equal(left, right)
        A, B = fields
        w = 4 * np.pi * dr * r**4 / ((2 * ell + 1) * ell * (ell + 1))
        scale = np.sqrt(np.diag(original[i]))
        np.testing.assert_allclose(
            (A.T @ (w[:, None] * A) - original[i]) / np.outer(scale, scale), 0, atol=5e-12
        )
        # Form the small change from field differences, not by
        # subtracting nearly equal, large self and mutual energies.
        D = B - A
        cross = A.T @ (w[:, None] * D)
        changes.append(cross + cross.T + D.T @ (w[:, None] * D))
    changes = np.stack(changes)
    # (H+dH) da = -dH a, with no change in imposed electric work.
    change_V = np.stack(
        [V @ magnetic_span_step(H + dH, dH @ first) for dH in [*changes, changes.sum(0)]]
    )
    write_packet(
        output,
        dict(
            shells=indices,
            radii=e["radii"][indices],
            work_change=changes,
            circuit_change_V=change_V,
            ring_offsets=o["ring_offsets"],
            fixed_drive=o["fixed_drive"],
            drives=a["drives"],
        ),
        dict(
            scope=verify.__doc__,
            step_sha256=km["sha256"],
            rate_sha256=am["sha256"],
            source_rules=[reference, target],
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("output", "step", "energy", "observation", "solve"):
        p.add_argument(name, type=Path)
    p.add_argument(
        "--shell",
        dest="shells",
        nargs=3,
        action="append",
        required=True,
        metavar=("INDEX", "REFERENCE", "FINER"),
    )
    p.add_argument("--refinement", type=float, required=True)
    verify(**vars(p.parse_args()))
