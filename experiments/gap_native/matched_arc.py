"""A common variational domain through the grazing field line.

The plasma ends on a shaped surface between rm and arc_top. Include
the near part of both legs on the parent grid. The rest of the outer
spherical shell carries only the magnetic potential gradient.
"""

import numpy as np
from kompe.constants import MU0

from experiments.gap_native.global_fields import RI, gradients
from pynamit.simulation.electrodynamics.gap_inductance import _unit_gauss


def end_angle(apex, rm, arc_top):
    """Absolute apex angle at the start of the remote return.

    For x = L - rm > 0 retain a radial excursion x (1-u^5)^3,
    with u = min(x/(arc_top-rm), 1). The missing angle starts
    cubically and the excursion vanishes cubically at the far
    end. No terminal beyond the overlap moves. Evaluate sin²
    directly to avoid subtracting nearly equal radii.
    """
    x = np.maximum(0.0, apex - rm)
    z = np.minimum(x / (arc_top - rm), 1.0) ** 5
    fraction = z * (3 - 3 * z + z**2)
    return np.arcsin(np.sqrt(x / apex * fraction))


def vacuum_remainder(chart, leg, space, nodes=12):
    """Gradient energy between the shaped end and the outer sphere.

    On rays with apex inside the outer sphere integrate through the
    remaining angle to the apex. Otherwise stop at the sphere. Use
    the same flux labels and positive weights as the magnetic form.
    """
    L = leg["apex"]
    low = np.arccos(np.sqrt(np.minimum(1.0, space["arc_top"] / L)))
    end = np.maximum(leg["knots"][:, -1], low)
    if "shell_rule" not in space:
        return _vacuum_panel(chart, leg, space, nodes, low, end - low)

    # Radial derivatives jump at shell boundaries. Integrate from
    # the outer sphere (or apex) back to the shaped end on each ray.
    gram = 0.0
    for z in space["shell_edges"][-2:0:-1]:
        radius = RI * np.exp(z)
        if radius <= space["rm"]:
            break
        edge = np.arccos(np.sqrt(np.minimum(1.0, radius / L)))
        stop = np.clip(edge, low, end)
        if np.any(stop > low):
            gram += _vacuum_panel(chart, leg, space, nodes, low, stop - low)
        low = stop
    return gram + _vacuum_panel(chart, leg, space, nodes, low, end - low)


def _vacuum_panel(chart, leg, space, nodes, low, width):
    """Integrate a smooth interval of the source-free volume."""
    from pynamit.simulation.electrodynamics.gap_tubes import _direction

    L = leg["apex"]
    x, w = _unit_gauss(nodes)
    angle = low[:, None] + width[:, None] * x
    r = L[:, None] / RI * np.cos(angle) ** 2
    cols = len(chart["phi"])
    e, er, ea, ep = [
        u.reshape(nodes, -1, 3).swapaxes(0, 1)
        for u in _direction(chart, leg["side"], r.T.reshape(-1, cols), angle.T.reshape(-1, cols))
    ]
    # |det(dx/d(q,phi,angle))|, x measured in units of RI.
    slope = np.pi * np.tan(leg["q"] * np.pi / 2)
    jac = r**3 * slope[:, None] * abs(np.sum((e + r[..., None] * er) * np.cross(ep, ea), axis=-1))
    measure = leg["weight"][:, None] * width[:, None] * w * jac
    if "flux_modes" in space:
        from experiments.gap_native.angular_basis import flux_gradients, label_gradients
        from experiments.gap_native.global_fields import _axes

        dual = label_gradients(e, er, ea, ep, _axes(e)[2], r, angle, leg["side"])
    if "shell_rule" in space:
        from experiments.gap_native.surface_modes import direct_shell_work

        base = space.get("base", space)
        m = base["low"].shape[1]
        g, _, mass = direct_shell_work(
            base,
            np.degrees(np.arccos(e[..., 2])),
            np.degrees(np.arctan2(e[..., 1], e[..., 0])),
            measure,
            radius=r,
        )
    elif "shell_edges" in space:
        from experiments.gap_native.surface_modes import shell_loads

        g = shell_loads(
            space.get("base", space),
            r,
            np.degrees(np.arccos(e[..., 2])),
            np.degrees(np.arctan2(e[..., 1], e[..., 0])),
            measure,
        )
    elif space.get("magnetic_labels"):
        from experiments.gap_native.global_fields import label_harmonics

        g = label_harmonics(space["base"], r, leg["side"] * np.sin(angle), leg["label_phi"], dual)
    else:
        g = gradients(
            space.get("base", space),
            r,
            np.degrees(np.arccos(e[..., 2])),
            np.degrees(np.arctan2(e[..., 1], e[..., 0])),
        )
    if "flux_modes" in space:
        g = flux_gradients(space, g, r, leg["side"] * np.sin(angle), dual, leg["profiles"])
    weighted = (g * np.sqrt(MU0 * RI * measure)[..., None, None]).reshape(-1, g.shape[-1])
    if "shell_edges" in space:
        from experiments.gap_native.surface_modes import shell_work

        gram = shell_work(space.get("base", space), weighted)
        if "shell_rule" in space:
            gram[:m, :m] = MU0 * RI * mass
        return gram
    return weighted.T @ weighted


def terminal_impedance(legs):
    """Use a common transverse metric at a vanishing arc.

    Avoid a first-order change of polarization from two independent
    Cholesky frames. Share the metric in proportion to the fraction
    of the radial excursion retained, and keep both tensors positive.
    """
    n, south = legs
    mean = (n["terminal"] + south["terminal"]) / 2
    share = np.clip(1 - (np.sin(n["end_angle"]) / np.sin(n["q"] * np.pi / 2)) ** 2, 0.0, 1.0)
    for leg in legs:
        correction = share[:, None, None] * (mean - leg["terminal"])
        leg["D"][:, :2, :2] += correction
        leg["terminal"] += correction
