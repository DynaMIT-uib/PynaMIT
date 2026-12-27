"""Magnetic return from local shear on spherical and shaped cuts.

Stationary two-cap CPU quadrature. No path or auxiliary exterior grid.
The outward shear field has a normal component. Subtract its potential
continuation before adding the potential of the *total* normal field.
Reciprocity gives the same scalar correction in the magnetic moments
and in the work voltage. See the variational boundary study.
"""

import numpy as np
from kompe import SphericalGrid
from kompe.constants import MU0
from scipy.linalg import cho_solve

from pynamit.simulation.electrodynamics.gap_alfven import (
    _rim_gradients,
    _rim_slopes,
    complete_lobe_rim,
    hemispheric_load_functions,
)
from pynamit.simulation.electrodynamics.gap_evolution import lobe_rim_variations
from pynamit.simulation.electrodynamics.gap_inductance import _rotated_harmonic_blocks


def check_rim_voltage(check, rim):
    """Require equal rim voltages in all resolved neutral variations."""
    if not np.all(np.isfinite(rim)) or np.any(abs(check @ rim) > 1e-11 * (abs(check) @ abs(rim))):
        raise ValueError("Supply a common resolved generator voltage at the two rims.")


def close_cap_rim(top, load, items, order):
    """Match resolved rim work voltages up to cap gauges.

    Eliminate additional neutral edge pairs beyond the current space
    before constructing the magnetic return or its voltage adjoint.
    """
    tests = lobe_rim_variations(items, top).T @ top["edge_current"] * top["sheet_weight"]
    if order > top["max_order"]:
        tests = np.vstack((tests, complete_lobe_rim(top, load, items, order)))
    top["neutral_edge_tests"] = tests


def shear_trace(t, gradient):
    """Minimum transverse H per unit conductance, in a local frame.

    t is the outward unit field (normal, tangent 1, tangent 2), with
    positive normal component. The gradient is tangential. Outputs are
    -n x H and n . H for each voltage, with axes (component,point,mode)
    or (point,mode). Compute the normal component without dividing by
    the crossing cosine, including arbitrarily close to the rim.
    """
    c, a, b = t[:, :, None]
    u, v = gradient
    along = (a * u + b * v) / c
    sheet = np.stack((-c * u - a * along, -c * v - b * along))
    return sheet, b * u - a * v


def _magnetic_tests(top, basis):
    """W and exterior scalar potential V in units of 1/R0."""
    grid = top["grid"]
    if "surface" not in top:
        # On a sphere the native components already use the local frame.
        W = np.empty((2, len(top["area"]), len(basis.n)))
        for r, rotated in _rotated_harmonic_blocks(basis, grid):
            W[:, r] = -rotated
        V = np.asarray(basis.scalar_evaluation_array(grid, persist=False)) * basis.n
        return W, V
    surface = top["surface"]
    radius = surface["radius"]
    unit = surface["position"] / radius[:, None]
    angle = np.deg2rad(grid.phi)
    east = np.column_stack((-np.sin(angle), np.cos(angle), np.zeros_like(angle)))
    frame = np.stack((np.cross(east, unit), east))
    local = np.einsum("ipa,jpa->ijp", top["tangent"], frame)
    degree = np.asarray(basis.n)
    V = np.empty((len(radius), len(degree)))
    W = np.empty((2, *V.shape))
    for r, rotated in _rotated_harmonic_blocks(basis, grid):
        at = SphericalGrid(theta=grid.theta[r], phi=grid.phi[r])
        Y = np.asarray(basis.scalar_evaluation_array(at, persist=False))
        scale = (top["radius"] / radius[r, None]) ** (degree + 1)
        V[r] = degree * scale * Y
        W[:, r] = -scale * np.einsum("ijp,jpk->ipk", local[:, :, r], rotated)
    return W, V


def _rim_lift(top, W):
    """Cancel the grazing component of W before the voltage projection.

    At cap latitude alpha=0 set L=0 and d_alpha L=-W_alpha.
    Extend each Fourier coefficient as sin(alpha) cos(alpha)^|m|.
    This is a lifting of the derivative, not a surface current profile.
    The remaining correction is solved for in the finite-work space.
    """
    surface = top["surface"]
    alpha = surface["latitude_nodes"]
    nr, nc = len(alpha), len(surface["longitude_deg"])
    nh = W.shape[-1]
    # W_alpha = -side * W_south on the unit label sphere.
    X = np.linalg.inv(top["gradient_map"].transpose(2, 0, 1))
    south = np.einsum("pi,ipk->pk", X[:, 0], W).reshape(2, nr, nc, nh)
    if "edge_rule" in surface:
        edge = surface["edge_rule"]
    else:
        z, w = np.polynomial.legendre.leggauss(nr)
        k = np.arange(nr)
        edge = (np.polynomial.legendre.legvander(z, nr - 1) @ ((k + 0.5) * (-1.0) ** k)) * w
    value = np.einsum("ji,sijk->jk" if edge.ndim == 2 else "i,sijk->jk", edge, south) * 0.5
    coeff = np.fft.rfft(value, axis=0)
    order = np.arange(len(coeff))
    if alpha.ndim == 2:
        # The Fourier synthesis is at a different physical latitude
        # in every column. Use real-series multiplicities explicitly.
        phase = np.exp(1j * np.outer(np.radians(surface["longitude_deg"]), order))
        phase[:, 1 : (nc + 1) // 2] *= 2
    u, c = np.sin(alpha[..., None]), np.cos(alpha[..., None])
    power = c ** (order - 1)

    def rows(profile, signed):
        if alpha.ndim == 2:
            block = ((profile * phase) @ coeff).real / nc
        else:
            block = np.fft.irfft(profile[:, :, None] * coeff, n=nc, axis=1)
        x = block.reshape(nr * nc, nh)
        return np.vstack((-x if signed else x, x))

    lift = rows(u * c * power, True)
    gradient = np.stack(
        (rows((order * u**2 - c**2) * power, False), rows(1j * order * u * power, True))
    )
    return lift, np.einsum("ijp,jpk->ipk", top["gradient_map"], gradient)


def shear_return(top, load, basis, speed, order, degree, *, connector=None):
    """Get magnetic moments and voltage correction at fixed shear load.

    On a cut with current measure dI, <I_k,dI> = int W_k . K + V_k H_n.
    K is the minimum shear sheet. V_k H_n restores the normal shear flux
    discarded by a purely tangential sheet. The common rim constraint
    includes every phase of the voltage basis. Constants drop out by cap
    neutrality. The residual formulation also tests the prescribed dI
    against the explicit nonzero-slope lift.
    """
    W, V = _magnetic_tests(top, basis)
    if "tau_tie" in top and top["tau_tie"] > 0:
        # All grazing lines now close through the connector.
        lift, gradient = 0.0, np.zeros_like(W)
    elif "surface" in top:
        lift, gradient = _rim_lift(top, W)
    else:
        # The spherical chart orders southern rows from pole to rim.
        # Use its signed crossing coordinate and the actual edge nodes.
        # Match all magnetic phases even on a coarser load.
        if "tau_o" in top:
            # Only the first pair of edges is the grazing curve.
            columns = len(top["edge_longitude"])
            top_rim = dict(top, sheet_longitude=top["sheet_longitude"][:columns])
        else:
            top_rim = top
        phases = len(top_rim["sheet_longitude"]) // 2
        limit = (phases - 1) // 2
        slopes = _rim_slopes(top_rim, basis, limit)
        value, deriv = _rim_gradients(top, slice(None), limit)
        lift, gradient = -value @ slopes, -deriv @ slopes
        if "tau_o" in top:
            # Lift only on the band. Its trace vanishes at both
            # OCBs and its slope still cancels W at grazing.
            tau = top["tau"]
            taper = np.where(top["band"], 1 - (tau / top["tau_o"]) ** 2, 0)
            south = 2 * top["branch"] * tau * np.sqrt(1 - tau**2) / top["tau_o"] ** 2
            slope = top["gradient_map"][:, 0] * (south * top["band"])
            gradient = gradient * taper[:, None] + slope[:, :, None] * lift
            lift *= taper[:, None]
    t = top["field"] / np.linalg.norm(top["field"], axis=0)
    t *= np.sign(t[0])
    area = top["area"] / (MU0 * speed * top["radius"] ** 2)
    n = len(load["K"])
    rhs = np.zeros((n, V.shape[1]))
    normal = np.zeros_like(rhs)
    block = max(1, 2**17 // n)
    for start in range(0, len(area), block):
        r = slice(start, start + block)
        if "gradient" in load:
            angular = load["gradient"][:, r]
        else:
            _, G, _ = hemispheric_load_functions(top, r, order, degree)
            angular = G[1:] * top["radius"]
        sheet, hn = shear_trace(t[:, r], angular)
        for i in range(2):
            rhs += (sheet[i].T * area[r]) @ (W[i, r] + gradient[i, r])
        normal += (hn.T * area[r]) @ V[r]
    # The admissible gradients have a common rim trace up to cap gauges.
    tests = top["neutral_edge_tests"]
    if connector is not None:
        # The opposite inner edges carry a physical arc between
        # them. Its projection replaces the zero path at contact.
        # Only the magnetic return sees this extra constraint.
        inner, path = connector["tests"], connector["path"]
        tests = np.vstack((tests, inner))
    E = load["sheet_values"] @ tests.T
    correction = cho_solve(load["factor"], rhs + normal)
    if E.shape[1]:
        Z = cho_solve(load["factor"], E)
        mismatch = E.T @ correction
        if connector is not None:
            mismatch[-len(inner) :] -= path
        gram = E.T @ Z
        correction -= Z @ np.linalg.solve(gram, mismatch)
        if connector is not None:
            # Refine on the sampled edges. A short path can be
            # many orders smaller than the two separate returns.
            residual = tests @ (load["sheet_values"].T @ correction)
            residual[-len(inner) :] -= path
            correction -= Z @ np.linalg.solve(gram, residual)
    line = lift + load["cap_values"].T @ correction
    rim = load["sheet_values"].T @ correction
    moments = (top["jr"] * top["area"]) @ line
    moments += (top["edge_current"] * top["sheet_weight"]) @ rim
    return line, rim, moments
