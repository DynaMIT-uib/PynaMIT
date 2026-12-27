"""Uniform-pressure interchange and parallel sound in a traced chart.

CPU reference in SI. The magnetic tube labels are q (poleward) and
phi (apex longitude, radians). Each tube spans the two crossings.
Use positive magnetic flux F per dq dphi. A potential Phi gives
label velocity (-Phi_phi, Phi_q)/F. The center port takes current
into the gas. Both components act on the same gas displacement.
"""

import numpy as np
from scipy.linalg import eigh_tridiagonal

from experiments.gap_native.mage_lateral import GAMMA


def prepare_sound(ray, rho, pressure_pa):
    """Prepare the static spring and the parallel spectrum per weber.

    With uniform equilibrium P and fixed field, the adiabatic
    interchange stiffness is gamma P V dlogV (dlogV)^T. V is the
    volume per flux in m/T, integrated over the entire arc.

    Let z be its cumulative fractional volume from north to south.
    A label displacement X and relative shift eta along z give
    parallel displacement h dot X + B V eta. Each h is the pair of
    signed longitudinal shifts in metres at fixed z. Enforce eta=0
    at the end spheres. The extra compression energy per weber is
    gamma P V integral |d eta/dz|^2 dz / 2. The transverse inertia
    already belongs to the shear legs. Use gas density in kg/m³
    here regardless of the numerical light speed.
    """
    z, B, V, h, slope = (np.asarray(ray[key], float) for key in ("z", "B", "V", "h", "dlogV"))
    rho = np.asarray(rho, float)
    if (
        np.ndim(pressure_pa) != 0
        or not (np.isfinite(pressure_pa) and pressure_pa > 0)
        or z.ndim != 2
        or not len(z)
        or z.shape[1] < 3
        or B.shape != z.shape
        or rho.shape != z.shape
        or h.shape != (*z.shape, 2)
        or V.shape != (len(z),)
        or slope.shape != (len(z), 2)
        or not all(np.isfinite(x).all() for x in (z, B, V, rho, h, slope))
        or not (np.all(V > 0) and np.all(B > 0) and np.all(rho > 0))
        or not np.allclose(z[:, [0, -1]], [0.0, 1.0], rtol=0, atol=1e-13)
        or np.any(np.diff(z, axis=1) <= 0)
    ):
        raise ValueError(
            "Require complete ordered tubes with positive pressure, B, density and volume."
        )

    dz = np.diff(z, axis=1)
    dual = np.zeros_like(z)
    dual[:, 1:] += dz / 2
    dual[:, :-1] += dz / 2
    root = np.sqrt(V[:, None] * rho * dual)
    shift = root[..., None] * h
    ends = shift[:, [0, -1]]
    endpoint = ends.transpose(0, 2, 1) @ ends

    # Eliminate the interior nodal displacements using the normal
    # modes of their mass-scaled stiffness. Keep signed projections
    # until taking the outer products, including the mixed term.
    scale = (root * B * V[:, None])[:, 1:-1]
    spring = GAMMA * pressure_pa * V[:, None] / dz
    main = (spring[:, 1:] + spring[:, :-1]) / scale**2
    off = -spring[:, 1:-1] / (scale[:, 1:] * scale[:, :-1])
    omega2 = np.empty_like(main)
    coupling = np.empty_like(shift[:, 1:-1])
    for i in range(len(z)):
        omega2[i], modes = eigh_tridiagonal(main[i], off[i])
        coupling[i] = modes.T @ shift[i, 1:-1]
    if np.any(omega2 <= 0):
        raise ArithmeticError("The fixed-end acoustic spectrum must be positive.")
    stiffness = (GAMMA * pressure_pa * V)[:, None, None] * slope[:, :, None] * slope[:, None, :]
    return dict(stiffness=stiffness, omega2=omega2, coupling=coupling, endpoint=endpoint)


def pressure_admittance(ray, sound, s, *, spring_only=False):
    """Return the center current per modal voltage in siemens.

    Use exp(s t) with a nonzero Laplace frequency in 1/s. The weak
    pressure response includes boundary terms for labels cut by the
    perimeter of this chart. A common constant potential does no work.
    """
    if np.ndim(s) != 0 or not np.isfinite(s) or s == 0 or np.real(s) < 0:
        raise ValueError("Use a nonzero finite frequency with nonnegative real part.")
    F, weight, G = (np.asarray(ray[key], float) for key in ("flux", "weight", "G"))
    if (
        F.shape != (len(sound["stiffness"]),)
        or weight.shape != F.shape
        or G.ndim != 3
        or G.shape[:2] != (len(F), 2)
        or not all(np.isfinite(x).all() for x in (F, weight, G))
        or np.any((F <= 0) | (weight <= 0))
    ):
        raise ValueError("Use positive flux and weights with two voltage derivatives per ray.")

    Z = sound["stiffness"] / s
    if not spring_only:
        omega2 = sound["omega2"]
        den = omega2 + s**2
        if np.any(den == 0):
            raise ArithmeticError("Undamped acoustic pole. Specify a finite forcing history.")
        coupling = sound["coupling"]
        moving = coupling.transpose(0, 2, 1) @ (coupling * (omega2 / den)[..., None])
        Z = Z + s * (sound["endpoint"] + moving)

    # Power uses F dq dphi and each velocity contributes 1/F.
    A = np.stack((-G[:, 1], G[:, 0]), axis=1) * np.sqrt(weight / F)[:, None, None]
    n = G.shape[-1]
    return A.reshape(-1, n).T @ (Z @ A).reshape(-1, n)
