"""Steady forcing and first inductive term for a dipole.

Use the cold matched experiment with identical generators at both
ends, no wind, constant conductances and no longitude dependence.
The terminal speed in the impedance is 1000 km/s. The speed in
the propagation delay need not equal it. Plasma mass first
enters the closed field-aligned current at order s².
"""

import numpy as np
from kompe.constants import MU0
from numpy.polynomial.legendre import leggauss
from scipy.constants import c as light_speed

from experiments.gap_native.continuity_return import RM, SEP
from experiments.gap_native.global_fields import RE, RI
from experiments.gap_native.lower_density import JOIN_RE, mass_density

PEDERSEN = 5.0
HALL = 8.0


def axis_wave(side, q, phi):
    """Positive q and eastward derivatives of 10 kV sin⁶(πq/2)."""
    a = np.pi * q / 2
    return 1e4 * np.column_stack((3 * np.pi * np.sin(a) ** 5 * np.cos(a), np.zeros_like(a)))


def static_sheet(latitude):
    """South and east sheet currents in A/m at latitude in radians.

    Both returning ports see the even load Z_A coth(s τ/2).
    Their currents vanish at DC. Escaping ports see Z_A alone.
    Here u = R_M/L, t = 1-u, x = |sin(latitude)|. Dividing the
    terminal voltage 2 ∂q U and both impedances by ∂q log L
    leaves 6 U0 t² u, μ0 v_A / √(1+3t), and 2x/[ΣP(1+3x²)].
    The last impedance follows from Eφ = 0 on a steady sphere.
    The current through the northern sheet points south for
    positive drive. Its Hall deflection is westward on both caps.
    """
    latitude = np.asarray(latitude)
    if not np.all(np.abs(latitude) <= np.pi / 2):
        raise ValueError("Use dipole latitude in radians between -π/2 and π/2.")
    x = np.sin(latitude)
    c = np.cos(latitude)
    t = 1 - (RM / RI) * c**2
    escaping = np.abs(latitude) >= np.arccos(np.sqrt(RI / SEP))
    t = np.where(escaping, t, 0.0)
    impedance = MU0 * 1e6 / np.sqrt(1 + 3 * t) + 2 * abs(x) / (PEDERSEN * (1 + 3 * x**2))
    south = np.sign(x) * 6e4 * t**2 * (RM / RI) * c / (RI * impedance)
    br = -2 * x / np.sqrt(1 + 3 * x**2)
    return np.stack((south, (HALL / PEDERSEN) * br * south), axis=-1)


def closed_slope(latitude, *, rows=16, columns=64):
    """Limit of Kφ/s in A s/m on closed dipole legs below R_M.

    At zero frequency the sole source of poloidal B is the
    eastward component of the sheet on escaping rays. Integrate
    its vector potential directly in SI, with target longitude
    zero. The east unit vectors have dot product cos(φ').

    Axisymmetry gives Eφ = -s Aφ. On undriven closed rays the
    two equal apex currents sum to zero. The leg polarization
    current is O(s²) because E itself starts at O(s). Thus Kθ
    is O(s²) and the leading Ohm law is Eφ = ηP Kφ.
    Latitude is in radians, positive northward.
    """
    latitude = np.asarray(latitude)
    if not np.all(np.abs(latitude) <= np.arccos(np.sqrt(RI / RM))):
        raise ValueError("Use a dipole latitude at or inside the R_M footprint.")
    if not isinstance(columns, int) or columns < 3:
        raise ValueError("Resolve the source rings with at least three azimuths.")
    # Polar angle on each escaping cap. The source and target
    # domains have a finite angular separation, even at the rim.
    x, w = leggauss(rows)
    width = np.arcsin(np.sqrt(RI / SEP))
    north = np.pi / 2 - width * (1 + x) / 2
    source = np.r_[north, -north]
    weight = np.tile(w * width / 2, 2) * np.cos(source)
    east = static_sheet(source)[:, 1]
    cos_phi = np.cos(np.arange(columns) * (2 * np.pi / columns))
    dot = np.sin(latitude)[..., None, None] * np.sin(source[:, None])
    dot = dot + np.cos(latitude)[..., None, None] * np.cos(source[:, None]) * cos_phi
    kernel = np.mean(cos_phi / np.sqrt(2 * (1 - dot)), axis=-1)
    potential = (MU0 * RI / 2) * np.sum(kernel * weight * east, axis=-1)
    return -((PEDERSEN**2 + HALL**2) / PEDERSEN) * potential


def closed_fac(edges, *, nodes=64):
    """Finite-area outward FAC divided by s² in A s²/m² at DC.

    Supply increasing signed latitude edges in radians within
    the R_M footprint. Use the filled daytime dipole without
    TIE data. Write x = sin(latitude), D²(x) = 1+3x², and
    ε = ρ/B² + ε0. Primes denote derivatives at s = 0.

    The q voltage Vq' is constant along the undriven leg because
    the DC magnetic field is poloidal. In signed x coordinates,
    Vx' = RI Eθ' / cos(latitude), Eθ' = -2x ηH Kφ' / D.
    The apex meridional current vanishes by symmetry. Integrate
    dI = s Vx dC from the apex, with dC = ε RI D²(w) dw/(2x)
    for w = sin(local latitude). The x factors cancel exactly.
    Subtract the radial polarization flux at RI before dividing
    by field-normal area. All integrals below omit the common
    factor RI² per radian of longitude.
    """
    edges = np.asarray(edges)
    if edges.ndim != 1 or len(edges) < 2 or not np.all(np.diff(edges) > 0):
        raise ValueError("Supply increasing signed latitude edges in radians.")
    slope = closed_slope(edges)
    x = np.sin(edges)
    D = np.sqrt(1 + 3 * x**2)
    eta = HALL / (PEDERSEN**2 + HALL**2)
    L = (RI / RE) / np.cos(edges) ** 2
    epsilon0 = 1 / (MU0 * light_speed**2)

    # Resolve the density join on each leg independently of
    # the circuit mesh. Both integration variables are signed.
    y, weight = leggauss(nodes)
    join = np.sign(x) * np.sqrt(np.maximum(0, 1 - JOIN_RE / L))
    measure = np.zeros_like(x)
    for lo, hi in ((np.zeros_like(x), join), (join, x)):
        half = (hi - lo) / 2
        w = lo[:, None] + half[:, None] * (1 + y)
        r = L[:, None] * (1 - w**2)
        rho = mass_density(L[:, None], r, short=True)
        measure += half * ((rho * r**6 / (3e-5) ** 2 + epsilon0 * (1 + 3 * w**2)) @ weight)
    flux = -eta * slope * measure / (np.cos(edges) * D)

    # Split the footprint integral where the density model's
    # short-tube reference changes at L = 1.6 Earth radii.
    knot = np.sqrt(1 - RI / (1.6 * RE))
    extra = np.clip([-knot, knot], x[0], x[-1])
    grid = np.unique(np.r_[x, extra])
    y, weight = leggauss(20)
    half = np.diff(grid) / 2
    u = grid[:-1, None] + half[:, None] * (1 + y)
    c = np.sqrt(1 - u**2)
    rho = mass_density(RI / (RE * c**2), RI / RE, short=True)
    epsilon = rho * (RI / RE) ** 6 / ((3e-5) ** 2 * (1 + 3 * u**2)) + epsilon0
    radial = eta * c / np.sqrt(1 + 3 * u**2) * closed_slope(np.arcsin(u))
    polar = np.cumsum(np.r_[0, half * ((epsilon * radial) @ weight)])
    area = np.diff(2 * np.sign(x) * x**2 / (D + 1))
    return (-np.diff(flux) - np.diff(polar[np.searchsorted(grid, x)])) / area


def extrapolate(samples, step):
    """Return the intercept and slope from s = step × (1, 2, 4).

    Differentiate the quadratic interpolant at zero. Keeping
    both terms separates a spurious steady current from the
    inductive slope, even when the former is much larger.
    """
    if not np.isfinite(step) or step <= 0:
        raise ValueError("Use a positive real Laplace step in inverse seconds.")
    a, b, c = np.asarray(samples)
    return (8 * a - 6 * b + c) / 3, (-4 * a + 5 * b - c) / (2 * step)
