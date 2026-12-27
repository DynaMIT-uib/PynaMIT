"""Check the geometry and generator voltage at upper grazing."""

import numpy as np
from kompe import SphericalGrid

from pynamit.geomagnetism.field_lines import apex_surface


def check_incoming_potential(field, radius, basis, voltage):
    """Check smooth generator data for finite work at grazing.

    The conductance along the field diverges as 1/|b_r|. A
    smooth voltage must have zero slope in that direction on
    the fold. Otherwise it varies as the square root of the
    flux next to the edge of each cap and drives an infinite
    edge current, with the common sheet or with a load per cap.
    Ideal outer data, constant along B, pass. Test every input
    knot against its own rms angular gradient. Linear
    interpolation then preserves compatibility.

    Resolve the actual zero of B_r independently of the traced
    endpoint positions. On IGRF this is a sampled necessary
    condition, since the restriction need not be band limited.
    """
    if not np.any(voltage):
        return
    n = np.asarray(basis.n)
    if getattr(field, "traced", False):
        count = max(128, 8 * (int(n.max()) + 1))
        longitude = np.arange(count) * (360 / count)
        xyz, _ = apex_surface(field, radius, longitude)
        theta = np.rad2deg(np.arccos(xyz[:, 2] / radius))
        phi = np.rad2deg(np.arctan2(xyz[:, 1], xyz[:, 0])) % 360
    else:
        count = 2 * int(np.max(basis.m)) + 1
        theta = np.full(count, 90.0)
        phi = np.arange(count) * (360 / count)
    grid = SphericalGrid(theta=theta, phi=phi)
    _, bt, bp = field.field_components(radius, theta, phi)
    south = basis.scalar_evaluation_array(grid, gradient_component="theta", persist=False)
    east = basis.scalar_evaluation_array(grid, gradient_component="phi", persist=False)
    slope = bt[:, None] * (south @ voltage) + bp[:, None] * (east @ voltage)
    slope /= np.hypot(bt, bp)[:, None]
    rms = np.sqrt((n * (n + 1) / (2 * n + 1)) @ voltage**2)
    if not np.all(abs(slope) <= 1e-8 * rms):
        raise ValueError(
            "incoming_potential must have zero slope along the main field at upper grazing."
        )


def oblique_grazing_curve(field, upper):
    """Check a single fold on a traced coupling sphere.

    Use model south and east. The surface normal to the curve
    points towards increasing B_r. The tangent is rhat cross
    that normal. At a radial maximum B points across the curve
    towards decreasing B_r.

    Both rim measures arrive on the same curve. Keep them
    separate for work, use one copy for the magnetic diagnostic.
    """
    radius = upper["radius"]
    rim = upper["sheet_grid"]
    theta, phi = np.asarray(rim.theta), np.asarray(rim.phi)
    south, north = np.split(np.arange(theta.size), 2)
    separation = np.hypot(theta[south] - theta[north], (phi[south] - phi[north] + 180) % 360 - 180)
    if not np.all(separation < 1e-5):
        raise ValueError("The upper rims must meet on one grazing curve.")
    theta, phi = theta[south], phi[south]
    radial, bt, bp = field.field_components(radius, theta, phi)
    horizontal = np.hypot(bt, bp)
    if not np.all(abs(radial) < 1e-6 * horizontal):
        raise ValueError("The traced upper rim must satisfy B_r = 0.")

    # Centred differences of B_r at fixed radius. The scale cancels
    # in the angle. These offsets are in degrees, away from the poles.
    step = 1e-3
    if not np.all((step < theta) & (theta < 180 - step)):
        raise ValueError("The grazing curve must avoid the coordinate poles.")
    colatitude = theta + np.array([step, -step, 0.0, 0.0])[:, None]
    longitude = phi + np.array([0.0, 0.0, step, -step])[:, None]
    south, north, east, west = field.field_components(radius, colatitude, longitude)[0]
    dt, dp = south - north, (east - west) / np.sin(np.deg2rad(theta))
    normal = (bt * dt + bp * dp) / horizontal
    tangent = (bp * dt - bt * dp) / horizontal
    if not np.all(normal < -1e-8 * step * horizontal):
        raise ValueError("Require a regular radial maximum at upper grazing.")
    angle = np.arctan2(tangent, -normal)
    return dict(
        grid=SphericalGrid(theta=theta, phi=phi),
        direction=np.stack((bt, bp)) / horizontal,
        angle=np.rad2deg(angle),
    )
