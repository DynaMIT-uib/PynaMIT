"""Sharp latitude regions and finite conjugate-footpoint residuals."""

import numpy as np
from kompe.math import get_array_module, pointwise_component_map

CONSTRAINT_NORM = "physical_vector_v1"


def constraint_grids(main_field, coupling_latitude, point_count):
    """Return uncoupled caps and paired northern/southern low latitudes.

    Each region has its own Gauss rule in sin(magnetic latitude), with
    uniform longitude. The total sampling density follows the model
    grid's point count, independently of the coefficient basis. Nodes
    lie strictly inside each region: neither a discontinuous mask nor
    a displacement from the equator is needed.
    """
    n_latitude = max(2, int(np.ceil(np.sqrt(point_count / 2))))
    n_longitude = 2 * n_latitude
    longitude = np.arange(n_longitude) * (360.0 / n_longitude)
    bands = []
    for lower, upper in ((coupling_latitude, 90.0), (0.0, coupling_latitude)):
        if lower == upper:
            bands.append((None, None, None))
            continue
        count = max(1, int(np.ceil(n_latitude * (upper - lower) / 180.0)))
        nodes, weights = np.polynomial.legendre.leggauss(count)
        a, b = np.sin(np.deg2rad([lower, upper]))
        mu = (a + b) / 2 + (b - a) / 2 * nodes
        latitude, phi = np.broadcast_arrays(np.rad2deg(np.arcsin(mu))[:, None], longitude)
        area = np.broadcast_to(weights[:, None] * (b - a) * np.pi / n_longitude, latitude.shape)
        bands.append((latitude.ravel(), phi.ravel(), area.ravel()))

    cap_latitude, phi, area = bands[0]
    caps = None
    if cap_latitude is not None:
        caps = main_field.grid_from_magnetic_coordinates(
            np.concatenate((cap_latitude, -cap_latitude)),
            np.tile(phi, 2),
            area_weights=np.tile(area, 2),
        )
    latitude, phi, area = bands[1]
    if latitude is None:
        return caps, None, None
    north = main_field.grid_from_magnetic_coordinates(latitude, phi, area_weights=area)
    south = main_field.grid_from_magnetic_coordinates(-latitude, phi, area_weights=area)
    return caps, north, south


def footpoint_residual_maps(north, south, north_area, south_area):
    """Eliminate a shared apex quantity in the physical surface L2 norm.

    Forward arrays have shape (components, apex components, points).
    For each pair, y_N = D_N q and y_S = D_S q. With
    A = [sqrt(w_N) D_N; sqrt(w_S) D_S], the residual is
    (I - A A+) [sqrt(w_N) y_N; sqrt(w_S) y_S].

    This measures the minimum physical field correction needed to
    satisfy field-line mapping. No inverse Br or extra global unknowns
    are introduced. The small batched SVD is geometry-only; its rank
    cutoff is roundoff, not latitude regularization or a solver choice.
    A bounded residual does not bound the eliminated apex quantity near
    a rank change or impose equatorial regularity on projected fields.
    """
    xp = get_array_module(north, south)
    components = north.shape[0]
    w_north, w_south = xp.sqrt(xp.asarray(north_area)), xp.sqrt(xp.asarray(south_area))
    forward = xp.moveaxis(xp.concatenate((north * w_north, south * w_south), axis=0), -1, 0)
    u, singular_values, _ = xp.linalg.svd(forward, full_matrices=False)
    cutoff = max(forward.shape[1:]) * xp.finfo(forward.dtype).eps * singular_values[:, :1]
    u = u * (singular_values > cutoff)[:, None, :]
    residual = xp.eye(2 * components, dtype=forward.dtype) - u @ xp.swapaxes(u, -1, -2)
    residual = xp.moveaxis(residual, 0, -1)
    return (
        pointwise_component_map(residual[:, :components] * w_north),
        pointwise_component_map(residual[:, components:] * w_south),
    )
