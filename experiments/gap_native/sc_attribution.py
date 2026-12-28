"""Controls for the 2011-10-24 stiff replay."""

from datetime import datetime, timezone

import numpy as np
from kompe.constants import MU0

from experiments.gap_native.global_fields import RI
from pynamit.workflows.mage.gamera import _geographic_grid_in_sm


def scale_caps(sheet, pedersen, hall):
    """Scale the polar caps on the fixed geographic map."""
    if not (np.isfinite([pedersen, hall]).all() and min(pedersen, hall) > 0):
        raise ValueError("Use finite positive multipliers.")

    def scaled(theta, phi):
        p, h = sheet(theta, phi)
        a = _cap_weight(90 - theta, phi)
        return p * (1 + a * (pedersen - 1)), h * (1 + a * (hall - 1))

    return scaled


def _cap_weight(latitude, longitude):
    epoch = datetime(2011, 10, 24, 18, 25, tzinfo=timezone.utc)
    lat, _ = _geographic_grid_in_sm(latitude, longitude, epoch)
    u = np.clip((abs(lat) - 55) / 10, 0, 1)
    return u**2 * (3 - 2 * u)


def scale_layer(tie, pedersen=1.5, hall=1.8):
    """Perturb only 102–145 km at 18:25 before conductance floors."""
    from types import SimpleNamespace

    import h5py

    from experiments.gap_native.sc_replay import _sheet_interpolator
    from pynamit.workflows.mage.tiegcm import _apply_conductance_floor, _integrate_tiegcm_step

    with h5py.File(tie) as f:
        lat, lon = f["lat"][:], f["lon"][:]
        y, x = np.meshgrid(lat, lon, indexing="ij")
        weight = _cap_weight(y.ravel(), x.ravel()).reshape(y.shape)
        base = _integrate_tiegcm_step(SimpleNamespace(variables=f), 149)
        z = f["ZG"][149].astype(float) / 100
        dz = np.diff(np.clip(z, 102e3, 145e3), axis=0)
        p = base["SP"] + (pedersen - 1) * (f["SIGMA_PED"][149, :-1] * dz).sum(0) * weight
        h = base["SH"] + (hall - 1) * (f["SIGMA_HAL"][149, :-1] * dz).sum(0) * weight
    return _sheet_interpolator(lat, lon, *_apply_conductance_floor(p, h))


def radial_only(model, degree):
    """Use only magnetic energy required by the lower normal field.

    Retain the same currents, terminal response and output moments.
    The auxiliary coefficients enforce psi = W current_trace. The
    Schur complement then gives the reciprocal gradient of this
    vacuum energy for sheet and line currents. For sc_replay only.
    """
    space = model["space"]
    if model["cut"] is not None or "trace_basis" not in space:
        raise ValueError("Use the matched replay with current moments.")
    basis, trace = space["interior_basis"], space["trace_basis"]
    if not 1 <= degree <= max(trace.n):
        raise ValueError("Feedback degree must be present in the trace.")
    use = np.asarray(trace.n) <= degree
    n = np.asarray(trace.n)[use]
    weight = 4 * np.pi * MU0 * RI * n / (n + 1)
    coupling = ((n + 1) / (2 * n + 1))[:, None] * space["trace_projection"][use]
    m = len(n)
    H = np.zeros((m + len(model["R"]),) * 2)
    H[:m, :m] = -np.diag(1 / weight)
    H[:m, m:] = coupling
    H[m:, :m] = coupling.T
    legs = []
    for leg in model["legs"]:
        if np.any(leg["A"]) or not np.all(leg["w"] > 0):
            raise ValueError("Use stiff legs without probe points.")
        B = leg["moments"][..., use] / leg["w"][:, None, None]
        legs.append(dict(leg, L=np.zeros_like(leg["L"]), B=B))
    # Convert auxiliary coefficients back to the same regular potential
    # for trial_br. The output br still uses the entire current trace.
    keep = (np.asarray(basis.n) <= degree) & (np.asarray(basis.m) <= max(trace.m))
    projection = np.zeros((len(basis.n), m))
    projection[keep] = np.eye(m)
    space = dict(
        space,
        projection=projection,
        low=np.diag(1 / weight),
        stream_projection=np.zeros_like(space["stream_projection"]),
    )
    return dict(model, space=space, H=H, legs=legs)
