"""Compare conventional PynaMIT and the dipole gap on paired Dong data.

Use the same GAMERA incident radial field and radial reference
current, in a fixed dipole frame, and the same TIEGCM histories.
No additional ReMIX potential enters this controlled comparison.
Convert the incident field to the shielded boundary input of
conventional PynaMIT. Its prescribed current is the reference
current of the common-current law, not its unknown delivered current.
"""

import json

import numpy as np
from kompe import SHBasis, SphericalGrid
from kompe.constants import EARTH_RADIUS_M
from scipy.special import roots_legendre

from experiments.gap_native import mage_forms as forms
from experiments.gap_native.mage_forms import RI


def paired_fields(folder, degree, order):
    """Restrict the archived vector-field fit to shared source modes."""
    if not 0 <= order <= min(degree, 5) or not 1 <= degree <= 26:
        raise ValueError("Use modes within the GAMERA fit.")
    basis = SHBasis(26, 5)
    keep = (basis.n <= degree) & (basis.m <= order)
    with np.load(folder / "spectrum-26-5-1.npz") as data:
        return data["steps"], data["external"][keep], data["jr"][keep]


def reference_work(model, basis, jr):
    """Apply surface work of the same jr used over prescribed caps.

    For a harmonic Y_n of outward current density the reference
    sheet times R_M is -R_M² grad_Omega Y_n / (n(n+1)).
    Any divergence-free part drops out by stationarity of the
    physical sheet. The Fourier derivative of p is -m q.
    """
    mesh = model["mesh"]
    z = mesh["z"]
    x = mesh["sign"][len(z) :] * z
    grid = SphericalGrid(theta=np.rad2deg(np.arccos(x)), phi=np.zeros_like(x))
    Y = basis.scalar_evaluation_array(grid, persist=False)
    dY = basis.scalar_evaluation_array(grid, gradient_component="theta", persist=False)
    sine = np.arange(len(basis.n)) >= basis.cosine_order.size
    radius = RI / mesh["ratio"]
    drive = []
    for j, b in enumerate(model["blocks"]):
        m = b["m"]
        selected = basis.m == m
        columns = selected & ~sine
        n = basis.n[columns]
        theta, phi = b["upper"]
        norm = np.sqrt(2) if m else 1.0
        w = (theta.T * (mesh["dz"] * b["Z"][0])) @ (-dY[:, columns])
        w += (phi.T * (mesh["dz"] * b["Z"][1] * m / np.sqrt(1 - x * x))) @ Y[:, columns]
        scale = radius**2 / (norm * n * (n + 1))
        v = np.zeros((b["size"], jr.shape[1]))
        v[: b["nf"]] = (w * scale) @ jr[selected & (sine == (j > 0 and j % 2 == 0))]
        drive.append(v)
    return np.vstack(drive)


def prescribed_current(inputs, radius, basis, jr, times, rows):
    """Fit outward current on dipole caps by flux conservation.

    Use Gauss quadrature in z = |cos(theta_M)|. With x the signed
    footprint cosine, |dx/dz| = (R_I/R_M) z / |x|. The area-weighted
    current moments stay finite even when density grows like 1/z.
    """
    t, w = roots_legendre(rows)
    z = (1 + t) / 2
    z = np.r_[z, -z]
    ratio = RI / radius
    x = np.sign(z) * np.sqrt(1 - ratio * (1 - z**2))
    jacobian = ratio * z / x
    columns = 2 * basis.max_order + 2
    lon = np.tile(np.arange(columns) * 360 / columns, len(x))
    area = np.repeat(np.tile(w, 2) * jacobian * np.pi / columns, columns)
    outer = SphericalGrid(theta=np.repeat(np.rad2deg(np.arccos(z)), columns), phi=lon)
    lower = SphericalGrid(
        theta=np.repeat(np.rad2deg(np.arccos(x)), columns), phi=lon, area_weights=area
    )
    density = basis.scalar_evaluation_array(outer, persist=False) @ jr
    density /= np.repeat(jacobian, columns)[:, None] * ratio**2
    inputs.set_boundary_jr(density.T, grid=lower, time=times, reg_lambda=0.1)
    inputs["boundary_jr"].attrs["minimum_magnetic_latitude_deg"] = float(
        np.rad2deg(np.arccos(np.sqrt(ratio)))
    )


def conventional_boundary_Br(basis, radius, incident):
    """Express incident Br as conventional boundary Br, both in T.

    For a regular incident harmonic e, the shielding response
    cancels q**(n-1) e at the ionosphere. Its irregular field at
    the boundary is therefore -q**(2n+1) e, with q = RI / RM.
    PynaMIT removes that image when it reads the source, even
    when reflection of the evolving field at RM is disabled.
    Coefficient axis first, then time.
    """
    return (1 - (RI / radius) ** (2 * basis.n + 1))[:, None] * incident


def neutral_inputs(folder, degree, order, resolution, first, last):
    """Fit the archived conductance and wind on the requested grid."""
    from pynamit import InputPreparation

    with np.load(folder / "geometry.npz") as g:
        radius, moment = float(g["radius"]), float(g["moment"])
        rotation, lat, lon = g["rotation"][0], g["lat"], g["lon"]
        steps = g["steps"]
        times = g["seconds"]
    if first not in steps or last not in steps or last <= first:
        raise ValueError("Choose a complete paired interval.")
    keep = (steps >= first) & (steps <= last)
    steps, times = steps[keep], times[keep]
    inputs = InputPreparation(
        Nmax=degree,
        Mmax=order,
        Ncs=resolution,
        RI=RI,
        RM=radius,
        t0="2011-10-24 18:00:10",
        main_field_B0=abs(moment) / EARTH_RADIUS_M**3,
        area_weighted_least_squares=True,
    )
    grid = inputs.model_grid
    sampling = forms.geographic_sampling(grid, rotation, lat, lon)
    B = inputs.main_field.evaluate(grid, RI)
    for start in range(0, len(steps), 12):
        part = slice(start, start + 12)
        histories = []
        for step in steps[part]:
            with np.load(folder / f"neutral-{step}.npz") as data:
                if int(data["step"]) != step:
                    raise ValueError("Mismatched TIEGCM time.")
                sp, sh, wind = forms.ionospheric_law(data, sampling, B, full_wind=True)
                histories.append(np.vstack((sp, sh, wind)))
        sp, sh, er, et, ep = np.stack(histories, axis=1)
        inputs.set_conductance(pedersen=sp, hall=sh, grid=grid, time=times[part], reg_lambda=0.1)
        inputs.set_E_neutral_wind(er, et, ep, grid=grid, time=times[part], reg_lambda=0.1)
    return inputs, steps, times


def conventional_setup(folder, degree, order, resolution, rows, first, last):
    """Prepare the conventional simulation for a paired interval."""
    from pynamit import Simulation
    from pynamit.simulation.config import dipole_coupling_latitude, dipole_fac_integration_radii

    inputs, steps, times = neutral_inputs(folder, degree, order, resolution, first, last)
    radius = inputs.config.RM
    basis = SHBasis(degree, order)
    labels, external, jr = paired_fields(folder, degree, order)
    keep = (labels >= first) & (labels <= last)
    np.testing.assert_array_equal(steps, labels[keep])
    boundary_Br = conventional_boundary_Br(basis, radius, external[:, keep])
    inputs.set_coefficients("boundary_Br", boundary_Br.T, time=times)
    prescribed_current(inputs, radius, basis, jr[:, keep], times, rows)
    simulation = Simulation.from_inputs(
        inputs,
        enable_pfac_coupling=True,
        enable_interhemispheric_coupling=True,
        interhemispheric_coupling_latitude=dipole_coupling_latitude(RI, radius),
        interhemispheric_electric_field_weight=1e-5,
        magnetic_boundary_shielding=False,
        fac_integration_radii=dipole_fac_integration_radii(RI, radius, 40),
        integrator="exponential",
        toroidal_potential_regularization_lambda=0.0,
    )
    print("Conventional input knots", len(times), "grid points", inputs.model_grid.size)
    return simulation, basis, steps, times


def conventional(folder, output, degree, order, resolution, rows, last, first=1099):
    """Evolve conventional PynaMIT at 10 s cadence."""
    simulation, basis, steps, times = conventional_setup(
        folder, degree, order, resolution, rows, first, last
    )
    scale = 1e9 * (EARTH_RADIUS_M / RI) ** (basis.n - 1)
    settings = [degree, order, resolution, rows, "incident_with_ionospheric_image"]
    records = {}
    initial = None
    if first != 1099:
        records = json.loads(output.read_text())
        if next(reversed(records)) != str(first) or records["settings"] != settings:
            raise ValueError("Restart with the same settings at the previous final step.")
        initial = np.array(records[str(first)]["ground_Br_nT"]) / scale
    else:
        records["settings"] = settings
    if initial is not None:
        simulation.set_state(initial, time=times[0])
    samples = simulation.iter_evolve_to_time(
        float(times[-1]),
        output_times=times,
        batch_size=8,
        field_names=("induced_Br",),
        initialize_from_equilibrium=initial is None,
        sample_equilibrium=False,
    )
    dates, fields = zip(*((t, d["dynamic"]["induced_Br"]) for t, d in samples), strict=True)
    np.testing.assert_allclose(np.concatenate(dates), times)
    radial = np.hstack(fields).T * scale
    if initial is not None:
        np.testing.assert_allclose(radial[0], initial * scale, atol=1e-10, rtol=1e-12)
    for step, field in zip(steps, radial, strict=True):
        records[int(step)] = dict(
            ground_Br_nT=field.tolist(), ground_nT=float(np.linalg.norm(field / np.sqrt(basis.n)))
        )
    output.write_text(json.dumps(records, allow_nan=False) + "\n")
