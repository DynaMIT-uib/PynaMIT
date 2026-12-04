"""Observe complete magnetic energy on one unchanged coupled trajectory.

Keep the finite-harmonic field's poloidal/current/potential cross terms,
but replace its two scalar self energies and toroidal energy by physical
surface forms. Contract to saved states and rates BEFORE integration;
retain just one interior sphere, not a matrix of unit-state fields.

The independent potentials, FACs and separating sheets are all retained.
The same-trajectory harmonic observer supplies mixed terms and boundary
power. Auxiliary-space, source, radial and quadrature refinement remain
necessary: completing these sectors does not establish that unretained
poloidal current fields are negligible. No evolution, fitted correction,
energy symmetrization or rank truncation is performed here.
"""

# Reuse the frozen audit's physical geometry and numerical forms.
# ruff: noqa: E402

import argparse
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import roots_legendre

AUDIT = (
    Path(__file__).resolve().parents[2] / "docs/validation/igrf_interface_transmission_2026-10-24"
)
sys.path.insert(0, str(AUDIT))

# isort: split
from current_basis import CurrentBasis
from experiments.igrf.surface_scalar import splines
from fractional_igrf_check import sphere_form
from magnetic_fields import read_arrays
from scripts.tools.check_igrf_current_reconstruction import factored_current
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_tube_field import load_tube_geometry
from shell_current import shell_current_source
from surface_form import poisson_inverse
from surface_resolvent import energy_work, prolong, sphere_operators


def total_scalar_trace(saved, options, auxiliary, *, upper):
    """Embed the unchanged total trace, with values then ODE rates.

    chi = psi_DF_lower + chi_free_lower;
    U = psi_DF_upper - chi_free_upper.
    Each physical spline is inserted into the actual auxiliary knots;
    real Fourier modes are zero-padded, never projected or refitted.
    U is the TOTAL upper potential: subtracting the particular-current
    trace here would count that correction twice in the magnetic energy.
    """
    name = "upper" if upper else "lower"
    k, m, _, _, p = options[name + "_source"]
    ks, ms, ps = options[name + "_scalar"]
    ma = (auxiliary.width - 1) // 2
    if ma < max(m, ms):
        raise ValueError("Auxiliary longitude order must retain every physical scalar mode.")
    nt = len(saved["times"])
    source = saved[name + "_source"][:, :, 1].reshape(-1, 2 * m + 1, 2 * nt)
    free = np.concatenate((saved[name + "_scalar"], saved[name + "_scalar_rate"]), axis=-1)
    total = np.zeros((*auxiliary.shape, 2 * nt))
    for coefficients, intervals, degree, modes, sign in (
        (source, k, p, m, 1),
        (free, ks, ps, ms, -1 if upper else 1),
    ):
        values = prolong(
            coefficients, (splines(intervals, degree),) * len(auxiliary.charts), auxiliary.bases
        )
        phases = np.r_[np.arange(modes + 1), ma + np.arange(1, modes + 1)]
        total[:, phases] += sign * values
    return total


def scalar_energy(saved, options, geometry, rule, *, upper):
    """Full scalar self form, not a finite-harmonic approximation."""
    name = "upper" if upper else "lower"
    form = sphere_form(
        geometry,
        upper=upper,
        intervals=rule["intervals"],
        m=rule["m"],
        degree=options[name + "_source"][-1],
        order=rule["order"],
        longitudes=rule["longitudes"],
    )
    trace = total_scalar_trace(saved, options, form, upper=upper)
    return scalar_trace_energy(form, trace, rule, upper=upper)


def scalar_trace_energy(form, trace, rule, *, upper):
    """Magnetic self-energy of total scalar traces on one sphere."""
    radius = OUTER if upper else INNER
    K, M, inverse, free, _ = sphere_operators(form, radius)
    coefficients = trace.reshape(np.prod(form.shape), -1)[free]
    work, solves = energy_work(
        K,
        M,
        inverse,
        coefficients,
        radius,
        upper=upper,
        order=rule["resolvent_order"],
        rtol=rule["rtol"],
    )
    gram = coefficients.T @ work
    # These bounds cover ONLY the omitted s-integral tails. They do
    # not bound auxiliary-space, quadrature or iterative-solve errors.
    low = radius / (3 * np.pi) * np.exp(-72) if upper else radius / (2 * np.pi) * np.exp(-24)
    high = (4 if upper else 2) * radius / np.pi * np.exp(-36)
    # Integrate squared values/gradients directly: subtractive stiffness
    # products can give a tiny negative norm for a constant potential.
    # Use the same regular pole space as the shifted-solve operator.
    regular = np.zeros_like(trace, order="C")
    regular.reshape(np.prod(form.shape), -1)[free] = coefficients
    tail = np.empty(coefficients.shape[1])
    for i in range(len(tail)):
        value = form.values(regular[..., i])[..., 0]
        gradient = form.gradient(regular[..., i])
        mass_norm = np.sum(form.weights * value**2) / radius**2
        gradient_norm = np.einsum("qvcf,qvcf,qv->", gradient, gradient, form.weights)
        tail[i] = low * mass_norm + high * gradient_norm
    return gram, dict(
        rule=rule,
        area_relative_error=float(form.weights.sum() / (4 * np.pi * radius**2) - 1),
        omitted_resolvent_tail_pairing_bound=np.sqrt(tail[:, None] * tail[None, :]).tolist(),
        raw_reciprocity_absolute=float(np.linalg.norm(gram - gram.T)),
        solves=solves,
    )


def toroidal_energy(geometry, coordinates, amplitudes, rule):
    """Integrate toroidal energy, including volume/sheet cross terms.

    On each sphere -Delta_S psi=j_r and b_T=-n cross grad_S psi.
    Its energy is integral |grad_S psi|^2 dS = integral psi dI.
    The joined Poisson trial respects the actual separating curves.
    Use field-gradient quadrature for the reported energy and retain
    the distinct source pairing and recomputed Poisson residual.
    """
    coordinates = dict(
        coordinates,
        regular=coordinates["regular"] @ amplitudes,
        logarithmic=coordinates["logarithmic"] @ amplitudes,
    )
    count = amplitudes.shape[1]
    gram, source_work = np.zeros((count, count)), np.zeros((count, count))
    z, w = roots_legendre(rule["radial_order"])
    t = np.sqrt(OUTER - INNER) * (z + 1) / 2
    shells = []
    for radius, weight in zip(OUTER - t**2, np.sqrt(OUTER - INNER) * t * w, strict=True):
        source = shell_current_source(
            geometry,
            coordinates,
            radius,
            (rule["intervals"], rule["m"], rule["longitudes"], rule["order"]),
            degree=rule["degree"],
        )
        form = source.form
        loads = source.source_load(np.eye(count))[..., 0, :]
        solve, _ = poisson_inverse(form, rtol=rule["rtol"])
        potential = solve(loads)
        # Bound peak memory by evaluating one physical gradient at a
        # time. Integrate all pairings, not only diagonal energies.
        physical_work = np.column_stack(
            [form.gradient_work(form.gradient(potential[..., i])).ravel() for i in range(count)]
        )
        values, rhs = potential.reshape(-1, count), loads.reshape(-1, count).copy()
        physical_work[form.fixed] = 0
        rhs[form.fixed] = 0
        field_gram = values.T @ physical_work
        paired = values.T @ rhs
        gram += weight * field_gram
        source_work += weight * paired
        shells.append(
            dict(
                radius=float(radius),
                weight=float(weight),
                net_current=(source.net_source @ np.eye(count)).tolist(),
                poisson_residual_norm=np.linalg.norm(physical_work - rhs, axis=0).tolist(),
                source_norm=np.linalg.norm(rhs, axis=0).tolist(),
                field_work_absolute=float(np.linalg.norm(field_gram - paired)),
                area_relative_error=float(form.weights.sum() / (4 * np.pi * radius**2) - 1),
            )
        )
        print("Observed toroidal energy", len(shells), rule["radial_order"], flush=True)
        del source, form, solve
    return gram, dict(rule=rule, source_work=source_work.tolist(), shells=shells)


def retained_self_energy(observed, *, radial_order):
    """Evaluate the self sectors already present in the observed field.

    chi/U are TOTAL traces, before particular-current subtraction.
    Toroidal and poloidal fields are orthogonal on each full sphere.
    Removing these sectors therefore leaves all physical mixed terms.
    """
    ell = observed["degrees"]
    norm, N = 4 * np.pi / (2 * ell + 1), ell * (ell + 1)
    chi, U = observed["traces"][:, 0]
    lower = chi.T @ ((INNER * norm * N / (2 * ell + 1))[:, None] * chi)
    upper = U.T @ ((OUTER * norm * ell)[:, None] * U)
    currents = dict(source="independent-segments", coefficients=observed["coefficients"][:, 0])
    z, w = roots_legendre(radial_order)
    t = np.sqrt(OUTER - INNER) * (z + 1) / 2
    toroidal = np.zeros_like(lower)
    for radius, weight in zip(OUTER - t**2, np.sqrt(OUTER - INNER) * t * w, strict=True):
        # Radial Ampere gives b_df=-r*j_r/[ell*(ell+1)] directly;
        # no poloidal Green integration is needed for this sector.
        B = -radius * factored_current(currents, [radius])[0] / N[:, None]
        toroidal += B.T @ ((weight * radius**2 * norm * N)[:, None] * B)
    return np.stack((lower, upper, toroidal))


def main():
    """Preserve a small, hash-linked complete-energy observation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--magnetic", type=Path, required=True)
    parser.add_argument("--controls", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Preserve previous evidence; choose a fresh output.")
    started, provenance = perf_counter(), {}
    saved, report = read_arrays(args.trajectory.with_suffix(".npz"), provenance)
    observed, magnetic = read_arrays(args.magnetic.with_suffix(".npz"), provenance)
    if magnetic["trajectory_sha256"] != report["sha256"]:
        raise ValueError("Magnetic and energy observations must use the SAME trajectory.")
    np.testing.assert_array_equal(saved["times"], observed["times"])
    geometry_path = Path(report["geometry"])
    for path in (
        Path(__file__),
        args.controls,
        geometry_path,
        *(
            Path(f.__code__.co_filename)
            for f in (
                sphere_form,
                energy_work,
                poisson_inverse,
                shell_current_source,
                factored_current,
                CurrentBasis.__init__,
                load_tube_geometry,
            )
        ),
    ):
        provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    if provenance[str(geometry_path)] != report["provenance"][str(geometry_path)]:
        raise ValueError("Changed physical geometry.")
    controls = json.loads(args.controls.read_text())
    retained = retained_self_energy(observed, radial_order=magnetic["options"]["energy_order"])
    del observed
    geometry = load_tube_geometry(geometry_path)
    grams, details = [], {}
    for upper, name in enumerate(("lower", "upper")):
        gram, detail = scalar_energy(
            saved, report["options"], geometry, controls[name], upper=bool(upper)
        )
        grams.append(gram)
        details[name] = detail
        print("Observed scalar energy", name, perf_counter() - started, flush=True)
    basis = CurrentBasis(geometry, **report["current_basis"])
    amplitudes = np.concatenate((saved["amplitudes"], saved["amplitude_rates"]), axis=1)
    gram, details["toroidal"] = toroidal_energy(
        geometry, basis.coordinates(), amplitudes, controls["toroidal"]
    )
    grams.append(gram)
    finite = np.asarray(magnetic["finite_band_energy"]["direct"])
    total = finite - retained.sum(axis=0) + np.sum(grams, axis=0)
    nt = len(saved["times"])
    forward, reverse = np.diag(total[:nt, nt:]), np.diag(total[nt:, :nt])
    rate = (forward + reverse) / 2
    power = np.asarray(magnetic["checks"]["independent_boundary_power_by_order"])[-1].sum(axis=0)
    for path, digest in provenance.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise ValueError("Observation input changed: " + path)
    result = dict(
        scope=__doc__,
        trajectory_sha256=report["sha256"],
        magnetic_sha256=magnetic["sha256"],
        times_s=saved["times"].tolist(),
        units=report["units"],
        controls=controls,
        sector_order=["lower self", "upper self", "toroidal"],
        retained_sectors=retained.tolist(),
        completed_sectors=np.asarray(grams).tolist(),
        complete_energy_gram=total.tolist(),
        quadratic_energy=(np.diag(total)[:nt] / 2).tolist(),
        quadratic_energy_rate=rate.tolist(),
        raw_reciprocity_absolute=float(np.linalg.norm(total - total.T)),
        reciprocity_rate_difference=(forward - reverse).tolist(),
        independent_boundary_power=power.tolist(),
        physical_energy_balance=(rate + power).tolist(),
        solver_energy_rate_difference=(rate - saved["energy_rate"]).tolist(),
        details=details,
        provenance=provenance,
        elapsed_seconds=perf_counter() - started,
        full_model_accepted=False,
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Completed energy observation", result["physical_energy_balance"], flush=True)


if __name__ == "__main__":
    main()
