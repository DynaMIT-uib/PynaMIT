"""Upper potential spaces and grazing transmission for the IGRF audit.

Regular harmonics and the physical grazing cusp change the magnetic
representation, not the boundary law. Coupled re-solves retain energy
and load cross terms. The separate CLI solves only steady upper closure
with FAC held fixed; its output is not a re-solved gap trajectory.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis
from kompe.math import backend_context
from numpy.polynomial import chebyshev as cheb
from scipy.integrate import quad_vec
from scripts.tools.check_igrf_boundary_work import surface_curl_coefficients
from scripts.tools.check_igrf_currents import OUTER
from scripts.tools.check_igrf_loaded import drive_amplitude
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_sheet_field import sheet_curve
from scripts.tools.check_igrf_source_solve import (
    boundary_electric,
    potential_field_array,
    regular_upper_potential,
    spherical_arrays,
)


def interior_surface_potential_kernel(points, positions):
    """Regular harmonic extension of the inverse surface Laplacian.

    At r=R, psi=-log(1-n.n')/(4*pi), up to a constant. Return
    (Bx,By,Bz,psi), B=grad(psi), for 0<r<=R. The mean-zero harmonic
    series has coefficients (2*l+1)/(4*pi*l*(l+1))*(r/R)**l.
    Integrating this kernel along a curve gives a continuous potential
    with a tangential-gradient jump and a logarithmic normal field.
    This is a potential field throughout the ball, not a volume current.
    Singular source/observation coincidences require an integral rule.
    """
    points, positions = np.atleast_2d(points), np.atleast_2d(positions)
    r = np.linalg.norm(points, axis=-1)[:, None]
    n, m = points / r, positions / OUTER
    difference = m[None] - n[:, None]
    chord2 = np.sum(difference**2, axis=-1)
    c = 1 - chord2 / 2
    tangent = difference - n[:, None] * np.sum(n[:, None] * difference, axis=-1)[..., None]
    q = r / OUTER
    root = np.sqrt((1 - q) ** 2 + q * chord2)
    log = np.log1p(2 * q / (1 - q + root))
    scalar = -np.log((1 - q * c + root) / 2) + log / q - 1
    radial = (2 / root - 1 - log / q) / r
    tangential = (root + 2) / (OUTER * root * (1 - q * c + root))
    B = radial[..., None] * n[:, None] + tangential[..., None] * tangent
    return np.concatenate((B, scalar[..., None]), axis=-1) / (4 * np.pi)


def grazing_potential_array(geometry, points, *, longitude_degree, probe_longitudes=()):
    """Upper-curve transmission potential per difference of sheet FACs.

    Let t follow the grazing curve, n be outward radial, m=t cross n.
    A line current crossing the boundary fixes [b_t]=lambda*t+beta*m.
    At B0.n=0, the impedance and [E.t]=0 give
        beta=-lambda*(B0.t)/(B0.m).
    The particular Biot--Savart field already supplies HALF of beta:
    the tangent half-sheet contributes -lambda*(B0.t)/(2*B0.m),
    whereas its radial return fixes the full tangent jump lambda.
    The potential must supply the remaining half, not double-count it.
    Since [grad(psi).m]=-source_density, its source is
    lambda*(B0.t)/(2*B0.m). This follows from the local half-plane
    Biot--Savart limit, independently of the measured IGRF residual.

    The two sheet amplitudes enter as sigma_leg0-sigma_leg1, times
    conserved positive flux |F|. The caller applies that difference;
    this function returns only the shared Fourier columns, not duplicate
    copies for each leg. No fit, cutoff, smoothing or extra state.
    B0's direction is the traced sheet tangent; its magnitude cancels.
    """
    points = np.atleast_2d(points)

    def integrand(v):
        phase = np.exp(1j * geometry["orders"] * v)
        c = np.einsum("tlvc,v->tlc", geometry["coefficients"], phase).real
        ct = np.einsum("tlvc,v->tlc", geometry["derivatives"], phase).real
        cv = np.einsum(
            "tlvc,v->tlc", geometry["coefficients"], 1j * geometry["orders"] * phase
        ).real
        x, along = sheet_curve(c, ct, 0.0)
        end = cheb.chebvander(-1, len(c) - 1).ravel()
        normal = x[0] / OUTER
        derivative = end @ cv[:, 0]
        tangent = derivative - normal * (normal @ derivative)
        tangent /= np.linalg.norm(tangent)
        transverse = np.cross(tangent, normal)
        ratio = (along[1] @ tangent) / (along[1] @ transverse)
        profile = np.array(
            [1.0] + [f(k * v) for k in range(1, longitude_degree + 1) for f in (np.cos, np.sin)]
        )
        flux = (geometry["flux"] @ phase).real
        return interior_surface_potential_kernel(points, x[:1])[:, 0, :, None] * (
            flux * ratio * profile / 2
        )

    splits = np.unique(
        np.r_[
            np.arange(len(geometry["orders"])) * 2 * np.pi / len(geometry["orders"]),
            np.asarray(probe_longitudes) % (2 * np.pi),
        ]
    )
    value, error, info = quad_vec(
        integrand,
        0,
        2 * np.pi,
        points=splits,
        epsrel=2e-8,
        epsabs=2e-10,
        norm="max",
        full_output=True,
    )
    if not info.success:
        raise RuntimeError(f"Upper grazing-potential quadrature failed: {info.message}")
    return value, error


def steady_upper_potential(field, points, weights, fixed_magnetic, basis):
    """Solve curl_S[Z(-n cross (B_fixed+grad_S psi))+drive]=0.

    Only the tangential magnetic trace enters this boundary equation.
    Harmonic continuation and the other boundary are deliberately NOT
    solved here. No cutoff, penalty, or fit to test probes is applied.
    """
    r, _, _, gradient = spherical_arrays(points, basis)
    B = gradient / r[:, None, None]
    g, E, drive = boundary_electric(field, points, B)
    _, fixed_E, _ = boundary_electric(field, points, fixed_magnetic[..., None])
    D = np.einsum("pci,pcj,p->ij", g, E, weights, optimize=True)
    rhs = -np.einsum("pci,pc,p->i", g, fixed_E[..., 0] + drive, weights, optimize=True)
    coefficients = np.linalg.solve(D, rhs)
    return coefficients, E @ coefficients + fixed_E[..., 0] + drive


def enrich_upper_system(field, saved, upper, basis, upper_basis):
    """Add regular solid harmonics, retaining energy/work cross terms.

    Their lower sheet current is zero. Including the regular lower ball,
    solenoidality gives H_new,j = integral_upper psi_new B_r,j. No new
    volume quadrature or lower boundary maps are needed. This identity
    includes currents and separating sheets, not just potential fields.
    Old energy entries are retained, with their existing uncertainty.
    """
    x, w = upper["points"], upper["weights"]
    B = np.concatenate(
        (
            potential_field_array(x, basis),
            upper["footprint_potential"][:, :3],
            upper["magnetic"] @ saved["coordinates"],
        ),
        axis=-1,
    )
    extra_B, psi = regular_upper_potential(x, upper_basis, above_degree=basis.max_degree)
    count = extra_B.shape[-1]
    start = 2 * basis.coefficient_count
    keep = np.r_[np.arange(start), np.arange(start, len(saved["H"])) + count]
    new = np.arange(start, start + count)
    n = np.asarray(upper_basis.n)
    n = n[n > basis.max_degree]
    normal = x / np.linalg.norm(x, axis=-1)[:, None]
    cross = psi.T @ (w[:, None] * np.einsum("pc,pck->pk", normal, B))
    # Different SH degrees are exactly energy-orthogonal, including
    # both radial solutions and the lower ball. Do not introduce
    # quadrature coupling between these known orthogonal fields.
    cross[:, :start] = 0
    H = np.zeros((len(keep) + count, len(keep) + count))
    H[np.ix_(keep, keep)] = saved["H"]
    H[np.ix_(new, keep)], H[np.ix_(keep, new)] = cross, cross.T
    H[new, new] = n * OUTER * 4 * np.pi / (2 * n + 1)
    g, E, drive = boundary_electric(field, x, B)
    extra_g, extra_E, _ = boundary_electric(field, x, extra_B)
    D, f = np.zeros_like(H), np.zeros(len(H))
    D[np.ix_(keep, keep)], f[keep] = saved["D"], saved["f"]
    D[np.ix_(new, keep)] = np.einsum("pci,pcj,p->ij", extra_g, E, w, optimize=True)
    D[np.ix_(keep, new)] = np.einsum("pci,pcj,p->ij", g, extra_E, w, optimize=True)
    D[np.ix_(new, new)] = np.einsum("pci,pcj,p->ij", extra_g, extra_E, w, optimize=True)
    f[new] = np.einsum("pci,pc,p->i", extra_g, drive, w, optimize=True)
    original = saved["evolution_coordinates"]
    T = np.zeros((len(H), original.shape[1] + count))
    T[keep, : original.shape[1]] = original
    T[new, original.shape[1] + np.arange(count)] = 1
    # This remains the OLD-degree projection; new harmonics have no
    # coefficients in it. The direct lower load uses exact continuation.
    normal_coefficients = np.zeros((len(saved["normal_coefficients"]), len(H)))
    normal_coefficients[:, keep] = saved["normal_coefficients"]
    return dict(
        H=H,
        D=D,
        f=f,
        evolution_coordinates=T,
        potential_count=saved["potential_count"] + count,
        normal_coefficients=normal_coefficients,
        upper_degree=upper_basis.max_degree,
    )


def upper_faraday_checks(
    field, history, probes, probe_options, *, normal_degree, upper_degree=None
):
    """Strong upper Faraday at probes excluded from the work solve.

    Use spatial differences of the physical load, and independent ODE
    rates of B. This checks the represented fields between Galerkin
    tests, not time differencing or the residual of the solved matrix.
    """
    basis = SHBasis(normal_degree, normal_degree, legendre_method="scipy")
    upper_basis = (
        SHBasis(upper_degree, upper_degree, legendre_method="scipy")
        if upper_degree is not None
        else None
    )
    checks = []
    for item in probe_options["checks"]:
        key = item["probe_key"]
        x = probes[key + "_points"]
        extra = (
            regular_upper_potential(x, upper_basis, above_degree=normal_degree)[0]
            if upper_basis is not None
            else np.empty((len(x), 3, 0))
        )
        B = np.concatenate(
            (
                potential_field_array(x, basis),
                extra,
                probes[key + "_footprint_potential"][:, :3],
                probes[key + "_magnetic"] @ history["coordinates"],
            ),
            axis=-1,
        )
        _, E, drive = boundary_electric(field, x, B)
        electric = np.einsum("pck,tk->pct", E, history["state"]) + (
            drive[..., None] * drive_amplitude(history["times"])
        )
        stencil = electric[1:].reshape(2, 4, 3, -1)
        derivative = (stencil[:, 0] - 8 * stencil[:, 1] + 8 * stencil[:, 2] - stencil[:, 3]) / (
            12 * probe_options["difference_step"]
        )
        jac = probes[key + "_jacobian"][0]
        normal = x[0] / np.linalg.norm(x[0])
        curl = (jac[1] @ derivative[0] - jac[0] @ derivative[1]) / (
            normal @ np.cross(jac[0], jac[1])
        )
        rate = normal @ B[0] @ history["rate"].T
        checks.append(
            dict(
                item,
                normal_rate=rate.tolist(),
                electric_curl=curl.tolist(),
                faraday_defect=(rate + curl).tolist(),
                electric_over_radius=(
                    np.linalg.norm(electric[0], axis=0) / np.linalg.norm(x[0])
                ).tolist(),
            )
        )
    return checks


def main():
    """Compare potential spaces without changing the solved FAC."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--loads", type=Path, required=True)
    parser.add_argument(
        "--probes", type=Path, required=True, help="Broad upper probe JSON and NPZ"
    )
    parser.add_argument("--degrees", type=int, nargs="+", default=[8, 12, 16])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite an earlier experiment.")
    paths = [
        args.history,
        args.loads,
        args.probes,
        args.probes.with_suffix(".npz"),
        *Path("scripts/tools").glob("check_igrf_*.py"),
    ]
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    saved, loads, probes = (
        dict(np.load(p)) for p in (args.history, args.loads, args.probes.with_suffix(".npz"))
    )
    probe_options = json.loads(args.probes.read_text())
    state, Q = saved["state"][0], saved["coordinates"]
    count = int(saved["potential_count"])
    extra = loads["footprint_potential"].shape[-1]
    fixed = (
        loads["magnetic"] @ Q @ state[count:]
        + loads["footprint_potential"][:, :3] @ state[count - extra : count]
    )
    results = []
    field = igrf_snapshot()
    with backend_context("numpy"):
        for degree in args.degrees:
            basis = SHBasis(degree, degree, legendre_method="scipy")
            coefficients, E = steady_upper_potential(
                field, loads["points"], loads["weights"], fixed, basis
            )
            check_basis = SHBasis(degree + 4, degree + 4, legendre_method="scipy")
            curl = surface_curl_coefficients(loads["points"], loads["weights"], E, check_basis)
            n = np.asarray(check_basis.n)
            checks = []
            for item in probe_options["checks"]:
                key = item["probe_key"]
                x = probes[key + "_points"]
                r, normal, _, gradient = spherical_arrays(x, basis)
                B = (
                    probes[key + "_magnetic"] @ Q @ state[count:]
                    + probes[key + "_footprint_potential"][:, :3] @ state[count - extra : count]
                    + (gradient @ coefficients) / r[:, None]
                )
                _, electric, drive = boundary_electric(field, x, B[..., None])
                stencil = (electric[..., 0] + drive)[1:].reshape(2, 4, 3)
                derivative = (
                    stencil[:, 0] - 8 * stencil[:, 1] + 8 * stencil[:, 2] - stencil[:, 3]
                ) / (12 * probe_options["difference_step"])
                jac = probes[key + "_jacobian"][0]
                value = (jac[1] @ derivative[0] - jac[0] @ derivative[1]) / (
                    normal[0] @ np.cross(jac[0], jac[1])
                )
                checks.append(dict(item, steady_normal_faraday=float(value)))
            results.append(
                dict(
                    degree=degree,
                    coefficients=coefficients.tolist(),
                    checks=checks,
                    curl_rms_by_degree=[
                        float(np.sqrt(np.sum(curl[n == k] ** 2 / (2 * k + 1))))
                        for k in range(1, n.max() + 1)
                    ],
                )
            )
    args.output.write_text(
        json.dumps(
            dict(
                full_model_accepted=False,
                results=results,
                scope="Conditional steady upper closure, holding FAC/lower lifting fixed; not coupled evolution.",
                provenance=provenance,
            ),
            indent=2,
        )
        + "\n"
    )
    print(
        json.dumps(
            [
                dict(
                    degree=r["degree"],
                    maximum=max(abs(c["steady_normal_faraday"]) for c in r["checks"]),
                )
                for r in results
            ]
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
