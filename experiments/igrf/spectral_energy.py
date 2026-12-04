"""Harmonic magnetic fields and energy forms for the experimental gap.

Retain lower-ball, upper-boundary and current/potential cross terms.
Harmonic cutoffs approximate these forms; no physical terms are removed.
The direct-source assembly is separate from these spectral controls.

For b=grad(psi), chi=psi_gap(a)-psi_ball(a) and U=psi_gap(R).
Normal continuity at a fixes the irregular solid harmonic. Green's
identity gives potential pairings, including cross terms with any
solenoidal particular current field. Only current--current energy
needs a volume integral. These functions neither approximate a load
nor make an unresolved energy matrix positive.
"""

import hashlib
from pathlib import Path

import numpy as np
from kompe import SHBasis
from kompe.math import LinearMap, get_array_module
from scipy.interpolate import CubicHermiteSpline
from scipy.special import roots_legendre
from scripts.tools.check_igrf_current_reconstruction import (
    continuity_radial_coefficients,
    magnetic_field_coefficients,
    poloidal_field_coefficients,
    poloidal_green_array,
)
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_spectral_energy import source_pairings, source_synthesis

from .surface_scalar import fourier


def contracted_current_sources(report, amplitudes, degree):
    """Load disjoint current bands, contracting states before joining.

    Harmonic order is cosine then sine, not a concatenation of bands.
    All bands describe the same current coordinates and use the same
    Chebyshev radial coordinate, but may resolve it at different orders.
    Apply each band's continuity refinement at its own source nodes,
    then zero-pad for their common evaluation. Padding does not add or
    resample any source data. Hashes and coverage are checked here.
    """
    basis = SHBasis(degree, degree, legendre_method="scipy")
    ell = np.asarray(basis.n)
    paths = [Path(report["options"]["sources"])] + [
        Path(p).with_suffix(".sources.npz") for p in report.get("energy_bands", [])
    ]
    coefficients, coordinates, closed_log_coordinates = None, None, None
    covered = np.zeros(len(ell), dtype=bool)
    interpolation = report.get("radial_current_interpolation")
    if interpolation not in (None, "continuity-hermite"):
        raise ValueError(f"Unknown radial current interpolation: {interpolation}")
    for path in paths:
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != report["provenance"][str(path)]:
            raise ValueError(f"Current band differs from the saved trajectory: {path}")
        with np.load(path) as data:
            lo = int(data["min_degree"]) if "min_degree" in data else 1
            hi = int(data["degree"])
            selected = (ell >= lo) & (ell <= hi)
            if not np.any(selected):
                continue
            if np.any(covered[selected]):
                raise ValueError("Current integration bands overlap.")
            if coordinates is None:
                coordinates = data["coordinates"]
                closed_log_coordinates = data.get("closed_log_coordinates")
            else:
                np.testing.assert_array_equal(data["coordinates"], coordinates)
                if not np.array_equal(data.get("closed_log_coordinates"), closed_log_coordinates):
                    raise ValueError("Current bands use different logarithmic FAC coordinates.")
            values = data["coefficients"] @ amplitudes[-coordinates.shape[1] :]
            source_basis = SHBasis(hi, hi, min_degree=lo)
            values = values[:, :, np.asarray(source_basis.n) <= degree]
            if interpolation == "continuity-hermite":
                values = continuity_radial_coefficients(values, ell[selected])
            if coefficients is None:
                coefficients = np.zeros((*values.shape[:2], len(ell), values.shape[-1]))
            elif len(values) > len(coefficients):
                coefficients = np.pad(
                    coefficients, ((0, len(values) - len(coefficients)), (0, 0), (0, 0), (0, 0))
                )
            coefficients[: len(values), :, selected] = values
            covered[selected] = True
    if not np.all(covered):
        raise ValueError("Current integration bands leave missing harmonics.")
    return dict(
        basis=basis,
        source="independent-segments",
        current_field="free",
        coefficients=coefficients,
        current_coordinates=coordinates,
        **(
            {"closed_log_coordinates": closed_log_coordinates}
            if closed_log_coordinates is not None
            else {}
        ),
    )


def poloidal_current_boundary_kernels(degrees, radius):
    """Map j_DF(r) dr to outward Br on the inner and upper spheres.

    Current multiplies n × grad_Omega(Y); radii are in reference radii.
    This is the particular current field, with zero lower scalar jump
    and zero upper scalar trace, NOT zero normal field. Its upper image
    cancels the natural tangential potential there. The returned axes
    are (inner/upper, *radius.shape, harmonic).

    The two boundary Green kernels are smooth in source radius. They
    can be integrated directly on current tubes: j_DF dr is the oriented
    tube flux times (n × grad_Omega Y)·dx / (r² l(l+1) ||Y||²).
    No inverse radial tangent or turning-line interpolation is needed.
    """
    ell = np.asarray(degrees)
    r = np.asarray(radius)[..., None]
    outer = (r / OUTER) ** (ell + 2)
    inner = (ell + 1) * (INNER / r) ** (ell - 1) + ell * (INNER / OUTER) ** (ell - 1) * outer
    return np.stack((-ell * inner / (2 * ell + 1), -ell * outer))


def potential_modes(degrees, radius, lower_jump, upper_trace):
    """Return (Br,Bcf,Bdf) for independent chi and U harmonic arrays.

    Arrays retain (harmonic, state) axes. Bcf multiplies grad_Omega Y;
    Bdf multiplies n cross grad_Omega Y. The regular lower ball has
    the same Br(a). There is no current in either potential region.
    """
    ell = np.asarray(degrees)[:, None]
    at_upper = ell / (2 * ell + 1) * (INNER / OUTER) ** (ell + 1) * lower_jump
    regular = (radius / OUTER) ** ell * (upper_trace - at_upper)
    irregular = ell / (2 * ell + 1) * (INNER / radius) ** (ell + 1) * lower_jump
    return np.stack(
        (
            (ell * regular - (ell + 1) * irregular) / radius,
            (regular + irregular) / radius,
            np.zeros_like(regular),
        )
    )


def potential_traces_from_normal(degrees, normal):
    """Potential jump chi and upper scalar U from the two normal fields.

    ``normal`` has axes (inner/outer, harmonic, field), with outward
    radial components on BOTH spheres. Degrees are strictly positive;
    magnetic monopoles are not part of this model. The potential field
    is harmonic in the gap and regular in the lower ball. Neither
    boundary normal field is prescribed or set to zero by this map.

    Subtracting this potential from a solenoidal current field gives
    a zero-normal current field, energy-orthogonal to every potential
    field in the gap plus ball. This is a coordinate change, not the
    omission of the original potential/current energy cross terms.
    """
    ell = np.asarray(degrees)[:, None]
    A, B = (INNER / OUTER) ** (ell - 1), (INNER / OUTER) ** (ell + 2)
    regular = (normal[1] - B * normal[0]) / (1 - A * B)
    irregular = (normal[0] - A * normal[1]) / (1 - A * B)
    chi = -INNER * (2 * ell + 1) / (ell * (ell + 1)) * irregular
    U = OUTER * (regular / ell - B * irregular / (ell + 1))
    return chi, U


def poloidal_flux_spline(degrees, radii, field):
    """Separate zero-normal poloidal flux from a boundary potential.

    Return (flux spline, chi, U) for field[r, (Br,Bcf), mode, trial].
    Subtract the harmonic potential matching both normal fields. Then
    div(B)=0 gives flux = r² Br/N and flux' = r Bcf, N=l(l+1). Thus
    both components of the remaining field, its energy and its curl can
    be evaluated from the same interpolant. The current is not smoothed
    or fitted when computing the input field samples. The returned chi
    and U reproduce the normals of the supplied field only. If the input
    contains only the current-generated field, independently specified
    boundary potentials still contribute to the total magnetic flux.
    """
    ell, r = np.asarray(degrees), np.asarray(radii)
    if r[0] != INNER or r[-1] != OUTER or np.any(np.diff(r) <= 0):
        raise ValueError("Poloidal field radii must increase from the inner to the upper sphere.")
    N = ell * (ell + 1)
    br, bcf = np.moveaxis(field, 1, 0)
    chi, upper = potential_traces_from_normal(ell, br[[0, -1]])
    potential = np.stack([potential_modes(ell, ri, chi, upper)[:2] for ri in r])
    flux = (r**2)[:, None, None] / N[:, None] * (br - potential[:, 0])
    slope = r[:, None, None] * (bcf - potential[:, 1])
    return CubicHermiteSpline(r, flux, slope, axis=0, extrapolate=False), chi, upper


def sampled_poloidal_energy(degrees, radii, field, *, quadrature_order=6):
    """Gap-plus-ball energy Gram from solenoidal poloidal samples.

    The harmonic field of the two normals is orthogonal to the remaining
    field. Green's identity gives its exact energy, including the lower
    ball. Integrate only the zero-normal flux in the gap. The result is
    the integral of B_i · B_j, including mutuals, without 1/(2 mu0).
    """
    ell, r = np.asarray(degrees), np.asarray(radii)
    norm, N = 4 * np.pi / (2 * ell + 1), ell * (ell + 1)
    spline, chi, upper = poloidal_flux_spline(ell, r, field)
    energy = upper.T @ ((OUTER**2 * norm)[:, None] * field[-1, 0])
    energy -= chi.T @ ((INNER**2 * norm)[:, None] * field[0, 0])

    # After angular integration the remaining energy is
    # ||Y||² N ∫ [ (flux')² + N (flux/r)² ] dr, including all mutuals.
    z, w = roots_legendre(quadrature_order)
    dr = np.diff(r)
    for t, weight in zip((z + 1) / 2, w / 2, strict=True):
        ri = r[:-1] + t * dr
        measure = weight * dr[:, None, None] * (norm * N)[:, None]
        radial = spline(ri) / ri[:, None, None]
        tangent = spline(ri, nu=1)
        for values, metric in ((radial, measure * N[:, None]), (tangent, measure)):
            flat = values.reshape(-1, values.shape[-1])
            energy += flat.T @ (metric.reshape(-1, 1) * flat)
    return energy


def magnetic_gram_with_boundary_potentials(gram, degrees, radial_traces):
    """Add both independent solid-harmonic fields to magnetic energy.

    Keep the original fields first, then coefficients of chi below and
    minus U above: a positive coefficient adds n x grad(Y) / r to the
    sheet or load current on its own sphere. Green's identity pairs each
    of those test coefficients with -r² integral(Y Br) of the other
    field. Br is outward radial on both spheres. The regular lower
    ball is included; no conductivity or fixed normal rate enters.
    """
    ell = np.asarray(degrees)
    nh = len(ell)
    nt = len(gram)
    area_norm = 4 * np.pi / (2 * ell + 1)
    mass = np.zeros((nt + 2 * nh, nt + 2 * nh))
    mass[:nt, :nt] = gram
    one = np.ones((nh, 1))
    zero = np.zeros_like(one)
    for side, radius in enumerate((INNER, OUTER)):
        rows = nt + side * nh + np.arange(nh)
        weight = -(radius**2) * area_norm
        mixed = weight[:, None] * radial_traces[side]
        mass[rows, :nt] = mixed
        mass[:nt, rows] = mixed.T
        for j, (chi, upper) in enumerate(((one, zero), (zero, -one))):
            columns = nt + j * nh + np.arange(nh)
            mass[rows, columns] = weight * potential_modes(ell, radius, chi, upper)[0, :, 0]
    return mass


def radial_energy_factors(degrees, radial_order, *, green_order, energy_order):
    """Yield (degree, weighted magnetic-field samples) for each degree.

    Each factor acts on (chi, U_total, jr Chebyshev coefficients,
    sqrt(R-r)*jdf Chebyshev coefficients). Radial polynomials use
    z=2*sqrt((R-r)/(R-a))-1, exactly as the continuous-current observer.
    chi is the TOTAL lower potential jump and U_total the TOTAL upper
    scalar, including current-tied traces. The free current field's
    upper scalar is subtracted before adding the solid harmonics.

    Harmonic orthogonality makes the energy block diagonal in (l,m).
    Degrees share radial physics; longitude orders do not need separate
    stored blocks. Include the lower ball and every retained cross term.
    Integral |b|^2 dV has no half, mu0 or dimensional scales here.

    Add source and potential fields before squaring when trial fields
    nearly cancel. These finite-band samples are not a bound on the
    omitted energy. CF current remains a continuity check.
    """
    degrees = np.asarray(degrees)
    if np.any(degrees < 1) or np.any(np.diff(degrees) <= 0):
        raise ValueError("Energy blocks need distinct increasing positive degrees.")
    if min(radial_order, green_order, energy_order) < 1:
        raise ValueError("Magnetic integration orders must be positive.")
    # The zonal basis supplies one representative of each radial
    # problem. Identity columns refer only to radial source profiles,
    # never to the full FAC/potential state or every harmonic order.
    basis = SHBasis(int(degrees[-1]), 0, legendre_method="scipy")
    ell = np.asarray(basis.n)
    size = 2 + 2 * radial_order
    sources = np.zeros((radial_order, 3, len(ell), size))
    identity = np.eye(radial_order)
    sources[:, 0, :, 2 : 2 + radial_order] = identity[:, None, :]
    sources[:, 2, :, 2 + radial_order :] = identity[:, None, :]
    currents = dict(
        basis=basis, source="independent-segments", current_field="free", coefficients=sources
    )
    boundary = magnetic_field_coefficients(currents, [INNER, OUTER], quadrature_order=green_order)
    chi, upper = np.zeros((2, len(ell), size))
    chi[:, 0], upper[:, 1] = 1, 1
    upper -= OUTER * boundary[1, 1]
    ball = boundary[0, 0] + potential_modes(ell, INNER, chi, upper)[0]
    norm, N = 4 * np.pi / (2 * ell + 1), ell * (ell + 1)
    ball *= np.sqrt(INNER**3 * norm / ell)[:, None]
    z, w = roots_legendre(energy_order)
    t = np.sqrt(OUTER - INNER) * (z + 1) / 2
    radii, weights = OUTER - t**2, np.sqrt(OUTER - INNER) * t * w
    field = magnetic_field_coefficients(currents, radii, quadrature_order=green_order)
    angular = np.sqrt(norm * np.stack((np.ones_like(N), N, N)))
    for radius, weight, current in zip(radii, weights, field, strict=True):
        current += potential_modes(ell, radius, chi, upper)
        current *= (np.sqrt(weight) * radius * angular)[..., None]
    for degree in degrees:
        j = degree - 1
        yield degree, np.vstack((ball[j], field[:, :, j].reshape(-1, size)))


def radial_energy_blocks(degrees, radial_order, *, green_order, energy_order):
    """Form each degree's magnetic Gram from the weighted fields."""
    factors = radial_energy_factors(
        degrees, radial_order, green_order=green_order, energy_order=energy_order
    )
    return np.stack([factor.T @ factor for _, factor in factors])


def poloidal_source_energy_blocks(degrees, radial_order, *, quadrature_order):
    """Yield radial current and potential pairings in the gap plus ball.

    For N=l(l+1), the flux f=r² Br/N satisfies f''-N f/r²=r j_DF. The
    current-generated field at zero lower jump and upper scalar has
    f'(a)=(l+1)f(a)/a and f'(R)=0. Integration by parts cancels the
    regular lower ball against the lower endpoint: its total energy
    pairing is -N ||Y||² integral f_test r j_DF dr. This includes
    the upper harmonic image; no normal magnetic field is clamped.

    Source coordinates are the Chebyshev coefficients of t*j_DF,
    t=sqrt(R-r), z=2t/sqrt(R-a)-1. The two potential columns are the
    physical lower jump chi and upper scalar U (not minus U). The
    blocks have no 1/(2 mu0). Use them to check field-based energy
    without differentiating or squaring the sampled magnetic field.
    """
    a, R = INNER, OUTER
    z, w = roots_legendre(quadrature_order)
    T = np.sqrt(R - a)
    t = T * (1 + z) / 2
    u = t[:, None] * (1 + z) / 2
    r, s = R - t**2, R - u**2
    poly = np.polynomial.chebyshev.chebvander
    test = poly(z, radial_order - 1)
    source = poly(2 * u / T - 1, radial_order - 1)
    # On this triangle r <= s. The weights include the r or s factor
    # in r*j_DF dr = 2*r*(t*j_DF) dt, with increasing limits in t.
    weighted_test = (T * w * r)[:, None] * test
    inner = t[:, None] * w * s
    for ell in degrees:
        N, norm = ell * (ell + 1), 4 * np.pi / (2 * ell + 1)
        # -G consists of r*(r/s)^ell and the separable upper image.
        kernel = inner * r[:, None] * (r[:, None] / s) ** ell
        triangle = weighted_test.T @ np.einsum("qu,quk->qk", kernel, source)
        image = weighted_test.T @ (r / R) ** (ell + 1)
        self_work = triangle + triangle.T + R * ell / (ell + 1) * np.outer(image, image)
        self_work *= N * norm / (2 * ell + 1)
        # -||Y||² integral r³ Br_potential j_DF dr for chi=1 or U=1.
        regular = (r / R) ** ell
        lower = ell * (a / R) ** (ell + 1) * regular + (ell + 1) * (a / r) ** (ell + 1)
        lower *= -ell / (2 * ell + 1)
        mixed = -norm * weighted_test.T @ (r[:, None] * np.column_stack((lower, ell * regular)))
        yield ell, self_work, mixed


def harmonic_energy_operator(degrees, blocks):
    """Apply radial blocks without expanding a dense full-state Gram.

    ``degrees`` follows the actual cosine/sine harmonic ordering.
    ``blocks`` follows sorted unique degrees. The shaped LinearMap acts
    on (radial source/potential coordinate, harmonic), with trailing
    field/batch axes. Radial preparation is a SciPy CPU operation; this
    pure array action supports NumPy and JAX, including JIT. No solver
    or truncation is hidden. The adjoint uses the raw transposed blocks.
    """
    degrees, blocks = np.asarray(degrees), np.asarray(blocks)
    unique = np.unique(degrees)
    if blocks.ndim != 3 or blocks.shape[0] != len(unique) or blocks.shape[1] != blocks.shape[2]:
        raise ValueError("Supply one square radial block for each distinct harmonic degree.")
    shape = (blocks.shape[1], len(degrees))
    groups = [np.flatnonzero(degrees == ell) for ell in unique]
    original_order = np.argsort(np.concatenate(groups))

    def action(values, *, transpose=False):
        xp = get_array_module(values, blocks)
        values = xp.asarray(values).reshape(*shape, -1)
        matrices = xp.asarray(blocks)
        result = []
        for i, indices in enumerate(groups):
            block = matrices[i]
            selected = values[:, indices].reshape(shape[0], -1)
            result.append(
                ((block.T if transpose else block) @ selected).reshape(shape[0], len(indices), -1)
            )
        return xp.concatenate(result, axis=1)[:, original_order].reshape(np.prod(shape), -1)

    size = int(np.prod(shape))
    return LinearMap(
        (size, size),
        blocks.dtype,
        lambda x: action(x)[:, 0],
        lambda x: action(x, transpose=True)[:, 0],
        action,
        lambda x: action(x, transpose=True),
        backend_operands=(blocks,),
        input_shape=shape,
        output_shape=shape,
    )


def magnetic_coordinate_operator(currents, lower_tied, lower_free, upper_tied, upper_free):
    """Map independent currents and potentials to magnetic modes.

    The input is (FAC/sheet amplitudes, lower free scalar, upper free
    scalar). All supplied maps use one common harmonic convention.
    ``currents`` returns (radial order, jr/t*jcf/t*jdf, harmonic).
    The four scalar maps return harmonic coefficients; tied scalars
    depend on currents, while free scalars remain independent states.

    chi_total = psi_DF_lower(alpha) + chi_free_lower
    U_total   = psi_DF_upper(alpha) - chi_free_upper

    The upper minus sign follows g=-n cross b and the positive rotated
    gradient of its free scalar in the boundary work operator. Return
    the TOTAL traces: the particular current field's upper trace is
    subtracted later by the radial Green energy blocks, not here.
    CF current moments check continuity; only jr and t*jdf enter the
    magnetic energy coordinates. No scalar is statically eliminated.

    The adjoint returns all tied-potential/current cross work. Shapes
    follow the supplied operators, without a dense full-state matrix.
    Backend support is inherited from those operators; CPU source
    integration is not made JIT-compatible by this composition.
    """
    if len(currents.output_shape) != 3 or currents.output_shape[1] != 3:
        raise ValueError("Current coordinates must have (radial, r/cf/df, harmonic) axes.")
    nr, _, nh = currents.output_shape
    nc, nl, nu = currents.shape[1], lower_free.shape[1], upper_free.shape[1]
    maps = (currents, lower_tied, lower_free, upper_tied, upper_free)
    if (
        any(op.output_shape != (nh,) for op in maps[1:])
        or any(op.input_shape != (nc,) for op in (currents, lower_tied, upper_tied))
        or lower_free.input_shape != (nl,)
        or upper_free.input_shape != (nu,)
    ):
        raise ValueError("Use matching current coordinates and scalar harmonic arrays.")
    count, shape = nc + nl + nu, (2 + 2 * nr, nh)
    operands = tuple(value for op in maps for value in op.backend_operands)

    def action(values):
        xp = get_array_module(values, *operands)
        values = xp.asarray(values).reshape(count, -1)
        alpha, lower, upper = values[:nc], values[nc : nc + nl], values[nc + nl :]
        chi = lower_tied(alpha) + lower_free(lower)
        U = upper_tied(alpha) - upper_free(upper)
        source = currents(alpha)
        return xp.concatenate((chi[None], U[None], source[:, 0], source[:, 2])).reshape(
            np.prod(shape), -1
        )

    def adjoint(work):
        xp = get_array_module(work, *operands)
        work = xp.asarray(work).reshape(*shape, -1)
        jr, jdf = work[2 : 2 + nr], work[2 + nr :]
        source = xp.stack((jr, xp.zeros_like(jr), jdf), axis=1)
        alpha = (
            currents.adjoint()(source)
            + lower_tied.adjoint()(work[0])
            + upper_tied.adjoint()(work[1])
        )
        return xp.concatenate(
            (alpha, lower_free.adjoint()(work[0]), -upper_free.adjoint()(work[1]))
        )

    return LinearMap(
        (int(np.prod(shape)), count),
        np.result_type(*(op.dtype for op in maps)),
        lambda x: action(x)[:, 0],
        lambda x: adjoint(x)[:, 0],
        action,
        adjoint,
        backend_operands=operands,
        input_shape=(count,),
        output_shape=shape,
    )


def magnetic_energy_operator(
    degrees, blocks, coordinates, lower_self, upper_self, *, full_toroidal=None
):
    """Combine full scalar self forms and retained current coupling.

    ``coordinates`` maps the full independent state to the coordinates
    of ``radial_energy_blocks``: TOTAL lower jump, TOTAL upper scalar,
    then radial and tangential-DF current coefficients. ``lower_self``
    and ``upper_self`` already map that same full state to its work,
    using the complete traces, including their current-tied parts.
    They can be trace/physical-integral/adjoint compositions; neither
    their matrices nor the full-state Gram need be materialized.

    Replace only the two self forms already present in the radial
    blocks. Reflection, both-boundary and ALL retained current cross
    terms stay there, including the free current field's upper-trace
    subtraction. In particular the upper self form uses U_total, not
    U_total minus the particular-current scalar: the latter subtraction
    is already in the radial block. Applying it twice would change the
    magnetic field and energy. Currents and free potentials remain
    independent state coordinates; no steady elimination is imposed.

    H = H_lower_full + H_upper_full + Q* (R-D_lower-D_upper) Q.

    Optionally replace the complete toroidal sector as well. Supply
    ``full_toroidal`` in the SAME full-state coordinates, integrated
    through the gap with every volume/sheet mixed term. Only the jr/jr
    block produces toroidal magnetic energy. Toroidal and poloidal
    fields are orthogonal on each sphere, so this replacement leaves
    every poloidal/current/potential pairing intact. A single-shell
    form or sheet-only energy is not a full-gap replacement.

    This does not complete unretained poloidal current fields. Current,
    reflection and cross-term convergence must still be checked.
    Raw quadrature adjoints are preserved,
    without symmetrization, regularization or a hidden cutoff choice.
    Preparation is on the CPU; applications inherit the supplied maps'
    backend support. Units are integral |b|^2, without 1/(2*mu0).
    """
    ell = np.unique(degrees)
    norm = 4 * np.pi / (2 * ell + 1)
    coupling = np.array(blocks, copy=True)
    coupling[:, 0, 0] -= INNER * norm * ell * (ell + 1) / (2 * ell + 1)
    coupling[:, 1, 1] -= OUTER * norm * ell
    if full_toroidal is not None:
        radial_order = (coupling.shape[1] - 2) // 2
        jr = slice(2, 2 + radial_order)
        coupling[:, jr, jr] = 0
    retained = harmonic_energy_operator(degrees, coupling)
    if coordinates.output_shape != retained.input_shape:
        raise ValueError("Magnetic coordinates must use the radial energy block's shaped axes.")
    result = lower_self + upper_self + coordinates.adjoint() @ retained @ coordinates
    return result if full_toroidal is None else result + full_toroidal


def scalar_harmonic_operator(form, basis, *, radius, method):
    """Map independent joined scalar values to SH moments and back.

    Reuse the form's physical rings, surface measure and separable
    spline/Fourier evaluations. Remove only its declared pole/gauge
    coordinates; do not fit a new scalar or drop unresolved directions.
    Return the LinearMap and the independent flat coefficient indices.
    The adjoint includes exactly the same area and Schmidt factors.

    This CPU source integration is used by magnetic continuation and
    energy pairings. A finite observer can still have a null space:
    the returned map is not an invertible complete energy by itself.
    Resolve both trial and observer longitude orders at minimum;
    distorted physical charts still require a quadrature control.
    """
    if form.weights.shape[1] <= 2 * max((form.width - 1) // 2, int(np.max(basis.m))):
        raise ValueError("Resolve the scalar and observer longitude modes in the projection rule.")
    ell = np.asarray(basis.n)
    norm = 4 * np.pi / (2 * ell + 1)
    points = (radius * form.normal).reshape(-1, 3)
    weights = form.weights.reshape(-1)
    total = int(np.prod(form.shape))
    free = np.setdiff1d(np.arange(total), form.fixed)
    count = len(free)

    def action(amplitudes):
        amplitudes = np.asarray(amplitudes).reshape(count, -1)
        full = np.zeros((total, amplitudes.shape[-1]), dtype=amplitudes.dtype)
        full[free] = amplitudes
        values = form.values(full.reshape(*form.shape, -1)).reshape(len(points), -1)
        return source_pairings(points, basis, weights[:, None] * values, method=method) / (
            radius**2 * norm[:, None]
        )

    def adjoint(work):
        values = source_synthesis(
            points,
            basis,
            np.asarray(work).reshape(len(ell), -1) / (radius**2 * norm[:, None]),
            method=method,
        )
        measure = (weights[:, None] * values).reshape(*form.weights.shape, -1)
        return form.flux_work(measure).reshape(total, -1)[free]

    return (
        LinearMap(
            (len(ell), count),
            np.dtype(float),
            lambda x: action(x)[:, 0],
            lambda x: adjoint(x)[:, 0],
            action,
            adjoint,
            input_shape=(count,),
            output_shape=(len(ell),),
        ),
        free,
    )


def scalar_trace_operator(form, table, *, coordinate, radius):
    """Evaluate the same joined scalar and its unit-sphere surface curl.

    Return a LinearMap and independent coefficient indices, just as
    ``scalar_harmonic_operator``. Output axes are (point, 4), containing
    (f, L_x f, L_y f, L_z f), where L=n cross grad_Omega. Points may be
    unstructured, but their labels and physical chart tangents must
    refer to the supplied scalar form. No new projection is made.

    This explicit SciPy CPU map prepares sparse meridional values and
    reuses longitude modes. Its exact unweighted adjoint is suitable
    for composing a surface energy: the integration operator supplies
    the area measure, not this evaluation map. Only the form's existing
    pole/gauge coordinates are removed; there is no spectral cutoff.
    Open quadrature avoids the undefined chart tangents at the poles.
    """
    points = len(table["points"])
    patch = np.full(points, -1, dtype=int)
    q, dq = np.empty(points), np.empty(points)
    for i, (region, leg) in enumerate(form.charts):
        take = (table["region"] == (region == "cap")) & (table["leg"] == leg)
        patch[take] = i
        q[take], dq[take] = coordinate(table["labels"][take, 0], region)
    if np.any(patch < 0):
        raise ValueError("Scalar observation points must belong to the form's charts.")

    B, Bq = (form.meridional_values(patch, q, derivative) for derivative in (0, 1))
    longitude, inverse = np.unique(table["labels"][:, 1], return_inverse=True)
    V, Vv = fourier(longitude, (form.width - 1) // 2)

    ja, jv = np.moveaxis(table["surface_jacobian"], 1, 0)
    area = np.cross(ja, jv)
    area_squared = np.sum(area**2, axis=1)
    if np.any(area_squared == 0):
        raise ValueError("Evaluate scalar traces away from collapsed chart tangents.")
    dual = np.stack((np.cross(jv, area) * dq[:, None], np.cross(area, ja)), axis=1)
    dual /= area_squared[:, None, None]
    normal = table["points"] / radius
    curl_q, curl_v = np.moveaxis(radius * np.cross(normal[:, None], dual), 1, 0)
    total = form.nodes * form.width
    free = np.setdiff1d(np.arange(total), form.fixed)
    count = len(free)

    def action(amplitudes):
        amplitudes = np.asarray(amplitudes).reshape(count, -1)
        fields = amplitudes.shape[1]
        full = np.zeros((total, fields), dtype=amplitudes.dtype)
        full[free] = amplitudes
        C = full.reshape(form.nodes, -1)
        result = np.empty((points, 4, fields), dtype=np.result_type(amplitudes, float))
        for start in range(0, points, 2048):
            part = slice(start, min(start + 2048, points))
            modes = (B[part] @ C).reshape(-1, form.width, fields)
            slopes = (Bq[part] @ C).reshape(-1, form.width, fields)
            v, vv = V[inverse[part]], Vv[inverse[part]]
            result[part, 0] = np.einsum("pmf,pm->pf", modes, v)
            dq_values = np.einsum("pmf,pm->pf", slopes, v)
            dv_values = np.einsum("pmf,pm->pf", modes, vv)
            result[part, 1:] = curl_q[part, :, None] * dq_values[:, None]
            result[part, 1:] += curl_v[part, :, None] * dv_values[:, None]
        return result.reshape(points * 4, fields)

    def adjoint(work):
        work = np.asarray(work).reshape(points, 4, -1)
        fields = work.shape[-1]
        result = np.zeros((form.nodes, form.width * fields), dtype=np.result_type(work, float))
        for start in range(0, points, 2048):
            part = slice(start, min(start + 2048, points))
            v, vv = V[inverse[part]], Vv[inverse[part]]
            wq = np.einsum("pc,pcf->pf", curl_q[part], work[part, 1:])
            wv = np.einsum("pc,pcf->pf", curl_v[part], work[part, 1:])
            values = v[..., None] * work[part, 0, None] + vv[..., None] * wv[:, None]
            slopes = v[..., None] * wq[:, None]
            result += B[part].T @ values.reshape(-1, form.width * fields)
            result += Bq[part].T @ slopes.reshape(-1, form.width * fields)
        return result.reshape(total, fields)[free]

    return (
        LinearMap(
            (points * 4, count),
            np.dtype(float),
            lambda x: action(x)[:, 0],
            lambda x: adjoint(x)[:, 0],
            action,
            adjoint,
            input_shape=(count,),
            output_shape=(points, 4),
        ),
        free,
    )


def source_scalar_operator(boundary):
    """FAC/sheet amplitudes to their tied DF scalar and exact adjoint.

    The supplied boundary owns a factored surface Poisson inverse.
    Retain its source means, line currents and physical coordinate
    embedding. Its DF scalar enters chi_total=psi_DF+chi_free below
    and U_total=psi_DF-chi_free above. Neither free scalar is solved
    for or eliminated here; this is only the linear magnetic source
    reconstruction, valid for amplitudes AND their time derivatives.

    Return independent scalar coefficients and their flat indices,
    matching the scalar trace/harmonic operators. This is a SciPy CPU
    boundary. Do not use a Hall/load factor as a Poisson inverse.
    """
    form = boundary.form
    if form.pivots is not None:
        raise ValueError("Source scalars require the symmetric surface Poisson factor.")
    total = form.nodes * form.width
    free = np.setdiff1d(np.arange(total), form.fixed)

    def action(amplitudes):
        rhs, _ = boundary.source_rhs(np.asarray(amplitudes).reshape(boundary.count, -1))
        df = form.solve(np.split(rhs, 2, axis=-1)[1])
        return df.reshape(total, -1)[free]

    def adjoint(work):
        work = np.asarray(work).reshape(len(free), -1)
        full = np.zeros((total, work.shape[-1]), dtype=work.dtype)
        full[free] = work
        potentials = form.solve(full.reshape(*form.shape, -1))
        return boundary.source_adjoint(
            np.concatenate((np.zeros_like(potentials), potentials), axis=-1)
        )

    return (
        LinearMap(
            (len(free), boundary.count),
            np.dtype(float),
            lambda x: action(x)[:, 0],
            lambda x: adjoint(x)[:, 0],
            action,
            adjoint,
        ),
        free,
    )


def potential_surface_gram(chord, measure, difference):
    """Complete scalar self energies from physical surface differences.

    On the unit sphere, parameterize y about x by chord d=|x-y| and
    tangent azimuth beta. The positive pair rule ``measure`` integrates
    dOmega_x * dd * dbeta, NOT dOmega_x * dOmega_y (the latter has an
    extra d). ``difference`` contains f(x)-f(y), with (pair, field)
    axes. Open quadrature has d>0, so no diagonal value is invented.

    Return two mixed Grams, for a lower potential jump and an upper
    regular-ball trace. Their exact symbols are a*l*(l+1)/(2*l+1)
    and R*l. The apparent coincident singularity is just the finite
    divided difference (f(x)-f(y))/d. Constants have exactly zero
    energy; no harmonic cutoff, diagonal shift or spectral floor is
    introduced. Each form is positive for positive quadrature weights.

    These are the complete SELF forms only. Reflection, current and
    upper/lower cross terms are still required in the gap energy.
    Values use audit radii and integral |b|^2, without 1/(2*mu0).
    Quadrature and field evaluation are the caller's responsibility.
    """
    xp = get_array_module(chord, measure, difference)
    chord, measure, difference = map(xp.asarray, (chord, measure, difference))
    divided = difference / chord[:, None]
    weights = measure[None] * xp.stack(
        (INNER * (1 + chord**2 / 4) / (8 * xp.pi), xp.ones_like(chord) * OUTER / (4 * xp.pi))
    )
    return xp.einsum("pi,pj,kp->kij", divided.conj(), divided, weights)


def potential_single_layer_gram(weights, values, curls, single_values, single_curls):
    """Evaluate full scalar self forms through a weakly singular kernel.

    On the UNIT sphere, S[f](x)=integral f(y)/(4*pi*|x-y|) dOmega_y
    and L[f]=n cross grad_Omega(f). Supply dOmega weights, values with
    (point, field) axes, and Cartesian curls with (point, 3, field)
    axes. ``single_values`` and ``single_curls`` are S applied to each
    supplied scalar/component, including the source surface measure.

    Rotation invariance gives H_inf/a = sum_i L_i^* S L_i and
    H_ball/R = 2*H_inf/a - (I-S)/2, with symbols l(l+1)/(2*l+1)
    and l. Thus ordinary single-layer integration can replace the
    difference kernel without a harmonic cutoff or a second derivative
    of the trace. Continuous piecewise-smooth traces retain their
    slope jumps; their weak first derivatives need no interface delta.

    Return lower/upper mixed Grams, as in ``potential_surface_gram``.
    Do not symmetrize, clip or repair quadrature errors here: constant
    and adjoint errors are useful independent integration checks.
    Current, reflection and cross terms remain separate requirements.
    """
    xp = get_array_module(weights, values, curls, single_values, single_curls)
    weights, values, curls, single_values, single_curls = map(
        xp.asarray, (weights, values, curls, single_values, single_curls)
    )
    curl_work = xp.einsum("pci,pcj,p->ij", curls.conj(), single_curls, weights)
    mass_difference = xp.einsum("pi,pj,p->ij", values.conj(), values - single_values, weights)
    return xp.stack((INNER * curl_work, OUTER * (2 * curl_work - mass_difference / 2)))


def potential_single_layer_operator(layer, weights, *, upper=False):
    """Surface self-energy action on (f, L_x f, L_y f, L_z f).

    ``layer`` is the unit-sphere single-layer LinearMap, including its
    source measure and a genuine adjoint. ``weights`` supplies only
    the target dOmega measure. Compose this map with a scalar trace
    map and its adjoint to obtain coefficient-space work, without a
    dense Gram or an extra projection of the physical trace.

    The raw quadrature need not be exactly self-adjoint. Preserve its
    adjoint, not a silently symmetrized approximation. Integration and
    rank checks are required before using it as a dynamic mass. This
    is the same self form as ``potential_single_layer_gram``; it is
    not the complete gap energy with its reflection/current terms.
    """
    count = len(weights)
    if layer.input_shape != (count,) or layer.output_shape != (count,):
        raise ValueError("The single layer must map the supplied surface points to themselves.")
    adjoint_layer = layer.adjoint()
    radius = OUTER if upper else INNER

    def action(values, *, transpose=False):
        xp = get_array_module(values, weights)
        values = xp.asarray(values).reshape(count, 4, -1)
        measure = xp.asarray(weights)[:, None, None]
        if transpose:
            values = measure * values
        kernel = adjoint_layer if transpose else layer
        if upper:
            single = kernel(values.reshape(count, -1)).reshape(values.shape)
            result = xp.concatenate(
                ((single[:, :1] - values[:, :1]) / 2, 2 * single[:, 1:]), axis=1
            )
        else:
            single = kernel(values[:, 1:].reshape(count, -1)).reshape(count, 3, -1)
            result = xp.concatenate((xp.zeros_like(values[:, :1]), single), axis=1)
        return (radius * result * (1 if transpose else measure)).reshape(count * 4, -1)

    size = count * 4
    return LinearMap(
        (size, size),
        layer.dtype,
        lambda x: action(x)[:, 0],
        lambda x: action(x, transpose=True)[:, 0],
        action,
        lambda x: action(x, transpose=True),
        backend_operands=(layer, weights),
        input_shape=(count, 4),
        output_shape=(count, 4),
    )


def poloidal_current_energy(degrees, df_current, *, source, radial_order, green_order):
    """Integrate the free current field's poloidal gap-plus-ball energy.

    Br and Bcf come from the same radial Green reconstruction. The
    lower regular ball contributes a^3*|Br(a)|^2/l per harmonic; the
    gap contributes integral r^2*(|Br|^2+l(l+1)*|Bcf|^2) dr. Include
    all current-coordinate cross terms before any potential pairing.
    Toroidal energy is deliberately excluded: its complete source
    integral is prepared separately, without a harmonic tail cutoff.
    Supply only the tangential-DF current's radial coefficients;
    radial/CF currents are not stored or evaluated for this form.
    Return the form and its two boundary poloidal traces (r,cf).
    """
    degrees = np.asarray(degrees)
    ell = np.unique(degrees)
    norm = 4 * np.pi / (2 * degrees + 1)
    traces = poloidal_field_coefficients(
        degrees,
        df_current,
        [INNER, OUTER],
        source=source,
        current_field="free",
        quadrature_order=green_order,
    )
    br = traces[0, 0]
    gram = br.T @ ((INNER**3 * norm / degrees)[:, None] * br)
    # The degree-only radial metric is shared by every order and
    # current coordinate. Do not re-integrate identical kernels or
    # reconstruct all current fields at every energy quadrature node.
    radial_metric = np.zeros((len(ell), len(df_current), len(df_current)))
    angular_metric = 4 * np.pi / (2 * ell + 1) * np.array([np.ones_like(ell), ell * (ell + 1)])
    z, w = roots_legendre(radial_order)
    t = np.sqrt(OUTER - INNER) * (z + 1) / 2
    for radius, weight in zip(OUTER - t**2, np.sqrt(OUTER - INNER) * t * w, strict=True):
        green = poloidal_green_array(
            ell,
            len(df_current),
            [radius],
            source=source,
            current_field="free",
            quadrature_order=green_order,
        )[0]
        radial_metric += np.einsum(
            "cni,cnj,cn->nij", green, green, weight * radius**2 * angular_metric, optimize=True
        )
    for index, degree in enumerate(ell):
        coefficients = df_current[:, degrees == degree]
        applied = (radial_metric[index] @ coefficients.reshape(len(df_current), -1)).reshape(
            coefficients.shape
        )
        gram += np.einsum("thi,thj->ij", coefficients, applied, optimize=True)
    return gram, traces


def magnetic_energy(
    degrees,
    lower_jump,
    upper_trace,
    current_normal,
    current_energy,
    *,
    lower_free_space_gram=None,
    upper_ball_gram=None,
    current_amplitudes=None,
):
    """Complete gap-plus-ball Gram matrix, including every cross term.

    current_normal has axes (inner/outer, harmonic, current coordinate).
    current_energy includes the gap and the regular lower ball, but no
    exterior region. lower_jump and upper_trace describe ALL potential
    corrections, including those tied to current amplitudes. In
    particular U must subtract the particular field's upper scalar
    trace when total upper potential is the chosen coordinate.

    By default, all potential terms use the supplied harmonic moments.
    An independently integrated lower_free_space_gram instead supplies
    the entire all-space energy of chi, including the current-tied
    lifting and its cross terms. Likewise upper_ball_gram supplies
    the full regular-ball energy of U, after subtracting the particular
    current field's upper scalar. Each Gram covers every requested
    field, including mixed current-tied/free potentials. Neither is an
    additive correction or a replacement of only one diagonal block.
    Harmonics still evaluate the exponentially attenuated reflected
    and lower/upper terms, plus current/potential pairings; those must
    converge separately. Complete scalar self forms do not complete
    unobserved current fields or their cross terms automatically.

    current_amplitudes maps the requested fields to current coordinates.
    Omit it for the original ordering (potentials, currents). Supply it
    for contracted fields or trials with potentials after the currents.
    No energy floor, discarded direction or symmetrization is applied.
    """
    ell = np.asarray(degrees)
    norm = 4 * np.pi / (2 * ell + 1)
    free_metric = INNER * norm * ell * (ell + 1) / (2 * ell + 1)
    if lower_free_space_gram is None:
        H = lower_jump.T @ (free_metric[:, None] * lower_jump)
    else:
        if np.shape(lower_free_space_gram) != (lower_jump.shape[1],) * 2:
            raise ValueError("The lower all-space Gram must cover every supplied field.")
        H = np.array(lower_free_space_gram, copy=True)
    # Green's identity, with N_l = integral |Y_lm|² dOmega:
    # Hpot = H_infinity(chi)
    #        - sum a*N_l*l*(l+1)/(2l+1)*(a/R)^(2l+1)*chi²
    #        + sum N_l*l*R*[U-(a/R)^(l+1)*chi]².
    # These are physical finite-domain terms, not a fitted tail model.
    # Completing the square also preserves cancellation in U directly.
    attenuation = (INNER / OUTER) ** (ell + 1)
    reflected = free_metric * (INNER / OUTER) ** (2 * ell + 1)
    H -= lower_jump.T @ (reflected[:, None] * lower_jump)
    upper_metric = OUTER * norm * ell
    image = attenuation[:, None] * lower_jump
    if upper_ball_gram is None:
        regular = upper_trace - image
        H += regular.T @ (upper_metric[:, None] * regular)
    else:
        if np.shape(upper_ball_gram) != (upper_trace.shape[1],) * 2:
            raise ValueError("The upper ball Gram must cover every supplied field.")
        H += upper_ball_gram
        H += image.T @ (upper_metric[:, None] * image)
        pairing = image.T @ (upper_metric[:, None] * upper_trace)
        H -= pairing + pairing.T

    cross = -lower_jump.T @ ((INNER**2 * norm)[:, None] * current_normal[0])
    cross += upper_trace.T @ ((OUTER**2 * norm)[:, None] * current_normal[1])
    if current_amplitudes is None:
        start = len(H) - len(current_energy)
        H[:, start:] += cross
        H[start:, :] += cross.T
        H[start:, start:] += current_energy
    else:
        if np.shape(current_amplitudes) != (len(current_energy), len(H)):
            raise ValueError("Current amplitudes must map every supplied field to its currents.")
        pairing = cross @ current_amplitudes
        H += pairing + pairing.T
        H += current_amplitudes.T @ current_energy @ current_amplitudes
    return H


def boundary_trace_coefficients(degrees, lower_jump, upper_trace, current_field):
    """Boundary loads of the SAME magnetic trial used by energy.

    current_field has axes (inner/outer,r/cf/df,harmonic,current).
    Return (inner/outer,cf/df,harmonic,state): lower sheet current
    n cross (b_plus-b_minus), or upper tangential magnetic field.
    The regular lower ball has Bcf=Br/l and Bdf=0. Audit units use
    mu0=1 in the magnetic jump; the load laws restore SI factors.
    """
    ell = np.asarray(degrees)[:, None]
    fields = np.stack(
        [potential_modes(degrees, radius, lower_jump, upper_trace) for radius in (INNER, OUTER)]
    )
    fields[..., -current_field.shape[-1] :] += current_field
    lower, upper = fields
    return np.stack((np.stack((-lower[2], lower[1] - lower[0] / ell)), upper[1:]))


def refined_current_coordinates(Q, closed_degree, closed_m, cap_coordinates, cap_m):
    """Embed the actual current trial in one Legendre/Fourier family.

    All regions reuse one raw shape layout; zeros select the different
    retained spaces. Shared closed-line amplitudes, independent cap
    legs, global balance and both separating sheets are unchanged.
    This is an exact embedding, not a projection of currents.
    """
    cap_degree = len(cap_coordinates) // (2 * cap_m + 1) - 1
    degree, m = max(3, closed_degree, cap_degree), max(12, closed_m, cap_m)
    width, size = 2 * m + 1, (degree + 1) * (2 * m + 1)
    grid = np.arange(size).reshape(degree + 1, width)
    old_rows = np.concatenate(
        [region * size + grid[:4, :25].ravel() for region in range(3)]
        + [3 * size + np.arange(25), 3 * size + width + np.arange(25)]
    )
    closed = grid[: closed_degree + 1, : 2 * closed_m + 1]
    added = np.ones_like(closed, dtype=bool)
    added[:4, :25] = False
    nold, nclosed, ncap = Q.shape[1], int(added.sum()), cap_coordinates.shape[1]
    S = np.zeros((3 * size + 2 * width, nold + nclosed + 2 * ncap))
    S[old_rows, :nold] = Q
    S[closed[added], nold + np.arange(nclosed)] = 1
    for leg in (0, 1):
        rows = (1 + leg) * size + grid[: cap_degree + 1, : 2 * cap_m + 1].ravel()
        columns = nold + nclosed + leg * ncap + np.arange(ncap)
        S[np.ix_(rows, columns)] = cap_coordinates
    return S, degree, m
