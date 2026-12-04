"""Cached field-aligned source integration on spherical shells.

Conserved tube flux supplies j dS = +/- F alpha X_f/|r_f| da dv.
Keep geometry and separable current profiles, not a dense array for
every current coordinate. The exact transpose returns harmonic work
to the same FAC, logarithmic and independent sheet coordinates.

Geometry, SciPy and DUCC are explicit CPU boundaries. This experimental
operator changes neither quadrature nor the physical current space.
The spherical harmonic cutoff remains an integration approximation,
not permission to use a deficient dynamic energy form.
"""

import numpy as np
from kompe.math import LinearMap
from numpy.polynomial.legendre import legvander
from scipy.fft import dct
from scripts.tools.check_igrf_boundary_field import current_flux_density
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_loaded import source_profile
from scripts.tools.check_igrf_spectral_energy import (
    shell_volume_rule,
    source_pairings,
    source_synthesis,
)
from scripts.tools.check_igrf_tube_field import tube_jacobian, tube_radius, tube_sheet_geometry

from .prepared_arrays import disk_array


def shell_current_operator(
    geometry,
    basis,
    radius,
    coordinates,
    *,
    order,
    longitudes,
    method,
    storage=None,
    radial_only=False,
):
    """Prepare current amplitudes -> (jr,jcf,jdf) and its adjoint.

    ``coordinates`` contains sparse regular/logarithmic source maps,
    their degree/order and the stable cap numerator recurrence.
    They may map primitive or globally balanced current coordinates.
    Batches retain a final field axis. All sources, including both
    directed sheet legs and the cap logarithmic remainder, enter both
    directions. Cache only arrays independent of current amplitudes.

    With ``radial_only``, return just the scalar j_r harmonics.
    The optional degree-zero coefficient then measures net crossing
    current; there is no degree-zero tangential vector harmonic.

    Return the LinearMap and preparation sizes for reproducible memory
    accounting. No point-by-current or harmonic-by-current array.
    If supplied, ``storage`` names a new directory, created here for
    read-only NPY backing of the large point and weighted-tangent
    arrays. Values and integration rules are unchanged. Source profiles
    remain shared in RAM; no output fields or amplitudes are cached.
    """
    p, m = coordinates["degree"], coordinates["m"]
    width, size = 2 * m + 1, (p + 1) * (2 * m + 1)
    regular, logarithmic = coordinates["regular"], coordinates["logarithmic"]
    cap_basis = coordinates["cap_basis"]
    count = regular.shape[1]
    ell = np.asarray(basis.n)
    N, norm = ell * (ell + 1), 4 * np.pi / (2 * ell + 1)
    if not radial_only and np.any(ell == 0):
        raise ValueError("Tangential current harmonics require positive degrees.")
    components = 1 if radial_only else 3
    v = np.arange(longitudes) * 2 * np.pi / longitudes
    V = source_profile("sheet", np.full_like(v, OUTER), v, 0, m)
    Vlog = source_profile("sheet", np.full_like(v, OUTER), v, 0, (logarithmic.shape[0] - 1) // 2)
    powers = cap_basis.powers[np.r_[0, np.repeat(np.arange(1, cap_basis.order + 1), 2)]]
    distinct, first = np.unique(powers, return_index=True)
    indices = np.arange(size).reshape(p + 1, width)[: cap_basis.degree + 1]

    def cap_profiles(angle):
        # Angle-coordinate caps have only two meridional profiles per
        # polynomial, not one for every longitude phase. Keep their
        # actual recurrence and phase indices, including the sine case.
        values = cap_basis.values(angle, phases=first)
        profiles = []
        for i, power in enumerate(distinct):
            phases = np.flatnonzero(powers == power)
            profiles.append((values[:, :, i : i + 1], V[:, phases], indices[:, phases].ravel()))
        return profiles

    rules, remainder = shell_volume_rule(radius, order, logarithmic=True)
    groups = []
    for region, angle, weight, fraction in rules:
        a, longitude = np.broadcast_arrays(angle[:, None], v)
        labels = np.column_stack(
            (a.ravel(), longitude.ravel(), np.broadcast_to(fraction[:, None], a.shape).ravel())
        )
        points, jacobian = tube_jacobian(geometry[region], labels)
        flux = current_flux_density(
            geometry[region]["boundaries"][INNER],
            a,
            longitude,
            radial_degree=0,
            longitude_degree=0,
            cap_profile="grazing",
        )[:, 0]
        rf = abs(tube_radius(region, labels[:, 0], labels[:, 2])[1])
        measure = np.broadcast_to(weight[:, None], a.shape).ravel() * (2 * np.pi / longitudes)
        weighted_tangent = jacobian[:, 2] * (measure * flux / rf)[:, None, None]
        if region == "closed":
            P = legvander(2 * np.sin(angle) ** 2 - 1, p)[..., None]
            log_profile = (2 * np.log(np.cos(angle)))[:, None, None]
        else:
            cap = cap_profiles(angle)
        for leg, direction in enumerate((-1, 1)):
            start = 0 if region == "closed" else (1 + leg) * size
            if region == "closed":
                profiles = [(P, V, regular[:size]), (log_profile, Vlog, logarithmic)]
            else:
                profiles = [(P, phases, regular[start + selected]) for P, phases, selected in cap]
            groups.append(
                (points[:, leg], direction * weighted_tangent[:, leg], profiles, radius, True)
            )
    # Independent separating sheets are line measures, not a narrow
    # volume current. Retain the two directed legs separately.
    labels = np.column_stack(
        (np.zeros_like(v), v, np.full_like(v, np.sqrt((OUTER - radius) / (OUTER - INNER))))
    )
    points, jacobian = tube_jacobian(geometry["cap"], labels)
    sheet = tube_sheet_geometry(geometry["cap"])
    flux = np.real(np.exp(1j * v[:, None] * sheet["orders"]) @ sheet["flux"])
    rf = abs(tube_radius("cap", labels[:, 0], labels[:, 2])[1])
    measure = flux * (2 * np.pi / longitudes) / rf
    for leg, direction in enumerate((-1, 1)):
        start = 3 * size + leg * width
        groups.append(
            (
                points[:, leg],
                direction * jacobian[:, 2, leg] * measure[:, None],
                [(np.ones((1, 1, 1)), V, regular[start : start + width])],
                radius,
                True,
            )
        )
    # The analytic cap remainder is evaluated on the actual grazing
    # curve, not at a shifted source. It contributes tangential moments.
    labels[:, 2] = 0
    points, jacobian = tube_jacobian(geometry["cap"], labels)
    flux = current_flux_density(
        geometry["cap"]["boundaries"][INNER],
        np.zeros_like(v),
        v,
        radial_degree=0,
        longitude_degree=0,
        cap_profile="grazing",
    )[:, 0]
    cap = cap_profiles(np.zeros(1))
    measure = -flux * remainder * (2 * np.pi / longitudes) / (2 * np.sqrt(OUTER * (OUTER - INNER)))
    for leg, direction in enumerate((-1, 1)):
        start = (1 + leg) * size
        groups.append(
            (
                points[:, leg],
                direction * jacobian[:, 2, leg] * measure[:, None],
                [(P, phases, regular[start + selected]) for P, phases, selected in cap],
                OUTER,
                False,
            )
        )
    stored = sum(x.nbytes + W.nbytes for x, W, _, _, _ in groups)
    mapped = 0
    if storage is not None:
        from pathlib import Path

        storage = Path(storage)
        storage.mkdir()
        mapped = stored
        groups = [
            (
                disk_array(x, storage / f"points-{i}.npy"),
                disk_array(W, storage / f"tangent-{i}.npy"),
                profiles,
                r,
                radial,
            )
            for i, (x, W, profiles, r, radial) in enumerate(groups)
        ]
    arrays = {id(a): a for _, _, profiles, _, _ in groups for P, V, _ in profiles for a in (P, V)}
    stored += sum(a.nbytes for a in arrays.values())

    def action(amplitudes):
        amplitudes = np.asarray(amplitudes).reshape(count, -1)
        result = np.zeros((components, len(ell), amplitudes.shape[-1]))
        for points, tangent, profiles, r, include_radial in groups:
            if radial_only and not include_radial:
                continue
            density = 0
            for P, V, C in profiles:
                raw = (C @ amplitudes).reshape(P.shape[1], V.shape[1], -1)
                meridional = np.einsum("qpm,pmf->qmf", P, raw, optimize=True)
                density += np.einsum("qmf,vm->qvf", meridional, V, optimize=True).reshape(
                    len(points), -1
                )
            weighted = tangent[..., None] * density[:, None]
            if include_radial:
                normal = points / np.linalg.norm(points, axis=1)[:, None]
                radial = np.einsum("pc,pcf->pf", normal, weighted)
                result[0] += (
                    source_pairings(points, basis, radial, method=method) / (r**2 * norm)[:, None]
                )
            if not radial_only:
                result[1:] += (
                    source_pairings(points, basis, weighted, vector=True, method=method)
                    / (r**2 * norm * N)[None, :, None]
                )
        return result.reshape(components * len(ell), -1)

    def adjoint(work):
        work = np.asarray(work).reshape(components, len(ell), -1)
        result = np.zeros((count, work.shape[-1]))
        radial, horizontal = np.any(work[0]), np.any(work[1:])
        for points, tangent, profiles, r, include_radial in groups:
            # A radial-current test needs no vector harmonics; a
            # horizontal-current test needs no scalar harmonics.
            if not horizontal and not (radial and include_radial):
                continue
            electric = 0.0
            if horizontal:
                electric = source_synthesis(
                    points,
                    basis,
                    work[1:] / (r**2 * norm * N)[None, :, None],
                    vector=True,
                    method=method,
                )
            if radial and include_radial:
                normal = points / np.linalg.norm(points, axis=1)[:, None]
                electric += (
                    normal[..., None]
                    * source_synthesis(
                        points, basis, work[0] / (r**2 * norm)[:, None], method=method
                    )[:, None]
                )
            paired = np.einsum("pc,pcf->pf", tangent, electric)
            for P, V, C in profiles:
                values = paired.reshape(P.shape[0], len(V), -1)
                angular = np.einsum("qvf,vm->qmf", values, V, optimize=True)
                raw = np.einsum("qpm,qmf->pmf", P, angular, optimize=True)
                result += C.T @ raw.reshape(C.shape[0], -1)
        return result

    operator = LinearMap(
        (components * len(ell), count),
        np.dtype(float),
        lambda x: action(x)[:, 0],
        lambda x: adjoint(x)[:, 0],
        action,
        adjoint,
        input_shape=(count,),
        output_shape=(len(ell),) if radial_only else (3, len(ell)),
    )
    return operator, dict(
        source_points=sum(len(x) for x, *_ in groups),
        geometry_profile_bytes=stored,
        mapped_geometry_bytes=mapped,
        dense_operator_bytes=components * len(ell) * count * 8,
    )


def radial_current_operator(shells):
    """Compose shell currents with their factored Chebyshev expansion.

    Shells are ordered at first-kind Chebyshev nodes
    t=sqrt(R-a)*(1+cos(pi*(i+1/2)/nr))/2, r=R-t^2.
    Store coefficients of (jr,t*jcf,t*jdf), not unscaled transverse
    currents at grazing. Geometry and shell operators are supplied
    explicitly; the same cached operators serve the forward and adjoint.
    """
    nr = len(shells)
    shape, count = shells[0].output_shape, shells[0].shape[1]
    if (
        len(shape) != 2
        or shape[0] != 3
        or any(op.output_shape != shape or op.shape[1] != count for op in shells)
    ):
        raise ValueError("Shells must share current coordinates and (jr,jcf,jdf) harmonics.")
    t = np.sqrt(OUTER - INNER) * (1 + np.cos(np.pi * (np.arange(nr) + 0.5) / nr)) / 2
    factors = np.column_stack((np.ones(nr), t, t))[:, :, None, None]

    def action(values):
        samples = np.stack([op(values) for op in shells]).reshape(nr, *shape, -1)
        coefficients = dct(factors * samples, type=2, axis=0) / nr
        coefficients[0] /= 2
        return coefficients.reshape(nr * np.prod(shape), -1)

    def adjoint(work):
        # This is the transpose, NOT the inverse Chebyshev transform.
        # DCT-III's constant-column factor already accounts for the
        # first coefficient's half factor in the forward DCT-II.
        values = dct(np.asarray(work).reshape(nr, *shape, -1), type=3, axis=0) / nr
        values *= factors
        return sum(
            op.rmatmat(row.reshape(np.prod(shape), -1))
            for op, row in zip(shells, values, strict=True)
        )

    return LinearMap(
        (nr * np.prod(shape), count),
        np.dtype(float),
        lambda x: action(x)[:, 0],
        lambda x: adjoint(x)[:, 0],
        action,
        adjoint,
        input_shape=(count,),
        output_shape=(nr, *shape),
    )
