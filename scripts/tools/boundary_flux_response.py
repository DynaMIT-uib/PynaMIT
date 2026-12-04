"""Resolved harmonic response to the two boundary Faraday equations.

In free scalar coordinates their magnetic work is -∫q Br dS on BOTH
spheres. Thus the full spatial equation residual r asks for a harmonic
rate with normal coefficients J.T r / (radius² ‖Y‖²). J projects an SH
potential onto the actual joined scalar space. Its transpose tests the
native residual; it never reads a measured patch or ribbon voltage.

The resolved response can generate trial directions or retain every
normal harmonic independently. Neither prescribes a magnetic state.
"""

import numpy as np
from experiments.igrf.spectral_energy import potential_traces_from_normal
from scipy.sparse.linalg import LinearOperator, cg
from scripts.tools.check_igrf_spectral_energy import source_pairings, source_synthesis
from scripts.tools.observe_coupled_energy import INNER, OUTER, sphere_operators
from scripts.tools.observe_coupled_fields import (
    CHARTS,
    UPPER_CHARTS,
    boundary_quadrature,
    meridian,
    splines,
    upper_meridian,
)

# isort: split
from surface_form import fourier_work


def boundary_magnetic_work(geometry, options, basis, normal, *, upper, order, longitudes):
    """Integrate -q Br dS on all native tests, streaming sphere rings.

    Both arguments of the SH synthesis are physical, not electric or
    evolution data. The minus sign on the upper sphere is for the
    *free* upper scalar, not the physical upper magnetic potential.
    """
    side = "upper" if upper else "lower"
    charts, coordinate = (UPPER_CHARTS, upper_meridian) if upper else (CHARTS, meridian)
    intervals, m, degree = options[side + "_scalar"]
    spline = splines(intervals, degree)
    n, width = len(spline.c), 2 * m + 1
    work = np.zeros((len(charts) * (n - 1) + 1, width, normal.shape[1]))
    for table, area in boundary_quadrature(
        options, geometry, upper=upper, order=order, longitudes=longitudes
    ):
        region = "cap" if table["region"][0] else "closed"
        patch = charts.index((region, int(table["leg"][0])))
        indices = patch * (n - 1) + np.arange(n)
        if patch < len(charts) // 2:
            indices = indices[::-1]
        angle = table["labels"][::longitudes, 0]
        values = source_synthesis(table["points"], basis, normal, method="ducc")
        ring = fourier_work((area[:, None] * values).reshape(len(angle), longitudes, -1), m)
        local = spline(coordinate(angle, region)[0]).T @ ring.reshape(len(angle), -1)
        work[indices] -= local.reshape(n, width, -1)
    fixed = np.r_[np.arange(width), np.arange((len(work) - 1) * width + 1, len(work) * width)]
    free = np.setdiff1d(np.arange(len(work) * width), fixed)
    return work.reshape(len(work) * width, -1)[free]


def joined_harmonic_lift(form, basis, radius, *, rtol, method="ducc"):
    """Solid-angle L² projection of SH potentials and its work adjoint.

    Project on the sphere *including* its constant. Only after the fit
    subtract the first pole's value to encode the native magnetic gauge.
    Conversely, a native dual extends to the pole by zero total work
    on a constant. Fixing the potential at a point inside the mass
    solve would incorrectly constrain a physical flux density.
    """
    _, mass, inverse, regular, _ = sphere_operators(form, radius)
    preconditioner = inverse(0)
    points = (radius * form.normal).reshape(-1, 3)
    solid_angle = form.weights / radius**2
    size = int(np.prod(form.shape))
    free = np.setdiff1d(np.arange(size), form.fixed)

    def fit(rhs):
        values = np.empty_like(rhs)
        for k, column in enumerate(rhs.T):
            values[:, k], info = cg(mass, column, M=preconditioner, rtol=rtol, atol=0)
            if info:
                raise ArithmeticError(f"Joined surface area projection failed: {info}")
        full = np.zeros((size, rhs.shape[1]))
        full[regular] = values
        return full.reshape(*form.shape, -1)

    def lift(harmonics):
        c = np.asarray(harmonics).reshape(basis.coefficient_count, -1)
        values = source_synthesis(points, basis, c, method=method)
        measure = solid_angle[..., None] * values.reshape(*solid_angle.shape, -1)
        rhs = form.flux_work(measure).reshape(size, -1)[regular]
        native = fit(rhs)
        native[:, 0] -= native[0, 0].copy()
        return native.reshape(size, -1)[free]

    def dual(work):
        work = np.asarray(work).reshape(len(free), -1)
        full = np.zeros((size, work.shape[1]))
        full[free] = work
        full[0] = -full[:: form.width].sum(axis=0)
        density = form.values(fit(full[regular]))
        measure = (solid_angle[..., None] * density).reshape(len(points), -1)
        return source_pairings(points, basis, measure, method=method)

    return LinearOperator(
        (len(free), basis.coefficient_count),
        dtype=float,
        matvec=lambda x: lift(x)[:, 0],
        rmatvec=lambda x: dual(x)[:, 0],
        matmat=lift,
        rmatmat=dual,
    )


def normal_response_potentials(degrees, lower_work, upper_work):
    """Free lower and upper scalar rates that cancel harmonic work.

    Inputs are the spatial equation residual tested against each real
    Schmidt harmonic, with axes (harmonic, field). The upper free scalar
    is MINUS the upper physical magnetic potential; the normals used by
    the solid-harmonic continuation are outward-radial on both spheres.
    No gap current is added by this harmonic lifting.
    """
    norm = 4 * np.pi / (2 * np.asarray(degrees)[:, None] + 1)
    normals = np.stack((lower_work / (INNER**2 * norm), upper_work / (OUTER**2 * norm)))
    lower, upper = potential_traces_from_normal(degrees, normals)
    return lower, -upper


def split_normal_mass(degrees, mass, normals):
    """Separate the energy of the resolved normal magnetic field.

    `normals[sphere, harmonic, trial]` are the outward-radial Br of
    the existing magnetic trial fields. The unique harmonic field with
    those two traces is orthogonal to their zero-normal remainder in
    the gap plus lower ball. Green's identity gives its work against
    any field as -a² chi Br(a) + R² U Br(R), integrated in solid angle.

    For independent normal rates qdot from surface Faraday, the old
    amplitudes obey M_remaining ydot = rhs - coupling @ qdot.ravel().
    Add the harmonic field of qdot - normals @ ydot to the original
    trial rate. This changes neither its volume FAC nor its sheet FAC.
    It does not discard the energy cross terms of the original fields.
    """
    chi, upper = potential_traces_from_normal(degrees, normals)
    angular_norm = 4 * np.pi / (2 * np.asarray(degrees) + 1)
    work = np.stack((-(INNER**2) * chi, OUTER**2 * upper)) * angular_norm[None, :, None]
    count = normals.shape[-1]
    coupling = work.reshape(-1, count).T
    return mass - coupling @ normals.reshape(-1, count), coupling
