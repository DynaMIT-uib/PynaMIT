"""Direct normal-flux pairing of scalar Poisson sources and currents.

For rho=-Delta_S chi on r=a, Green's identity gives
integral chi*Br_J dS = integral rho*(-Delta_S)^(-1) Br_J dS.
This is the potential/current energy term with a minus sign at the
lower sphere and a plus sign at the upper sphere. It includes tied
potentials and arbitrary combinations of current coordinates.

Let n=x/a, m=y/s, t=min(a,s)/max(a,s), c=n.m and
D=sqrt(1-2*t*c+t*t). The Legendre generating function gives

    sum_(l>=1) t^(l-1) P_l'(c)/[l*(l+1)] = 1/(D+1-t*c).

Consequently the source kernel, dotted with j*dV or K*dS, is
-t^2*(m cross n)/[4*pi*(D+1-t*c)] for exterior sources, and
-t*(m cross n)/[4*pi*(D+1-t*c)] for interior sources (audit mu0=1).
It sums the complete magnetic harmonic series analytically. The
surface Poisson source is not a new physical current or state.

The kernel is bounded at approach to the surface, though its limit
depends on direction. No displacement, softening, assigned diagonal,
harmonic cutoff or residual fitting is used. Quadrature of the same
volume/sheet sources and scalar interface traces still needs checking.
"""

import numpy as np
from scipy.sparse import issparse
from scipy.spatial.distance import cdist


def poisson_current_kernel(points, sources, direction, *, radius, paired=False):
    """Inverse surface Laplacian of normal Biot--Savart field.

    Return (observation,source), contracted with each current's vector
    direction but not its scalar amplitude or quadrature weight.
    Points lie on the sphere r=radius. Sources may lie on either side.
    With paired=True, each point has its own (source,3) table. This
    supports observation-relative quadrature without a Cartesian
    product between unrelated source tables.
    Direct coordinate differences retain near-coincident distances.
    """
    s = np.linalg.norm(sources, axis=-1)
    if np.any(s == 0):
        raise ValueError("A source at the origin requires its analytic limit.")
    n, m = points / radius, sources / s[..., None]
    t = np.minimum(radius, s) / np.maximum(radius, s)
    if paired:
        distance = np.linalg.norm(points[:, None] - sources, axis=-1)
        chord2 = np.sum((n[:, None] - m) ** 2, axis=-1)
        numerator = np.sum(n[:, None] * np.cross(direction, m), axis=-1)
    else:
        distance = cdist(points, sources)
        chord2 = cdist(n, m, metric="sqeuclidean")
        numerator = n @ np.cross(direction, m).T
    if np.any(distance == 0):
        raise ValueError("Coincident sources require an integrated source cell.")
    # 1-t*c = (1-t)+t*|n-m|^2/2 avoids cancellation near c=t=1.
    denominator = distance / np.maximum(radius, s)
    denominator += 1 - t + t * chord2 / 2
    power = np.where(s >= radius, t**2, t)
    return -numerator * (power / (4 * np.pi)) / denominator


def poisson_source_tests(points, charges, sources, direction, *, radius, batch_size=256):
    """Integrate scalar tests against each directed Poisson kernel.

    The result has axes (potential,source). Current amplitudes and
    source weights enter afterward, allowing Fourier projection before
    expanding a large set of current coordinates. Call on bounded
    source batches when the complete table would be large.
    """
    if issparse(charges):
        charges = charges.tocsr()
    result = np.zeros((charges.shape[1], len(sources)))
    for first in range(0, len(points), batch_size):
        part = slice(first, first + batch_size)
        block = charges[part]
        columns = (
            np.unique(block.indices)
            if issparse(block)
            else np.flatnonzero(np.any(block != 0, axis=0))
        )
        if not len(columns):
            continue
        block = block[:, columns]
        if issparse(block):
            block = block.toarray()
        kernel = poisson_current_kernel(points[part], sources, direction, radius=radius)
        result[columns] += block.T @ kernel
    return result


def source_current_pairing(
    points, charges, sources, direction, density, *, radius, batch_size=256
):
    """Pair all scalar sources with factored volume/sheet currents.

    charges(point,potential) and density(source,current) contain their
    quadrature weights. Sparse charges preserve the exact local support
    of the regional basis; no small coefficient is discarded. For
    many currents, integrate the scalar sources before expanding the
    current coordinates, once per source slice rather than per target
    batch. Small diagnostic current sets are contracted first instead.
    Only local supported blocks are dense; never store the global
    observation/source kernel.
    """
    current_columns = np.flatnonzero(np.any(density != 0, axis=0))
    result = np.zeros((charges.shape[1], density.shape[1]))
    if not len(current_columns):
        return result
    density = density[:, current_columns]
    if issparse(charges):
        charges = charges.tocsr()
    integrate_potentials = len(current_columns) > min(batch_size, len(points), charges.shape[1])
    if integrate_potentials:
        source_tests = poisson_source_tests(
            points, charges, sources, direction, radius=radius, batch_size=batch_size
        )
        result[:, current_columns] = source_tests @ density
        return result
    for first in range(0, len(points), batch_size):
        part = slice(first, first + batch_size)
        block = charges[part]
        columns = (
            np.unique(block.indices)
            if issparse(block)
            else np.flatnonzero(np.any(block != 0, axis=0))
        )
        if not len(columns):
            continue
        block = block[:, columns]
        if issparse(block):
            block = block.toarray()
        kernel = poisson_current_kernel(points[part], sources, direction, radius=radius)
        pairing = block.T @ (kernel @ density)
        result[np.ix_(columns, current_columns)] += pairing
    return result


def stokes_current_pairing(points, weights, sources, direction, density, *, batch_size=256):
    """Pair scalar gradients with physical current vector potentials.

    Stokes gives integral chi*Br_J = -integral (n cross grad chi).A_J.
    weights contains the three Cartesian components of that weighted
    test, each a (point,potential) array, optionally sparse. direction
    and density factor the source j*dV, as in source_current_pairing.
    Unlike the Poisson-source form this needs only first derivatives
    of the actual scalar. It does not interpolate its Laplacian.

    Radial source elements have zero spherical normal flux; remove
    their exact surface-gradient gauge contribution before pairing.
    Retain all nonzero coefficients and both possible contraction
    orders. No dense (point,Cartesian,current) field is needed.
    """
    weights = tuple(w.tocsr() if issparse(w) else np.asarray(w) for w in weights)
    columns = np.flatnonzero(np.any(density != 0, axis=0))
    result = np.zeros((weights[0].shape[1], density.shape[1]))
    if not len(columns):
        return result
    density = density[:, columns]
    n = sources / np.linalg.norm(sources, axis=1)[:, None]
    transverse = direction - n * np.sum(n * direction, axis=1)[:, None]
    integrate_tests = len(columns) > min(batch_size, len(points), len(result))
    if integrate_tests:
        source_tests = np.zeros((len(result), len(sources)))
    for start in range(0, len(points), batch_size):
        part = slice(start, start + batch_size)
        distance = cdist(points[part], sources)
        if np.any(distance == 0):
            raise ValueError("Coincident sources require an integrated source cell.")
        kernel = 1 / (4 * np.pi * distance)
        for component, weight in enumerate(weights):
            block = weight[part]
            active = (
                np.unique(block.indices)
                if issparse(block)
                else np.flatnonzero(np.any(block != 0, axis=0))
            )
            if not len(active):
                continue
            block = block[:, active]
            if issparse(block):
                block = block.toarray()
            if integrate_tests:
                source_tests[active] += (block.T @ kernel) * transverse[:, component]
            else:
                result[np.ix_(active, columns)] += block.T @ (
                    kernel @ (transverse[:, component, None] * density)
                )
    if integrate_tests:
        result[:, columns] = source_tests @ density
    return result
