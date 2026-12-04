"""Magnetic work of nested apex-height currents on closed IGRF lines.

The new FACs are fine minus coarse unit-integral cubic densities.
Their return sheets are differences of the same primitives. This adds
only the missing radial directions, at both real longitude phases,
without replacing a cap current, separating sheet or compact patch.
"""

import argparse
from pathlib import Path

import numpy as np
from apex_patch_work import (
    combined_parent_load,
    local_shell_loads,
    parent_and_cell_load,
    parent_shell_loads,
    separated_shell_loads,
)
from closed_footprint_work import toroidal_test_load
from common_poloidal_field import radial_trial
from experiments.igrf.closed_tube_currents import (
    _apex_cubics,
    _longitude_density,
    _meridian_source_integrals,
    apex_cell_edges,
    apex_prolongation,
)
from experiments.igrf.toroidal_energy import gap_shell_quadrature
from extend_longitude_potentials import write_packet
from grazing_current_trials import full_trial
from kompe import SHBasis
from localized_cap_currents import CapFootprints, cell_fourier_moments
from longitude_current_shell_work import physical_current_sources
from regular_cap_enrichment import parent_cap_sources
from regular_cap_weak_faraday import closed_meridian_rule
from scipy.linalg import qr
from scipy.sparse import csr_matrix
from scipy.special import roots_legendre
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_spectral_energy import source_pairings
from scripts.tools.check_igrf_tube_field import tube_jacobian
from scripts.tools.observe_coupled_fields import read_arrays
from shell_current import shell_current_source


def height_profiles(coarse, *, fine=None):
    """Complement the old knots with local, charge-neutral differences.

    Exact knot insertion is fine-by-coarse. Pivot its transpose to
    find independent coarse rows. The remaining fine unit vectors
    complete the basis. Subtracting an overlapping coarse lobe keeps
    each new current local and cannot change the enlarged span.
    """
    # Use the supplied physical knots when comparing archived grids;
    # recomputing their midpoints need not reproduce the same floats.
    if fine is None:
        fine = apex_cell_edges(coarse, subdivisions=2)
    P = apex_prolongation(coarse, fine)
    piv = qr(P.T, pivoting=True, mode="economic")[2]
    added = np.sort(piv[P.shape[1] :])
    nearby = P[added].argmax(axis=1)
    coarse_spline = _apex_cubics(tuple(coarse))[0]
    fine_spline = _apex_cubics(tuple(fine))[0]

    def density(u):
        return fine_spline(u)[:, added] - coarse_spline(u)[:, nearby]

    return fine, added, nearby, density


def lift_apex_pairs(coarse, coefficients):
    """Express each fine-minus-coarse lobe pair on the fine knots."""
    fine, added, nearby, _ = height_profiles(coarse)
    lift = np.eye(len(fine) - 4)[:, added] - apex_prolongation(coarse, fine)[:, nearby]
    return np.einsum("ij,jmd->imd", lift, coefficients, optimize=True)


def refinement_current_directions(coarse, order, residual):
    """Follow the negative work residual in the new FAC density space.

    The source norm is integral |f|² du dv. It sets only the search
    directions: their amplitudes must be solved in magnetic energy.
    Each added lobe minus its coarse neighbour integrates to zero.
    No footprint or voltage measurement is an input.
    """
    fine, added, _, density = height_profiles(coarse)
    z, w = roots_legendre(4)  # exact for the product of two cubics
    du = np.diff(fine)
    u = (fine[:-1, None] + du[:, None] * (1 + z) / 2).ravel()
    D = density(u)
    mass = D.T @ ((np.outer(du, w / 2).ravel())[:, None] * D)
    nphase = 2 * order + 1
    fields = len(residual)
    work = residual.T.reshape(len(added), nphase, fields)
    phase_norm = np.r_[2 * np.pi, np.full(nphase - 1, np.pi)]
    a = (
        np.linalg.solve(mass, -work.reshape(len(added), -1)).reshape(work.shape)
        / phase_norm[None, :, None]
    )
    return a, lift_apex_pairs(coarse, a)


def refinement_work_spectrum(coarse, order, work):
    """Locate the FAC work dual norm by apex radius and longitude order.

    Each entry is a drive-by-drive Gram of the physical current density
    representing the work in L²(du dv), not a sum of squared amplitudes.
    Integrate cubic products cellwise and real Fourier phases exactly.
    """
    _, current = refinement_current_directions(coarse, order, work)
    edges = apex_cell_edges(coarse, subdivisions=2)
    du = np.diff(edges)
    z, w = roots_legendre(4)
    u = edges[:-1, None] + du[:, None] * (1 + z) / 2
    density = _apex_cubics(tuple(edges))[0](u.ravel()) @ current.reshape(len(current), -1)
    phase_norm = np.r_[2 * np.pi, np.full(2 * order, np.pi)]
    density = density.reshape(len(du), len(z), len(phase_norm), len(work))
    gram = np.einsum(
        "cqmi,cqmj,cq,m->cmij", density, density, du[:, None] * w / 2, phase_norm, optimize=True
    )
    return edges, np.concatenate((gram[:, :1], gram[:, 1::2] + gram[:, 2::2]), axis=1)


def phase_indices(order, field_order):
    """Shell indices and integrals of squared real Fourier phases."""
    if not 0 <= order <= field_order:
        raise ValueError("The toroidal shell field must contain every current phase.")
    m = np.arange(1, order + 1)
    at = np.r_[0, np.column_stack((m, m + field_order)).ravel()]
    return at, np.where(at == 0, 2 * np.pi, np.pi)


def unit_apex_lobes(u, edges):
    """Longitude transfer w and the compact unit-integral cubics U_i."""
    return np.column_stack((_longitude_density(u), _apex_cubics(tuple(edges))[0](u)))


def angular_band_factors(form, r, edges, first, last, q):
    """Weak toroidal load of every new closed-current Fourier phase.

    The source profiles are w and U_i-w, with exactly the ordinary
    longitude and meridional sheet returns. A coefficient matrix X
    gives load[:, phase] = pi * radial @ X. The opposite operation
    measures the work on every one of the same physical currents.
    """
    if not 1 <= first <= last:
        raise ValueError("The added band must contain nonzero longitude orders.")
    phase, _ = phase_indices(last, (form.shape[1] - 1) // 2)
    radial = _meridian_source_integrals(
        form, r, lambda u: unit_apex_lobes(u, edges), q, edges[1:-1]
    )
    radial[:, 1:] -= radial[:, :1]
    return radial, phase[2 * first - 1 :]


def height_shell_load(form, r, fine, density, order, q, coefficients):
    """Apply a height-current rate to the joined-shell load."""
    radial = _meridian_source_integrals(form, r, density, q, fine[1:-1])
    nodes, width = form.shape
    phase, weights = phase_indices(order, (width - 1) // 2)
    coeff = coefficients.reshape(radial.shape[1], len(phase), -1)
    load = np.zeros((nodes, width, coeff.shape[-1]))
    load[:, phase] = np.einsum("qi,imf->qmf", radial, coeff) * weights[None, :, None]
    return load


def poloidal_source(geo, h, r, fine, density, order, q, nv, *, first_order=0):
    """Integrate (r̂×∇ΩY)·dℓ/dr on the curved legs of each source."""
    if not 0 <= first_order <= order or nv <= 2 * order:
        raise ValueError("Longitude quadrature must distinguish both current phases.")
    beta, bw = closed_meridian_rule(r, q, turn_panels=2, apex_edges=fine)
    d = np.sqrt(OUTER - r)
    u = r + (d * np.sin(beta)) ** 2
    angle = np.arctan2(np.sqrt(u - INNER), d * np.cos(beta))
    f = d * np.sin(beta) / np.sqrt(u - INNER)
    v = 2 * np.pi * np.arange(nv) / nv
    labels = np.stack(np.broadcast_arrays(angle[:, None], v, f[:, None]), axis=-1)
    x, J = tube_jacobian(geo["closed"], labels.reshape(-1, 3))
    x = x.reshape(len(u), nv, 2, 3)
    # Change from apex height to turning angle analytically. The legs
    # have opposite oriented currents; the longitude rule is periodic.
    weight = -d * np.cos(beta) * bw * (2 * np.pi / nv) / np.sqrt(u - INNER)
    dl = J[:, 2].reshape(x.shape) * weight[:, None, None, None]
    dl[:, :, 1] *= -1
    U = density(u)
    phase = np.ones((nv, 2 * order + 1))
    mv = v[:, None] * np.arange(1, order + 1)
    phase[:, 1::2], phase[:, 2::2] = np.cos(mv), np.sin(mv)
    phase = phase[:, max(0, 2 * first_order - 1) :]
    result = np.zeros((len(h.n), U.shape[1], len(phase.T)))
    for i, radial in enumerate(U.T):
        active = np.flatnonzero(radial)
        if not len(active):
            continue
        points = x[active].reshape(-1, 3)
        line = dl[active] * radial[active, None, None, None]
        for j in range(0, len(phase.T), 16):
            block = slice(j, j + 16)
            field = line[..., None] * phase[None, :, None, None, block]
            result[:, i, block] = source_pairings(
                points, h, field.reshape(len(points), 3, -1), vector=True, method="ducc"
            )[1]
    return result.reshape(len(h.n), -1)


def poloidal(
    folder, parent, output, order, part, parts, probe, source_rule, fine_radii, first_order=0
):
    """Load the new FACs onto the parent's radial magnetic trial."""
    pr = {}
    geo, _, training, gh = physical_current_sources(folder, pr)
    p, pm = read_arrays(parent, pr, keys=["degrees", "radii", "dr", "values"])
    assert gh == pm["geometry_sha256"]
    degree, panels, qr, _, _ = pm["rule"]
    coarse = np.array(pm["apex_edges"])
    fine, added, nearby, density = height_profiles(coarse)
    if first_order:
        if first_order != pm["order"] + 1 or not first_order <= order:
            raise ValueError(
                "The new longitude band must start just beyond the parent current order."
            )

        # Compute each U_i on its compact support. Subtract w only
        # after integration, to store the standard U_i-w coordinates.
        def density(u):
            return unit_apex_lobes(u, fine)

        signed = np.column_stack(
            (np.arange(first_order, order + 1), -np.arange(first_order, order + 1))
        ).ravel()
        profiles = density(np.array([INNER])).shape[1]
        coordinates = dict(
            profile=np.repeat(np.arange(profiles), len(signed)),
            signed_order=np.tile(signed, profiles),
        )
        n = profiles * len(signed)
    else:
        coordinates = dict(fine_profiles=added, coarse_profiles=nearby)
        n = len(added) * (2 * order + 1)
    cuts = [u for b in training[:5] for u in (b.apex - b.du, b.apex + b.du)]
    basis, r, dr = radial_trial(panels, np.r_[cuts, (fine if fine_radii else coarse)[1:-1]], qr)
    np.testing.assert_array_equal(basis(p["radii"]), p["values"])
    if not fine_radii:
        np.testing.assert_array_equal(r, p["radii"])
        np.testing.assert_array_equal(dr, p["dr"])
    h = SHBasis(degree, degree, legendre_method="scipy")
    ell = np.asarray(h.n)
    np.testing.assert_array_equal(ell, p["degrees"])
    norm = 4 * np.pi * ell * (ell + 1) / (2 * ell + 1)
    shells = np.array_split(np.arange(len(r)), parts)[part] if probe is None else np.array([probe])
    V = basis(r[shells])
    active = np.flatnonzero(np.any(V, axis=0))
    loads = np.zeros((len(active), len(ell), n))
    for j, i in enumerate(shells):
        F = poloidal_source(
            geo, h, r[i], fine, density, order, *source_rule, first_order=first_order
        )
        if first_order:
            band = F.reshape(len(ell), profiles, len(signed))
            band[:, 1:] -= band[:, :1]
        F *= (-dr[i] / (r[i] * norm))[:, None]
        for k in np.flatnonzero(V[j, active]):
            loads[k] += V[j, active[k]] * F
        if j % 4 == 0:
            print(f"Nested P work: part {part}, shell {j + 1}/{len(shells)}", flush=True)
    write_packet(
        output,
        dict(
            loads=loads, active=active, shells=shells, radii=r, dr=dr, degrees=ell, **coordinates
        ),
        dict(
            component="poloidal",
            geometry_sha256=gh,
            order=order,
            first_order=first_order,
            apex_edges=fine.tolist(),
            coarse_edges=coarse.tolist(),
            rule=pm["rule"],
            source_rule=source_rule,
            fine_radii=fine_radii,
            provenance=pr,
        ),
        source=__file__,
    )


def toroidal(folder, parent, output, order, part, parts, probe):
    """Integrate self, mutual and held-out work on the parent shells."""
    pr = {}
    geo, native, training, gh = physical_current_sources(folder, pr)
    full, _ = parent_cap_sources(folder, geo, native, pr)
    cap, cfg = full_trial(folder, 64)
    cap = CapFootprints(
        geo, cap.patches[: -len(cfg["held_out_paths"])], bands=cap.bands, transfers=cap.transfers
    )
    p, pm = read_arrays(parent, pr, keys=["radii", "weights", "labels"])
    model, sm = read_arrays(
        folder / "complete-apex-switch-20261125.npz", pr, keys=["old_indices", "paths"]
    )
    _, tm = read_arrays(folder / "crossed-apex-circuit-native-toroidal-20261125.npz", pr, keys=[])
    assert gh == pm["geometry_sha256"] == sm["geometry_sha256"] == tm["geometry_sha256"]
    coarse = np.asarray(sm["apex_edges"])
    np.testing.assert_array_equal(coarse, pm["apex_edges"])
    fine, added, nearby, density = height_profiles(coarse)
    right_edges = np.maximum(fine[added + 4], coarse[nearby + 4])
    rule = pm["rule"]
    phase, angular_norm = phase_indices(order, rule[1])
    n = len(added) * len(phase)
    raw = pm["old_count"] + len(p["labels"])
    count, cell = sm["longitude_count"], sm["column_cell"]
    patches = (len(coarse) - 2) * count + count - 1
    dv = 2 * np.pi / count
    angular = cell_fourier_moments(dv * np.arange(count), dv, rule[1], 0)[..., 0]
    endpoints = np.array(tm["endpoints"]).reshape(-1, 4)
    mu = np.stack(
        [cell_fourier_moments(np.array([v]), dv, rule[1], 0)[0, :, 0] for _, v, _, dv in endpoints]
    )
    self_work = np.zeros((n, n))
    cross = np.zeros((n, raw + patches))
    tests = np.zeros((len(model["paths"]), n))
    shells = np.arange(part, len(p["radii"]), parts) if probe is None else np.array([probe])
    for it, i in enumerate(shells):
        r, dr = p["radii"][i], p["weights"][i]
        src = shell_current_source(geo, full, r, rule)
        form = src.form
        form.factor()
        profiles = np.flatnonzero(r < right_edges)
        ix = (profiles[:, None] * len(phase) + np.arange(len(phase))).ravel()
        radial = _meridian_source_integrals(form, r, density, rule[-1], fine[1:-1])[:, profiles]
        # Each tensor-product load has just one nonzero Fourier phase.
        nodes, width = form.shape
        coefficient = np.arange(len(ix)).reshape(-1, len(phase))
        load = np.zeros((nodes, width, len(ix)))
        load[:, phase[None, :], coefficient] = radial[:, :, None] * angular_norm
        psi = form.solve(load)
        del load
        local = np.einsum("qvf,qi->fiv", psi[:, phase, :], radial, optimize=True) * angular_norm
        self_work[np.ix_(ix, ix)] += dr * local.reshape(len(ix), -1)
        field = psi.reshape(-1, len(ix))

        def mutual(F, field=field, dr=dr):
            # Compact/periodic test sources have many exact zeros.
            return dr * (csr_matrix(F.reshape(len(field), -1)).T @ field).T

        for col, F in parent_shell_loads(src, r, rule[-1], training, cap, coarse, pm["order"]):
            cross[np.ix_(ix, col)] += mutual(F)
        assert col[-1] + 1 == raw
        for col, F in local_shell_loads(form, r, coarse, angular, rule[-1], cell):
            cross[np.ix_(ix, raw + col)] += mutual(F)
        tests[:, ix] += mutual(toroidal_test_load(form, r, endpoints, mu, rule[-1])).T
        if it % 4 == 0:
            print(
                f"Nested T work: part {part}, shell {it + 1}/{len(shells)}, {len(ix)} active",
                flush=True,
            )
    keep = np.r_[model["old_indices"], raw + np.arange(patches)]
    write_packet(
        output,
        dict(
            self_work=self_work,
            mutual=cross[:, keep],
            test_cross=tests,
            shells=shells,
            radii=p["radii"],
            weights=p["weights"],
            paths=model["paths"],
            fine_profiles=added,
            coarse_profiles=nearby,
            parent_columns=keep,
        ),
        dict(
            component="toroidal",
            geometry_sha256=gh,
            apex_edges=fine.tolist(),
            order=order,
            coarse_edges=coarse.tolist(),
            rule=rule,
            provenance=pr,
        ),
        source=__file__,
    )


def nested_switch_load(
    src,
    r,
    q,
    training,
    cap,
    coarse,
    fine,
    density,
    angular,
    cell,
    idx,
    inherited,
    rates,
    stop,
    low,
    last,
):
    """Total radial current of the nested switch rates on one sphere."""
    form = src.form
    load = parent_and_cell_load(
        src, r, q, training, cap, coarse, low, inherited, angular, cell, rates[len(idx) :]
    )
    after_patches = len(idx) + (len(coarse) - 1) * len(angular) - 1
    load += height_shell_load(form, r, fine, density, low, q, rates[after_patches:stop])
    radial, phase = angular_band_factors(form, r, fine, low + 1, last, q)
    load[:, phase] += np.pi * np.einsum(
        "qp,pmd->qmd", radial, rates[stop:].reshape(radial.shape[1], len(phase), -1), optimize=True
    )
    return load


def current_work_rows(
    src, psi, r, q, training, cap, coarse, fine, density, angular, cell, idx, *, added_orders=None
):
    """Pair a shell field with all currents in physical order."""
    form = src.form
    k = psi.shape[-1]
    flat = psi.reshape(-1, k)
    dual = np.zeros((*form.shape, 2, k))
    dual[..., 0, :] = psi
    native = src.source_load.adjoint()(dual)
    raw = np.empty((max(idx) + 1, k))
    raw[:83], raw[173 : src.count + 90] = native[:83], native[83:]
    for cols, A in separated_shell_loads(form, r, q, training, cap, coarse, 64, src.count):
        raw[cols] = A.reshape(len(flat), -1).T @ flat
    count = len(angular)
    # Patches entirely below the sphere have zero work.
    patches = np.zeros(((len(coarse) - 1) * count - 1, k))
    for cols, A in local_shell_loads(form, r, coarse, angular, q, cell):
        patches[cols] = A.reshape(len(flat), -1).T @ flat
    phase, norm = phase_indices(64, (form.shape[1] - 1) // 2)
    radial = _meridian_source_integrals(form, r, density, q, fine[1:-1])
    extra = np.einsum("qi,qmf->imf", radial, psi[:, phase], optimize=True) * norm[None, :, None]
    rows = [raw[idx], patches, extra.reshape(-1, k)]
    if added_orders is not None:
        radial, phases = angular_band_factors(form, r, fine, *added_orders, q)
        work = np.pi * np.einsum("qi,qmf->imf", radial, psi[:, phases], optimize=True)
        rows.append(work.reshape(-1, k))
    return np.vstack(rows)


def shell_control(folder, solution, output, part, parts, *, field_order=None, drives=None):
    """Change one resolution of the toroidal field at a fixed rate.

    Without field_order, refine radial integration. With field_order,
    use the solve's own shells and change only the angular field
    space. Keep every physical volume and sheet current. Measure the
    circuit voltages, the rate Gram and the work on every current.
    This is an action on saved rates, not a re-solve.
    """
    pr = {}
    s, sm = read_arrays(solution, pr, keys=["rate", "old_indices"])
    d, dm = read_arrays(
        drives or folder / "complete-apex-voltage-diagnosis-20261125.npz",
        pr,
        keys=["drive", "paths"],
    )
    cfg, cm = read_arrays(
        folder / "crossed-apex-circuit-native-toroidal-20261125.npz", pr, keys=["paths"]
    )
    geo, native, training, gh = physical_current_sources(folder, pr)
    assert gh == sm["geometry_sha256"] == dm["geometry_sha256"] == cm["geometry_sha256"]
    if drives is not None:
        assert dm["solution_sha256"] == sm["sha256"]
    idx = s["old_indices"]
    nraw = max(idx) + 1
    coarse = np.asarray(sm["coarse_edges"] if "coarse_edges" in sm else sm["apex_edges"])
    fine, added, _, density = height_profiles(coarse)
    nnew = len(added) * 129
    count, cell = sm["longitude_count"], sm["column_cell"]
    nlocal = (len(coarse) - 2) * count + count - 1
    parent = len(idx) + nlocal
    X = s["rate"][-1, -1] @ d["drive"]
    ndrive = X.shape[1]
    raw = np.zeros((nraw, ndrive))
    raw[idx] = X[: len(idx)]
    local = X[len(idx) : parent]
    stable = "difference_work" in sm
    test_coordinates = X.copy()
    if stable:
        c, _ = read_arrays(Path(sm["difference_work"]["coordinates"]), pr)
        R, changed = c["change"], c["replaced"]
        rates, _ = read_arrays(solution, pr, keys=["difference_rate"])
        z = rates["difference_rate"][-1, -1] @ d["drive"]
        test_coordinates[:parent] -= R @ z
        test_coordinates[changed] = z
        old = np.zeros((nraw, len(changed)))
        old[idx] = R[: len(idx)]
        raw = np.column_stack((raw, old))
        local = np.column_stack((local, R[len(idx) :]))
    if field_order is None:
        edges = [a for b in training[:5] for a in (b.apex - b.du, b.apex + b.du)]
        rr, dw = gap_shell_quadrature(96, apex_edges=[*edges, *fine[1:-1]], min_panel_order=8)
        rule = [48, 64, 288, 10]
    else:
        ref, rm = read_arrays(
            folder / "bisected-apex-toroidal-work-20261125.npz", pr, keys=["radii", "weights"]
        )
        assert rm["geometry_sha256"] == gh and rm["apex_edges"] == sm["apex_edges"]
        rr, dw = ref["radii"], ref["weights"]
        rule = list(rm["rule"])
        if not rule[1] <= field_order < rule[2] / 2:
            raise ValueError(
                "The angular field must contain the currents and fit its sampling grid."
            )
        rule[1] = field_order
    ends = np.array(cm["endpoints"]).reshape(-1, 4)
    full, _ = parent_cap_sources(folder, geo, native, pr)
    cap, config = full_trial(folder, 64)
    cap = CapFootprints(
        geo,
        cap.patches[: -len(config["held_out_paths"])],
        bands=cap.bands,
        transfers=cap.transfers,
    )
    dv = 2 * np.pi / count
    angular = cell_fourier_moments(dv * np.arange(count), dv, rule[1], 0)[..., 0]
    mu = np.stack(
        [cell_fourier_moments(np.array([v]), w, rule[1], 0)[0, :, 0] for _, v, _, w in ends]
    )
    gram = np.zeros((ndrive, ndrive))
    action = np.zeros((parent + nnew, ndrive))
    observed = np.zeros((len(cfg["paths"]), ndrive))
    shells = np.arange(part, len(rr), parts)
    added_work = None
    if field_order is not None and field_order > rm["rule"][1]:
        first = rm["rule"][1] + 1
        nphase = 2 * (field_order - first + 1)
        added_work = np.zeros((len(fine) - 3, nphase, ndrive))
    for j, i in enumerate(shells):
        r, w = rr[i], dw[i]
        src = shell_current_source(geo, full, r, rule)
        form = src.form
        form.factor()
        joined = combined_parent_load(src, r, rule[-1], training, cap, coarse, 64, raw)
        for col, A in local_shell_loads(form, r, coarse, angular, rule[-1], cell):
            joined += A @ local[col]
        F = joined[..., :ndrive]
        if len(X) > parent:
            F += height_shell_load(form, r, fine, density, 64, rule[-1], X[parent:])
        psi = form.solve(F)
        if added_work is not None:
            radial, phase = angular_band_factors(form, r, fine, first, field_order, rule[-1])
            added_work += (
                w * np.pi * np.einsum("qp,qmd->pmd", radial, psi[:, phase], optimize=True)
            )
        flat = psi.reshape(-1, ndrive)
        gram += w * (F.reshape(flat.shape).T @ flat)
        observed += w * (
            toroidal_test_load(form, r, ends, mu, rule[-1]).reshape(len(flat), -1).T @ flat
        )
        rows = current_work_rows(
            src, psi, r, rule[-1], training, cap, coarse, fine, density, angular, cell, idx
        )
        if stable:
            rows[changed] = joined[..., ndrive:].reshape(-1, len(changed)).T @ flat
        action += w * rows
        if j % 16 == 0:
            print("Shell field action on fixed rates:", j + 1, "of", len(shells), flush=True)
    np.testing.assert_allclose(
        gram, test_coordinates.T @ action[: len(X)], rtol=1e-7, atol=2e-13 * np.max(abs(gram))
    )
    write_packet(
        output,
        dict(
            gram=gram,
            action=action,
            observed_V=sm["voltage_unit"] * observed,
            shells=shells,
            radii=rr,
            weights=dw,
            paths=cfg["paths"],
            drive=d["drive"],
            drive_paths=d["paths"],
            **(
                {"new_toroidal_work": added_work.reshape(-1, ndrive)}
                if added_work is not None
                else {}
            ),
        ),
        dict(
            scope=shell_control.__doc__,
            refinement="radial quadrature" if field_order is None else "angular field only",
            geometry_sha256=gh,
            coarse_edges=coarse.tolist(),
            apex_edges=fine.tolist(),
            rule=rule,
            solution_sha256=sm["sha256"],
            new_signed_orders=(
                np.column_stack(
                    (np.arange(first, field_order + 1), -np.arange(first, field_order + 1))
                )
                .ravel()
                .tolist()
                if added_work is not None
                else []
            ),
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "component",
        choices=["poloidal", "toroidal", "radial-control", "angular-control", "longitude-band"],
    )
    parser.add_argument("folder", type=Path)
    parser.add_argument("parent", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--order", type=int, default=64)
    parser.add_argument("--first-order", type=int)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--probe", type=int)
    parser.add_argument("--drives", type=Path, help="Fixed physical drives from this solved rate.")
    parser.add_argument("--source-rule", type=int, nargs=2, default=[14, 288])
    parser.add_argument(
        "--fine-radii", action="store_true", help="Split poloidal radial work at the new knots."
    )
    a = parser.parse_args()
    if not 0 <= a.part < a.parts:
        parser.error("Require 0 <= part < parts.")
    args = (a.folder, a.parent, a.output, a.order, a.part, a.parts, a.probe)
    if a.component in ("radial-control", "angular-control"):
        shell_control(
            a.folder,
            a.parent,
            a.output,
            a.part,
            a.parts,
            field_order=a.order if a.component == "angular-control" else None,
            drives=a.drives,
        )
    elif a.component == "longitude-band":
        if a.first_order is None:
            parser.error("Give the first and last new longitude orders.")
        poloidal(*args, a.source_rule, True, a.first_order)
    elif a.component == "poloidal":
        poloidal(*args, a.source_rule, a.fine_radii)
    else:
        toroidal(*args)
