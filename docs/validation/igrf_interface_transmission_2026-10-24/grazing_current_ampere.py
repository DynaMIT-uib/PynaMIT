"""Check the resolved radial curl of the same magnetic rate.

With b_T = -n × grad_S chi, int Y curl_S b_T dA equals
l(l+1)/r² int Y chi dA. Compare this magnetic measurement to
int Y j_r dA from independently integrated physical FACs and sheets.
The tests are geographic harmonics, not the joined-shell trial.
"""

import argparse
from pathlib import Path

import numpy as np
from cap_toroidal_observer import physical_current_pairings
from experiments.igrf.current_harmonics import shell_current_operator
from extend_longitude_potentials import write_packet
from grazing_current_trials import full_trial
from kompe import SHBasis
from longitude_current_shell_work import physical_current_sources
from regular_cap_enrichment import parent_cap_sources
from regular_cap_magnetic_work import closed_shell_loads
from regular_cap_weak_faraday import closed_rate_moments
from scripts.tools.check_igrf_boundary_field import current_flux_density
from scripts.tools.check_igrf_mapping import igrf_coefficients
from scripts.tools.check_igrf_source_solve import spherical_arrays
from scripts.tools.check_igrf_spectral_energy import source_synthesis
from scripts.tools.check_igrf_tube_field import tube_jacobian, tube_radial_jacobian, tube_radius
from scripts.tools.observe_coupled_fields import INNER, OUTER, read_arrays
from scripts.tools.observe_interior_current_loops import shell_contour
from scripts.tools.observe_native_toroidal_electric import shell_potential_gradient
from shell_current import shell_current_source


def measure(folder, output):
    """Measure resolved current on three interior spheres."""
    pr = {}
    geo, native, bundles, gh = physical_current_sources(folder, pr)
    full, _ = parent_cap_sources(folder, geo, native, pr)
    h = SHBasis(8, 8, legendre_method="scipy")
    ell = np.asarray(h.n)
    omega = 4 * np.pi / (2 * ell + 1)
    N = ell * (ell + 1)
    identity = np.eye(len(ell))
    radii = [1.08, 1.30, 1.49]
    rules = [[36, 40, 192, 8], [48, 48, 224, 10]]
    source_orders = [32, 64]
    polygons = [full_trial(folder, q) for q in source_orders]
    cap, settings = polygons[-1]
    end = full["count"] + 90 + settings["train"]
    source, magnetic, gauge = [], [], []
    for r in radii:
        area = r * r * omega
        direct = []
        for (cells, _), q in zip(polygons, source_orders, strict=True):
            op, _ = shell_current_operator(
                geo, h, r, full, order=q, longitudes=4 * q, method="ducc"
            )
            native_j = np.column_stack(
                [op(np.eye(full["count"])[:, j : j + 12])[0] for j in range(0, full["count"], 12)]
            )
            closed_j, _ = closed_rate_moments(geo, h, r, np.eye(90), bundles, q // 4 + 2, 4 * q, q)
            local_j, _ = cells.shell_harmonics(h, r)
            direct.append(
                np.column_stack((native_j[:, :83], closed_j, native_j[:, 83:], local_j))[:, :end]
            )
        source.append(direct)
        field, cmean = [], []
        for rule in rules:
            src = shell_current_source(geo, full, r, rule)
            form = src.form
            form.factor()
            closed = closed_shell_loads(form, r, rule[-1], bundles)
            local = cap.shell_load(form, r)
            rows, mean = [], []
            for j in range(0, len(ell), 8):
                sl = slice(j, min(j + 8, len(ell)))
                Y = source_synthesis(form.normal.reshape(-1, 3), h, identity[:, sl], method="ducc")
                Y = Y.reshape(*form.weights.shape, -1)
                weighted = Y * form.weights[..., None]
                mean.extend(np.sum(weighted, axis=(0, 1)) / (4 * np.pi * r * r))
                test = form.flux_work(weighted) * (N[sl] / r**2)
                psi = form.solve(test)
                rows.append(
                    physical_current_pairings(src, psi, closed, local)[:, :end] / area[sl, None]
                )
            field.append(np.vstack(rows))
            cmean.append(mean)
        magnetic.append(field)
        gauge.append(cmean)
        print("Ampere current and two magnetic rules at r =", r, flush=True)
    write_packet(
        output,
        dict(
            source_jr=source,
            magnetic_jr=magnetic,
            test_surface_mean=gauge,
            degrees=ell,
            orders=h.m,
            omega=omega,
        ),
        dict(
            scope=__doc__,
            geometry_sha256=gh,
            radii=radii,
            magnetic_rules=rules,
            source_orders=source_orders,
            current_labels=settings["current_labels"],
            provenance=pr,
        ),
        source=__file__,
    )


def mapped_volume_current(folder, output):
    """Compare transported dI dx/dr to independently evaluated α B₀."""
    pr = {}
    geo, _, _, gh = physical_current_sources(folder, pr)
    h = SHBasis(4, 4, min_degree=0, legendre_method="scipy")
    main, coeff = igrf_coefficients()
    radii = [INNER, 1.08, 1.30, 1.49, OUTER]
    orders = [32, 64]
    transported, difference = [], []
    for q in orders:
        cap, settings = full_trial(folder, q)
        patches = cap.patches[: -len(settings["held_out_paths"])]
        measured, errors = [], []
        for r in radii:
            ref, delta = [], []
            c = (r ** (-main.n - 2) * coeff)[:, None]
            for leg, a, v, w in patches:
                linear = -tube_radius("cap", a, 0)[1]
                quadratic = OUTER - INNER - linear
                f = 2 * (OUTER - r) / (linear + np.sqrt(linear**2 + 4 * quadratic * (OUTER - r)))
                x, J = tube_jacobian(cap.geometry, np.c_[a, v, f])
                x, J = x[:, leg], J[:, :, leg]
                normal = x / np.linalg.norm(x, axis=1)[:, None]
                dr = tube_radial_jacobian("cap", a, f)
                tangent = J[:, 2] / dr[:, 2, None]
                # The spherical area element uses derivatives at fixed
                # r, not at fixed field-line fraction f.
                xa = J[:, 0] - tangent * dr[:, :1]
                area = np.linalg.norm(np.cross(xa, J[:, 1]), axis=1)
                flux = current_flux_density(
                    cap.geometry["boundaries"][INNER],
                    a,
                    v,
                    radial_degree=0,
                    longitude_degree=0,
                    cap_profile="bounded",
                )[:, 0]
                br = source_synthesis(x, main, (main.n + 1)[:, None] * c, method="ducc")
                b = (
                    normal * br
                    + source_synthesis(
                        x, main, np.stack((-c, np.zeros_like(c))), vector=True, method="ducc"
                    )[..., 0]
                )
                # dI is signed radially outward on either leg. The
                # flux coordinate supplies |dΨ|; IGRF supplies B₀.
                along_b = b * ((1 - 2 * leg) * area / flux)[:, None]
                true_j = np.c_[np.ones(len(a)), tangent]
                error = np.c_[np.sum(normal * along_b, axis=1) - 1, along_b - tangent]
                Y = spherical_arrays(x, h, include_gradient=False)[2]
                ref.append(np.stack([Y.T @ (w * u[:, None]) for u in true_j.T]))
                delta.append(np.stack([Y.T @ (w * u[:, None]) for u in error.T]))
            measured.append(cap.balanced(np.concatenate(ref, axis=-1)))
            errors.append(cap.balanced(np.concatenate(delta, axis=-1)))
            print("Independent α B₀: order", q, "radius", r, flush=True)
        transported.append(measured)
        difference.append(errors)
    write_packet(
        output,
        dict(transported=transported, difference=difference, degree=h.n, order=h.m),
        dict(
            scope=mapped_volume_current.__doc__,
            geometry_sha256=gh,
            radii=radii,
            source_orders=orders,
            components=["radial", "x", "y", "z"],
            current_labels=settings["current_labels"],
            provenance=pr,
        ),
        source=__file__,
    )


def sheet_enclosures(folder, output):
    """Test line-sheet current by circulation around finite patches."""
    pr = {}
    geo, native, _, gh = physical_current_sources(folder, pr)
    old, m = read_arrays(
        folder / "complete-volume-ampere-enclosures-k48-m48-20261119.npz",
        pr,
        keys=["transported_sheet", "transported_FAC"],
    )
    assert gh == m["geometry_sha256"]
    full, _ = parent_cap_sources(folder, geo, native, pr)
    start = 3 * (native["degree"] + 1) * (2 * native["m"] + 1)
    np.testing.assert_array_equal(full["regular"][start:, 83:], 0)
    isolated = np.zeros_like(native["regular"])
    isolated[start:] = native["regular"][start:]
    paired = dict(
        native,
        regular=np.column_stack((native["regular"], isolated)),
        logarithmic=np.column_stack((native["logarithmic"], np.zeros_like(native["logarithmic"]))),
    )
    rules = [[36, 40, 192, 8], [48, 48, 224, 10]]
    paths = m["path_settings"]
    measured = np.zeros((len(rules), len(paths), 166))
    lengths = np.zeros((len(rules), len(paths)))
    area_fraction = np.zeros_like(lengths)
    total = np.zeros((len(rules), len(m["radii"]), 166))
    for i, rule in enumerate(rules):
        for k, r in enumerate(m["radii"]):
            src = shell_current_source(geo, paired, r, rule)
            form = src.form
            form.factor()
            psi = form.solve(src.source_load(np.eye(166))[..., 0, :])
            total[i, k] = src.net_source[0]
            knots = np.unique(form.bases[form.charts.index(("closed", 0))].t)
            for j, p in enumerate(paths):
                if p["radius"] != r:
                    continue
                x, dl, uv, w = shell_contour(
                    geo, r, p["leg"], p["apex"], p["longitude"], knots, p["edge_order"]
                )
                grad = shell_potential_gradient(form, psi, r, uv)
                measured[i, j] = np.einsum("pa,pak->k", w, grad)
                lengths[i, j] = np.linalg.norm(dl, axis=1).sum()
                # Signed solid angle of the contour, computed without
                # the source or the Poisson solution. A sheet alone
                # can have net current Q: a spherical Poisson inverse
                # represents j_sheet - Q/area. The physical volume
                # return has the opposite mean. Do not compare the
                # isolated field directly with an unbalanced line.
                n = x / r
                pole = np.mean(n, axis=0)
                pole /= np.linalg.norm(pole)
                solid = np.sum(np.einsum("pc,pc->p", np.cross(pole, n), dl / r) / (1 + n @ pole))
                area_fraction[i, j] = solid * r * r / src.area
            print("Magnetic sheet contribution on finite enclosures:", rule[:2], r, flush=True)
    # The comparison is with an independently integrated line measure
    # on these same paths. The poloidal field is a surface gradient
    # and contributes no net circulation on a closed spherical contour.
    write_packet(
        output,
        dict(
            full_circulation=measured[:, :, :83],
            sheet_circulation=measured[:, :, 83:],
            sheet_current=old["transported_sheet"][:, :83],
            volume_current=old["transported_FAC"][:, :83],
            net_native_current=total[:, :, :83],
            net_sheet_current=total[:, :, 83:],
            signed_area_fraction=area_fraction,
            lengths=lengths,
        ),
        dict(
            scope=sheet_enclosures.__doc__,
            geometry_sha256=gh,
            paths=paths,
            radii=m["radii"],
            rules=rules,
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "output"):
        p.add_argument(key, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--mapped-volume", action="store_true")
    mode.add_argument("--sheet-enclosures", action="store_true")
    args = p.parse_args()
    if args.mapped_volume:
        mapped_volume_current(args.folder, args.output)
    elif args.sheet_enclosures:
        sheet_enclosures(args.folder, args.output)
    else:
        measure(args.folder, args.output)
