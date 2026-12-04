"""Test both boundaries in the no-induction limit of ideal mapping.

Prescribe Phi=Br²Y on the upper sphere, pull it down the actual IGRF
caps, and take Phi=0 on the closed tubes. It is continuous at the
separating footprint. Integrate the two local surface gradients
against K and g, independently of the endpoint-voltage calculation.
For each current and each potential, upper and lower work cancel.
This is a manufactured mapped E, not a resistive steady solution.
"""

import argparse
from pathlib import Path

import numpy as np
from boundary_current import lower_current, upper_current
from cap_toroidal_observer import physical_current_pairings
from extend_longitude_potentials import write_packet
from grazing_current_solve import resolved_current_energy
from grazing_current_trials import full_trial
from kompe import SHBasis
from localized_cap_currents import CapFootprints
from longitude_current_shell_work import physical_current_sources
from regular_cap_enrichment import parent_cap_sources
from regular_cap_magnetic_work import closed_shell_loads
from scipy.linalg import cholesky, solve_triangular, svdvals
from scripts.tools.check_igrf_mapping import igrf_coefficients
from scripts.tools.check_igrf_source_solve import spherical_arrays
from scripts.tools.check_igrf_tube_field import tube_jacobian
from scripts.tools.observe_coupled_fields import INNER, OUTER, igrf_snapshot, read_arrays


def mapped_gradient_work(geo, form, upper):
    """Integrate grad(Phi) against surface gradients on actual rings."""
    main, c = igrf_coefficients()
    br = (main.n + 1) * OUTER ** (-main.n - 2) * c
    seed = SHBasis(8, 8, min_degree=0, legendre_method="scipy")
    rhs = np.zeros((*form.shape, len(seed.n)))
    v = 2 * np.pi * np.arange(form.weights.shape[1]) / form.weights.shape[1]
    for patch, (region, leg) in enumerate(form.charts):
        if region == "closed":
            continue
        ids = np.flatnonzero(form.patch == patch)
        for ii in np.array_split(ids, (len(ids) + 3) // 4):
            q = form.q[ii]
            a = q * np.pi / 2 if upper else 2 * np.arcsin(np.sqrt(q / 2))
            aq = np.full_like(q, np.pi / 2) if upper else 1 / np.sin(a)
            aa, vv = np.broadcast_arrays(a[:, None], v)
            x, J = tube_jacobian(geo["cap"], np.c_[aa.ravel(), vv.ravel(), np.zeros(aa.size)])
            X = x[:, leg]
            _, _, YB, GB = spherical_arrays(X, main)
            _, _, Y, G = spherical_arrays(X, seed)
            B = YB @ br
            grad = (
                B[:, None, None] ** 2 * G
                + 2 * (B[:, None] * (GB @ br))[:, :, None] * Y[:, None, :]
            ) / OUTER
            # Pull back the voltage covectors from the upper ends;
            # then raise them with the duals on the observed sphere.
            tangents = J[:, :2, leg].copy()
            tangents[:, 0] *= np.repeat(aq, len(v))[:, None]
            cov = np.einsum("pac,pcf->paf", tangents, grad).reshape(len(ii), len(v), 2, -1)
            field = np.einsum("qvac,qvaf->qvcf", form.dual[ii], cov)
            rhs += form.gradient_work(field, rings=ii)
    return rhs


def measure(folder, output, side, refined):
    """Check all physical FACs and sheets, independently on each end."""
    pr = {}
    geo, native, bundles, gh = physical_current_sources(folder, pr)
    full, _ = parent_cap_sources(folder, geo, native, pr)
    cap, settings = full_trial(folder, 24)
    cap = CapFootprints(
        geo,
        cap.patches[: -len(settings["held_out_paths"])],
        bands=cap.bands,
        transfers=cap.transfers,
    )
    upper = side == "upper"
    rule = [48, 48, 224, 10] if refined else [32, 40, 192, 8]
    if upper:
        src = upper_current(geo, full, rule, degree=7)
    else:
        cfg, _ = read_arrays(
            folder / "joined-boundary-refined-preparation-20261115.npz",
            pr,
            keys=[
                "trial_lower_interface_intervals",
                "trial_lower_closed_knots",
                "trial_lower_cap_knots",
            ],
        )
        src = lower_current(cfg, geo, full, igrf_snapshot(), rule, degree=7)
    form = src.form
    form.factor()
    tests = form.solve(mapped_gradient_work(geo, form, upper))
    closed = (
        (np.zeros((*form.shape, 90)),)
        if upper
        else closed_shell_loads(form, INNER, rule[-1], bundles)
    )
    local = cap.shell_load(form, OUTER if upper else INNER)
    work = src.sign * physical_current_pairings(src, tests, closed, local).T
    direct, meta = read_arrays(
        folder / "cap-trace-switch-fine-refined-q64-i128-L72-20261125.npz", pr, keys=["work"]
    )
    assert (
        gh == meta["geometry_sha256"]
        and settings["current_labels"] == meta["parent_labels"] + meta["added_labels"]
    )
    reference = direct["work"] if upper else -direct["work"]
    assert work.shape == reference.shape
    write_packet(
        output,
        dict(gradient_work=work, endpoint_work=reference),
        dict(
            scope=__doc__,
            side=side,
            rule=rule,
            geometry_sha256=gh,
            voltage_unit=meta["voltage_unit"],
            current_labels=settings["current_labels"],
            provenance=pr,
        ),
        source=__file__,
    )


def compare(folder, output):
    """Measure work per unit magnetic test and applied drive."""
    pr = {}
    ix, H = resolved_current_energy(folder, pr)
    a, m = read_arrays(
        folder / "cap-trace-switch-fine-refined-q64-i128-L72-20261125.npz",
        pr,
        keys=["rate", "work"],
    )
    drives, dm = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram"],
    )
    assert m["geometry_sha256"] == dm["geometry_sha256"]
    # The magnetic and imposed-electric norms use physical fields,
    # not raw coefficients of differently scaled trial functions.
    scale = np.sqrt(np.diag(H))
    C = cholesky(H / np.outer(scale, scale), lower=True)
    L = cholesky(drives["physical_drive_gram"], lower=True)
    rate = solve_triangular(L, a["rate"][-1, ix].T, lower=True).T

    def work_norms(work):
        W = solve_triangular(L, work[ix].T, lower=True).T
        dual = solve_triangular(C, W / scale[:, None], lower=True)
        return np.array([svdvals(dual)[0], svdvals(rate.T @ W)[0]])

    scale_work = work_norms(a["work"])
    errors = []
    rules = []
    for stage in ("coarse", "refined"):
        work = []
        for side, sign in (("lower", -1), ("upper", 1)):
            fields, meta = read_arrays(
                folder / f"cap-trace-boundary-work-{side}-{stage}-20261125.npz",
                pr,
                keys=["gradient_work", "endpoint_work"],
            )
            assert meta["geometry_sha256"] == m["geometry_sha256"] and meta["side"] == side
            np.testing.assert_array_equal(fields["endpoint_work"], sign * a["work"])
            work.append(fields["gradient_work"])
        lower, upper = work
        rules.append(meta["rule"])
        errors.append(
            [
                work_norms(W) / scale_work
                for W in (lower + a["work"], upper - a["work"], lower + upper)
            ]
        )
    errors = np.array(errors)
    write_packet(
        output,
        dict(relative_work=errors),
        dict(
            scope=__doc__,
            rules=rules,
            geometry_sha256=m["geometry_sha256"],
            boundaries=[
                "lower minus endpoint work",
                "upper minus endpoint work",
                "two-boundary sum",
            ],
            norms=["all unit-H magnetic currents", "physical switch rates from unit drives"],
            relative_work=errors.tolist(),
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "output"):
        p.add_argument(key, type=Path)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--side", choices=["lower", "upper"])
    group.add_argument("--compare", action="store_true")
    p.add_argument("--refined", action="store_true")
    args = p.parse_args()
    if args.compare:
        compare(args.folder, args.output)
    else:
        measure(args.folder, args.output, args.side, args.refined)
