"""Solve the complete fixed-normal magnetic response to upper voltages.

At switch-on a smooth gradient drive has zero surface curl. The lower
electric field has not changed. Thus both normal *rate increments* are
zero, but the volume and sheet currents can change. Solve H0 jdot=-f
with f=-integral Phi jr dS. Compare the magnetic flux rate on physical
circuits with the directly imposed endpoint voltage. No circuit enters
the mass, the loads, or the choice of current trial.
"""

import argparse
from pathlib import Path

import numpy as np
from extend_longitude_potentials import write_packet
from kompe import SHBasis
from longitude_current_shell_work import physical_current_sources
from longitude_trajectory_fields import baseline_current_normals
from native_ribbon_flux_check import integrated_flux
from scipy.linalg import cholesky, eigh, eigvalsh, qr, solve, solve_triangular, svdvals
from scripts.tools.boundary_flux_response import split_normal_mass
from scripts.tools.check_igrf_mapping import igrf_coefficients
from scripts.tools.check_igrf_source_solve import spherical_arrays
from scripts.tools.check_igrf_spectral_energy import source_synthesis
from scripts.tools.check_igrf_tube_field import tube_jacobian
from scripts.tools.observe_coupled_fields import OUTER, read_arrays
from scripts.tools.observe_ribbon_normal_lift import normal_flux_moments
from unrestricted_boundary_rate import extend_zero_normal_mass, zero_normal_current_indices


def parent_fields(folder, tag, geo_sha, pr):
    """Retained mass, normal lift and physical flux on 17 circuits."""

    def packet(stem, keys, day=19):
        a, m = read_arrays(folder / (stem + f"-202611{day}.npz"), pr, keys=keys)
        assert m["geometry_sha256"] == geo_sha
        return a, m

    def read(stem, keys):
        return packet(stem, keys)[0]

    prefix = "periodic-FAC-m9-16"
    s, sm = packet(
        f"{prefix}-coupled-{tag}-fine",
        ["old_current_ids", "added_current_ids", "parent_retained", "mass"],
    )
    ids = np.r_[s["old_current_ids"], s["added_current_ids"]]
    obs, om = packet(f"{prefix}-independent-ribbons-{tag}-fine", ["q64_flux_Wb"])
    assert om["trajectory_sha256"] == sm["sha256"]
    unit = sm["units"]["magnetic_scale_T"] * sm["units"]["reference_radius_m"] ** 2
    Y = SHBasis(192, 192, legendre_method="scipy")
    ell, m = np.asarray(Y.n), np.asarray(Y.m)
    N = baseline_current_normals(read, ell, m)
    bank, bank_meta = packet("full-mass-closed-longitude-switch-" + tag, ["B192_remaining_mass"])
    H = bank["B192_remaining_mass"]
    t = read("all-103-physical-toroidal-current-fields-" + bank_meta["rule"], ["full_toroidal"])[
        "full_toroidal"
    ]
    p = read(
        "longitude-current-poloidal-energy-and-compact-flux-L192-q288",
        ["zero_normal_mutual", "zero_normal_self"],
    )
    cross = H[103:, :103] - p["zero_normal_mutual"].sum(0)
    T = np.block([[t, cross.T], [cross, H[103:, 103:] - p["zero_normal_self"].sum(0)]])
    for pre, stem in (
        ("local-8x32", "poloidal-energy-and-ribbon-flux-L192"),
        ("global-meridional-3x3", "poloidal-work"),
        (prefix, "poloidal-work"),
    ):
        pol = read(
            f"{pre}-{stem}-fine", ["zero_normal_self", "zero_normal_mutual", "normal", "orders"]
        )
        np.testing.assert_array_equal(m, pol["orders"])
        tor = read(f"{pre}-native-shell-work-{tag}", ["self_work", "mutual"])
        H = extend_zero_normal_mass(H, tor, pol)
        T = np.block([[T, tor["mutual"].T], [tor["mutual"], tor["self_work"]]])
        N = np.concatenate((N, pol["normal"]), axis=-1)
    # Independently remove the physical normal-field energy from the
    # original full magnetic Gram. Retain the directly assembled H0.
    projected, c = split_normal_mass(ell, s["mass"][np.ix_(ids, ids)], N)
    solid, im = packet(
        "coupled-solid-potential-ribbon-moments-L256", ["degrees", "orders", "rule_192"], 18
    )
    paths = om["paths"][:12]
    assert im["paths"] == paths
    keep = solid["degrees"] <= 192
    np.testing.assert_array_equal(solid["orders"][keep], m)
    normal_flux = normal_flux_moments(ell, solid["rule_192"][:, 0][:, :, keep]).reshape(12, -1)
    thin = obs["q64_flux_Wb"][:12, ids] / unit - normal_flux @ N.reshape(-1, len(ids))
    first = read("full-103-native-toroidal-flux-on-the-original-twelve-k48-rad80", ["flux"])[
        "flux"
    ]
    sharp = [first]
    for stem in (
        "longitude-current-twelve-curved-ribbon-flux-q64",
        "local-8x32-twelve-independent-ribbon-flux-q64",
        "global-meridional-3x3-twelve-ribbon-flux-q64-fine",
        prefix + "-twelve-ribbon-flux-q64-fine",
    ):
        a, am = packet(stem, ["flux"])
        assert am["paths"] == paths
        sharp.append(a["flux"][:, 1].sum(0))
    thin -= np.column_stack(sharp)
    # The original 103-field lower return uses its measured native
    # trace, not just its finite harmonic continuation.
    finite = read(
        "five-closed-circuits-zero-normal-poloidal-r36-q40", ["zero_normal_flux_by_degree"]
    )["zero_normal_flux_by_degree"].sum(1)
    finite[:, :103] += read(
        "five-finite-ribbons-and-unrestricted-normal-rates-all-24-histories-L640",
        ["native_correction"],
    )["native_correction"]
    for pre in ("global-meridional-3x3", prefix):
        p = read(pre + "-finite-poloidal-flux-fine", ["zero_normal_flux_by_degree"])
        finite = np.column_stack((finite, p["zero_normal_flux_by_degree"].sum(1)))
    base, bm = packet(
        "native-toroidal-twelve-thin-five-finite-on-saved-histories",
        ["k32-m32_flux", "k48-m48_flux"],
    )
    _, record = packet(prefix + "-native-toroidal-ribbons-k48-m48-fine", [])
    F = []
    for rule in ("k32-m32", "k48-m48"):
        (manifest,) = [
            Path(k)
            for k in record["provenance"]
            if "periodic-native-ribbons-" + rule + "-" in k and k.endswith("lane-0.json")
        ]
        trace, extension, _, _ = integrated_flux(manifest.parent, pr)
        assert (
            trace["paths"] == paths
            and trace["bundles"] == record["bundles"]
            and trace["geometry_sha256"] == geo_sha
        )
        initial = base[rule + "_flux"]
        np.testing.assert_allclose(extension[:, :2], initial[:, 103:105], rtol=2e-9, atol=2e-12)
        F.append(np.vstack((thin, finite)) + np.column_stack((initial, extension[:, 2:])))
    return dict(
        mass=H,
        toroidal=T,
        projected_mass=projected,
        normal_work=c,
        flux=np.stack(F),
        poloidal_flux=np.vstack((thin, finite)),
        current_ids=ids,
        retained=np.r_[s["parent_retained"], s["added_current_ids"]],
        paths=paths,
        bundles=record["bundles"],
        history=sm,
    )


def voltage_family(geo, paths, seed):
    """Exact arc voltages for Phi=B_r² Y at the upper endpoints."""
    arc = np.zeros((len(paths) + 5, len(seed.n)))
    main, coeff = igrf_coefficients()
    br = ((main.n + 1) * OUTER ** (-main.n - 2) * coeff)[:, None]
    for i, (region, leg, _, _, ub, vb) in enumerate(paths):
        if region == "cap":
            a = np.arcsin(np.sqrt(1 - OUTER / np.asarray(ub)))
            x = tube_jacobian(geo["cap"], np.column_stack((a, vb, [0, 0])))[0][:, leg]
            v = (
                source_synthesis(x, main, br, method="direct") ** 2
                * spherical_arrays(x, seed, include_gradient=False)[2]
            )
            arc[i] = v[0] - v[1]
    return arc


def compare(folder, tag, source, output, common):
    """Re-solve nested current trials and examine withheld fluxes."""
    pr = {}
    geo, native, _, gh = physical_current_sources(folder, pr)
    old = parent_fields(folder, tag, gh, pr)
    H0, F, ids = old["mass"], old["flux"], old["current_ids"]
    paths, bundles, sm = old["paths"], old["bundles"], old["history"]
    parent = zero_normal_current_indices(native, ids, old["retained"])
    points = np.array([p[0] == "cap" for p in paths] + [False] * len(bundles))

    def packet(stem, keys=None):
        a, m = read_arrays(folder / (stem + "-20261119.npz"), pr, keys=keys)
        assert m["geometry_sha256"] == gh
        return a, m

    tor, tm = packet("regular-open-cap-integrated-toroidal-" + source)
    joint, jm = read_arrays(
        common, pr, keys=["all_current_gram", "all_circuit_flux", "source_labels"]
    )
    pol, pm = packet(
        "regular-open-cap-poloidal-work-" + source,
        ["zero_normal_self", "zero_normal_mutual", "source_self", "source_mutual"],
    )
    flux, fm = packet("regular-open-cap-perimeters-" + source)
    assert tm["paths"] == fm["paths"] == paths and tm["bundles"] == fm["bundles"] == bundles
    assert (
        jm["geometry_sha256"] == gh
        and jm["current_coverage_sha256"] == tm["current_coverage_sha256"]
    )
    assert jm["paths"] == paths and jm["bundles"] == bundles
    labels = tor["source_labels"]
    np.testing.assert_array_equal(labels, flux["source_labels"])
    np.testing.assert_array_equal(labels, joint["source_labels"])
    current, cm = packet(
        "regular-open-cap-current-coverage", ["upper_and_lower_work", "labels_leg_p_phase"]
    )
    tests, nm = packet(
        "smooth-upper-gradient-current-coverage-k64-m80",
        [
            "raw_current_load",
            "selected_seed",
            "physical_drive_gram",
            "arc_V",
            "selected_magnetic_load",
        ],
    )
    assert tm["current_coverage_sha256"] == cm["sha256"] and cm["coverage_sha256"] == nm["sha256"]
    group = current["labels_leg_p_phase"]
    match = (group[:, 1] <= 2) & (group[:, 2] <= 6)
    np.testing.assert_array_equal(labels, group[match])
    cross, own = pol["zero_normal_mutual"].sum(0), pol["zero_normal_self"].sum(0)
    P = np.block([[H0 - old["toroidal"], cross.T], [cross, own]])
    T = joint["all_current_gram"]
    H = P + T
    Fp = np.column_stack(
        (old["poloidal_flux"], np.vstack((flux["sharp_poloidal"], flux["finite_poloidal"])))
    )
    Fnew = Fp + joint["all_circuit_flux"]
    # Diagnose the former assembly on its own worst magnetic direction;
    # never repair eigenvalues or remove a nearly cancelling current.
    m = tor["parent_mutual"]
    mixed = np.block([[old["toroidal"], m], [m.T, tor["self_work"]]])
    active = np.r_[parent, len(H0) + np.arange(len(labels))]
    ix = np.ix_(active, active)
    scale = np.sqrt(H.diagonal()[active])
    outer = np.outer(scale, scale)
    values, V = eigh(((P + mixed)[ix] + (P + mixed)[ix].T) / (2 * outer))
    witness = np.zeros(len(H))
    witness[active] = V[:, 0] / scale
    energy_check = dict(
        mixed_minimum_scaled=float(values[0]),
        mixed_negative_count=int(sum(values < 0)),
        old_toroidal_on_worst=float(witness @ mixed @ witness),
        poloidal_on_worst=float(witness @ P @ witness),
        common_toroidal_on_worst=float(witness @ T @ witness),
        common_total_on_worst=float(witness @ H @ witness),
    )
    load = np.zeros((len(H), tests["physical_drive_gram"].shape[0]))
    load[:83] = tests["raw_current_load"][-1, 0]
    load[len(H0) :] = current["upper_and_lower_work"][0, match]
    seed = SHBasis(8, 8, min_degree=0, legendre_method="scipy")
    arc = voltage_family(geo, paths, seed)
    rs = sm["units"]["reference_radius_m"]
    B = sm["units"]["magnetic_scale_T"]
    strength = nm["RMS_step_mV_per_m"] * 1e-3 / (B * rs)
    unit = strength * B * rs**2
    selected = tests["selected_seed"]
    np.testing.assert_allclose(unit * arc[:12] @ selected, tests["arc_V"][:12], atol=2e-7)
    R = cholesky(tests["physical_drive_gram"])
    rows = []
    data = {}
    for p, m in ((-1, 0), (0, 1), (1, 2), (2, 2), (2, 3)):
        new = np.flatnonzero((labels[:, 1] <= p) & (labels[:, 2] <= 2 * m))
        active = np.r_[parent, len(H0) + new]
        h = H[np.ix_(active, active)]
        scale = np.sqrt(h.diagonal())
        h = h / np.outer(scale, scale)
        eig = eigvalsh((h + h.T) / 2)
        if eig[0] <= 0:
            raise ArithmeticError(
                f"Magnetic energy is not positive in the physical trial: {eig[0]}"
            )
        rhs = -load[active] / scale[:, None]
        j = np.zeros_like(load)
        j[active] = solve(h, rhs, assume_a="gen") / scale[:, None]
        magnetic = unit * Fnew @ j
        balance = unit * arc + magnetic
        physical = balance @ selected
        whitened = solve_triangular(R.T, balance.T, lower=True).T
        key = f"p{p}m{m}"
        rows.append(
            dict(
                added=len(new),
                radial_degree=p,
                longitude_order=m,
                minimum_scaled_energy=float(eig[0]),
                maximum_scaled_energy=float(eig[-1]),
                current_equation_relative=float(
                    np.linalg.norm(h @ (scale[:, None] * j[active]) - rhs) / np.linalg.norm(rhs)
                ),
                cap_manufactured_RMS_V=np.sqrt(np.mean(physical[points] ** 2, axis=0)).tolist(),
                closed_sharp_manufactured_RMS_V=np.sqrt(
                    np.mean(physical[:12][~points[:12]] ** 2, axis=0)
                ).tolist(),
                finite_manufactured_RMS_V=np.sqrt(np.mean(physical[12:] ** 2, axis=0)).tolist(),
                worst_unit_drive_cap_RMS_V=float(
                    svdvals(whitened[points])[0] / np.sqrt(points.sum())
                ),
                old_toroidal_rule_max_shift_V=float(
                    np.max(abs(unit * (F[0] - F[1]) @ j[: len(H0)] @ selected))
                ),
                new_toroidal_SH_max_shift_V=float(
                    np.max(
                        abs(
                            unit
                            * (flux["sharp_harmonic_toroidal"] - tor["sharp_flux"])
                            @ j[len(H0) :]
                            @ selected
                        )
                    )
                ),
            )
        )
        data[key + "_current_rate"] = strength * j
        data[key + "_magnetic_V"] = magnetic
        data[key + "_electric_plus_magnetic_V"] = balance
        print(rows[-1], flush=True)
    h = H0[np.ix_(parent, parent)]
    scale = np.sqrt(np.outer(h.diagonal(), h.diagonal()))
    # Quantify the effect on the OLD rigid-rotation normal-rate control.
    rot, rm = packet(
        "periodic-FAC-m9-16-three-rotations-exact-normal-" + tag,
        ["restored_current_rate", "axes_xyz_load", "required_normal"],
    )
    assert rm["trajectory_sha256"] == sm["sha256"]
    rhs = -(sm["drive_scale"] - 1) * rot["axes_xyz_load"][ids] - old["normal_work"] @ rot[
        "required_normal"
    ].reshape(-1, 3)
    j = np.zeros_like(rhs)
    sc = np.sqrt(h.diagonal())
    j[parent] = solve(h / scale, rhs[parent] / sc[:, None]) / sc[:, None]
    shift = B * rs**2 * (F[1] @ (j - rot["restored_current_rate"]))
    data.update(
        full_mass=H,
        toroidal_mass=T,
        poloidal_mass=P,
        mixed_grid_witness=witness,
        source_work=load,
        flux=Fnew,
        arc_V=unit * arc,
        selected_seed=selected,
        parent_physical=parent,
        source_labels=labels,
        old_rotation_change_V=shift,
    )
    write_packet(
        output,
        data,
        dict(
            scope=__doc__,
            geometry_sha256=gh,
            parent_trajectory_sha256=sm["sha256"],
            source_rule=source,
            parent_tag=tag,
            paths=paths,
            bundles=bundles,
            rows=rows,
            energy_check=energy_check,
            manufactured_RMS_input_mV_per_m=nm["RMS_step_mV_per_m"],
            removed_parent_source_columns=np.setdiff1d(np.arange(len(H0)), parent).tolist(),
            independently_split_parent_mass_relative=float(
                np.linalg.norm((old["projected_mass"][np.ix_(parent, parent)] - h) / scale)
                / np.linalg.norm(h / scale)
            ),
            old_rotation_max_shift_mV=float(1e3 * np.max(abs(shift))),
            provenance=pr,
        ),
        source=__file__,
    )


def common_cap_coordinates(labels):
    """Drop only the polynomial intersection with the 29 broad FACs.

    Per cap and phase through m=2 the old envelopes span
    q²(1-q)² P2; the new ones span q Pp. For p=3,4,5 the overlap
    before charge balance has 10(p-2) dimensions. Neutrality removes
    one. Keep the order-three axisymmetric coefficient on cap zero:
    its sole overlapping quartic has strictly nonzero net current.
    """
    leg, p, phase = np.asarray(labels).T
    return (p < 3) | (phase > 4) | ((leg == 0) & (p == 3) & (phase == 0))


def enrich(
    folder, parent, toroidal, poloidal, output, added=None, common_poloidal=None, cap_trial=None
):
    """Add a nested smooth current space; re-solve all current rows."""
    pr = {}
    old, om = read_arrays(
        parent,
        pr,
        keys=[
            "toroidal_mass",
            "poloidal_mass",
            "flux",
            "source_work",
            "arc_V",
            "selected_seed",
            "parent_physical",
            "p2m3_current_rate",
            "source_labels",
        ],
    )
    tor, tm = read_arrays(
        toroidal, pr, keys=["all_current_gram", "all_circuit_flux", "source_labels"]
    )
    pol, pm = read_arrays(
        poloidal, pr, keys=["poloidal", "spectral_toroidal", "source_work", "poloidal_flux"]
    )
    drive, dm = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram"],
    )
    _, hm = read_arrays(
        folder / "periodic-FAC-m9-16-coupled-k64-m80-fine-20261119.npz", pr, keys=[]
    )
    assert all(m["geometry_sha256"] == om["geometry_sha256"] for m in (dm, hm, tm, pm))
    assert pm["reference_sha256"] == tm["additional_probes_sha256"]
    assert (
        pm["paths"] == tm["paths"] == om["paths"]
        and pm["bundles"] == tm["bundles"] == om["bundles"]
    )
    np.testing.assert_array_equal(tor["source_labels"], old["source_labels"])
    n = len(old["source_work"])
    available = len(tor["all_current_gram"]) - n
    count = available if added is None else added
    if not 0 <= count <= available or (count == 0 and common_poloidal is None):
        raise ValueError("Requested currents are outside the prepared trial.")
    end = n + count
    T = tor["all_current_gram"][:end, :end]
    np.testing.assert_allclose(T[:n, :n], old["toroidal_mass"], rtol=2e-12, atol=2e-14)
    cross = pol["poloidal"][:count, :n]
    own = pol["poloidal"][:count, n:end]
    P = np.block([[old["poloidal_mass"], cross.T], [cross, (own + own.T) / 2]])
    if common_poloidal is not None:
        radial, gm = read_arrays(common_poloidal, pr, keys=["energy", "flux"])
        assert (
            gm["trial_sha256"] == tm["additional_probes_sha256"]
            and gm["geometry_sha256"] == pm["geometry_sha256"]
        )
        assert gm["paths"] == pm["paths"] and gm["bundles"] == pm["bundles"]
        mixed = P
        P = radial["energy"][:end, :end]
    H = P + T
    load = np.vstack((old["source_work"], pol["source_work"][:count]))
    keep = np.r_[old["parent_physical"], np.arange(n - len(old["source_labels"]), end)]
    omitted = np.array([], dtype=int)
    source_replay = 0.0
    if cap_trial is not None:
        cap, ct = read_arrays(cap_trial, pr, keys=["trial_labels", "test_coefficients"])
        assert ct["sha256"] == tm["additional_probes_sha256"]
        omitted = np.flatnonzero(~common_cap_coordinates(cap["trial_labels"][:count]))
        keep = keep[~np.isin(keep, n + omitted)]
        if len(omitted):
            # Verify the coefficient identity before taking any energy
            # or inserting a drive. Rank selection is analytic above.
            broad, bm = read_arrays(
                folder
                / "coupled-broad-upper-connected-current-trial-and-parent-equations-20261118.npz",
                pr,
                keys=["P"],
            )
            cov, cm = read_arrays(
                folder / "regular-open-cap-current-coverage-20261119.npz",
                pr,
                keys=["native_cap_modes", "labels_leg_p_phase"],
            )
            assert bm["geometry_sha256"] == cm["geometry_sha256"] == om["geometry_sha256"]
            lab = cov["labels_leg_p_phase"]
            V = cov["native_cap_modes"]
            base = V[:, (lab[:, 1] <= 2) & (lab[:, 2] <= 6)]
            new = V @ cap["test_coefficients"][:, 2 : 2 + count]
            ref = np.column_stack((broad["P"], base, new[:, ~np.isin(np.arange(count), omitted)]))
            target = new[:, omitted]
            active = np.any(ref != 0, axis=1) | np.any(target != 0, axis=1)
            A, B = ref[active], target[active]
            Q, R = qr(A, mode="economic")
            coef = solve_triangular(R, Q.T @ B)
            source_replay = float(
                np.max(np.linalg.norm(A @ coef - B, axis=0) / np.linalg.norm(B, axis=0))
            )
            if source_replay > 1e-11:
                raise ArithmeticError(
                    "The predicted overlap did not reproduce the physical sources."
                )
            independent = np.flatnonzero(~np.isin(np.arange(count), omitted))
            reference = np.r_[
                np.arange(83 - broad["P"].shape[1], 83),
                np.arange(n - base.shape[1], n),
                n + independent,
            ]
            null = np.zeros((end, len(omitted)))
            null[reference] = -coef
            null[n + omitted] = np.eye(len(omitted))
    scale = np.sqrt(H.diagonal()[keep])
    h = H[np.ix_(keep, keep)] / np.outer(scale, scale)
    rb = -load[keep] / scale[:, None]
    rate = np.zeros_like(load)
    # A positive-definite solve is an acceptance gate, not a shift.
    rate[keep] = solve(h, rb, assume_a="pos") / scale[:, None]
    hmin = float(eigvalsh(h, subset_by_index=[0, 0])[0])
    volt = dm["RMS_step_mV_per_m"] * 1e-3 * hm["units"]["reference_radius_m"]
    strength = volt / (hm["units"]["magnetic_scale_T"] * hm["units"]["reference_radius_m"] ** 2)
    flux = np.column_stack(
        (old["flux"], pol["poloidal_flux"][:, :count] + tor["all_circuit_flux"][:, n:end])
    )
    if common_poloidal is not None:
        flux = radial["flux"][:, :end] + tor["all_circuit_flux"][:, :end]
    magnetic = volt * flux @ rate
    balance = old["arc_V"] + magnetic
    seed = old["selected_seed"]
    cap = np.array([p[0] == "cap" for p in om["paths"]] + [False] * len(om["bundles"]))
    measured = balance @ seed
    W = pol["poloidal"][:, :end] + pol["spectral_toroidal"][:, :end]
    electric = pol["source_work"] @ seed
    before = W[:, :n] @ (old["p2m3_current_rate"] @ seed / strength)
    after = W @ (rate @ seed)

    def defect(magnetic_work):
        return (
            np.linalg.norm(magnetic_work + electric, axis=1) / np.linalg.norm(electric, axis=1)
        ).tolist()

    R = cholesky(drive["physical_drive_gram"])
    whitened = solve_triangular(R.T, balance[cap].T, lower=True).T
    result = dict(
        minimum_scaled_energy=hmin,
        duplicate_trial_columns=omitted.tolist(),
        duplicate_source_replay_relative=source_replay,
        minimum_scaled_poloidal_energy=float(
            eigvalsh(P[np.ix_(keep, keep)] / np.outer(scale, scale), subset_by_index=[0, 0])[0]
        ),
        poloidal_reciprocity_relative=float(np.linalg.norm(own - own.T) / np.linalg.norm(own))
        if count
        else None,
        current_equation_relative=float(
            np.linalg.norm(h @ (scale[:, None] * rate[keep]) - rb) / np.linalg.norm(rb)
        ),
        cap_ribbon_RMS_V=np.sqrt(np.mean(measured[cap] ** 2, axis=0)).tolist(),
        closed_sharp_RMS_V=np.sqrt(np.mean(measured[:12][~cap[:12]] ** 2, axis=0)).tolist(),
        closed_finite_RMS_V=np.sqrt(np.mean(measured[12:] ** 2, axis=0)).tolist(),
        worst_unit_drive_cap_RMS_V=float(svdvals(whitened)[0] / np.sqrt(cap.sum())),
        independent_relative_work_before=defect(before),
        independent_relative_work_after=defect(after),
    )
    if common_poloidal is not None:
        bad = (mixed + T)[np.ix_(keep, keep)] / np.outer(scale, scale)
        ev, vec = eigh((bad + bad.T) / 2, subset_by_index=[0, 0])
        v = vec[:, 0] / scale
        result["mixed_work_control"] = dict(
            minimum_scaled_energy=float(ev[0]),
            poloidal=float(v @ mixed[np.ix_(keep, keep)] @ v),
            toroidal=float(v @ T[np.ix_(keep, keep)] @ v),
            common_poloidal=float(v @ P[np.ix_(keep, keep)] @ v),
        )
        if len(omitted):
            # The same physical current must give the same field,
            # source work and flux in either set of coordinates.
            result["zero_current_replay"] = {
                label: float(
                    np.max(
                        np.linalg.norm(A @ null, axis=0)
                        / np.linalg.norm(abs(A) @ abs(null), axis=0)
                    )
                )
                for label, A in (
                    ("source_work", load.T),
                    ("toroidal", T),
                    ("poloidal", P),
                    ("mixed_poloidal", mixed),
                    ("ribbon_flux", flux),
                )
            }
    write_packet(
        output,
        dict(
            mass=H,
            current_rate=strength * rate,
            flux=flux,
            kept=keep,
            source_work=load,
            selected_seed=seed,
            arc_V=old["arc_V"],
            magnetic_V=magnetic,
            electric_plus_magnetic_V=balance,
            electric_work=electric,
            independent_magnetic_before=before,
            independent_magnetic_after=after,
        ),
        dict(
            scope=enrich.__doc__,
            added=count,
            geometry_sha256=om["geometry_sha256"],
            parent_sha256=om["sha256"],
            paths=om["paths"],
            bundles=om["bundles"],
            result=result,
            provenance=pr,
        ),
        source=__file__,
    )
    print(result, flush=True)


if __name__ == "__main__":
    root = argparse.ArgumentParser(description=__doc__)
    cmds = root.add_subparsers(required=True)
    parser = cmds.add_parser("regular")
    parser.set_defaults(action=compare)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tag", choices=["k48-m48", "k64-m80"], required=True)
    parser.add_argument("--source", choices=["coarse", "fine"], required=True)
    parser.add_argument("--common", type=Path, required=True)
    extended = cmds.add_parser("enriched")
    extended.set_defaults(action=enrich)
    for key in ("folder", "parent", "toroidal", "poloidal", "output"):
        extended.add_argument(key, type=Path)
    extended.add_argument("--added", type=int, help="Take a nested prefix of the prepared trial.")
    extended.add_argument(
        "--common-poloidal",
        type=Path,
        help="Use one radial field for every self, mutual and circuit.",
    )
    extended.add_argument(
        "--cap-trial", type=Path, help="Prove any overlap with the original broad cap currents."
    )
    args = vars(root.parse_args())
    args.pop("action")(**args)
