"""Release both closed FAC families under the same IGRF boundary load.

The separate experiments already measured their magnetic coupling to
every parent current. Reconstruct the six added fields together for
the missing mutual work. The perimeter voltages observe these fields;
they never supply a right-hand side or a current amplitude.
"""

import argparse
from pathlib import Path

import numpy as np
from extend_longitude_potentials import write_packet
from scripts.tools.observe_coupled_fields import read_arrays


def lobe_coefficients(height, band):
    """Coefficients of w and the unit-integral height lobes.

    A meridional FAC carries U_i-w. A longitude return carries w
    and has no mean. Both use the same traced field-line coordinates.
    """
    from green_apex_fields import longitude_band_densities

    meridian, longitude = longitude_band_densities(band)
    n = height.shape[-1]
    c = np.zeros((1 + len(meridian), meridian.shape[1], n + meridian.shape[-1]))
    c[1:, : height.shape[1], :n] = height
    c[1:, :, n:] = meridian
    c[0, 1:, n:] = longitude
    c[0] -= c[1:].sum(axis=0)
    return c


def toroidal(
    output,
    parent,
    height,
    band,
    radial,
    footprints,
    *,
    interval,
    test_order=24,
    circuit_fields=False,
):
    """Integrate mixed FAC work and flux on the same shells."""
    from apex_height_work import height_shell_load, unit_apex_lobes
    from closed_footprint_work import toroidal_test_load
    from localized_cap_currents import cell_fourier_moments
    from longitude_current_shell_work import physical_current_sources
    from shared_switch_work import shell_work
    from shell_current import shell_current_source

    pr = {}
    _, pm = read_arrays(parent, pr, keys=[])
    a, am = read_arrays(height, pr, keys=["fine_currents", "apex_edges"])
    b, bm = read_arrays(band, pr)
    s, sm = read_arrays(radial, pr, keys=["radii", "weights"])
    f, fm = read_arrays(footprints, pr, keys=["endpoints"])
    geo, native, _, gh = physical_current_sources(parent.parent, pr)
    assert pm["geometry_sha256"] == am["geometry_sha256"] == bm["geometry_sha256"] == gh
    assert am["step_sha256"] == bm["step_sha256"] == pm["sha256"]
    assert sm["sha256"] == pm["radial_sha256"] and fm["geometry_sha256"] == gh
    assert (
        fm["solution_sha256"]
        == am["solution_sha256"]
        == bm["solution_sha256"]
        == pm["solution_sha256"]
    )
    np.testing.assert_array_equal(a["apex_edges"], b["apex_edges"])
    edges = a["apex_edges"]
    coeff = lobe_coefficients(a["fine_currents"][..., am["retained_FAC_count"] :], b)
    order = (coeff.shape[1] - 1) // 2
    n = coeff.shape[-1]
    rule = pm["rule"]
    ends = f["endpoints"].reshape(-1, 4)
    moments = np.stack(
        [
            cell_fourier_moments(np.array([v]), width, rule[1], 0)[0, :, 0]
            for _, v, _, width in ends
        ]
    )
    begin, stop = interval
    if not 0 <= begin < stop <= len(s["radii"]):
        raise ValueError("Use a nonempty part of the physical shell quadrature.")
    ntest = len(ends) // 2
    count = ntest if circuit_fields else n
    T = np.zeros((count, count))
    V = np.zeros_like(T)
    flux = np.zeros((ntest, n))
    top = max(ends[:, 0] + ends[:, 2])
    for i in range(begin, stop):
        r, dr = s["radii"][i], s["weights"][i]
        if circuit_fields and r >= top:
            continue  # Neither leg of any measured circuit reaches this shell.
        form = shell_current_source(geo, native, r, rule).form
        load = height_shell_load(
            form, r, edges, lambda u: unit_apex_lobes(u, edges), order, rule[-1], coeff
        )
        circuit = toroidal_test_load(form, r, ends, moments, test_order)
        if circuit_fields:
            # Reciprocity: excite the footprints, test with the FACs.
            # The same fields now give the footprints' own energy.
            _, source_work, volume_work, mutual = shell_work(form, circuit, load)
            perimeter = mutual.T
        else:
            _, source_work, volume_work, perimeter = shell_work(form, load, circuit)
        T += dr * source_work
        V += dr * volume_work
        flux += dr * perimeter
    write_packet(
        output,
        dict(
            indices=np.arange(begin, stop),
            perimeter_V=bm["voltage_unit"] * flux,
            **(
                dict(circuit_work=T, circuit_volume_work=V)
                if circuit_fields
                else dict(source_work=T, volume_work=V)
            ),
        ),
        dict(
            scope=toroidal.__doc__,
            parent_sha256=pm["sha256"],
            families=[am["sha256"], bm["sha256"]],
            radial_sha256=sm["sha256"],
            total_shells=len(s["radii"]),
            footprints_sha256=fm["sha256"],
            test_order=test_order,
            provenance=pr,
        ),
        source=__file__,
    )


def poloidal(
    output,
    parent,
    height_step,
    band_step,
    height_green,
    band_green,
    grid,
    footprints,
    solution,
    *,
    circuit_dual=None,
):
    """Reconstruct poloidal work and ring flux for the added sources."""
    from green_switch_iteration import _green_work, green_perimeter_work
    from kompe import SHBasis
    from longitude_current_shell_work import physical_current_sources

    pr = {}
    _, pm = read_arrays(parent, pr, keys=[])
    h, hm = read_arrays(height_step, pr, keys=["poloidal_cross_work"])
    _, bm = read_arrays(band_step, pr, keys=[])
    c, cm = read_arrays(
        grid, pr, keys=["degree", "order", "source_radii", "offsets", "radial_edges"]
    )
    f, fm = read_arrays(footprints, pr, keys=["endpoints"])
    _, sm = read_arrays(solution, pr, keys=[])
    geo, _, _, gh = physical_current_sources(parent.parent, pr)
    assert gh == fm["geometry_sha256"] == pm["geometry_sha256"]
    assert fm["solution_sha256"] == pm["solution_sha256"] == cm["solution_sha256"] == sm["sha256"]
    assert hm["step_sha256"] == bm["step_sha256"] == pm["sha256"]
    fields = []
    for path, step, columns in (
        (height_green, hm, slice(-h["poloidal_cross_work"].shape[1], None)),
        (band_green, bm, slice(None)),
    ):
        a, m = read_arrays(path, pr, keys=["current_df", "source_radii"])
        assert (
            m["directions_sha256"] == step["sources_sha256"]
            and m["candidate_sha256"] == cm["sha256"]
        )
        np.testing.assert_array_equal(a["source_radii"], c["source_radii"])
        fields.append(np.ascontiguousarray(a.pop("current_df")[..., columns]))
    df = np.split(np.concatenate(fields, axis=-1), c["offsets"][1:-1])
    del fields
    P, V, _ = _green_work(c["radial_edges"], c["degree"], df, keep_dual=False)
    L = int(c["degree"].max())
    sh = SHBasis(L, L, legendre_method="scipy")
    np.testing.assert_array_equal(sh.n, c["degree"])
    np.testing.assert_array_equal(sh.m, c["order"])
    flux = green_perimeter_work(geo, sh, f["endpoints"], c["radial_edges"], c["source_radii"], df)
    measured = {}
    if circuit_dual is not None:
        from shared_fac_coverage import source_work_rows

        q, qm = read_arrays(circuit_dual, pr, keys=["source_dual", "source_work", "volume_work"])
        assert qm["footprints_sha256"] == fm["sha256"] and qm["grid_sha256"] == cm["sha256"]
        offsets = c["offsets"]
        chunks = (
            (slice(lo, hi), J) for lo, hi, J in zip(offsets[:-1], offsets[1:], df, strict=True)
        )
        measured = dict(
            circuit_cross_work=source_work_rows(q["source_dual"], chunks, df[0].shape[-1]),
            circuit_work=q["source_work"],
            circuit_volume_work=q["volume_work"],
        )
    write_packet(
        output,
        dict(
            degrees=np.unique(c["degree"]),
            source_work=P,
            volume_work=V,
            perimeter_V=sm["voltage_unit"] * flux,
            **measured,
        ),
        dict(
            scope=poloidal.__doc__,
            parent_sha256=pm["sha256"],
            families=[hm["sources_sha256"], bm["sources_sha256"]],
            footprints_sha256=fm["sha256"],
            provenance=pr,
        ),
        source=__file__,
    )


def solve(output, parent, height, band, coordinates, poloidal, ring, shells):
    """Re-solve both FAC families alone and together from one parent."""
    from current_krylov import physical_directions
    from green_switch_iteration import magnetic_span_step
    from ribbon_source_observer import unreachable_voltage

    pr = {}
    k, km = read_arrays(
        parent,
        pr,
        keys=[
            "poloidal_work",
            "toroidal_work",
            "upper_work",
            "drives",
            "span_coefficients",
            "old_physical_currents",
            "current_coordinates",
        ],
    )
    keys = ["poloidal_cross_work", "toroidal_cross_work", "span_coefficients"]
    h, hm = read_arrays(height, pr, keys=keys)
    b, bm = read_arrays(band, pr, keys=keys)
    coord, cm = read_arrays(coordinates, pr, keys=["change", "replaced"])
    p, pm = read_arrays(poloidal, pr)
    o, om = read_arrays(
        ring,
        pr,
        keys=["poloidal_V", "native_toroidal_V", "fixed_drive", "apex_longitude_rad", "drives"],
    )
    for m in (hm, bm, om):
        assert m["step_sha256"] == km["sha256"] and m["radial_sha256"] == km["radial_sha256"]
    assert hm["rule"] == bm["rule"] == om["native_rule"] == km["rule"]
    assert (
        hm["geometry_sha256"]
        == bm["geometry_sha256"]
        == cm["geometry_sha256"]
        == km["geometry_sha256"]
    )
    assert hm["candidate_sha256"] == bm["candidate_sha256"] == km["candidate_sha256"]
    np.testing.assert_array_equal(o["drives"], k["drives"])
    families = [hm["sources_sha256"], bm["sources_sha256"]]
    assert pm["parent_sha256"] == km["sha256"] and pm["families"] == families
    assert pm["footprints_sha256"] in om["provenance"].values()
    new_P = p["source_work"].sum(0)
    new_T = np.zeros_like(new_P)
    vol_T = np.zeros_like(new_P)
    flux_T = np.zeros_like(p["perimeter_V"])
    seen, rules = [], set()
    for path in shells:
        t, tm = read_arrays(path, pr)
        assert tm["families"] == families and tm["parent_sha256"] == km["sha256"]
        assert (
            tm["footprints_sha256"] == pm["footprints_sha256"]
            and tm["radial_sha256"] == km["radial_sha256"]
        )
        seen.extend(t["indices"])
        rules.add((tm["total_shells"], tm["test_order"]))
        new_T += t["source_work"]
        vol_T += t["volume_work"]
        flux_T += t["perimeter_V"]
    if len(rules) != 1 or sorted(seen) != list(range(next(iter(rules))[0])):
        raise ValueError("Cover every shell once with a single footprint integration rule.")

    def assemble(component, new):
        mutual = np.column_stack((h[component + "_cross_work"], b[component + "_cross_work"]))
        return np.block([[k[component + "_work"], mutual], [mutual.T, new]])

    P, T = assemble("poloidal", new_P), assemble("toroidal", new_T)
    H = P + T
    n = len(k["upper_work"])
    nh = h["poloidal_cross_work"].shape[1]
    upper = np.pad(k["upper_work"], ((0, len(new_P)), (0, 0)))
    # Keep all original amplitudes free. No physical circuit appears in
    # the equation H X = -U, in the current selection or in the load.
    indices = np.arange(len(H))
    active = (indices[:n], indices[: n + nh], np.r_[indices[:n], indices[n + nh :]], indices)
    rates = []
    for at in active:
        x = np.zeros_like(upper)
        x[at] = magnetic_span_step(H[np.ix_(at, at)], upper[at])
        rates.append(x)
    X = np.stack(rates)
    x0 = k["span_coefficients"][-1]
    old0 = k["old_physical_currents"][-1]
    C = k["current_coordinates"]
    old = np.stack([old0 + physical_directions(C[: len(old0)] @ (u[:n] - x0), coord) for u in X])
    fac = np.concatenate((C[len(old0) :] @ X[:, :n], X[:, n : n + nh]), axis=1)
    nr = len(p["perimeter_V"])
    RP = np.column_stack((o["poloidal_V"][:nr], p["perimeter_V"]))
    RT = np.column_stack((o["native_toroidal_V"][:nr], flux_T))
    trace = RP + RT
    _, unreachable, singular = unreachable_voltage(
        H[:n, :n], H[:n, n:], trace[:, :n], trace[:, n:], trace @ X[0]
    )
    # This six-current energy includes the induced response of the old
    # currents. Distinct Fourier supports do not imply zero mutual work.
    relaxed = H[n:, n:] + H[n:, :n] @ magnetic_span_step(H[:n, :n], H[:n, n:])
    write_packet(
        output,
        dict(
            drives=k["drives"],
            upper_work=upper,
            span_coefficients=X,
            old_physical_currents=old,
            retained_fac_coefficients=fac,
            longitude_band_coefficients=X[:, n + nh :],
            poloidal_work=P,
            toroidal_work=T,
            new_poloidal_volume_work=p["volume_work"].sum(0),
            new_toroidal_volume_work=vol_T,
            relaxed_added_work=relaxed,
            magnetic_work=X.swapaxes(-2, -1) @ H @ X,
            projected_equations=upper + H @ X,
            height_step_replay=X[1, active[1]] - h["span_coefficients"][-1],
            longitude_step_replay=X[2, active[2]] - b["span_coefficients"][-1],
            fixed_drive=o["fixed_drive"],
            apex_longitude_rad=o["apex_longitude_rad"],
            ring_poloidal_V=RP @ X,
            ring_toroidal_V=RT @ X,
            unreachable_ring_V=unreachable,
            ring_basis_V=trace,
            response_singular_values=singular,
        ),
        dict(
            scope=solve.__doc__,
            step_sha256=km["sha256"],
            geometry_sha256=km["geometry_sha256"],
            radial_sha256=km["radial_sha256"],
            rule=km["rule"],
            retained_sources_sha256=families[0],
            sources_sha256=families[1],
            solution_sha256=km["solution_sha256"],
            trial_order=["parent", "height only", "longitude only", "height and longitude"],
            provenance=pr,
        ),
        source=__file__,
    )


def footprint_coverage(
    output,
    joint,
    parent,
    coordinates,
    footprints,
    poloidal,
    retained_poloidal,
    retained_toroidal,
    shells,
):
    """Observe all four switch rates in two matched physical directions.

    Project the test fields, not the observations, into the magnetic
    trial. Report both the missing test energy and the least energy
    required to cancel all held-out voltages while retaining the
    solved equations. Neither is a voltage error bound from above.
    """
    from current_krylov import physical_directions
    from green_switch_iteration import _signed_work
    from ribbon_current_work import unresolved_circuit_energy
    from shared_fac_coverage import source_pattern_map

    pr = {}
    j, jm = read_arrays(
        joint,
        pr,
        keys=[
            "poloidal_work",
            "toroidal_work",
            "span_coefficients",
            "longitude_band_coefficients",
            "fixed_drive",
            "drives",
        ],
    )
    k, km = read_arrays(parent, pr, keys=["current_coordinates", "drives"])
    c, cm = read_arrays(coordinates, pr, keys=["change", "replaced"])
    f, fm = read_arrays(footprints, pr, keys=["endpoints", "centres"])
    p, pm = read_arrays(
        poloidal,
        pr,
        keys=["circuit_cross_work", "circuit_work", "circuit_volume_work", "perimeter_V"],
    )
    rp, rpm = read_arrays(
        retained_poloidal, pr, keys=["original_work", "original_patterns", "fac_work"]
    )
    rt, rtm = read_arrays(retained_toroidal, pr, keys=["original_V", "fine_V", "drives"])
    assert jm["step_sha256"] == pm["parent_sha256"] == rtm["step_sha256"] == km["sha256"]
    assert (
        fm["sha256"]
        == pm["footprints_sha256"]
        == rpm["footprints_sha256"]
        == rtm["footprints_sha256"]
    )
    assert (
        km["geometry_sha256"]
        == cm["geometry_sha256"]
        == fm["geometry_sha256"]
        == rpm["geometry_sha256"]
    )
    assert km["sources_sha256"] == rpm["sources_sha256"] == rtm["sources_sha256"]
    assert pm["families"] == [jm["retained_sources_sha256"], jm["sources_sha256"]]
    assert rtm["rule"] == jm["rule"]
    np.testing.assert_array_equal(j["drives"], rt["drives"])
    np.testing.assert_array_equal(j["drives"], k["drives"])
    # Old fields are stored once: poloidal work per original pattern,
    # toroidal volts per physical current. Both end in trial units.
    C = k["current_coordinates"]
    n0 = len(rp["original_patterns"])
    native_p = (
        rp["original_work"] @ source_pattern_map(C[:n0], rp["original_patterns"])
        + rp["fac_work"] @ C[n0:]
    )
    native_t = (
        _signed_work(rt["original_V"], physical_directions(C[:n0], c)) + rt["fine_V"] @ C[n0:]
    )
    Gp = p["circuit_work"]
    Gt, Vt = np.zeros_like(Gp), np.zeros_like(Gp)
    new_t = np.zeros_like(p["perimeter_V"])
    seen, rules = [], set()
    for file in shells:
        t, tm = read_arrays(file, pr)
        assert tm["families"] == pm["families"] and tm["parent_sha256"] == km["sha256"]
        assert (
            tm["radial_sha256"] == jm["radial_sha256"] and tm["footprints_sha256"] == fm["sha256"]
        )
        rules.add((tm["total_shells"], tm["test_order"]))
        seen.extend(t["indices"])
        new_t += t["perimeter_V"]
        Gt += t["circuit_work"]
        Vt += t["circuit_volume_work"]
    if len(rules) != 1 or sorted(seen) != list(range(next(iter(rules))[0])):
        raise ValueError("Each shell must supply its tests once.")
    # Match the retained shell test quadrature, not just its mesh.
    if next(iter(rules))[1] != rtm["rule"][-1]:
        raise ValueError("Use the same physical test integration in every toroidal row.")
    unit = fm["voltage_unit"]
    wp = np.column_stack((native_p, p["circuit_cross_work"]))
    wt = np.column_stack((native_t, new_t)) / unit
    W, G, H = wp + wt, Gp + Gt, j["poloidal_work"] + j["toroidal_work"]
    n, nt = C.shape[1], len(H) - j["longitude_band_coefficients"].shape[1]
    idx = np.arange(len(H))
    spaces = [idx[:n], idx[:nt], np.r_[idx[:n], idx[nt:]], idx]
    X = j["span_coefficients"]
    missing, energy = [], []
    for x, at in zip(X, spaces, strict=True):
        # Row zero is the repeat control, not a validation site.
        gram, error = unresolved_circuit_energy(H[np.ix_(at, at)], W[1:, at], G[1:, 1:], x[at])
        missing.append(gram)
        energy.append(error)
    write_packet(
        output,
        dict(
            endpoints=f["endpoints"],
            centres=f["centres"],
            drives=j["drives"],
            fixed_drive=j["fixed_drive"],
            poloidal_work_V=unit * wp @ X,
            toroidal_work_V=unit * wt @ X,
            new_poloidal_work_minus_perimeter_V=unit * p["circuit_cross_work"] - p["perimeter_V"],
            poloidal_test_gram=Gp,
            toroidal_test_gram=Gt,
            poloidal_test_volume=p["circuit_volume_work"],
            toroidal_test_volume=Vt,
            missing_test_gram=missing,
            required_energy_gram=energy,
            magnetic_work=X.swapaxes(-2, -1) @ H @ X,
        ),
        dict(
            scope=footprint_coverage.__doc__,
            joint_sha256=jm["sha256"],
            footprints_sha256=fm["sha256"],
            directions=fm["directions"],
            trial_order=jm["trial_order"],
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True)
    p = modes.add_parser("toroidal", help=toroidal.__doc__)
    for key in ("output", "parent", "height", "band", "radial", "footprints"):
        p.add_argument(key, type=Path)
    p.add_argument("--interval", type=int, nargs=2, required=True)
    p.add_argument("--test-order", type=int, default=24)
    p.add_argument(
        "--circuit-fields", action="store_true", help="Measure footprint self and mutual work."
    )
    p.set_defaults(fn=toroidal)
    p = modes.add_parser("poloidal", help=poloidal.__doc__)
    for key in (
        "output",
        "parent",
        "height_step",
        "band_step",
        "height_green",
        "band_green",
        "grid",
        "footprints",
        "solution",
    ):
        p.add_argument(key, type=Path)
    p.set_defaults(fn=poloidal)
    p.add_argument(
        "--circuit-dual", type=Path, help="Check the perimeter against the actual circuit current."
    )
    p = modes.add_parser("solve", help=solve.__doc__)
    for key in ("output", "parent", "height", "band", "coordinates", "poloidal", "ring"):
        p.add_argument(key, type=Path)
    p.add_argument("shells", type=Path, nargs="+")
    p.set_defaults(fn=solve)
    p = modes.add_parser("footprint-coverage", help=footprint_coverage.__doc__)
    for key in (
        "output",
        "joint",
        "parent",
        "coordinates",
        "footprints",
        "poloidal",
        "retained_poloidal",
        "retained_toroidal",
    ):
        p.add_argument(key, type=Path)
    p.add_argument("shells", type=Path, nargs="+")
    p.set_defaults(fn=footprint_coverage)
    args = vars(parser.parse_args())
    args.pop("fn")(**args)
