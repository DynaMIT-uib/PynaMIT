"""Poloidal self and mutual magnetic work on the same IGRF switch rates.

The angular source and the square-root radial interpolant are fixed.
Compare the native work, two radial Galerkin fields and a direct
Dirichlet Green integral. None of these work integrals uses a ribbon.
"""

import argparse
from pathlib import Path

import numpy as np
from apex_height_solve import nested_poloidal_work
from closed_footprint_voltage import poloidal_perimeters
from common_poloidal_field import radial_trial
from extend_longitude_potentials import write_packet
from kompe import SHBasis
from longitude_current_shell_work import physical_current_sources
from numpy.polynomial.legendre import legvander
from periodic_radial_reconstruction import panel_radial_source_load, perimeter_test_load
from scipy.linalg import cho_factor, cho_solve
from scipy.special import roots_legendre
from scripts.tools.observe_coupled_fields import INNER, OUTER, read_arrays
from solved_circuit_work import difference_coordinates


def green_work(ell, edges, current, quadrature):
    """Compute ∫f G f for f=-r j_DF, including signed mutual work.

    On s<r the Dirichlet kernel separates as u(s)v(r)/D. Integrate
    the inner load through all lower intervals and up to r inside
    its own interval. Add the transpose for the other triangle.
    In x=sqrt(hi-r), f dr is -2r (x j_DF) dx with positive measure.
    The source interpolation order and integration order are distinct.
    """
    order = current.shape[1]
    z, w = roots_legendre(order)
    coeff = ((2 * np.arange(order) + 1) / 2)[:, None] * legvander(z, order - 1).T * w
    p, wp = roots_legendre(quadrature)
    k = 2 * ell + 1
    D = k * (1 - (INNER / OUTER) ** k)
    cumulative = np.zeros(current.shape[-2:])
    gram = np.zeros((current.shape[-1], current.shape[-1]))

    def u(r):
        return r ** (ell + 1) * (-np.expm1(k * np.log(INNER / r)))

    def load(hi, span, t):
        # Interpolate x*j, not j, at a turning current surface.
        r = hi - t * t
        xj = span * (1 + z) / 2
        return -2 * r[..., None] * (legvander(2 * t / span - 1, order - 1) @ coeff) * xj

    for lo, hi, df in zip(edges[:-1], edges[1:], current, strict=True):
        span = np.sqrt(hi - lo)
        x = span * (1 + p) / 2
        # At the outer observation r, lower radii have x' >= x.
        below = x[:, None] + (span - x[:, None]) * (1 + p) / 2

        r = hi - x * x
        v = r ** (-ell) * (-np.expm1(k * np.log(r / OUTER)))
        f = (wp * span / 2)[:, None] * load(hi, span, x)
        inner = np.einsum(
            "ij,ija,ij->ia",
            u(hi - below * below),
            load(hi, span, below),
            (span - x[:, None]) * wp / 2,
            optimize=True,
        )
        # Integrate basis weights first. Only q source nodes, not the
        # quadrature nodes squared, multiply the actual current fields.
        right = v[:, None] * f
        mutual = np.einsum("a,amd,me->de", right.sum(0), df, cumulative, optimize=True)
        local = np.einsum("ab,amd,bme->de", right.T @ inner, df, df, optimize=True)
        gram += mutual + local
        cumulative += np.einsum("a,amd->md", u(r) @ f, df, optimize=True)
    return (gram + gram.T) * (4 * np.pi * ell * (ell + 1) / (k * D))


def compare_work(folder, output, solution, radial, packets, observations):
    """Compare radial fields on identical physical current rates."""
    pr = {}
    s, sm = read_arrays(
        solution,
        pr,
        keys=[
            "diagnostic_drives",
            "magnetic_and_upper_rate_gram",
            "old_indices",
            "rate",
            "difference_rate",
        ],
    )
    a, am = read_arrays(
        radial,
        pr,
        keys=["radial_edges", "source_radii", "source_energy_factor", "degrees", "paths"],
    )
    assert sm["sha256"] == am["solution_sha256"]
    parts, ids = [], []
    for path in packets:
        p, pm = read_arrays(path, pr)
        assert pm["solution_sha256"] == sm["sha256"] and pm["radial_sha256"] == am["sha256"]
        if not parts:
            degree, order = p["degree"], p["order"]
        np.testing.assert_array_equal(p["degree"], degree)
        np.testing.assert_array_equal(p["order"], order)
        np.testing.assert_array_equal(p["radii"], a["source_radii"][p["indices"]])
        np.testing.assert_array_equal(p["drives"], s["diagnostic_drives"])
        parts.append(p["df"])
        ids.extend(p["indices"])
    np.testing.assert_array_equal(np.sort(ids), np.arange(len(a["source_radii"])))
    spectrum = np.concatenate(parts)[np.argsort(ids)]
    del parts
    q = am["source_order"]
    geo, _, _, gh = physical_current_sources(folder, pr)
    obs, om = read_arrays(
        folder / "bisected-apex-poloidal-traces-20261126.npz", pr, keys=["paths", "endpoints"]
    )
    assert gh == om["geometry_sha256"] == sm["geometry_sha256"]
    h = SHBasis(int(max(degree)), int(max(degree)), legendre_method="scipy")
    np.testing.assert_array_equal(h.n, degree)
    np.testing.assert_array_equal(h.m, order)
    ends = obs["endpoints"][[list(obs["paths"]).index(k) for k in a["paths"]]]
    perimeter_r, moments = poloidal_perimeters(geo, h, ends.reshape(-1, 4), 96, 48)
    fields = []
    for panels in am["panels"]:
        b, r, w = radial_trial(panels, [], 10)
        V, Vp = b(r), b(r, nu=1)
        rr, load = panel_radial_source_load(b, a["radial_edges"], q)
        np.testing.assert_array_equal(rr, a["source_radii"])
        weights = perimeter_test_load(b, degree, perimeter_r, moments)
        fields.append((Vp.T @ (w[:, None] * Vp), V.T @ ((w / r**2)[:, None] * V), load, weights))
    nr = a["source_energy_factor"].shape[1]
    nd = spectrum.shape[-1]
    added = np.zeros((nr, len(degree), nd))
    coarse_field = np.zeros((len(fields[0][0]), len(degree), nd))
    grams = np.zeros((len(a["degrees"]), 5, nd, nd))
    npan = len(a["radial_edges"]) - 1
    volts = np.zeros((2, len(a["paths"]), nd))
    interval_volts = np.zeros((2, npan, len(a["paths"]), nd))
    for j, ll in enumerate(a["degrees"]):
        ell = int(ll)
        indices = np.flatnonzero(degree == ell)
        df = spectrum[:, indices]
        N = ell * (ell + 1)
        norm = 4 * np.pi * N / (2 * ell + 1)
        for i, (K0, K1, load, weights) in enumerate(fields):
            B = np.einsum("ar,rmd->amd", load, df, optimize=True)
            C = cho_factor(K0 + N * K1, lower=True)
            X = cho_solve(C, B.reshape(len(B), -1)).reshape(B.shape)
            grams[j, i] = norm * np.einsum("amd,ame->de", B, X)
            if i == 0:
                coarse_field[:, indices] = X
            test = weights[:, indices]
            volts[i] += norm * np.einsum("amp,amd->pd", test, X)
            Y = cho_solve(C, test.reshape(len(B), -1)).reshape(test.shape)
            T = np.einsum("ar,amp->rmp", load, Y, optimize=True)
            interval_volts[i] += norm * np.einsum(
                "iqmp,iqmd->ipd",
                T.reshape(npan, q, len(indices), -1),
                df.reshape(npan, q, len(indices), nd),
            )
        W = np.einsum("ir,rmd->imd", a["source_energy_factor"][j], df, optimize=True)
        added[:, indices] = W
        grams[j, 2] = np.einsum("imd,ime->de", W, W)
        intervals = df.reshape(-1, q, len(indices), nd)
        for i, nq in enumerate((20, 32), start=3):
            grams[j, i] = green_work(ell, a["radial_edges"], intervals, nq)

    g, gm = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram"],
    )
    assert gm["geometry_sha256"] == sm["geometry_sha256"]
    white = np.linalg.cholesky(g["physical_drive_gram"]).T @ s["diagnostic_drives"]
    native = white.T @ s["magnetic_and_upper_rate_gram"][-1, 0] @ white
    # Read the operator used for this solution. A scalar energy test
    # alone could hide opposing errors on individual current equations.
    parent, pm = read_arrays(
        folder / "bisected-apex-switch-20261125.npz", pr, keys=["old_indices"]
    )
    c, cm = read_arrays(Path(pm["difference_work"]["coordinates"]), pr)
    pn, nm = read_arrays(
        folder / "bisected-apex-m80-poloidal-work-20261126.npz", pr, keys=["mutual", "self_work"]
    )
    assert pm["sha256"] == sm["baseline_sha256"] == nm["solution_sha256"]
    assert nm["coordinates_sha256"] == cm["sha256"]
    np.testing.assert_array_equal(s["old_indices"], parent["old_indices"])
    P = nested_poloidal_work(folder, pr, pm, cm, s["old_indices"], c["replaced"], pn)
    x = (
        difference_coordinates(s["rate"][-1], s["difference_rate"][-1], c["change"], c["replaced"])
        @ s["diagnostic_drives"]
    )
    native_work = P @ x
    total = grams.sum(axis=0)
    # Earlier observer packets contain physical current *rows*, not
    # new rates. Apply them to precisely the currents measured above.
    observer = []
    rates = s["rate"][-1] @ s["diagnostic_drives"]
    for panels, name in zip(am["panels"], observations, strict=True):
        o, m = read_arrays(name, pr, keys=["paths", "radial_edges", "work_per_interval"])
        assert m["sha256"] in am["provenance"].values() and panels == m["spline_panels"]
        np.testing.assert_array_equal(o["paths"], a["paths"])
        np.testing.assert_array_equal(o["radial_edges"], a["radial_edges"])
        observer.append(o["work_per_interval"][:, 0] @ rates)
    write_packet(
        output,
        dict(
            gram_by_degree=grams,
            radial_gram=total,
            native_poloidal_gram=native,
            native_work=native_work,
            native_diagonal=P.diagonal(),
            equation_rates=x,
            native_gram_replay=x.T @ native_work,
            paths=a["paths"],
            perimeter_V=sm["voltage_unit"] * volts,
            perimeter_per_interval_V=sm["voltage_unit"] * interval_volts,
            observer_per_interval_V=sm["voltage_unit"] * np.asarray(observer),
            coarse_radial_field=coarse_field,
            additional_field=added,
            degree=degree,
            order=order,
            degrees=a["degrees"],
            drives=s["diagnostic_drives"],
        ),
        dict(
            scope=compare_work.__doc__,
            geometry_sha256=sm["geometry_sha256"],
            solution_sha256=sm["sha256"],
            radial_sha256=am["sha256"],
            grams=[
                "coarse Galerkin",
                "fine Galerkin",
                "additional radial fields",
                "analytic Green q20",
                "analytic Green q32",
            ],
            panels=am["panels"],
            provenance=pr,
        ),
        source=__file__,
    )


def current_equation_work(folder, output, solution, radial, field, intervals, *, green=False):
    """Apply the specified magnetic fields to every physical test FAC.

    The fields are integrated over the full gap before we test them:
    sources in a different interval still contribute magnetic work.
    Save the 15 signed source differences before summing intervals.
    """
    from periodic_radial_reconstruction import matched_poloidal_sources

    pr = {}
    s, sm = read_arrays(
        solution, pr, keys=["old_indices", "profile", "signed_order", "diagnostic_drives"]
    )
    a, am = read_arrays(
        radial, pr, keys=["degrees", "radial_edges", "source_radii", "source_energy_factor"]
    )
    keys = (
        ["source_dual", "source_radii", "offsets", "radial_edges"]
        if green
        else ["coarse_radial_field", "additional_field"]
    )
    f, fm = read_arrays(field, pr, keys=[*keys, "degree", "order", "drives"])
    parent, pm = read_arrays(
        folder / "bisected-apex-switch-20261125.npz", pr, keys=["old_indices"]
    )
    c, cm = read_arrays(Path(pm["difference_work"]["coordinates"]), pr)
    geo, native, tubes, gh = physical_current_sources(folder, pr)
    assert all(meta["geometry_sha256"] == gh for meta in (am, fm, sm, pm, cm))
    assert sm["sha256"] == fm["solution_sha256"] == am["solution_sha256"]
    assert fm["radial_sha256"] == am["sha256"] and sm["baseline_sha256"] == pm["sha256"]
    np.testing.assert_array_equal(s["diagnostic_drives"], f["drives"])
    for p in (parent, c):
        np.testing.assert_array_equal(p["old_indices"], s["old_indices"])
    first, last = intervals
    if not 0 <= first < last < len(a["radial_edges"]):
        raise ValueError("Select a nonempty range of physical source intervals.")
    L = int(max(a["degrees"]))
    h = SHBasis(L, L, legendre_method="scipy")
    ell = np.asarray(h.n)
    np.testing.assert_array_equal(ell, f["degree"])
    np.testing.assert_array_equal(h.m, f["order"])
    if green:
        np.testing.assert_array_equal(f["radial_edges"], a["radial_edges"])
        r, offsets = f["source_radii"], f["offsets"]
        # Older two-block packets predate the explicit field labels.
        terms = fm.get(
            "field_terms", ["Green work on original rates", "Green work on search directions"]
        )
    else:
        b, _, _ = radial_trial(am["panels"][0], [], 10)
        q = am["source_order"]
        r, load = panel_radial_source_load(b, a["radial_edges"], q)
        offsets = q * np.arange(len(a["radial_edges"]))
        np.testing.assert_array_equal(r, a["source_radii"])
        norm = 4 * np.pi * ell * (ell + 1) / (2 * ell + 1)
        degrees = np.searchsorted(a["degrees"], ell)

        def tests_at(i):
            coarse = np.einsum("a,amd->md", load[:, i], f["coarse_radial_field"]) * norm[:, None]
            added = np.einsum(
                "ma,amd->md", a["source_energy_factor"][degrees, :, i], f["additional_field"]
            )
            return np.column_stack((coarse, added))

        terms = ["coarse field", "added field"]
    rows = matched_poloidal_sources(folder, geo, native, tubes, s, sm, pm, pr)
    nd = f["drives"].shape[1]
    count = sm["old_count"] + len(s["profile"])
    work = np.zeros((len(terms), count, nd))
    at, R = c["replaced"], c["change"]
    differences = np.zeros((len(terms), len(at), nd))
    for j in range(first, last):
        for i in range(offsets[j], offsets[j + 1]):
            P = f["source_dual"][i] if green else tests_at(i)
            tests = rows(h, r[i], P).reshape(len(terms), nd, count)
            work += tests.transpose(0, 2, 1)
            differences += (tests[:, :, : len(R)] @ R).transpose(0, 2, 1)
        print("Current-equation work: interval", j + 1, flush=True)
    work[:, at] = differences
    write_packet(
        output,
        dict(work=work, replaced=at, intervals=np.arange(first, last), drives=f["drives"]),
        dict(
            scope=current_equation_work.__doc__,
            field_terms=terms,
            geometry_sha256=gh,
            solution_sha256=sm["sha256"],
            radial_sha256=am["sha256"],
            field_sha256=fm["sha256"],
            coordinates_sha256=cm["sha256"],
            provenance=pr,
        ),
        source=__file__,
    )


def compare_equations(output, solution, field, radial, pieces):
    """Check coarse work rows and recover both magnetic work forms."""
    pr = {}
    f, fm = read_arrays(
        field,
        pr,
        keys=["drives", "native_work", "native_diagonal", "equation_rates", "radial_gram"],
    )
    a, am = read_arrays(radial, pr, keys=["radial_edges"])
    _, sm = read_arrays(solution, pr, keys=[])
    assert am["sha256"] == fm["radial_sha256"] and fm["solution_sha256"] == sm["sha256"]
    total = np.zeros((2, *f["native_work"].shape))
    seen = []
    for filename in pieces:
        w, wm = read_arrays(filename, pr)
        assert wm["field_sha256"] == fm["sha256"] and wm["radial_sha256"] == am["sha256"]
        np.testing.assert_array_equal(w["drives"], f["drives"])
        seen.extend(w["intervals"])
        total += w["work"]
    np.testing.assert_array_equal(sorted(seen), np.arange(len(a["radial_edges"]) - 1))
    gram = f["equation_rates"].T @ total
    write_packet(
        output,
        dict(
            integrated_work=total,
            coarse_minus_native=total[0] - f["native_work"],
            fine_minus_native=total.sum(0) - f["native_work"],
            forward_grams=f["radial_gram"][[0, 2]],
            adjoint_grams=gram,
            native_diagonal=f["native_diagonal"],
            drives=f["drives"],
        ),
        dict(
            scope=compare_equations.__doc__,
            solution_sha256=fm["solution_sha256"],
            field_sha256=fm["sha256"],
            radial_sha256=am["sha256"],
            provenance=pr,
        ),
        source=__file__,
    )


def current_search_direction(folder, output, solution, radial, factor, equations):
    """Precondition the full poloidal work defect on the switch rates.

    This is an all-current search direction, not the corrected solution.
    Its size is in the old magnetic energy norm. A new field evaluation
    is needed to set the step and to measure the remaining equations.
    """
    pr = {}
    s, sm = read_arrays(
        solution, pr, keys=["rate", "difference_rate", "old_indices", "diagnostic_drives"]
    )
    h, hm = read_arrays(
        factor, pr, keys=["factor", "scale", "upper_work", "toroidal_work", "replaced"]
    )
    eq, em = read_arrays(equations, pr, keys=["fine_minus_native", "integrated_work", "drives"])
    _, am = read_arrays(radial, pr, keys=[])
    _, pm = read_arrays(folder / "bisected-apex-switch-20261125.npz", pr, keys=[])
    c, cm = read_arrays(Path(pm["difference_work"]["coordinates"]), pr)
    assert sm["sha256"] == hm["solution_sha256"] == em["solution_sha256"]
    assert am["sha256"] == em["radial_sha256"] and am["solution_sha256"] == sm["sha256"]
    assert sm["baseline_sha256"] == pm["sha256"] and cm["sha256"] == hm["coordinates_sha256"]
    np.testing.assert_array_equal(s["diagnostic_drives"], eq["drives"])
    np.testing.assert_array_equal(s["old_indices"], c["old_indices"])
    R, at = c["change"], c["replaced"]
    np.testing.assert_array_equal(at, h["replaced"])
    x0 = difference_coordinates(s["rate"][-1], s["difference_rate"][-1], R, at) @ eq["drives"]
    applied = h["upper_work"] @ eq["drives"]
    residual = eq["fine_minus_native"]
    direct = h["toroidal_work"] @ x0 + eq["integrated_work"].sum(0) + applied
    scale = h["scale"][:, None]
    step = cho_solve((h["factor"], True), -residual / scale) / scale
    predicted = (h["factor"] @ (h["factor"].T @ (scale * step))) * scale
    difference = step[at].copy()
    physical = step.copy()
    physical[at] = 0
    physical[: len(R)] += R @ difference
    write_packet(
        output,
        dict(
            physical_direction=physical,
            equation_direction=step,
            difference_direction=difference,
            drives=eq["drives"],
            residual=residual,
            residual_direct=direct,
            old_energy=-x0.T @ applied,
            direction_energy=-step.T @ residual,
            preconditioned_residual_relative=np.linalg.norm((predicted + residual) / scale, axis=0)
            / np.linalg.norm(residual / scale, axis=0),
        ),
        dict(
            scope=current_search_direction.__doc__,
            solution_sha256=sm["sha256"],
            geometry_sha256=sm["geometry_sha256"],
            factor_sha256=hm["sha256"],
            equations_sha256=em["sha256"],
            coordinates_sha256=cm["sha256"],
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "solution", "radial", "output"):
        p.add_argument(name, type=Path)
    selection = p.add_mutually_exclusive_group(required=True)
    selection.add_argument("--spectra", type=Path, nargs="+")
    selection.add_argument("--test-field", type=Path)
    selection.add_argument("--test-green", type=Path, metavar="CANDIDATE")
    selection.add_argument("--compare-equations", type=Path, metavar="FIELD")
    selection.add_argument("--direction", type=Path, nargs=2, metavar=("FACTOR", "EQUATIONS"))
    p.add_argument("--perimeter-work", type=Path, nargs=2, metavar=("COARSE", "FINE"))
    p.add_argument("--intervals", type=int, nargs=2)
    p.add_argument("--pieces", type=Path, nargs="+")
    args = p.parse_args()
    if args.spectra and args.perimeter_work:
        compare_work(
            args.folder, args.output, args.solution, args.radial, args.spectra, args.perimeter_work
        )
    elif (args.test_field or args.test_green) and args.intervals is not None:
        current_equation_work(
            args.folder,
            args.output,
            args.solution,
            args.radial,
            args.test_field or args.test_green,
            args.intervals,
            green=args.test_green is not None,
        )
    elif args.compare_equations and args.pieces:
        compare_equations(
            args.output, args.solution, args.compare_equations, args.radial, args.pieces
        )
    elif args.direction:
        current_search_direction(
            args.folder, args.output, args.solution, args.radial, *args.direction
        )
    else:
        p.error(
            "Supply --perimeter-work with --spectra, --intervals with --test-field, or --pieces with --compare-equations."
        )
