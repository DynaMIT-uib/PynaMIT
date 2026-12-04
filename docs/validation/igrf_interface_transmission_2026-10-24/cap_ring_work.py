"""Integrate local cap currents against an independent magnetic field.

The current in each compact cap footprint separates in cap angle and
apex longitude. Sample the traced test field once per complete ring.
Its Fourier coefficients pair with the analytic longitude moments of
every footprint on that ring. This avoids undersampling a rapidly
varying geographic field on a wide cell; it does not band-limit the
current to the longitude order of the magnetic solve.
"""

import argparse
from pathlib import Path

import numpy as np
from extend_longitude_potentials import write_packet
from localized_cap_currents import CapFootprints, cell_fourier_moments, meridional_flux
from scipy.special import roots_legendre
from scripts.tools.check_igrf_spectral_energy import source_synthesis
from scripts.tools.check_igrf_tube_field import tube_curve, tube_radius
from scripts.tools.observe_coupled_fields import INNER, OUTER, read_arrays


def ring_work(cap, basis, r, T, P, order, longitudes):
    """Magnetic work on each charge-balanced cap current.

    T tests the radial current flux; P tests the tilted current
    dx/dr carried by the very same flux. Real longitude amplitudes
    multiply the exact integrals of cos(m v) and sin(m v) over the
    compact source. Refine the field sampling, not the source shape.
    """
    z, w = roots_legendre(order)
    v = 2 * np.pi * np.arange(longitudes) / longitudes
    ell = np.asarray(basis.n)
    area = r**2 * 4 * np.pi / (2 * ell + 1)
    scalar = T / area[:, None] if T is not None else None
    if P is not None:
        df = P / (area * ell * (ell + 1))[:, None]
        vector = np.stack((np.zeros_like(df), df))
    blocks = [None] * len(cap.bands)
    for bounds in dict.fromkeys(tuple(b[1]) for b in cap.bands):
        lo, hi = bounds
        a = lo + (hi - lo) * (1 + z) / 2
        b = -tube_radius("cap", a, 0)[1]
        f = 2 * (OUTER - r) / (b + np.sqrt(b**2 + 4 * (OUTER - INNER - b) * (OUTER - r)))
        labels = np.column_stack((np.repeat(a, len(v)), np.tile(v, len(a)), np.repeat(f, len(v))))
        x, tangent = tube_curve(cap.geometry, labels)
        x = x.reshape(-1, 3)
        if P is not None:
            drdf = tube_radius("cap", a, f)[1]
            dxdr = tangent.reshape(order, len(v), 2, 3) / drdf[:, None, None, None]
            H = source_synthesis(x, basis, vector, vector=True, method="ducc")
            values = np.einsum("pc,pcd->pd", dxdr.reshape(-1, 3), H)
        if scalar is not None:
            S = source_synthesis(x, basis, scalar, method="ducc")
            values = S if P is None else S + values
        F = np.fft.rfft(values.reshape(order, len(v), 2, -1), axis=1) / len(v)
        phases = np.concatenate((F.real, -F[:, 1:].imag), axis=1)
        phases[:, 1:] *= 2
        if len(v) % 2 == 0:
            phases[:, len(v) // 2] /= 2  # Nyquist cosine is unpaired
        for j, (count, span, halfwidth, modes, grazing) in enumerate(cap.bands):
            if tuple(span) != bounds:
                continue
            i, k, scale = np.asarray(modes).T
            i, k = i.astype(int), k.astype(int)
            meridian = meridional_flux(z, w, i, grazing=grazing)
            longitude = cell_fourier_moments(
                2 * np.pi * np.arange(count) / count, halfwidth, len(v) // 2, max(k)
            )
            field = np.einsum("ai,amld->imld", meridian, phases, optimize=True)
            block = np.einsum("imld,cmi->dcli", field, longitude[:, :, k], optimize=True) * scale
            blocks[j] = block.reshape(len(block), -1)
    rows = cap.balanced(np.column_stack(blocks))
    if rows.shape[1] != cap.count:
        raise ValueError("The ring rule integrates the cap trial, not additional non-ring paths.")
    return rows


def cap_trial(folder, geometry, order):
    """Select the physical cap rings, excluding held-out tests."""
    from grazing_current_trials import full_trial

    cap, cfg = full_trial(folder, order)
    return CapFootprints(
        geometry,
        cap.patches[: -len(cfg["held_out_paths"])],
        bands=cap.bands,
        transfers=cap.transfers,
    )


def current_columns(folder, geo, native, cap, indices, provenance):
    """Locate the local-cap rates within the parent current basis."""
    from regular_cap_enrichment import regular_cap_modes

    _, modes, _ = regular_cap_modes(folder, geo, provenance)
    start = native["count"] + 5 + 85 + modes.shape[1]
    selected = np.flatnonzero((start <= indices) & (indices < start + cap.count))
    return selected, indices[selected] - start


def check_shell(folder, output, solution, field, comparison=None):
    """Check cap sampling at fixed currents and geographic degrees."""
    from grazing_current_observation import grouped_flux
    from kompe import SHBasis
    from longitude_current_shell_work import physical_current_sources
    from ribbon_field_projection import footprint_moments

    pr = {}
    a, am = read_arrays(field, pr)
    s, sm = read_arrays(solution, pr, keys=["rate", "old_indices"])
    geo, native, _, gh = physical_current_sources(folder, pr)
    assert (
        sm["sha256"] == am["solution_sha256"]
        and gh == am["geometry_sha256"] == sm["geometry_sha256"]
    )
    if am["radial_order"] is not None:
        raise ValueError("This control measures shell densities, not radial integrals.")
    ends = np.asarray(am["endpoints"])
    if comparison is None:
        cutoffs = [208]
        tensor = [(96, 96), (128, 128), (160, 160)]
        rings = [(64, 385), (80, 513), (96, 641)]
    else:
        b, bm = read_arrays(comparison, pr)
        assert bm["solution_sha256"] == sm["sha256"] and am["sha256"] in bm["provenance"].values()
        for key in ("paths", "drive", "radii", "shells"):
            np.testing.assert_array_equal(a[key], b[key])
        np.testing.assert_array_equal(ends, bm["endpoints"])
        cutoffs = b["cutoffs"].tolist()
        old = bm["source_rules"]["mapped"][1]
        tensor, rings = [(old, old)], [(96, 769), (128, 1025)]
    rules = tensor + rings
    h = SHBasis(cutoffs[-1], cutoffs[-1], legendre_method="scipy")
    ell = np.asarray(h.n)
    bands = [(ell > lo) & (ell <= hi) for lo, hi in zip([0, *cutoffs[:-1]], cutoffs, strict=True)]
    fields = []
    radii = a["radii"][a["shells"]]
    for r in radii:
        g = np.column_stack([footprint_moments(geo, r, pair, h, 56)[0] for pair in ends])
        weights = (r**2 / (ell * (ell + 1)))[:, None] * g
        fields.append(np.column_stack([weights * keep[:, None] for keep in bands]))
    values = []
    for k, (qa, nv) in enumerate(rules):
        cap = cap_trial(folder, geo, qa if k < len(tensor) else 16)
        selected, inside = current_columns(folder, geo, native, cap, s["old_indices"], pr)
        rate = s["rate"][-1, selected] @ a["drive"]
        direct = grouped_flux(cap) if k < len(tensor) else None
        group = []
        for r, T in zip(radii, fields, strict=True):
            W = (
                direct(h, r, T, None)
                if direct is not None
                else ring_work(cap, h, r, T, None, qa, nv)
            )
            work = (W[:, inside] @ rate).reshape(len(bands), len(ends), -1)
            group.append(sm["voltage_unit"] * work.cumsum(axis=0))
        values.append(group)
        print("Cap longitude control:", qa, nv, flush=True)
    values = np.asarray(values)
    data = dict(
        paths=a["paths"],
        drive_paths=a["drive_paths"],
        drive=a["drive"],
        radii=radii,
        rules=rules,
        cutoffs=cutoffs,
        cap_V_per_radius=values[:, :, 0] if comparison is None else values,
    )
    if comparison is not None:
        # Replace exactly the cap work in the source measurement.
        # No current, joined field or drive is changed between rules.
        data.update(
            geographic_V=b["geographic_V"][None] + (values - values[0]),
            joined_band_V=b["joined_band_V"],
            full_V=b["full_V"],
        )
    write_packet(
        output,
        data,
        dict(
            scope=check_shell.__doc__,
            solution_sha256=sm["sha256"],
            geometry_sha256=gh,
            methods=["tensor Gauss"] * len(tensor)
            + ["periodic field and exact footprint moments"] * len(rings),
            endpoints=am["endpoints"],
            provenance=pr,
        ),
        source=__file__,
    )


def measure(folder, output, solution, previous, rule, shells):
    """Replace the cap-source rows of a saved geographic observer."""
    from apex_patch_observation import geographic_ribbon_fields
    from longitude_current_shell_work import physical_current_sources

    pr = {}
    base, bm = read_arrays(previous, pr, keys=["parent_flux"])
    s, sm = read_arrays(solution, pr, keys=["rate", "old_indices", "current_orders"])
    geo, native, training, gh = physical_current_sources(folder, pr)
    assert gh == bm["geometry_sha256"] == sm["geometry_sha256"]
    np.testing.assert_array_equal(bm["apex_edges"], sm["apex_edges"])
    if bm["support_order"] is None or not bm["measured_parent_currents"]:
        raise ValueError("Use a complete independently sampled source packet.")
    cap = cap_trial(folder, geo, 16)  # only its analytic band definitions enter ring_work
    selected, inside = current_columns(folder, geo, native, cap, s["old_indices"], pr)
    paths = bm["paths"]
    _, bands, h, rr, fields = geographic_ribbon_fields(
        geo,
        training,
        bm["component"],
        paths,
        None,
        endpoints=np.asarray(bm["endpoints"]),
        source_panels=(bm["apex_edges"], bm["support_order"]),
    )
    assert list(map(list, bands)) == bm["bands"] and len(rr) == bm["source_shell_count"]
    first, stop = (0, len(rr)) if shells is None else shells
    if not 0 <= first < stop <= len(rr):
        raise ValueError("Choose a nonempty range of physical source shells.")
    rows = np.zeros((len(bands), len(paths), len(selected)))
    for i, (r, T, P) in enumerate(fields):
        if i >= stop:
            break
        if i < first:
            continue
        work = ring_work(cap, h, r, T, P, *rule)[:, inside]
        rows += work.reshape(rows.shape)
        if (i - first) % 20 == 0:
            print("Periodic cap source:", i + 1, "of", len(rr), flush=True)
    data = dict(
        paths=paths,
        selected=selected,
        radii=rr,
        shells=np.arange(first, stop),
        cap_work=rows,
        current_orders=s["current_orders"],
    )
    if first == 0 and stop == len(rr):
        delta = (rows - base["parent_flux"][:, :, selected]).cumsum(axis=0)
        data["delta_V"] = sm["voltage_unit"] * np.einsum(
            "bpc,kcd->kbpd", delta, s["rate"][:, selected], optimize=True
        )
    write_packet(
        output,
        data,
        dict(
            scope=measure.__doc__,
            geometry_sha256=gh,
            solution_sha256=sm["sha256"],
            previous_sha256=bm["sha256"],
            component=bm["component"],
            bands=bands,
            rule=rule,
            radial_order=bm["support_order"],
            provenance=pr,
        ),
        source=__file__,
    )


def budget(folder, output, solution, geographic, measurements, inner_source=None):
    """Sum signed corrections before maximizing over physical drives.

    Replace the measured bands of the mapped lower-interval FAC
    and the distinct local cap sources through each observer cutoff.
    All remaining currents, solved rates and boundary laws are fixed.
    """
    from closed_switch_work import unit_drive_operator
    from scipy.linalg import cholesky

    pr = {}
    geo, gm = read_arrays(geographic, pr)
    s, sm = read_arrays(solution, pr, keys=["paths", "current_orders", "native_components_V"])
    if inner_source is None:
        inner_source = folder / "bisected-apex-innermost-physical-FAC-quadrature-20261126.npz"
    inner, im = read_arrays(inner_source, pr)
    gram, am = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram"],
    )
    assert gm["solution_sha256"] == sm["sha256"] == im["solutions"][-1]
    assert am["geometry_sha256"] == im["geometry_sha256"] == sm["geometry_sha256"]
    np.testing.assert_array_equal(geo["paths"], inner["paths"])
    L = cholesky(gram["physical_drive_gram"], lower=True)
    first, last = (
        inner["rules"].tolist().index(k) for k in ([gm["support_order"], 0, 192], [8, 3, 192])
    )
    if "voltage_per_band_V" in inner:
        v, cutoffs = inner["voltage_per_band_V"], inner["cutoffs"].tolist()
    else:
        v, cutoffs = inner["voltage_V"][:, :, None], [im["degree"]]
    through = [cutoffs.index(min(c, cutoffs[-1])) for c in geo["cutoffs"]]
    change = (v[last, 1:] - v[first, 1:]).sum(axis=-2).cumsum(axis=1)
    base = geo["geographic_components_V"].copy()
    base[0] += change[:, through]
    before = unit_drive_operator(base.sum(0)[:, -1], L)
    old_max = np.linalg.norm(before, axis=-1)
    earlier_drive = before[-1] / old_max[-1, :, None]
    idx = [s["paths"].tolist().index(i) for i in geo["paths"]]
    native = np.take(s["native_components_V"][-1], idx, axis=1)
    values, maxima, fixed, signed, earlier, rules = [], [], [], [], [], []
    if len(measurements) % 2:
        raise ValueError("Supply one poloidal and one toroidal measurement per rule.")
    for p, t in zip(measurements[::2], measurements[1::2], strict=True):
        components = base.copy()
        for j, (component, path) in enumerate(zip(("poloidal", "toroidal"), (p, t), strict=True)):
            a, m = read_arrays(path, pr, keys=["paths", "current_orders", "delta_V"])
            assert (
                m["geometry_sha256"] == sm["geometry_sha256"]
                and m["solution_sha256"] == sm["sha256"]
            )
            assert (
                m["component"] == component and m["previous_sha256"] in gm["provenance"].values()
            )
            assert m["radial_order"] == gm["support_order"]
            np.testing.assert_array_equal(a["paths"], geo["paths"])
            np.testing.assert_array_equal(a["current_orders"], s["current_orders"])
            if j == 0:
                rules.append(m["rule"])
            else:
                assert rules[-1] == m["rule"]
            components[j] += a["delta_V"]
        total = unit_drive_operator(components.sum(0), L)
        largest = np.linalg.norm(total, axis=-1)
        drive = total[-1, -1] / largest[-1, -1, :, None]
        terms = np.stack(
            (native.sum(0), components[0, -1, -1] - native[0], components[1, -1, -1] - native[1])
        )
        parts = np.einsum("cpd,pd->pc", unit_drive_operator(terms, L), drive)
        np.testing.assert_allclose(parts.sum(-1), largest[-1, -1], atol=2e-11)
        values.append(components)
        maxima.append(largest)
        fixed.append(drive)
        signed.append(parts)
        earlier.append(np.einsum("pd,pd->p", total[-1, -1], earlier_drive))
    write_packet(
        output,
        dict(
            paths=geo["paths"],
            cutoffs=geo["cutoffs"],
            current_orders=s["current_orders"],
            rules=rules,
            components_V=values,
            max_V=maxima,
            before_max_V=old_max,
            before_drive_white=earlier_drive,
            final_drive_white=fixed,
            final_parts_V=signed,
            earlier_fixed_drive_V=earlier,
        ),
        dict(
            scope=budget.__doc__,
            geometry_sha256=sm["geometry_sha256"],
            solution_sha256=sm["sha256"],
            radial_order=gm["support_order"],
            mapped_source_cutoffs=cutoffs,
            parts=[
                "native total",
                "geographic minus native poloidal",
                "geographic minus native toroidal",
            ],
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "output", "solution", "previous"):
        p.add_argument(key, type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--rule", type=int, nargs=2, metavar=("MERIDIAN", "LONGITUDES"))
    mode.add_argument(
        "--budget",
        nargs="+",
        type=Path,
        help="Complete poloidal/toroidal packet pairs, one pair per rule.",
    )
    mode.add_argument(
        "--check-shell",
        action="store_true",
        help="Compare direct and periodic rules on a saved field packet.",
    )
    p.add_argument("--shells", type=int, nargs=2)
    p.add_argument(
        "--inner-source", type=Path, help="Lowest-interval FAC measurement for this budget."
    )
    p.add_argument(
        "--source-comparison",
        type=Path,
        help="Compare physical and projected fields on the same shells.",
    )
    a = p.parse_args()
    if a.check_shell:
        check_shell(a.folder, a.output, a.solution, a.previous, a.source_comparison)
    elif a.budget:
        budget(a.folder, a.output, a.solution, a.previous, a.budget, a.inner_source)
    else:
        measure(a.folder, a.output, a.solution, a.previous, a.rule, a.shells)
