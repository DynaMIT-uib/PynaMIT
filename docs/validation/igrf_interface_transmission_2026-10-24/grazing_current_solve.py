"""Re-solve bounded-current trace, interior and poleward controls.

At the instantaneous gradient switch the normal-rate increment is
zero on both boundaries. Solve (H_P + H_T) r = -e on physical FACs
and sheets. No observing circuit enters this system.
"""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
from extend_longitude_potentials import write_packet
from grazing_current_trials import additional_currents
from kompe import SHBasis
from longitude_current_shell_work import physical_current_sources
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scripts.tools.observe_coupled_fields import read_arrays


def trial_masks(labels):
    """Cross four disjoint source families and split the two traces."""
    family = np.array([s[0] for s in labels])
    i = np.array([s[4] for s in labels])
    families = ("trace", "interior", "angular", "poleward")
    trials = [("parent", np.zeros(len(family), bool))]
    trials.extend(
        (name, (family == "trace") & (i == p)) for name, p in (("value", 1), ("slope", 2))
    )
    for n in range(1, 5):
        trials.extend(
            ("+".join(names), np.isin(family, names)) for names in combinations(families, n)
        )
    return trials


def field_columns(count, inherited_orders, order):
    """Select one field per source, including all mutual work."""
    ix = np.arange(count)
    if order is not None:
        start = count + 83 * inherited_orders.index(order)
        ix[:83] = np.arange(start, start + 83)
    return ix


def poloidal_bands(degree):
    """Select the harmonic energy and flux blocks through degree."""
    if degree not in (48, 60, 72):
        raise ValueError("Saved poloidal field degrees are 48, 60 and 72.")
    yield "cap-trace-P-fine-q64-inherited", ""
    if degree > 48:
        yield "cap-trace-P-fine-q64-L49-72", "intermediate_" if degree == 60 else ""


def resolved_current_energy(folder, provenance, *, degree=72, shell_rule="refined"):
    """Sum magnetic energy on the independent current coordinates."""

    def packet(stem, keys):
        return read_arrays(folder / (stem + "-20261125.npz"), provenance, keys=keys)

    t, tm = packet("cap-trace-T-" + shell_rule, ["energy"])
    base, m = packet("common-field-switch-p3m5-fine", ["kept", "mass"])
    assert tm["geometry_sha256"] == m["geometry_sha256"]
    n = len(t["energy"])
    end = n - len(tm["footprint_settings"]["held_out_paths"])
    ix = np.r_[base["kept"], np.arange(len(base["mass"]), end)]
    H = t["energy"][np.ix_(ix, ix)]
    for stem, prefix in poloidal_bands(degree):
        p, m = packet(stem, [prefix + "energy"])
        assert tm["geometry_sha256"] == m["geometry_sha256"]
        pi = field_columns(n, m["inherited_orders"], 128)[ix]
        H += p[prefix + "energy"][np.ix_(pi, pi)]
    return ix, H


def solve(folder, output, poloidal, toroidal, order, inherited_order=None, field_degree=None):
    """Solve all drive columns and preserve signed independent rates."""
    pr = {}

    def packet(stem, keys):
        return read_arrays(folder / (stem + "-20261125.npz"), pr, keys=keys)

    stem = f"cap-trace-P-{poloidal}-q{order}"
    p, pm = packet(stem, ["energy", "flux"])
    t, tm = packet("cap-trace-T-" + toroidal, ["energy", "flux"])
    parent, bm = packet(
        f"cap-band1-tensor5-switch-fine-q{order}", ["work", "rate", "selected_seed"]
    )
    basis, _ = packet("common-field-switch-p3m5-fine", ["mass", "kept", "arc_V"])
    frozen, cm = packet(
        "cap-band1-tensor5-physical-comparison", ["worst_drive", "examples_and_prior_drive"]
    )
    geo, _, _, gh = physical_current_sources(folder, pr)
    assert all(m["geometry_sha256"] == gh for m in (pm, tm, bm, cm))
    extra, labels = additional_currents(geo, order)
    settings = pm["footprint_settings"]
    nb = len(parent["rate"][-1])
    end = nb + len(labels)
    nt = len(settings["held_out_paths"])
    assert nt == 8 and settings["source_order"] == order
    assert settings["current_labels"] == tm["footprint_settings"]["current_labels"]
    assert settings["current_labels"] == bm["footprint_settings"]["current_labels"] + labels
    assert len(p["energy"]) == end + nt == len(t["energy"])
    idx = np.r_[0:nb, end : end + nt]
    old_p = "P-" + poloidal + ("-q64" if order == 64 else "")
    old, _ = packet("cap-band1-tensor5-" + old_p, ["energy"])
    np.testing.assert_allclose(
        p["energy"][np.ix_(idx, idx)], old["energy"], rtol=5e-10, atol=4e-14
    )
    if inherited_order is not None:
        # Replace the integrated field of the inherited sources, not
        # their physical currents. Retain every self and mutual term.
        bank, im = packet(stem + "-inherited", ["energy", "flux"])
        assert im["geometry_sha256"] == gh and im["rule"] == pm["rule"]
        n = end + nt
        np.testing.assert_allclose(bank["energy"][:n, :n], p["energy"], rtol=2e-10, atol=4e-14)
        ix = field_columns(n, im["inherited_orders"], inherited_order)
        p = dict(energy=bank["energy"][np.ix_(ix, ix)], flux=bank["flux"][:, ix])
    if field_degree is not None:
        # Orthogonality in spherical harmonics makes this an exact
        # addition of new magnetic degrees, not a second current.
        prefix = "intermediate_" if field_degree == 60 else ""
        hkey, fkey = prefix + "energy", prefix + "flux"
        band, fm = packet(stem + "-L49-72", [hkey, fkey])
        assert fm["geometry_sha256"] == gh and fm["rule"][1:] == pm["rule"][1:]
        assert (
            pm["rule"][0] == 48
            and fm["field_degrees"] == [49, 72]
            and fm["intermediate_degree"] == 60
        )
        ix = field_columns(end + nt, fm["inherited_orders"], inherited_order)
        p["energy"] = p["energy"] + band[hkey][np.ix_(ix, ix)]
        p["flux"] = p["flux"] + band[fkey][:, ix]
    if toroidal == "fine":
        old, _ = packet("cap-band1-tensor5-T-fine", ["energy"])
        np.testing.assert_allclose(
            t["energy"][np.ix_(idx, idx)], old["energy"], rtol=5e-10, atol=4e-14
        )
    else:
        # Independent reciprocal Poisson calculation on the same
        # 118 shells, performed before these sources were constructed.
        old, om = packet("cap-band1-forty-toroidal-refined", ["flux"])
        assert om["rule"] == tm["rule"]
        np.testing.assert_allclose(t["energy"][end:, :nb], old["flux"][:nt], rtol=2e-9, atol=2e-13)
    H = p["energy"] + t["energy"]
    applied = extra.voltage_work(SHBasis(8, 8, min_degree=0, legendre_method="scipy"))
    e = np.vstack((parent["work"][:nb], applied))
    e_test = parent["work"][nb:]
    unit = bm["voltage_unit"]
    fixed = np.column_stack((frozen["examples_and_prior_drive"], frozen["worst_drive"].T))
    native = len(basis["mass"])
    old = np.r_[basis["kept"], np.arange(native, nb)]
    rows, rates, virtual, missing, closed, energy = [], [], [], [], [], []
    nold = len(old)
    parent_H = H[np.ix_(old, old)]
    parent_scale = np.sqrt(np.diag(parent_H))
    parent_L = cholesky(parent_H / np.outer(parent_scale, parent_scale), lower=True)
    for name, use in trial_masks(labels):
        keep = np.r_[old, nb + np.flatnonzero(use)]
        A = H[np.ix_(keep, keep)]
        scale = np.sqrt(np.diag(A))
        # Keep exactly the same parent field in every nested trial.
        # The lower-right factor measures new fields orthogonal to it.
        L = np.zeros_like(A)
        L[:nold, :nold] = parent_L
        if len(keep) != nold:
            d = scale[nold:]
            B = A[:nold, nold:] / np.outer(parent_scale, d)
            U = solve_triangular(parent_L, B, lower=True)
            L[nold:, :nold] = U.T
            L[nold:, nold:] = cholesky(A[nold:, nold:] / np.outer(d, d) - U.T @ U, lower=True)
        load = solve_triangular(L, -e[keep] / scale[:, None], lower=True)
        r = np.zeros((end, e.shape[1]))
        r[keep] = solve_triangular(L, load, lower=True, trans="T") / scale[:, None]
        error = np.linalg.norm(A @ r[keep] + e[keep]) / np.linalg.norm(e[keep])
        # The original eight virtual rows are deliberately NOT solved.
        # Their Schur complement gives a rate error lower bound in H.
        cross = H[end:, keep] / scale
        S = H[end:, end:] - cross @ cho_solve((L, True), cross.T)
        np.linalg.cholesky(S)
        virtual.append(unit * (e_test + H[end:, :end] @ r))
        missing.append(S)
        closed.append(
            (basis["arc_V"] + unit * (p["flux"][:, :end] + t["flux"][:, :end]) @ r) @ fixed
        )
        step = r @ fixed
        values = []
        for h in (p["energy"], t["energy"]):
            x, y = step[:nb], step[nb:]
            values.append(
                [
                    np.sum(x * (h[:nb, :nb] @ x), 0),
                    2 * np.sum(x * (h[:nb, nb:end] @ y), 0),
                    np.sum(y * (h[nb:end, nb:end] @ y), 0),
                ]
            )
        work = -np.sum(step * (e @ fixed), 0)
        # The old coordinates come first. In Cholesky field coordinates
        # the extension is orthogonal: its positive incremental energy
        # does not require subtracting two large raw current vectors.
        field = load @ fixed
        np.testing.assert_allclose(np.sum(field**2, axis=0), work, rtol=2e-7, atol=0)
        if not rates:
            base_work = np.sum(field**2, axis=0)
        else:
            np.testing.assert_allclose(
                base_work + np.sum(field[len(old) :] ** 2, axis=0), work, rtol=2e-7, atol=0
            )
        # Preserve the independent P/T component-energy discrepancy;
        # signed self and mutual terms can cancel in these coordinates.
        split_error = np.max(abs(np.sum(values, axis=(0, 1)) / work - 1))
        rates.append(r)
        energy.append(values)
        rows.append(
            dict(
                name=name,
                count=len(keep),
                equation_residual=float(error),
                component_energy_relative_difference=float(split_error),
                minimum_scaled_cholesky_pivot=float(np.min(np.diag(L) ** 2)),
            )
        )
        print(name, len(keep), f"equation {error:.3g}", flush=True)
    write_packet(
        output,
        dict(
            rate=rates,
            work=e,
            virtual_equation_V=virtual,
            virtual_complement=missing,
            original_perimeters_V=closed,
            fixed_drives=fixed,
            parent_mutual_added_rate_energy_PT=energy,
        ),
        dict(
            scope=__doc__,
            geometry_sha256=gh,
            voltage_unit=unit,
            trials=rows,
            added_labels=labels,
            parent_labels=bm["footprint_settings"]["current_labels"],
            poloidal_rule=[field_degree or pm["rule"][0], *pm["rule"][1:]],
            toroidal_rule=tm["rule"],
            source_order=order,
            inherited_order=inherited_order if inherited_order is not None else pm["rule"][3],
            current_history="Instantaneous switch in the same reference state, not a new trajectory.",
            fixed_drive_columns="two examples, previous target drive, five pre-enrichment group extrema",
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("folder", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--poloidal", choices=["coarse", "fine"], required=True)
    parser.add_argument("--toroidal", choices=["fine", "refined"], required=True)
    parser.add_argument("--order", type=int, required=True)
    parser.add_argument("--inherited-order", type=int)
    parser.add_argument("--field-degree", type=int, choices=[60, 72])
    solve(**vars(parser.parse_args()))
