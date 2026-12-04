"""Measure toroidal flux on forty finite IGRF ribbons by reciprocity.

Solve the shell Poisson problem for the observing currents, not each
trial current. The resulting linear map can measure any saved rate.
No circuit enters the magnetic evolution. Keep the shell radii fixed
when refining the representation on each sphere.
"""

import argparse
from pathlib import Path

import numpy as np
from extend_longitude_potentials import write_packet
from localized_cap_currents import CapFootprints
from longitude_current_shell_work import physical_current_sources
from open_cap_observer import footprints, independent_cap_paths
from regular_cap_enrichment import parent_cap_sources
from regular_cap_magnetic_work import closed_shell_loads
from scipy.special import roots_legendre
from scripts.tools.closed_ribbon_bundle import _density
from scripts.tools.observe_coupled_fields import read_arrays
from shell_current import cap_coordinate, shell_current_source
from surface_form import fourier


def footprint_loads(form, r, nodes, w):
    """Pair translated footprints with the tensor-product tests."""
    loads = []
    for leg, angle, longitude, _ in nodes:
        patch = form.charts.index(("cap", leg))
        shape = (2, len(w), len(w))
        angle = angle.reshape(shape)[:, :, 0]
        longitude = longitude.reshape(shape)[:, 0, :]
        q = cap_coordinate(angle.ravel(), r)[0]
        M = form.meridional_values(np.full(len(q), patch), q).reshape(2, len(w), -1)
        U = fourier(longitude.ravel(), (form.width - 1) // 2)[0].reshape(2, len(w), -1)
        # Upper test current flows inward at end 0 and outward at 1.
        ends = (w @ M)[:, :, None] * (w @ U)[:, None, :]
        loads.append(ends[1] - ends[0])
    return np.stack(loads, axis=-1)


def physical_current_pairings(src, psi, closed, local):
    """Pair shell potentials with all volume FACs and sheet currents."""
    flat = psi.reshape(-1, psi.shape[-1])
    native = []
    for j in range(0, psi.shape[-1], 8):
        u = psi[..., j : j + 8]
        trace = np.stack((u, np.zeros_like(u)), axis=-2)
        native.append(src.source_adjoint(trace).T)
    native = np.vstack(native)
    pieces = [flat.T @ b.reshape(len(flat), -1) for b in (*closed, local)]
    return np.column_stack((native[:, :83], *pieces[:-1], native[:, 83:], pieces[-1]))


def measure(folder, output, refined, grazing=False):
    """Integrate physical source flux against each test potential."""
    pr = {}

    def packet(name, keys):
        return read_arrays(folder / (name + "-20261125.npz"), pr, keys=keys)

    geo, native, compact, gh = physical_current_sources(folder, pr)
    full, _ = parent_cap_sources(folder, geo, native, pr)
    radial, rm = packet("regular-open-cap-p3m5-toroidal-fine", ["radii", "weights"])
    work, wm = packet("cap-trace-T-refined" if grazing else "cap-band1-tensor5-T-fine", ["energy"])
    _, om = packet("open-cap-500km-flux-fine", [])
    assert gh == rm["geometry_sha256"] == wm["geometry_sha256"] == om["geometry_sha256"]
    radius = om["units"]["reference_radius_m"]
    paths = (
        om["paths"]
        + independent_cap_paths(geo, radius)
        + independent_cap_paths(geo, radius, prospective=True)
    )
    order = wm["footprint_settings"]["source_order"]
    nodes, _ = footprints(geo, paths, om["width_km"], radius, order)
    nodes = nodes[len(paths) :]
    z, w = roots_legendre(order)
    w *= _density(z)
    # Tensor products below are the actual distributed test currents.
    for _, a, v, charge in nodes:
        expected = np.outer(w, w)
        np.testing.assert_array_equal(charge.reshape(2, order, order), [-expected, expected])
        np.testing.assert_array_equal(np.diff(a.reshape(2, order, order), axis=2), 0)
        np.testing.assert_array_equal(np.diff(v.reshape(2, order, order), axis=1), 0)
    if grazing:
        from grazing_current_trials import full_trial

        trial, settings = full_trial(folder, 16)
        caps = CapFootprints(
            geo,
            trial.patches[: -len(settings["held_out_paths"])],
            bands=trial.bands,
            transfers=trial.transfers,
        )
        labels = settings["current_labels"]
    else:
        caps, labels = CapFootprints.ring(
            geo, 16, 12, quadratic=True, whole=True, refinement=(1, 5)
        )
        labels = labels.tolist()
    assert labels == wm["footprint_settings"]["current_labels"]
    rule = [48, 48, 224, 10] if refined else wm["rule"]
    end = len(work["energy"]) - len(om["paths"])
    flux = np.zeros((len(paths), end))
    for i, (r, dr) in enumerate(zip(radial["radii"], radial["weights"], strict=True)):
        src = shell_current_source(geo, full, r, rule)
        form = src.form
        form.factor()
        tests = footprint_loads(form, r, nodes, w)
        if i == 0:
            # Independent, unreduced surface pairing at the same nodes.
            direct = CapFootprints(geo, nodes[:4]).shell_load(form, r)
            np.testing.assert_allclose(tests[..., :4], direct, rtol=1e-11, atol=2e-13)
        psi = form.solve(tests)
        closed = closed_shell_loads(form, r, rule[-1], compact)
        local = caps.shell_load(form, r)
        flux += dr * physical_current_pairings(src, psi, closed, local)
        if i % 24 == 0:
            print("Toroidal flux shell", i + 1, "/", len(radial["radii"]), flush=True)
    reference = work["energy"][end:, :end]
    difference = float(np.linalg.norm(flux[:8] - reference) / np.linalg.norm(reference))
    if rule == wm["rule"]:
        np.testing.assert_allclose(flux[:8], reference, rtol=2e-10, atol=2e-13)
    write_packet(
        output,
        dict(flux=flux),
        dict(
            scope=__doc__,
            rule=rule,
            geometry_sha256=gh,
            paths=paths,
            width_km=om["width_km"],
            source_labels=labels,
            shells=len(radial["radii"]),
            original_virtual_block_relative_change=difference,
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--refined", action="store_true")
    parser.add_argument(
        "--grazing", action="store_true", help="Include the bounded edge currents."
    )
    measure(**vars(parser.parse_args()))
