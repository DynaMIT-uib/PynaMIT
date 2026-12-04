"""Toroidal magnetic work and ribbon flux of the regular cap FACs.

On each sphere solve -Delta_S psi = j_r, with the conserved IGRF tube
flux as source. In normalized units the field is -n x grad_S psi.
Pair psi with the old FACs and sheets for every toroidal cross term and
with the oriented ribbon legs for flux. This is one magnetic component.
Shell samples are neither the total inductance nor a new trajectory.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from current_basis import CurrentBasis
from experiments.igrf.closed_tube_currents import (
    local_longitude_shell_load,
    longitude_shell_load,
    meridional_shell_load,
)
from experiments.igrf.current_harmonics import shell_current_operator
from experiments.igrf.toroidal_energy import gap_shell_quadrature
from extend_longitude_potentials import write_packet
from global_current_refinement import extension_modes
from kompe import SHBasis
from longitude_current_shell_work import physical_current_sources
from scipy.linalg import eigvalsh
from scripts.tools.check_igrf_spectral_energy import source_pairings
from scripts.tools.check_igrf_tube_field import tube_jacobian
from scripts.tools.closed_ribbon_bundle import ClosedRibbonBundle
from scripts.tools.observe_coupled_fields import OUTER, read_arrays
from scripts.tools.observe_native_ribbon_flux import ribbon_edges
from scripts.tools.prepare_toroidal_ribbon_flux import leg_difference_loads
from shell_current import shell_current_source


def bundle_loads(form, radius, bundles):
    """Finite closed field-line currents as radial flux on a sphere."""
    return np.stack(
        [
            b.shell_source_load(form, radius, meridian_order=12, longitude_order=40)
            for b in bundles
        ],
        axis=-1,
    )


def closed_shell_loads(form, radius, order, compact):
    """Assemble the five compact and 85 distributed closed returns."""
    meridian = meridional_shell_load(form, radius, 3, 3, quadrature_order=order)
    phase = longitude_shell_load(form, radius, 16, quadrature_order=order)
    local = local_longitude_shell_load(form, radius, 8, 32, quadrature_order=order)
    extra, _ = extension_modes()
    return (
        bundle_loads(form, radius, compact[:5]),
        meridian[..., ~extra],
        phase[..., :16],
        local,
        meridian[..., extra],
        phase[..., 16:],
    )


def observed_shell_loads(form, radius, edges, incidence, finite):
    """Twelve sharp paths and five finite closed circuits."""
    crossings = [
        i
        for i, (region, _, u, _) in enumerate(edges)
        if radius < (u if region == "closed" else OUTER)
    ]
    sharp = leg_difference_loads(form, radius, [edges[i] for i in crossings], incidence[crossings])
    return sharp, bundle_loads(form, radius, finite)


def shell_work(geometry, current, first, radius, rule, compact, finite, edges, incidence):
    """Toroidal self work, mutual work and flux per unit radius."""
    source = shell_current_source(geometry, current, radius, rule)
    form, order = source.form, rule[-1]
    added = np.arange(first, source.count)
    # Each RHS is one physical FAC, independent of drive or equilibrium.
    rhs = source.source_load(np.eye(source.count)[:, added])[..., 0, :]
    form.factor()
    psi = form.solve(rhs)
    flat = psi.reshape(-1, len(added))
    self_work = rhs.reshape(flat.shape).T @ flat

    # Compute the native source adjoint and the physical field integrals
    # in batches; a Cartesian gradient on the entire shell is large.
    native_work = np.empty((source.count, len(added)))
    field_work = np.empty_like(self_work)
    field_squared = np.empty(len(added))
    for i in range(0, len(added), 4):
        subset = slice(i, min(i + 4, len(added)))
        scalar = psi[..., subset]
        trace = np.zeros((*form.shape, 2, scalar.shape[-1]))
        trace[..., 0, :] = scalar
        native_work[:, subset] = source.source_adjoint(trace)
        gradient = form.gradient(scalar)
        field_squared[subset] = np.einsum("qv,qvcf,qvcf->f", form.weights, gradient, gradient)
        work = form.gradient_work(gradient)
        field_work[:, subset] = flat.T @ work.reshape(len(flat), -1)

    def pair(load):
        return load.reshape(len(flat), -1).T @ flat

    # Same ordering as the 173 parent source columns. The extra closed
    # returns are not members of the original 83-column native source.
    closed = closed_shell_loads(form, radius, order, compact)
    parent = np.vstack((native_work[:first], *(pair(load) for load in closed)))
    # Reverse the roles of source and test for two actual closed FACs.
    controls = [0, 8]
    reciprocal = form.solve(closed[2][..., controls]).reshape(len(flat), -1).T @ rhs.reshape(
        flat.shape
    )
    sharp, wide = observed_shell_loads(form, radius, edges, incidence, finite)
    # Near-cancelling currents cannot use self and mutuals from
    # different integration grids. Evaluate ALL currents and ribbons
    # through the same square root of the inverse shell Laplacian.
    eye = np.eye(source.count)
    original = np.empty((*form.shape, first))
    for j in range(0, first, 12):
        part = slice(j, min(j + 12, first))
        original[..., part] = source.source_load(eye[:, part])[..., 0, :]
    all_loads = np.concatenate((original, *closed, rhs), axis=-1)
    W = form.poisson_work_factor(all_loads)
    test = form.poisson_work_factor(np.concatenate((sharp, wide), axis=-1))
    return dict(
        all_current_gram=W.T @ W,
        all_circuit_flux=test.T @ W,
        self_work=self_work,
        field_work=field_work,
        field_squared=field_squared,
        native_self=native_work[first:],
        parent_mutual=parent,
        closed_control=pair(closed[2][..., controls]),
        reversed_closed_control=reciprocal,
        sharp_flux=pair(sharp),
        finite_flux=pair(wide),
        raw_net_current=source.net_source[0, added],
    )


def cap_sources(geo, gh, coverage, provenance):
    """Load the identical physical current columns for both solvers."""
    prep, cfg = read_arrays(coverage, provenance, keys=["native_cap_modes", "labels_leg_p_phase"])
    assert cfg["geometry_sha256"] == gh
    labels = prep["labels_leg_p_phase"]
    keep = (labels[:, 1] <= 2) & (labels[:, 2] <= 6)
    basis = CurrentBasis(geo, **cfg["current_basis"])
    src = basis.coordinates()
    added = prep["native_cap_modes"][:, keep]
    np.testing.assert_allclose(added, basis.regular_cap_modes(2, 3), atol=2e-13, rtol=2e-13)
    for name in ("regular", "logarithmic", "lifting"):
        src[name] = src[name] @ added
    src["count"] = added.shape[1]
    return src, labels[keep], cfg["sha256"]


def prepare(folder, coverage, output, rule, radii=None, radial_rule=None, cache=None, probes=None):
    """Sample shells or integrate over every current's support."""
    provenance = {}
    geo, old, compact, gh = physical_current_sources(folder, provenance)
    added, labels, coverage_sha = cap_sources(geo, gh, coverage, provenance)
    if probes is not None:
        tests, tm = read_arrays(probes, provenance, keys=["test_coefficients"])
        cap, cm = read_arrays(coverage, provenance, keys=["native_cap_modes"])
        assert tm["geometry_sha256"] == gh
        test_modes = cap["native_cap_modes"] @ tests["test_coefficients"][:, 2:]
        primitive = CurrentBasis(geo, **cm["current_basis"]).coordinates()
        for name in ("regular", "logarithmic"):
            added[name] = np.column_stack((added[name], primitive[name] @ test_modes))
        added["count"] += test_modes.shape[1]
    nold = old["regular"].shape[1]
    # The toroidal shell source uses just regular and logarithmic maps.
    current = dict(old, count=nold + added["count"])
    for name in ("regular", "logarithmic"):
        current[name] = np.column_stack((old[name], added[name]))

    def config(stem):
        file = folder / (stem + "-20261119.json")
        raw = file.read_bytes()
        provenance[str(file)] = hashlib.sha256(raw).hexdigest()
        report = json.loads(raw)
        assert report["geometry_sha256"] == gh
        return report

    paths = config("full-103-native-toroidal-flux-on-the-original-twelve-k48-rad80")["paths"]
    bundles = config("five-closed-circuits-field-weights-r36-q40")["bundles"]
    finite = [ClosedRibbonBundle(**b) for b in bundles]
    edges, incidence = ribbon_edges(
        [
            dict(region=region, leg=leg, apex_bounds=u, longitude_bounds=v)
            for region, leg, _, _, u, v in paths
        ]
    )
    weights = None
    if radial_rule is not None:
        # Split where an observing leg stops or a finite return changes
        # support. Between edges the integrand is smooth in apex angle.
        cuts = np.unique(
            [u for reg, _, u, _ in edges if reg == "closed"]
            + [u for b in compact[:5] + finite for u in (b.apex - b.du, b.apex + b.du)]
        )
        radii, weights = gap_shell_quadrature(
            radial_rule[0], apex_edges=cuts, min_panel_order=radial_rule[1]
        )
    key = hashlib.sha256(
        json.dumps(
            [
                gh,
                coverage_sha,
                list(rule),
                list(radii),
                provenance,
                hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            ],
            sort_keys=True,
        ).encode()
    ).hexdigest()
    if cache is not None:
        cache.mkdir(exist_ok=True)
    values, rows = [], []
    for i, radius in enumerate(radii):
        target = cache / (float(radius).hex() + ".npz") if cache is not None else None
        if target is not None and target.exists():
            with np.load(target) as saved:
                assert str(saved["key"]) == key
                w = {k: saved[k] for k in saved.files if k != "key"}
        else:
            w = shell_work(geo, current, nold, radius, rule, compact, finite, edges, incidence)
            if target is not None:
                partial = target.with_suffix(".partial")
                with partial.open("wb") as f:
                    np.savez_compressed(f, key=key, **w)
                partial.replace(target)
        values.append(w)
        self_work = w["self_work"]
        rows.append(
            dict(
                radius=radius,
                raw_net_current_max=float(abs(w["raw_net_current"]).max()),
                self_vs_field_relative=float(
                    np.linalg.norm(self_work - w["field_work"]) / np.linalg.norm(self_work)
                ),
                self_vs_adjoint_relative=float(
                    np.linalg.norm(self_work - w["native_self"]) / np.linalg.norm(self_work)
                ),
                diagonal_vs_field_relative=float(
                    np.max(abs(w["field_squared"] / self_work.diagonal() - 1))
                ),
                reciprocal_control_relative=float(
                    np.linalg.norm(w["closed_control"] - w["reversed_closed_control"])
                    / np.linalg.norm(w["closed_control"])
                ),
                minimum_rayleigh=float(np.linalg.eigvalsh((self_work + self_work.T) / 2)[0]),
            )
        )
        if len(radii) <= 5 or i % 10 == 0:
            print(i + 1, "/", len(radii), rows[-1], flush=True)
    data = {k: np.stack([v[k] for v in values]) for k in values[0]}
    if weights is not None:
        data = {k: np.einsum("r,r...->...", weights, v) for k, v in data.items()}
    write_packet(
        output,
        dict(
            radii=radii,
            **({"weights": weights} if weights is not None else {}),
            source_labels=labels,
            **data,
        ),
        dict(
            scope=__doc__,
            geometry_sha256=gh,
            current_coverage_sha256=coverage_sha,
            additional_probes_sha256=tm["sha256"] if probes is not None else None,
            rule=rule,
            radial_rule=radial_rule,
            paths=paths,
            bundles=bundles,
            rows=rows,
            provenance=provenance,
        ),
        source=__file__,
    )


def harmonic_check(folder, coverage, reference, output, order, nv):
    """Test the shell energy with an independent harmonic Poisson solve.

    j_lm is the radial component of the transported Cartesian current.
    The shell potential is r² j_lm/[l(l+1)]. Its magnetic work is
    diagonal in Schmidt harmonics, *not* in current coordinates.
    Check arbitrary linear combinations, not just each FAC in isolation.
    """
    pr = {}
    geo, _, _, gh = physical_current_sources(folder, pr)
    src, labels, coverage_sha = cap_sources(geo, gh, coverage, pr)
    ref, rm = read_arrays(reference, pr, keys=["radii", "source_labels", "self_work"])
    assert rm["geometry_sha256"] == gh and rm["current_coverage_sha256"] == coverage_sha
    np.testing.assert_array_equal(labels, ref["source_labels"])
    for calculation in (shell_current_operator, source_pairings, tube_jacobian):
        file = Path(calculation.__code__.co_filename)
        pr[str(file)] = hashlib.sha256(file.read_bytes()).hexdigest()
    bands = np.array([8, 16, 32, 64])
    harmonics = SHBasis(int(bands[-1]), int(bands[-1]), legendre_method="scipy")
    ell = np.asarray(harmonics.n)
    inv = (4 * np.pi / (2 * ell + 1)) / (ell * (ell + 1))
    self_work, results = [], []
    for radius, H in zip(ref["radii"], ref["self_work"], strict=True):
        current, _ = shell_current_operator(
            geo, harmonics, radius, src, order=order, longitudes=nv, method="ducc"
        )
        jr = current(np.eye(src["count"]))[0]
        scores = []
        for L in bands:
            low = ell <= L
            fields = (radius**2 * np.sqrt(inv[low]))[:, None] * jr[low]
            S = fields.T @ fields
            self_work.append(S)
            # Symmetrize only for the Rayleigh diagnostic.
            energy = (H + H.T) / 2
            error = eigvalsh(energy - S, energy)
            scores.append(
                dict(
                    degree=int(L),
                    frobenius_relative=float(np.linalg.norm(H - S) / np.linalg.norm(H)),
                    minimum_relative_deficit=float(error[0]),
                    maximum_relative_deficit=float(error[-1]),
                )
            )
        results.append(dict(radius=float(radius), bands=scores))
        print(float(radius), scores[-1], flush=True)
    write_packet(
        output,
        dict(
            radii=ref["radii"],
            degrees=bands,
            source_labels=labels,
            self_work=np.stack(self_work).reshape(
                len(results), len(bands), len(labels), len(labels)
            ),
        ),
        dict(
            scope=harmonic_check.__doc__,
            geometry_sha256=gh,
            native_shell_sha256=rm["sha256"],
            current_coverage_sha256=coverage_sha,
            source_rule=[order, nv],
            rows=results,
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(required=True)
    native = commands.add_parser("native")
    spectral = commands.add_parser("harmonics")
    for cmd, action in ((native, prepare), (spectral, harmonic_check)):
        for name in ("folder", "coverage", "output"):
            cmd.add_argument(name, type=Path)
        cmd.set_defaults(action=action)
    choose = native.add_mutually_exclusive_group(required=True)
    choose.add_argument("--radii", nargs="+", type=float)
    choose.add_argument("--radial-rule", nargs=2, type=int, metavar=("GLOBAL", "PANEL"))
    native.add_argument("--cache", type=Path)
    native.add_argument(
        "--probes",
        type=Path,
        help="Append the trial currents from this source-coefficient packet.",
    )
    native.add_argument(
        "--rule", nargs=4, type=int, required=True, metavar=("INTERVALS", "M", "NV", "Q")
    )
    spectral.add_argument("--reference", required=True, type=Path)
    spectral.add_argument("--order", required=True, type=int)
    spectral.add_argument("--nv", required=True, type=int)
    args = vars(p.parse_args())
    args.pop("action")(**args)
