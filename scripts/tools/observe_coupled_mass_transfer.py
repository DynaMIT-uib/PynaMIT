"""Measure the poloidal magnetic work on every state coordinate.

For two energy rules sharing the native toroidal and scalar self forms,
their difference is exactly the difference of these work vectors. Apply
the physical radial energy form to the two observed fields (equilibrium
and startup rate), then transpose the current and scalar source maps.
One shell at a time suffices; no time solve or electric data are used.
"""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
from kompe import SHBasis
from numpy.lib import format as npy
from scipy.fft import dct
from scripts.tools.observe_coupled_energy import (
    INNER,
    OUTER,
    CurrentBasis,
    load_tube_geometry,
    read_arrays,
    sphere_form,
    total_scalar_trace,
)
from scripts.tools.observe_coupled_fields import igrf_snapshot, shell_current_operator

# isort: split
from coupled_work import SurfaceForm, lower_current, upper_current
from experiments.igrf.spectral_energy import (
    harmonic_energy_operator,
    radial_energy_blocks,
    scalar_harmonic_operator,
    source_scalar_operator,
)
from surface_resolvent import scalar_refinement_operator


def poloidal_coupling_work(degrees, blocks, traces, jdf):
    """Work on total chi, U and DF current; omit native self sectors.

    The upper-current image, lower ball, current self, lower--upper and
    both current--potential cross terms remain in the radial blocks.
    """
    nr = len(jdf)
    rows = np.r_[0, 1, 2 + nr : 2 + 2 * nr]
    coupling = blocks[:, rows][:, :, rows]
    ell = np.unique(degrees)
    norm = 4 * np.pi / (2 * ell + 1)
    coupling[:, 0, 0] -= INNER * norm * ell * (ell + 1) / (2 * ell + 1)
    coupling[:, 1, 1] -= OUTER * norm * ell
    values = np.concatenate((traces, jdf))
    return harmonic_energy_operator(degrees, coupling)(values)


def selected_df_columns(archive, columns):
    """Stream just the selected toroidal-current source columns."""
    with zipfile.ZipFile(archive) as z, z.open("coefficients.npy") as stream:
        if npy.read_magic(stream) != (1, 0):
            raise ValueError("Expected the saved field observer's NPY v1 array.")
        shape, fortran, dtype = npy.read_array_header_1_0(stream)
        if fortran or len(shape) != 4 or shape[1] != 3:
            raise ValueError("Expected shell, jr/jcf/jdf, harmonic, field axes.")
        result = np.empty((shape[0], shape[2], len(columns)), dtype=dtype)
        row_bytes = int(np.prod(shape[1:])) * dtype.itemsize
        for shell in range(shape[0]):
            row = np.frombuffer(stream.read(row_bytes), dtype=dtype).reshape(shape[1:])
            result[shell] = row[2][:, columns]
    return result


def main():
    """Save the work and its independent field pairings."""
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("magnetic", "mass-rule", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    dst = a.output
    if dst.suffix != ".npz" or dst.exists() or dst.with_suffix(".json").exists():
        p.error("Choose a fresh NPZ/JSON pair.")
    provenance = {}

    def digest(path):
        with path.open("rb") as stream:
            provenance[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
        return provenance[str(path)]

    def read(path):
        digest(path)
        return json.loads(path.read_text())

    mag = read(a.magnetic.with_suffix(".json"))
    if digest(a.magnetic) != mag["sha256"]:
        raise ValueError("Changed independent volume reconstruction.")
    rule = read(a.mass_rule)
    opt = mag["options"]
    pol, proj = (rule["controls"]["energy"][k] for k in ("poloidal", "scalar_projection"))
    if not all(opt[k] == v for k, v in pol.items()) or not (
        opt["boundary_order"] == proj["order"] and opt["longitudes"] == proj["longitudes"]
    ):
        raise ValueError("The magnetic observation does not use this energy rule.")
    saved, tr = read_arrays(Path(opt["trajectory"]), provenance)
    gp = Path(tr["geometry"])
    if not (
        tr["sha256"] == mag["trajectory_sha256"]
        and tr["options"] == rule["options"]
        and tr["current_basis"] == rule["current_basis"]
        and digest(gp) == tr["provenance"][str(gp)] == rule["provenance"][str(gp)]
    ):
        raise ValueError("Compare the same physical state, geometry and spatial coordinates.")
    g = load_tube_geometry(gp)
    opts = tr["options"]
    cb = CurrentBasis(g, **tr["current_basis"]).coordinates()
    amp = np.column_stack((saved["amplitudes"][:, 0], saved["amplitude_rates"][:, 0]))
    trial = np.column_stack((saved["state"][:, 0], saved["rate"][:, 0]))
    nt = len(saved["times"])
    sub = {k: x[..., :1] for k, x in saved.items() if k.startswith(("lower_", "upper_"))}
    sub["times"] = saved["times"][:1]
    del saved
    basis = SHBasis(pol["degree"], pol["degree"], legendre_method="scipy")
    ell = np.asarray(basis.n)
    cols = [0, nt]
    with np.load(a.magnetic) as obs:
        np.testing.assert_array_equal(ell, obs["degrees"])
        measured_traces = obs["traces"][:, 0][..., cols]
    jdf = selected_df_columns(a.magnetic, cols)
    prep = Path(opts["steady"])
    if digest(prep) != tr["provenance"][str(prep)]:
        raise ValueError("Changed native boundary-source breakpoints.")
    with np.load(prep) as values:
        breaks = {
            k: values[k]
            for k in (
                "trial_lower_interface_intervals",
                "trial_lower_closed_knots",
                "trial_lower_cap_knots",
            )
            if k in values
        }

    def projection(side):
        upper = side == "upper"
        _, m, _, _, degree = opts[side + "_source"]
        form = sphere_form(
            g,
            upper=upper,
            intervals=proj["intervals"],
            m=m,
            degree=degree,
            order=proj["order"],
            longitudes=proj["longitudes"],
        )
        P, free = scalar_harmonic_operator(
            form, basis, radius=OUTER if upper else INNER, method=pol["method"]
        )
        return form, P, free

    traces = []
    for side in ("lower", "upper"):
        form, P, indices = projection(side)
        total = total_scalar_trace(sub, opts, form, upper=side == "upper")
        traces.append(P(total.reshape(-1, len(cols))[indices]))
        del form, P, total
    traces = np.stack(traces)
    trace_err = np.linalg.norm(traces - measured_traces, axis=1)
    nr = pol["radial_order"]
    if jdf.shape != (nr, len(ell), len(cols)):
        raise ValueError("Current source axes differ from the energy rule.")
    blocks = radial_energy_blocks(
        np.unique(ell), nr, green_order=pol["green_order"], energy_order=pol["energy_order"]
    )
    work = poloidal_coupling_work(ell, blocks, traces, jdf)
    del blocks
    pair = np.einsum("rhf,rhg->fg", traces, work[:2]) + np.einsum("rhf,rhg->fg", jdf, work[2:])
    del jdf
    print("Measured poloidal radial work", pol["degree"], flush=True)
    # Transpose the normalized Chebyshev transform of t*j_DF; all
    # current, sheet and logarithmic coordinates remain independent.
    t = np.sqrt(OUTER - INNER) * (1 + np.cos(np.pi * (np.arange(nr) + 0.5) / nr)) / 2
    weighted = dct(work[2:], type=3, axis=0) / nr * t[:, None, None]
    scalar_work = work[:2].copy()
    del work
    currents = np.zeros_like(amp)
    q = np.zeros((3, len(ell), len(cols)))
    for k, (radius, df) in enumerate(zip(OUTER - t * t, weighted, strict=True)):
        shell, _ = shell_current_operator(
            g,
            basis,
            radius,
            cb,
            order=pol["source_order"],
            longitudes=pol["longitudes"],
            method=pol["method"],
        )
        q[2] = df
        currents += shell.rmatmat(q.reshape(-1, len(cols)))
        if (k + 1) % 16 == 0:
            print("Transposed shell", k + 1, nr, flush=True)
    del weighted, shell, q
    field = igrf_snapshot()
    free_work = []
    for i, side in enumerate(("lower", "upper")):
        upper = i == 1
        sr = opts[side + "_source"]
        boundary = (
            upper_current(g, cb, sr[:4], degree=sr[4])
            if upper
            else lower_current(breaks, g, cb, field, sr[:4], degree=sr[4])
        )
        physical = boundary.form
        physical.factor()
        source, _ = source_scalar_operator(boundary)
        sk, sm, sd = opts[side + "_scalar"]
        scalar = SurfaceForm(
            physical.patch,
            physical.q,
            physical.dual,
            physical.normal,
            physical.weights,
            charts=physical.charts,
            intervals=sk,
            m=sm,
            degree=sd,
        )
        aux, P, indices = projection(side)
        tied, _ = scalar_refinement_operator(physical, aux, indices)
        independent, _ = scalar_refinement_operator(scalar, aux, indices)
        w = P.rmatmat(scalar_work[i])
        currents += source.rmatmat(tied.rmatmat(w))
        free_work.append((-1 if upper else 1) * independent.rmatmat(w))
        del aux, P, source, boundary, physical, scalar, tied, independent
    full = np.vstack((currents, *free_work))
    back = trial.T @ full
    relative = np.linalg.norm(pair - back) / np.linalg.norm(pair)
    if relative > 2e-8:
        raise ArithmeticError(f"Physical state and harmonic adjoint pairings disagree: {relative}")
    for fn in (
        main,
        radial_energy_blocks,
        shell_current_operator,
        source_scalar_operator,
        scalar_harmonic_operator,
        scalar_refinement_operator,
        total_scalar_trace,
    ):
        digest(Path(fn.__code__.co_filename))
    with dst.open("xb") as stream:
        np.savez_compressed(stream, work=full, harmonic_pairing=pair, state_pairing=back)
    report = dict(
        scope=__doc__,
        sha256=digest(dst),
        trajectory_sha256=tr["sha256"],
        geometry_sha256=tr["provenance"][str(gp)],
        rules=dict(poloidal=pol, projection=proj),
        columns=["equilibrium", "donor startup rate"],
        rows="FAC/sheets, lower and upper free scalars",
        relative_adjoint_replay=relative,
        trace_projection_change=trace_err.tolist(),
        harmonic_pairing=pair.tolist(),
        state_pairing=back.tolist(),
        provenance=provenance,
        full_model_accepted=False,
    )
    with dst.with_suffix(".json").open("x") as stream:
        json.dump(report, stream, indent=1, allow_nan=False)
        stream.write("\n")
    print("Saved full-coordinate poloidal coupling work", dst, flush=True)


if __name__ == "__main__":
    main()
