"""The same potential-source integral for basis fields and probes.

Each side supplies (positions, longitude tangents, weighted charges).
The last charge axis lists physical fields: unit basis fields assemble
a matrix; contracted coefficients give selected states or rates.
Checkpointing and progress change execution only, never the integral.
"""

import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
from potential_source_energy import (
    potential_source_kernel,
    relative_source_curve_energy,
    source_curve_energy,
)
from scipy.integrate import quad_vec
from scipy.sparse import issparse


def relative_curve_pairing(targets, sources, *, radius, rtol, atol=0, batch_size=32):
    """Direct periodic integral in absolute and relative longitude.

    Set source longitude to v+delta. FFT phase shifts evaluate the
    SAME sampled source curves and densities at v+delta; a trapezoidal
    rule integrates the smooth absolute coordinate v. Adaptive Gauss
    integration resolves the relative coordinate delta, split at zero
    for coincident-curve cusps. No fitted distance model, subtraction,
    displaced point or singularity width enters this bounded kernel.

    Divide the absolute tolerance budget between active curve blocks.
    Return the pairing and the sum of block quadrature-error estimates.
    Refine the absolute longitude grid separately. The error estimate
    covers delta integration only, not source or spatial accuracy.
    """
    n = targets[0].shape[1]
    if sources[0].shape[1] != n:
        raise ValueError("Source curves must share the target longitude grid.")
    target_charge, source_charge = (
        a.tocsr() if issparse(a) else a.reshape(-1, a.shape[-1]) for a in (targets[2], sources[2])
    )
    gram = np.zeros((target_charge.shape[-1], source_charge.shape[-1]))
    modes = np.arange(n // 2 + 1)
    source_blocks = []
    for start in range(0, len(sources[0]), batch_size):
        block = source_charge[start * n : (start + batch_size) * n]
        columns = (
            np.unique(block.indices)
            if issparse(block)
            else np.flatnonzero(np.any(block != 0, axis=0))
        )
        if not len(columns):
            continue
        density = block[:, columns]
        density = density.toarray() if issparse(density) else density
        values = np.concatenate(
            (
                sources[0][start : start + batch_size] / radius,
                density.reshape(-1, n, len(columns)) * n / (2 * np.pi),
            ),
            axis=-1,
        )
        source_blocks.append((columns, np.fft.rfft(values, axis=1)))
    active = [
        i
        for i in range(len(targets[0]))
        if (
            target_charge[i * n : (i + 1) * n].nnz
            if issparse(target_charge)
            else np.any(target_charge[i * n : (i + 1) * n] != 0)
        )
    ]
    uncertainty, evaluations, completed = 0.0, 0, 0
    started = perf_counter()
    for index in active:
        points = targets[0][index] / radius
        charge = target_charge[index * n : (index + 1) * n]
        columns = (
            np.unique(charge.indices)
            if issparse(charge)
            else np.flatnonzero(np.any(charge != 0, axis=0))
        )
        if not len(columns):
            continue
        charge = charge[:, columns]
        charge = charge.toarray() if issparse(charge) else charge
        for source_columns, spectrum in source_blocks:

            def integrand(delta, spectrum=spectrum, points=points, charge=charge):
                shifted = np.fft.irfft(
                    spectrum * np.exp(1j * modes * delta)[None, :, None], n=n, axis=1
                )
                chord = np.linalg.norm(points - shifted[:, :, :3], axis=-1)
                potential = np.einsum(
                    "sv,svf->vf", potential_source_kernel(chord, radius), shifted[:, :, 3:]
                )
                return charge.T @ potential

            value, error, info = quad_vec(
                integrand,
                -np.pi,
                np.pi,
                points=[0],
                epsabs=atol / (len(active) * len(source_blocks)),
                epsrel=rtol,
                full_output=True,
            )
            if not info.success:
                raise ArithmeticError(
                    f"Relative-longitude quadrature: {info.message} "
                    f"Estimated error {error:g}, pairing norm {np.linalg.norm(value):g}."
                )
            gram[np.ix_(columns, source_columns)] += value
            uncertainty += error
            evaluations += info.neval
        completed += 1
        if completed % 16 == 0:
            print(
                "Relative pairing",
                completed,
                "active curves; seconds",
                round(perf_counter() - started, 1),
                flush=True,
            )
    return gram, dict(absolute_error_estimate=uncertainty, evaluations=evaluations)


def curve_pairing(targets, sources, *, radius, order, checkpoint=None, method="chord"):
    """Integrate both field axes in bounded, restartable curve blocks.

    No transpose substitution, symmetry repair or small-value pruning.
    Checkpoints verify actual fields, rules and implementation, not
    merely filenames. Without a checkpoint no file is written.
    """
    started = perf_counter()
    if method not in ("chord", "relative"):
        raise ValueError("Choose chord-model or direct relative-longitude quadrature.")
    integrate = source_curve_energy if method == "chord" else relative_source_curve_energy
    first, gram = 0, np.zeros((targets[2].shape[-1], sources[2].shape[-1]))
    if checkpoint is not None:
        checkpoint = Path(checkpoint)
        signature = dict(
            radius=radius,
            order=order,
            method=method,
            numpy=np.__version__,
            scipy=scipy.__version__,
        )
        for name, curves in (("targets", targets), ("sources", sources)):
            signature[name] = []
            for a in curves:
                parts = (a.data, a.indices, a.indptr) if issparse(a) else (a,)
                digest = hashlib.sha256()
                for part in parts:
                    digest.update(memoryview(np.ascontiguousarray(part)).cast("B"))
                signature[name].append(
                    dict(
                        shape=list(a.shape),
                        dtype=str(a.dtype),
                        sparse=issparse(a),
                        sha256=digest.hexdigest(),
                    )
                )
        signature["code"] = [
            hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (Path(__file__), Path(__file__).with_name("potential_source_energy.py"))
        ]
        if checkpoint.exists():
            with np.load(checkpoint) as saved:
                if json.loads(str(saved["signature"])) != signature:
                    raise ValueError(
                        "Changed curve-energy checkpoint inputs; use a fresh output path."
                    )
                first, gram = int(saved["next_curve"]), saved["gram"]
        checkpoint.parent.mkdir(exist_ok=True)
    for start in range(first, len(targets[0]), 32):
        stop = min(start + 32, len(targets[0]))
        n = targets[0].shape[1]
        charges = (
            targets[2][start * n : stop * n] if targets[2].ndim == 2 else targets[2][start:stop]
        )
        gram += integrate(
            targets[0][start:stop],
            targets[1][start:stop],
            charges,
            source_curves=sources,
            radius=radius,
            order=order,
        )
        if checkpoint is not None:
            pending = checkpoint.with_suffix(".pending.npz")
            np.savez_compressed(
                pending, gram=gram, next_curve=stop, signature=json.dumps(signature)
            )
            pending.replace(checkpoint)
        print(
            "Potential pairing",
            stop,
            "/",
            len(targets[0]),
            "curves; seconds",
            round(perf_counter() - started, 1),
            flush=True,
        )
    return gram
