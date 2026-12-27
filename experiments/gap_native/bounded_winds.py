"""Resolve the same winds on the subspace of bounded volume currents.

At a simple grazing point B_r/z has a nonzero limit. A bounded
ordinary volume density therefore requires j_r(0)=0 separately
on each cap. Both independent sheet currents remain available.
This is a control calculation. The leg-voltage predictions stay
passive and the physical boundary law is unchanged.
"""

import json
import sys
from pathlib import Path

import numpy as np
from kompe import SHBasis
from scipy.linalg import qr

from experiments.gap_native import changing_winds as W
from experiments.gap_native import steady_longitude as S
from experiments.gap_native import wind_modes
from experiments.gap_native.cap_extension import CAP
from experiments.gap_native.changing_report import ground_rms_nT
from experiments.gap_native.common_checks import power


def bounded_space(direct, order):
    """Eliminate exactly one rim value per leg and Fourier phase.

    Work in the energy-scaled coordinates. The sampled trace
    already contains the signed field slope and the net-current
    constraint. Both change the map from modes to physical values.
    """
    count = 2 * (2 * order + 1)
    trace = direct.reshape(-1, direct.shape[-1])
    if min(trace.shape) <= count:
        raise ValueError("Resolve each phase and leave free currents.")
    Q, R, _ = qr(trace.T, mode="full", pivoting=True)
    diagonal = abs(R.diagonal())
    if diagonal[count - 1] <= 1e-10 * diagonal[0] or diagonal[count] > 1e-12 * diagonal[0]:
        raise ArithmeticError("The rim trace has the wrong rank.")
    return Q[:, count:]


def bounded_wind(source, target, degree):
    """Recompute equilibrium, periodic and transient currents."""
    with np.load(source / "system.npz") as system:
        ids, scale, H, D, f = W.restrict(system, S.ALIGNED, degree, maximum=CAP)
        direct = system["ordinary_direct"][..., ids] * scale
        Z = bounded_space(direct, S.ALIGNED)
        H = Z.T @ (H @ Z)
        D = Z.T @ (D @ Z)
        equations = [
            (
                system[name + "_a"],
                (system[name + "_M"][..., ids] * scale) @ Z,
                (system[name + "_N"][..., ids] * scale) @ Z,
            )
            for name in ("ordinary", "through")
        ]
        force = Z.T @ f
        x, dx, q, fraction, diagnostics = wind_modes.response(H, D, force, equations)
        del H, D, equations
        y = Z @ x.real + 1j * (Z @ x.imag)
        rate = Z @ dx.real + 1j * (Z @ dx.imag)
        # All original equation residuals must be reactions of the
        # removed traces. Test the work against the physical states.
        _, _, H, D, f = W.restrict(system, S.ALIGNED, degree, maximum=CAP)
        residual = H @ rate.real + 1j * (H @ rate.imag)
        residual += D @ y.real + 1j * (D @ y.imag) - f[:, None]
        projected = np.linalg.norm(Z.T @ residual) / np.linalg.norm(f)
        reaction = np.abs(np.sum(y.conj() * residual, axis=0))
        work = reaction / abs(y.conj().T @ f)
        del H, D, Z
        limit = direct @ y
        voltage = q[: np.prod(direct.shape[:2])].reshape(limit.shape)
        pole = np.linalg.norm(limit) / np.linalg.norm(voltage)
        print(degree, "pole", pole, "projected", projected, "work", work.max(), "rate", fraction)
        if not (
            projected < 1e-8
            and max(work) < 1e-8
            and pole < 1e-7
            and fraction < 1
            and max(diagnostics["work"]) < 1e-8
            and diagnostics["initial_rate"] < 1e-8
            and diagnostics["equilibrium"] < 1e-10
        ):
            raise ArithmeticError("Check the bounded Galerkin solution.")
        diagnostics.update(
            projected=float(projected), work_reaction=work.tolist(), pole=float(pole)
        )
        W.save_response(
            target / f"wind-{S.ALIGNED}-{degree}", system, ids, scale, y, rate, q, fraction
        )
        (target / f"modes-{degree}.json").write_text(
            json.dumps(diagnostics, allow_nan=False) + "\n"
        )


def differences(source, target, n, degrees):
    """Measure the actual field difference and work of the error.

    Eliminated lower currents contain the same affine wind term
    in both runs. It cancels in their difference. Hall work
    drops out of the resulting real quadratic form.
    """
    x, delta, tests = [], [], []
    for p in degrees:
        name = f"wind-12-{p}.npz"
        with np.load(source / name) as ref, np.load(target / name) as bounded:
            y = np.vstack((ref["free"], ref["magnetic"]))
            x.append(y)
            delta.append(np.vstack((bounded["free"], bounded["magnetic"])) - y)
        tests.append(json.loads((target / f"modes-{p}.json").read_text()))
    x, delta = np.hstack(x), np.hstack(delta)
    shape = (len(degrees), -1)
    with np.load(source / "system.npz") as system:
        inner = system["inner"]
        ell = SHBasis(n, n).n
        ground = ground_rms_nT(ell, inner.T @ x)
        error = ground_rms_nT(ell, inner.T @ delta)
        del inner
        H = system["H"]
        energy = (power(delta.real, H) + power(delta.imag, H)) / 4
        reference = (power(x.real, H) + power(x.imag, H)) / 4
        del H
        D = system["D"]
        dissipation = (power(delta.real, D) + power(delta.imag, D)) / 2
        del D
    if np.min(energy) < 0 or np.min(dissipation) < 0:
        raise ArithmeticError("Negative energy or loss in the difference field.")
    return dict(
        reference_ground_nT=ground.reshape(shape).tolist(),
        ground_difference_nT=error.reshape(shape).tolist(),
        energy_difference_J=energy.reshape(shape).tolist(),
        relative_energy_norm=np.sqrt(energy / reference).reshape(shape).tolist(),
        difference_loss_W=dissipation.reshape(shape).tolist(),
        max_projected=max(t["projected"] for t in tests),
        max_reaction_work=max(max(t["work_reaction"]) for t in tests),
        max_initial_error=max(t["initial_rate"] for t in tests),
        max_modal_work=max(max(t["work"]) for t in tests),
    )


if __name__ == "__main__":
    source, target, degree = sys.argv[1:]
    bounded_wind(Path(source), Path(target), int(degree))
