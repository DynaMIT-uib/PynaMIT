"""Inspect both one-sided fields of a paired IGRF wind solve.

Use the physical field on the gap side. Compare the resistive
voltage around a strip with the time derivative of the return
flux. Surface Faraday cancels the inductive part of the voltage
against the reciprocal part of the radial field. Also project
the complete fields on independent spherical harmonics.
"""

import json
import sys
from pathlib import Path

import numpy as np
from kompe import SHBasis
from kompe.constants import MU0

from experiments.gap_native import common_ribbons as B
from experiments.gap_native import order_study as S
from experiments.gap_native import paired_boundary as P
from experiments.gap_native import paired_igrf as I
from experiments.gap_native.igrf_pairing import RM
from experiments.gap_native.rim_dipole import OMEGA
from pynamit.simulation.electrodynamics.gap_currents import gap_current_items
from pynamit.simulation.electrodynamics.gap_inductance import cumulative_matrix


def rms(a):
    """Average amplitudes over samples, keeping the two winds."""
    return np.sqrt(np.mean(abs(a.reshape(-1, 2)) ** 2, axis=0))


def edge(values, z, first=0):
    """Extrapolate complex amplitudes on each leg before averaging."""
    use = slice(first, first + 5)
    matrix = np.vander(z[use] / z[first + 4], increasing=True)
    return np.einsum("i,bij...->bj...", np.linalg.solve(matrix.T, np.eye(5)[0]), values[:, use])


def strip_error(z, meridian, along, flux, *, jacobian=None, order=None):
    """Test Faraday voltage on quarter turns in apex longitude.

    Arrays have two legs, Gauss rows, longitudes and two winds.
    Integrate the meridian voltage and time derivative of
    magnetic flux over both halves of each strip in volts.
    """
    cols = along.shape[2]
    sign = np.array([-1, 1])[:, None, None, None]

    def arc(values):
        return B.arc(values.swapaxes(-1, -2), cols, starts=cols).squeeze(-2).swapaxes(-1, -2)

    difference = meridian - np.roll(meridian, -cols // 4, axis=2)
    rhs = arc(flux) - sign * difference
    if jacobian is not None:
        rhs *= jacobian[None, :, None, None]
    integrated = np.einsum("ij,bjkw->bikw", cumulative_matrix(len(z)) / 2, rhs)
    voltage = arc(along[1] - along[0])
    error = RM * (voltage - integrated.sum(axis=0))
    report = {
        str(target): dict(
            tau=float(z[i]),
            volts=rms(error[i]).tolist(),
            relative=(rms(error[i]) / rms(RM * voltage[i])).tolist(),
        )
        for target in (0.003, 0.03, 0.1, 0.4)
        for i in [np.argmin(abs(z - target))]
    }
    if order is not None:
        # Longitude in apex labels. The work solve only
        # constrains Fourier tests through the given order.
        wave = np.fft.fft(error, axis=1)
        wave[:, np.abs(np.fft.fftfreq(cols, 1 / cols)) > order] = 0
        resolved = np.fft.ifft(wave, axis=1)
        for value in report.values():
            i = np.argmin(abs(z - value["tau"]))
            value["in_order_V"] = rms(resolved[i]).tolist()
    return report


def radial_pole(z, er, jr, d, width, scale):
    """Compare z E_r with the net radial current prediction.

    On the two caps the first derivative in z of (F_N-F_S)/2
    is -R J (j_N+j_S)/2 at the rim. The singular voltage is
    produced by division by rho. The projected resistance,
    the area J and the normal field slope cancel, leaving
    the length d of the southward tangent. Use SI here.
    """
    kappa = 4 * scale / (RM * width**2)
    predicted = P.IMPEDANCE * RM * d[:, None] * jr.sum(axis=0) / (2 * kappa)
    weighted = z[None, :, None, None] * er
    observed = edge(weighted, z)
    # Estimate the constant term without prescribing the pole.
    fits = []
    for start in (0, 1, 2):
        use = slice(start, start + 5)
        extent = z[start + 4]
        V = np.vander(z[use] / extent, increasing=True)
        weights = np.linalg.solve(V.T, np.eye(5)[1]) / extent
        fits.append(np.einsum("i,bijw->bjw", weights, weighted[:, use]))
    return dict(
        predicted_uVm=(1e6 * rms(predicted)).tolist(),
        observed_uVm=(1e6 * rms(observed)).tolist(),
        difference_uVm=(1e6 * rms(observed - predicted)).tolist(),
        pole_fit_change_uVm=(1e6 * rms(observed - edge(weighted, z, 1))).tolist(),
        finite_mVm=(1e3 * rms(fits[0])).tolist(),
        finite_fit_change_mVm=(1e3 * rms(fits[1] - fits[0])).tolist(),
        shifted_fit_change_mVm=(1e3 * rms(fits[2] - fits[1])).tolist(),
    )


def observe(base, folder):
    """Measure charge, magnetic and voltage errors on native tubes."""
    spec = json.loads((folder / "upper.json").read_text())
    power = json.loads((folder / "winds.json").read_text())
    items = gap_current_items(spec["aligned"], S.CLOSED, spec["cap"])
    top, grid = I.native_grid(base, items, spec.get("nodes", (64, 64)))
    index, t, _, phi = grid
    z, jac = P.cap_map(t, spec.get("rim_slope", 1))
    basis = SHBasis(S.N, S.N)
    n = basis.n[:, None]
    with np.load(folder / "winds.npz") as raw:
        x, field = raw["fac"], raw["field"]
        beta = n * raw["P"] + MU0 * raw["v"]
        radial = n * ((n + 1) * raw["P"] - MU0 * raw["v"]) / RM
    rate = 1j * OMEGA
    with np.load(folder / "upper.npz") as load:
        flow = load["circulation"] @ x
        loop = RM**2 * (load["faraday"] @ ((n + 1) * beta)) * rate
    # Evaluate two solved phasors, without materializing all
    # particular sheets a second time.
    F0, G0, _ = P.particular(top, grid, np.column_stack((field.real, field.imag)))
    F0 = F0[:, :, :2] + 1j * F0[:, :, 2:]
    G0 = G0[:, :, :2] + 1j * G0[:, :, 2:]
    waves = np.zeros((len(n), 2), complex)
    curl = np.zeros_like(waves)
    residual = np.zeros_like(loop)
    reference = np.zeros_like(loop)
    poynting = np.zeros(2, complex)
    magnetic = np.zeros(2)
    ideal = np.zeros(2)
    measured = {}
    rows = P.blocks(
        top,
        grid,
        basis,
        spec["order"],
        spec["degree"],
        spec["width"],
        spec["apex_offset_m"],
        match_tilt=spec["match_tilt"],
    )
    for use, chart, w, psi, Fs, Gs, modes in rows:
        F = F0[:, use] + Fs @ flow
        G = G0[:, use] + Gs @ flow
        K = P.sheet(chart, F, G)
        Ea, El = P.resistance(chart, F + Fs @ loop, G + Gs @ loop)
        U, T, J, axis, unit = (chart[k] for k in ("U", "T", "J", "axis", "unit"))
        tau = chart["tau"][..., None]
        E0 = np.linalg.solve(np.stack((U, T), axis=2), np.stack((2 * tau * Ea, El), axis=2))
        Y, rotated = modes[:, :, 2], modes[:, :, :2]
        # B_t^- = J (mu0 K - (-J grad_Omega Y) beta / R).
        B = MU0 * K - rotated @ beta / RM
        bt = np.stack((-B[:, :, 1], B[:, :, 0]), axis=2)
        bn = Y @ radial
        ret = Y @ ((n + 1) * beta / RM)
        through = np.einsum("ijk,ijkw->ijw", axis, B).mean(axis=0) / MU0
        storage = (chart["L"] * J.mean(axis=0) / J)[..., None] * through
        E = E0 + axis[..., None] * (rate * storage)[:, :, None]
        er = -np.einsum("ijk,ijkw->ijw", unit[:, :, 1:], E) / unit[:, :, :1]
        electric = np.concatenate((er[:, :, None], E), axis=2)
        dot = np.einsum("ijk,ijkw->ijw", unit, electric)
        ideal = np.maximum(ideal, np.max(abs(dot), axis=(0, 1)))
        area = (J * w)[..., None]
        normal = E[:, :, 0] * bt[:, :, 1].conj() - E[:, :, 1] * bt[:, :, 0].conj()
        poynting += RM**2 / MU0 * np.sum(area * normal, axis=(0, 1))
        magnetic += RM**2 * np.sum(
            area * storage.real * through.real + area * storage.imag * through.imag, axis=(0, 1)
        )
        # Full Faraday on smooth tests. Separately test the
        # resistive term in the actual variational stream space.
        curl += np.einsum("ijka,ijkw->aw", rotated, E * area[:, :, None])
        waves += np.einsum("ija,ijw->aw", Y, area * RM * rate * bn)
        reference += np.einsum("ija,ijw->aw", psi, area * RM * rate * ret)
        residual += np.einsum("ija,ijw->aw", Fs, 2 * tau * w[:, None] * Ea)
        residual += np.einsum("ija,ijw->aw", Gs, 2 * tau * w[:, None] * El)
        # Subtract the mean shear before comparing the two
        # apex-height voltages with the missing magnetic flux.
        sign = chart["sign"][..., None]
        slope = chart["slope"].mean(axis=0)[:, None]
        jump = -sign * np.einsum("ijk,ijkw->ijw", U, E) / (2 * tau) - slope * np.einsum(
            "ijk,ijkw->ijw", T, E
        )
        expected = (
            -(RM + spec["apex_offset_m"])
            * np.linalg.norm(U, axis=-1)[..., None]
            * tau
            * rate
            * MU0
            * through
        )
        for name, v in (
            ("d", np.linalg.norm(U, axis=-1)),
            ("er", er),
            ("E", E),
            ("bt", bt),
            ("F", F),
            ("El", El),
            ("jump", jump),
            ("expected", expected),
            ("Ea", -sign * 2 * tau * Ea),
            ("flux", RM * rate * ret * J[..., None]),
        ):
            measured.setdefault(name, []).append(v)
    value = {}
    for name, parts in measured.items():
        a = np.concatenate(parts, axis=1)
        value[name] = a.reshape(2, len(z), len(phi), *a.shape[2:])
    trace = {k: edge(v, z) for k, v in value.items()}
    line = (top["sheet_current"].T @ field).reshape(2, len(phi), 2)
    # The coefficient of 1/tau in J_parallel / |B_0| is
    # observable without extrapolating a near-singular current.
    coefficients = np.zeros((2, len(phi), 2), complex)
    for item, amplitude in zip(items, field, strict=True):
        kind, k, m, parity = item
        if kind in ("south", "north"):
            phase = np.cos if parity == "cos" else np.sin
            profile = (-1) ** k * np.sqrt(2 * k + 1) * phase(m * phi)
            coefficients[int(kind == "north")] += profile[:, None] * amplitude
    Br = top["field"][0, index].reshape(2, len(z), len(phi))
    slope = edge(Br / t[None, :, None], z)
    jr = slope[..., None] * coefficients
    beta_energy = (4 * np.pi * RM / MU0) * np.sum((n + 1) / (2 * n + 1) * abs(beta) ** 2, axis=0)
    work = 2e6 * np.array(power["load_MW"]) + rate * (beta_energy + magnetic)
    error = (value["jump"][1] - value["jump"][0]) / 2 - value["expected"].mean(axis=0)
    ratio = rms(error[0]) / rms(value["expected"][:, 0])
    # The finite-width through resistance is O(tau^2) in
    # the apex voltage, while the magnetic voltage is O(tau).
    meridian = value["Ea"] / (2 * z[None, :, None, None])
    tilt = P.geometry(top, index, spec["width"], spec["apex_offset_m"])["slope"].mean(axis=0)
    corrected = meridian - tilt.reshape(len(z), len(phi), 1) * value["El"]
    nonmagnetic = (corrected[1] - corrected[0]) / 2
    relative_inductive = rms((error - nonmagnetic)[0]) / rms(value["expected"][:, 0])
    report = dict(
        tau=z[:5].tolist(),
        load_power_relative=(abs(poynting - work) / abs(work)).tolist(),
        surface_storage_MJ=(0.25e-6 * magnetic).tolist(),
        projected_faraday=(rms(residual + reference) / rms(reference)).tolist(),
        harmonic_faraday=(rms(curl + waves) / rms(waves)).tolist(),
        ideal_Vm=ideal.tolist(),
        radial_pole_nAm2=[(1e9 * rms(a)).tolist() for a in jr],
        net_pole_nAm2=(1e9 * rms(jr.sum(axis=0))).tolist(),
        sheet_A_rad=[rms(a).tolist() for a in line],
        flux_residual_A_rad=rms(RM * (trace["F"][0] - trace["F"][1]) - line.sum(axis=0)).tolist(),
        radial_mVm=[(1e3 * rms(a)).tolist() for a in trace["er"]],
        radial_jump_mVm=(1e3 * rms(trace["er"][1] - trace["er"][0])).tolist(),
        radial_fit_change_mVm=(1e3 * rms(edge(value["er"], z, 1) - trace["er"])).tolist(),
        tangent_jump_mVm=(1e3 * rms(trace["E"][1] - trace["E"][0])).tolist(),
        magnetic_jump_nT=(1e9 * rms(trace["bt"][1] - trace["bt"][0])).tolist(),
        grazing_voltage_relative=ratio.tolist(),
        magnetic_voltage_relative=relative_inductive.tolist(),
        through_ohmic_ratio=(rms(nonmagnetic[0]) / rms(value["expected"][:, 0])).tolist(),
        strips=strip_error(
            z, value["Ea"], value["El"], value["flux"], jacobian=jac, order=spec["order"]
        ),
    )
    if spec["width"] > 0:
        report["radial_electric_pole"] = radial_pole(
            z, value["er"], jr, trace["d"].mean(axis=0), spec["width"], RM + spec["apex_offset_m"]
        )
    print(report)
    (folder / "fields.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    for name in sys.argv[2:]:
        observe(Path(sys.argv[1]), Path(name))
