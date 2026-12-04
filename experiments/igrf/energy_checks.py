"""Independent magnetic-volume and boundary-power comparisons.

Require matching trajectories and times before comparing physical terms.
Agreement of shared forms alone is not a physical accuracy certificate.

Sum particular and potential magnetic fields before taking products,
so every cross term remains. Refinements evaluate the same saved states
and ODE rates; they do not re-fit or re-solve them. Check the energy
derivative integral(b dot db/dt) and the squared norm of db/dt:
resolving the energy of b does not establish accuracy of its rate.
Cutoff increments are not bounds on the remaining harmonic tail.
"""

import numpy as np
from kompe import SHBasis
from scipy.special import roots_legendre
from scripts.tools.check_igrf_current_reconstruction import magnetic_field_coefficients
from scripts.tools.check_igrf_currents import INNER, OUTER

from experiments.igrf.spectral_energy import potential_modes


def magnetic_volume_gram(
    current, lower_jump, upper_trace, *, order, green_order, toroidal_gram=None
):
    """Integrate magnetic pairings in the gap and regular lower ball.

    Columns are arbitrary magnetic test fields, states or rates. Add
    the particular and potential fields before pairing; their cross
    terms are part of the physical magnetic metric. This is an
    independent radial integral, not the saved assembled energy. An
    independently supplied full-source toroidal Gram replaces that
    angularly orthogonal sector; it is NOT added to the finite sector.
    """
    ell = np.asarray(current["basis"].n)
    norm = 4 * np.pi / (2 * ell + 1)
    lower = magnetic_field_coefficients(current, [INNER], quadrature_order=green_order)[0]
    lower += potential_modes(ell, INNER, lower_jump, upper_trace)
    gram = lower[0].T @ ((INNER**3 * norm / ell)[:, None] * lower[0])
    if toroidal_gram is not None:
        if np.shape(toroidal_gram) != gram.shape:
            raise ValueError("Toroidal energy must cover the same contracted fields.")
        gram += toroidal_gram
    nodes, weights = roots_legendre(order)
    t = np.sqrt(OUTER - INNER) * (nodes + 1) / 2
    for radius, weight in zip(OUTER - t**2, np.sqrt(OUTER - INNER) * t * weights, strict=True):
        b = magnetic_field_coefficients(current, [radius], quadrature_order=green_order)[0]
        b += potential_modes(ell, radius, lower_jump, upper_trace)
        metric = (
            weight
            * radius**2
            * norm
            * np.array([np.ones_like(ell), ell * (ell + 1), ell * (ell + 1)])
        )
        if toroidal_gram is not None:
            metric[2] = 0
        gram += np.einsum("cki,ckj,ck->ij", b, b, metric, optimize=True)
    return gram


def independent_energy_balances(history_sha256, times, volume_results, boundary_report):
    """Combine volume dW/dt with independently integrated boundary work.

    Both reports must describe the identical saved trajectory and times.
    Loss plus drive work is outward power in the audit convention, so
    Faraday requires dW/dt + loss + drive_work = 0. Retain every rule
    combination; agreement at one rule is not an uncertainty estimate.
    This calculation does not refine the prepared boundary sources or
    bound the unrepresented magnetic field.
    """
    if boundary_report["history_sha256"] != history_sha256:
        raise ValueError("Energy and boundary work belong to different trajectories.")
    if not np.array_equal(boundary_report["times"], times):
        raise ValueError("Energy and boundary work use different sample times.")
    if not boundary_report["boundary_work"]:
        raise ValueError("The boundary report contains no integrated work.")
    rows = []
    for volume in volume_results:
        rate = np.asarray(volume["energy_rate"])
        for boundary in boundary_report["boundary_work"]:
            parts = [
                np.asarray(boundary[key])
                for key in ("inner_loss", "upper_loss", "inner_drive_work", "upper_drive_work")
            ]
            if any(v.shape != (len(times),) for v in (rate, *parts)):
                raise ValueError("Energy and boundary work must retain the sample-time axis.")
            if not all(np.all(np.isfinite(v)) for v in (rate, *parts)):
                raise ValueError("Energy and boundary work must be finite.")
            loss, drive = parts[0] + parts[1], parts[2] + parts[3]
            defect = rate + loss + drive
            scale = abs(rate) + abs(loss) + abs(drive)
            rows.append(
                dict(
                    degree=volume["degree"],
                    volume_order=volume["order"],
                    boundary_order=boundary["order"],
                    boundary_longitudes=boundary["longitudes"],
                    energy_balance_defect=defect.tolist(),
                    relative_balance_defect=[
                        float(d / s) if s else None
                        for d, s in zip(abs(defect), scale, strict=True)
                    ],
                )
            )
    return rows


def complete_lower_energy_results(h, history_sha256, volume_report, lower_report):
    """Combine volume and lower-Green integrals without double counting.

    The surface check replaces only the assembled lower free-space form.
    Subtract its unchanged assembled remainder, then add the directly
    integrated volume energy minus its finite lower harmonic part.
    Apply the same identity to b dot db/dt; all cross terms stay.
    No result from a different trajectory or time grid may enter.
    """
    for report in (volume_report, lower_report):
        if report["history_sha256"] != history_sha256:
            raise ValueError("Energy checks belong to different trajectories.")
        if not np.array_equal(report["times"], h["times"]):
            raise ValueError("Energy checks use different sample times.")
    if lower_report["original_lower_energy_representation"] != "surface-green":
        raise ValueError("Supply a check of the saved surface-Green energy.")
    nt = len(h["times"])
    amplitudes = np.column_stack((h["state"].T, h["rate"].T))
    ell = np.asarray(SHBasis(int(h["energy_degree"]), int(h["energy_degree"])).n)
    chi = h["lower_jump"] @ amplitudes
    metric = INNER * 4 * np.pi * ell * (ell + 1) / (2 * ell + 1) ** 2
    harmonic = chi.T @ (metric[:, None] * chi)
    assembled = amplitudes.T @ h["H"] @ amplitudes
    unchanged = assembled - amplitudes.T @ h["lower_free_space_gram"] @ amplitudes
    correction = unchanged + harmonic
    energy_correction = np.asarray(lower_report["energy"]) - np.diag(correction)[:nt] / 2
    rate_correction = np.asarray(lower_report["energy_rate"]) - np.diag(correction[:nt, nt:])
    rows = []
    for volume in volume_report["results"]:
        if volume["degree"] != int(h["energy_degree"]):
            raise ValueError("Volume cutoff must match the subtracted lower harmonics.")
        energy = np.asarray(volume["energy"]) + energy_correction
        rate = np.asarray(volume["energy_rate"]) + rate_correction
        rows.append(
            dict(
                degree=volume["degree"],
                order=volume["order"],
                source_order=lower_report["options"]["near_order"],
                observation_order=lower_report["options"]["order"],
                energy=energy.tolist(),
                energy_rate=rate.tolist(),
                relative_difference_from_assembly=(
                    energy / (np.diag(assembled)[:nt] / 2) - 1
                ).tolist(),
            )
        )
    return rows
