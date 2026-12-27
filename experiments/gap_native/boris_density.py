"""Empirical plasmaspheric mass scenarios independent of MAGE.

Use dimensionless geocentric radius in Earth radii and dipole L.
For a traced nonspherical field, replacing L by the apex radius
is an explicit geometric approximation. Supply only points inside
the plasmapause. Neither profile determines that boundary.
"""

import json
from pathlib import Path

import numpy as np
from scipy.constants import atomic_mass, c, mu_0

# Translate a numerical density in amu cm^-3 to kg m^-3.
AMU_CM3 = atomic_mass * 1e6


def _tube(L, radius_re, lower, upper):
    """Validate a dipole-equivalent tube and broadcast its samples."""
    L, r = np.broadcast_arrays(np.asarray(L, float), np.asarray(radius_re, float))
    if not np.all((L >= lower) & (L <= upper)):
        raise ValueError(f"Use {lower} <= L <= {upper} inside the plasmasphere.")
    if not np.all((r >= 1.32) & (r <= L * (1 + 1e-12))):
        raise ValueError("Use 1.32 <= radius_re <= L.")
    return L, np.minimum(r, L)


def mass_density(L, radius_re, *, ion_mass_amu=1.0, extrapolate=False):
    """Return kg/m³ using IMAGE radio sounding plus composition.

    Ozhogin et al. (2012), doi:10.1029/2011JA017330. The profile
    predicts electron density. ion_mass_amu is mass per electron in
    atomic mass units. A value of one is a hydrogen control. For
    singly charged ions use the abundance-weighted mean ion mass.
    The observations cover 1.6 <= L <= 4 above 2000 km. Set
    extrapolate=True only for a sensitivity down to L = 1.5.
    """
    L, r = _tube(L, radius_re, 1.5 if extrapolate else 1.6, 4.0)
    mass = np.asarray(ion_mass_amu, float)
    if not np.all(np.isfinite(mass) & (mass > 0)):
        raise ValueError("Require positive mass per electron in amu.")
    latitude = np.arccos(np.sqrt(r / L))
    invariant = np.arccos(1 / np.sqrt(L))
    equator_cm3 = 10 ** (4.4693 - 0.4903 * L)
    shape = np.cos(0.5 * np.pi * 1.01 * latitude / invariant) ** (-0.75)
    return AMU_CM3 * mass * equator_cm3 * shape


def flr_mass_density(L, radius_re):
    """Return kg/m³ from the independent dayside MEASURE model.

    Berube et al. (2005), doi:10.1029/2004JA010684, Eq. 1.
    The field-line resonance inversion assumed a radial exponent
    of three. Keep the inferred normalization paired with that
    assumption. The result already includes the ion mass.
    """
    L, r = _tube(L, radius_re, 1.7, 3.2)
    equator_amu_cm3 = 10 ** (5.1 - 0.67 * L)
    return AMU_CM3 * equator_amu_cm3 * (L / r) ** 3


def compare_archive(paths, run):
    """Compare densities and transits on the same frozen geometry.

    Use maximum geocentric radius as the dipole-equivalent L label.
    Directions and spacings are from the traced GAMERA paths. Midday
    and midnight sectors are both included to compare profile scales.
    Only the Dong run has a verified numerical speed limit.
    """
    idx = (paths["run"] == run) & paths["valid"] & (paths["open_flags"] == 0)
    radius = np.linalg.norm(paths["xyz_m"][idx], axis=-1) / paths["re_m"][idx, None]
    apex = radius.max(axis=-1)
    rho = paths["rho_kg_m3"][idx]
    ds = np.diff(paths["s_m"][idx], axis=-1)
    B = paths["B_T"][idx]
    summary = {}

    def bounds(x):
        return np.percentile(x, [10, 50, 90]).tolist()

    def transit(use, density, limit=c):
        slow = np.hypot(np.sqrt(mu_0 * density) / B[use], 1 / limit)
        return (ds[use] * (slow[:, 1:] + slow[:, :-1]) / 2).sum(axis=1)

    for a, b in ((1.6, 1.7), (1.7, 2.0), (2.0, 2.5), (2.5, 3.2), (3.2, 4.0), (1.7, 3.2)):
        use = (apex >= a) & (apex < b)
        L, r = apex[use, None], radius[use]
        j = np.arange(len(r)), np.argmax(r, axis=1)

        archived = rho[use]
        number_equivalent = mass_density(L, r)
        reference = transit(use, archived)
        cases = {"mage": archived, "rpi_1": number_equivalent, "rpi_2": 2 * number_equivalent}
        if a >= 1.7 and b <= 3.2:
            cases["flr"] = flr_mass_density(L, r)
        row = {"paths": len(r), "cases": {}}
        for label, density in cases.items():
            t = transit(use, density)
            row["cases"][label] = dict(
                apex_amu_cm3=bounds(density[j] / AMU_CM3),
                north_amu_cm3=bounds(density[:, 0] / AMU_CM3),
                transit_s=bounds(t),
                transit_ratio_to_mage_c=bounds(t / reference),
                apex_ratio_to_rpi_1=bounds(density[j] / number_equivalent[j]),
            )
        if run == "dong":
            ca = paths["ca_m_s"][idx][use, None]
            row["mage_boris_s"] = bounds(transit(use, archived, ca))
        summary[f"{a:g}-{b:g}"] = row
    return summary


if __name__ == "__main__":
    output = Path(__file__).resolve().parents[2] / "output"
    with np.load(output / "gap-mage-return-2026-12-26/paths.npz") as archive:
        data = dict(archive)
    result = {run: compare_archive(data, run) for run in ("dong", "control")}
    result["percentile"] = [10, 50, 90]
    directory = output / "gap-boris-igrf-2026-12-26"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "density.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
