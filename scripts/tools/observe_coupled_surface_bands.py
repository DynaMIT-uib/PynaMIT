"""Observe boundary Faraday on fixed patches at several SH cutoffs.

Keep the trajectory and its independent boundary-law circulation fixed.
Integrate the lower potential, upper potential, and particular FAC/sheet
normal fields separately. Also replace each sphere's own potential flux
by its non-harmonic observation, subtracting that band's own term.
Surface area measures use the actual IGRF geometry on both spheres.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis
from scripts.tools.observe_coupled_faraday import map_upper_area, observation_knots, patch_area

# isort: split
from experiments.igrf.spectral_energy import potential_modes
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_spectral_energy import source_pairings
from scripts.tools.check_igrf_tube_field import load_tube_geometry


def normal_field_parts(ell, jump, upper_trace, current, *, upper):
    """Boundary Br from chi, U and gap currents, plus the self term.

    current[boundary, component, harmonic, field] is the free particular
    field. Remove its upper scalar trace before adding the total U.
    The self term is part of the potential field, not a fourth source.
    Its sign follows from curl_S(c n × grad_Omega Y) = -l(l+1)cY/r.
    """
    radius = OUTER if upper else INNER
    zero = np.zeros_like(jump)
    lower = potential_modes(ell, radius, jump, zero)[0]
    top = potential_modes(ell, radius, zero, upper_trace)[0]
    gap = current[int(upper), 0] + potential_modes(ell, radius, zero, -OUTER * current[1, 1])[0]
    n = ell[:, None]
    own = n * upper_trace / radius if upper else -n * (n + 1) * jump / ((2 * n + 1) * radius)
    return np.stack((lower, top, gap, own), axis=1)


def main():
    """Compare magnetic sectors to the same physical circulation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--faraday", type=Path, required=True)
    parser.add_argument(
        "--magnetic", type=Path, nargs="+", required=True, help="Reference band first"
    )
    parser.add_argument("--lower-self", type=Path, required=True)
    parser.add_argument("--upper-self", type=Path, required=True)
    parser.add_argument("--area-orders", type=int, nargs="+", required=True)
    parser.add_argument(
        "--bands", type=int, nargs="+", required=True, help="Inclusive upper degrees"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (
        args.output.exists()
        or min(args.area_orders) < 2
        or not np.all(np.diff([0, *args.bands]) > 0)
    ):
        parser.error("Use a fresh output, area orders >=2, and increasing positive band edges.")
    provenance = {}

    def digest(path):
        with path.open("rb") as stream:
            provenance[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
        return provenance[str(path)]

    def read(path):
        digest(path)
        return json.loads(path.read_text())

    obs = read(args.faraday)
    options = obs["options"]
    traj = read(Path(options["trajectory"]).with_suffix(".json"))
    geom = Path(traj["geometry"])
    gh = digest(geom)
    if not (
        obs["trajectory_sha256"] == traj["sha256"]
        and gh == traj["provenance"][str(geom)] == obs["provenance"][str(geom)]
        and args.magnetic[0] == Path(options["magnetic"])
    ):
        raise ValueError(
            "The reference patch report must match the trajectory, field, and geometry."
        )
    time = np.asarray(obs["times_s"])
    nt = len(time)
    geometry, knots = load_tube_geometry(geom), observation_knots(traj["options"])
    unit = traj["units"]["magnetic_scale_T"] * traj["units"]["reference_radius_m"] ** 2
    runs = []
    for path in args.magnetic:
        mr = read(path)
        mag = path.with_suffix(".npz")
        if not (
            mr["trajectory_sha256"] == traj["sha256"]
            and mr["provenance"][str(geom)] == gh
            and digest(mag) == mr["sha256"]
        ):
            raise ValueError(f"Changed trajectory, geometry, or magnetic field: {path}")
        degree = mr["options"]["degree"]
        with np.load(mag) as ar:
            np.testing.assert_array_equal(ar["times"], time)
            ell, traces, current = ar["degrees"], ar["traces"][:, 0], ar["current_boundary"]
        parts = np.stack(
            [normal_field_parts(ell, *traces, current, upper=upper) for upper in (False, True)]
        )
        # Use rates for instantaneous flux and states for flux changes.
        parts = np.concatenate((parts[..., nt:], np.diff(parts[..., :nt], axis=-1)), axis=-1)
        runs.append((degree, ell, parts, mr["sha256"]))
    if runs[0][3] != obs["magnetic_sha256"] or args.bands[-1] != max(run[0] for run in runs):
        raise ValueError("Check the reference magnetic file and the largest requested degree.")
    basis = SHBasis(args.bands[-1], args.bands[-1], legendre_method="scipy")
    for degree, ell, _, _ in runs:
        np.testing.assert_array_equal(basis.n[basis.n <= degree], ell)

    def key(row):
        return row["leg"], row["longitude"], tuple(row["apex_bounds"])

    native = []
    for path, name in ((args.lower_self, "lower"), (args.upper_self, "upper")):
        sr = read(path)
        if not (
            sr["trajectory_sha256"] == traj["sha256"]
            and sr["provenance"][str(geom)] == gh
            and sr["magnetic_sha256"] == obs["magnetic_sha256"]
            and sr["options"]["boundary"] == name
        ):
            raise ValueError(
                f"The native {name} potential does not match the reference observation."
            )
        native.append(
            {key(r): r for r in sr["patches"] if r["order"] == max(sr["options"]["orders"])}
        )
    rows = []
    for row in obs["patches"]:
        if row["order"] != max(options["orders"]) or row["flux_order"] != max(
            options["flux_orders"]
        ):
            continue
        upper = row["upper"]
        leg, longitude, bounds = key(row)
        side = native[int(upper)][key(row)]
        # A rate-only observation cannot supply an endpoint flux change.
        self_flux = np.r_[
            side["native_self_flux_rate_V"], side.get("native_self_endpoint_flux_change_Wb", [])
        ]
        observed = slice(0, len(self_flux))
        half = options["longitude_width"] / 2
        E = np.asarray(row["electric_circulation_V"])
        samples = []
        for q in args.area_orders:
            tab, area = patch_area(
                geometry, leg, bounds, (longitude - half, longitude + half), knots, order=q
            )
            if upper:
                tab, area = map_upper_area(geometry, tab, area)
            ds = np.einsum("pc,pc->p", area, tab["points"] / (OUTER if upper else INNER))
            aperture = (
                unit * source_pairings(tab["points"], basis, ds[:, None], method="ducc")[:, 0]
            )
            for degree, ell, parts, _ in runs:
                A = aperture[basis.n <= degree]
                bands = {}
                previous = 0
                for cut in sorted({v for v in args.bands if v < degree} | {degree}):
                    mask = (ell > previous) & (ell <= cut)
                    bands[f"{previous + 1}-{cut}"] = np.einsum(
                        "k,ksf->sf", A[mask], parts[int(upper), mask]
                    )
                    previous = cut
                lower, top, gap, own = sum(bands.values())
                total = lower + top + gap
                corrected = total[observed] + (self_flux - own[observed])
                samples.append(
                    dict(
                        degree=degree,
                        area_order=q,
                        magnetic_flux=total.tolist(),
                        magnetic_flux_with_native_self=corrected.tolist(),
                        faraday_V=(E + total[:nt]).tolist(),
                        native_faraday_V=(E + corrected[:nt]).tolist(),
                        sectors_by_band={k: v.tolist() for k, v in bands.items()},
                    )
                )
        rows.append(
            dict(
                upper=upper,
                leg=leg,
                longitude=longitude,
                apex_bounds=bounds,
                electric_circulation_V=E.tolist(),
                electric_scale_V=row["electric_scale_V"],
                reference_magnetic_rate_V=row["magnetic_flux_rate_V"],
                reference_finite_self_rate_V=side["finite_self_flux_rate_V"],
                native_endpoint_flux_available="native_self_endpoint_flux_change_Wb" in side,
                native_self_flux=self_flux.tolist(),
                samples=samples,
            )
        )
    for f in (
        normal_field_parts,
        potential_modes,
        patch_area,
        map_upper_area,
        source_pairings,
        observation_knots,
    ):
        digest(Path(f.__code__.co_filename))
    result = dict(
        scope=__doc__,
        times_s=time.tolist(),
        trajectory_sha256=traj["sha256"],
        fields=[dict(degree=d, sha256=h) for d, _, _, h in runs],
        sectors=[
            "lower potential jump",
            "total upper potential",
            "poloidal FAC/sheets (own upper trace removed)",
            "own potential self field (subset, not additive)",
        ],
        columns="Instantaneous flux rates in V, then endpoint magnetic flux changes in Wb. Native series stop after the rates when their source has no endpoint changes. Flux changes are not Faraday defects until compared to independently time-integrated E.",
        rows=rows,
        provenance=provenance,
        full_model_accepted=False,
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
