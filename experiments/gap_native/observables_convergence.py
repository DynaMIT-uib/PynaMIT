"""Compare IGRF periodic fields and the change from mapping.

The complex amplitude norm uses sqrt(2) as in production_response.
Heating and energy are cycle means for Re(y exp(i omega t)).
Continue every interior radial harmonic to Earth in vacuum, including
the incident field. No Earth induction is included. Keep both the
total field and the difference between two individually solved models.
"""

import json
import sys
from pathlib import Path

import numpy as np
from kompe import SHBasis, SphericalGrid
from kompe.constants import EARTH_RADIUS_M, MU0

from experiments.gap_native import apex_shells as A
from experiments.gap_native import boundary_convergence as B
from experiments.gap_native import current_convergence as C
from experiments.gap_native import operators as O
from experiments.gap_native import response_convergence as R
from experiments.gap_native import sheet_work as W
from experiments.gap_native.igrf_pairing import RI, RM, fields
from experiments.gap_native.production import CLOSED, DEGREE, PERIODS, peak_mib
from experiments.gap_native.production_boundary import CAP
from pynamit.simulation.electrodynamics import gap_inductance as G


def latitudes(field, columns, closed_count=CLOSED):
    """Return the signed footpoint label and cap tau of each node."""
    sep = G.separatrix_magnetic_latitude(field, RI, RM)
    cap = (np.polynomial.legendre.leggauss(CAP)[0] + 1) / 2
    band = (np.polynomial.legendre.leggauss(closed_count)[0] + 1) / 2
    lat = np.degrees(np.arccos(np.cos(np.deg2rad(sep)) * np.sqrt(1 - cap**2)))
    closed = np.degrees(np.arcsin(np.sin(np.deg2rad(sep)) * band))
    latitude = np.repeat(np.r_[-lat[::-1], -closed[::-1], closed, lat], columns)
    tau = np.repeat(np.r_[cap[::-1], np.full(2 * closed_count, np.inf), cap], columns)
    return latitude, sep, tau


def interior_field(basis, inner, fac, sheet, external):
    """Return radial field coefficients on R_I and the Earth in T."""
    n = basis.n[:, None]
    # Keep the full harmonic-by-current map real for complex drives.
    potential = inner.T @ fac.real.copy()
    if np.iscomplexobj(fac):
        potential = potential + 1j * (inner.T @ fac.imag.copy())
    br = n * (n + 1) * (potential / RI + MU0 * sheet / (2 * n + 1))
    br += (RI / RM) ** (n - 1) * external
    return br, br * (EARTH_RADIUS_M / RI) ** (n - 1)


def norms(samples, pairs):
    """Keep totals, corrections and changes across both resolutions."""
    new, mapped = samples[:, :, :, 0], samples[:, :, :, 1]
    correction = new - mapped
    left, right = np.transpose(pairs)
    blocks = (
        new,
        mapped,
        correction,
        new[:, :, left] - new[:, :, right],
        correction[:, :, left] - correction[:, :, right],
        mapped[:, :, left] - mapped[:, :, right],
    )
    return np.concatenate([np.sum(abs(v) ** 2, axis=0) for v in blocks], axis=1)


def summarize(sums, count, weight, factor, pairs):
    """Normalize each difference by the higher resolution result."""
    value = np.sqrt(sums / weight) * factor
    new, mapped, correction = np.split(value[: 3 * count], 3)
    delta, change, mapped_delta = np.split(value[3 * count :], 3)
    right = np.transpose(pairs)[1]
    return dict(
        new=new.tolist(),
        mapped=mapped.tolist(),
        correction=correction.tolist(),
        absolute_change=delta.tolist(),
        correction_change=change.tolist(),
        mapped_change=mapped_delta.tolist(),
        relative_total=(delta / new[right]).tolist(),
        relative_mapped=(mapped_delta / mapped[right]).tolist(),
        relative_correction=(change / correction[right]).tolist(),
        relative_to_correction=(delta / correction[right]).tolist(),
    )


def equatorial_voltage(field, basis, radial, gradient, omega):
    """Resolve the two parts of E along B at the dip equator.

    For exp(i omega t), the coefficient of rhat x grad Y is
    i omega R_I Br / (n(n+1)) by radial Faraday. The potential part
    uses independent area moments against grad Y. This is the
    degree-limited trace. Evaluate local Ohm work separately.
    """
    longitude = np.arange(C.COLUMNS) * (360.0 / C.COLUMNS)
    position, _ = A.apex_surface(field, np.full_like(longitude, RI), longitude)
    grid = A._grid(position)
    B0 = np.asarray(field.evaluate(grid, RI))
    direction = B0[1:] / np.linalg.norm(B0, axis=0)
    n = basis.n[:, None]
    rot = 1j * omega * RI * radial / (n * (n + 1))
    grad = gradient / (RI**2 * (4 * np.pi / (2 * n + 1)) * n * (n + 1))
    components = np.empty((2, len(longitude), radial.shape[1]), complex)
    for rows, (south, east) in W.sheet_blocks(basis, grid, batch=32):
        t, p = direction[:, rows, None]
        components[0, rows] = -(t * south + p * east) @ rot
        components[1, rows] = (p * south - t * east) @ grad
    return components


def observe(
    folder,
    old,
    levels,
    pairs,
    *,
    items=C.ITEMS,
    spaces=R.SPACES,
    assemblies=None,
    magnetic=None,
    lower_rules=None,
    trace=False,
):
    """Integrate samples without retaining a global synthesis matrix."""
    fac, sheet, energy, heating, alfven, checks = [], [], [], [], [], []
    if assemblies is None:
        assemblies = [folder] * len(levels)
    for assembly, (order, i) in zip(assemblies, levels, strict=True):
        for name in ("response", "mapped"):
            with np.load(assembly / f"{name}-{order}-{i}.npz") as d:
                fac.append(d["fac"])
                sheet.append(d["sheet"])
                energy.append(d["magnetic_J"])
                heating.append(d["joule_W"])
                alfven.append(d["upper_W"])
                checks.append(
                    dict(
                        case=name,
                        space=i,
                        load=order,
                        residual=float(d["error"].max()),
                        peak_MiB=float(max(d["solve_peak"], d["peak"])),
                        seconds=float(d["solve_seconds"] + d["seconds"]),
                    )
                )
    fac, sheet = np.hstack(fac), np.hstack(sheet)
    basis = SHBasis(DEGREE, DEGREE)
    count, drives = len(levels), 2 * len(PERIODS)

    with np.load(folder / f"model-{levels[0][0]}-{levels[0][1]}.npz") as d:
        incident = d["external"]
    with np.load(old / "nodes-0.npz") as d:
        grid = SphericalGrid(theta=d["theta"], phi=d["phi"])
        wind, area, field = d["wind"], d["area"], d["field"]
    R_ion = B.resistance(field)
    traced, _ = fields(fixed_igrf=True)
    parts = B.geometry(old)
    lat, sep, tau = latitudes(traced, C.COLUMNS, parts[1]["solid_angle"].shape[0])
    away = area * (abs(abs(lat) - sep) > O.BAND)
    mask = np.arange(fac.shape[1]) % drives >= len(PERIODS)
    # Each magnetic rule supplies its own continuation to the ground.
    radial = np.empty_like(sheet)
    ground = np.empty_like(sheet)
    sources = assemblies if magnetic is None else [magnetic] * len(levels)
    for assembly in dict.fromkeys(sources):
        take = np.repeat([a == assembly for a in sources], 2 * drives)
        with np.load(assembly / "poloidal-0.npz") as d:
            radial[:, take], ground[:, take] = interior_field(
                basis, d["P_inner"], fac[:, take], sheet[:, take], incident[:, None] * mask[take]
            )
    # Traverse branch by branch to avoid evaluating alpha where
    # the other branch's column vanishes.
    parallel = np.empty((len(area), fac.shape[1]), complex)
    first = 0
    for region, p in zip(C.REGIONS[:4], parts[:4], strict=True):
        ids, jr = C.active_current(traced, items, region, RI, p, C.COLUMNS)
        rows = slice(first, first + jr.shape[1])
        parallel[rows] = jr.T @ fac[ids].real.copy() + 1j * (jr.T @ fac[ids].imag.copy())
        parallel[rows] *= (np.linalg.norm(field[:, rows], axis=0) / field[0, rows])[:, None]
        first = rows.stop
    del jr
    shape_out = (3 * count + 3 * len(pairs), drives)
    quantities = ("E_mV_m", "j_parallel_nA_m2", "br_RI_nT", "B_ground_nT", "heating_mW_m2")
    # Keep the two degeneracies distinct. The closed band
    # includes field lines that barely leave the ionosphere.
    regions = dict(
        away=away,
        caps=away * (abs(lat) > sep),
        closed=away * ((abs(lat) < sep) & (abs(lat) > O.BAND)),
        equator=away * (abs(lat) <= O.BAND),
        inner_equator=area * (abs(lat) <= 2),
        closed_rim=area * ((abs(lat) <= sep) & (sep - abs(lat) <= O.BAND)),
    )
    weights = np.stack(list(regions.values()))
    sums = {key: np.zeros((len(regions), *shape_out)) for key in quantities}
    global_ground = np.zeros(shape_out)
    total_heat = np.zeros(fac.shape[1])
    regional_heat = np.zeros((len(regions), fac.shape[1]))
    if trace:
        gradient = np.zeros_like(radial)
        rotation = np.zeros_like(radial)
        omega = np.tile(2 * np.pi / np.array(PERIODS), count * 4)
        parallel_bound = np.zeros_like(regional_heat)
    widths = (0.1, 0.03, 0.01, 0.003, 0.001)
    layer = np.zeros((len(widths), fac.shape[1]))
    amplitudes = np.hstack((sheet, ground / basis.n[:, None]))
    normals = np.hstack((radial, ground))
    a_r, a_i = amplitudes.real.copy(), amplitudes.imag.copy()
    b_r, b_i = normals.real.copy(), normals.imag.copy()
    f_r, f_i = fac.real.copy(), fac.imag.copy()
    del amplitudes, normals, sheet, ground
    path = folder / "closure.npy"
    data = np.load(path, mmap_mode="r")
    if data.shape != (2, len(area), len(items)) or not data.flags.c_contiguous:
        raise ValueError("Expected closure components, nodes and currents in C order.")
    offset, dtype = data.offset, data.dtype
    del data
    for rows, harmonics in W.sheet_blocks(basis, grid, scalar=True, batch=96):
        S, Y = harmonics[:2], harmonics[2]
        # Only read the requested nodes. A full mapped component
        # occupies over 300 MiB on the enlarged space.
        closure = np.empty((2, len(Y), len(items)), dtype=dtype)
        with path.open("rb") as stream:
            for component, block in enumerate(closure):
                first = component * len(area) + rows.start
                stream.seek(offset + first * len(items) * dtype.itemsize)
                if stream.readinto(block) != block.nbytes:
                    raise ValueError("Incomplete closure rows.")
        transverse = S @ a_r + 1j * (S @ a_i)
        K, rotated = np.split(transverse, 2, axis=-1)
        K += closure @ f_r + 1j * (closure @ f_i)
        del closure
        drop = np.einsum("abp,bpj->apj", R_ion[:, :, rows], K)
        E = drop.copy()
        E[:, :, ~mask] += wind[:, rows, None]
        q = 0.5 * np.sum((K.conj() * drop).real, axis=0)
        total_heat += area[rows] @ q
        regional_heat += weights[:, rows] @ q
        if trace:
            # S = -rhat x grad Y. Test both directions independently.
            south, east = S
            a, b = E * area[rows, None]
            gradient.real += south.T @ b.real.copy() - east.T @ a.real.copy()
            gradient.imag += south.T @ b.imag.copy() - east.T @ a.imag.copy()
            rotation.real += south.T @ a.real.copy() + east.T @ b.real.copy()
            rotation.imag += south.T @ a.imag.copy() + east.T @ b.imag.copy()
            # Along the horizontal field, the Pedersen loss density
            # is bounded below by Sigma_P |drop_parallel / b_r|^2 / 2.
            B0 = field[:, rows]
            br_unit = B0[0] / np.linalg.norm(B0, axis=0)
            tangent = B0[1:] / np.linalg.norm(B0[1:], axis=0)
            along = np.einsum("ip,ipj->pj", tangent, drop)
            bound = 0.5 * 5.0 * abs(along / br_unit[:, None]) ** 2
            if np.any(bound > q * (1 + 1e-8)):
                raise ValueError("Pedersen loss below the field-aligned bound.")
            parallel_bound += weights[:, rows] @ bound
        for j, t in enumerate(widths):
            layer[j] += (area[rows] * (tau[rows] < t)) @ q
        normal = Y @ b_r + 1j * (Y @ b_i)
        br, bg = np.split(normal, 2, axis=1)
        # S = -rhat x grad_Omega Y, so grad = (-S_phi, S_theta).
        ground_B = np.stack((bg, -rotated[1], rotated[0]))
        for key, values in zip(
            quantities, (E, parallel[None, rows], br[None], ground_B, q[None]), strict=True
        ):
            samples = values.reshape(*values.shape[:2], count, 2, drives)
            power = norms(samples, pairs)
            sums[key] += np.einsum("bp,pij->bij", weights[:, rows], power)
            if key == "B_ground_nT":
                global_ground += np.einsum("p,pij->ij", area[rows], power)
        if rows.start % 3072 == 0:
            print("observed", rows.start, peak_mib(), file=sys.stderr)
            if peak_mib() > 520:
                raise MemoryError("Reduce the observation block.")
    heat = np.asarray(heating)
    # A solution re-evaluated with a finer ionospheric rule has
    # a genuine quadrature discrepancy. Check the loss identity
    # only for solutions integrated on their own boundary rule.
    projected = abs(total_heat / heat.ravel() - 1).reshape(count, 2, drives)
    if lower_rules is None:
        lower_rules = [folder] * count
    err = np.max(projected[[rule == folder for rule in lower_rules]])
    if not np.isfinite(projected).all() or err > 1e-7:
        raise ValueError(f"Inconsistent integrated Joule power {err}")
    report = {name: {} for name in regions}
    for key, factor in zip(quantities, (1e3, 1e9, 1e9, 1e9, 1e3), strict=True):
        weight = 1 if key == "heating_mW_m2" else np.sqrt(2)
        for j, (name, region) in enumerate(regions.items()):
            report[name][key] = summarize(
                sums[key][j], count, region.sum(), weight * factor, pairs
            )
    whole = summarize(global_ground, count, area.sum(), np.sqrt(2) * 1e9, pairs)
    if trace:
        report["joule_projection_relative"] = projected.tolist()
        report["mapped_cap_layer_W"] = layer.reshape(len(widths), count, 2, drives)[
            :, :, 1
        ].tolist()
        expected = -1j * omega * RI**3 * (4 * np.pi / (2 * basis.n[:, None] + 1)) * radial
        mismatch = np.linalg.norm(rotation - expected, axis=0) / np.linalg.norm(expected, axis=0)
        rot, grad = equatorial_voltage(traced, basis, radial, gradient, omega)
        fields_at_equator = np.stack([rot, grad, rot + grad])
        trace_rms = 1e3 * np.sqrt(2 * np.mean(abs(fields_at_equator) ** 2, axis=1))
        report["dip_equator"] = dict(
            order=["rotational", "potential", "sum"],
            faraday_relative=mismatch.reshape(count, 2, drives).tolist(),
            tangent_mV_m=trace_rms.reshape(3, count, 2, drives).tolist(),
            joule_lower_W={
                name: work.reshape(count, 2, drives).tolist()
                for name, work in zip(regions, parallel_bound, strict=True)
            },
        )
    return dict(
        periods_s=PERIODS,
        drives=["wind", "external"],
        spaces=[[*spaces[i], order] for order, i in levels],
        pairs=pairs,
        band_exclusion_deg=O.BAND,
        band_area_fraction=away.sum() / area.sum(),
        checks=checks,
        joule_relative_check=err,
        peak_MiB=peak_mib(),
        **report,
        global_B_ground_nT=whole,
        global_joule_W=heat.reshape(count, 2, drives).tolist(),
        regional_joule_W={
            name: work.reshape(count, 2, drives).tolist()
            for name, work in zip(regions, regional_heat, strict=True)
        },
        upper_loss_W=np.reshape(alfven, (count, 2, drives)).tolist(),
        magnetic_J=np.reshape(energy, (count, 2, drives)).tolist(),
        tau_lt=widths,
        cap_layer_W=layer.reshape(len(widths), count, 2, drives)[:, :, 0].tolist(),
    )


if __name__ == "__main__":
    folder, old = Path(sys.argv[1]), Path(sys.argv[2])
    levels = [(8, i) for i in range(len(R.SPACES))]
    pairs = [(0, 1), (1, 2), (2, 4), (3, 4), (4, 5), (5, 6), (4, 6), (0, 6), (1, 6)]
    if len(sys.argv) > 3:
        levels = [(key, int(i)) for key, i in (item.split(",") for item in sys.argv[3:])]
        pairs = [(i, len(levels) - 1) for i in range(len(levels) - 1)]
    print(json.dumps(observe(folder, old, levels, pairs), allow_nan=False))
