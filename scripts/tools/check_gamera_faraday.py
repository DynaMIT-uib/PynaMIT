"""Distinguish native boundary induction from cell-derived E estimates.

This is a read-only, CPU diagnostic, not a test of GAMERA's discrete
induction update. It compares saved radial-B differences with the curl
of E=-v×B formed from cell averages, on one approximately spherical
sampling shell in the native SM grid. No frame change, corotation
subtraction, filtering, or adjustment of either input is performed.
The actual edge electromotive forces need not equal this estimate.
Optional coupling-file E is also cell reconstructed, not an edge EMF.
Optional restarts check changes of the actual inner-face magnetic flux
over saved internal timesteps, independently of the cell diagnostic.
"""

import argparse
from contextlib import nullcontext

import h5py
import numpy as np
from kompe import SHBasis, SphericalGrid, SphericalTransform, gauss_legendre_grid
from kompe.math import backend_context
from kompe.spherical_coordinates import cartesian_to_spherical

from pynamit.workflows.mage.gamera import GameraBoundaryReader, _h5_text
from pynamit.workflows.mage.plasma import read_gamera_run_metadata


def read_coupling_electric_field(reader, source, step, electric_scale):
    """Read coupling E in V/m on exactly the selected native cell shell.

    Older runs use ``.volt.h5``; newer Kaiju uses ``.gamCpl.h5``.
    Locate the shell by vertices, not an assumed index or radius.
    This is the mapped-potential coupling diagnostic, not the full CT E
    used on every edge of an active MHD cell.
    """
    if len(reader.radial_indices) != 1:
        raise ValueError("The coupling diagnostic requires one native cell shell.")
    group = source[f"Step#{step}"]
    index = np.searchsorted(reader.steps, step)
    if (
        group.attrs["time"] != reader.time_seconds[index]
        or group.attrs["MJD"] != reader.mjd[index]
    ):
        raise ValueError("Coupling and GAMERA snapshots must have matching time and MJD.")
    for name in ("X", "Y", "Z", "Ex", "Ey", "Ez"):
        dataset = source[name] if name in "XYZ" else group[name]
        if _h5_text(dataset.attrs["Units"]) != "CODE":
            raise ValueError(f"Coupling {name} must have CODE units.")
    xyz = np.stack([np.asarray(source[name], dtype=float) for name in "XYZ"])
    expected = (reader.shape[2] + 1, reader.shape[1] + 1)
    if xyz.shape[1:3] != expected:
        raise ValueError("Coupling and GAMERA angular grids differ.")
    matches = []
    for shell in range(xyz.shape[-1] - 1):
        for file, i, _, js, ks in reader._shells:
            native = np.stack([file[name][:, :, i : i + 2] for name in "XYZ"])
            coupled = xyz[:, ks.start : ks.stop + 1, js.start : js.stop + 1, shell : shell + 2]
            # Native history coordinates may have been saved as float32.
            if not np.allclose(native, coupled, rtol=0, atol=2e-7 * np.max(np.abs(native))):
                break
        else:
            matches.append(shell)
    if len(matches) != 1:
        raise ValueError("Expected one coupling shell with the same native cell vertices.")
    shell = matches[0]
    for name in ("Ex", "Ey", "Ez"):
        if group[name].shape != tuple(n - 1 for n in xyz.shape[1:]):
            raise ValueError("Coupling E must be cell-centred on its saved vertex grid.")
    E = np.stack(
        [np.asarray(group[name][:, :, shell].T, dtype=float) for name in ("Ex", "Ey", "Ez")]
    )
    if not np.all(np.isfinite(E)):
        raise ValueError("Coupling E must be finite.")
    return E.reshape(3, -1) * electric_scale


def read_boundary_flux_rate(reader, restart, magnetic_scale):
    """Read the inner-face flux change over a restart's actual ``t-ot``.

    ``magFlux`` is perturbation flux in CODE units; the split background
    is static. Require ghost-free fluxes with the history's active grid.
    Divide by the chord-face vector area to report a face-normal rate in
    T/s. This is not the radial component of cell-centred B.
    """
    if not np.array_equal(reader.radial_indices, [0]):
        raise ValueError("The boundary-flux diagnostic requires radial index 0.")
    rates, fields, areas, radii, times = [], [], [], [], []
    for history, _, _, _, _ in reader._shells:
        path = history.filename.removesuffix(".gam.h5") + f".gam.Res.{restart:05d}.h5"
        with h5py.File(path, "r") as source:
            shape = history["X"].shape
            if source["magFlux"].shape != (3, *shape) or source["omagFlux"].shape != (3, *shape):
                raise ValueError("Restart fluxes must be ghost-free on the history grid.")
            ghosts = np.asarray(source["X"].shape) - shape
            if np.any(ghosts < 0) or np.any(ghosts % 2):
                raise ValueError("Restart coordinates must have symmetric ghost layers.")
            gk, gj, gi = ghosts // 2
            xyz = np.stack([np.asarray(history[n][:, :, 0], dtype=float) for n in "XYZ"], axis=-1)
            restart_xyz = np.stack(
                [source[n][gk : gk + shape[0], gj : gj + shape[1], gi] for n in "XYZ"], axis=-1
            )
            if not np.allclose(xyz, restart_xyz, rtol=0, atol=2e-7 * np.max(np.abs(xyz))):
                raise ValueError("Restart and history inner-face coordinates differ.")
            for name in ("magFlux", "omagFlux", "X", "Y", "Z"):
                if _h5_text(source[name].attrs["Units"]) != "CODE":
                    raise ValueError(f"Restart {name} must have CODE units.")
            t, ot = source.attrs["t"], source.attrs["ot"]
            time_scale = float(history.attrs["tScl"])
            if not np.isfinite([t, ot]).all() or t <= ot:
                raise ValueError("Restart requires finite times t > ot.")
            times.append((t * time_scale, (t - ot) * time_scale))
            area = (
                np.linalg.norm(
                    np.cross(xyz[1:, 1:] - xyz[:-1, :-1], xyz[1:, :-1] - xyz[:-1, 1:]), axis=-1
                )
                / 2
            )
            flux = np.asarray(source["magFlux"][0, :-1, :-1, 0])
            old_flux = np.asarray(source["omagFlux"][0, :-1, :-1, 0])
            if np.any(area <= 0) or not np.isfinite([flux, old_flux, area]).all():
                raise ValueError("Boundary face areas must be positive and fluxes finite.")
            # Flux and area both include the same squared length scale.
            fields.append((flux / area * magnetic_scale).ravel())
            rates.append(((flux - old_flux) / area * magnetic_scale / times[-1][1]).ravel())
            areas.append(area.ravel())
            radii.append(np.linalg.norm(xyz, axis=-1).ravel() * reader.length_scale_m)
    if not np.all(np.asarray(times) == times[0]):
        raise ValueError("MPI restart blocks have different internal times.")
    rate, field, area, radius = map(np.concatenate, (rates, fields, areas, radii))
    return {
        "time": times[0][0],
        "dt": times[0][1],
        "radius_min": radius.min(),
        "radius_max": radius.max(),
        "perturbation_rms": np.sqrt(np.average(field**2, weights=area)),
        "rate_rms": np.sqrt(np.average(rate**2, weights=area)),
        "rate_max": np.max(np.abs(rate)),
    }


def main(argv=None):
    """Report resolved Faraday residuals for the requested snapshots."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", help="Directory containing msphere MPI history files.")
    parser.add_argument("--radial-index", type=int, default=0, help="Zero-based cell-shell index.")
    parser.add_argument("--degrees", type=int, nargs="+", default=[3, 6, 9, 12])
    parser.add_argument(
        "--steps", type=int, nargs="+", help="Saved step IDs; default: first three."
    )
    parser.add_argument("--coupling-file", help="Optional .volt.h5 or .gamCpl.h5 coupling E.")
    parser.add_argument("--restarts", type=int, nargs="+", help="Optional numeric restart IDs.")
    parser.add_argument("--run-log", help="Native run log; required for CODE field units.")
    args = parser.parse_args(argv)
    if (args.coupling_file or args.restarts) and not args.run_log:
        parser.error("--coupling-file and --restarts require --run-log for field normalization.")
    if args.restarts and args.radial_index != 0:
        parser.error("--restarts checks the actual inner boundary; use --radial-index 0.")
    metadata = read_gamera_run_metadata(args.run_log) if args.run_log else None

    with (
        backend_context("numpy"),
        GameraBoundaryReader(args.directory, radial_indices=(args.radial_index,)) as reader,
        h5py.File(args.coupling_file, "r") if args.coupling_file else nullcontext() as coupling,
    ):
        if metadata is not None and (
            not np.isclose(reader.length_scale_m, metadata["length_scale_m"], rtol=1e-12)
            or metadata["velocity_scale_m_s"] != 1e5
        ):
            raise ValueError("Run-log and GAMERA history normalizations differ.")
        for restart in args.restarts or ():
            result = read_boundary_flux_rate(reader, restart, metadata["magnetic_scale_T"])
            print(
                f"Actual inner faces, restart {restart}: {result['radius_min']:.9g} to {result['radius_max']:.9g} m"
            )
            print(f"  t={result['time']:.12g} s, internal dt={result['dt']:.12g} s")
            print(f"  perturbation Bn RMS={1e9 * result['perturbation_rms']:.6g} nT")
            print(
                f"  dBn/dt RMS={1e9 * result['rate_rms']:.6g}, max={1e9 * result['rate_max']:.6g} nT/s"
            )
        if args.restarts:
            print("Flux changes only: native edge EMFs are not stored in these restarts.")
        steps = reader.steps[:3] if args.steps is None else np.asarray(args.steps)
        if (
            len(steps) < 2
            or np.any(np.diff(steps) <= 0)
            or not np.all(np.isin(steps, reader.steps))
        ):
            parser.error("Supply at least two increasing saved step IDs.")
        times = reader.time_seconds[np.searchsorted(reader.steps, steps)]
        xyz = reader.position_m[:, 0].reshape(3, -1)
        radius, theta, phi = cartesian_to_spherical(xyz)
        th, ph = np.deg2rad(theta), np.deg2rad(phi)
        normal = xyz / radius
        e_theta = np.stack((np.cos(th) * np.cos(ph), np.cos(th) * np.sin(ph), -np.sin(th)))
        e_phi = np.stack((-np.sin(ph), np.cos(ph), np.zeros_like(ph)))
        weights = reader.solid_angle[0].ravel()
        grid = SphericalGrid(theta=theta, phi=phi, area_weights=weights)
        sphere_radius = np.average(radius, weights=weights)

        samples = [reader.read(int(step)) for step in steps]
        B = np.stack([s["B"][:, 0].reshape(3, -1) for s in samples], axis=-1)
        velocity = np.stack([s["velocity"][:, 0].reshape(3, -1) for s in samples], axis=-1)
        electric_fields = {"cell -v x B": -np.cross(velocity, B, axis=0)}
        if coupling is not None:
            scale = metadata["magnetic_scale_T"] * metadata["velocity_scale_m_s"]
            electric_fields["mapped coupling E (cell reconstruction)"] = np.stack(
                [
                    read_coupling_electric_field(reader, coupling, int(step), scale)
                    for step in steps
                ],
                axis=-1,
            )
        # Subtract the STATIC split background before fitting; its
        # derivative is zero, but it is much larger than the changes.
        Br = np.einsum("cp,cpt->pt", normal, B - reader.B0[:, 0].reshape(3, -1, 1))
        print(f"Native SM cell shell {args.radial_index}; source steps {steps.tolist()}")
        print(f"Source times (s): {times.tolist()}")
        print(f"Sampling radii (m): {radius.min():.9g} to {radius.max():.9g}")
        print(f"Spherical diagnostic radius (m): {sphere_radius:.9g}")
        print("This cell shell is NOT the inner boundary face.")

        for degree in args.degrees:
            basis = SHBasis(degree, degree)
            transform = SphericalTransform(basis, grid, area_weighted=True)
            q = transform.analyze_scalar(Br, solver="normal_solve")
            qdot = np.diff(q, axis=-1) / np.diff(times)
            quadrature = gauss_legendre_grid(degree + 1)
            for name, E in electric_fields.items():
                E_tangent = np.stack(
                    (np.einsum("cp,cpt->pt", e_theta, E), np.einsum("cp,cpt->pt", e_phi, E))
                )
                potentials = transform.helmholtz_analysis_operator(E_tangent)
                # Potentials multiply ANGULAR gradients, hence one 1/R.
                faraday = basis.n[:, None] * (basis.n[:, None] + 1) / sphere_radius * potentials[1]
                faraday = (faraday[:, :-1] + faraday[:, 1:]) / 2
                fields = basis.scalar_evaluation_operator(quadrature)(
                    np.stack((qdot, faraday, qdot - faraday), axis=-1)
                )
                rms = 1e9 * np.sqrt(
                    np.einsum("ptc,p,ptc->tc", fields, quadrature.area_weights, fields)
                    / (4 * np.pi)
                )
                print(f"E source: {name}")
                print("degree  interval   Brdot RMS   -curl(E) RMS   mismatch RMS  [all nT/s]")
                for interval, values in enumerate(rms):
                    print(
                        f"{degree:6d}  {interval:8d}  " + "  ".join(f"{v:12.6g}" for v in values)
                    )
        print(
            "This is a compatibility diagnostic for derived boundary data, not a GAMERA error estimate."
        )


if __name__ == "__main__":
    main()
