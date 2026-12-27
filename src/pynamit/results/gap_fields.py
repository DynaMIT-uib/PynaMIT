"""Fields of a live or saved common-current solution in SI units.

The state is the vector of independent current amplitudes. Rebuild
the exact circuit basis from the input geometry and saved orders.
Never difference the output frames to obtain the inductive voltage.
"""

import numpy as np
import xarray as xr
from kompe import SphericalGrid
from kompe.constants import EARTH_RADIUS_M, MU0
from kompe.math import backend_context
from kompe.spherical_coordinates import cartesian_to_spherical, enu_to_ecef
from scipy.linalg import cho_factor, cho_solve

from pynamit.simulation import inductive_gap as gap
from pynamit.simulation.electrodynamics import gap_reconstruction as fields
from pynamit.simulation.electrodynamics.gap_evolution import (
    gap_energy_factor,
    gap_linkage_evolution,
)
from pynamit.simulation.electrodynamics.gap_potential import project_voltage
from pynamit.simulation.evolution import _integer_option


def _check_saved(name, actual, expected):
    """Compare a physical field or state with its recorded scale."""
    actual, expected = np.asarray(actual), np.asarray(expected)
    scale = np.max(abs(expected))
    if actual.shape != expected.shape or not np.allclose(
        actual, expected, atol=1e-10 * scale, rtol=1e-9
    ):
        raise ValueError(
            f"Saved {name} disagrees with the reconstructed gap. Check inputs and basis."
        )


class GapReconstruction:
    """Keep the operators of one common-current run across probes."""

    def __init__(self, inputs, saved, *, potential_degree="auto"):
        if (
            saved.attrs.get("upper_closure") != "common"
            or saved.attrs.get("circuit_basis") != "closed_first"
        ):
            raise ValueError(
                "Use a common-current trajectory with the closed-first circuit basis."
            )
        if potential_degree is not None:
            limit = min(saved.attrs[k] for k in ("cap_rows", "closed_rows", "upper_cap_rows"))
            # Leave at least two quadrature rows per fitted degree
            # on the coarsest part of either surface.
            if isinstance(potential_degree, str) and potential_degree == "auto":
                potential_degree = limit // 2
            potential_degree = _integer_option(potential_degree, name="potential_degree")
            if potential_degree >= limit:
                raise ValueError(f"Use potential_degree below {limit} for this surface grid.")
        self.potential_degree = potential_degree
        self.inputs, self.saved = inputs, saved
        self.RI, self.RM = inputs.config.RI, inputs.config.RM
        self.basis = inputs.geometry.poloidal_basis
        self.times = np.asarray(saved.time.values)
        # Earlier files stored the total shell count and used
        # exactly eight Gauss nodes per radial piece.
        settings = {"radial_nodes_per_piece": 8, **saved.attrs}
        options = {
            key: settings[key]
            for key in (
                "cap_degree",
                "closed_count",
                "max_order",
                "load_degree",
                "load_order",
                "current_basis",
                "ionosphere_refinement",
                "radial_nodes_per_piece",
            )
        }
        with backend_context("numpy"):
            self.system = gap.assemble_gap(
                inputs,
                self.times,
                alfven_speed=saved.alfven_speed_m_s,
                stream_degree=saved.attrs.get("stream_degree"),
                stream_order=saved.attrs.get("stream_order"),
                upper_closure="common",
                reconstruct=True,
                **options,
            )
        system = self.system
        for key, value in system["attrs"].items():
            if key not in (
                "minimum_scaled_eigenvalue",
                "scaled_condition",
            ) and value != settings.get(key):
                raise ValueError(f"Saved gap setting {key} does not match the rebuilt system.")
        for key in ("theta", "phi"):
            _check_saved(key, getattr(system["currents"]["grid"], key), saved[key])
        _check_saved("area", system["currents"]["area"], saved.area)
        _check_saved("degree", self.basis.n, saved.degree)
        _check_saved("order", self.basis.m, saved.order)
        self.factor = gap_energy_factor(system["H"])
        self.load_factor = cho_factor(system["load"]["K"])
        self.knots = system["knots"]

    def at(self, time, *, side="right"):
        """Recover one state at model seconds within the saved run.

        Use the right derivative at a driver knot by default. At
        the last time only the incoming interval is available.
        """
        t = float(time)
        if not 0 <= t <= self.times[-1] or side not in ("left", "right"):
            raise ValueError("Use a time in the run and side='left' or 'right'.")
        s, knots = self.system, self.knots
        # Advance only the unsaved part from the preceding output.
        index = np.searchsorted(self.times, t, side="right") - 1
        start = 0.0 if index < 0 else self.times[index]
        y = np.zeros(len(s["H"]))
        if index >= 0:
            saved = self.saved.isel(time=index)
            y = saved.amplitude.values
            prescribed = np.array([np.interp(start, knots, row) for row in s["external"]])
            _check_saved("linkage", s["H"] @ y + s["F"] @ prescribed, saved.linkage)
            _check_saved("magnetic energy", 0.5 * y @ s["H"] @ y, saved.magnetic_energy)
        if t > start:
            segment = np.r_[start, knots[(knots > start) & (knots < t)], t]
            drivers = [
                np.array([np.interp(segment, knots, row) for row in s[key]])
                for key in ("external", "forcing")
            ]
            state = gap_linkage_evolution(
                s["H"], s["F"], s["D"], segment, *drivers, np.array([t]), initial_amplitudes=y
            )
            y = state["amplitudes"][:, 0]

        i = int(np.clip(np.searchsorted(knots, t, side=side) - 1, 0, max(len(knots) - 2, 0)))
        j = min(i + 1, len(knots) - 1)
        dt = knots[j] - knots[i]
        if not dt and any(self.inputs[k].time.size > 1 for k in self.inputs):
            raise ValueError("Input rates need a nonzero interval. Save a later time.")

        def driver(name):
            samples = s[name]
            rate = (samples[:, j] - samples[:, i]) / dt if dt else np.zeros(len(samples))
            return samples[:, i] + (t - knots[i]) * rate, rate

        e, de = driver("external")
        forcing, _ = driver("forcing")
        g, _ = driver("generator")
        # H y' = s - D y - F e'. Include the external flux once.
        dp = forcing - s["D"] @ y
        dy = cho_solve((self.factor, True), dp - s["F"] @ de)
        x = s["Q"] @ np.column_stack((y, dy))
        offset_rate = None if s["lift"] is None else driver("offset")[1]
        with backend_context("numpy"):
            snapshot = GapFields(self, t, x, np.column_stack((e, de)), g, offset_rate)
        # Compare sheet work with magnetic work in the linkage law.
        ion, upper = snapshot.ionosphere, snapshot.upper
        work = [z.area.values @ np.sum(z.K.values * z.E.values[1:], axis=0) for z in (ion, upper)]
        self_rate = y @ s["H"] @ dy
        external = y @ s["F"] @ de
        snapshot.power = xr.Dataset(
            {
                key: ((), watts, {"units": "W"})
                for key, watts in dict(
                    self_energy_rate=self_rate,
                    incident_work=external,
                    ionosphere_work=work[0],
                    upper_work=work[1],
                    residual=self_rate + external + sum(work),
                ).items()
            }
        )
        if index >= 0 and start == t:
            if s["lift"] is not None:
                _check_saved("stream_amplitude", snapshot.stream_amplitude, saved.stream_amplitude)
            n = np.asarray(self.basis.n)
            for name, value in (
                ("ground_Br", snapshot.inner_Br[:, 0] * (EARTH_RADIUS_M / self.RI) ** (n - 1)),
                ("joule_power", ion.area.values @ ion.joule_heating.values),
                ("alfven_power", upper.area.values @ upper.load_loss.values),
                ("Br", snapshot.inner_Br[:, 0]),
                ("upper_Br", snapshot.outer_Br[:, 0]),
                ("jr", snapshot.ionosphere.j[0]),
                ("E_theta", snapshot.ionosphere.E[1]),
                ("E_phi", snapshot.ionosphere.E[2]),
                ("joule_heating", snapshot.ionosphere.joule_heating),
            ):
                _check_saved(name, value, saved[name])
        return snapshot


def _dataset(time, radius, grid, **quantities):
    """Use physical component axes and the simulation's model frame."""
    data = xr.Dataset(
        coords={
            "time": ((), time, {"units": "s"}),
            "radius": ((), radius, {"units": "m"}),
            "theta": ("point", np.asarray(grid.theta), {"units": "degree"}),
            "phi": ("point", np.asarray(grid.phi), {"units": "degree"}),
            "component": ["r", "theta", "phi"],
            "horizontal": ["theta", "phi"],
        }
    )
    for name, (value, units) in quantities.items():
        dims = (
            ("point",)
            if value.ndim == 1
            else ("component" if value.shape[0] == 3 else "horizontal", "point")
        )
        data[name] = (dims, value, {"units": units})
    return data


def _energy(data):
    """Compute perturbation energy density and electromagnetic flux."""
    B = data.B.values
    data["magnetic_energy_density"] = (
        "point",
        np.sum(B**2, axis=0) / (2 * MU0),
        {"units": "J m-3"},
    )
    if "E" not in data:
        return data
    E = data.E.values
    B0 = data.B0.values
    data["drift"] = (
        data.B.dims,
        np.cross(E.T, B0.T).T / np.sum(B0**2, axis=0),
        {"units": "m s-1"},
    )
    data["poynting_flux"] = (
        ("component", "point"),
        np.cross(E.T, B.T).T / MU0,
        {"units": "W m-2"},
    )
    return data


class GapFields:
    """Evaluate the fields and energy flux of a single instant."""

    def __init__(self, run, time, x, incident, generator, offset_rate):
        self.run, self.time = run, time
        self.amplitudes = x
        self.incident = incident
        s, basis = run.system, run.basis
        n = np.asarray(basis.n)
        inner, outer = run.RI, run.RM
        self.inner_Br = (n * (n + 1) / inner)[:, None] * (s["P_inner"].T @ x)
        self.inner_Br += (inner / outer) ** (n[:, None] - 1) * incident
        self.outer_Br = (n * (n + 1) / outer)[:, None] * (s["P_outer"].T @ x) + incident

        # Physical sheet and neutral-frame dissipation, including
        # any stream that carries no retained magnetic moment.
        lower, top = s["currents"], s["upper"]
        fac = x[: len(s["items"])]
        sheet, K, E, heat = gap.ionosphere_fields(
            run.inputs, s, np.array([time]), x[:, :1], full=True
        )
        if s["lift"] is not None:
            self.stream_amplitude = sheet[len(fac) :, 0]
        dsheet = x[:, 1] if s["lift"] is None else s["lift"] @ x[:, 1] + offset_rate
        dK = lower["current"].transpose(0, 2, 1) @ dsheet
        self.ionosphere, self._inner_phi = self._boundary(
            lower, inner, self.inner_Br, fac, K[:, :, 0], dK, E[:, :, 0], upper=False
        )
        self.ionosphere["joule_heating"] = ("point", heat[:, 0], {"units": "W m-2"})
        # Both the driven part and Faraday circulation enter E.
        current, electric, drop = fields.upper_fields(run, fac, generator, self.outer_Br[:, 1])
        self.upper, self._outer_phi = self._boundary(
            top,
            outer,
            self.outer_Br,
            fac,
            current[:, :, 0],
            current[:, :, 1],
            electric,
            upper=True,
        )
        self.upper["load_voltage"] = ("point", drop, {"units": "V"})
        self.upper["load_loss"] = (
            "point",
            fields.upper_loss(top, current[:, :, 0], s["attrs"]["alfven_speed_m_s"]),
            {"units": "W m-2"},
        )

    def _boundary(self, surface, radius, Br, fac, K, dK, E, *, upper):
        """Take magnetic limits on either side of a surface current."""
        basis, s = self.run.basis, self.run.system
        n = np.asarray(basis.n)
        grid, B0, area = surface["grid"], surface["field"], surface["area"]
        # In the potential regions B_t = grad_Omega Y (rP)'/r.
        # At the top decompose the incident and decaying parts.
        P = Br * (radius / (n * (n + 1)))[:, None]
        slope = Br / n[:, None]
        if upper:
            slope = self.incident / n[:, None] - (Br - self.incident) / (n[:, None] + 1)
        B = np.zeros((3, grid.size, 2))
        A = np.zeros((2, grid.size, 2))
        Phi = np.zeros_like(n, dtype=float)
        curl = np.zeros_like(Phi)
        sign = 1 if upper else -1
        # Weak div K = +/- jr includes both line measures.
        jr = surface["jr"].T @ fac[:, 0]
        line = surface["sheet_current"].T @ fac[:, 0]
        rim = np.asarray(basis.scalar_evaluation_array(surface["sheet_grid"], persist=False))
        charge = sign * (rim.T @ (line * surface["sheet_weight"]))
        norms = s["magnetic"]["norms"] * n * (n + 1)
        for rows, Y, grad in fields.harmonics(basis, grid):
            B[0, rows] = Y @ Br
            B[1:, rows] = grad @ slope
            A[:, rows] = -fields.rotate(grad @ P)
            # E_t = -grad Phi - dA_t/dt. Independently project
            # the gradient and rotational parts of Ohm's law.
            weighted = E[:, rows][1:] * area[rows]
            charge += sign * (Y.T @ (jr[rows] * area[rows]))
            charge += np.einsum("ipk,ip->k", grad, K[:, rows] * area[rows]) / radius
            if self.run.potential_degree is None:
                Phi -= np.einsum("ipk,ip->k", grad, weighted)
            curl += np.einsum("ipk,ip->k", fields.rotate(grad), weighted)

        curl /= radius**3 * s["magnetic"]["norms"]
        other = B.copy()
        B[1:, :, 0] += sign * MU0 * fields.rotate(K)
        B[1:, :, 1] += sign * MU0 * fields.rotate(dK)
        # The ordinary radial current excludes the two line measures.
        j = B0 * (jr / B0[0])
        residual = E[1:] + A[:, :, 1]
        if self.run.potential_degree is None:
            Phi /= radius * norms
            potential = np.empty(grid.size)
            for rows, Y, grad in fields.harmonics(basis, grid):
                potential[rows] = Y @ Phi
                residual[:, rows] += grad @ Phi / radius
        else:
            if upper:
                x = (surface["branch"] * surface["tau"])[:: s["attrs"]["upper_longitudes"]]
                edge = 0.0
            else:
                x = surface["label_x"]
                edge = np.sqrt(1 - self.run.RI / self.run.RM)
            Phi, values, grad = project_voltage(
                x,
                edge,
                surface["gradient_map"],
                area,
                -radius * residual[..., None],
                self.run.potential_degree,
            )
            potential = values[:, 0]
            residual += grad[:, :, 0] / radius
        data = _dataset(
            self.time,
            radius,
            grid,
            area=(area, "m2"),
            K=(K, "A m-1"),
            dK_dt=(dK, "A m-1 s-1"),
            j=(j, "A m-2"),
            E=(E, "V m-1"),
            B0=(B0, "T"),
            B=(B[:, :, 0], "T"),
            B_other=(other[:, :, 0], "T"),
            dB_other_dt=(other[:, :, 1], "T s-1"),
            dB_dt=(B[:, :, 1], "T s-1"),
            A_t=(A[:, :, 0], "T m"),
            dA_t_dt=(A[:, :, 1], "V m-1"),
            Phi=(potential, "V"),
            potential_residual=(residual, "V m-1"),
        )
        data["current_residual"] = ("harmonic", charge, {"units": "A"})
        data["faraday_residual"] = ("harmonic", Br[:, 1] - curl, {"units": "T s-1"})
        return _energy(data), Phi

    def volume(self, radius_m, grid, *, step_m=500.0, node_count=16, electric=True):
        """Probe regular points in the open gap in model coordinates.

        Derivatives use centred differences over +/- step_m metres.
        Use smaller steps near an interface and refine node_count
        for the line integral. Set electric=False to skip voltage
        integration when sampling the magnetic field or current.
        """
        with backend_context("numpy"):
            node_count = _integer_option(node_count, name="node_count", minimum=2)
            values = fields.volume_fields(
                self, float(radius_m), grid, float(step_m), node_count, electric
            )
        return _energy(_dataset(self.time, radius_m, grid, **values))

    def line_balance(self, latitude, longitude, *, node_count=16):
        """Check potential differences against minus integral of dA/dt.

        Supply footprint labels at RI in magnetic degrees. Closed
        lines run south to north. For cap lines compare loops via
        the first cap line, cancelling one common gauge constant.
        """
        lat, lon = np.broadcast_arrays(np.asarray(latitude, float), np.asarray(longitude, float))
        node_count = _integer_option(node_count, name="node_count", minimum=2)
        if lat.size == 0:
            raise ValueError("Supply line labels and at least two integration nodes.")
        with backend_context("numpy"):
            cap, delta, voltage = fields.line_balance(self, lat.ravel(), lon.ravel(), node_count)
        residual = delta + voltage
        if np.any(cap):
            if np.count_nonzero(cap) < 2:
                raise ValueError("Include at least two cap lines for a gauge-independent loop.")
            residual[cap] -= residual[cap][0]
        return xr.Dataset(
            data_vars={
                "cap": ("line", cap),
                "potential_difference": ("line", delta, {"units": "V"}),
                "inductive_voltage": ("line", voltage, {"units": "V"}),
                "loop_residual": ("line", residual, {"units": "V"}),
            },
            coords={
                "latitude": ("line", lat.ravel(), {"units": "degree"}),
                "longitude": ("line", lon.ravel(), {"units": "degree"}),
                "time": ((), self.time, {"units": "s"}),
            },
        )

    def separatrix(self, radius_m, *, width=6):
        """Return both sheet currents and expected cap-minus-belt jumps.

        At RI include separate cap and belt limits of E, K and B.
        At RM the two branches meet. The two entries there are
        the south and north limits. Width counts Gauss rings used
        in each one-sided fit. Check convergence before interpreting.
        """
        radius = float(radius_m)
        if not self.run.RI <= radius <= self.run.RM:
            raise ValueError("Use a radius between the ionosphere and the upper boundary.")
        with backend_context("numpy"):
            grid, values = fields.separatrix(self, radius)
        data = _dataset(self.time, radius, grid, **values)
        if self.run.RI < radius < self.run.RM:
            return data
        top = radius == self.run.RM
        surface = self.upper if top else self.ionosphere
        attrs = self.run.system["attrs"]
        columns = grid.size // 2
        caps = attrs["upper_cap_rows" if top else "cap_rows"]
        closed = attrs["closed_rows"]
        width = _integer_option(width, name="width", minimum=3)
        if width > min(caps, closed):
            raise ValueError("Choose a fit width between 3 and the number of rows.")
        for name in ("E", "K", "B", "dB_dt"):
            array = surface[name].values.reshape(len(surface[name]), -1, columns)
            # Native order is S cap, S belt, N belt, N cap.
            sides = {"cap": (array[:, :caps][:, ::-1], array[:, -caps:], caps)}
            if not top:
                sides["belt"] = (
                    array[:, caps : caps + closed],
                    array[:, caps + closed : -caps][:, ::-1],
                    closed,
                )
            for side, (south, north, rows) in sides.items():
                limit = np.concatenate(
                    [fields.rim_values(a, rows, columns, width=width) for a in (south, north)],
                    axis=1,
                )
                data[name + "_" + side] = (surface[name].dims, limit, surface[name].attrs)
        # Outward radial line current is lost from the lower sheet
        # and delivered to the upper sheet. Test both balances.
        tangent = data.tangent.values
        south = np.stack((tangent[1], -tangent[0]))
        if top:
            flux = np.sum(south * data.K_cap.values, axis=0).reshape(2, columns)
            charge = flux[0] - flux[1] - data.line_current.values.reshape(2, columns).sum(axis=0)
            data["current_residual"] = ("rim", charge, {"units": "A rad-1"})
        else:
            delta = data.K_cap.values - data.K_belt.values
            charge = data.leg.values * np.sum(south * delta, axis=0) - data.line_current.values
            data["current_residual"] = ("point", charge, {"units": "A rad-1"})
        return data

    def across_separatrix(
        self, radius_m, points, *, distance_m, step_m, node_count=16, electric=True
    ):
        """Sample both sides at equal arc distances from the sheet.

        Select point indices from separatrix(radius_m) inside the
        gap. Follow the normal to the crossing curve on this sphere.
        Components use each probe's own local frame. Reduce distance
        and step together to study approach to the sheet.
        """
        r = float(radius_m)
        if not self.run.RI < r < self.run.RM or not 0 < step_m < distance_m < np.pi * r:
            raise ValueError("Use an interior shell and a step smaller than the probe distance.")
        indices = np.atleast_1d(points)
        if indices.ndim != 1 or not indices.size or indices.dtype.kind not in "iu":
            raise ValueError("Select one or more separatrix point indices.")
        rim = self.separatrix(r).isel(point=indices)
        # Local east, north and up components of the unit position
        # after a great-circle step towards the cap or closed belt.
        south, east = rim.normal.values[1:]
        angle = np.array([1.0, -1.0])[:, None] * distance_m / r
        scale = np.sin(angle) / np.hypot(south, east)
        enu = np.stack(
            (scale * east, -scale * south, np.broadcast_to(np.cos(angle), scale.shape)), axis=-1
        )
        with backend_context("numpy"):
            xyz = enu_to_ecef(enu, 90 - rim.theta.values, rim.phi.values)
            _, theta, phi = cartesian_to_spherical(xyz.reshape(-1, 3).T)
            grid = SphericalGrid(theta=theta, phi=phi)
        values = self.volume(r, grid, step_m=step_m, node_count=node_count, electric=electric)
        select = xr.DataArray(
            np.arange(grid.size).reshape(2, -1),
            dims=("side", "crossing"),
            coords={"side": ["cap", "belt"], "crossing": indices},
        )
        pair = values.isel(point=select)
        if np.any(pair.region.values[0] != rim.leg.values) or np.any(pair.region.values[1]):
            raise ValueError("Reduce the distance to keep both probes on the intended sides.")
        return pair.assign_coords(distance=((), distance_m, {"units": "m"}))

    def check_volume(
        self, radius_m, grid, *, spacing_m=3000.0, step_m=500.0, node_count=16, electric=True
    ):
        """Check local Maxwell laws with a wider stencil.

        Return the central values and signed residuals in SI units.
        This costs seven volume probes per point. Check convergence
        in both spacings and the physical basis away from sheets.
        """
        r, h = float(radius_m), float(spacing_m)
        if not 0 < step_m < h:
            raise ValueError("Use check spacing larger than the field derivative step.")
        samples = fields.angular_stencil(grid, r, h)
        estimates = [
            self.volume(radius, points, step_m=step_m, node_count=node_count, electric=electric)
            for radius, points in ((r, samples), (r + h, grid), (r - h, grid))
        ]
        centre, above, below = estimates
        region = np.vstack([d.region.values.reshape(-1, grid.size) for d in estimates])
        if np.any(region != region[0]):
            raise ValueError("The check would cross a separatrix. Reduce the spacing.")
        data = centre.isel(point=slice(grid.size)).copy()
        cot = 1 / np.tan(np.deg2rad(grid.theta))

        def derivatives(name):
            # Spherical curl and divergence. Distances along theta
            # and phi are arc lengths, with basis rotation explicit.
            v, south, north, east, west = np.split(centre[name].values, 5, axis=1)
            dr = (above[name].values - below[name].values) / (2 * h)
            dt = (south - north) / (2 * h)
            dp = (east - west) / (2 * h)
            curl = np.stack(
                (
                    dt[2] - dp[1] + cot * v[2] / r,
                    dp[0] - dr[2] - v[2] / r,
                    dr[1] + v[1] / r - dt[0],
                )
            )
            div = dr[0] + dt[1] + dp[2] + (2 * v[0] + cot * v[1]) / r
            return curl, div

        curl_B, div_B = derivatives("B")
        curl_A, _ = derivatives("A")
        _, div_j = derivatives("j")
        dims = data.B.dims
        data["curl_A_residual"] = (dims, curl_A - data.B.values, {"units": "T"})
        if electric:
            curl_E, _ = derivatives("E")
            data["faraday_residual"] = (dims, curl_E + data.dB_dt.values, {"units": "T s-1"})
        data["ampere_residual"] = (dims, curl_B / MU0 - data.j.values, {"units": "A m-2"})
        data["div_B"] = ("point", div_B, {"units": "T m-1"})
        data["div_j"] = ("point", div_j, {"units": "A m-3"})
        return data
