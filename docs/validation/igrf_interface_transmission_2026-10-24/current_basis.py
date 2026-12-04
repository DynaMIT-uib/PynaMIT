"""Well-scaled FAC and separating-sheet coordinates on the gap charts.

Closed Legendre polynomials and one logarithm accompany independent
cap FACs and separating sheets. Cap *numerators* use an orthogonal
three-term recurrence. The angle space lets every nonzero geographic
Fourier mode vanish linearly at the pole; the sine-coordinate space
retains the old cos(a)^m restriction for saved comparisons. Interface
residues remain explicit. One bounded direction balances total current.

This experimental preparation is a NumPy/SciPy boundary. The norm used
to choose coordinates is not a new load law or magnetic-energy model.
"""

import numpy as np
from closed_local_sources import labels_fourier
from numpy.polynomial.legendre import legvander
from scipy.sparse import csc_array, lil_array
from scipy.special import roots_legendre
from scripts.tools.check_igrf_boundary_field import current_flux_density
from scripts.tools.check_igrf_tube_field import tube_sheet_geometry
from steady_check import INNER


class CapPolynomials:
    """Orthogonal cap numerators, with an explicit grazing residue.

    beta=sin(a)*alpha. In angle coordinates, bounded numerators are
    sin(a)*cos(a)^k P(2*a/pi), with k=0 at m=0 and k=1 otherwise.
    Geographic apex longitude is not polar azimuth, so m must not set
    the vanishing power. Angle polynomials admit both polar parities.

    Sine coordinates instead retain sin(a)*cos(a)^m P(sin(a)), exactly
    the archived space. Orthogonalize in the declared coordinate's
    uniform measure. Project cos(a)^(k+2) off the bounded modes; its
    normalized residue sets the same physical transmission source.
    """

    def __init__(self, degree, order, *, coordinate="sine"):
        if degree < 2 or order < 0:
            raise ValueError("Cap currents need degree >= 2 and nonnegative order.")
        if coordinate not in ("sine", "angle"):
            raise ValueError("Cap coordinates are 'sine' or 'angle'.")
        self.degree, self.order = degree, order
        self.coordinate = coordinate
        self.powers = np.arange(order + 1)
        if coordinate == "angle":
            self.powers = np.minimum(self.powers, 1)
        self.recurrences, self.projections, self.residue = [], [], []
        for m in range(self.powers[-1] + 1):
            # Polynomial products are exact in the sine space; analytic
            # trigonometric weights converge rapidly in the angle space.
            z, w = roots_legendre(max(64, degree + m + 2))
            q, w = (z + 1) / 2, w / 2
            s, rho = (
                (q, np.sqrt(1 - q * q))
                if coordinate == "sine"
                else (np.sin(np.pi * q / 2), np.cos(np.pi * q / 2))
            )
            envelope = (1 - q * q) ** (m / 2) if coordinate == "sine" else rho**m
            weight = w * (s * envelope) ** 2
            mass = weight.sum()
            Q = np.zeros((len(q), degree))
            Q[:, 0] = 1 / np.sqrt(mass)
            diagonal, off = [], []
            for n in range(degree - 1):
                a = weight @ (q * Q[:, n] ** 2)
                rest = (q - a) * Q[:, n]
                if n:
                    rest -= off[-1] * Q[:, n - 1]
                b = np.sqrt(weight @ (rest * rest))
                diagonal.append(a)
                off.append(b)
                Q[:, n + 1] = rest / b
            bounded = s[:, None] * envelope[:, None] * Q
            lifting = ((1 - q * q) if coordinate == "sine" else rho**2) * envelope
            projection = bounded.T @ (w * lifting)
            rest = lifting - bounded @ projection
            norm = np.sqrt(w @ (rest * rest))
            self.recurrences.append((np.array(diagonal), np.array(off), mass))
            self.projections.append(projection)
            self.residue.append(1 / norm)
        self.residue = np.asarray(self.residue)[self.powers]

    def values(self, angle, *, phases=None):
        """Return beta values with axes (point, polynomial, phase).

        Optional phase indices avoid expanding identical meridional
        profiles when a source integral groups their Fourier modes.
        """
        angle = np.asarray(angle).reshape(-1)
        s, rho = np.sin(angle), np.cos(angle)
        q = s if self.coordinate == "sine" else 2 * angle / np.pi
        phase_powers = self.powers[np.r_[0, np.repeat(np.arange(1, self.order + 1), 2)]]
        if phases is not None:
            phase_powers = phase_powers[np.asarray(phases)]
        result = np.empty((len(q), self.degree + 1, len(phase_powers)))
        for m, ((diagonal, off, mass), projection) in enumerate(
            zip(self.recurrences, self.projections, strict=True)
        ):
            Q = np.zeros((len(q), self.degree))
            Q[:, 0] = 1 / np.sqrt(mass)
            for n, a in enumerate(diagonal):
                rest = (q - a) * Q[:, n]
                if n:
                    rest -= off[n - 1] * Q[:, n - 1]
                Q[:, n + 1] = rest / off[n]
            bounded = s[:, None] * rho[:, None] ** m * Q
            residue = (rho ** (m + 2) - bounded @ projection) * self.residue[m]
            values = np.column_stack((residue, bounded))
            phases = np.flatnonzero(phase_powers == m)
            result[:, :, phases] = values[:, :, None]
        return result

    def analysis(self):
        """Map old Legendre numerators to these coordinates, exactly."""
        if self.coordinate != "sine":
            raise ValueError("Import Legendre currents into the sine space before projecting.")
        z, w = roots_legendre(max(64, self.degree + self.order + 2))
        q, w = (z + 1) / 2, w / 2
        a = np.arcsin(q)
        old = legvander(z, self.degree)
        values = self.values(a)
        orders = np.r_[0, np.repeat(np.arange(1, self.order + 1), 2)]
        envelope = np.cos(a[:, None]) ** orders
        return np.einsum("qpm,ql,qm,q->mpl", values, old, envelope, w)


class CurrentBasis:
    """One complete balanced current space, without historical borders.

    Primitive ordering is closed, cap0, cap1, sheet0, sheet1, logarithm.
    All fields are retained. The reduced vector omits one bounded cap
    coefficient fixed by the single global net-current constraint.
    """

    def __init__(self, geometry, *, closed, cap, log_order, paired_log, cap_coordinate="sine"):
        self.closed, self.cap = tuple(closed), tuple(cap)
        self.log_order, self.paired_log = log_order, paired_log
        if not 0 <= log_order <= closed[1]:
            raise ValueError("Closed currents must resolve their logarithmic phases.")
        self.cap_coordinate = cap_coordinate
        self.cap_polynomials = CapPolynomials(*cap, coordinate=cap_coordinate)
        p, m = closed
        self.closed_scale = np.sqrt((2 * np.arange(p + 1) + 1) / 2)
        self.log_scale = (p + 1) / np.sqrt(2)
        ell = np.arange(1, p + 1)
        self.log_projection = np.r_[1.0, (2 * ell + 1) / (ell * (ell + 1))]
        self.slices, self.shapes = {}, {}
        offset = 0
        for name, shape in (
            ("closed", (p + 1, 2 * m + 1)),
            ("cap0", (cap[0] + 1, 2 * cap[1] + 1)),
            ("cap1", (cap[0] + 1, 2 * cap[1] + 1)),
            ("sheet0", (1, 2 * cap[1] + 1)),
            ("sheet1", (1, 2 * cap[1] + 1)),
            ("logarithm", (1, 2 * log_order + 1)),
        ):
            size = int(np.prod(shape))
            self.slices[name], self.shapes[name] = slice(offset, offset + size), shape
            offset += size
        self.primitive_count = offset
        self.net_flux = self._net_flux(geometry)
        self.anchor = self.slices["cap0"].start + self.shapes["cap0"][1]
        self.keep = np.delete(np.arange(offset), self.anchor)
        self.count = len(self.keep)
        self.embedding = csc_array(
            (
                np.r_[np.ones(self.count), -self.net_flux[self.keep] / self.net_flux[self.anchor]],
                (
                    np.r_[self.keep, np.full(self.count, self.anchor)],
                    np.tile(np.arange(self.count), 2),
                ),
            ),
            shape=(offset, self.count),
        )
        self.embedding.eliminate_zeros()

    def _net_flux(self, geometry):
        """Conserved endpoint flux; closed branches cancel."""
        order = self.cap[1]
        z, w = roots_legendre(max(64, self.cap[0] + order + 2))
        a, wa = (z + 1) * np.pi / 4, w * np.pi / 4
        nv = max(128, 2 * (order + 1))
        v, dv = 2 * np.pi * np.arange(nv) / nv, 2 * np.pi / nv
        aa, vv = np.broadcast_arrays(a[:, None], v)
        flux = current_flux_density(
            geometry["cap"]["boundaries"][INNER],
            aa,
            vv,
            radial_degree=0,
            longitude_degree=0,
            cap_profile="grazing",
        ).reshape(len(a), nv)
        values, V = self.cap_polynomials.values(a), labels_fourier(v, order)
        cap = np.einsum("av,apm,vm,a->pm", flux, values, V, wa) * dv
        sheet = tube_sheet_geometry(geometry["cap"])
        F = (np.exp(1j * v[:, None] * sheet["orders"]) @ sheet["flux"]).real
        line = (F @ V) * dv
        result = np.zeros(self.primitive_count)
        for leg in (0, 1):
            result[self.slices[f"cap{leg}"]] = (1 - 2 * leg) * cap.ravel()
            result[self.slices[f"sheet{leg}"]] = (1 - 2 * leg) * line
        return result

    def mode_indices(self, order):
        """Primitive indices of one Fourier pair (one phase at m=0)."""
        result = []
        phases = [0] if order == 0 else [2 * order - 1, 2 * order]
        for name, shape in self.shapes.items():
            if phases[-1] < shape[1]:
                indices = np.arange(self.slices[name].start, self.slices[name].stop).reshape(shape)
                result.extend(indices[:, phases].ravel())
        return np.array(result, dtype=int)

    def regular_cap_modes(self, radial_degree, longitude_order):
        """Return balanced cap FACs that vanish at the separating line.

        On each leg alpha = q cos(a)^k Q_p(q) V_m(v), where a and v
        are constant tube labels, q is the native cap coordinate and
        p=0,...,radial_degree. Multiplication by q is the three-term
        recurrence of the native polynomials. Thus the modes live
        exactly in the existing current space: no fit, sheet, new
        singular term, or independent magnetic boundary condition.
        """
        cap = self.cap_polynomials
        if not (0 <= radial_degree <= cap.degree - 2 and 0 <= longitude_order <= cap.order):
            raise ValueError("The cap must contain q times every requested bounded mode.")
        p = np.arange(radial_degree + 1)
        width = 2 * longitude_order + 1
        columns = np.arange(2 * len(p) * width).reshape(2, len(p), width)
        primitive = np.zeros((self.primitive_count, columns.size))
        for leg in (0, 1):
            name = f"cap{leg}"
            indices = np.arange(self.slices[name].start, self.slices[name].stop).reshape(
                self.shapes[name]
            )
            for phase in range(width):
                power = cap.powers[(phase + 1) // 2]
                diagonal, off, _ = cap.recurrences[power]
                col = columns[leg, :, phase]
                # Row 0 is the singular residue; row p+1 is bounded Q_p.
                primitive[indices[p + 1, phase], col] = diagonal[p]
                primitive[indices[p + 2, phase], col] = off[p]
                primitive[indices[p[1:], phase], col[1:]] = off[p[1:] - 1]
        # Balance the *combined* flux through both caps. Requiring zero
        # net on each leg separately would remove a physical current.
        net = self.net_flux @ primitive
        # The p=m=0 field on leg zero is one-signed. Using it at
        # every order makes smaller spaces literal subsets.
        return primitive[self.keep, 1:] - primitive[self.keep, 0, None] * (net[1:] / net[0])

    def source_profiles(self, amplitudes, region, angle, longitude, *, leg):
        """Evaluate smooth and log parts for conserved endpoint flux.

        Closed volume: alpha=smooth+logarithmic*log(cos(angle)^2).
        Cap volume: beta=sin(angle)*alpha=smooth, with zero log part.
        Sheet: the physical line-current strength is smooth.
        Keeping the log amplitude separate permits product quadrature.
        No ill-conditioned Legendre back-conversion is used on caps.
        A matrix of amplitudes evaluates its field columns together.
        """
        primitive = self.embedding @ np.asarray(amplitudes)
        fields = primitive.shape[1:]
        a, v = (x.ravel() for x in np.broadcast_arrays(angle, longitude))
        if region == "closed":
            P = legvander(2 * np.sin(a) ** 2 - 1, self.closed[0])
            V = labels_fourier(v, self.closed[1])
            C = primitive[self.slices[region]].reshape(*self.shapes[region], *fields)
            smooth = np.einsum("qp,pm...,qm->q...", P * self.closed_scale, C, V, optimize=True)
            logarithmic = self.log_scale * (
                V[:, : 2 * self.log_order + 1] @ primitive[self.slices["logarithm"]]
            )
            smooth += np.einsum("q,q...->q...", P @ self.log_projection, logarithmic)
            return smooth, logarithmic
        V = labels_fourier(v, self.cap[1])
        if region == "cap":
            C = primitive[self.slices[f"cap{leg}"]].reshape(*self.shapes[f"cap{leg}"], *fields)
            smooth = np.einsum(
                "qpm,pm...,qm->q...", self.cap_polynomials.values(a), C, V, optimize=True
            )
        elif region == "sheet":
            smooth = V @ primitive[self.slices[f"sheet{leg}"]]
        else:
            raise ValueError("Current regions are closed, cap or sheet.")
        return smooth, np.zeros_like(smooth)

    def coordinates(self, amplitudes=None, *, primitive=False):
        """Physical source maps for the cached boundary operators.

        Only the cap rows use the new recurrence. Closed polynomial and
        logarithmic rows retain their exact analytic product quadrature.
        The cap DF lifting depends on the actual grazing residue, not
        the orthogonal numerator's freely chosen bounded part.
        If columns of amplitudes select a trial space, apply them to
        all three maps, including the tied boundary potential.
        """
        P, M = max(self.closed[0], self.cap[0]), max(self.closed[1], self.cap[1])
        width, size = 2 * M + 1, (P + 1) * (2 * M + 1)
        raw = lil_array((3 * size + 2 * width, self.primitive_count))
        for name in ("closed", "cap0", "cap1", "sheet0", "sheet1"):
            shape, sl = self.shapes[name], self.slices[name]
            rows = (
                np.arange(size if not name.startswith("sheet") else width)
                .reshape(P + 1 if not name.startswith("sheet") else 1, width)[
                    : shape[0], : shape[1]
                ]
                .ravel()
            )
            block = (
                (0 if name == "closed" else 1 + int(name[-1]))
                if not name.startswith("sheet")
                else 3
            )
            rows += block * size + (int(name[-1]) * width if name.startswith("sheet") else 0)
            scale = (
                np.repeat(self.closed_scale, shape[1]) if name == "closed" else np.ones(len(rows))
            )
            raw[rows, np.arange(sl.start, sl.stop)] = scale
        lw = 2 * self.log_order + 1
        logs = lil_array((lw, self.primitive_count))
        log_indices = np.arange(self.slices["logarithm"].start, self.slices["logarithm"].stop)
        logs[np.arange(lw), log_indices] = self.log_scale
        for p, factor in enumerate(self.log_projection):
            raw[p * width + np.arange(lw), log_indices] = self.log_scale * factor
        cw = 2 * self.cap[1] + 1
        lifting = lil_array((10 * cw, self.primitive_count))
        orders = np.r_[0, np.repeat(np.arange(1, self.cap[1] + 1), 2)]
        residue = self.cap_polynomials.residue[orders]
        for leg in (0, 1):
            columns = self.slices[f"cap{leg}"].start + np.arange(cw)
            for p, factor in enumerate((2 / 3, -1 / 2, -1 / 6)):
                lifting[(4 * leg + p) * cw + np.arange(cw), columns] = factor * residue
            sl = self.slices[f"sheet{leg}"]
            lifting[(8 + leg) * cw + np.arange(cw), np.arange(sl.start, sl.stop)] = 1.0
        maps = [csc_array(x) for x in (raw, logs, lifting)]
        if not primitive:
            maps = [x @ self.embedding for x in maps]
        if amplitudes is not None:
            maps = [x @ amplitudes for x in maps]
        return dict(
            regular=maps[0],
            logarithmic=maps[1],
            lifting=maps[2],
            extra=None,
            degree=P,
            m=M,
            log_m=self.log_order,
            log_lifting=self.paired_log,
            cap_basis=self.cap_polynomials,
            closed=self.closed,
            count=maps[0].shape[1],
        )

    def project(self, amplitudes, previous):
        """Project currents on the same geometry, preserving residues.

        Enlarging the orthogonal space changes its residue and logarithm
        coordinates. Transform those functions too; padding their old
        coefficients would change FACs and interface sources. Nested
        spaces embed exactly. Changing the cap coordinate instead makes
        a constrained projection: no grazing residue or sheet is fitted
        away. Return the net-current correction and cap approximation
        errors separately. This transfers a seed, not a solved state.
        """
        if (
            any(
                a < b
                for a, b in zip(
                    self.closed + self.cap, previous.closed + previous.cap, strict=True
                )
            )
            or self.log_order < previous.log_order
            or self.paired_log != previous.paired_log
        ):
            raise ValueError(
                "Current projection requires nondecreasing orders and unchanged lifting."
            )
        amplitudes = np.asarray(amplitudes).reshape(previous.count)
        if (self.closed, self.cap, self.log_order, self.cap_coordinate) == (
            previous.closed,
            previous.cap,
            previous.log_order,
            previous.cap_coordinate,
        ):
            return (
                amplitudes.copy(),
                np.zeros(self.primitive_count),
                [dict(absolute_rms=0.0, relative_rms=0.0) for _ in (0, 1)],
            )
        old = previous.embedding @ amplitudes
        result = np.zeros(self.primitive_count)
        closed = result[self.slices["closed"]].reshape(self.shapes["closed"])
        p, m = previous.closed
        closed[: p + 1, : 2 * m + 1] = old[previous.slices["closed"]].reshape(
            previous.shapes["closed"]
        )
        logarithm = previous.log_scale * old[previous.slices["logarithm"]]
        result[self.slices["logarithm"]][: len(logarithm)] = logarithm / self.log_scale
        closed[p + 1 :, : len(logarithm)] -= (
            self.log_projection[p + 1 :] / self.closed_scale[p + 1 :]
        )[:, None] * logarithm

        # Use the target's orthogonality measure. A change of space is
        # not an exact embedding; its independently evaluated error is
        # returned below. No ill-conditioned monomial back-conversion.
        z, w = roots_legendre(max(128, self.cap[0] + previous.cap[0] + self.cap[1] + 2))
        angle = np.arcsin((z + 1) / 2) if self.cap_coordinate == "sine" else (z + 1) * np.pi / 4
        w = w / 2
        width = 2 * previous.cap[1] + 1
        new_values = self.cap_polynomials.values(angle)
        old_values = previous.cap_polynomials.values(angle)
        transform = np.einsum("qpm,qlm,q->mpl", new_values[:, :, :width], old_values, w)
        orders = np.r_[0, np.repeat(np.arange(1, previous.cap[1] + 1), 2)]
        residue_ratio = (
            previous.cap_polynomials.residue[orders] / self.cap_polynomials.residue[orders]
        )
        for leg in (0, 1):
            name = f"cap{leg}"
            old_cap = old[previous.slices[name]].reshape(previous.shapes[name])
            cap = result[self.slices[name]].reshape(self.shapes[name])
            cap[:, :width] = np.einsum("mpl,lm->pm", transform, old_cap)
            # The trace is known analytically: every bounded mode
            # vanishes at q=0. Preserve the tied DF source exactly.
            cap[0, :width] = old_cap[0] * residue_ratio
            name = f"sheet{leg}"
            result[self.slices[name]][:width] = old[previous.slices[name]]
        reduced = result[self.keep]
        balanced = self.embedding @ reduced
        # Observe at twice the projection quadrature, including the
        # separate global-balance adjustment. Uniform coordinate norm
        # of beta is reported, not magnetic energy or a voltage bound.
        z, w = roots_legendre(2 * len(angle))
        angle = np.arcsin((z + 1) / 2) if self.cap_coordinate == "sine" else (z + 1) * np.pi / 4
        w = w / 2
        new_values, old_values = (
            self.cap_polynomials.values(angle),
            previous.cap_polynomials.values(angle),
        )
        phase_norm = np.r_[1.0, np.full(2 * self.cap[1], 0.5)]
        errors = []
        for leg in (0, 1):
            name = f"cap{leg}"
            actual = np.einsum(
                "qpm,pm->qm", new_values, balanced[self.slices[name]].reshape(self.shapes[name])
            )
            expected = np.zeros_like(actual)
            expected[:, :width] = np.einsum(
                "qpm,pm->qm", old_values, old[previous.slices[name]].reshape(previous.shapes[name])
            )
            norm = np.sum(w[:, None] * phase_norm * expected**2)
            error = np.sum(w[:, None] * phase_norm * (actual - expected) ** 2)
            errors.append(
                dict(
                    absolute_rms=float(np.sqrt(error)),
                    relative_rms=float(np.sqrt(error / norm)) if norm else None,
                )
            )
        return reduced, balanced - result, errors

    def project_saved(self, h, amplitudes, *, added_closed=None):
        """Import a saved Legendre state at the file boundary.

        Projection uses exact polynomial quadrature, not an inverse of
        the ill-conditioned old coordinates. Return the small change
        required by the independently integrated net-current constraint
        separately; do not hide it as a fitted physical correction.
        """
        amplitudes = np.asarray(amplitudes).reshape(-1)
        P, M = int(h["current_degree"]), int(h["current_longitude_degree"])
        width, size = 2 * M + 1, (P + 1) * (2 * M + 1)
        nr, nl = h["current_amplitudes"].shape[1], h["closed_log_amplitudes"].shape[1]
        raw = h["current_amplitudes"] @ amplitudes[:nr]
        log = (h["closed_log_amplitudes"] @ amplitudes[nr : nr + nl])[: 2 * self.log_order + 1]
        result = np.zeros(self.primitive_count)
        closed = result[self.slices["closed"]].reshape(self.shapes["closed"])
        closed[: P + 1, :width] = raw[:size].reshape(P + 1, width)
        if added_closed is not None:
            closed.ravel()[added_closed] += amplitudes[nr + nl :]
        closed[:, : len(log)] -= self.log_projection[:, None] * log
        closed /= self.closed_scale[:, None]
        result[self.slices["logarithm"]] = log / self.log_scale
        analysis = self.cap_polynomials.analysis()
        cp, cm = self.cap
        for leg in (0, 1):
            cap = raw[(leg + 1) * size : (leg + 2) * size].reshape(P + 1, width)
            if np.any(cap[cp + 1 :] != 0) or np.any(cap[:, 2 * cm + 1 :] != 0):
                raise ValueError("The cap space must retain every saved current mode.")
            result[self.slices[f"cap{leg}"]] = np.einsum(
                "mpl,lm->pm", analysis, cap[: cp + 1, : 2 * cm + 1]
            ).ravel()
            sheet = raw[3 * size + leg * width : 3 * size + (leg + 1) * width]
            if np.any(sheet[2 * cm + 1 :] != 0):
                raise ValueError("The sheet space must retain every saved current mode.")
            result[self.slices[f"sheet{leg}"]] = sheet[: 2 * cm + 1]
        reduced = result[self.keep]
        return reduced, self.embedding @ reduced - result
