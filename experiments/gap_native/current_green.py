"""Whole-line magnetic work on the current coordinates alone.

Currents in A comprise the two through currents and kinetic profiles
on each outward leg, plus the free ionospheric sheet stream. The
inductance is L_raw - F* F with F = W B and W.T W = G. G is the
magnetic Green operator with both vacuum continuations. B deposits
the particular field and sheet onto the magnetic tests. The star
includes ray weights. Keep F factored, never form a ray-pair matrix.
"""

import numpy as np
from kompe.constants import MU0
from scipy.linalg import cholesky, lu_factor, lu_solve, solve_triangular
from scipy.sparse.linalg import LinearOperator, gmres

from experiments.gap_native.global_fields import RI
from experiments.gap_native.global_induction import _ray_responses, angular_state, angular_system


def _product(matrix, vector):
    """Multiply both phases without copying the real matrix."""
    pair = np.ascontiguousarray(vector, dtype=complex).view(float).reshape(-1, 2)
    return np.ascontiguousarray(matrix @ pair).view(complex).ravel()


class CurrentGreen:
    """Factor the magnetic projection once, independently of frequency.

    With shell means, use the analytic free-space radial kernel. With
    directly integrated profiles use the inverse of the sampled gradient
    Gram. The latter preserves the discrete magnetic square even on an
    inaccurate angular grid. Both retain the full cap complement.
    """

    def __init__(self, model):
        self.model = model
        space = model["space"]
        base = space.get("base", space)
        if "shell_edges" not in base:
            raise ValueError("Assemble a radial shell model for current-space work.")
        self.width = m = space["low"].shape[1]
        gram = model["H"][:m, :m]
        if "shell_rule" in base:
            self.size = 0
            self.lower = cholesky(gram, lower=True)
            return
        self.size = j = base["low"].shape[1]
        n = np.asarray(base["basis"].n)
        d = np.diff(base["shell_edges"])
        a = n + 0.5
        self.nodes = (len(d) + 1) * len(n)
        self.decay = np.exp(-d[:, None] * a)
        # G_ij = exp(-a |z_i-z_j|)/(2a). Independent innovations
        # have variance 1 and 1-rho^2 at the first and later nodes.
        variance = np.vstack((np.ones_like(a), -np.expm1(-2 * d[:, None] * a)))
        self.scale = 1 / np.sqrt(gram.diagonal()[:j])
        self.scale[: self.nodes] = np.sqrt(variance / (4 * np.pi * MU0 * RI)).ravel()
        if j < m:
            self.cross = self._radial(gram[:j, j:], False)
            self.lower = cholesky(gram[j:, j:] - self.cross.T @ self.cross, lower=True)

    def _radial(self, loads, transpose):
        """Sweep nodal interactions and scale the local terms."""
        out = loads.copy(order="C")
        if transpose:
            out *= self.scale[:, None]
        rows = out[: self.nodes].reshape(len(self.decay) + 1, self.decay.shape[1], -1)
        if transpose:
            for i, rho in enumerate(self.decay):
                rows[i + 1] += rho[:, None] * rows[i]
        else:
            for i in reversed(range(len(self.decay))):
                rows[i] += self.decay[i, :, None] * rows[i + 1]
            out *= self.scale[:, None]
        return out

    def factor(self, loads, *, transpose=False):
        """Apply W or its transpose to real or complex loads."""
        x = np.asarray(loads)
        if x.ndim not in (1, 2) or len(x) != self.width:
            raise ValueError("Use one magnetic load per row.")
        b = np.asarray(x.reshape(self.width, -1), dtype=np.result_type(x, float))
        j = self.size
        if j == self.width:
            return self._radial(b, transpose).reshape(x.shape)
        if not j:
            if x.ndim == 1 and np.iscomplexobj(x):
                # Apply the real triangular factor to both phases,
                # avoiding a complex matrix copy at every iteration.
                pair = np.column_stack((x.real, x.imag))
                y = solve_triangular(self.lower, pair, lower=True, trans=int(transpose))
                return y[:, 0] + 1j * y[:, 1]
            return solve_triangular(self.lower, b, lower=True, trans=int(transpose)).reshape(
                x.shape
            )
        if transpose:
            cap = solve_triangular(self.lower, b[j:], lower=True, trans=1)
            radial = self._radial(b[:j] - self.cross @ cap, True)
        else:
            radial = self._radial(b[:j], False)
            cap = solve_triangular(self.lower, b[j:] - self.cross.T @ radial, lower=True)
        return np.vstack((radial, cap)).reshape(x.shape)

    def inductance(self, currents, stream):
        """Return unweighted ray and sheet flux linkages in Wb.

        Pair with a test current using one ray weight per ray.
        Off-grid rays see the induced field but cannot source it.
        """
        legs = self.model["legs"]
        m = self.width
        H = self.model["H"]
        chi = np.asarray(stream)
        if chi.shape != self.model["f"].shape or len(currents) != len(legs):
            raise ValueError("Supply all ray currents and the free stream.")
        b = H[:m, m:] @ chi
        for leg, x in zip(legs, currents, strict=True):
            if np.shape(x) != leg["f"].shape:
                raise ValueError("Use the assembled ray and current dimensions.")
            b = b + _product(leg["B"].reshape(-1, m).T, leg["w"][:, None] * x)
        reaction = self.factor(self.factor(b), transpose=True)
        sheet = H[m:, m:] @ chi - H[m:, :m] @ reaction
        lines = []
        for leg, x in zip(legs, currents, strict=True):
            mutual = _product(leg["B"].reshape(-1, m), reaction).reshape(x.shape)
            lines.append((leg["L"] @ x[..., None])[..., 0] - mutual)
        return lines, sheet


def _active(model, delay):
    """Remove only zero-weight samples from the current solve."""
    legs = []
    for leg in model["legs"]:
        use = leg["w"] > 0
        if use.all():
            legs.append(leg)
            continue
        subset = {
            key: leg[key][use] for key in ("q", "w", "L", "D", "A", "B", "forward", "back", "f")
        }
        if leg["terminal"] is not None:
            subset["terminal"] = leg["terminal"][use]
        legs.append(dict(leg, **subset))
    # The two orientations share the same terminal quadrature.
    use = model["legs"][2]["w"] > 0
    active = dict(model, legs=legs)
    if "fast" in model:
        active["fast"] = [(u[use], freq) for u, freq in model["fast"]]
    return active, None if delay is None else np.asarray(delay)[use]


def _short_basis(model, count):
    """Keep through currents and complete profile pairs."""
    legs = []
    for leg in model["legs"]:
        subset = {key: leg[key][:, :count, :count] for key in ("L", "A", "D")}
        for key in ("B", "forward", "f"):
            subset[key] = leg[key][:, :count]
        subset["back"] = leg["back"][:, :, :count]
        legs.append(dict(leg, **subset))
    return dict(model, legs=legs)


def _response(model, s, delay, drives):
    """Apply the apex and exterior laws to a single load."""
    legs = [
        dict(leg, f=f, B=leg["B"][:, :, :0], forward=leg["forward"][:, :, :0])
        for leg, f in zip(model["legs"], drives, strict=True)
    ]
    x, _, _ = _ray_responses(model, legs, s, delay)
    return [a[..., 0] for a in x]


def solve_currents(green, s, return_time=None, *, profiles=1, rtol=1e-10, maxiter=220):
    """Eliminate the low profiles and solve for kinetic currents.

    profiles counts pairs *in addition* to the through currents. It
    controls the preconditioner only. All assembled profiles are solved.
    The auxiliary amplitudes are minus the compressed current moments
    W B i, including the stream. The transpose sweep returns the
    reaction in the original basis for both back-application and
    uncondensed field diagnostics.
    """
    model = green.model
    if model["sound"] is not None or any("reference" in leg for leg in model["legs"]):
        raise ValueError("Use cold lines and prescribed incoming voltages.")
    if (
        not isinstance(profiles, int)
        or not 0 <= profiles < model["legs"][0]["f"].shape[1] // 2 - 1
    ):
        raise ValueError("Retain at least one profile pair for the current iteration.")
    if not 0 < rtol < 1 or not isinstance(maxiter, int) or maxiter < 1:
        raise ValueError("Use a positive iteration limit and 0 < rtol < 1.")
    if return_time is not None and np.shape(return_time) != model["legs"][2]["w"].shape:
        raise ValueError("Supply a return time for each terminal ray.")
    s = complex(s)
    active, delay = _active(model, return_time)
    legs = active["legs"]
    p = 2 * (profiles + 1)
    low = _short_basis(active, p)
    m = green.width

    # Factor the through-current, low-profile and free sheet response
    # once. Its magnetic interaction is -F.T F. Contract W after
    # summing ray moments instead of storing a second set of ray maps.
    raw = model["H"].copy()
    raw[:m, :m] = 0
    matrix, h = angular_system(dict(low, H=raw), s, delay)
    matrix[:m] = green.factor(matrix[:m])
    matrix[:, :m] = green.factor(matrix[:, :m].T).T
    matrix[np.arange(m), np.arange(m)] += s
    h[:m] = green.factor(h[:m])
    scale = np.sqrt(abs(matrix.diagonal()))
    factor = lu_factor(matrix / np.outer(scale, scale))
    sizes = [leg["f"][:, p:].size for leg in legs]
    weights = [np.sqrt(leg["w"][:, None]) for leg in legs]
    coupling = [(leg["D"] + s * leg["L"] + leg["A"] / s)[:, :p, p:] for leg in legs]

    def evaluate(v, source):
        # Complete the prescribed high currents with the compatible low
        # currents, first at zero sheet stream and zero mutual field.
        high = [
            x.reshape(len(w), -1) / w
            for x, w in zip(np.split(v, np.cumsum(sizes)[:-1]), weights, strict=True)
        ]
        drives = [-(Z @ x[..., None])[..., 0] for Z, x in zip(coupling, high, strict=True)]
        through = _response(low, s, delay, drives)
        load = np.zeros(m, complex)
        rhs = source * h
        for leg, x, y in zip(legs, through, high, strict=True):
            current = leg["w"][:, None] * np.column_stack((x, y))
            load += _product(leg["B"].reshape(-1, m).T, current)
            rhs[m:] -= np.sum((leg["back"] @ current[..., None])[..., 0], axis=0)
        rhs[:m] -= s * green.factor(load)
        moments = lu_solve(factor, rhs / scale) / scale
        reaction = green.factor(moments[:m], transpose=True)
        chi = moments[m:]
        # Back-apply the reciprocal magnetic interaction and the full
        # sheet law. The unrestricted ray response preconditions the
        # Schur complement on the high kinetic profiles.
        drives = []
        for leg in legs:
            shape = leg["f"].shape
            magnetic = _product(leg["B"].reshape(-1, m), reaction)
            sheet = _product(leg["forward"].reshape(-1, len(chi)), chi)
            drives.append(source * leg["f"] - (s * magnetic + sheet).reshape(shape))
        currents = _response(active, s, delay, drives)
        updated = np.concatenate(
            [(w * x[:, p:]).ravel() for x, w in zip(currents, weights, strict=True)]
        )
        return updated, np.r_[reaction, chi]

    # The polarization profiles have unit kinetic norm on each ray.
    # Their global coordinates therefore carry exactly sqrt(ray weight).
    size = sum(sizes)
    rhs, _ = evaluate(np.zeros(size, complex), 1)
    op = LinearOperator((size, size), matvec=lambda v: v - evaluate(v, 0)[0], dtype=complex)
    history = []
    current, flag = gmres(
        op,
        rhs,
        rtol=rtol,
        restart=maxiter,
        maxiter=1,
        callback_type="pr_norm",
        callback=history.append,
    )
    if flag:
        raise ArithmeticError(f"Current iteration failed to converge in {len(history)} steps.")
    check, z = evaluate(current, 1)
    residual = np.linalg.norm(current - check) / max(np.linalg.norm(rhs), np.finfo(float).tiny)
    state = angular_state(model, s, return_time, z)
    state.update(iterations=len(history), current_residual=residual)
    return state
