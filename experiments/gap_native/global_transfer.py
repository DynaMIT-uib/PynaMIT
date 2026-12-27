"""Exact cold propagation through each constant midpoint cell.

Use short lines and moderate shifts. Transfer matrices can grow
exponentially at large positive real Laplace frequencies.
The shared unknowns are the magnetic potential and free sheet stream.
No polynomial current basis is used in this reference.
"""

import json

import numpy as np
from kompe.constants import MU0

from experiments.gap_native.global_fields import RE, RI, background, geometry, gradients, medium
from experiments.gap_native.global_induction import assemble, diagnose, exchange, solve
from experiments.gap_native.global_pulse import CASES, ROOT
from experiments.gap_native.lower_density import tie_snapshot
from experiments.gap_native.lower_lines import lower_fractions


def propagate(line, s, low):
    """Map (Vtop, Itop, psi) to both traces and the magnetic source.

    Starting at the far end, integrate dV/dx=s(L I+B psi),
    dI/dx=s C V. x increases towards the foot by one per cell.
    L C = tau² Id. Accumulate B.T integral(I dx) for the common
    magnetic equation before prescribing either terminal.
    """
    w, C, L, B = (line[name] for name in ("weight", "C", "L", "B"))
    nr, nc, _, m = B.shape
    trace = np.zeros((nr, 4, 4 + m), complex)
    trace[:, :, :4] = np.eye(4)
    end = np.zeros((nr, m, 4), complex)
    field = np.zeros((m, m), complex)
    # A near fraction of zero gives a single unsplit transfer.
    if abs(s.real) * line["tau"].sum(axis=1).max() > 12:
        raise ValueError("Reduce the real shift to avoid transfer growth.")
    for upper, widths in ((True, 1 - low), (False, low)):
        for j in range(nc - 1, -1, -1):
            f = widths[:, j, None, None]
            if not f.any():
                continue
            cap, ell, b = C[:, j], L[:, j], B[:, j]
            z = s * f * line["tau"][:, j, None, None]
            # Regular at both a tangent cut and a vanishing cell.
            z2 = z * z
            sinc = np.sinc(1j * z / np.pi)
            c2 = 0.5 * np.sinc(1j * z / (2 * np.pi)) ** 2
            c3 = np.divide(sinc - 1, z2, out=np.zeros_like(z), where=z2 != 0)
            c3 = np.where(abs(z) < 1e-3, 1 / 6 + z2 / 120 + z2**2 / 5040, c3)
            V, current = trace[:, :2], trace[:, 2:]
            drop = ell @ current
            drop[:, :, 4:] += b
            dI = s * f * (cap @ V)
            ddI = (s * f) ** 2 * (cap @ drop)
            mean = current + c2 * dI + c3 * ddI
            adj = (f * b).swapaxes(1, 2)
            end += adj @ mean[:, :, :4]
            field += (adj * w[:, None, None]).transpose(1, 0, 2).reshape(m, -1) @ mean[
                :, :, 4:
            ].reshape(-1, m)
            V[:] = np.cosh(z) * V + s * f * sinc * drop
            current[:] += sinc * dI + c2 * ddI
        if upper:
            cut = trace.copy()
    return trace, cut, end, field


def _exact(chart, model, s, settings, snapshot, cut=None):
    """Keep geometry and sheet, replacing the line equations."""
    rows, cells = settings["rows"], settings["cells"]
    plasma = {k: settings[k] for k in ("case", "scale_m", "omit_below") if k in settings}
    space = model["space"]
    k, m = space["low"].shape
    # The magnetic stationarity rows can be divided by s.
    A = model["H"].astype(complex)
    A[m:] *= s
    A[m:, m:] += model["R"]
    rhs = np.r_[np.zeros(m), model["f"]].astype(complex)
    maps = []
    for leg in model["legs"]:
        opened = leg["terminal"] is not None
        line = geometry(chart, space["rm"], rows, cells, opened, leg["side"])
        line.update(medium(line, snapshot=snapshot, **plasma))
        g = gradients(space.get("base", space), line["radius"] / RI, line["theta"], line["phi"])
        if "cap_modes" in space:
            from experiments.gap_native.spatial_caps import cap_gradients, cap_stream

            cap_stream(line, chart, space)
            g = cap_gradients(space, line, slice(None), g)
        L = MU0 * line["length"][..., None, None] * np.linalg.inv(line["M"])
        B = (
            -MU0
            * (line["length"] * line["area"])[..., None, None]
            * (line["H"].swapaxes(-1, -2) @ g)
        )
        line.update(L=L, B=B, tau=np.sqrt((L @ line["C"])[..., 0, 0]))
        low = np.zeros_like(line["length"]) if cut is None else lower_fractions(line, cut)
        base, mid, end, field = propagate(line, s, low)
        A[:m, :m] += field
        foot = leg["foot"]
        W = foot["area"][:, None, None] * (foot["jump"].swapaxes(1, 2) @ foot["R"] @ foot["jump"])
        rule = base[:, :2] + W @ base[:, 2:]
        # The first two tests of the shared sheet form are the
        # through currents. They give exactly the imposed foot law.
        drive = np.concatenate(
            (-rule[:, :, 4:], -leg["forward"][:, :2], leg["f"][:, :2, None]), axis=2
        )
        M = rule[:, :, :4]
        top = None
        if opened:
            load = np.concatenate((np.broadcast_to(np.eye(2), W.shape), -leg["terminal"]), axis=2)
            M = np.concatenate((M, load), axis=1)
            voltage = np.zeros_like(drive)
            if leg["source"] is not None:
                voltage[:, :, -1] = -leg["source"]
                drive[:, :, -1] -= leg["source"]
            top = np.linalg.solve(M, np.concatenate((drive, voltage), axis=1))
        maps.append(dict(M=M, drive=drive, base=base, mid=mid, end=end, top=top))

    north, south = maps[:2]
    sign = np.array([1, 1, -1, -1])
    north["top"] = np.linalg.solve(
        np.concatenate((north["M"], south["M"] * sign), axis=1),
        np.concatenate((north["drive"], south["drive"]), axis=1),
    )
    south["top"] = sign[None, :, None] * north["top"]
    for leg, item in zip(model["legs"], maps, strict=True):
        base, top = item["base"], item["top"]
        current = base[:, 2:, :4] @ top
        current[:, :, :m] += base[:, 2:, 4:]
        item["current"] = current
        w = leg["w"]
        for sl, block, x in (
            (slice(m), item["end"], top),
            (slice(m, None), leg["back"][:, :, :2], current),
        ):
            left = (block * w[:, None, None]).transpose(1, 0, 2)
            work = left.reshape(len(left), -1) @ x.reshape(-1, m + k + 1)
            A[sl] += work[:, :-1]
            rhs[sl] -= work[:, -1]
    z = np.linalg.solve(A, rhs)
    coeff = np.r_[z, 1.0]
    fields = []
    traces = []
    for leg, item in zip(model["legs"], maps, strict=True):
        foot = leg["foot"]
        K = (foot["jump"] @ (item["current"] @ coeff)[..., None])[..., 0] + foot["stream"] @ z[m:]
        fields.append(K * np.sqrt(leg["w"] * foot["area"])[:, None])
        mid = item["mid"]
        traces.append(
            (mid[:, :, :4] @ (item["top"] @ coeff)[..., None])[..., 0] + mid[:, :, 4:] @ z[:m]
        )
    return np.vstack(fields), z, traces


def compare(chart, settings, snapshot, periods=(10, 60, 600), cuts=(1.05, 1.5, 2.5)):
    """Compare weighted complex sheet vectors and cut traces."""
    if settings.get("pressure_pa", 0) != 0:
        raise ValueError("The exponential reference uses a cold plasma.")
    model = assemble(chart, **settings, snapshot=snapshot, cut=cuts[0] * RE)
    out = {}
    for T in periods:
        s = (1 + 2j * np.pi) / T
        ref, z, _ = _exact(chart, model, s, settings, snapshot)
        x = solve(model, s)
        K = diagnose(model, x, s)["sheet"]
        ss = np.vstack(
            [
                RI * k * np.sqrt(leg["w"] * leg["foot"]["area"])[:, None]
                for leg, k in zip(model["legs"], K, strict=True)
            ]
        )
        data = dict(sheet=np.linalg.norm(ss - ref) / np.linalg.norm(ref), split={})
        for c in cuts:
            field, zz, traces = _exact(chart, model, s, settings, snapshot, c * RE)
            data["split"][c] = dict(
                sheet=np.linalg.norm(field - ref) / np.linalg.norm(ref),
                shared=np.linalg.norm(zz - z) / np.linalg.norm(z),
            )
            if c == cuts[0]:
                v = exchange(model, x, s)
                for name, sl in (("voltage", slice(2)), ("current", slice(2, None))):
                    values = np.vstack([g[name] for g in v])
                    target = np.vstack([t[g["ix"], sl] for g, t in zip(v, traces, strict=True)])
                    data[name] = np.linalg.norm(values - target) / np.linalg.norm(target)
        out[T] = data
    return out


if __name__ == "__main__":
    chart = background(columns=12)
    snap = tie_snapshot()
    report = {}
    for cells, order in ((8, 8), (16, 16), (32, 32), (32, 6), (32, 10)):
        row = compare(chart, dict(rows=8, cells=cells, order=order, degree=3, radial=4), snap)
        print(cells, order, row, flush=True)
        report[f"{cells}-{order}"] = row
    report["fine"] = compare(background(columns=24), CASES["fine"], snap, cuts=(1.5,))
    ROOT.mkdir(exist_ok=True, parents=True)
    (ROOT / "transfer.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
