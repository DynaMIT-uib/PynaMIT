"""Evolve currents and solid-harmonic potentials under both loads.

The gap and lower ball supply H. The upper impedance and ionospheric
resistance supply W, including its Hall term: H xdot + W x + a d = 0.
Equilibrate before stepping the upper load by 20%. In the extra band,
evolve either all harmonics or the independent potential fields that
reproduce the currents' two radial traces. Neither normal is clamped.
Measured ribbon voltages do not enter the equation.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from experiments.igrf.spectral_energy import potential_modes
from scipy.linalg import eigvalsh
from scripts.tools.observe_coupled_fields import INNER, OUTER, read_arrays
from scripts.tools.solve_coupled_current_potential import equilibrated_load_step


def forms(p, P, mode, provenance):
    """Assemble magnetic energy and separate work on the two spheres."""

    def pair(n):
        return read_arrays(p / (n + "-20261119.npz"), provenance)

    old, om = pair("resolved-poloidal-B192-D24")
    bare, bm = pair("separate-original-boundary-work-for-harmonic-refinement")
    normals, nm = pair("direct-FAC-sheet-and-two-potential-normal-fields-L128")
    s, sm = pair(f"physical-normal-partner-potentials-25-{P}")
    gh = om["geometry_sha256"]
    assert gh == bm["geometry_sha256"] == sm["geometry_sha256"] == nm["geometry_sha256"]
    ell = s["degrees"]
    n0 = len(old["mass"])
    mix = np.r_[np.arange(88), n0 - 15 + np.arange(15)]
    select = (normals["degrees"] > 24) & (normals["degrees"] <= P)
    np.testing.assert_array_equal(normals["orders"][select], s["orders"])
    h = len(ell)
    weight = -np.array([INNER**2, OUTER**2])[:, None] * 4 * np.pi / (2 * ell + 1)
    if mode == "full":
        n = 2 * h
        mass = np.zeros((n, n))
        j = np.arange(h)
        one = np.ones((h, 1))
        zero = 0 * one
        for side, R in enumerate((INNER, OUTER)):
            for trial, (chi, U) in enumerate(((one, zero), (zero, -one))):
                mass[side * h + j, trial * h + j] = (
                    weight[side] * potential_modes(ell, R, chi, U)[0, :, 0]
                )
        cross = (weight[:, :, None] * normals["total_normal"][:, select]).reshape(n, 103).T
    else:
        assert mode == "partner"
        n = s["free_potentials"].shape[-1]
        mass = np.eye(n)
        cross = s["cross_energy"]
    high = n0 + np.arange(n)
    H = np.zeros((n0 + n, n0 + n))
    H[:n0, :n0] = old["mass"]
    H[np.ix_(mix, high)] = cross
    H[np.ix_(high, mix)] = cross.T
    H[n0:, n0:] = mass
    work = {}
    drive = {}
    for side, name in enumerate(("lower", "upper")):
        source_mode = "full" if P == 32 else mode
        a, am = pair(f"freely-evolving-harmonic-work-{name}-{source_mode}-P{P}")
        assert am["geometry_sha256"] == gh
        project = source_mode == "full" and mode == "partner"
        C = s["free_potentials"][side] if project else None
        low = 88 + 624 * side + np.arange(624)
        new = high if mode == "partner" else high[side * h : (side + 1) * h]
        for q in (5, 9):
            k = f"q{q}_"
            W = np.zeros_like(H)
            d = np.zeros(len(H))
            W[:n0, :n0] = bare[k + name + "_w"]
            d[:n0] = bare[k + name + "_d"]
            hj, jh, hh, lh, hl, inc = (
                a[k + key] for key in ("hj", "jh", "hh", "lh", "hl", "drive")
            )
            if project:
                hj, jh, hh, lh, hl, inc = (
                    C.T @ hj,
                    jh @ C,
                    C.T @ hh @ C,
                    lh @ C,
                    C.T @ hl,
                    C.T @ inc,
                )
            W[np.ix_(new, mix)] = hj
            W[np.ix_(mix, new)] = jh
            W[np.ix_(new, new)] = hh
            W[np.ix_(low, new)] = lh
            W[np.ix_(new, low)] = hl
            d[new] = inc
            work[q, side] = W
            drive[q, side] = d
    return old, om, s, weight, H, work, drive


def evolved(p, out, P, mode):
    """Save both evolutions and check their initial rates."""
    pr = {}
    old, om, s, weight, H, work, drive = forms(p, P, mode, pr)
    ref, rm = read_arrays(
        p
        / "joint-current-and-both-boundary-normal-refinement-on-fifteen-physical-circuits-20261119.npz",
        pr,
    )
    assert rm["geometry_sha256"] == om["geometry_sha256"]
    low = ref["degrees"] <= 24
    high = (ref["degrees"] > 24) & (ref["degrees"] <= P)
    inband = ref["degrees"] <= P
    np.testing.assert_array_equal(ref["degrees"][high], s["degrees"])
    np.testing.assert_array_equal(ref["orders"][high], s["orders"])
    nb = len(old["mass"])
    extra = np.arange(nb, len(H))
    mix = np.r_[np.arange(88), nb - 15 + np.arange(15)]
    duplicate = [j for j, pmax in enumerate((24, 48, 80, 192), start=33) if pmax <= P]
    W = work[9, 0] + work[9, 1]
    d = drive[9, 0] + drive[9, 1]
    g = 1.2
    times = old["times"]
    save = dict(mass=H, work=W, unit_drive=d, times=times)
    rows = []
    for count in (0, 15):
        k = f"m{count}_"
        ix = np.r_[np.setdiff1d(old[k + "retained"], duplicate), extra]
        h = H[np.ix_(ix, ix)]
        w = W[np.ix_(ix, ix)]
        f = d[ix]
        sig = np.sqrt(h.diagonal())
        sw = np.sqrt(w.diagonal())
        hs = h / np.outer(sig, sig)
        ws = w / np.outer(sw, sw)
        mmin = float(eigvalsh((hs + hs.T) / 2, subset_by_index=[0, 0])[0])
        wmin = float(eigvalsh((ws + ws.T) / 2, subset_by_index=[0, 0])[0])
        if min(mmin, wmin) <= 0:
            raise ArithmeticError((P, mode, count, mmin, wmin))
        x, v, mean, pre = equilibrated_load_step(h, w, f, times, drive_scale=g)
        save[k + "retained"] = ix
        for label, coords in [
            ("state", x),
            ("rate", v),
            ("mean", mean),
            ("pre_rate", pre[:, None]),
        ]:
            batch = np.zeros((len(H), coords.shape[1]))
            batch[ix] = coords
            save[k + label] = batch
        # Check against the unrestricted switch rate after solving.
        code = f"B192_P{P}_m{count}_"
        u = np.zeros(len(H))
        u[mix] = ref[code + "currents"]
        free = ref[code + "free_potential"]
        u[88 : nb - 15] = free[:, low[inband]].ravel()
        uh = free[:, high[inband]]
        if mode == "full":
            u[extra] = uh.ravel()
        else:
            u[extra] = np.einsum("bh,bhr,bh->r", weight, s["both_normals"], uh, optimize=True)
        st = v[:, 0] - pre
        delta = st - u[ix]
        rel = float(np.sqrt(delta @ h @ delta / (st @ h @ st)))
        eq = float(
            np.linalg.norm((h @ st + (g - 1) * f) / sig) / np.linalg.norm((g - 1) * f / sig)
        )
        rows.append(
            dict(
                added=count,
                active=len(ix),
                minimum_scaled_mass=mmin,
                minimum_scaled_passive_work=wmin,
                prestep_rate_over_response_magnetic_norm=float(
                    np.sqrt(pre @ h @ pre / (st @ h @ st))
                ),
                switch_vs_unrestricted_two_normal_solution_magnetic_relative=rel,
                relative_driven_equation_scaled=eq,
            )
        )
        print(P, mode, count, rows[-1], flush=True)
    with out.with_suffix(".npz").open("xb") as f:
        np.savez_compressed(f, **save)
    with out.with_suffix(".npz").open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    with out.open("x") as f:
        json.dump(
            dict(
                scope=__doc__,
                sha256=sha,
                geometry_sha256=om["geometry_sha256"],
                degree=P,
                mode=mode,
                mixed_field_band=192,
                coordinates="83 old plus 5 local, lower/upper harmonics through 24, 15 meridional FACs, extra free harmonics",
                replaced_parent_indices=duplicate,
                drive_scale=g,
                units=om["units"],
                times_s=times.tolist(),
                rows=rows,
                provenance=pr,
                executed_source=Path(__file__).read_text(),
                full_model_accepted=False,
            ),
            f,
            indent=2,
            allow_nan=False,
        )


if __name__ == "__main__":
    evolved(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
