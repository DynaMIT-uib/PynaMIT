"""Separate the tested magnetic row into physical source contributions.

The pure closed test has chi_test=U_total,test=0; its stored regular
upper potential still contains the image R Br_test(R)/(l+1). Retain
that image in all cross terms. Compare each term with the direct
source action in circuit_poloidal_tail, never by fitting Faraday.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from closed_circuit_work import circuit_coordinates
from kompe import SHBasis
from magnetic_fields import read_arrays
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_loaded import drive_amplitude
from steady_check import INNER, OUTER, read_steady
from volume_sources import saved_current_coordinates


def main():
    """Read the forms used for the actual ODE, on its exact states."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("history", "projection", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh report.")
    pr = {}
    hist, hr = read_arrays(args.history, pr)
    ref = Path(hr["options"]["reference"])
    ep = Path(hr["options"]["energy"])
    h, g, parent = read_steady(ref)
    er = json.loads(ep.with_suffix(".json").read_text())
    for path, sha in [(ref, hr["reference_sha256"]), (ep, hr["provenance"][str(ep)])]:
        with path.open("rb") as f:
            pr[str(path)] = hashlib.file_digest(f, "sha256").hexdigest()
        if pr[str(path)] != sha:
            raise ValueError("Modified evolution input.")
    times = [5, 20]
    ix = [hist["times"].tolist().index(t) for t in times]
    rates = hist["rate"][ix].T
    states = hist["state"][ix].T
    q, test = circuit_coordinates(
        h,
        g,
        projection=args.projection,
        history_sha256=hr["sha256"],
        reference=(hr["options"]["reference"], parent["sha256"]),
    )
    q = np.pad(q, (0, saved_current_coordinates(h)[0].shape[1] - len(q)))
    tj = np.pad(q, (len(rates) - len(q), 0))
    unit = MAGNETIC_SCALE_T * REFERENCE_RADIUS_M**2
    with np.load(ep) as data:
        degree = int(data["energy_degree"])
        ell = np.asarray(SHBasis(degree, degree).n)
        norm = 4 * np.pi / (2 * ell + 1)
        H = (tj @ data["H"]) @ rates * unit
        lower = data["lower_jump"]
        np.testing.assert_allclose(lower @ tj, 0, atol=1e-12)
        chi = lower @ rates
        upper = data["upper_trace"]
        Br = data["current_normal"][1]
        Bt = Br @ q
        image = OUTER * Bt / (ell + 1)
        np.testing.assert_allclose(upper @ tj, image, atol=1e-12)
        U = upper @ rates - (OUTER / (ell + 1))[:, None] * (Br @ rates[-len(q) :])
    with np.load(ref) as d:
        D = ((tj @ d["D"]) @ states + (tj @ d["f"]) * drive_amplitude(np.array(times))) * unit
    cp = Path(er["options"]["current_energy"])
    lp = Path(er["options"]["lower_current_pairing"])
    for path in (cp, lp):
        with path.open("rb") as f:
            pr[str(path)] = hashlib.file_digest(f, "sha256").hexdigest()
        if pr[str(path)] != er["provenance"][str(path)]:
            raise ValueError("Modified energy component.")
    with np.load(cp) as d:
        tor = (q @ d["current_toroidal_energy"]) @ rates[-len(q) :] * unit
    with np.load(lp) as d:
        lower_free = -(d["pairing"] @ q) @ (d["potential_amplitudes"].T @ rates) * unit
    lower_image = -(OUTER * norm * ell * image * (INNER / OUTER) ** (ell + 1)) @ chi * unit
    upper_term = (OUTER * norm * (ell * image + OUTER * Bt)) @ U * unit
    lower_term = lower_free + lower_image
    current_pol = H - tor - lower_term - upper_term
    # Independent accounting of the free-current energy and both
    # directed upper cross terms, rather than defining it by a rest.
    rate_br = Br @ rates[-len(q) :]
    rate_image = (OUTER / (ell + 1))[:, None] * rate_br
    with np.load(cp) as d:
        part = (q @ d["current_poloidal_energy"]) @ rates[-len(q) :] * unit
        tail = (
            (q @ d["current_with_image_tail"]) @ rates[-len(q) :] * unit
            if "current_with_image_tail" in d
            else np.zeros(len(times))
        )
    image_cross = unit * (
        (OUTER * norm * ell * image + OUTER**2 * norm * Bt) @ rate_image
        + (OUTER**2 * norm * image) @ rate_br
    )
    np.testing.assert_allclose(part + image_cross + tail, current_pol, atol=2e-9, rtol=1e-10)
    terms = dict(
        magnetic=H,
        electric=D,
        toroidal=tor,
        current_poloidal_with_image=part + image_cross,
        current_with_image_above_trace_degree=tail,
        lower_with_reflection=lower_term,
        upper_total=upper_term,
        lower_free_cross=lower_free,
        lower_reflection=lower_image,
    )
    args.output.write_text(
        json.dumps(
            dict(
                history_sha256=hr["sha256"],
                times=times,
                test=test,
                work_V={k: v.tolist() for k, v in terms.items()},
                provenance=pr,
                executed_source=Path(__file__).read_text(),
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    print(terms, flush=True)


if __name__ == "__main__":
    main()
