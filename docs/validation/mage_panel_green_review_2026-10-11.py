"""Compare native panel Green tables on common physical rate fields.

Use one phase's exact Fourier block, the nine original rate jumps,
four identical radii and the original table's fixed angular-RMS scales.
Compare quadrature and panel controls separately. A field-table check
does not validate the energy matrix, evolution or complete gap model.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis


def main():
    """Keep independent direct and panel integrations separate."""
    root = Path("docs/validation")
    output = root / "mage_panel_green_review_2026-10-11.json"
    if output.exists():
        raise FileExistsError(output)
    paths = [
        root / f"mage_panel_green_{label}_2026-10-11.npz"
        for label in ("P128_Q8", "P128_Q12", "P256_Q8")
    ]
    direct = root / "mage_separator_green_samples_2026-10-11.npz"
    forcing = root / "mage_separator_forcing_Q64_2026-10-11.npz"
    geometry = root / "mage_corrected_sector6_2026-10-07.npz"
    basis = SHBasis(512, 6)
    signed = np.r_[basis.cosine_order.ravel(), -basis.sine_order.ravel()]
    keep = np.flatnonzero(signed == -6)
    n = basis.n[keep]
    weights = np.stack((1 / (2 * n + 1), n * (n + 1) / (2 * n + 1)))
    with np.load(geometry) as saved:
        indices, U = saved["current_indices"], saved["Pu"].shape[1]
    with np.load(forcing) as saved:
        rates = saved["rates"][U : U + len(indices), 6]
    with np.load(direct) as saved:
        metadata = json.loads(str(saved["metadata_json"]))
        assert metadata["completed"]
        radii = np.array(metadata["radii_m"])
        original = saved["original"][:, :, keep]
        values = [saved[f"Q{q}/field"][:, :, keep] for q in (64, 96, 128)]

    def rms(value):
        return np.sqrt(np.einsum("cn,crnk->crk", weights, value**2))

    scale = rms(original).max(axis=1)[:, None]
    panel_values = []
    for path in paths:
        with np.load(path) as saved:
            table_meta = json.loads(str(saved["metadata_json"]))
            assert table_meta["completed"]
            rows = np.searchsorted(saved["radii"], radii)
            np.testing.assert_array_equal(saved["radii"][rows], radii)
            np.testing.assert_array_equal(saved["harmonic_indices"], keep)
            columns = np.searchsorted(indices, saved["current_indices"])
            np.testing.assert_array_equal(indices[columns], saved["current_indices"])
            panel_values.append(
                np.stack([saved[k][rows] @ rates[columns] for k in ("radial", "tangential")])
            )
    report = dict(
        completed=True,
        full_model_accepted=False,
        scope=__doc__,
        radii_m=radii.tolist(),
        samples=metadata["samples"],
        field_parts=metadata["field_parts"],
        retained_phase="cosine current; sine poloidal harmonics",
        fixed_angular_rms_scale_T_s=scale[:, 0].tolist(),
        original_table_against_direct128_fraction=(rms(original - values[-1]) / scale).tolist(),
        direct96_to128_fraction=(rms(values[-1] - values[-2]) / scale).tolist(),
        panel128_order8_to12_fraction=(rms(panel_values[1] - panel_values[0]) / scale).tolist(),
        panel128_to256_order8_fraction=(rms(panel_values[2] - panel_values[0]) / scale).tolist(),
        panel256_against_direct128_fraction=(rms(panel_values[2] - values[-1]) / scale).tolist(),
        sources=[],
    )
    for p in [*paths, direct, forcing, geometry, Path(__file__)]:
        report["sources"].append(
            dict(path=str(p.resolve()), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        )
    output.write_text(json.dumps(report, indent=2) + "\n")
    for key, value in report.items():
        if key.endswith("_fraction"):
            print(key, np.max(value, axis=(1, 2)))


if __name__ == "__main__":
    main()
