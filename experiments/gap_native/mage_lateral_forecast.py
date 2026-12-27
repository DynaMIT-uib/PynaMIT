"""Test pressure feedback on the signed current sum.

Use the same shell samples and controls as mage_lateral_budget.
Only the longitude electric component moves the radial label L
of the ring equilibrium. Add a central pressure load to that
component and keep the original meridional shear calculation.
"""

import json
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve

from experiments.gap_native.mage_lateral import pressure_kernel, ring_profiles

ROOT = Path(__file__).resolve().parents[2] / "output/gap-mage-exchange-2026-12-26"


def shell_tubes(data):
    """Use step 1099 plasma on the same dipole paths."""
    L = data["L"]
    labels = np.unique(L)
    layout = np.argsort(L, kind="stable").reshape(len(labels), -1)
    np.testing.assert_allclose(np.diff(labels), labels[1] - labels[0])
    assert (data["phi"][layout] == data["phi"][layout[0]]).all()
    s = np.column_stack((np.zeros(len(L)), np.cumsum(data["ds_m"], axis=1)))
    profiles = ring_profiles(
        labels[1] - labels[0],
        s[layout],
        data["B_T"][layout],
        data["rho_kg_m3"][layout],
        data["pressure_Pa"][layout],
        data["xyz_m"][layout],
    )
    order = np.argsort(layout.ravel())
    return {name: value[order] for name, value in profiles.items()}


def predict(data, tubes, count, kind, bins):
    """Causal contribution to changes from earlier launches only."""
    Y = data["Y"][..., 1]
    launch = (data["e"][..., 1] + data["diff"][..., 1]) * np.sqrt(Y[:, [0, -1]]) / 2
    strength = tubes["stiffness"] / data["F"]
    modes = None
    if kind == "shear":
        strength = np.zeros_like(strength)
    elif kind == "sound":
        # First eight parallel modes and remaining comoving mass.
        mass = tubes["mass"] / data["F"][:, None]
        extra = tubes["edge_mass"] / data["F"] + mass[:, 8:].sum(axis=1)
        modes = tubes["omega2"][:, :8], mass[:, :8], extra
    elif kind != "static":
        raise ValueError("Choose shear, static or sound.")
    kernel = pressure_kernel(
        data["tau"], Y, strength, count=count, bins=bins, modes=modes, pair=True
    )
    kernel[0] = 0
    # Difference before filtering so the initial observed launch
    # is the reference. Use the entire available previous record.
    changes = np.diff(launch, axis=0)
    ret = fftconvolve(changes, kernel, axes=0)[: len(changes)].sum(axis=-1)
    return ret @ data["dW"][..., 1]


def main():
    """Use fixed 16 by 48 shell quadrature and both reach bands."""
    budget = np.load(ROOT / "budget.npy")
    result = {}
    saved = {}
    banks = []
    for band in (0, 1):
        with np.load(ROOT / "budget-inputs.npz") as f:
            data = {k: f[k][band] for k in f.files}
        tubes = shell_tubes(data)
        mass = tubes["mass"] / data["F"][:, None]
        banks.append(
            dict(
                **{k: data[k] for k in ("L", "phi", "rc", "tau", "Y", "F")},
                band=np.full(len(mass), band),
                spring=tubes["stiffness"] / data["F"],
                omega2=tubes["omega2"][:, :8],
                mass=mass[:, :8],
                extra=tubes["edge_mass"] / data["F"] + mass[:, 8:].sum(axis=1),
            )
        )
        print(band, np.min(tubes["stiffness"]), flush=True)
        actual = np.diff(budget[:, band, :, 2] - budget[:, band, :, 3], axis=0)
        for count in (8, 32):
            base = np.load(ROOT / f"budget-lines-{count}.npy")[:, band]
            shear = np.diff((base[1:-1, :, 2, 0] - base[1:-1, :, 3, 0]), axis=0)
            truth = actual[178:]
            row = {}
            for kind in ("shear", "static", "sound"):
                pred = shear + predict(data, tubes, count, kind, len(base))[1:-1]
                delta = pred[178:]
                if kind == "shear":
                    reference = delta
                err = delta - truth
                row[kind] = dict(
                    relative=float(np.linalg.norm(err) / np.linalg.norm(truth)),
                    changed=float(np.linalg.norm(delta - reference) / np.linalg.norm(truth)),
                    blocks=[
                        float(np.linalg.norm(e) / np.linalg.norm(y))
                        for e, y in zip(
                            np.array_split(err, 6), np.array_split(truth, 6), strict=True
                        )
                    ],
                )
                saved[f"band{band}_{count}_{kind}"] = pred
                print(band, count, kind, row[kind], flush=True)
            saved[f"band{band}_target"] = actual
            result[f"band{band}_{count}"] = row
    (ROOT / "forecast.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    np.savez_compressed(ROOT / "forecast.npz", **saved)
    np.savez_compressed(
        ROOT / "lateral.npz", **{k: np.concatenate([b[k] for b in banks]) for k in banks[0]}
    )


if __name__ == "__main__":
    main()
