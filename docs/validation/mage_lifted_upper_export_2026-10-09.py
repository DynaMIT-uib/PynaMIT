"""Export complete upper-space re-solves for the shared field observers.

Only permute and pad coordinates into a common nested state space.
Preserve all added harmonics and both fixed quadratic coordinates.
No state is refitted or projected into the smaller original parent.
"""

import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    """Check the original replay before measuring a finer trajectory."""
    root = Path("docs/validation")
    source = root / "mage_lifted_upper_harmonics_with_cusp_2026-10-09.npz"
    original = root / "mage_lifted_quadratic_system_2026-10-09.npz"
    output = root / "mage_lifted_upper_finer_histories_2026-10-09.npz"
    if output.exists():
        raise FileExistsError(output)
    with np.load(source) as saved, np.load(original) as parent:
        meta = json.loads(str(saved["metadata_json"]))
        assert meta["completed"] and meta["quadratic_phase_convention"] == "canonical-cosine-sine"
        assert meta["samples"] == json.loads(str(parent["metadata_json"]))["samples"]
        for name in ("energy_factor", "energy_forcing"):
            np.testing.assert_array_equal(saved["D192/" + name], parent["D192/" + name])
        # Wider BLAS products may differ at rounding level. Check the
        # same fixed peak-energy replay tolerance as the nested audit;
        # do not require exact cancellation of near-zero coefficients.
        factor = parent["D192/energy_factor"]
        replay = {}
        for name in ("state", "rate"):
            expected = np.concatenate(
                [parent["D192/" + part + name] for part in ("base_", "extra_")]
            )
            actual = np.concatenate([saved["D192/" + part + name] for part in ("base_", "extra_")])
            shape = actual.shape
            delta = np.linalg.norm(
                (factor.T @ (actual - expected).reshape(len(factor), -1)).reshape(shape), axis=0
            )
            scale = np.linalg.norm(
                (factor.T @ expected.reshape(len(factor), -1)).reshape(shape), axis=0
            ).max(axis=0)
            replay[name] = (delta / scale).max(axis=0).tolist()
            assert np.all(delta <= 1e-10 * scale)
        old_A, new_A = parent["D192/energy_generators"], saved["D192/energy_generators"]
        generator_error = float(
            np.linalg.norm((new_A - old_A).ravel()) / np.linalg.norm(old_A.ravel())
        )
        assert generator_error < 1e-14
        degrees = [row["upper_degree"] for row in meta["cases"]]
        assert degrees == [192, 256, 384]
        largest = "D384/"
        ns, ms = saved[largest + "extra_degree"], saved[largest + "extra_order"]
        harmonic = ns >= 0
        ns, ms = ns[harmonic], ms[harmonic]
        base_size = parent["D192/base_state"].shape[0]
        size = base_size + 2 + len(ns)
        arrays = {}
        levels = [[32, 128, 64, d] for d in degrees]
        for row in levels:
            prefix = f"D{row[-1]}/"
            n, m = saved[prefix + "extra_degree"], saved[prefix + "extra_order"]
            cusp = np.flatnonzero(n == -1)
            np.testing.assert_array_equal(m[cusp], [6, -6])
            ordinary = np.flatnonzero(n >= 0)
            indices = np.array(
                [np.flatnonzero((ns == n[i]) & (ms == m[i]))[0] for i in ordinary], dtype=int
            )
            for name in ("state", "rate"):
                base, extra = saved[prefix + "base_" + name], saved[prefix + "extra_" + name]
                values = np.zeros((size,) + base.shape[1:])
                values[:base_size] = base
                values[base_size : base_size + 2] = extra[cusp]
                values[base_size + 2 + indices] = extra[ordinary]
                np.testing.assert_array_equal(values[base_size + 2 + indices], extra[ordinary])
                arrays["_".join(map(str, row)) + "/" + name] = values
    report = dict(
        completed=True,
        full_model_accepted=False,
        scope=__doc__,
        samples=meta["samples"],
        states=["reference", "response"],
        levels=levels,
        refined_families=["upper"],
        upper_harmonic_degrees=ns.tolist(),
        upper_harmonic_orders=ms.tolist(),
        state_layout="original lower/current/upper, two quadratic cusps, added upper harmonics",
        original_parent_metric_and_forcing_bitwise_preserved=True,
        original_parent_replay_energy_fractions=replay,
        original_parent_generator_relative_error=generator_error,
        sources=[],
    )
    for path in (source, original, Path(__file__)):
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        report["sources"].append(dict(path=str(path), sha256=digest))
    np.savez_compressed(output, **arrays, metadata_json=json.dumps(report))
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print("Exported all coordinates; original candidate replay:", replay, flush=True)


if __name__ == "__main__":
    main()
