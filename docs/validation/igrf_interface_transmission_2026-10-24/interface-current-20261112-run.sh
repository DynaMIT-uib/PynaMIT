#!/usr/bin/env bash
# Continue the completed interface assembly; inspect the identical state.
# Run from the repository root with PYTHON and PYTHONPATH configured.
set -eu

base=docs/validation/igrf_interface_transmission_2026-10-24
python=${PYTHON:-python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
before="$base/potential-full-band-m36-corrected-20261111.npz"
after="$base/interface-m20-corrected-20261111.npz"
test -s "${after%.npz}.parts/lower-work.npz"
test -s "${after%.npz}.parts/upper-work.npz"

"$python" -u "$base/interface_current_refinement.py" \
    --steady "$before" --preconditioner "$base/potential-full-band-m36-20261111.npz" \
    --longitude-degree 20 --lower-rule 128 64 256 8 --upper-rule 48 128 32 \
    --audit-rule 192 64 256 8 --workers 3 --iterations 2 --stage solve --output "$after"
"$python" -u "$base/potential_band_paths.py" \
    --before "$before" --after "$after" --enrichment interface-current \
    --perimeter-order 12 --source-order 32 --flux-order 48 --workers 3 \
    --output "$base/interface-m20-physical-paths-20261112.json"
"$python" -u "$base/steady_current_comparison.py" \
    --steady "$after" \
    --voltage "$base/balanced-voltage-k32-m36-q24-20261111.json" \
        "$base/balanced-voltage-k32-m48-q24-20261111.json" \
    --output "$base/interface-m20-current-reference-20261112.json"
"$python" -u "$base/dynamic_boundary_power.py" \
    --steady "$after" --rules 48:128:32 64:128:32 \
    --sheet-rule 256 64 256 8 --workers 3 \
    --output "$base/interface-m20-steady-power-20261112.json"
