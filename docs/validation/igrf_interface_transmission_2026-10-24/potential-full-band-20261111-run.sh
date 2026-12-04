#!/usr/bin/env bash
# Continue the completed full-band assembly, then observe ONE new state.
# Run once from the repository root with PYTHON and PYTHONPATH configured.
# This is a steady validation recipe, not a magnetic-energy/dynamic run.
set -eu

base=docs/validation/igrf_interface_transmission_2026-10-24
python=${PYTHON:-python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

extension="$base/potential-full-band-m36-20261111.npz"
audit="$base/potential-full-band-m36-audit-20261111.npz"
corrected="$base/potential-full-band-m36-corrected-20261111.npz"
test -s "$extension"
test -s "${extension%.npz}.json"

"$python" -u "$base/potential_band_audit.py" \
    --extension "$extension" --rule 192 64 256 8 --output "$audit"
"$python" -u "$base/steady_work_refinement.py" \
    --work-check "${audit%.npz}.json" --preconditioner "$extension" \
    --iterations 3 --output "$corrected"

"$python" -u "$base/potential_faraday_check.py" \
    --steady "$corrected" --orders 31 40 --radial-degree 5 \
    --rules 192:64:256:8 256:80:384:8 --work-gauss 16 12 \
    --output "$base/potential-full-band-moments-20261111.json"
"$python" -u "$base/steady_current_comparison.py" \
    --steady "$corrected" \
    --voltage "$base/balanced-voltage-k32-m36-q24-20261111.json" \
        "$base/balanced-voltage-k32-m48-q24-20261111.json" \
    --output "$base/potential-full-band-current-reference-20261111.json"
"$python" -u "$base/potential_band_paths.py" \
    --before "$base/joint-finest-work-continued-20261111.npz" --after "$corrected" \
    --perimeter-order 12 --source-order 32 --flux-order 48 --workers 4 \
    --output "$base/potential-full-band-physical-paths-20261111.json"
"$python" -u "$base/dynamic_boundary_power.py" \
    --steady "$corrected" --rules 48:128:32 64:128:32 \
    --sheet-rule 256 64 256 8 --workers 3 \
    --output "$base/potential-full-band-steady-power-20261111.json"
