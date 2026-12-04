#!/usr/bin/env bash
# Continue the exact meridional candidate with balanced interface currents.
# Run from the repository root with PYTHON and PYTHONPATH configured.
set -euo pipefail

base=docs/validation/igrf_interface_transmission_2026-10-24
python=${PYTHON:-python}
trial="$base/cap-current-p24-m32-log32-20261113"
result="$base/cap-current-p24-m32-log32-solve-20261113"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

test -s "$trial.json"
test -s "$trial.npz"
"$python" -c 'import shutil; assert shutil.disk_usage(".").free > 12 * 1024**3, "Preparation requires 12 GiB free; preserve source and evidence."'

# Separate preparation jobs; each checkpoints completed blocks.
# Two upper workers and one lower worker, each with one BLAS thread.
"$python" -u "$base/balanced_boundary_work.py" \
    --preparation "$trial.json" --stage lower \
    --lower-rule 64 48 128 6 --upper-rule 96 128 32 --batch-size 96 \
    --output "$trial-lower.parts" >> "$trial-lower.log" 2>&1 &
lower_pid=$!
"$python" -u "$base/balanced_boundary_work.py" \
    --preparation "$trial.json" --stage upper \
    --parent-factor "$base/cap-meridional-k4-upper-20261113.parts" \
    --lower-rule 64 48 128 6 --upper-rule 96 128 32 --batch-size 96 \
    --workers 2 --output "$trial-upper.parts" >> "$trial-upper.log" 2>&1 &
upper_pid=$!
preparation_status=0
wait "$lower_pid" || preparation_status=$?
wait "$upper_pid" || preparation_status=$?
if [ "$preparation_status" -ne 0 ]; then exit "$preparation_status"; fi

# All old potentials and currents remain free; only new current modes
# were added, so crossed potential-only solves would be duplicates.
"$python" -u "$base/balanced_validation_run.py" \
    --preparation "$trial.json" --lower-work "$trial-lower.parts" \
    --upper-work "$trial-upper.parts" \
    --parent-preconditioner "$base/cap-meridional-k4-solve-20261113-joint-preconditioner.json" \
    --joint-only --iterations 20 --output-prefix "$result"

# Reconstruct and separate the two exact observed states, not an older
# trajectory. A small matrix residual does not waive physical checks.
"$python" -u "$base/upper_hodge_check.py" \
    --validation "$result-validation.json" --degrees 24 36 48 \
    --output "$trial-upper-samples.json"
"$python" -u "$base/upper_chart_hodge.py" \
    --validation "$result-validation.json" --samples "$trial-upper-samples.json" \
    --intervals 96 128 --longitude-degree 56 --quadrature-order 12 \
    --interpolation-order 12 --current-tests 48 40 --current-quadrature 10 \
    --output "$trial-mapping-attribution.json"
