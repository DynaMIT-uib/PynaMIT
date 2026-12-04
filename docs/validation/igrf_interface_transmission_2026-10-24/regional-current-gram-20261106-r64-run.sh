#!/usr/bin/env bash
# Run from the repository root in the validation Python environment.
# The trial, drive, 5 microvolt independent gate and observer stay fixed.
set -euC
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

d=docs/validation/igrf_interface_transmission_2026-10-24
base=$d/regional-closed-m28
old=$d/regional-current-gram-20261106
out=$old-r64-l192
band=$old-p129-192-r64
ref=$base-cap-m20-complete.npz
projection=$d/apex-width-20261106-comparison.json
coupling=$base-lower-current-relative-q16-n256-s40-r96-f48-20261104.npz
history=$out-history.npz
python_exe=${PYTHON:-python}

run() {
    local module=$1 result=$2
    shift 2
    echo "Starting $module -> $result"
    "$python_exe" -u "$d/$module.py" "$@" --output "$result" > "${result%.*}.log" 2>&1
}

if [[ ! -f $band.json ]]; then
    run poloidal_current_gram "$band.npz" --reference "$ref" --rule 129 192 64 136 448 --workers 3
fi
run poloidal_band_check "$out-gate.json" --band 129 192 --matrix "$band.npz" \
    --history "$base-dynamic-relative-current-l96.npz" --projection "$projection" \
    --observer "$d/retained-fac-20261106-p384.json"
run poloidal_band_check "$out-gate-history128.json" --band 129 192 --matrix "$band.npz" \
    --history "$old-history-l128.npz" --projection "$projection" \
    --observer "$old-p384-observer-l128.json"
run current_energy_assembly "$out-current.npz" --base "$base-current-field-l96-r40.npz" \
    --toroidal "$old-toroidal.npz" --poloidal-bands "$old-p97-128.npz" "$band.npz"
run source_completed_energy "$out-energy.npz" --fields "$base-magnetic-fields-l96.npz" \
    --lower-energy "$base-lower-relative-q16-n192-r96-t80.npz" \
    --upper-free-energy "$base-upper-shear-q48-n256-k160.npz" \
    --current-energy "$out-current.npz" --coupling "$coupling"
run dynamic_history "$history" --reference "$ref" --energy "$out-energy.npz"

# Measure the original physical ribbon, not just the retained test.
(
    run nested_ribbon_balance "$out-halves.json" --history "$history" --time 5 20 \
        --longitudes 0.7 --split-apex-at 1.45625 --refined
    run dynamic_patch_checks "$out-lower.json" --history "$history" \
        --longitudes 0.7 4.6 --rules 12:24 24:32 --flux-order 32 --workers 3
) &
patch_job=$!
(
    run circuit_matrix_work "$out-matrix.json" --history "$history" --projection "$projection"
    run circuit_sheet_work "$out-electric.json" --history "$history" --projection "$projection" --rule 96 44 224 8
    run circuit_toroidal_work "$out-toroidal.json" --history "$history" --projection "$projection" --poisson-rule 26 32 32 160 6
    run apex_line_work "$out-fields.npz" --history "$history" --refined
    run circuit_poloidal_tail "$out-p384.json" --history "$history" --projection "$projection" \
        --lower-fields "$out-fields.npz" --rule 384 80 240 816
    run retained_current_balance "$out-observed384.json" --matrix "$out-matrix.json" \
        --electric "$out-electric.json" --toroidal "$out-toroidal.json" --poloidal "$out-p384.json" \
        --previous "$old-observed384-l128.json"
) &
ribbon_job=$!
run dynamic_upper_checks "$out-upper.json" --history "$history" --orders 12 24
run dynamic_volume_energy "$out-volume.npz" --history "$history" --order 80 \
    --green-order 112 --lower-current-pairing "$coupling"
run dynamic_boundary_power "$out-power.json" --history "$history" --volume-report "$out-volume.json" \
    --rules 32:96:24 --sheet-rule 48 32 160 6 --workers 4
run dynamic_boundary_power "$out-power-fine.json" --history "$history" --volume-report "$out-volume.json" \
    --rules 48:144:32 --sheet-rule 96 44 224 8 --workers 4
wait "$ribbon_job"
wait "$patch_job"
