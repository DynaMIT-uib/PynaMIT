#!/usr/bin/env bash
# Run from the repository root, AFTER the complete band193--256 producer exits.
# This changes the finite current-energy cutoff, not the state or boundary model.
set -euC
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

d=docs/validation/igrf_interface_transmission_2026-10-24
base=$d/regional-closed-m28
old=$d/regional-current-gram-20261106
out=$d/regional-current-gram-20261107-l256
band=$d/regional-current-gram-20261107-p193-256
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

# Two retained tests, all rate families, independent shell quadrature.
# A failed check stops the solve; no fitted correction or energy floor.
run poloidal_band_check "$out-closed-gate.json" --band 193 256 --matrix "$band.npz" \
    --history "$old-r64-l192-history.npz" --projection "$projection" \
    --observer "$old-r64-l192-p384.json"
run poloidal_band_check "$out-gate.json" --band 193 256 --matrix "$band.npz" \
    --history "$old-r64-l192-history.npz" \
    --family-observer "$d/retained-current-families-20261107-l384.json"
run current_energy_assembly "$out-current.npz" --base "$base-current-field-l96-r40.npz" \
    --toroidal "$old-toroidal.npz" \
    --poloidal-bands "$old-p97-128.npz" "$old-p129-192-r64.npz" "$band.npz"
run source_completed_energy "$out-energy.npz" --fields "$base-magnetic-fields-l96.npz" \
    --lower-energy "$base-lower-relative-q16-n192-r96-t80.npz" \
    --upper-free-energy "$base-upper-shear-q48-n256-k160.npz" \
    --current-energy "$out-current.npz" --coupling "$coupling"
run dynamic_history "$history" --reference "$ref" --energy "$out-energy.npz"

# All following observations use THIS history. Neither branch can certify
# the other: physical ribbons, retained equations and total power differ.
(
    run nested_ribbon_balance "$out-halves.json" --history "$history" --time 5 20 \
        --longitudes 0.7 --split-apex-at 1.45625 --refined --relative-order 96
    run dynamic_patch_checks "$out-lower.json" --history "$history" \
        --longitudes 0.7 4.6 --rules 12:24 24:32 --flux-order 32 --workers 2
    # Reobserve the same electric loops from direct magnetic sources.
    # Keep both quadrature rules and each hemisphere/longitude separate.
    coarse=()
    fine=()
    for longitude in 0.7 4.6; do
        for leg in 0 1; do
            strip=$out-direct-patch-v$longitude-leg$leg
            field=$out-lower.parts/v$longitude-leg$leg-q24-s32.npz
            run dynamic_potential_flux "$strip-base-potential.json" \
                --patch-report "$out-lower.json" --field-file "$field" \
                --order 16 --longitudes 384 --tied-source-order 80 --flux-order 32
            run dynamic_current_flux "$strip-base-current.json" \
                --potential-report "$strip-base-potential.json" \
                --order 64 --longitudes 384 --along-order 48
            run dynamic_potential_flux "$strip-fine-potential.json" \
                --patch-report "$out-lower.json" --field-file "$field" \
                --order 24 --longitudes 768 --tied-source-order 112 \
                --flux-order 48 --perimeter-order 48
            run dynamic_current_flux "$strip-fine-current.json" \
                --potential-report "$strip-fine-potential.json" \
                --order 64 --longitudes 768 --along-order 80 --perimeter-order 48
            coarse+=("$strip-base-current.json")
            fine+=("$strip-fine-current.json")
        done
    done
    run lower_patch_comparison "$out-direct-patch-comparison.json" \
        --patch-report "$out-lower.json" --base "${coarse[@]}" --fine "${fine[@]}"
) &
patch_job=$!
(
    run circuit_matrix_work "$out-matrix.json" --history "$history" --projection "$projection"
    run circuit_sheet_work "$out-electric.json" --history "$history" --projection "$projection" --rule 96 44 224 8
    run circuit_toroidal_work "$out-toroidal.json" --history "$history" --projection "$projection" --poisson-rule 26 32 32 160 6
    run apex_line_work "$out-fields.npz" --history "$history" --refined
    run circuit_poloidal_tail "$out-p384.json" --history "$history" --projection "$projection" \
        --lower-fields "$out-fields.npz" --rule 384 80 240 816 --threads 1
    run retained_current_balance "$out-observed384.json" --matrix "$out-matrix.json" \
        --electric "$out-electric.json" --toroidal "$out-toroidal.json" --poloidal "$out-p384.json" \
        --previous "$old-r64-l192-observed384.json"
    run retained_current_energy "$out-families384.json" --history "$history" \
        --test-report "$out-observed384.json" --rule 384 80 240 816
    run poloidal_band_check "$out-gate-new-history.json" --band 193 256 --matrix "$band.npz" \
        --history "$history" --family-observer "$out-families384.json"
) &
ribbon_job=$!
(
    run dynamic_upper_checks "$out-upper.json" --history "$history" --orders 12 24
    run dynamic_volume_energy "$out-volume.npz" --history "$history" --order 80 \
        --green-order 112 --lower-current-pairing "$coupling"
    run dynamic_boundary_power "$out-power.json" --history "$history" --volume-report "$out-volume.json" \
        --rules 32:96:24 --sheet-rule 48 32 160 6 --workers 2
    run dynamic_boundary_power "$out-power-fine.json" --history "$history" --volume-report "$out-volume.json" \
        --rules 48:144:32 --sheet-rule 96 44 224 8 --workers 2
) &
energy_job=$!
# Wait for all independent chains even if one fails. Completion is not
# physical acceptance: interpret the signed residuals and rule changes.
status=0
wait "$ribbon_job" || status=1
wait "$patch_job" || status=1
wait "$energy_job" || status=1
exit "$status"
