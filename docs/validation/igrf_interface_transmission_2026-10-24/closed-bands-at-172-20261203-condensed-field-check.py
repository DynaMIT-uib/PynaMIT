"""Refine the shell work while holding both ring observers fixed.

Inputs: output, switch, nested solves, condensed currents, physical
coordinates, refined shells, then the two rings in solve order.
"""

import sys
from pathlib import Path

import numpy as np
from apex_current_split import band_field_response, band_spaces, unresolved_voltage_ball
from extend_longitude_potentials import write_packet
from green_switch_iteration import _signed_work
from ribbon_current_work import trial_flux_rows
from ribbon_source_observer import ring_field_rows
from scripts.tools.observe_coupled_fields import read_arrays
from shared_switch_work import integrated_shells

out, step, nested, mixtures, coordinates, shells, *rings = map(Path, sys.argv[1:])
pr = {}
k, km = read_arrays(step, pr)
a, am = read_arrays(nested, pr)
m, mm = read_arrays(mixtures, pr)
c, cm = read_arrays(coordinates, pr, keys=["change", "replaced"])
assert am["step_sha256"] == km["sha256"] and mm["parent_sha256"] == km["step_sha256"]
assert mm["response_sha256"] == km["response_sha256"] and cm["sha256"] in mm["provenance"].values()
np.testing.assert_array_equal(m["band_ends"], a["band_ends"])
np.testing.assert_array_equal(m["drives"], k["drives"])
t, (rule, radial, count) = integrated_shells(
    sorted(shells.glob("s*.npz")), km["preparation_sha256"], pr, response_hash=mm["sha256"]
)
assert radial == km["radial_sha256"] and rule[1:] == km["rule"][1:] and rule[0] > km["rule"][0]
S = m["coordinates"]
C = k["current_coordinates"]
P, T = k["poloidal_work"], k["toroidal_work"]
H = P + T
np.testing.assert_array_equal(
    H[-len(m["mutual_work"]) :, : len(m["mutual_work"].T)], m["mutual_work"]
)
# Each refined field is tested against every original FAC and sheet,
# not just the physical mixtures used to generate the fifteen fields.
rows = np.vstack((t["old_current_action"], t["fine_current_action"]))
T1 = _signed_work(C.T, rows)
base, refined, derivative, outside = band_field_response(
    H, k["upper_work"], len(m["band_ends"]), S, P @ S + T1
)
obs, longitude = [], []
for path in rings:
    r, rm = read_arrays(path, pr)
    np.testing.assert_array_equal(r["fixed_drive"], a["fixed_drive"])
    obs.append(trial_flux_rows(C, c, *ring_field_rows(km, r, rm)).sum(0)[1:])
    longitude.extend(r["apex_longitude_rad"][1:])
np.testing.assert_array_equal(longitude, a["apex_longitude_rad"])
R = np.vstack(obs)
# For each release, use every known refined test and only positivity
# for the unknown toroidal self work. The same observer is used on
# the native rates, the restricted rates and the enclosure.
U, bands = k["upper_work"], len(m["band_ends"])
full = band_spaces(len(H), U.shape[1], bands)
small = band_spaces(S.shape[1], U.shape[1], bands)
centres, sites, drives = [], [], []
for A, D in zip(full, small, strict=True):
    B = (P @ S + T1) @ D
    Y = S @ D
    rates = np.linalg.solve(B.T @ Y, -Y.T @ U)
    centre, site, drive = unresolved_voltage_ball(
        A.T @ P @ A, A.T @ B, A.T @ (B @ rates + U), R @ A
    )
    centres.append(R @ Y @ rates + centre)
    sites.append(site)
    drives.append(drive)
# Anchor on the separately measured physical voltages, and keep the
# signed difference from replaying the native condensed solve visible.
measured = a["field_V"].sum(1).swapaxes(0, 1)
data = dict(
    current_counts=a["current_counts"],
    fixed_drive=a["fixed_drive"],
    apex_longitude_rad=longitude,
    drives=k["drives"],
    native_V=measured,
    native_replay_V=R @ base - measured,
    condensed_change_V=R @ (refined - base),
    full_derivative_V=R @ derivative,
    residual_step_V=R @ outside,
    full_voltage_centre_V=centres,
    site_gram=sites,
    drive_gram=drives,
    native_work=S.T @ T @ S,
    refined_work=t["work"],
    volume_work=t["volume_work"],
    individual_work=S.T @ T1,
    refined_action=T1,
)
write_packet(
    out,
    data,
    dict(
        scope=__doc__,
        step_sha256=km["sha256"],
        shell_count=count,
        native_rule=km["rule"],
        refined_rule=rule,
        provenance=pr,
    ),
    source=__file__,
)
