"""Collect the four matched IGRF trajectories and their physical checks.

Do not mix a history with its neighbour's energy or field observations.
Report both the fixed physical observation and the observation refined
together with each solve. Keep the total and induced fields separate.
"""

import argparse
import hashlib
import json
from pathlib import Path


def score(folder):
    """Collect trajectory references and physical measurements."""
    sources = {}

    def get(stem):
        path = folder / (stem + "-20261119.json")
        raw = path.read_bytes()
        sources[str(path)] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    cross = get("joint-two-by-two-toroidal-histories")
    gh = cross["geometry_sha256"]
    corners = []
    for row in cross["rows"]:
        rule = row["toroidal_rule"]
        if row["added"] != 15 or "factorized" in rule:
            continue
        name = row["history"]
        hm = get(name)
        sha = hm["sha256"]
        assert cross["trajectories"][name] == sha and hm["geometry_sha256"] == gh
        primary = name == "dynamic-free-harmonic-partner-P128"
        labels = [
            "physical-ribbons" if primary else "fixed-observer-15-ribbons",
            "surface",
            "current",
            "full-volume-energy",
        ]
        rr, sr, jr, er = [get(name + "-" + label) for label in labels]
        assert all(
            q["trajectory_sha256"] == sha and q["geometry_sha256"] == gh for q in (rr, sr, jr, er)
        )
        r = next(x for x in rr["rows"] if x["added"] == 15 and x["rule"] == 1)
        surface = next(x for x in sr["rows"] if x["meridional_patterns"] == 15)
        current = next(x for x in jr["rows"] if x["meridional_patterns"] == 15)
        energy = next(x for x in er["rows"] if x["added"] == 15)
        b = next(x for x in surface["boundary_Faraday"] if x["rule"] == "B192_P192")
        e = next(
            x
            for x in energy["measures"]
            if x["band"] == 192
            and x["rule"] == ("radial80" if primary else "trajectory-toroidal-rule")
        )
        alternative = [x for x in energy["measures"] if x["band"] == 192]
        corners.append(
            dict(
                rule=rule,
                history=name,
                trajectory_sha256=sha,
                induced_withheld_mV_then_mWb=row["heldout_rms_mV_then_mWb"],
                induced_retained_mV_then_mWb=row["retained_rms_mV_then_mWb"],
                signed_eight_switch_mV=row["signed_switch_mV"],
                fixed_measurement_total_mV_then_mWb=r["total_mV_then_mWb"],
                fixed_measurement_induced_mV_then_mWb=r["induced_mV_then_mWb"],
                steady_fixed_voltage_mV=r["prestep_electric_mV"],
                spherical_surface_Faraday_nT_per_s_then_nT=b["by_patch_group"],
                surface_currents=surface["current"],
                volume_Ampere=current["volume_Ampere"],
                independent_interface=current["footprint"]["independent_traced_pair"],
                outward_work_J=energy["outward_J"],
                net_field_energy_change_J=e["change_J"],
                net_energy_defect_J=e["residual_J"],
                toroidal_energy_measure=e.get("toroidal_measurement"),
                alternative_energy_J=[
                    dict(rule=x["rule"], net_defect=x["residual_J"]) for x in alternative
                ],
            )
        )
    assert len(corners) == 4
    budget = {}
    for axis, tag in [
        ("angle", "joint-angular-change-at-fixed-fine-radial-rule"),
        ("radius", "joint-radial-change-at-fixed-fine-angular-rule"),
    ]:
        b = get(tag)
        assert b["geometry_sha256"] == gh
        budget[axis] = next(x for x in b["rows"] if x["added"] == 15)
    c = get("closed-FAC-apex-integral-and-longitude-current-space")
    assert c["geometry_sha256"] == gh
    dirs = [
        "k48-m48-v288-q12",
        "k48-m80-v288-q12",
        "k64-m48-v288-q12",
        "k64-m80-v288-q12",
        "k64-m112-v320-q12",
        "k64-m80-v320-q12",
    ]
    angular = {key: get("actual-current-angular-separation-" + key)["rows"] for key in dirs}
    return dict(
        scope=__doc__,
        geometry_sha256=gh,
        case="2020 IGRF-14 degree 13; imposed upper-only 20 percent step",
        units="Rates at 0+, 0.5, 5, 20 s in mV; integrated flux plus voltage in mWb on 0..0.5, 0.5..5, 5..20 s",
        circuits=cross["circuits"],
        times_s=[0.0, 0.5, 5.0, 20.0],
        corners=corners,
        refinement_work=budget,
        angular_work_by_radius=angular,
        provenance=sources,
        full_model_accepted=False,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    result = score(a.case)
    with a.dest.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
