"""Executable device families; capabilities are explicit, never inferred from names."""
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
FAMILIES={
    "wilkinson": {"adapter":"wilkinson", "source":"tools/hfss/build_wilkinson.py", "modes":["optimize"], "metrics":["return_loss","excess_loss","isolation","amplitude_phase"]},
    "antenna_element": {"adapter":"native", "source":"closure_20261027/antenna/a1_element.py", "modes":["preview","build","solve","optimize"], "parameters":{"patch_mm":[18,26],"para_mm":[18,32],"probe_off_mm":[4,10]}, "metrics":["return_loss","axial_ratio","gain","pattern"]},
    "subarray_2x2": {"adapter":"native", "source":"closure_20261027/antenna/a2_subarray.py", "modes":["preview","build","solve","optimize"], "parameters":{"patch_mm":[18,26],"para_mm":[18,32],"probe_off_mm":[4,10]}, "metrics":["active_reflection","mutual_coupling","axial_ratio","gain","pattern"]},
    "array_4x4": {"adapter":"native", "source":"closure_20261027/antenna/a4_array.py", "modes":["preview","build","solve","optimize"], "parameters":{"patch_mm":[18,26],"para_mm":[18,32],"probe_off_mm":[4,10]}, "metrics":["active_reflection","mutual_coupling","axial_ratio","gain","pattern"]},
    "via_transition": {"adapter":"native", "source":"closure_20261027/antenna/t1_transition.py", "modes":["preview","build","solve","optimize"], "parameters":{"w1_mm":[.2,2],"w2_mm":[.2,2],"w3_mm":[.1,1],"pad_r_mm":[.3,.7],"coupled_len_mm":[3,8]}, "metrics":["return_loss","insertion_loss","phase"]},
    "coupler": {"adapter":"native", "source":"closure_20261027/srf16/coupon90.py", "modes":["preview","build","solve","optimize"], "parameters":{"length_series_mm":[10,15],"length_shunt_mm":[10,16],"w50":[1,2.2],"w35":[2,3.5]}, "metrics":["matching","isolation","coupling","phase"]},
    "feed_1to4": {"adapter":"native", "source":"closure_20261027/srf16/srf4.py", "modes":["preview","build","solve","optimize"], "parameters":{"R_ring":[11,16],"w70":[.5,1.4],"w50":[1,2.2]}, "metrics":["matching","output_balance","phase","isolation"]},
    "feed_1to16": {"adapter":"native", "source":"closure_20261027/srf16/srf16.py", "modes":["preview","build","solve"], "parameters":{}, "metrics":["matching","output_balance","phase","isolation"]},
    "filter": {"adapter":"filter", "source":"tools/hfss/build_filter.py", "modes":["preview","solve"], "parameters":{}, "metrics":["return_loss","passband_loss","stopband_rejection"]},
    "microstrip": {"adapter":"pggs", "source":"tools/pggs_hfss_build.py", "modes":["preview","build"], "metrics":["impedance_initial_estimate"]},
    "phase_shifter": {"adapter":"phase_states", "source":"benchmarks/tasks/phase_shifter_3p5_7bit.json", "modes":["evaluate"], "metrics":["state_phase_error","state_loss","matching"], "reason":"frozen multistate Touchstone evaluation; native state sweep and repair not yet integrated"},
    "phased_array_system": {"adapter":"system", "source":"src/emdesignarena/planning/architecture_generator.py", "modes":["preview","build","solve"], "metrics":["scan_pattern","gain","sidelobes","cross_module_budgets"], "reason":"dependency-ordered module runs; assembly EM and scan acceptance remain UNKNOWN"}
}


def capabilities():
    return {name:{**spec,"source_exists":(ROOT/spec["source"]).is_file(),
                  "scope":"existing fixed-frequency template; not arbitrary frequency/topology synthesis"}
            for name,spec in FAMILIES.items()}
