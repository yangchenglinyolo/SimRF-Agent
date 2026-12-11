"""Verify registered B shunt component comparisons by reading the six native ADS datasets."""
import json
import re

import numpy as np

from hub.rag.corpus import NOTICE, digest, path_for
from .ads_board_replay import read_native
from .fixed_table_coverage_band import SWEEP_MHZ, assess_frequency, reference_paths


def replay(card):
    spec = card["details"]["ads_b_shunt_screen"]
    paths = spec["sources"]
    manifest = json.loads(path_for(spec["manifest"]).read_bytes())
    gate = json.loads(path_for(spec["gate"]).read_bytes())
    outcome = json.loads(path_for(spec["outcome"]).read_bytes())
    def source(ref):
        path = path_for(paths[ref["path"]])
        if digest(path) != ref["sha256"]:
            raise ValueError("The registered source fingerprint differs")
        return path

    if (any(v["notice"] != NOTICE for v in (manifest, gate, outcome)) or manifest["actual_ads_sweeps"] != 6
            or manifest["states_per_tier"] != 128 or manifest["frequencies_per_code"] != 51
            or set(manifest["variants"]) != {"vendor_1n2", "vendor_1n0", "ideal_1n0"}
            or gate["decision"]["state"] != "screen_in_ads" or gate["decision"]["hfss_budget"] != 0
            or gate["decision"]["selected_action"] != "compare_b_shunt_vendor_parts" or outcome["outcome"] != "consistent"
            or source(outcome["selection"]) != source(manifest["release"]) or source(manifest["release"]) != path_for(spec["gate"])):
        raise ValueError("Unexpected registered M4 action or screening outcome")
    for original, sha in gate["pins"].items():
        source({"path": original, "sha256": sha})
    source({"path":gate["declaration"], "sha256":gate["declaration_sha256"]})
    for field in ("reference_model", "board_s6p", "m3_screen", "candidate_driver"):
        source(manifest[field])
    with np.load(path_for(spec["control_bank"]), allow_pickle=False) as frozen:
        controls = {key: frozen[key] for key in ("a_v", "b_v", "frequency_ghz")}
    summaries = {}
    for name, variant in manifest["variants"].items():
        part = source(variant["part"]) if variant["part"] else None
        datasets = []
        for i, row in enumerate(variant["tiers"]):
            base_net = source(row["source_netlist"]).read_text(encoding="utf8")
            new_net = source(row["netlist"]).read_text(encoding="utf8")
            changes = re.compile(r'^(?:L|S2P):B[56]DMatch ')
            def preserved(text):
                return [line for line in text.splitlines() if not changes.match(line)
                        and line.strip() != '#uselib "ckt" , "S2P"']
            lines = [line for line in new_net.splitlines() if changes.match(line)]
            if (row["tier"] != i or row["block"] != "SweepState.SP1.SP" or preserved(base_net) != preserved(new_net)
                    or len(lines) != 2 or not all((part.name in line if part else 'L=1.0 nH' in line) for line in lines)
                    or "Simulation finished at" not in source(row["log"]).read_text(errors="replace")):
                raise ValueError("The comparison changed the frozen connections or commands")
            datasets.append(source(row["dataset"]))
        bank = source(variant["matrices"])
        validation = read_native(bank, datasets)
        with np.load(bank, allow_pickle=False) as data:
            for key, fixed in controls.items():
                np.testing.assert_array_equal(data[key], fixed)
            signal = data["matrices"][..., 1, 0]
        coverage = json.loads(source(variant["coverage"]).read_bytes())
        freq = list(SWEEP_MHZ)
        if [row["mhz"] for row in coverage["rows"]] != freq:
            raise ValueError("Unexpected circuit frequency grid")
        samples = {("C", t, c, f):signal[t,c,i] for t in range(2) for c in range(128) for i,f in enumerate(freq)}
        references = reference_paths(samples, freq, "verified_ads_native_matrix")
        for i, row in enumerate(coverage["rows"]):
            tiers, common = assess_frequency([dict(enumerate(signal[t,:,i])) for t in range(2)], references["C",freq[i]])
            actual = [t["measured_span_lower_bound_deg"] for t in tiers] + [common["span_deg"], *common["interval_deg"]]
            keys = ("low_span_deg","high_span_deg","common_span_deg","common_min_deg","common_max_deg")
            np.testing.assert_allclose(actual, [row[k] for k in keys], atol=1e-9, rtol=0)
        reported = outcome["variants"][name]
        if (not reported["consistent"] or not variant["consistent"]
                or variant["max_abs_diff_by_Sij"] != reported["max_abs_diff_by_Sij"]
                or max(reported["max_abs_diff_by_Sij"].values()) > outcome["all_Sij_tolerance"]
                or abs(reported["min_common_span_delta_deg_versus_M3"]) > outcome["common_min_deg_tolerance"]):
            raise ValueError("Native screen differs from the registered outcome")
        summary = {}
        for tier in ("low", "high", "common"):
            widths = [row[tier+"_span_deg"] for row in coverage["rows"]]
            index = int(np.argmin(widths))
            summary[tier] = dict(min_span_deg=widths[index], min_at_mhz=freq[index],
                                 count_at_or_above_380=sum(v>=380 for v in widths))
            for key,value in summary[tier].items():
                if value != coverage["summary"][tier][key]:
                    raise ValueError("Inconsistent recorded ADS coverage summary")
        summaries[name] = dict(notice=NOTICE, source_matrices=validation, coverage=summary,
                               registered_max_abs_sij_vs_screen=max(reported["max_abs_diff_by_Sij"].values()))
    result = dict(notice=NOTICE, m4_action=gate["decision"]["selected_action"], outcome=outcome["outcome"],
                  hfss_budget=0, physical_factor=manifest["factor"], circuit_predictions=summaries)
    return dict(case_id=card["id"], observed=result, evidence=card["details"]["files"])
