"""Use a verified direct repeat only for its original HFSS project, export and frequency."""
from contextlib import closing
import json
import numpy as np
from hub.rag import rag
from hub.rag.corpus import path_for
from tools.hfss.hfss_evidence import read_snp
from .case_library import get
from .dual_hybrid_order_crossing import assess as verify_crossing
from .dual_hybrid_point_audit import direct_matrix
from .dual_hybrid_branch_power import power_balance


def reconcile(signals, evidence, mhz):
    parents = {}
    for e in evidence:
        parents.setdefault((e["project"],e["export"]), []).append(e)
    sql = """SELECT c.id, p.id, json_extract(p.payload,'$.details.native_runs')
             FROM cards c JOIN cards p ON p.id=json_extract(c.payload,'$.details.reference_case')
             WHERE c.status='published' AND c.layer='L3' AND p.status='published'
               AND json_extract(c.payload,'$.details.order_cross') IS NOT NULL ORDER BY c.id"""
    with closing(rag.connect()) as db:
        candidates = db.execute(sql).fetchall()
    reports, used = [], set()
    for case_id, parent_id, native_json in candidates:
        parent_rows = json.loads(native_json)
        matches = {r["arm"]:parents[(r["parent_project"], r["parent_export"])] for r in parent_rows
                   if (r["parent_project"], r["parent_export"]) in parents}
        if not matches:
            continue
        card, parent = (get(cid)["case"] for cid in (case_id,parent_id))
        checked = verify_crossing(card,parent)
        runs = card["details"]["native_runs"]
        original = {r["arm"]:r for r in parent["details"]["native_runs"]}
        direct_grid = checked["observed"]["frequency_mhz"]
        common = sorted(set(direct_grid) & set(mhz))
        if not common:
            continue
        reference, repeat, sources = {}, {}, []
        for r in runs:
            if r["arm"] not in matches:
                continue
            for e in matches[r["arm"]]:
                p = original[r["arm"]]
                if (e["project"],e["export"],e["level"]) != (p["parent_project"],p["parent_export"],r["level"]):
                    raise ValueError("Independent run does not descend from this frozen command")
                state = (e["variant"],e["level"],e["code"])
                keys = {(*state,f) for f in common}
                if used & keys:
                    raise ValueError("Multiple direct confirmations require an explicit consistency check")
                used.update(keys)
                freq, _, _ = read_snp(path_for(e["export"]),2)
                full = np.rint(np.array(freq)*1000).astype(int).tolist()
                a = direct_matrix(path_for(e["export"]),full)[[full.index(f) for f in common]]
                b = direct_matrix(path_for(r["export"]),direct_grid)[[direct_grid.index(f) for f in common]]
                idx = [mhz.index(f) for f in common]
                trace = signals[state[:2]][state[2]]
                np.testing.assert_allclose(trace[idx],a[:,1,0],atol=1e-12,rtol=0)
                trace[idx] = b[:,1,0]
                reference[state], repeat[state] = a, b
                sources.append(dict(variant=state[0],level=state[1],code=state[2],parent_project=e["project"],
                                    parent_export=e["export"],project=r["project"],export=r["export"],profile=r["profile"]))
        if not sources:
            continue
        pairs = []
        for variant,level,code in reference:
            low,high = (variant,"middle",code),(variant,"high",code)
            if level != "middle" or high not in reference:
                continue
            comparisons = []
            for method in (reference,repeat):
                a,b = method[low],method[high]
                phases = b[:,1,0]*a[:,1,0].conj()
                budgets = power_balance(a,b)
                for i,r in enumerate(budgets):
                    r["switch_deg"] = float(np.angle(phases[i],deg=True)) if min(abs(a[i,1,0]),abs(b[i,1,0]))>=1e-10 else None
                comparisons.append(budgets)
            wide, direct = comparisons
            pairs.append(dict(variant=variant,code=code,original=wide,direct=direct,
                         opposite_order_mhz=[f for f,x,y in zip(common,wide,direct,strict=True) if x["margin"]*y["margin"]<0]))
        reports.append(dict(case_id=case_id, parent_case=parent_id, direct_mhz=common, sources=sources, pairs=pairs,
                    crossings_mhz=checked["observed"]["crossings"],
                    scope="Direct samples on the separately adapted meshes replace only parent-matched command entries at those frequencies; other samples retain their original sweep."))
    return reports
