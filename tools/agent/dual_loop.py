"""Executable Wilkinson dual loop, reusing the production ADS/HFSS adapters.

One-parameter interventions test scoped hypotheses; no field/root-cause truth is
invented from S parameters. Existing A--E baselines keep their original runtime.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path

from tools.agent import design, policy
from tools.agent.loop import Loop, _write_json


def score(observation, task):
    """Fixed hard-violation ordering. Lower is better; invalid is not ranked."""
    if observation.get("status") not in {"PASS", "FAIL"}:
        return None
    residuals = []
    for name, role in task["roles"].items():
        if role != "hard":
            continue
        item = (observation.get("raw_metrics") or {}).get(name)
        if not item or not isinstance(item.get("value"), (int,float)) or not math.isfinite(item["value"]):
            return None
        limit = float(task["limits"][name])
        value = float(item["value"])
        # Same direction as the frozen task's existing Wilkinson metrics.
        residual = value-limit if name in {"excess_il_db", "split_ratio_error_db"} else limit-value
        residuals.append(max(0., residual) / max(abs(limit), 1e-12))
    return (sum(r > 1e-10 for r in residuals), sum(residuals), max(residuals, default=0.))


def physical_features(points, center_ghz=3.5, reference_ohm=50.):
    """Input impedance is valid for the declared matched other ports and real Z0."""
    if not points:
        return {"status":"UNKNOWN", "reason":"no valid complex S data"}
    p=min(points,key=lambda row:abs(row["freq_GHz"]-center_ghz))
    gamma=p["s"][0][0]
    z=reference_ohm*(1+gamma)/(1-gamma) if abs(1-gamma)>1e-12 else None
    return {"status":"AVAILABLE", "frequency_GHz":p["freq_GHz"],
            "smith_gamma":{"real":gamma.real,"imag":gamma.imag},
            "input_impedance_ohm":None if z is None else {"real":z.real,"imag":z.imag},
            "input_power_fraction": {"reflected":abs(gamma)**2,
                 "transmitted_to_matched_outputs":sum(abs(p["s"][i][0])**2 for i in (1,2))},
            "assumptions":["real 50 ohm port reference", "other ports matched", "no local field evidence inferred"]}


def intervention_proposals(observation, params, history):
    """Competing hypotheses remain PROPOSED until tested; no claimed diagnosis."""
    if observation.get("status") != "FAIL":
        return []
    action=policy.propose(observation,history,params=params)
    proposal=[]
    explanations={
        "arm_end_x_mm":("ELECTRICAL_LENGTH", "isolation-null frequency and hard-violation score respond to branch length"),
        "w50_mm":("FEED_IMPEDANCE", "input impedance and return loss respond to feed width"),
        "w70_mm":("BRANCH_IMPEDANCE", "matching and split response change with branch impedance"),
        "resistor_ohm":("ISOLATION_LOADING", "output-pair isolation responds to resistor loading"),
    }
    for key,value in (action.get("patch") or {}).items():
        if abs(value-params[key])>1e-8:
            hypothesis,prediction=explanations[key]
            proposal.append({"hypothesis_id":hypothesis,"parameter":key,"value":value,
                             "prediction":prediction,"rationale":action.get("reason"),"status":"PROPOSED"})
    # A competing explanation is tested with a separate, single-parameter probe.
    if not any(p["parameter"]=="w50_mm" for p in proposal):
        w=params["w50_mm"]
        direction=1 if policy.microstrip_z0(w)>50 else -1
        value=round(w+direction*.1,1)
        lo,hi=design.EDITABLE_BOUNDS["w50_mm"]
        if lo<=value<=hi:
            proposal.append({"hypothesis_id":"FEED_IMPEDANCE","parameter":"w50_mm","value":value,
                    "prediction":explanations["w50_mm"][1],"rationale":"competing feed mismatch probe","status":"PROPOSED"})
    if not any(p["parameter"]=="arm_end_x_mm" for p in proposal):
        value=round(params["arm_end_x_mm"]+.3,4)
        if value<=design.EDITABLE_BOUNDS["arm_end_x_mm"][1]:
            proposal.append({"hypothesis_id":"ELECTRICAL_LENGTH","parameter":"arm_end_x_mm","value":value,
                    "prediction":explanations["arm_end_x_mm"][1],"rationale":"competing electrical-length probe","status":"PROPOSED"})
    return proposal


class DualLoop(Loop):
    """Shared candidates, budgets, modeling gates and real solver observations."""
    def __init__(self, output_dir, *, max_modeling_attempts=20, max_wall_s=14400, **kwargs):
        if kwargs.get("policy_name", "deterministic") != "deterministic":
            raise ValueError("dual-loop v1 requires deterministic interventions; use legacy for LLM policies")
        kwargs.setdefault("policy_name", "deterministic")
        if isinstance(max_modeling_attempts,bool) or not isinstance(max_modeling_attempts,int) or max_modeling_attempts<1:
            raise ValueError("positive integer modeling budget required")
        if isinstance(max_wall_s,bool) or not isinstance(max_wall_s,(int,float)) or not math.isfinite(max_wall_s) or max_wall_s<=0:
            raise ValueError("finite positive wall-time budget required")
        repairs=[]
        initial=kwargs.get("initial_params")
        if initial:
            initial=copy.deepcopy(initial)
            if not isinstance(initial,dict) or set(initial)-set(design.DEFAULT_PARAMS):
                raise ValueError("initial parameters must be a known-parameter mapping")
            # The sole automatic input repair is the user's existing width grid.
            # No clipping of arbitrary invalid dimensions or fabrication approval.
            for key in ("w50_mm","w70_mm"):
                value=initial.get(key)
                if isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value):
                    rounded=round(value,1)
                    if abs(value-rounded)>1e-8:
                        repairs.append({"failed_rule":"WIDTH_GRID", "parameter":key,"before":value,"after":rounded})
                        initial[key]=rounded
            kwargs["initial_params"]=initial
        self.modeling_used=len(repairs)
        self.max_modeling=max_modeling_attempts
        self.max_wall_s=max_wall_s
        self.candidates=[]
        self.best={}
        self.pending=None
        self.tried=set()
        self.interventions=[]
        self.current_build="UNKNOWN"
        self.current_solve="UNKNOWN"
        self.current_performance="UNKNOWN"
        super().__init__(output_dir,**kwargs)
        self.contract_hash=hashlib.sha256(json.dumps(self.task,sort_keys=True).encode()).hexdigest()
        _write_json(self.out/"dual_loop_contract.json", {"schema":"dual_loop.runtime.v1",
            "task":self.task,"task_sha256":self.contract_hash,"max_modeling_attempts":self.max_modeling,
            "max_wall_s":self.max_wall_s,"scope":"Wilkinson canonical template",
            "repair_rules":["WIDTH_GRID"],"independent_acceptance":"NOT_IMPLEMENTED"})
        for repair in repairs:
            self.event("modeling_repair",loop="A",repair=repair)

    def _expired(self):
        import time
        return time.monotonic()-self.started>=self.max_wall_s

    def _update_params(self, new_params, **kwargs):
        previous=self.design_spec["design_hash"]
        changed=super()._update_params(new_params,**kwargs)
        if changed:
            self.current_build=self.current_solve=self.current_performance="UNKNOWN"
            self.event("evidence_invalidated",loop="A",parent_hash=previous,
                       candidate_hash=self.design_spec["design_hash"],reason="candidate dependencies changed")
        return changed

    def _dfm(self):
        if self.modeling_used>=self.max_modeling or self._expired():
            raise RuntimeError("dual-loop modeling/wall budget exhausted")
        self.modeling_used+=1
        self.event("modeling_started",loop="A",candidate_hash=self.design_spec["design_hash"],
                   modeling_attempt=self.modeling_used)
        return super()._dfm()

    def submit(self, simulator, stage):
        if hashlib.sha256(json.dumps(self.task,sort_keys=True).encode()).hexdigest()!=self.contract_hash:
            raise ValueError("frozen task mutated during dual-loop execution")
        if self.modeling_used>=self.max_modeling or self._expired():
            return {"state":"blocked","workflow_status":"STOP_BUDGET","blocked_gate":"DUAL_LOOP_BUDGET",
                    "reason":"建模次数或总时间预算已用尽"}
        self.current_build=self.current_solve=self.current_performance="UNKNOWN"
        outcome=super().submit(simulator,stage)
        if outcome["state"]!="done":
            self.event("modeling_blocked",loop="A",outcome=outcome)
            return outcome
        obs,result=outcome["observation"],outcome["result"]
        valid=obs.get("status") in {"PASS","FAIL"} and result.get("status")=="VALID"
        if simulator=="hfss":
            native_path=Path(result.get("artifacts",{}).get("run_dir",""))/"build_validation.json"
            native=json.loads(native_path.read_text(encoding="utf-8")) if native_path.is_file() else {}
            self.current_build="BUILD_VERIFIED" if native.get("native_validation") is True and native.get("design_hash")==self.design_spec["design_hash"] else "UNKNOWN"
            if valid and self.current_build!="BUILD_VERIFIED":
                obs.update(status="INVALID",reason="双闭环缺少绑定当前设计的 HFSS 原生建模验证证据")
                valid=False
        else:
            self.current_build="NETLIST_VERIFIED" if valid else "UNKNOWN"
        self.current_solve="SOLVE_VERIFIED" if valid else "UNKNOWN"
        self.current_performance=obs["status"] if valid else "UNKNOWN"
        rank=score(obs,self.task) if valid else None
        features=physical_features(result["points"]) if valid else {"status":"UNKNOWN"}
        row={"candidate_hash":self.design_spec["design_hash"],"revision":self.revision,
             "simulator":simulator,"stage":stage,"build_status":self.current_build,
             "solve_validity":self.current_solve,"performance_status":self.current_performance,
             "acceptance_status":"UNKNOWN","score":rank,"parameters":copy.deepcopy(self.params),
             "features":features,"observation":str(self.out/f"{self.counter:03d}_{simulator}_observation.json")}
        self.candidates.append(row)
        if rank is not None and (simulator not in self.best or tuple(rank)<tuple(self.best[simulator]["score"])):
            self.best[simulator]=copy.deepcopy(row)
        self.event("physical_evaluation" if valid else "solve_evidence_invalid",loop="B",candidate=row)
        if self.pending and self.pending["simulator"]==simulator:
            trial=self.pending
            trial.update(result_candidate_hash=row["candidate_hash"],after_score=rank,
                         after_features=features,status="TESTED" if valid else "INCONCLUSIVE",
                         improved=rank is not None and tuple(rank)<tuple(trial["before_score"]))
            self.interventions.append(copy.deepcopy(trial))
            self.pending=None
            self.event("intervention_response",loop="B",intervention=trial)
        _write_json(self.out/"dual_loop_state.json",self._dual_state())
        # Persist any strict evidence downgrade into the observation used by callers.
        _write_json(self.out/f"{self.counter:03d}_{simulator}_observation.json",obs)
        return outcome

    def _dual_state(self):
        return {"schema":"dual_loop.runtime.v1","candidate_hash":self.design_spec["design_hash"],
                "build_status":self.current_build,"solve_validity":self.current_solve,
                "performance_status":self.current_performance,"acceptance_status":"UNKNOWN",
                "modeling_attempts":self.modeling_used,"max_modeling_attempts":self.max_modeling,
                "solver_budget":self.used,"best_valid_candidates":self.best,
                "accepted_candidate":None,"candidates":self.candidates,"interventions":self.interventions}

    def _apply_action(self, observation):
        simulator=observation["simulator"]
        if observation.get("status")!="FAIL" or score(observation,self.task) is None:
            return "无可信失败证据，不能生成物理修复"
        if self.used[simulator]>= (self.max_ads if simulator=="ads" else self.max_hfss) or self._expired():
            return "没有剩余求解预算验证补丁"
        # Restore the best tested candidate before proposing another probe.
        best=self.best.get(simulator)
        if best and best["parameters"]!=self.params:
            self._update_params(best["parameters"],source="dual_loop_rollback",reason="restore best valid tested candidate")
            candidates=[o for o in self.history if (o.get("design") or {}).get("design_hash")==best["candidate_hash"] and o.get("simulator")==simulator]
            if not candidates:
                return "最佳候选缺少同版本反馈，停止修复"
            observation=candidates[-1]
            self.event("rollback",loop="B",candidate_hash=best["candidate_hash"])
        hypotheses=intervention_proposals(observation,self.params,self.history)
        self.event("competing_hypotheses",loop="B",hypotheses=hypotheses,
                   note="proposals are hypotheses, not verified root causes")
        for hypothesis in hypotheses:
            key,value=hypothesis["parameter"],hypothesis["value"]
            patch={key:value}
            new_params=design.apply_patch(self.params,patch)
            identity=json.dumps(new_params,sort_keys=True)
            trial_key=(simulator,identity)
            if trial_key in self.tried or any(c["simulator"]==simulator and c["parameters"]==new_params for c in self.candidates):
                continue
            before=copy.deepcopy(self.params)
            before_hash=self.design_spec["design_hash"]
            self.tried.add(trial_key)
            evidence_path=str(self.out/f"{observation['round']:03d}_{simulator}_observation.json")
            self.pending={"id":f"intervention_{len(self.interventions)+1:03d}","simulator":simulator,
                "parent_candidate_id":before_hash,"hypothesis_ids":[hypothesis["hypothesis_id"]],
                "evidence_ids":[evidence_path],"target_region":"Wilkinson feed" if key=="w50_mm" else "Wilkinson branches",
                "allowed_changes":patch,"bounds":{key:design.EDITABLE_BOUNDS[key]},
                "expected_response":hypothesis["prediction"],"discriminating_observation":"compare matched-port impedance, null location and frozen hard metrics",
                "cost_limit":{"solver_calls":1},"rollback_candidate_id":before_hash,
                "before_score":score(observation,self.task),"before_features":next((c["features"] for c in reversed(self.candidates) if c["candidate_hash"]==(observation.get("design") or {}).get("design_hash") and c["simulator"]==simulator),{}),
                "status":"PROPOSED"}
            self._update_params(new_params,source="dual_loop_intervention",reason=hypothesis["rationale"])
            self.parameter_changes.append({"round":self.counter,"source":"dual_loop_intervention",
                "strategy":hypothesis["hypothesis_id"],"changes":design.changed_parameters(before,new_params)})
            self.event("bounded_patch",loop="B",intervention=self.pending,next_loop="A")
            return None
        return "无新的合法单参数干预；保留最佳可信候选"

    def finish(self, reason, **kwargs):
        verdict=super().finish(reason,**kwargs)
        dual=self._dual_state()
        dual["search_status"]=verdict["status"]
        if verdict.get("success"):
            frozen={"candidate_hash":self.design_spec["design_hash"],"task_sha256":self.contract_hash,
                    "parameters":self.params,"evidence":self.run_designs,
                    "acceptance_status":"UNKNOWN","reason":"independent acceptance not yet executed"}
            _write_json(self.out/"frozen_candidate.json",frozen)
            dual["frozen_candidate"]=str(self.out/"frozen_candidate.json")
        if self.pending:
            dual["uncompleted_intervention"]=self.pending
        verdict["dual_loop"]=dual
        verdict["independent_acceptance_status"]="UNKNOWN"
        _write_json(self.out/"dual_loop_state.json",dual)
        _write_json(self.out/"verdict.json",verdict)
        return verdict


def run_dual_loop(output_dir, *, with_hfss=False, **kwargs):
    return DualLoop(output_dir,with_hfss=with_hfss,**kwargs).run()
