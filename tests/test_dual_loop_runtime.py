"""Runtime safety, controlled intervention, invalidation and family regressions."""
import copy
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from tools.agent.dual_loop import DualLoop,score,intervention_proposals,physical_features
from tools.agent.device_registry import FAMILIES,capabilities
from tools.agent.run_design import evaluation_score
from tools.agent.system_runtime import system_order


def make_loop(tmp_path,**overrides):
    args=dict(with_hfss=False,max_ads_rounds=3,max_hfss_rounds=0,mode="auto",auto_approve=True,
              skip_vcc=False,acknowledge_dfm=False,seed=0,initial_params=None,policy_name="deterministic")
    args.update(overrides)
    return DualLoop(tmp_path/"run",**args)


def observation(loop,status="FAIL"):
    metrics={name:{"value":limit,"limit":limit,"passed":True} for name,limit in loop.task["limits"].items()}
    metrics["isolation_db"].update(value=8,passed=False)
    return {"status":status,"simulator":"ads","round":1,"design":copy.deepcopy(loop.design_spec),
            "raw_metrics":metrics,"nulls":{"isolation_null_GHz":4.0}}


def test_missing_hard_evidence_not_ranked(tmp_path):
    loop=make_loop(tmp_path)
    obs=observation(loop)
    assert score(obs,loop.task)[0]==1
    del obs["raw_metrics"]["return_loss_db"]
    assert score(obs,loop.task) is None
    assert score({"status":"INVALID"},loop.task) is None


def test_patch_single_parameter_regates_and_invalidates(tmp_path):
    loop=make_loop(tmp_path)
    obs=observation(loop)
    loop.history.append(obs)
    before=copy.deepcopy(loop.params)
    assert loop._apply_action(obs) is None
    assert len(loop.pending["allowed_changes"])==1
    assert loop.events[-1]["next_loop"]=="A"
    assert sum(before[k]!=loop.params[k] for k in before)==1
    assert loop.current_build=="UNKNOWN"
    assert any(e["event"]=="evidence_invalidated" for e in loop.events)
    assert any(e["event"]=="competing_hypotheses" for e in loop.events)
    assert len(intervention_proposals(obs,before,[]))>=2


def test_no_unverifiable_patch_at_budget_end(tmp_path):
    loop=make_loop(tmp_path)
    loop.used["ads"]=loop.max_ads
    before=copy.deepcopy(loop.params)
    assert loop._apply_action(observation(loop))
    assert loop.params==before
    assert loop.pending is None


def test_modeling_budget_blocks_solver_dispatch(tmp_path):
    loop=make_loop(tmp_path,max_modeling_attempts=1,initial_params={"w50_mm":1.68})
    assert loop.params["w50_mm"]==1.7
    with patch("tools.agent.loop.ads_env.run_ads") as solver:
        result=loop.submit("ads","test")
    assert result["workflow_status"]=="STOP_BUDGET"
    solver.assert_not_called()


def test_frozen_task_cannot_change(tmp_path):
    loop=make_loop(tmp_path)
    loop.task["limits"]["isolation_db"]=1
    with pytest.raises(ValueError,match="frozen task"):
        loop.submit("ads","test")


def test_no_verified_local_fields_from_sparameters():
    result=physical_features([{"freq_GHz":3.5,"s":[[0j]*3 for _ in range(3)]}])
    assert result["input_impedance_ohm"]=={"real":50.,"imag":0.}
    assert "field" not in result
    assert physical_features([])["status"]=="UNKNOWN"


def test_array_and_other_families_are_registered():
    assert {"antenna_element","subarray_2x2","array_4x4","via_transition","feed_1to4","feed_1to16","coupler","filter","phase_shifter","phased_array_system"}<=set(FAMILIES)
    assert all(v["source_exists"] for v in capabilities().values())
    assert "axial_ratio" in FAMILIES["array_4x4"]["metrics"]
    assert "optimize" not in FAMILIES["phase_shifter"]["modes"]


def test_system_cycle_and_path_injection_refused():
    good={"modules":[{"id":"ant","family":"subarray_2x2","depends_on":["feed"]},
                     {"id":"feed","family":"feed_1to4"}]}
    assert [n["id"] for n in system_order(good)]==["feed","ant"]
    bad=copy.deepcopy(good)
    bad["modules"][1]["depends_on"]=["ant"]
    with pytest.raises(ValueError,match="cyclic"):
        system_order(bad)
    good["modules"][0]["id"]="../other"
    with pytest.raises(ValueError,match="safe"):
        system_order(good)


def test_array_score_requires_valid_solve_and_all_checks():
    report={"solve_validity":"SOLVE_VERIFIED","evaluation":{"checks":{"ar":{"pass":False},"active_rl":{"pass":True}}}}
    assert evaluation_score(report)==1
    report["solve_validity"]="UNKNOWN"
    assert evaluation_score(report) is None


def test_native_bad_parameter_rejected_before_output(tmp_path):
    from tools.agent.native_worker import native_candidate
    with pytest.raises(ValueError,match="unknown"):
        native_candidate("array_4x4",{"execute_python":"bad"},tmp_path/"out",tmp_path/"work","preview")
    assert not (tmp_path/"out").exists()


def test_cli_defaults_to_dual_loop():
    from tools.agent.run_wilkinson_loop import _build_parser
    args=_build_parser().parse_args(["--auto-approve"])
    assert args.runtime=="dual_loop"


def test_hfss_performance_requires_bound_native_validation(tmp_path):
    loop=make_loop(tmp_path,with_hfss=True,max_hfss_rounds=1)
    obs=observation(loop,"PASS")
    obs["simulator"]="hfss"
    result={"status":"VALID","points":[],"artifacts":{"run_dir":str(tmp_path/"native")}}
    with patch("tools.agent.loop.Loop.submit",return_value={"state":"done","observation":obs,"result":result}):
        out=loop.submit("hfss","hfss_confirmation")
    assert out["observation"]["status"]=="INVALID"
    assert loop.current_solve=="UNKNOWN"
    assert "hfss" not in loop.best


def test_controlled_trial_records_response_without_promoting_root_cause(tmp_path):
    loop=make_loop(tmp_path)
    obs=observation(loop)
    loop.history.append(obs)
    loop._apply_action(obs)
    after=observation(loop,"PASS")
    after["raw_metrics"]["isolation_db"].update(value=20,passed=True)
    result={"status":"VALID","points":[],"artifacts":{}}
    with patch("tools.agent.loop.Loop.submit",return_value={"state":"done","observation":after,"result":result}):
        loop.submit("ads","ads_search")
    assert loop.interventions[0]["improved"] is True
    assert loop.interventions[0]["status"]=="TESTED"
    assert loop.pending is None
    assert loop._dual_state()["accepted_candidate"] is None
