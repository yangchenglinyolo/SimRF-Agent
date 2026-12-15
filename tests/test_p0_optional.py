from scripts.p0_replay import summarize
from rf_agent import capabilities as c
import pytest


def test_optional_usage_is_not_scoring():
    rows = [dict(ablation_mode='a', eligible_for_scoring=ok, tools_called=tools)
            for ok, tools in [(True, []), (True, ['rf_m2_diagnose'] * 2), (False, ['rf_m2_diagnose'])]]
    result = summarize(rows)['a']
    assert result['eligible_rows'] == 2
    assert result['tools']['rf_m2_diagnose'] == {'rows': 1, 'calls': 2, 'share': .5}


@pytest.mark.parametrize('state', ['VALID_FAIL','VALID_PASS','INVALID','VALID_SPEC_UNKNOWN'])
def test_choices_are_passive(monkeypatch, state):
    monkeypatch.setattr(c.m1_m4_tools, 'm1_validity_gate', lambda **kw: {'gate_verdict': state})
    args = dict(archive_dir='runs/rf_agent', device_id=next(iter(c.m1_m4_tools.M4_NON_ARRAY_DEVICES)))
    base = c.invoke('rf_trial_digest', args, policy=c.ToolPolicy())
    extra = c.invoke('rf_trial_digest', dict(args, include_options=True), policy=c.ToolPolicy())
    choices = extra.pop('options')
    assert extra == base and choices['optional']
    assert ('rf_m2_diagnose' in choices['choices']) == (state == 'VALID_FAIL')
