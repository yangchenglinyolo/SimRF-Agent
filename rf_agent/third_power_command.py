"""Replay the single extra power level from the original six-port and the native ADS checks."""
import csv
import json
import numpy as np
from hub.rag.corpus import digest, path_for
from .middle_phase_endpoint import ordered_bias, stretch
from .middle_tail_repair import repair
from .intermediate_power_bias import validate_levels
from .dual_hybrid_interstage import same_observations


def replay(case):
    paths = case['details']['third_power_command']
    def load(key):
        return json.loads(path_for(paths[key]).read_bytes())
    outcome = load('result')
    selected = load('selection')
    if (digest(path_for(paths['signals'])) != outcome['signals_sha256']
            or digest(path_for(paths['selection'])) != outcome['choice_sha256']
            or digest(path_for(paths['codebook'])) != outcome['codebook_sha256']
            or selected['selection']['protocol_sha256'] != digest(path_for(paths['protocol']))):
        raise ValueError("Changed frozen power table or native response")
    with np.load(path_for(paths['original'])) as b, np.load(path_for(paths['grid'])) as g, np.load(path_for(paths['signals'])) as bank:
        six, ga, gb, volts, old = [b[key] for key in ('six','ga','gb','cv','baseline')]
        original = np.rint(b['hi_a']*100).astype(int)
        np.testing.assert_array_equal(g['cv'],volts)
        ag = g['a']
        np.testing.assert_allclose(ag[original-volts[0]],ga,atol=2e-14,rtol=0)
        ends = old[:,:,:,::2]
        control = ordered_bias(six,ga,gb,volts,ends)
        endplan = load('affine')['plan']
        if not same_observations(control,endplan['control']):
            raise ValueError("Best ordered B control changed")
        bg = gb[volts == control['cv']][0]
        affine = stretch(six,ag,bg,volts,original,ends)
        if not same_observations(affine,endplan['result']) or affine['eligible']:
            raise ValueError("The original global voltage stretch no longer reproduces")
        first = next(row for row in affine['rows'] if row['span'] >= 380 and 0 < row['min_step'] and row['max_step'] <= 7)
        tail = repair(six,ag,bg,volts,original,first['end_cv'],ends)
        if not same_observations(tail,selected['selection']['plan']):
            raise ValueError("Frozen correction of the last commands does not reproduce")
        with path_for(paths['codebook']).open(encoding='utf-8-sig',newline='') as fp:
            middle = [r for r in csv.DictReader(fp) if r['tier']=='middle']
        if ([int(r['code']) for r in middle]!=list(range(128))
                or [round(float(r['A_V'])*100) for r in middle]!=tail['selected']['a_cv']
                or {round(float(r['B_V'])*100) for r in middle}!={control['cv']}):
            raise ValueError("Exported command voltages differ")
        z, f = bank['signals'], bank['mhz']
        np.testing.assert_array_equal(f,np.arange(3400,3601))
        np.testing.assert_allclose(z[:,[0,2],:,::2],old,atol=2e-7,rtol=0)
        scores = {n:validate_levels(w,f) for n,w in [('baseline',z[:,[0,2]]),('candidate',z)]}
        if not same_observations(scores,outcome['results']):
            raise ValueError("Full fixed-lookup tracking or phase data differ")
    cmd, ref, rb = load('command'), load('control'), load('readback')
    if (cmd['code'] != ref['code'] or cmd['code']!=18 or cmd['a_v']!=ref['a_v'] or cmd['b_v']!=control['cv']/100
            or any(cmd[k]!=ref[k] for k in ('board','parent_sha256','lands'))
            or any(cmd['curves'][k]!=ref['curves'][k] for k in ('part','frequency_ghz','DtcRA','DtcCA'))
            or digest(path_for(paths['model']))!=rb['source_sha256'] or len(rb['roles'])!=8 or len(rb['ports'])!=2):
        raise ValueError("Prepared geometry, A branch, or matched port control changed")
    return dict(case_id=case['id'], observed=dict(notice=outcome['notice'], status='circuit_candidate',
                b_cv=control['cv'], anchor=tail['selected']['anchor'], changed=tail['selected']['changed'],
                old_voltage=original[-3:].tolist(), new_voltage=tail['selected']['a_cv'][-3:],
                scores=scores, primary_mhz=load('test')['spec']['primary_mhz']),
                evidence=[paths[k] for k in ('signals','result','selection','codebook','model','readback','test','portable')])
