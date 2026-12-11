"""Paired fixed-code power balance at the six-port planes of the retimed tandem board."""
import csv
import json

import numpy as np

from hub.rag.corpus import NOTICE, digest, path_for
from tools.hfss.hfss_evidence import read_snp
from .ads_board_replay import read_native
from .dual_hybrid_states import loaded
from .tandem_power_ledger import incident_ledger

PARENT = 'dual35-method-printed-bias-budget'
METHOD = 'dual35-method-retimed-paired-power'
CHANNELS = ('reflection', 'output', 'a_load', 'b_load', 'board_residual')
EXTRA = ('a0_load', 'a1_load', 'b0_load', 'b1_load', 'b_fixed_resistors')
FIELDS = CHANNELS + EXTRA


def calculate(parent, bank_name):
    if parent['id'] != PARENT:
        raise ValueError("Expected the constant-B retimed board case")
    plan = parent['details']['tandem_power_ledger']
    row, = [r for r in parent['details']['coupled_comparison'] if r['name'] == 'bias_retimed']
    f, s, ports = read_snp(path_for(plan['network']), 6)
    if list(ports.values()) != ['P1', 'P2', 'P3', 'P4', 'P5', 'P6']:
        raise ValueError("Unknown board port order")
    meta = json.loads(path_for(row['metadata']).read_bytes())
    if meta['source_sha256'] != digest(path_for(plan['network'])):
        raise ValueError("Recorded ADS board fingerprint differs")
    datasets = []
    for native in row['power_states']:
        net = path_for(native['netlist'])
        ds = path_for(native['dataset'])
        if digest(net) != native['netlist_sha256'] or digest(ds) != native['dataset_sha256']:
            raise ValueError("Different native ADS sweep")
        if 'S6P:PrintedBoard  AEXT BEXT ALoad0 ALoad1 BLoad0 BLoad1 0 File=' not in net.read_text('utf-8'):
            raise ValueError("Board reference planes differ")
        datasets.append(ds)
    bank_path = path_for(bank_name)
    raw = read_native(bank_path, datasets)
    with np.load(path_for(plan['terminations']), allow_pickle=False) as stored:
        np.testing.assert_allclose(f, stored['f'], atol=1e-9, rtol=0)
        gamma, share = stored['g'], stored['series_resistor_share']
    if gamma.shape != (2,128,51,4) or share.shape != (2,128,51) or not np.all((share>=0)&(share<=1)):
        raise ValueError("Invalid termination bank")
    np.testing.assert_array_equal(gamma[...,0], gamma[...,1])
    np.testing.assert_array_equal(gamma[...,2], gamma[...,3])
    with np.load(bank_path, allow_pickle=False) as bank:
        native_s = bank['matrices']
        np.testing.assert_allclose(f, bank['frequency_ghz'], atol=1e-9, rtol=0)
    f = np.rint(np.asarray(f)*1000).astype(int)
    r = incident_ledger(s, gamma)
    external = loaded(np.asarray(s), gamma[...,0], gamma[...,2])
    errors = np.max(abs(native_s-external),axis=(0,1,2))
    if np.max(errors)>2e-7:
        raise ValueError("Six-port power calculation disagrees with native ADS scattering")
    np.testing.assert_allclose(r['transmission'], external[...,1,0], atol=1e-12, rtol=0)
    np.testing.assert_allclose(r['reflection'], abs(external[...,0,0])**2, atol=1e-12, rtol=0)
    load = r['load']
    channels = dict(reflection=r['reflection'], output=r['output'], a_load=load[...,:2].sum(-1),
                    b_load=load[...,2:].sum(-1), board_residual=r['printed'])
    balance = abs(sum(channels.values()) - 1.0)
    np.testing.assert_allclose(balance, 0, atol=1e-9, rtol=0)
    channels.update(dict(zip(EXTRA, [load[...,i] for i in range(4)] + [channels['b_load']*share])))
    audit = dict(native_readback=raw, max_abs_complex_error_vs_native_ads={
        f'S{i+1}{j+1}':float(errors[i,j]) for i in range(2) for j in range(2)},
        max_power_balance_error_w=float(balance.max()), reference_ohm=50, incident_w=1.0)
    return f, channels, np.asarray(row['a_v']), np.asarray(row['b_v']), audit


def at_point(data, code, mhz):
    f, powers, a, b, _ = data
    indices, = np.where(f==mhz)
    if len(indices)!=1 or not 0<=code<128:
        raise ValueError("Choose a frozen command 0..127 and a registered frequency (3400..3600 MHz in 4 MHz steps)")
    k = int(indices[0])
    pair = [{name:float(powers[name][tier,code,k]) for name in FIELDS} for tier in range(2)]
    return dict(code=code, frequency_mhz=mhz, low_a_v=float(a[0,code]), low_b_v=float(b[0]),
                high_a_v=float(a[1,code]), high_b_v=float(b[1]), low_w=pair[0],high_w=pair[1],
                high_minus_low_w={name:pair[1][name]-pair[0][name] for name in FIELDS})


def rows(data):
    f, _, _, _, _ = data
    for code in range(128):
        for mhz in f:
            p = at_point(data,code,int(mhz))
            flat = {k:p[k] for k in ('code','frequency_mhz','low_a_v','low_b_v','high_a_v','high_b_v')}
            for prefix in ('low_w','high_w','high_minus_low_w'):
                flat.update({prefix+'_'+k:v for k,v in p[prefix].items()})
            yield flat


def replay(card, parent, code=None, mhz=None):
    spec = card['details']['paired_tandem_power']
    if (code is None) != (mhz is None):
        raise ValueError("Supply both power_code and power_mhz to select a paired point")
    data = calculate(parent, spec['native_bank'])
    f, p, _, _, audit = data
    if spec['parent_case'] != parent['id']:
        raise ValueError("Wrong historical case")
    # The public ledger is paired by row, avoiding two independent worst-case reductions.
    with path_for(spec['paired_csv']).open('r',encoding='utf8',newline='') as src:
        for actual, expected in zip(csv.DictReader(src),rows(data),strict=True):
            if actual.keys()!=expected.keys() or any(abs(float(actual[k])-v)>1e-12 or not np.isfinite(float(actual[k])) for k,v in expected.items()):
                raise ValueError("Archived matched-code power row differs")
    out = p['output']
    delta = out[1] - out[0]
    selectors = dict(weakest_low=np.unravel_index(np.argmin(out[0]),out[0].shape),
                     weakest_high=np.unravel_index(np.argmin(out[1]),out[1].shape),
                     smallest_output_gap=np.unravel_index(np.argmin(delta),delta.shape),
                     largest_output_gap=np.unravel_index(np.argmax(delta),delta.shape),
                     center_code_64=(64,25))
    selected = {key:at_point(data,int(c),int(f[j])) for key,(c,j) in selectors.items()}
    losses = ('reflection','a_load','b_load','board_residual')
    dominant = np.argmax(np.stack([p[key] for key in losses]),axis=0)
    means = {t:{k:float(p[k][i].mean()) for k in CHANNELS} for i,t in enumerate(('low','high'))}
    counts = {t:{k:int(np.count_nonzero(dominant[i]==j)) for j,k in enumerate(losses)} for i,t in enumerate(('low','high'))}
    result = dict(notice=NOTICE, paired_code_frequencies=128*len(f), audit=audit, examples=selected,
                  uniform_grid_means_w=means, largest_nonoutput_channel_sample_counts=counts,
                  scope="Board residual includes all net losses at the six reference planes. "
                        "B fixed resistor power is a subset of B termination absorption. Both tiers may use different A and B biases.")
    if code is not None:
        result['requested_point']=at_point(data,code,mhz)
    return dict(case_id=card['id'],observed=result,evidence=card['details']['files'])
