"""Reproduce the fixed B-resistor bypass experiment on the measured printed six-port."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import zipfile

import numpy as np

from hub.rag.corpus import digest, path_for
from tools.hfss.hfss_evidence import read_snp, require_linear_grid, require_convergence
from .dual_hybrid_fixed_shunt import NOTICE, series_impedance
from .fixed_step_feedback import metrics
from .passive_load_power import local_bounds
from .tandem_power_ledger import incident_ledger
from .tier_bias_schedule import score
from .paired_phase_evidence import transmission


def read(path):
    return json.loads(path_for(path).read_bytes())


def reflection(z):
    return (z - 50) / (z + 50)


def output(board, ga, bz, part=None):
    series = 50 if part is None else 1 / (1 / 50 + 1 / part)
    gb = reflection(series + bz)
    return incident_ledger(board, np.stack([ga, ga, gb, gb], axis=-1))['transmission']


def catalog(archive, source, frequency):
    if digest(archive) != source['sha256']:
        raise ValueError("Different Murata archive")
    groups, skipped, responses = {}, [], {}
    with zipfile.ZipFile(archive) as package, TemporaryDirectory() as temp:
        names = sorted(n for n in package.namelist() if n.lower().endswith('.s2p'))
        if names != sorted(source['files']) or len(names) != len(set(names)):
            raise ValueError("The component catalogue changed")
        target = Path(temp) / 'series.s2p'
        for name in names:
            target.write_bytes(package.read(name))
            try:
                z = series_impedance(target, frequency)
            except ValueError as exc:
                if str(exc) != 'Not a passive inductive part in this band':
                    raise
                skipped.append(name)
                continue
            representative = next((k for k, v in responses.items() if np.array_equal(z, v)), name)
            groups.setdefault(representative, []).append(name)
            responses[representative] = z
    return groups, skipped, responses


def physical_controls(controls, board_session, frequency, board, part):
    rows = {}
    for name, files in controls.items():
        cfg, session = read(files['configuration']), read(files['session'])
        if (cfg['parent_sha256'] != board_session['source_sha256'] or session['errors']
                or digest(path_for(files['project'])) != session['final_sha256']):
            raise ValueError("Changed whole-board control " + name)
        require_convergence(path_for(files['convergence']), target=.01, require_current=True)
        native = transmission(path_for(files['direct']), 3)
        curves = cfg['curves']
        w = 2 * np.pi * frequency
        def at(key):
            return np.interp(frequency, curves['frequency_ghz'], curves[key])
        # The native A sheets use series RLC and the B bias sheets use parallel RLC.
        za = at('DtcRA') + 1000 / (1j * w * at('DtcCA')) + 1j * w * curves['additional_series_l_nh']
        ga = reflection(1 / (1 / (za + 1j*w*2.1) + 1 / (za + 1j*w*.82)))
        bz = 1 / (1/at('DtcRB') + 1j*w*at('DtcCB')/1000 + 1/(1j*w*curves['equivalent_parallel_l_nh']))
        original, changed = output(board, ga, bz), output(board, ga, bz, part)
        power = abs(native)**2
        difference = abs(changed)**2 - abs(original)**2
        rows[name] = dict(a_v=cfg['a_v'], b_v=cfg['b_v'], code=cfg['code'],
                          native_power=power.tolist(), baseline_power_error=(abs(original)**2-power).tolist(),
                          predicted_power_increment=difference.tolist(),
                          complex_baseline_error=abs(original-native).tolist(),
                          complex_change=abs(changed-original).tolist())
    return rows


def replay(card):
    spec = card['details']['passive_load_screen']
    selected, result, protocol = (read(spec[key]) for key in ('selection','result','protocol'))
    decision = selected['decision']
    if (digest(path_for(spec['protocol'])) != decision['protocol_sha256']
            or digest(path_for(spec['selection'])) != result['selection_sha256']
            or digest(path_for(spec['bank'])) != result['bank_sha256']
            or protocol['registered_at'] > selected['chosen_at']):
        raise ValueError("Changed protocol, frozen component selection or native signals")
    session = read(spec['board_session'])
    if session['errors'] or session['final_sha256'] != digest(path_for(spec['board_project'])):
        raise ValueError("Printed-board model changed")
    require_convergence(path_for(spec['board_convergence']), target=.02, require_current=True)
    f, s, ports = read_snp(path_for(spec['board']), 6)
    fd, sd, direct_ports = read_snp(path_for(spec['direct']), 6)
    require_linear_grid(f, 3.4, 3.6, 51)
    require_linear_grid(fd, 3.4, 3.6, 3)
    if ports != direct_ports or ports != {i: f'P{i}' for i in range(1,7)}:
        raise ValueError("Wrong board reference planes")
    f, fd, s, sd = map(np.asarray, (f,fd,s,sd))
    groups, skipped, parts = catalog(path_for(spec['archive']), read(spec['source']), f)
    if groups != decision['members'] or skipped != decision['skipped']:
        raise ValueError("Different measured component responses")
    anchors = [0,25,50]
    with np.load(path_for(spec['bank'])) as data, np.load(path_for(spec['parent_bank'])) as parent:
        np.testing.assert_allclose(f, data['f'], rtol=0, atol=1e-10)
        np.testing.assert_array_equal(data['bv'], parent['b_v'])
        np.testing.assert_array_equal(data['av'], np.stack([parent['low_a'], parent['high_a_cv']/100]))
        ga, bz = data['ga'], data['bz']
        records, summaries = [], {}
        for name, z in {'base': None, **parts}.items():
            wave = output(s, ga, bz, z)
            values = score(wave[1][:,anchors][None], wave[0][:,anchors])
            span, minimum, peak, floor, contrast = [float(v[0]) for v in values]
            row = dict(part=name, span=span,min_step=minimum,peak=peak,floor=floor,contrast=contrast)
            row['eligible'] = span>=380 and minimum>0 and peak<=7 and contrast>0
            row['violation'] = max(0,380-span,peak-7,-minimum)
            records.append(row)
            if name not in result['rows']:
                continue
            native = data['z_'+name]
            np.testing.assert_allclose(wave, native, rtol=0, atol=2e-7)
            if name=='base':
                np.testing.assert_allclose(native, parent['signals'][:,:,::2], rtol=0, atol=2e-7)
            for entry, original in zip(spec['ads'][name], result['rows'][name]['source'], strict=True):
                if any(digest(path_for(entry[k])) != original[k+'_sha256'] for k in ('netlist','dataset')):
                    raise ValueError("Changed ADS source " + name)
            summary = metrics(native)
            for k,v in summary.items():
                np.testing.assert_allclose(v, result['rows'][name]['metrics'][k], rtol=0, atol=1e-10)
            summaries[name] = summary
        for row, saved in zip(records, decision['anchors'], strict=True):
            if row['part'] != saved['part'] or row['eligible'] != saved['eligible']:
                raise ValueError("Different anchor selection")
            for k in ('span','min_step','peak','floor','contrast','violation'):
                np.testing.assert_allclose(row[k], saved[k], rtol=0, atol=1e-9)
        eligible = [r for r in records if r['eligible']]
        def best(rows):
            return max(rows,key=lambda r:(r['floor'],r['span']))['part']
        closest = min(records[1:],key=lambda r:(r['contrast']<=0,r['violation'],-r['floor'],-r['span']))['part']
        choices = dict(qualified=best(eligible),power=best(records[1:]),closest=closest)
        if choices != decision['names'] or set(choices.values()) != set(summaries):
            raise ValueError("Frozen selection did not reproduce")
        bounds = {}
        for field, board, idx, freqs in [('limit_',s,slice(None),f),('direct_',sd,anchors,fd)]:
            ga_high, bz_high = ga[1][:,idx], bz[1][:,idx]
            limits = local_bounds(board,ga_high,reflection(50+bz_high))
            actual = abs(output(board,ga_high,bz_high))**2
            bounds[field] = {}
            for key, limit in limits.items():
                np.testing.assert_allclose(limit,data[field+key],rtol=0,atol=1e-9)
                if key.endswith('_weights'):
                    continue
                if np.any(actual>limit+1e-8):
                    raise ValueError("A feasible command exceeded its conditional upper bound")
                loc = np.unravel_index(limit.argmin(),limit.shape)
                bounds[field][key] = dict(minimum=float(limit[loc]),mhz=int(round(1000*freqs[loc[-1]])),
                                          code=int(loc[0]) if limit.ndim==2 else None)
    controls = physical_controls(spec['controls'],session,fd,sd,parts[choices['power']][anchors])
    # Use the smallest all-anchor margin above the observed baseline discrepancy to rank probes.
    # This ranking selects a native diagnostic. Baseline discrepancies are not differential error bounds.
    def margin(item):
        return float(np.min(np.array(item['predicted_power_increment'])-np.abs(item['baseline_power_error'])))
    pick = max(controls, key=lambda k:margin(controls[k]))
    return dict(case_id=card['id'],observed=dict(manufacturer_files=len(skipped)+sum(map(len,groups.values())),
                excluded=len(skipped),inductive_groups=len(groups),matched_ADS_configurations=len(summaries),
                native_power={k:v['native_power'] for k,v in controls.items()},direct_mhz=[3400,3500,3600]),
                prediction=dict(notice=NOTICE,choices=choices,candidates=summaries,eligible_at_anchors=len(eligible),
                direct_ceiling=bounds['direct_'],band_ceiling=bounds['limit_'],
                controls={k:{i:x for i,x in v.items() if i!='native_power'} for k,v in controls.items()}),
                proposal=dict(action='measure_B_resistor_bypass',control=pick,part=choices['power'],
                status='candidate',minimum_power_margin=margin(controls[pick]),rank_by='minimum across three anchors of signed predicted power increase minus absolute baseline power error',
                observable='Matched P2 power change on the same physical command and two shared meshes. Report each directly solved frequency.'),
                evidence=[spec[k] for k in ('board_project','board','direct','protocol','selection','result','bank','source','archive')]
                    +[row[k] for row in spec['controls'].values() for k in ('project','direct','configuration')])
