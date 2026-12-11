"""Replay the mechanical screening and fixed-command selection for the compact tandem candidate."""
import csv
import io
import json
import zipfile
import numpy as np
from hub.rag.corpus import path_for, digest
from .compact_crossing_assembly import check_crossing, select_crossing
from .dual_hybrid_interstage import same_observations


def replay(card):
    s=card['details']['compact_crossing']
    def load(key):
        return json.loads(path_for(key).read_bytes())
    result=load(s['result'])
    protocol=load(s['protocol'])
    if result['protocol_sha256']!=digest(path_for(s['protocol'])) or result['bank_sha256']!=digest(path_for(s['bank'])):
        raise ValueError('Screened data or selection protocol changed')
    if any(digest(path_for(saved))!=protocol['pins'][original] for original,saved in s['pinned_inputs'].items()):
        raise ValueError('A registered input changed')
    geometries={}
    for key,path in s['geometry'].items():
        record=load(path)
        model=check_crossing(load(s['full_width'][key[-2:]]),record['crossovers']['trace_width_mm'])
        if not same_observations(record,model):
            raise ValueError('The package or copper revision does not reproduce')
        geometries[key]=model
    for k,rows in s['ads'].items():
        for source,row in zip(result['sources'][k],rows,strict=True):
            if any(digest(path_for(row[item]))!=source[item+'_sha256'] for item in ('netlist','dataset')):
                raise ValueError('A native ADS input or dataset changed')
    with np.load(path_for(s['bank'])) as bank:
        np.testing.assert_allclose(bank['frequency_ghz'],np.linspace(3.4,3.6,51),rtol=0,atol=1e-9)
        ranking=select_crossing(bank,geometries)
    if not same_observations(result['ranking'],ranking):
        raise ValueError('Fixed-table screening changed')
    best=ranking[0]
    with zipfile.ZipFile(path_for(s['favorite'])) as z:
        biases=[row for row in csv.DictReader(io.StringIO(z.read('codebook.csv').decode('utf-8-sig'))) if int(row['code'])==best['code']]
    for registered,row,prepared in zip(result['bias'],biases,s['prepared'],strict=True):
        command,rb,session=map(load,[prepared['configuration'],prepared['readback'],prepared['session']])
        if (registered['tier']!=row['tier'] or command['level']!=row['tier'] or registered['code']!=best['code']
                or command['code']!=best['code'] or command['a_v']!=float(row['A_V']) or command['b_v']!=float(row['B_V'])
                or not same_observations(command['board'],geometries[best['name']]) or session['solved'] or session['errors']
                or session['final_sha256']!=digest(path_for(prepared['project'])) or rb['source_sha256']!=session['final_sha256']
                or len(rb['roles'])!=8 or rb['ports']!=['P1','P2'] or set(rb['crossings'])!={'UFold','VFold'}):
            raise ValueError('Native loaded state or table identity changed')
    return dict(case_id=card['id'],observed=dict(selected=best['name'],code=best['code'],screen=best,
        clearance_by_geometry_mm={k:v['assembly']['min_package_to_crossover_mm'] for k,v in geometries.items()},
        minimum_diode_neighbor_gap_mm=geometries[best['name']]['assembly']['min_package_to_package_mm'],
        prepared_only=True,notice=result['notice']),evidence=[s['protocol'],s['result'],s['bank'],s['favorite'],
            *[r[k] for r in s['prepared'] for k in ('project','readback')]])
