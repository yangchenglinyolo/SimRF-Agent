"""Compare branch-end and component-pad reference planes against native loaded two-ports."""
from collections import defaultdict
import json
import re
import numpy as np

from hub.rag.corpus import path_for, digest
from tools.hfss.hfss_evidence import read_snp, require_linear_grid, require_passive_reciprocal, require_convergence
from .dual_hybrid_states import loaded, gammas
from .passive_load_power import close_ports


SHEETS = ('ALoad0A0','ALoad0A1','BLoad0R','BLoad0B','ALoad1A0','ALoad1A1','BLoad1R','BLoad1B')
OLD_SHEETS = ('LoadA00','LoadA01','LoadR0','LoadB0','LoadA10','LoadA11','LoadR1','LoadB1')
SCALES = {'nominal':1., 'gap_over_line':2/3, 'gap_over_sheet':.5}
NOTICE = '电路级预测，未经 HFSS 验证'


def network(path, ports, lo, hi, count):
    f,s,labels = read_snp(path,ports)
    require_linear_grid(f,lo,hi,count)
    expected = [f'P{i}' for i in range(1,ports+1)]
    if set(labels)!=set(range(1,ports+1)) or sorted(labels.values())!=sorted(expected):
        raise ValueError('Missing or duplicate port identity')
    ordering = [next(i-1 for i,label in labels.items() if label==name) for name in expected]
    s = np.asarray(s)[:,ordering,:][:,:,ordering]
    require_passive_reciprocal(s)
    return np.asarray(f),s


def gamma_z(z):
    return (z-50)/(z+50)


def local_loads(frequency, config, roles, scale=1.):
    """Convert the actual HFSS RLC mode, dataset names and units to load reflections."""
    f = np.asarray(frequency)
    if not np.isfinite(scale) or scale<=0 or set(roles)!=set(SHEETS):
        raise ValueError('Invalid sheet identities or reference-plane scale')
    w = 2*np.pi*f
    def number(expression, unit):
        name = re.fullmatch(r'pwl\((\w+),Freq\)',expression)
        if name:
            key = name[1]
            curve = config['curves_A0'] if key.endswith('hi') else config['curves']
            data = np.asarray(curve[key.removesuffix('hi')])
            grid = np.asarray(curve['frequency_ghz'])
            if (data.shape!=grid.shape or not np.all(np.diff(grid)>0) or not np.isfinite(data).all()
                    or np.any(data<=0) or f.min()<grid.min() or f.max()>grid.max()):
                raise ValueError('Invalid or incomplete HFSS load dataset '+key)
            return np.interp(f,grid,data)
        if not expression.endswith(unit):
            raise ValueError('Expected '+unit+' in '+expression)
        value = float(expression[:-len(unit)])
        if not np.isfinite(value) or value<=0:
            raise ValueError('Invalid element value')
        return value
    loads = []
    for name in SHEETS:
        row = roles[name]
        if row['mode'] not in ('Serial','Parallel'):
            raise ValueError('Unsupported RLC mode')
        values = row['values']
        if not values or not set(values)<=set(('Resistance','Inductance','Capacitance')):
            raise ValueError('Unsupported element on '+name)
        elements = []
        if 'Resistance' in values:elements.append(number(values['Resistance'],'ohm'))
        if 'Inductance' in values:elements.append(1j*w*number(values['Inductance'],'nH'))
        if 'Capacitance' in values:elements.append(1000/(1j*w*number(values['Capacitance'],'pF')))
        if row['mode']=='Serial':
            g = gamma_z(scale*sum(elements))
        else:
            y = sum(1/z for z in elements)/scale
            g = (1-50*y)/(1+50*y)
        loads.append(np.broadcast_to(g,f.shape))
    return np.stack(loads,axis=-1)


def six_response(s, loads):
    """Aggregate each side's physical branches at its former feed-end reference plane."""
    g = np.asarray(loads)
    # Parallel admittances for A, series impedances for B. Keep the two arms independent.
    def parallel(a,b):
        den=(1+a)*(1+b)
        num=2*(1-a*b)
        return np.divide(den-num,den+num,out=np.full(a.shape,-1+0j),where=(den+num)!=0)
    def series(a,b):
        den=(1-a)*(1-b)
        num=2*(1-a*b)
        return np.divide(num-den,num+den,out=np.ones(a.shape,dtype=complex),where=(num+den)!=0)
    four = np.stack([parallel(g[...,0],g[...,1]),parallel(g[...,4],g[...,5]),
                     series(g[...,2],g[...,3]),series(g[...,6],g[...,7])],axis=-1)
    return close_ports(s,[2,3,4,5],four)


def ten_response(s,loads):
    return close_ports(s,range(2,10),loads)


def rms(x):
    return float(np.sqrt(np.mean(abs(x)**2)))


def score(measured,predicted,pairs):
    m,p = np.asarray(measured),np.asarray(predicted)
    if m.shape!=p.shape or m.ndim!=2 or not np.isfinite([m,p]).all():
        raise ValueError('Expected aligned command-by-frequency arrays')
    a,b = np.asarray(pairs,dtype=int).T
    if np.any(abs(np.stack([m,p]))<1e-10):
        raise ValueError('Undefined relative phase')
    # Use the principal phase contrast only. The historical sampled intervals may span several codes.
    measured_turn=m[b]*m[a].conj()
    predicted_turn=p[b]*p[a].conj()
    power_err=abs(p)**2-abs(m)**2
    return dict(complex_rms=rms(p-m),power_rms=rms(power_err),
                chord_rms=rms((p[b]-p[a])-(m[b]-m[a])),power_difference_rms=rms(power_err[b]-power_err[a]),
                phase_contrast_rms_deg=rms(np.angle(predicted_turn*measured_turn.conj(),deg=True)),
                per_command_complex_rms=np.sqrt(np.mean(abs(p-m)**2,axis=1)).tolist())


def checked(run,ports):
    meta=lambda key:json.loads(path_for(run[key]).read_bytes())
    session,rb=meta('session'),meta('readback')
    if (session['errors'] or not rb['pass'] or session['final_sha256']!=digest(path_for(run['project']))
            or session['presolve_sha256']!=rb['presolve_sha256'] or not rb['checked_at']<=session['solve_start']<=session['solve_end']):
        raise ValueError('Changed historical native control '+run['project'])
    require_convergence(path_for(run['convergence']),target=.02,require_current=True)
    return network(path_for(run['export']),ports,3.1,3.9,201)


def replay(card):
    spec=card['details']['sheet_fixture_comparison']
    mapping=json.loads(path_for(spec['map']).read_bytes())['ports']
    if [(r[0],r[1]) for r in mapping]!=list(zip([f'P{i}' for i in range(3,11)],OLD_SHEETS,strict=True)):
        raise ValueError('Different historical sheet order')
    f,six=checked(spec['six'],6)
    ft,ten=checked(spec['ten'],10)
    np.testing.assert_array_equal(ft,f)
    ix=np.flatnonzero((f>=3.4-1e-9)&(f<=3.6+1e-9))
    f,six,ten=f[ix],six[ix],ten[ix]
    w=2*np.pi*f
    predicted=defaultdict(list);measured=[];groups=defaultdict(list);controls=[];labels=[]
    for i,run in enumerate(spec['states']):
        q=json.loads(path_for(run['configuration']).read_bytes())
        if ((q['r_ohm'],q['la1_nh'],q['la2_nh'],q['lb_nh'])!=(50,2.2,4.7,1.2)
                or q['mode']!='loaded' or q['design']!=run['arm']):
            raise ValueError('Noncomparable component state '+run['arm'])
        freq,s=checked(run,2)
        np.testing.assert_array_equal(freq[ix],f)
        measured.append(s[ix,1,0]);controls.append((q['ca_pf'],q['cb_pf']));labels.append(run['arm'])
        groups[q.get('power_row','B')].append((q['code'],i))
        raw=loaded(six,*gammas(f,q['ca_pf'],q['cb_pf']))
        predicted['six'].append(raw[:,1,0])
        for name,scale in SCALES.items():
            a0,a1=[gamma_z(1j*scale*(w*l-1000/(w*q['ca_pf']))) for l in (2.2,4.7)]
            y=(1j*w*q['cb_pf']/1000+1/(1j*w*q['lb_nh']))/scale
            gb=(1-50*y)/(1+50*y)
            gr=np.full_like(gb,gamma_z(scale*50))
            g=np.stack([a0,a1,gr,gb]*2,axis=-1)
            if name=='nominal':np.testing.assert_allclose(six_response(six,g),raw,rtol=0,atol=1e-10)
            predicted[name].append(ten_response(ten,g)[:,1,0])
    if len(controls)!=len(set(controls)) or len(groups)!=6:
        raise ValueError('Duplicate physical controls or missing historical rows')
    pairs=[]
    for items in groups.values():
        ordered=[i for code,i in sorted(items)]
        pairs.extend(zip(ordered[:-1],ordered[1:]))
    scores={k:score(measured,p,pairs) for k,p in predicted.items()}
    pair_names=[[labels[a],labels[b]] for a,b in pairs]
    return dict(case_id=card['id'],observed=dict(states=len(controls),sampled_intervals=len(pairs),points=len(f),pairs=pair_names),
        prediction=dict(notice=NOTICE,historical=scores,
            criteria='Equal weight per physical state/frequency for absolute errors and per sampled within-row interval/frequency for differences. Retrospective comparison without fitted offsets.'),
        proposal=dict(action='extract_tandem_pad_fixture',status='candidate',sheet_order=list(SHEETS),
            comparisons=['six','nominal','gap_over_line','gap_over_sheet'],primary_power_model='nominal',primary_differential_model='gap_over_line',
            scope='A new whole-board extraction is needed for the folded tandem copper. Test frozen variants against independent native two-ports.'),
        evidence=[spec['map'],spec['index']]+[v for run in [spec['six'],spec['ten'],*spec['states']] for v in (run['project'],run['export'])])
