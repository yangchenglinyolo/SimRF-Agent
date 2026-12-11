# -*- coding: ascii -*-
"""Two new discrete frequencies on the frozen Tandem meshes. Preflight saves only."""
import os, json, hashlib, re, shutil, time, traceback, ScriptEnv
folder=os.environ['COMMON_MESH_DIR']
at=lambda n:os.path.join(folder,n)
def save(n,v):
    with open(at(n),'w') as f:json.dump(v,f,indent=2)
def sha(p):return hashlib.sha256(open(p,'rb').read()).hexdigest()
def block(raw,n):
    token="$begin '"+n+"'"
    if token not in raw:raise ValueError('Missing physics block '+n)
    result=raw.rsplit(token,1)[1].split("$end '"+n+"'",1)[0]
    def absolute(m):
        val=m.group(0)
        if "PositionType='AbsolutePosition'" not in val or 'IsAttachedToEntity=false' not in val:
            raise ValueError('An integration line is no longer absolute: '+n)
        return '\n'.join(line.strip() for line in val.splitlines() if line.strip() and
                         line.strip().split('=',1)[0] not in ('EntityID','UParam','VParam','hasXYZ'))
    return re.compile(r"\$begin 'GeometryPosition'.*?\$end 'GeometryPosition'",re.S).sub(absolute,result)
q=json.loads(open(at('release.json'),'rb').read().decode('utf-8-sig'));log={'errors':[]}
try:
    mode=q['mode']
    if mode not in ('preflight','measure'):raise ValueError('Invalid mode')
    if mode=='measure' and q['decision']['token']['max_calls']!=1:raise ValueError('Unreleased solver')
    for p,h in q['pins'].items():
        if sha(p)!=h:raise ValueError('Changed input '+p)
    target=at(q['name']+'.aedt');shutil.copyfile(q['presolve'],target)
    raw=open(target,'rb').read()
    physics={n:block(raw,n).strip() for n in q['blocks']}
    ScriptEnv.Initialize('Ansoft.ElectronicsDesktop')
    pr=oDesktop.OpenProject(target);d=pr.SetActiveDesign('Tandem')
    a=d.GetModule('AnalysisSetup');s=d.GetModule('Solutions')
    if list(s.GetAllSources())!=['P1','P2']:raise ValueError('Source ports')
    # Recreate the absolute current and port lines from the checked physical coordinates.
    # On reopen AEDT can convert them to on-face records with changed coordinate strings.
    b=d.GetModule('BoundarySetup')
    cfg=json.loads(open(q['state_config'],'rb').read().decode('utf-8-sig'))
    rb=json.loads(open(q['state_readback'],'rb').read().decode('utf-8-sig'))
    vec=lambda xyz:['%.12gmm'%v for v in xyz]
    for n,row in rb['roles'].items():
        start,end=row['line'];values=row['values']
        args=['NAME:'+n,'Objects:=',[n],['NAME:CurrentLine','Start:=',vec(start),'End:=',vec(end)],'RLC Type:=',row['mode']]
        for key,flag in [('Resistance','Resist'),('Capacitance','Cap'),('Inductance','Induct')]:
            args+=['Use'+flag+':=',key in values]
            if key in values:args+=[key+':=',values[key]]
        b.EditLumpedRLC(n,args)
    for t in cfg['board']['terminals'][:2]:
        n=t['port'];x,y=t['xy']
        b.EditLumpedPort(n,['NAME:'+n,'Objects:=',[n+'_sheet'],'DoDeembed:=',False,'RenormalizeAllTerminals:=',True,
            ['NAME:Modes',['NAME:Mode1','ModeNum:=',1,'UseIntLine:=',True,['NAME:IntLine','Start:=',vec([x,y,-.7445]),'End:=',vec([x,y,.0175])],
                          'CharImp:=','Zpi','RenormImp:=','50ohm']],'Impedance:=','50ohm'])
    a.DeleteSetups(['Setup1'])
    pars=['NAME:Params']
    for n in d.GetVariables():pars.extend([str(n)+':=',str(n)])
    link=['NAME:MeshLink','ImportMesh:=',True,'Product:=','HFSS','Project:=',q['seed_project'],'Design:=','Tandem',
          'Soln:=',q['seed_setup']+' : LastAdaptive',pars,'ForceSourceToSolve:=',False,'PreservePartnerSoln:=',True,
          'PathRelativeTo:=','TargetProject','ApplyMeshOp:=',False,'AdaptPort:=',False]
    setup='Metrology'
    a.InsertSetup('HfssDriven',['NAME:'+setup,'SolveType:=','Single','Frequency:=','3.4GHz','MaxDeltaS:=',.001,
        'MaximumPasses:=',1,'MinimumPasses:=',1,'MinimumConvergedPasses:=',1,'PercentRefinement:=',15,
        'BasisOrder:=',1,'DrivenSolverType:=','Direct Solver','SaveAnyFields:=',True,link])
    mhz=q['mhz']
    if len(mhz)!=2 or mhz!=sorted(set(mhz)) or not all(3400<f<3600 and f%4==0 for f in mhz):
        raise ValueError('Invalid two-frequency request')
    a.InsertFrequencySweep(setup,['NAME:Direct','IsEnabled:=',True,'RangeType:=','LinearCount',
        'RangeStart:=',str(mhz[0])+'MHz','RangeEnd:=',str(mhz[1])+'MHz','RangeCount:=',2,
        'Type:=','Discrete','SaveFields:=',False])
    pr.Save()
    raw=open(target,'rb').read()
    for n in physics:
        if block(raw,n).strip()!=physics[n]:raise ValueError('Changed physics '+n)
    body=block(raw,'Direct')
    frequency=lambda pair: float(pair[0])*(1000 if pair[1]=='GHz' else 1)
    endpoints=[re.findall(key+r"='([0-9.]+)(GHz|MHz)'",body) for key in ('RangeStart','RangeEnd')]
    if any(len(v)!=1 for v in endpoints) or any(abs(frequency(v[0])-f)>1e-8 for v,f in zip(endpoints,mhz)):
        raise ValueError('Saved discrete frequencies differ: '+repr(endpoints))
    if any(t not in body for t in ["RangeType='LinearCount'","Type='Discrete'","RangeCount=2"]):
        raise ValueError('Saved discrete sweep differs')
    for token in ['ImportMesh=true','MaxDeltaS=0.001','ForceSourceToSolve=false','AdaptPort=false','MaximumPasses=1',
                  "RenormImp='50ohm'","BoundType='Radiation'","conductivity='58000000'","permittivity='3.66'","dielectric_loss_tangent='0.0037'"]:
        if token not in raw:raise ValueError('Saved solver control '+token)
    if (str(oDesktop.GetRegistryString('Desktop/ActiveDSOConfigurations/HFSS'))!='RF35_Local55' or not d.ValidateDesign(at('validation.log'))):raise ValueError('Native validation')
    shutil.copyfile(target,at('presolve.aedt'));h=sha(target)
    save('readback.json',dict(passed=True,frequency_mhz=mhz,mode=mode,source_sha256=h,checked_at=time.time(),state=q['state'],seed=q['seed_project'],parameters=pars,
        physics_blocks=dict((n,hashlib.sha256(v).hexdigest()) for n,v in physics.items())))
    log.update(source_sha256=h,mode=mode,solved=False)
    if mode=='measure':
        log['solve_start']=time.time();save('progress.json',log)
        d.Analyze(setup)
        var=str(d.GetNominalVariation())
        label=setup+' : Direct'
        if var.strip() not in [str(v).strip() for v in s.GetAvailableVariations(label)]:raise ValueError('Missing '+label)
        s.ExportNetworkData(var,[label],3,at('direct.s2p'),['All'],True,50,'S',-1,1,15,False,True,False)
        d.ExportConvergence(setup,var,at('solve.conv'));d.ExportProfile(setup,var,at('solve.prof'))
        pr.Save();log.update(solve_end=time.time(),solved=True)
    log['final_sha256']=sha(target)
except:log['errors'].append(traceback.format_exc())
finally:
    save('session.json',log)
    if 'pr' in globals() and pr:oDesktop.CloseProject(pr.GetName())
