# -*- coding: ascii -*-
"""AEDT native body. The runner prepends the same CAD helpers as the released six-port."""
import re
session={'errors':[]}
try:
    cfg=read('command.json');rel=read('release.json');pins(rel)
    target=path('loaded.aedt');shutil.copyfile(cfg['parent'],target)
    if digest(target)!=cfg['parent_sha256']:raise ValueError('Physical parent changed')
    ScriptEnv.Initialize('Ansoft.ElectronicsDesktop');pr=oDesktop.OpenProject(target)
    d=pr.SetActiveDesign('Tandem');e=d.SetActiveEditor('3D Modeler')
    b=d.GetModule('BoundarySetup');a=d.GetModule('AnalysisSetup');sol=d.GetModule('Solutions')
    b.DeleteBoundaries(['P1','P2','P3','P4','P5','P6','Radiation'])
    for group in (['Air'],['P3_sheet','P4_sheet','P5_sheet','P6_sheet'],['Ground','Substrate']):
        e.Delete(['NAME:Selections','Selections:=',','.join(group)])
    a.DeleteSetups(['Setup1'])
    metals={'Through':'Core1Upper','Coupled':'Core1Lower','Ground':'Ground'}
    if set(e.GetObjectsInGroup('Solids'))!=set(['Core1Upper','Core1Lower']):raise ValueError('Parent copper')
    board=cfg['board'];geo=cfg['lands'];sub=board['substrate_bounds'];cu='(187 119 66)'
    box('Ground',sub,-.797,.035,'copper',cu);box('Substrate',sub,-.762,.762,'RO4350B','(124 174 152)')
    ground_parts=[];inside=[]
    for term in board['terminals'][:2]:
        x,y=term['xy'];w=term['width'];dx=.3*term['inward'];n='Return'+term['port']
        bounds=[min(x,x+dx),y-w/2,max(x,x+dx),y+w/2] if term['axis']=='X' else [x-w/2,min(y,y+dx),x+w/2,max(y,y+dx)]
        box(n,bounds,-.762,.035,'copper',cu);ground_parts.append(n);inside.append(n)
    for p in geo['vias']:
        box(p['name'],p['bounds'],-.762,.762,'copper',cu);ground_parts.append(p['name']);inside.append(p['name'])
    for p in geo['pads']:
        box(p['name'],p['bounds'],0,.035,'copper','(124 99 156)')
        if p['net']=='Ground':ground_parts.append(p['name'])
        else:metals[p['net']]=p['name']
    cut('Substrate',inside);unite(['Ground']+ground_parts)
    spec=cfg['curves']
    for n,u in [('DtcRA','ohm'),('DtcCA','pF'),('DtcRB','ohm'),('DtcCB','pF')]:
        pairs=zip(spec['frequency_ghz'],spec[n])
        d.AddDataset(['Name:'+n,['Name:Coordinates',['NAME:DimUnits','GHz',u]]+[['NAME:Point',float(i),float(j)] for i,j in pairs]])
        d.ExportDataset(n,path(n+'.tab'));rows=[]
        for row in open(path(n+'.tab')):
            try:
                vals=list(map(float,row.replace(',',' ').split()))
                if len(vals)==2:rows.append(vals)
            except ValueError:pass
        if len(rows)!=len(pairs) or any(abs(a0-b0)>max(1.e-7,abs(b0)*5.e-6) for pp,qq in zip(rows,pairs) for a0,b0 in zip(pp,qq)):
            raise ValueError('Device data readback '+n)
    roles={};contacts={}
    for s in geo['sites']:
        n=s['name'];x,y,r,t=s['bounds'];ends=s['current_line']
        e.CreateRectangle(['NAME:RectangleParameters','IsCovered:=',True,'XStart:=',mm(x),'YStart:=',mm(y),'ZStart:=','.035mm',
                           'Width:=',mm(r-x),'Height:=',mm(t-y),'WhichAxis:=','Z'],attr(n,'vacuum','(48 144 207)'))
        vs=vertices(n)
        if any(abs(p[2]-.035)>1.e-8 for p in vs):raise ValueError('Sheet plane')
        kind=s['kind']
        if kind.startswith('A'):
            values={'Resistance':'pwl(DtcRA,Freq)','Capacitance':'pwl(DtcCA,Freq)',
                    'Inductance':'%.12gnH'%((2.1 if kind=='A0' else .82)+spec['additional_series_l_nh'])}
        elif kind=='B':
            values={'Resistance':'pwl(DtcRB,Freq)','Capacitance':'pwl(DtcCB,Freq)','Inductance':'%.12gnH'%spec['equivalent_parallel_l_nh']}
        else:values={'Resistance':'50ohm'}
        mode='Parallel' if kind=='B' else 'Serial'
        args=['NAME:'+n,'Objects:=',[n],['NAME:CurrentLine','Start:=',coords(ends[0]),'End:=',coords(ends[1])],'RLC Type:=',mode]
        for k,v in [('Resistance','Resist'),('Capacitance','Cap'),('Inductance','Induct')]:
            args+=['Use'+v+':=',k in values]
            if k in values:args+=[k+':=',values[k]]
        b.AssignLumpedRLC(args)
        sampled=[]
        for point,net in zip(ends,s['ends']):
            ids=[face(metals[net],[point[0]+dx,point[1]+dy,point[2]]) for dx in (-.09,.09) for dy in (-.49*s['width'],.49*s['width'])]
            if len(set(ids))!=1:raise ValueError('Missing copper overlap '+n)
            sampled.append(ids[0])
        if min(sampled)<=0 or len(set(sampled))!=2:raise ValueError('Load faces '+n)
        contacts[n]=dict(faces=sampled,area_each_mm2=.2*s['width']);roles[n]=dict(mode=mode,values=values,line=ends,vertices=vs)
    for term in board['terminals'][:2]:
        x,y=term['xy'];n=term['port'];contacts[n]=dict(faces=[face(metals[term['net']],[x,y,.0175]),face('Ground',[x,y,-.7445])],area_each_mm2=.035*term['width'])
        b.AssignLumpedPort(['NAME:'+n,'Objects:=',[n+'_sheet'],'DoDeembed:=',False,'RenormalizeAllTerminals:=',True,
            ['NAME:Modes',['NAME:Mode1','ModeNum:=',1,'UseIntLine:=',True,['NAME:IntLine','Start:=',coords([x,y,-.7445]),'End:=',coords([x,y,.0175])],
                            'CharImp:=','Zpi','RenormImp:=','50ohm']],'Impedance:=','50ohm'])
    objects=['Substrate']+list(metals.values());sheets=['P1_sheet','P2_sheet']+list(roles)
    image('top',objects+sheets,'top');image('isometric',objects+sheets,'isometric')
    bounds=[sub[0]-25,sub[1]-25,sub[2]+25,sub[3]+25];box('Air',bounds,-26,52,'vacuum','(180 207 219)');cut('Air',objects)
    outer=[face('Air',p) for p in ([bounds[0],0,5],[bounds[2],0,5],[0,bounds[1],5],[0,bounds[3],5],[0,0,-26],[0,0,26])]
    if len(set(outer))!=6:raise ValueError('Enclosure')
    b.AssignRadiation(['NAME:Radiation','Faces:=',outer,'IsForPML:=',False])
    a.InsertSetup('HfssDriven',['NAME:Setup1','SolveType:=','Single','Frequency:=','3.4GHz','MaxDeltaS:=',.01,'MaximumPasses:=',32,
        'MinimumPasses:=',1,'MinimumConvergedPasses:=',2,'PercentRefinement:=',30,'BasisOrder:=',1,'DrivenSolverType:=','Direct Solver','SaveAnyFields:=',True])
    for n,count,kind in [('Band',51,'Interpolating'),('Direct',3,'Discrete')]:
        ar=['NAME:'+n,'IsEnabled:=',True,'RangeType:=','LinearCount','RangeStart:=','3.4GHz','RangeEnd:=','3.6GHz','RangeCount:=',count,'Type:=',kind,'SaveFields:=',kind=='Discrete']
        if kind=='Interpolating':ar+=['InterpTolerance:=',.2,'InterpMaxSolns:=',100,'EnforcePassivity:=',True,'PassivityErrorTolerance:=',.0001]
        a.InsertFrequencySweep('Setup1',ar)
    if sorted(sol.GetAllSources())!=['P1','P2'] or not d.ValidateDesign(path('validation.log')):raise ValueError('Native validation')
    pr.Save();raw=open(target,'rb').read()
    if (raw.count("BoundType='Lumped RLC'")!=8 or raw.count('UseIntLine=true')!=2 or raw.count("RenormImp='50ohm'")!=2 or
        any(t not in raw for t in ["BoundType='Radiation'","RangeCount=51","RangeCount=3","MaxDeltaS=0.01","MinimumConvergedPasses=2","conductivity='58000000'","permittivity='3.66'","dielectric_loss_tangent='0.0037'","MaxLength='0.7mm'"])):
        raise ValueError('Saved physical settings')
    for n,record in roles.items():
        block=raw.rsplit("$begin '"+n+"'",1)[-1].split("$end '"+n+"'",1)[0]
        if "'RLC Type'='%s'"%record['mode'] not in block or any("%s='%s'"%(key,val) not in block for key,val in record['values'].items()):raise ValueError('Saved load '+n)
    hp=str(oDesktop.GetRegistryString('Desktop/ActiveDSOConfigurations/HFSS'))
    if hp!='RF35_Local55' or str(oDesktop.GetRegistryString('HFSS/RAMLimitPercent'))!='55' or 'RAMPercent=55' not in str(oDesktop.GetRegistryString('Desktop/DSOConfigurationsEx/HFSS/'+hp)):
        raise ValueError('Unexpected job memory profile')
    h=digest(target);shutil.copyfile(target,path('presolve.aedt'));images={n:digest(path(n+'.png')) for n in ('top','isometric')}
    write('readback.json',dict(source_sha256=h,roles=roles,contacts=contacts,images=images,checked_at=time.time(),ports=sorted(sol.GetAllSources()),outer=outer))
    while not os.path.isfile(path('visual_release.json')) and not os.path.exists(path('abort.flag')):time.sleep(1)
    if os.path.exists(path('abort.flag')):raise ValueError('Review stopped model')
    check=read('visual_release.json')
    if not check['passed'] or check['source_sha256']!=h or check['images']!=images:raise ValueError('Visual review differs')
    pins(rel);session.update(source_sha256=h,solve_start=time.time());write('progress.json',session)
    d.Analyze('Setup1');v=str(d.GetNominalVariation())
    for n,out in [('Band','native.s2p'),('Direct','direct.s2p')]:
        label='Setup1 : '+n
        if v.strip() not in [str(z).strip() for z in sol.GetAvailableVariations(label)]:raise ValueError('No solution '+label)
        sol.ExportNetworkData(v,[label],3,path(out),['All'],True,50,'S',-1,0,15,False,True,False)
    d.ExportConvergence('Setup1',v,path('solve.conv'));d.ExportProfile('Setup1',v,path('solve.prof'))
    pr.Save();session.update(final_sha256=digest(target),solve_end=time.time())
except:
    session['errors'].append(traceback.format_exc())
finally:
    write('session.json',session)
    if 'pr' in globals() and pr:oDesktop.CloseProject(pr.GetName())

