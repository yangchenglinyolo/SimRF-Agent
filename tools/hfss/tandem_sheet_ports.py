# -*- coding: ascii -*-
"""Extract a native ten-port on the actual load sheets of the folded tandem board."""
import os, json, shutil, hashlib, time, traceback, subprocess
import ScriptEnv

folder=os.environ['TANDEM_SHEET_FIXTURE']
at=lambda name:os.path.join(folder,name)
def sha(p):return hashlib.sha256(open(p,'rb').read()).hexdigest()
def read(p):return json.loads(open(p,'rb').read().decode('utf-8-sig'))
def save(n,obj):
    with open(at(n),'w') as f:json.dump(obj,f,indent=2)
def vec(points):return ['%.12gmm'%v for v in points]
def shape(name):
    faces=list(e.GetFaceIDs(name))
    edges=set(k for f in faces for k in e.GetEdgeIDsFromFace(int(f)))
    ids=set(v for k in edges for v in e.GetVertexIDsFromEdge(int(k)))
    return [len(faces),len(edges),sorted([list(map(float,e.GetVertexPosition(int(v)))) for v in ids])]
def face(body,xyz):
    x,y,z=vec(xyz)
    return int(e.GetFaceByPosition(['NAME:FaceParameters','BodyName:=',body,'XPosition:=',x,'YPosition:=',y,'ZPosition:=',z]))
def port_args(name,body,line):
    return ['NAME:'+name,'Objects:=',[body],'DoDeembed:=',False,'RenormalizeAllTerminals:=',True,
            ['NAME:Modes',['NAME:Mode1','ModeNum:=',1,'UseIntLine:=',True,['NAME:IntLine','Start:=',vec(line[0]),'End:=',vec(line[1])],
                           'CharImp:=','Zpi','RenormImp:=','50ohm']],'Impedance:=','50ohm']

session={'errors':[]}
try:
    release=read(at('release.json'))
    for p,h in release['pins'].items():
        if sha(p)!=h:raise ValueError('Changed release input '+p)
    cfg=read(release['command'])
    original=read(release['readback'])
    model=at('fixture.aedt')
    shutil.copyfile(release['model'],model)
    if sha(model)!=original['source_sha256']:raise ValueError('Wrong loaded parent')
    ScriptEnv.Initialize('Ansoft.ElectronicsDesktop')
    pr=oDesktop.OpenProject(model)
    d=pr.SetActiveDesign('Tandem');e=d.SetActiveEditor('3D Modeler')
    b=d.GetModule('BoundarySetup');a=d.GetModule('AnalysisSetup');sol=d.GetModule('Solutions')
    solids=sorted(map(str,e.GetObjectsInGroup('Solids')))
    sheets=sorted(map(str,e.GetObjectsInGroup('Sheets')))
    sites=dict((s['name'],s) for s in cfg['lands']['sites'])
    names=release['sheet_order']
    if (list(sol.GetAllSources())!=['P1','P2'] or sorted(names)!=sorted(sites) or
        sheets!=sorted(names+['P1_sheet','P2_sheet']) or
        solids!=sorted(['Air','Substrate','Ground','Core1Upper','Core1Lower','IslandBLoad0','IslandBLoad1'])):
        raise ValueError('Unexpected native geometry or input ports')
    before=dict((n,shape(n)) for n in solids+sheets)
    b.DeleteBoundaries(names)
    mapping={};contacts={}
    for t in cfg['board']['terminals'][:2]:
        n=t['port'];x,y=t['xy'];line=[[x,y,-.7445],[x,y,.0175]]
        b.EditLumpedPort(n,port_args(n,n+'_sheet',line))
        body='Core1Upper' if t['net']=='Through' else 'Core1Lower'
        contacts[n]=[face('Ground',line[0]),face(body,line[1])]
        mapping[n]=dict(sheet=n+'_sheet',line=line,area_mm2=.035*t['width'])
    bodies={'Through':'Core1Upper','Coupled':'Core1Lower','Ground':'Ground',
            'IslandBLoad0':'IslandBLoad0','IslandBLoad1':'IslandBLoad1'}
    for j,site in enumerate(names,3):
        n='P'+str(j);s=sites[site];line=original['roles'][site]['line']
        if line!=s['current_line']:raise ValueError('Changed control line '+site)
        contacts[n]=[]
        for endpoint,body in zip(line,s['ends']):
            ids=set(face(bodies[body],[endpoint[0]+dx,endpoint[1]+dy,endpoint[2]])
                    for dx in [-.09,.09] for dy in [-.49*s['width'],.49*s['width']])
            if len(ids)!=1:raise ValueError('Lost sheet-to-copper face overlap '+site)
            contacts[n].append(ids.pop())
        b.AssignLumpedPort(port_args(n,site,line))
        mapping[n]=dict(sheet=site,line=line,area_mm2=.2*s['width'],ends=s['ends'])
    if any(len(set(v))!=2 or min(v)<=0 for v in contacts.values()):raise ValueError('Port contacts')
    if set(map(str,sol.GetAllSources()))!=set(mapping):raise ValueError('Missing modal source')
    after=dict((n,shape(n)) for n in solids+sheets)
    if after!=before:raise ValueError('The conversion changed shape geometry')
    a.DeleteSetups(['Setup1'])
    a.InsertSetup('HfssDriven',['NAME:SheetFixture','SolveType:=','Single','Frequency:=','3.5GHz','MaxDeltaS:=',.001,
        'MaximumPasses:=',32,'MinimumPasses:=',1,'MinimumConvergedPasses:=',2,'PercentRefinement:=',20,
        'BasisOrder:=',1,'DrivenSolverType:=','Direct Solver','SaveAnyFields:=',True])
    for n,kind,count in [('Band','Interpolating',51),('Spot','Discrete',3)]:
        args=['NAME:'+n,'IsEnabled:=',True,'RangeType:=','LinearCount','RangeStart:=','3.4GHz',
              'RangeEnd:=','3.6GHz','RangeCount:=',count,'Type:=',kind,'SaveFields:=',False]
        if kind=='Interpolating':args+=['InterpTolerance:=',.05,'InterpMaxSolns:=',101,'EnforcePassivity:=',True,'PassivityErrorTolerance:=',.0001]
        a.InsertFrequencySweep('SheetFixture',args)
    if (str(oDesktop.GetRegistryString('Desktop/ActiveDSOConfigurations/HFSS'))!='RF35_Local55' or
        str(oDesktop.GetRegistryString('HFSS/RAMLimitPercent'))!='55' or not d.ValidateDesign(at('validation.log'))):
        raise ValueError('HFSS validation or job memory profile')
    objects=','.join([n for n in solids if n!='Air']+sheets)
    for orient in ('top','isometric'):
        e.ExportModelImageToFile(at(orient+'.png'),1500,850,['NAME:SaveImageParams','ShowAxis:=','False','ShowGrid:=','False',
          'ShowRuler:=','False','ShowRegion:=','False','Selections:=',objects,'FieldPlotSelections:=','None','FitToSelections:=',objects,
          'AutoFit:=','True','Orientation:=',orient,'ShowOrientationGadget:=',False,'BackgroundType:=','Uniform','BackgroundColor:=',[255,255,255]])
    pr.Save()
    shutil.copyfile(model,at('presolve.aedt'))
    rb=dict(mapping=mapping,contacts=contacts,shape=before,ports=sorted(list(mapping)),source_sha256=sha(model),checked_at=time.time())
    save('readback.json',rb)
    proc=subprocess.Popen([release['python'],'-X','utf8','-B',release['runner'],'check',folder],
            cwd=release['repo'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,creationflags=0x08000000)
    msg=proc.communicate()[0]
    if proc.returncode:raise ValueError('Independent disk readback: '+msg)
    if release['solve']:
        if release['decision']['state']!='discriminate' or release['decision']['token']['max_calls']!=1:raise ValueError('Unreleased solve')
        session.update(solve_start=time.time(),source_sha256=sha(model));save('progress.json',session)
        d.Analyze('SheetFixture')
        var=str(d.GetNominalVariation())
        for n,fn in [('Spot','direct.s10p'),('Band','native.s10p')]:
            label='SheetFixture : '+n
            if var.strip() not in [str(v).strip() for v in sol.GetAvailableVariations(label)]:raise ValueError('Missing solution '+label)
            sol.ExportNetworkData(var,[label],3,at(fn),['All'],True,50,'S',-1,0,15,False,True,False)
        d.ExportConvergence('SheetFixture',var,at('solve.conv'));d.ExportProfile('SheetFixture',var,at('solve.prof'))
        pr.Save();session.update(solve_end=time.time(),solved=True)
    else:session.update(solved=False)
    session.update(final_sha256=sha(model))
except:
    session['errors'].append(traceback.format_exc())
finally:
    save('session.json',session)
    if 'pr' in globals() and pr:oDesktop.CloseProject(pr.GetName())
