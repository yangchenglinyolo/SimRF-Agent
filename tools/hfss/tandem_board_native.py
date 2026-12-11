# -*- coding: ascii -*-
"""Extend a frozen four-port native copper coupon into the two-bridge six-port board."""
import os,json,time,hashlib,traceback,shutil,ScriptEnv
folder=os.environ['TANDEM_BOARD']
def path(name):return os.path.join(folder,name)
def read(name):return json.loads(open(path(name),'rb').read().decode('utf-8-sig'))
def write(name,data):
    with open(path(name),'w') as out:json.dump(data,out,indent=2)
def digest(f):return hashlib.sha256(open(f,'rb').read()).hexdigest()
def mm(v):return '%.12gmm'%v
def coords(v):return list(map(mm,v))
def attr(n,m,c):
    return ['NAME:Attributes','Name:=',n,'Flags:=','','Color:=',c,'Transparency:=',.9 if n=='Air' else (.6 if n=='Substrate' else 0),
            'PartCoordinateSystem:=','Global','MaterialValue:=','"'+m+'"','SolveInside:=',m!='copper']
def box(n,xy,z,h,m,c):
    x,y,r,t=xy
    e.CreateBox(['NAME:BoxParameters','XPosition:=',mm(x),'YPosition:=',mm(y),'ZPosition:=',mm(z),'XSize:=',mm(r-x),
        'YSize:=',mm(t-y),'ZSize:=',mm(h)],attr(n,m,c))
def vertices(n):
    ids=set(v for f in e.GetFaceIDs(n) for ed in e.GetEdgeIDsFromFace(int(f)) for v in e.GetVertexIDsFromEdge(int(ed)))
    return [list(map(float,e.GetVertexPosition(int(v)))) for v in ids]
def face(n,p):
    x,y,z=coords(p)
    return int(e.GetFaceByPosition(['NAME:FaceParameters','BodyName:=',n,'XPosition:=',x,'YPosition:=',y,'ZPosition:=',z]))
def cut(n,objects):
    e.Subtract(['NAME:Selections','Blank Parts:=',n,'Tool Parts:=',','.join(objects)],['NAME:SubtractParameters','KeepOriginals:=',True])
def unite(objects):
    e.Unite(['NAME:Selections','Selections:=',','.join(objects)],['NAME:UniteParameters','KeepOriginals:=',False])
def image(name,objects,orient):
    names=','.join(objects)
    e.ExportModelImageToFile(path(name+'.png'),1500,850,['NAME:SaveImageParams','ShowAxis:=','False','ShowGrid:=','False',
        'ShowRuler:=','False','ShowRegion:=','False','Selections:=',names,'FieldPlotSelections:=','None','FitToSelections:=',names,
        'FitToFieldPlotSelections:=','','AutoFit:=','True','Orientation:=',orient,'ShowOrientationGadget:=',False,'BackgroundType:=','Uniform','BackgroundColor:=',[255,255,255]])
def pins(record):
    if record['decision']['state']!='discriminate' or not record['decision']['token']:raise ValueError('No released action')
    for name,h in record['inputs'].items():
        if digest(name)!=h:raise ValueError('Changed release input '+name)
session={'errors':[]}
try:
    cfg=read('board.json');rel=read('release.json');pins(rel)
    target=path('board.aedt')
    shutil.copyfile(cfg['parent_model'],target)
    if digest(target)!=cfg['parent_sha256']:raise ValueError('Different coupon')
    ScriptEnv.Initialize('Ansoft.ElectronicsDesktop');pr=oDesktop.OpenProject(target);d=pr.SetActiveDesign('Tandem');e=d.SetActiveEditor('3D Modeler')
    b=d.GetModule('BoundarySetup');sol=d.GetModule('Solutions');a=d.GetModule('AnalysisSetup')
    b.DeleteBoundaries(['Radiation','P1','P2','P3','P4'])
    for names in (['Air'],['P1_sheet','P2_sheet','P3_sheet','P4_sheet'],['Substrate','Ground']):
        e.Delete(['NAME:Selections','Selections:=',','.join(names)])
    a.DeleteSetups(['Setup1'])
    nets={'Through':'Core1Upper','Coupled':'Core1Lower'};actual={}
    if set(e.GetObjectsInGroup('Solids'))!=set(nets.values()):raise ValueError('Unexpected retained solids')
    substrate=cfg['substrate_bounds'];copper='(197 125 45)'
    box('Substrate',substrate,-.762,.762,'RO4350B','(124 174 152)');box('Ground',substrate,-.797,.035,'copper','(145 100 68)')
    for part in cfg['additions']:
        n=part['name'];box(n,part['bounds'],0,.035,'copper',copper)
        vs=vertices(n)
        ext=[min(p[0] for p in vs),min(p[1] for p in vs),max(p[0] for p in vs),max(p[1] for p in vs)]
        if max(abs(a-b) for a,b in zip(ext,part['bounds']))>1e-7:raise ValueError('Unverified copper '+n)
        actual[n]=ext
    for net in nets:unite([nets[net]]+[p['name'] for p in cfg['additions'] if p['net']==net])
    ends=cfg['terminals'];returns=[]
    for t in ends:
        x,y=t['xy'];w=t['width'];l=.3*t['inward'];n='Return'+t['port']
        bounds=[min(x,x+l),y-w/2,max(x,x+l),y+w/2] if t['axis']=='X' else [x-w/2,min(y,y+l),x+w/2,max(y,y+l)]
        box(n,bounds,-.762,.035,'copper',copper);returns.append(n)
    cut('Substrate',returns);unite(['Ground']+returns)
    contacts={};sheets=[]
    for t in ends:
        x,y=t['xy'];w=t['width'];axis=t['axis'];n=t['port'];sheet=n+'_sheet';sheets.append(sheet)
        origin=[x,y-w/2,-.762] if axis=='X' else [x-w/2,y,-.762]
        sizes=[w,.797] if axis=='X' else [.797,w]
        e.CreateRectangle(['NAME:RectangleParameters','IsCovered:=',True,'XStart:=',mm(origin[0]),'YStart:=',mm(origin[1]),'ZStart:=',mm(origin[2]),
                           'Width:=',mm(sizes[0]),'Height:=',mm(sizes[1]),'WhichAxis:=',axis],attr(sheet,'vacuum','(46 117 170)'))
        b.AssignLumpedPort(['NAME:'+n,'Objects:=',[sheet],'DoDeembed:=',False,'RenormalizeAllTerminals:=',True,
            ['NAME:Modes',['NAME:Mode1','ModeNum:=',1,'UseIntLine:=',True,['NAME:IntLine','Start:=',coords([x,y,-.7445]),'End:=',coords([x,y,.0175])],
             'CharImp:=','Zpi','RenormImp:=','50ohm']],'Impedance:=','50ohm'])
        v=vertices(sheet);plane=0 if axis=='X' else 1;tangent=1-plane
        if (any(abs(p[plane]-t['xy'][plane])>1e-7 for p in v) or
            abs(max(p[tangent] for p in v)-min(p[tangent] for p in v)-w)>1e-7 or
            abs(min(p[2] for p in v)+.762)>1e-7 or abs(max(p[2] for p in v)-.035)>1e-7):raise ValueError('Port rectangle '+n)
        sampled=[]
        for offset in (-w*.49,0,w*.49):
            pp=[x,y];pp[tangent]+=offset
            sampled.append([face(nets[t['net']],pp+[.0175]),face('Ground',pp+[-.7445])])
        if len(set(tuple(z) for z in sampled))!=1:raise ValueError('Contact area '+n)
        contacts[n]=dict(vertices=v,faces=sampled[0],area_each_mm2=w*.035)
    metal=['Ground','Substrate',nets['Through'],nets['Coupled']]
    image('top',metal+sheets,'top');image('isometric',metal+sheets,'isometric')
    bounds=[substrate[0]-25,substrate[1]-25,substrate[2]+25,substrate[3]+25]
    box('Air',bounds,-26,52,'vacuum','(180 207 219)');cut('Air',metal)
    outer=[face('Air',p) for p in ([bounds[0],0,5],[bounds[2],0,5],[0,bounds[1],5],[0,bounds[3],5],[0,0,-26],[0,0,26])]
    if len(set(outer))!=6:raise ValueError('Exterior faces')
    b.AssignRadiation(['NAME:Radiation','Faces:=',outer,'IsForPML:=',False])
    a.InsertSetup('HfssDriven',['NAME:Setup1','SolveType:=','Single','Frequency:=','3.5GHz','MaxDeltaS:=',.02,'MaximumPasses:=',32,
        'MinimumPasses:=',1,'MinimumConvergedPasses:=',2,'PercentRefinement:=',30,'BasisOrder:=',1,'DrivenSolverType:=','Direct Solver','SaveAnyFields:=',True])
    for n,ct,kind in [('Band',51,'Interpolating'),('Direct',3,'Discrete')]:
        ar=['NAME:'+n,'IsEnabled:=',True,'RangeType:=','LinearCount','RangeStart:=','3.4GHz','RangeEnd:=','3.6GHz','RangeCount:=',ct,'Type:=',kind,'SaveFields:=',False]
        if kind=='Interpolating':ar+=['InterpTolerance:=',.2,'InterpMaxSolns:=',100,'EnforcePassivity:=',True,'PassivityErrorTolerance:=',.0001]
        a.InsertFrequencySweep('Setup1',ar)
    if sorted(sol.GetAllSources())!=['P1','P2','P3','P4','P5','P6'] or not d.ValidateDesign(path('validation.log')):raise ValueError('Native validation')
    pr.Save();raw=open(target,'rb').read()
    if (raw.count('UseIntLine=true')!=6 or raw.count("RenormImp='50ohm'")!=6 or
        any(t not in raw for t in ["BoundType='Radiation'","Type='Discrete'","Type='Interpolating'","RangeCount=51","RangeCount=3","MaxDeltaS=0.02","MinimumConvergedPasses=2","conductivity='58000000'","permittivity='3.66'","dielectric_loss_tangent='0.0037'","MaxLength='0.7mm'"])):
        raise ValueError('Saved boundary, material, mesh or sweep')
    hp=str(oDesktop.GetRegistryString('Desktop/ActiveDSOConfigurations/HFSS'))
    if hp!='RF35_Local55' or str(oDesktop.GetRegistryString('HFSS/RAMLimitPercent'))!='55' or 'RAMPercent=55' not in str(oDesktop.GetRegistryString('Desktop/DSOConfigurationsEx/HFSS/'+hp)):
        raise ValueError('Unexpected job memory profile')
    shutil.copyfile(target,path('presolve.aedt'));h=digest(target)
    images={n:digest(path(n+'.png')) for n in ('top','isometric')}
    write('readback.json',dict(ports=sorted(sol.GetAllSources()),contacts=contacts,actual=actual,images=images,source_sha256=h,
                              parent_sha256=cfg['parent_sha256'],checked_at=time.time(),job_ram_percent=55,exterior_faces=outer))
    while not os.path.exists(path('visual_release.json')) and not os.path.exists(path('abort.flag')):time.sleep(1)
    if os.path.exists(path('abort.flag')):raise ValueError('Review stopped model')
    rv=read('visual_release.json')
    if not rv['passed'] or rv['source_sha256']!=h or rv['images']!=images:raise ValueError('Visual review does not match')
    pins(rel);session.update(source_sha256=h,solve_start=time.time());write('progress.json',session)
    d.Analyze('Setup1');v=str(d.GetNominalVariation())
    for n,out in [('Band','native.s6p'),('Direct','direct.s6p')]:
        s='Setup1 : '+n
        if v.strip() not in [str(x).strip() for x in sol.GetAvailableVariations(s)]:raise ValueError('Missing solution '+s)
        sol.ExportNetworkData(v,[s],3,path(out),['All'],True,50,'S',-1,0,15,False,True,False)
    d.ExportConvergence('Setup1',v,path('solve.conv'));d.ExportProfile('Setup1',v,path('solve.prof'));pr.Save()
    session.update(final_sha256=digest(target),solve_end=time.time())
except:
    session['errors'].append(traceback.format_exc())
finally:
    write('session.json',session)
    if 'pr' in globals() and pr:oDesktop.CloseProject(pr.GetName())

