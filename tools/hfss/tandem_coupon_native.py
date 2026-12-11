# -*- coding: ascii -*-
"""HFSS ScriptEnv macro for a four-port tandem coupon with isolated, checked copper nets."""
import os, time, json, hashlib, traceback, shutil, ScriptEnv
folder=os.environ['TANDEM_COUPON']
def file(name): return os.path.join(folder,name)
def read(name): return json.loads(open(file(name),'rb').read().decode('utf-8-sig'))
def write(name,obj):
    with open(file(name),'w') as out: json.dump(obj,out,indent=2)
def sha(path): return hashlib.sha256(open(path,'rb').read()).hexdigest()
def mm(x): return ('%.12gmm'%x) if not isinstance(x,basestring) else x
def pos(values): return [mm(v) for v in values]
def attr(n,m,col):
    return ['NAME:Attributes','Name:=',n,'Flags:=','','Color:=',col,'Transparency:=',.9 if n=='Air' else (.6 if n=='Substrate' else 0),
            'PartCoordinateSystem:=','Global','MaterialValue:=','"'+m+'"','SolveInside:=',m!='copper']
def box(n,p,s,m,col):
    a=pos(p);v=pos(s)
    e.CreateBox(['NAME:BoxParameters','XPosition:=',a[0],'YPosition:=',a[1],'ZPosition:=',a[2],
                 'XSize:=',v[0],'YSize:=',v[1],'ZSize:=',v[2]],attr(n,m,col))
def unite(names):
    e.Unite(['NAME:Selections','Selections:=',','.join(names)],['NAME:UniteParameters','KeepOriginals:=',False])
def cut(n,tools):
    e.Subtract(['NAME:Selections','Blank Parts:=',n,'Tool Parts:=',','.join(tools)],['NAME:SubtractParameters','KeepOriginals:=',True])
def points(n):
    ids=set(v for f in e.GetFaceIDs(n) for edge in e.GetEdgeIDsFromFace(int(f)) for v in e.GetVertexIDsFromEdge(int(edge)))
    return [list(map(float,e.GetVertexPosition(int(v)))) for v in ids]
def face(n,p):
    x,y,z=pos(p)
    return int(e.GetFaceByPosition(['NAME:FaceParameters','BodyName:=',n,'XPosition:=',x,'YPosition:=',y,'ZPosition:=',z]))
def image(name,names,orientation):
    sel=','.join(names)
    e.ExportModelImageToFile(file(name+'.png'),1500,850,['NAME:SaveImageParams','ShowAxis:=','False','ShowGrid:=','False',
        'ShowRuler:=','False','ShowRegion:=','False','Selections:=',sel,'FieldPlotSelections:=','None','FitToSelections:=',sel,
        'FitToFieldPlotSelections:=','','AutoFit:=','True','Orientation:=',orientation,'ShowOrientationGadget:=',False,
        'BackgroundType:=','Uniform','BackgroundColor:=',[255,255,255]])
def close_to(actual,expected):
    if len(actual)!=len(expected) or any(abs(a-b)>1e-7 for a,b in zip(actual,expected)):
        raise ValueError('CAD geometry mismatch: '+repr((actual,expected)))
def pinned(release):
    if not release['decision']['token'] or release['decision']['state']!='discriminate':raise ValueError('M4 release')
    for path,digest in release['inputs'].items():
        if sha(path)!=digest: raise ValueError('Changed released input '+path)

session={'errors':[]}
try:
    cfg=read('layout.json');release=read('release.json');pinned(release)
    ScriptEnv.Initialize('Ansoft.ElectronicsDesktop')
    pr=oDesktop.NewProject();d=pr.InsertDesign('HFSS','Tandem','HFSS Modal Network','');e=d.SetActiveEditor('3D Modeler')
    e.SetModelUnits(['NAME:Units Parameter','Units:=','mm','Rescale:=',False]);b=d.GetModule('BoundarySetup')
    dim=cfg['dimensions_mm']
    definitions=[]
    for name,k in [('tcWidth','width'),('tcGap','gap'),('tcLength','length'),('tcLinkW','link_width'),('tcLink','link_length'),('tcPitch','pitch')]:
        definitions.append((name,mm(dim[k])))
    definitions.extend([('tcY','(tcWidth+tcGap)/2'),('tcThrow','(tcLink-tcPitch)/2')])
    d.ChangeProperty(['NAME:AllTabs',['NAME:LocalVariableTab',['NAME:PropServers','LocalVariables'],
                     ['NAME:NewProps']+[['NAME:'+n,'PropType:=','VariableProp','UserDef:=',True,'Value:=',v] for n,v in definitions]]])
    pr.GetDefinitionManager().AddMaterial(['NAME:RO4350B','CoordinateSystemType:=','Cartesian','BulkOrSurfaceType:=',1,
        ['NAME:PhysicsTypes','set:=',['Electromagnetic']],'permittivity:=','3.66','dielectric_loss_tangent:=','0.0037','permeability:=','1','conductivity:=','0'])
    copper='(197 125 45)';green='(124 174 152)';blue='(46 117 170)'
    box('Substrate',[-7,-7,-.762],['tcLength+14mm','tcPitch+14mm',.762],'RO4350B',green)
    box('Ground',[-7,-7,-.797],['tcLength+14mm','tcPitch+14mm',.035],'copper','(145 100 68)')
    rects={}
    for name,y in [('Core1Upper','tcY'),('Core1Lower','-tcY'),('Core2Upper','tcPitch+tcY'),('Core2Lower','tcPitch-tcY')]:
        rects[name]=([0,'('+y+')-tcWidth/2',0],['tcLength','tcWidth',.035])
    for tag,y,x in [('U','tcY','tcLength'),('V','-tcY','0mm')]:
        start=x if tag=='U' else '-tcThrow-tcLinkW/2'
        for suffix,cy in [('Entry',y),('Exit','tcPitch+('+y+')')]:
            rects[tag+suffix]=([start,'('+cy+')-tcLinkW/2',0],['tcThrow+tcLinkW/2','tcLinkW',.035])
        leg='tcLength+tcThrow-tcLinkW/2' if tag=='U' else '-tcThrow-tcLinkW/2'
        rects[tag+'Fold']=([leg,'('+y+')+tcLinkW/2',0],['tcLinkW','tcPitch-tcLinkW',.035])
    bounds={}
    for part in cfg['rectangles']:
        name=part['name'];origin,size=rects[name]
        box(name,origin,size,'copper',copper if part['net']=='Through' else '(167 93 58)')
        vs=points(name)
        bounds[name]=[min(p[0] for p in vs),min(p[1] for p in vs),max(p[0] for p in vs),max(p[1] for p in vs)]
        close_to(bounds[name],part['bounds']);close_to([min(p[2] for p in vs),max(p[2] for p in vs)],[0,.035])
    for net in ('Through','Coupled'):unite(cfg['audit']['nets'][net])
    nets={'Through':'Core1Upper','Coupled':'Core1Lower'}
    centers=[('0mm','tcY'),('tcLength','-tcY'),('0mm','tcPitch+tcY'),('tcLength','tcPitch-tcY')]
    grounds=[]
    for term,(x,y) in zip(cfg['terminals'],centers):
        n='Return'+term['port'];grounds.append(n)
        box(n,[x if term['inward']==1 else x+'-0.3mm','('+y+')-tcWidth/2',-.762],[.3,'tcWidth',.035],'copper',copper)
    cut('Substrate',grounds);unite(['Ground']+grounds)
    contacts={};sheets=[]
    for term,(x,y) in zip(cfg['terminals'],centers):
        n=term['port'];sheet=n+'_sheet';sheets.append(sheet);px,py=term['xy']
        e.CreateRectangle(['NAME:RectangleParameters','IsCovered:=',True,'XStart:=',x,'YStart:=','('+y+')-tcWidth/2','ZStart:=','-0.762mm',
                           'Width:=','tcWidth','Height:=','0.797mm','WhichAxis:=','X'],attr(sheet,'vacuum',blue))
        b.AssignLumpedPort(['NAME:'+n,'Objects:=',[sheet],'DoDeembed:=',False,'RenormalizeAllTerminals:=',True,
            ['NAME:Modes',['NAME:Mode1','ModeNum:=',1,'UseIntLine:=',True,['NAME:IntLine','Start:=',pos([px,py,-.7445]),'End:=',pos([px,py,.0175])],
             'CharImp:=','Zpi','RenormImp:=','50ohm']],'Impedance:=','50ohm'])
        plane=points(sheet);close_to([min(p[1] for p in plane),max(p[1] for p in plane),min(p[2] for p in plane),max(p[2] for p in plane)],
                                     [py-dim['width']/2,py+dim['width']/2,-.762,.035])
        if any(abs(p[0]-px)>1e-7 for p in plane):raise ValueError('Reference plane')
        samples=[]
        for dy in [-.49*dim['width'],0,.49*dim['width']]:
            samples.append([face(nets[term['net']],[px,py+dy,.0175]),face('Ground',[px,py+dy,-.7445])])
        if len(set(tuple(v) for v in samples))!=1:raise ValueError('Incomplete contact '+n)
        contacts[n]=dict(signal_and_ground_faces=samples[0],area_each_mm2=.035*dim['width'],sheet_vertices=plane)
    objects=['Ground','Substrate',nets['Through'],nets['Coupled']]
    image('top',objects+sheets,'top');image('isometric',objects+sheets,'isometric')
    e.CreateRelativeCS(['NAME:RelativeCSParameters','Mode:=','Axis/Position','OriginX:=','tcLength/2','OriginY:=','0mm','OriginZ:=','0mm',
        'XAxisXvec:=','1mm','XAxisYvec:=','0mm','XAxisZvec:=','0mm','YAxisXvec:=','0mm','YAxisYvec:=','1mm','YAxisZvec:=','0mm'],['NAME:Attributes','Name:=','MidCore'])
    def wcs(n):e.SetWCS(['NAME:SetWCS Parameter','Working Coordinate System:=',n,'RegionDepCSOk:=',False])
    wcs('MidCore')
    e.Section(['NAME:Selections','Selections:=',','.join(objects),'NewPartsModelFlag:=','Model'],
              ['NAME:SectionToParameters','CreateNewObjects:=',True,'SectionPlane:=','YZ','SectionCrossObject:=',False])
    wcs('Global');cuts=sorted(set(e.GetObjectsInGroup('Sheets'))-set(sheets))
    section={n:points(n) for n in cuts}
    if len(cuts)<4 or any(abs(p[0]-dim['length']/2)>1e-7 for v in section.values() for p in v):raise ValueError('Section coordinates')
    image('section',cuts,'right');e.Delete(['NAME:Selections','Selections:=',','.join(cuts)])
    air_min=[-32,-32,-26];air_max=[dim['length']+32,dim['pitch']+32,26]
    box('Air',air_min,[air_max[i]-air_min[i] for i in range(3)],'vacuum','(180 207 219)');cut('Air',objects)
    outer=[]
    for axis in range(3):
        for val in (air_min[axis],air_max[axis]):
            p=[0,0,5];p[axis]=val;outer.append(face('Air',p))
    if len(set(outer))!=6:raise ValueError('Radiation faces')
    b.AssignRadiation(['NAME:Radiation','Faces:=',outer,'IsForPML:=',False])
    mesh=d.GetModule('MeshSetup')
    mesh.AssignLengthOp(['NAME:CoupledCopper','RefineInside:=',False,'Enabled:=',True,'Objects:=',[nets['Through'],nets['Coupled']],
        'RestrictElem:=',False,'NumMaxElem:=','1000','RestrictLength:=',True,'MaxLength:=','0.7mm'])
    a=d.GetModule('AnalysisSetup')
    a.InsertSetup('HfssDriven',['NAME:Setup1','SolveType:=','Single','Frequency:=','3.5GHz','MaxDeltaS:=',.02,'MaximumPasses:=',32,
        'MinimumPasses:=',1,'MinimumConvergedPasses:=',2,'PercentRefinement:=',30,'BasisOrder:=',1,'DrivenSolverType:=','Direct Solver','SaveAnyFields:=',True])
    for name,count,typ in [('Band',51,'Interpolating'),('Direct',3,'Discrete')]:
        args=['NAME:'+name,'IsEnabled:=',True,'RangeType:=','LinearCount','RangeStart:=','3.4GHz','RangeEnd:=','3.6GHz','RangeCount:=',count,'Type:=',typ,'SaveFields:=',False]
        if typ=='Interpolating':args+=['InterpTolerance:=',.2,'InterpMaxSolns:=',100,'EnforcePassivity:=',True,'PassivityErrorTolerance:=',.0001]
        a.InsertFrequencySweep('Setup1',args)
    target=file('tandem.aedt');pr.SaveAs(target,True);sol=d.GetModule('Solutions')
    if sorted(sol.GetAllSources())!=['P1','P2','P3','P4'] or not d.ValidateDesign(file('validation.log')):raise ValueError('HFSS design validation or port names')
    raw=open(target,'rb').read()
    tokens=["permittivity='3.66'","dielectric_loss_tangent='0.0037'","MaxDeltaS=0.02","MinimumConvergedPasses=2",
            "BoundType='Radiation'","RangeCount=51","RangeCount=3","MaxLength='0.7mm'","Type='Discrete'","Type='Interpolating'"]
    if any(t not in raw for t in tokens) or raw.count('UseIntLine=true')!=4 or raw.count("RenormImp='50ohm'")!=4:raise ValueError('Saved solve settings')
    hp=str(oDesktop.GetRegistryString('Desktop/ActiveDSOConfigurations/HFSS'))
    if hp!='RF35_Local55' or str(oDesktop.GetRegistryString('HFSS/RAMLimitPercent'))!='55' or 'RAMPercent=55' not in str(oDesktop.GetRegistryString('Desktop/DSOConfigurationsEx/HFSS/'+hp)):raise ValueError('RAM readback')
    shutil.copyfile(target,file('presolve.aedt'))
    readback=dict(bounds=bounds,contacts=contacts,dimensions_mm=dim,section=section,job_ram_percent=55,exterior_faces=outer,
                  source_sha256=sha(target),ports=sorted(sol.GetAllSources()),images={n:sha(file(n+'.png')) for n in ('top','isometric','section')},
                  checked_at=time.time(),settings_tokens=tokens)
    write('readback.json',readback)
    while not os.path.exists(file('visual_release.json')) and not os.path.exists(file('abort.flag')):time.sleep(1)
    if os.path.exists(file('abort.flag')):raise ValueError('Native visual review stopped the build')
    review=read('visual_release.json')
    if review['source_sha256']!=sha(target) or not review['passed'] or review['images']!=readback['images']:raise ValueError('Visual release differs')
    pinned(release);session.update(solve_start=time.time(),source_sha256=sha(target));write('progress.json',session)
    d.Analyze('Setup1');variation=str(d.GetNominalVariation())
    for n,dst in [('Band','native.s4p'),('Direct','direct.s4p')]:
        solution='Setup1 : '+n
        if variation.strip() not in [str(v).strip() for v in sol.GetAvailableVariations(solution)]:raise ValueError('Missing solution '+solution)
        sol.ExportNetworkData(variation,[solution],3,file(dst),['All'],True,50,'S',-1,0,15,False,True,False)
    d.ExportConvergence('Setup1',variation,file('solve.conv'));d.ExportProfile('Setup1',variation,file('solve.prof'));pr.Save()
    session.update(final_sha256=sha(target),solve_end=time.time())
except:
    session['errors'].append(traceback.format_exc())
finally:
    write('session.json',session)
    if 'pr' in globals() and pr:oDesktop.CloseProject(pr.GetName())

