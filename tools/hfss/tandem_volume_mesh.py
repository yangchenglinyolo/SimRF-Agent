# -*- coding: ascii -*-
"""Export the volume connectivity of each physical solid from an unmodified stored solution."""
import os,json,traceback,ScriptEnv
folder=os.environ['COMMON_GEOMETRY_DIR'];at=lambda n:os.path.join(folder,n)
q=json.load(open(at('request.json')));rec={'errors':[],'objects':{}}
try:
    ScriptEnv.Initialize('Ansoft.ElectronicsDesktop')
    p=oDesktop.OpenProject(at('copy.aedt'));d=p.SetActiveDesign('Tandem');e=d.SetActiveEditor('3D Modeler')
    fr=d.GetModule('FieldsReporter');s=d.GetModule('Solutions')
    lab=q['setup']+' : Direct'
    s.ExportNetworkData(str(d.GetNominalVariation()),[lab],3,at('paired.s2p'),['All'],True,50,'S',-1,0,15,False,True,False)
    for name in e.GetObjectsInGroup('Solids'):
        tag='Mesh_'+name
        fr.CreateFieldPlot(['NAME:'+tag,'SolutionName:=',q['setup']+' : LastAdaptive','UserSpecifyName:=',True,'UserSpecifyFolder:=',True,
            'QuantityName:=','Mesh','PlotFolder:=','CommonMesh','IntrinsicVar:=',"Freq='3.4GHz' Phase='0deg' ",
            'StreamlinePlot:=',False,'AdjacentSidePlot:=',False,'FullModelPlot:=',False,'PlotGeomInfo:=',[1,'Volume','ObjList',1,name],
            'FilterBoxes:=',[0],['NAME:PlotOnVolumeSettings','PlotIsoSurface:=',False,'PointSize:=',1,'Refinement:=',0,'CloudSpacing:=',.5,
            'CloudMinSpacing:=',-1,'CloudMaxSpacing:=',-1,['NAME:Arrow3DSpacingSettings','ArrowUniform:=',True,'ArrowSpacing:=',0,'MinArrowSpacing:=',0,'MaxArrowSpacing:=',0]],
            'EnableGaussianSmoothing:=',False,'SurfaceOnly:=',False],'Field')
        fname=at(name+'.aedtplt');fr.ExportFieldPlot(tag,False,fname)
        if not os.path.isfile(fname) or os.path.getsize(fname)<100:raise ValueError('No native mesh for '+name)
        rec['objects'][name]=os.path.getsize(fname);fr.DeleteFieldPlot([tag])
except:rec['errors'].append(traceback.format_exc())
finally:
    with open(at('mesh.json'),'w') as f:json.dump(rec,f,indent=2)
    if 'p' in globals() and p:oDesktop.CloseProject(p.GetName())
