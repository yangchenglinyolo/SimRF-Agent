# -*- coding: ascii -*-
"""Export the four A-branch voltages and both external port fields for each reciprocal drive."""
import json, os, traceback, ScriptEnv
root=os.environ['TANDEM_TERMINALS']
solution='Setup1 : Direct'
freqs=[3400,3500,3600]
sheets=['ALoad0A0','ALoad0A1','ALoad1A0','ALoad1A1']
rec=dict(solution=solution,mhz=freqs,drive_ports=[1,2],incident_w=1,phase_deg=0,ref_ohm=50,exports=[],faces={})
def export_field(label,expr,ids,mhz,drive):
    name='%s_%s_D%d_F%d'%(label,expr,drive,mhz)
    fr.CreateFieldPlot(['NAME:'+name,'SolutionName:=',solution,'UserSpecifyName:=',True,'UserSpecifyFolder:=',True,
        'QuantityName:=',expr,'PlotFolder:=','TerminalAudit','IntrinsicVar:=',"Freq='%dMHz' Phase='0deg' "%mhz,
        'StreamlinePlot:=',False,'AdjacentSidePlot:=',False,'FullModelPlot:=',False,'PlotGeomInfo:=',[1,'Surface','FacesList',len(ids)]+ids,
        'FilterBoxes:=',[0],['NAME:PlotOnSurfaceSettings','Filled:=',False,'IsoValType:=','Tone','AddGrid:=',False,'MapTransparency:=',True,
        'Refinement:=',0,'Transparency:=',0,'SmoothingLevel:=',0,'ShadingType:=',0,['NAME:Arrow3DSpacingSettings','ArrowUniform:=',True,
        'ArrowSpacing:=',0,'MinArrowSpacing:=',0,'MaxArrowSpacing:=',0],'GridColor:=',[255,255,255]],'EnableGaussianSmoothing:=',False,'SurfaceOnly:=',True],'Field')
    fname=name+'.aedtplt'
    fr.ExportFieldPlot(name,False,os.path.join(root,fname))
    if os.path.getsize(os.path.join(root,fname))<200:raise ValueError(fname)
    fr.DeleteFieldPlot([name]);rec['exports'].append(fname)
try:
    ScriptEnv.Initialize('Ansoft.ElectronicsDesktop')
    pr=oDesktop.OpenProject(os.path.join(root,'loaded.aedt'))
    des=pr.SetActiveDesign('Tandem')
    ed=des.SetActiveEditor('3D Modeler');sol=des.GetModule('Solutions');fr=des.GetModule('FieldsReporter')
    nominal=str(des.GetNominalVariation())
    if nominal.strip() not in [str(v).strip() for v in sol.GetAvailableVariations(solution)]:raise ValueError('Sweep not available')
    rec['source_ports']=list(sol.GetAllSources())
    if rec['source_ports']!=['P1','P2']:raise ValueError('Port order')
    sol.ExportNetworkData(nominal,[solution],3,os.path.join(root,'paired.s2p'),['All'],True,50,'S',-1,0,15,False,True,False)
    for label,names in [('Sheets',sheets),('Ports',['P1_sheet','P2_sheet'])]:
        rec['faces'][label]=[str(f) for n in names for f in ed.GetFaceIDs(n)]
        if len(names)!=len(set(rec['faces'][label])):raise ValueError('Expected one face per sheet')
    for axis in 'XZ':
        for part in ['Real','Imag']:
            fr.CalcStack('clear');fr.EnterQty('E');fr.CalcOp('Scalar'+axis);fr.CalcOp(part);fr.AddNamedExpression('E'+axis+part,'Fields')
    for drive in [1,2]:
        sources=[['IncludePortPostProcessing:=',True,'SpecifySystemPower:=',False]]
        for port in [1,2]:sources.append(['Name:=','P%d:1'%port,'Magnitude:=','1W' if port==drive else '0W','Phase:=','0deg'])
        sol.EditSources(sources)
        for mhz in freqs:
            for label,axis in [('Sheets','X'),('Ports','Z')]:
                for part in ['Real','Imag']:export_field(label,'E'+axis+part,rec['faces'][label],mhz,drive)
    rec['finished']=True
except:
    rec['error']=traceback.format_exc()
finally:
    with open(os.path.join(root,'fields.json'),'w') as fd:json.dump(rec,fd,indent=2)
    if 'pr' in globals() and pr:oDesktop.CloseProject(pr.GetName())

