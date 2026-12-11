# -*- coding: ascii -*-
"""Read the real Poynting vector at registered quadrature points in the stored high-command solution."""
import json, os, traceback, ScriptEnv
folder=os.environ['TANDEM_FLUX']
at=lambda n:os.path.join(folder,n)
rec=dict(errors=[],drive_w=[1,0],frequency_mhz=3600,solution='Setup1 : Direct')
try:
    ScriptEnv.Initialize('Ansoft.ElectronicsDesktop')
    pr=oDesktop.OpenProject(os.path.join(os.path.dirname(folder),'power_fields','loaded.aedt'))
    d=pr.SetActiveDesign('Tandem');s=d.GetModule('Solutions');fr=d.GetModule('FieldsReporter')
    if list(s.GetAllSources())!=['P1','P2']:raise ValueError('Port order')
    s.EditSources([['IncludePortPostProcessing:=',True,'SpecifySystemPower:=',False],['Name:=','P1:1','Magnitude:=','1W','Phase:=','0deg'],['Name:=','P2:1','Magnitude:=','0W','Phase:=','0deg']])
    s.ExportNetworkData(str(d.GetNominalVariation()),[rec['solution']],3,at('paired.s2p'),['All'],True,50,'S',-1,0,15,False,True,False)
    fr.CalcStack('clear');fr.EnterQty('Poynting');fr.CalcOp('Real')
    fr.ExportToFile(at('flux.fld'),at('samples.pts'),rec['solution'],['Freq:=','3600MHz','Phase:=','0deg'],
        ['NAME:ExportOption','IncludePtInOutput:=',True,'RefCSName:=','Global','PtInSI:=',True,'FieldInRefCS:=',False])
    if not os.path.isfile(at('flux.fld')):raise ValueError('No exported field')
except:rec['errors'].append(traceback.format_exc())
finally:
    with open(at('export.json'),'w') as f:json.dump(rec,f,indent=2)
    if 'pr' in globals() and pr:oDesktop.CloseProject(pr.GetName())
