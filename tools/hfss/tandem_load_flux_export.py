# -*- coding: ascii -*-
"""Export real Poynting vectors from existing direct field solutions. AEDT IronPython."""
import json,os,traceback,ScriptEnv

folder=os.environ['LOAD_FLUX_FOLDER']
at=lambda name:os.path.join(folder,name)
spec=json.load(open(at('protocol.json')))
record=dict(errors=[],completed_mhz=[],drive_w=[1,0],reference_ohm=50,solution=spec['solution'])
try:
    ScriptEnv.Initialize('Ansoft.ElectronicsDesktop')
    pr=oDesktop.OpenProject(spec['field_model'])
    d=pr.SetActiveDesign('Tandem')
    sol=d.GetModule('Solutions'); fr=d.GetModule('FieldsReporter')
    if list(sol.GetAllSources())!=['P1','P2']:
        raise ValueError('Unexpected terminal order')
    sol.EditSources([['IncludePortPostProcessing:=',True,'SpecifySystemPower:=',False],
        ['Name:=','P1:1','Magnitude:=','1W','Phase:=','0deg'],['Name:=','P2:1','Magnitude:=','0W','Phase:=','0deg']])
    sol.ExportNetworkData(str(d.GetNominalVariation()),[spec['solution']],3,at('paired.s2p'),['All'],True,50,'S',-1,0,15,False,True,False)
    for mhz in spec['mhz']:
        path=at('flux_%d.fld'%mhz)
        fr.CalcStack('clear');fr.EnterQty('Poynting');fr.CalcOp('Real')
        fr.ExportToFile(path,at('samples.pts'),spec['solution'],['Freq:=',str(mhz)+'MHz','Phase:=','0deg'],
            ['NAME:ExportOption','IncludePtInOutput:=',True,'RefCSName:=','Global','PtInSI:=',True,'FieldInRefCS:=',False])
        if not os.path.isfile(path):
            raise ValueError('Missing field at '+str(mhz))
        record['completed_mhz'].append(mhz)
except:
    record['errors'].append(traceback.format_exc())
finally:
    with open(at('field_session.json'),'w') as f:
        json.dump(record,f,indent=2)
    if 'pr' in globals() and pr:
        oDesktop.CloseProject(pr.GetName())
