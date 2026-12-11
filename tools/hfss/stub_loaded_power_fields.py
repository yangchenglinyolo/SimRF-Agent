# -*- coding: ascii -*-
"""Read radiation and material losses for matched and loaded excitations of stored stub solutions."""
import json
import os
import traceback
import ScriptEnv

folder = os.environ['STUB_POWER_COPY']
out = os.path.join(folder,'power')
solution = 'Setup1 : LastAdaptive'
result = dict(solution=solution, drives={}, errors=[])
try:
    ScriptEnv.Initialize('Ansoft.ElectronicsDesktop')
    config = json.loads(open(os.path.join(folder,'original.json'),'rb').read().decode('utf-8-sig'))
    project = oDesktop.OpenProject(os.path.join(folder,config['filename']))
    design = project.SetActiveDesign('Stub_2400MHz')
    sol = design.GetModule('Solutions')
    fields = design.GetModule('FieldsReporter')
    reports = design.GetModule('ReportSetup')
    if sorted(sol.GetAllSources()) != ['P1','P2']:
        raise ValueError('Unexpected external modes')
    excitation = json.load(open(os.path.join(folder,'native','export.json')))
    for step in (5,2):
        design.GetModule('RadField').InsertInfiniteSphereSetup(['NAME:PowerSphere'+str(step),
            'UseCustomRadiationSurface:=',False,'ThetaStart:=','0deg','ThetaStop:=','180deg','ThetaStep:=',str(step)+'deg',
            'PhiStart:=','0deg','PhiStop:=','360deg','PhiStep:=',str(step)+'deg','UseLocalCS:=',False])
    for name in ('basis1','loaded'):
        sol.EditSources(excitation[name])
        row=dict(source=excitation[name],loss={},sphere={})
        result['drives'][name]=row
        for body,quantity in [('Substrate','Volume_Loss_Density'),('Ground','Surface_Loss_Density'),('MainLine','Surface_Loss_Density')]:
            fields.CalcStack('clear')
            fields.CopyNamedExprToStack(quantity)
            if body=='Substrate': fields.EnterVol(body)
            else: fields.EnterSurf(body)
            fields.CalcOp('Integrate')
            dst=os.path.join(out,name+'_'+body+'.fld')
            fields.CalculatorWrite(dst,['Solution:=',solution],['Freq:=','2.4GHz','Phase:=','0deg'])
            row['loss'][body]=float(open(dst).readlines()[-1].strip())
        for step in (5,2):
            quantities=['IncidentPower','AcceptedPower','RadiatedPower']
            data=reports.GetSolutionDataPerVariation('Antenna Parameters',solution,
                ['Context:=','PowerSphere'+str(step)],['Freq:=',['All']],quantities)[0]
            row['sphere'][str(step)]=dict(frequency=list(data.GetSweepValues('Freq',False)),unit=data.GetSweepUnits('Freq'),
                watts=dict((q,list(data.GetRealDataValues(q,True))) for q in quantities))
except:
    result['errors'].append(traceback.format_exc())
finally:
    with open(os.path.join(out,'field_power.json'),'w') as f:
        json.dump(result,f,indent=2)
    if 'project' in globals() and project:
        oDesktop.CloseProject(project.GetName())
