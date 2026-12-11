# -*- coding: ascii -*-
"""Read stored discrete fields from a disposable full-board copy under a one-watt P1 drive."""
import json, os, traceback, ScriptEnv
root=os.environ['TANDEM_POWER_FIELDS']
at=lambda name:os.path.join(root,name)
freqs=(3400,3500,3600)
record=dict(solution='Setup1 : Direct',drive_w=[1,0],ref_ohm=50,mhz=freqs,integrals={},errors=[])
try:
    ScriptEnv.Initialize('Ansoft.ElectronicsDesktop')
    pr=oDesktop.OpenProject(at('loaded.aedt'))
    d=pr.SetActiveDesign('Tandem');ed=d.SetActiveEditor('3D Modeler')
    sol=d.GetModule('Solutions');fr=d.GetModule('FieldsReporter')
    if list(sol.GetAllSources())!=['P1','P2']:raise ValueError('External ports')
    sel=record['solution'];v=str(d.GetNominalVariation())
    sol.ExportNetworkData(v,[sel],3,at('paired.s2p'),['All'],True,50,'S',-1,0,15,False,True,False)
    sol.EditSources([['IncludePortPostProcessing:=',True,'SpecifySystemPower:=',False],
        ['Name:=','P1:1','Magnitude:=','1W','Phase:=','0deg'],['Name:=','P2:1','Magnitude:=','0W','Phase:=','0deg']])
    solid=list(ed.GetObjectsInGroup('Solids'));sheet=list(ed.GetObjectsInGroup('Sheets'))
    obj=[n for n in solid if n!='Air']+[n for n in sheet if n not in ('P1_sheet','P2_sheet')]
    if len(obj)!=14:raise ValueError(('Unexpected physical objects',obj))
    for n in obj:
        record['integrals'][n]=[]
        for mhz in freqs:
            fr.CalcStack('clear')
            fr.CopyNamedExprToStack('Volume_Loss_Density' if n=='Substrate' else 'Surface_Loss_Density')
            if n=='Substrate':fr.EnterVol(n)
            else:fr.EnterSurf(n)
            fr.CalcOp('Integrate')
            dest=at(n+'_'+str(mhz)+'.fld')
            fr.CalculatorWrite(dest,['Solution:=',sel],['Freq:=',str(mhz)+'MHz','Phase:=','0deg'])
            with open(dest) as fi:record['integrals'][n].append(float(fi.readlines()[-1].strip()))
    d.GetModule('RadField').InsertInfiniteSphereSetup(['NAME:PowerSphere','UseCustomRadiationSurface:=',False,'ThetaStart:=','0deg','ThetaStop:=','180deg','ThetaStep:=','2deg','PhiStart:=','0deg','PhiStop:=','360deg','PhiStep:=','2deg','UseLocalCS:=',False])
    expr=['IncidentPower','AcceptedPower','RadiatedPower']
    report=d.GetModule('ReportSetup').GetSolutionDataPerVariation('Antenna Parameters',sel,['Context:=','PowerSphere'],['Freq:=',['All']],expr)[0]
    record['radiation']=dict(frequency=list(report.GetSweepValues('Freq',False)),unit=report.GetSweepUnits('Freq'),values=dict((n,list(report.GetRealDataValues(n,True))) for n in expr))
except:
    record['errors'].append(traceback.format_exc())
finally:
    with open(at('fields.json'),'w') as out:json.dump(record,out,indent=2)
    if 'pr' in globals() and pr:oDesktop.CloseProject(pr.GetName())
