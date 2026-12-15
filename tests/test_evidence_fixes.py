"""Regression tests for false acceptance, solver input drift and evidence loss."""
import hashlib
import base64
import importlib.util
import json
import math
import sys
import tempfile
import subprocess
import shutil
import os
import tarfile
import zipfile
import io
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'closure_20261027/srf16'),str(ROOT/'tools/hfss')]
from tools.hfss.hfss_evidence import require_convergence, read_snp, acceptance_data
from tools.agent import design
from tools.hfss import build_wilkinson


def load_a1():
    spec=importlib.util.spec_from_file_location('test_a1_evidence',ROOT/'closure_20261027/antenna/a1_element.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module._plot_results=lambda *a,**k:None
    return module


class EvidenceFixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a1=load_a1()

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.run=Path(self.temp.name)

    def write(self,name,data):
        (self.run/name).write_text(json.dumps(data,ensure_ascii=False),encoding='utf-8')

    def fixture(self):
        a1=self.a1
        raw=(ROOT/'closure_20261027/antenna/a1_element/r1/a1_element_task_card.json').read_bytes()
        (self.run/'a1_element_task_card.json').write_bytes(raw)
        card=json.loads(raw.decode('utf-8'))
        digest=hashlib.sha256(raw).hexdigest()
        geo={}
        self.write('design_variables.json',{'revision':'r1','geometry':geo,'task_card':card,
            'task_card_sha256':digest,'limits':card['limits'],
            'vcc':{'decision':'approve','task_card_sha256':digest,'geometry_hash':a1._geometry_hash(geo)},
            'conductor':{'conductor_model':'solid_copper','fed_object_type':'solid','fed_rel_error':0,'port_sheet_count':2}})
        summary={k:True for k in ('solved','setup_solved_flag','sweep_solved','acceptance_solved','farfield_solved')}
        summary['task_card_sha256']=digest
        (self.run/'convergence.prop').write_text('Target : 0.02\nCurrent : 0.01\nTarget Consecutive Passes : 2\nCurrent Consecutive Passes : 2\nConverged : Yes\n')
        for name,start,step,count,key in (
            ('a1_element.s1p',2.5,.01,201,'touchstone_sha256'),
            ('a1_element_acceptance.s1p',3.325,.007,51,'acceptance_touchstone_sha256')):
            (self.run/name).write_text('# GHz S RI R 50\n'+'\n'.join(f'{start+i*step:.12f} 0.1 0' for i in range(count)))
            summary[key]=hashlib.sha256((self.run/name).read_bytes()).hexdigest()
        summary['far_field']={}
        for freq in a1.AR_FREQS:
            path=self.run/f'far_field_{freq}.csv'
            path.write_text('Theta [deg],GainRHCP [dB],GainLHCP [dB],GainTotal [dB]\n'+'\n'.join(f'{theta},10,-20,{-0.5*abs(theta-90)}' for theta in range(0,181,5)))
            summary['far_field'][freq]={'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
        self.write('run_summary.json',summary)

    def rehash(self):
        summary=json.loads((self.run/'run_summary.json').read_text())
        for key,name in [('touchstone_sha256','a1_element.s1p'),('acceptance_touchstone_sha256','a1_element_acceptance.s1p')]:
            summary[key]=hashlib.sha256((self.run/name).read_bytes()).hexdigest()
        for freq in self.a1.AR_FREQS:
            summary['far_field'][freq]['sha256']=hashlib.sha256((self.run/f'far_field_{freq}.csv').read_bytes()).hexdigest()
        self.write('run_summary.json',summary)

    def test_complete_evidence_passes_and_hpbw_uses_actual_angles(self):
        self.fixture()
        result=self.a1.evaluate(self.run)
        self.assertEqual(result['status'],'VALID_PASS',result.get('reason'))
        self.assertAlmostEqual(result['diagnostics']['hpbw_deg'],12)

    def test_converged_no_and_one_pass_are_invalid(self):
        self.fixture()
        for text in ('Target : .02\nTarget Consecutive Passes : 2\nCurrent Consecutive Passes : 0\nConverged : No',
                     'Target : .02\nTarget Consecutive Passes : 1\nCurrent Consecutive Passes : 1\nConverged : Yes'):
            (self.run/'convergence.prop').write_text(text)
            self.assertEqual(self.a1.evaluate(self.run)['status'],'INVALID')

    def test_linear_power_gain_does_not_false_pass(self):
        self.fixture()
        for freq in self.a1.AR_FREQS:
            (self.run/f'far_field_{freq}.csv').write_text('Theta [deg],GainRHCP [],GainLHCP [],GainTotal []\n'+'\n'.join(f'{theta},100,10,110' for theta in range(0,181,5)))
        self.rehash()
        result=self.a1.evaluate(self.run)
        self.assertEqual(result['status'],'VALID_FAIL')
        self.assertAlmostEqual(result['ar_boresight_db']['3.5GHz'],5.688391733857286)

    def test_unknown_gain_unit_rejected(self):
        self.fixture()
        path=self.run/'far_field_3.5GHz.csv'
        path.write_text(path.read_text().replace('[dB]','[mystery]'))
        self.rehash()
        self.assertEqual(self.a1.evaluate(self.run)['status'],'INVALID')

    def test_missing_boresight_rejected(self):
        self.fixture()
        path=self.run/'far_field_3.5GHz.csv'
        path.write_text(path.read_text().replace('0,10,-20,-45.0\n',''))
        self.rehash()
        self.assertEqual(self.a1.evaluate(self.run)['status'],'INVALID')

    def test_wrong_impedance_and_missing_frequency_rejected(self):
        self.fixture()
        path=self.run/'a1_element_acceptance.s1p'
        original=path.read_text()
        for bad in (original.replace('R 50','R 75'),'# GHz S RI R 50\n3 0.1 0\n'):
            path.write_text(bad)
            self.rehash()
            self.assertEqual(self.a1.evaluate(self.run)['status'],'INVALID')

    def test_invalid_overwrites_old_pass(self):
        self.fixture()
        self.assertEqual(self.a1.evaluate(self.run)['status'],'VALID_PASS')
        (self.run/'design_variables.json').write_text('{broken')
        self.assertEqual(self.a1.evaluate(self.run)['status'],'INVALID')
        stored=json.loads((self.run/'evaluation.json').read_text(encoding='utf-8'))
        self.assertEqual(stored['status'],'INVALID')

    def test_changed_task_limits_rejected(self):
        self.fixture()
        path=self.run/'design_variables.json'
        data=json.loads(path.read_text(encoding='utf-8'))
        data['limits']['boresight_ar_db_max']=100
        self.write(path.name,data)
        self.assertEqual(self.a1.evaluate(self.run)['status'],'INVALID')

    def test_nonfinite_far_field_rejected(self):
        self.fixture()
        path=self.run/'far_field_3.5GHz.csv'
        path.write_text(path.read_text().replace('10,-20','nan,-20'))
        self.rehash()
        self.assertEqual(self.a1.evaluate(self.run)['status'],'INVALID')

    def test_mutated_data_hash_rejected(self):
        self.fixture()
        path=self.run/'a1_element_acceptance.s1p'
        path.write_text(path.read_text().replace('0.1 0','0.2 0'))
        self.assertEqual(self.a1.evaluate(self.run)['status'],'INVALID')

    def test_all_geometry_fields_checked(self):
        for patch in ({'ysep_mm':float('nan')},{'board_y_mm':[10,-10]},
                      {'input_len_mm':25},{'board_x_mm':[1,33]},{'ysep_mm':.1}):
            with self.subTest(patch=patch),self.assertRaises(ValueError):
                design.derive_layout(patch)

    def test_new_widths_use_manufacturing_grid(self):
        for width in (.907,1.668):
            with self.assertRaises(ValueError):design.derive_layout({'w70_mm':width})
        self.assertEqual(design.default_params()['w70_mm'],.9)

    def test_builder_consumes_full_geometry_and_hash(self):
        params=design.default_params()
        params.update(ysep_mm=5,input_len_mm=9,board_x_mm=[-6,35])
        layout,spec=build_wilkinson.prepare(design.hfss_overrides(params))
        self.assertEqual(layout['params'],params)
        self.assertEqual(layout['tee_x_mm'],9)
        self.assertEqual(layout['ports'][1]['y'],5)
        with self.assertRaises(ValueError):
            build_wilkinson.prepare({**design.hfss_overrides(params),'design_hash':'wrong'})

    def test_touchstone_nonreciprocal_two_port_order(self):
        path=self.run/'asymmetric.s2p'
        path.write_text('# GHz S RI R 50\n1 0 0 2 0 3 0 0 0\n')
        _,s,_=read_snp(path,2)
        self.assertEqual(s[0][1][0],2)
        self.assertEqual(s[0][0][1],3)

    def test_last_convergence_block_controls_verdict(self):
        self.fixture()
        path=self.run/'convergence.prop'
        path.write_text(path.read_text()+'\nTarget : .02\nTarget Consecutive Passes : 2\nCurrent Consecutive Passes : 0\nConverged : No\n')
        with self.assertRaises(ValueError):require_convergence(path)

    def test_independent_checker_rejects_unconverged(self):
        from tools.hfss.independent_evidence import load_acceptance
        self.fixture()
        (self.run/'convergence.prop').write_text('Target : .02\nTarget Consecutive Passes : 2\nCurrent Consecutive Passes : 0\nConverged : No')
        with self.assertRaisesRegex(ValueError,'convergence'):
            load_acceptance(self.run,'x',4,lambda path:None,['P1','P2','P3','P4'])

    def test_invalid_modification_rate_has_common_denominator(self):
        from tools.agent.benchmark_summary import aggregate
        rows=[]
        for i in range(3):
            rows.append({'status':'FAIL','evaluation_status':'FAIL','autonomous':True,
                'parameter_change_count':int(i==2),'invalid_action_events':int(i<2),
                'used_budget':{'ads':1,'hfss':0},'trace':{'trace_complete':True},'vcc':{'decision_sources':{}}})
        self.assertAlmostEqual(aggregate(rows)['rates']['invalid_modification_rate'],2/3,places=6)

    def test_solid_copper_and_two_pass_setup(self):
        from tools.hfss.hfss_common import assign_conductor,configure_setup
        obj=SimpleNamespace(object_type='Solid',material_name='vacuum',solve_inside=True)
        app=SimpleNamespace(modeler={'Trace':obj},create_setup=lambda **k:k,create_linear_count_sweep=lambda **k:k)
        record={}
        assign_conductor(app,['Trace'],record)
        self.assertEqual(obj.material_name,'copper')
        self.assertFalse(obj.solve_inside)
        self.assertEqual(configure_setup(app)[0]['MinimumConvergedPasses'],2)

    def test_native_results_are_published_and_cannot_be_mixed(self):
        from tools.hfss.hfss_common import publish_artifacts
        source=self.run/'source';dest=self.run/'dest'
        source.mkdir()
        (source/'x.aedt').write_text('project')
        results=source/'x.aedtresults';results.mkdir()
        (results/'fields.bin').write_bytes(b'fields')
        (results/'session.semaphore').write_text('transient process lock')
        publish_artifacts(source,dest,'x','x.s1p')
        self.assertEqual((dest/'x.aedtresults/fields.bin').read_bytes(),b'fields')
        self.assertFalse((dest/'x.aedtresults/session.semaphore').exists())
        publish_artifacts(source,dest,'x','x.s1p')
        (results/'fields.bin').write_bytes(b'other run')
        with self.assertRaises(FileExistsError):publish_artifacts(source,dest,'x','x.s1p')
        self.assertEqual((dest/'x.aedtresults/fields.bin').read_bytes(),b'fields')

    def test_archive_rejects_windows_traversal(self):
        spec=importlib.util.spec_from_file_location('audit_fetch_test',ROOT/'hub/tools/fetch_hub.py')
        fetch=importlib.util.module_from_spec(spec);spec.loader.exec_module(fetch)
        for member in ('repo/safe\\..\\..\\escaped','repo/C:/escaped','repo//escaped'):
            archive=self.run/'malicious.tar.gz'
            with tarfile.open(archive,'w:gz') as tf:
                info=tarfile.TarInfo(member);info.size=1
                tf.addfile(info,io.BytesIO(b'x'))
            with self.assertRaises(ValueError):fetch.extract(archive,self.run/'extract',None)
        self.assertFalse((self.run/'escaped').exists())

    def launcher_fixture(self,code=0):
        """Complete synthetic frozen inputs; never import or launch AEDT."""
        bundle=self.run/'bundle';bundle.mkdir()
        source=ROOT/'server_bundle_20261028'
        launch_files=('verify_bundle.py','run_a1_element.ps1','run_a1_element.sh')
        if source.is_dir():
            for name in launch_files:
                shutil.copy2(source/name,bundle/name)
        else:
            with zipfile.ZipFile(source.with_suffix('.zip')) as archive:
                for name in launch_files:
                    (bundle/name).write_bytes(archive.read(f'{source.name}/{name}'))
        solver=bundle/'repo/closure_20261027/antenna/a1_element.py'
        solver.parent.mkdir(parents=True)
        seed=solver.parent/'a1_element/r1';seed.mkdir(parents=True)
        preview=base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+j6l8AAAAASUVORK5CYII=')
        card=json.dumps({'task':'launcher-test-only','revision':'r1','evidence_kind':'synthetic'},sort_keys=True).encode()
        decision=json.dumps({'decision':'approve','decision_source':'synthetic_test_fixture',
            'preview_sha256':hashlib.sha256(preview).hexdigest(),
            'task_card_sha256':hashlib.sha256(card).hexdigest()},sort_keys=True).encode()
        inputs={'a1_element_r1_preview.png':preview,'a1_element_task_card.json':card,'vcc_decision.json':decision}
        for name,data in inputs.items():(seed/name).write_bytes(data)
        expected={name:hashlib.sha256(data).hexdigest() for name,data in inputs.items()}
        solver.write_text(
            'import hashlib,sys\nfrom pathlib import Path\n'
            'args=sys.argv[1:]\n'
            'work=Path(args[args.index("--native-root")+1])\n'
            'dest=Path(args[args.index("--deliv-root")+1])/"r1"\n'
            f'expected={expected!r}\n'
            'assert "--solve" in args and "--skip-preview" in args\n'
            'assert all(hashlib.sha256((dest/name).read_bytes()).hexdigest()==digest for name,digest in expected.items())\n'
            '(work/"solver_started.txt").write_text("synthetic solver reached")\n'
            f'print("solver fixture");raise SystemExit({code})\n',encoding='utf-8')
        packaged=[solver]+[seed/name for name in inputs]
        (bundle/'CHECKSUMS.sha256').write_text(''.join(
            hashlib.sha256(path.read_bytes()).hexdigest()+'  '+path.relative_to(bundle).as_posix()+'\n'
            for path in packaged),encoding='utf-8')
        return bundle,solver,seed,inputs

    def launcher_commands(self,bundle,work):
        sh=Path('C:/Users/admin/.cache/codex-runtimes/codex-primary-runtime/dependencies/native/git/usr/bin/sh.exe')
        shell_commands=[]
        powershell=shutil.which('powershell.exe') or shutil.which('pwsh')
        if powershell:
            shell_commands.append([powershell,'-NoProfile','-ExecutionPolicy','Bypass','-File',str(bundle/'run_a1_element.ps1'),'-Work',str(work/'powershell'),'-Python',sys.executable])
        if not sh.exists() and shutil.which('sh'):sh=Path(shutil.which('sh'))
        if sh.exists():shell_commands.append([str(sh),str(bundle/'run_a1_element.sh'),str(work/'sh')])
        if not shell_commands:self.skipTest('no PowerShell or POSIX sh available')
        environment={**os.environ,'RFDESIGNBENCH_PYTHON':sys.executable,
                     'PATH':str(sh.parent)+os.pathsep+os.environ.get('PATH','')}
        return shell_commands,environment

    def test_launchers_return_python_exit_code(self):
        # Include mandatory preview/card/VCC files, not just the fake solver.
        # Isolated destinations ensure every shell actually seeds its own work.
        bundle,solver,seed,inputs=self.launcher_fixture()
        for code in (7,0):
            text=solver.read_text(encoding='utf-8')
            solver.write_text(text.rsplit('raise SystemExit(',1)[0]+f'raise SystemExit({code})\n',encoding='utf-8')
            manifest=bundle/'CHECKSUMS.sha256'
            lines=manifest.read_text(encoding='utf-8').splitlines()
            lines[0]=hashlib.sha256(solver.read_bytes()).hexdigest()+'  '+solver.relative_to(bundle).as_posix()
            manifest.write_text('\n'.join(lines)+'\n',encoding='utf-8')
            work=self.run/f'work_{code}'
            shell_commands,environment=self.launcher_commands(bundle,work)
            for command in shell_commands:
                with self.subTest(code=code,shell=command[0]):
                    result=subprocess.run(command,capture_output=True,text=True,env=environment,timeout=30)
                    self.assertEqual(result.returncode,code,result.stdout+result.stderr)
                    dest=work/('powershell' if '-File' in command else 'sh')
                    self.assertTrue((dest/'solver_started.txt').is_file())
                    self.assertIn('solver fixture',result.stdout)
                    for name,data in inputs.items():
                        self.assertEqual((dest/'outputs/r1'/name).read_bytes(),data)

    def test_launchers_reject_missing_or_tampered_frozen_inputs_before_solver(self):
        bundle,solver,seed,inputs=self.launcher_fixture()
        preview=seed/'a1_element_r1_preview.png'
        for damage in ('missing','tampered'):
            if damage=='missing':preview.unlink()
            else:preview.write_bytes(b'tampered preview')
            commands,environment=self.launcher_commands(bundle,self.run/damage)
            for command in commands:
                with self.subTest(damage=damage,shell=command[0]):
                    result=subprocess.run(command,capture_output=True,text=True,env=environment,timeout=30)
                    self.assertNotEqual(result.returncode,0,result.stdout+result.stderr)
                    dest=self.run/damage/('powershell' if '-File' in command else 'sh')
                    self.assertFalse((dest/'solver_started.txt').exists())
                    message='Missing/unsafe input' if damage=='missing' else 'Checksum mismatch'
                    self.assertIn(message,result.stdout+result.stderr)

    def test_acceptance_sweep_overrides_duplicate_wide_frequency(self):
        names=['P1','P2','P3','P4']
        for suffix,start,step,count,amplitude in [('',2.5,.01,201,.1),('_acceptance',3.325,.007,51,.2)]:
            rows=[]
            for i in range(count):
                matrix=' '.join(f'{amplitude if r==c else 0} 0' for r in range(4) for c in range(4))
                rows.append(f'{start+step*i:.12f} '+matrix)
            (self.run/f'x{suffix}.s4p').write_text('# GHz S RI R 50\n'+''.join(f'! Port[{i+1}] = {name}\n' for i,name in enumerate(names))+'\n'.join(rows))
        self.write('run_summary.json',{k:True for k in ('solved','setup_solved_flag','sweep_solved','acceptance_solved')})
        (self.run/'convergence.prop').write_text('Target : .02\nTarget Consecutive Passes : 2\nCurrent Consecutive Passes : 2\nConverged : Yes\n')
        freq,matrix=acceptance_data(self.run,'x',4)
        i=min(range(len(freq)),key=lambda i:abs(freq[i]-3.5))
        self.assertAlmostEqual(matrix[i,0,0].real,.2)
        # Corrupt the discrete sweep: wide data must never substitute for it.
        (self.run/'x_acceptance.s4p').write_text('# GHz S RI R 50\n')
        with self.assertRaises(ValueError):acceptance_data(self.run,'x',4)


if __name__=='__main__':unittest.main()
