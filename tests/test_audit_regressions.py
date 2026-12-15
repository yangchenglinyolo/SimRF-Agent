"""审核回归：非互易端口序、损坏 ADS 输出、多路功分最差端口。"""
import sys, math, unittest, copy, tempfile, os, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from emdesignarena.touchstone import read_touchstone
from emdesignarena.metrics import MetricError, Dataset, SPoint, evaluate_power_divider, Status
from tools.ads.ads_env import _validate
from tools.manufacturing.dfm import _evaluate_numeric

class AuditRegressions(unittest.TestCase):
    def test_asymmetric_two_and_five_port_order(self):
        for n in (2,3,4,5):
            values=[complex(i+1,j+1) for i in range(n) for j in range(n)]
            order=[values[i*n+j] for j in range(n) for i in range(n)] if n==2 else values
            text='# GHZ S RI R 50\n1 '+ ' '.join(f'{z.real} {z.imag}' for z in order)+'\n'
            ds=read_touchstone(text,ports=n)
            self.assertEqual(ds.points[0].s[1][0],2+1j)
            self.assertEqual(ds.points[0].s[0][1],1+2j)
    def test_nonfinite_and_bad_ports_rejected(self):
        for text,ports in [('# GHZ S RI R 50\nnan 0 0\n',1),('# GHZ S RI R 50\n1 inf 0\n',1),('# GHZ S RI R 50\n1 0 0\n',0)]:
            with self.assertRaises(MetricError): read_touchstone(text,ports=ports)
    def test_dataset_freshness_and_option_rejection(self):
        from tools.ads._ads_runner import _newest_dataset
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); stale=root/'old.ds';stale.write_text('old')
            started=time.time();os.utime(stale,(started-60,started-60))
            with self.assertRaises(RuntimeError): _newest_dataset(root,started)
            fresh=root/'fresh.ds';fresh.write_text('new');os.utime(fresh,(started+1,started+1))
            self.assertEqual(_newest_dataset(root,started),fresh)
        for option in ('# GHZ S XX R 50','# GHZ S RI R 75','# GHZ S RI R invalid'):
            with self.assertRaises(MetricError): read_touchstone(option+'\n1 0 0\n',ports=1)
    def test_ads_payload_contract(self):
        payload={'freq_GHz':[2.5+i*.005 for i in range(401)],'port_names':['P1','P2','P3'],'port_z_ohm':[50]*3,'s':[[[[0,0] for _ in range(401)] for _ in range(3)] for _ in range(3)]}
        self.assertIsNone(_validate(payload))
        for key,value in [('s',[]),('s',[[[]]*3]*3),('port_z_ohm',[75]*3),('freq_GHz',[2.5]*401)]:
            bad=copy.deepcopy(payload); bad[key]=value; self.assertIsNotNone(_validate(bad))
    def test_dfm_missing_and_nan_are_not_pass(self):
        rule={'id':'width','rule':'min'}
        self.assertEqual(_evaluate_numeric(rule,None,official=.1,recommended=.2)['status'],'NEEDS_CONFIRMATION')
        self.assertEqual(_evaluate_numeric(rule,float('nan'),official=.1,recommended=.2)['status'],'FAIL')
    def test_existing_hfss_material_uses_explicit_properties(self):
        from tools.hfss.hfss_common import ensure_substrate, SUBSTRATE
        from types import SimpleNamespace
        material=SimpleNamespace(permittivity=1,dielectric_loss_tangent=0)
        class Materials(dict):
            def exists_material(self,name): return name in self
        app=SimpleNamespace(materials=Materials({SUBSTRATE['name']:material}))
        ensure_substrate(app)
        self.assertEqual(material.permittivity,SUBSTRATE['permittivity'])
        self.assertEqual(material.dielectric_loss_tangent,SUBSTRATE['loss_tangent'])
    def test_ads_contains_vertical_splitbar_paths(self):
        from tools.ads.ads_env import build_netlist
        net=build_netlist({'ysep_mm':4.0})
        self.assertIn('MLIN:TL_riser_top N_top N_top_elbow',net)
        self.assertIn('MLIN:TL_riser_bot N_bot N_bot_elbow',net)
        self.assertEqual(net.count('L=4 mm'),2)
        self.assertIn('MLIN:TL_top N_top_elbow N_arm_top',net)
    def test_snapshot_immutable_and_hash_rejects_nan(self):
        from tools.agent.design_spec import sha256_json,write_snapshot
        with self.assertRaises(ValueError): sha256_json({'value':float('nan')})
        def spec(value):
            d={'revision':1,'parameters':{'value':value}}
            d['parameter_hash']=sha256_json(d['parameters']);d['design_hash']=sha256_json(d)
            return d
        with tempfile.TemporaryDirectory() as tmp:
            paths=write_snapshot(tmp,spec(1),source='test')
            before=Path(paths['revision_snapshot']).read_bytes()
            write_snapshot(tmp,spec(1),source='test-again')
            self.assertEqual(Path(paths['revision_snapshot']).read_bytes(),before)
            with self.assertRaises(FileExistsError): write_snapshot(tmp,spec(2),source='overwrite')
    def test_four_outputs_including_last_pair(self):
        task={'task_id':'four_way','device':'power_divider','ports':5,'frequency_plan':{'band_GHz':[3.3,3.7],'center_GHz':3.5},'port_roles':{'input_port':1,'output_ports':[2,3,4,5]},'target_metrics':{'target_power_share':[.25]*4},'limits':{'excess_il_db':1,'return_loss_db':10,'isolation_db':15,'split_ratio_error_db':.7,'phase_imbalance_deg':5},'roles':{}}
        def data(bad=False):
            points=[]
            for k in range(9):
                s=[[0j]*5 for _ in range(5)]
                for i in range(1,5): s[i][0]=s[0][i]=.5
                if bad: s[4][3]=s[3][4]=.5
                points.append(SPoint(3.3+.05*k,tuple(map(tuple,s))))
            return Dataset(points,5)
        self.assertEqual(evaluate_power_divider(task,data()).status,Status.PASS)
        result=evaluate_power_divider(task,data(True))
        self.assertEqual(result.status,Status.FAIL)
        self.assertIn('isolation_db',result.hard_failures)
if __name__=='__main__': unittest.main()
