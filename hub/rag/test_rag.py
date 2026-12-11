"""Offline regression tests for retrieval, source boundaries, and publication."""
from contextlib import closing
from copy import deepcopy
import importlib.util
from pathlib import Path
import re
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

import corpus
import rag


class KnowledgeIndexTests(unittest.TestCase):
    def test_shared_mesh_proof_rechecks_bytes_and_each_cards_pins(self):
        with tempfile.TemporaryDirectory() as work:
            mesh=Path(work)/'volume.aedtplt'
            mesh.write_bytes(b'original')
            states=[{'project':'first'},{'project':'second'},{'project':'donor'}]
            def validate(first,second,donor,files,resolve,digest):
                if mesh.name not in files or resolve(mesh.name).read_bytes()!=b'original':
                    raise ValueError('Changed or unpinned volume')
            seen={}
            with patch.object(corpus,'path_for',return_value=mesh), patch(
                    'rf_agent.volume_mesh_identity.verify_frozen_pair',side_effect=validate) as verify:
                corpus._check_mesh_pair(*states,[mesh.name],seen)
                corpus._check_mesh_pair(*states,[mesh.name,'additional source'],seen)
                self.assertEqual(verify.call_count,1)
                with self.assertRaises(ValueError):
                    corpus._check_mesh_pair(*states,[],seen)
                mesh.write_bytes(b'modified')
                with self.assertRaises(ValueError):
                    corpus._check_mesh_pair(*states,[mesh.name],seen)
            def change_during_proof(first,second,donor,files,resolve,digest):
                resolve(mesh.name).write_bytes(b'replaced')
            seen.clear()
            with patch.object(corpus,'path_for',return_value=mesh), patch(
                    'rf_agent.volume_mesh_identity.verify_frozen_pair',side_effect=change_during_proof):
                with self.assertRaisesRegex(ValueError,'发生变化'):
                    corpus._check_mesh_pair(*states,[mesh.name],seen)
                self.assertFalse(seen)

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.db = Path(cls.tmp.name)/"knowledge.sqlite3"
        rag.build(cls.db)

    def test_retrieval(self):
        cases = [
            ("为什么 Smith 圆图串联电感时电抗增加", "L1","published","matching-series_L"),
            ("麦克斯韦边界条件", "L1","published","em-boundary"),
            ("Wilkinson功分器怎么建模", "L2","published","wilkinson-method"),
            ("带通滤波器如何调节外部间隙", "L2","published","filter-method"),
            ("两级 RTPS 固定状态表", "L2","published","fixed-states"),
            ("三频 DMS DGS 滤波器如何嵌入耦合器", "L2","published","dms-method"),
            ("串联耦合器的切角 HFSS 对照", "L3","published","tandem-mitre"),
            ("DMS 开路点与槽中心偏移", "L3","candidate","triband-slot"),
            ("MXD8262K02", "L4","published","mxd8262k02-vna"),
            ("PCB 校准 怎样对齐样机与 VNA 的参考面", "L4","published","vna-protocol"),
        ]
        with closing(sqlite3.connect(self.db)) as con:
            for q,layer,status,expected in cases:
                with self.subTest(q=q):
                    hits = rag.search(con,q,layer,status,3)
                    self.assertEqual(hits[0]["id"],expected)
                    self.assertTrue(all(c["layer"]==layer and c["status"]==status for c in hits))
                    self.assertTrue(all(c["locator"] and len(c["revision"])==64 for c in hits))
            self.assertEqual(rag.search(con,"载入","L4",kind="paired_calibration"),[])
            self.assertEqual(rag.search(con,"zzzzxyz"),[])
            self.assertEqual(rag.search(con,'"*()'),[])
            self.assertNotIn("triband-slot",[c["id"] for c in rag.search(con,"槽中心偏移")])
            self.assertEqual(len(rag.search(con,"MXD8262K02")[0]["details"]["files"]),64)

    def test_ads_components_and_workflows(self):
        cases = {
            "线宽和长度要怎么从阻抗反算": "ads-linecalc",
            "两个频点的电流图一样红，该怎么比较": "ads-momentum-current",
            "为什么第二级选了44却读到了17": "ads-state-files",
            "DDS 如何从 .ds 读复数 S 参数": "ads-dataset",
            "ADS 怎么用史密斯圆图调匹配": "ads-smith-utility",
            "ADS 参数扫描线宽和间距": "ads-parameter-grid",
        }
        with closing(sqlite3.connect(self.db)) as con:
            for c in corpus.ads_components():
                lib, cell, view = c["details"]["binding"].split(":")
                with self.subTest(cell=cell):
                    hit = rag.search(con,cell,layer="L1",limit=1,topic="ads")[0]
                    self.assertEqual(hit["id"],c["id"])
                    self.assertEqual(hit["details"]["binding"],f"{lib}:{cell}:{view}")
                    self.assertEqual(len(hit["details"]["symbol_sha256"]),64)
            for query, expected in cases.items():
                with self.subTest(query=query):
                    hits = rag.search(con,query,topic="ads")
                    self.assertEqual(hits[0]["id"],expected)
                    self.assertTrue(all(c["details"]["topic"]=="ads" for c in hits))
                    self.assertEqual(hits[0]["details"]["notice"],corpus.NOTICE)
            self.assertEqual(rag.search(con,"整板实测误差",layer="L4",kind="paired_calibration",topic="ads"),[])

    def test_archived_ads_mixed_state_audit(self):
        card = next(c for c in corpus.cards() if c["id"]=="ads-state-files")
        paths = [p for p in [card["source"], *card["details"]["files"]] if Path(p).name.startswith("run_") and p.endswith(".net")]
        self.assertEqual(len(paths),4)
        for p in paths:
            with self.subTest(path=p):
                _, b1, b2 = Path(p).stem.split("_")
                self.assertNotEqual(b1,b2)
                netlist = corpus.path_for(p).read_text("utf-8").replace("\\\n"," ")
                pattern = r'^S_Port:(D[12][ab])\s+.*?\bTSfile="[^"]*mxd_s1p_idx(\d+)\.s1p"'
                bindings = re.findall(pattern,netlist,re.MULTILINE)
                self.assertCountEqual(bindings,[(key,str(int(b1))) for key in ("D1a","D1b","D2a","D2b")])

    def test_candidate_cannot_be_promoted_by_status(self):
        c = next(c for c in corpus.cards() if c["kind"]=="hypothesis")
        c["status"] = "published"
        with self.assertRaises(ValueError):
            corpus.check_card(c)

    def test_web_review_retrieval(self):
        queries = {
            "麦克斯韦方程": "maxwell-phasors",
            "跨电容间隙的位移电流": "continuity-current",
            "HFSS 怎么看电流分布图和回流路径": "hfss-current-map",
            "偶极子电流分布": "dipole-current",
            "微带线地平面回流": "microstrip-current",
            "史密斯圆图怎么调匹配": "smith-l-tuning",
            "单并联支节如何选择位置和长度": "smith-shunt-stub",
            "四端口 S4P 为什么 S21 S12 互换": "s4p-order",
            "两线奇偶模与差共模阻抗换算": "coupled-mode-map",
            "滤波器双峰耦合分裂": "paired-resonators",
            "Balanis 章节页码": "book-balanis",
            "ADS Momentum 与 HFSS 的交接": "ads-handoff",
        }
        with closing(sqlite3.connect(self.db)) as con:
            for query, expected in queries.items():
                with self.subTest(query=query):
                    hit = rag.search(con,query,limit=1)[0]
                    self.assertEqual(hit["id"],expected)
                    self.assertTrue(hit["details"]["web_sources"][0]["url"].startswith("https://"))
            hit = rag.search(con,"DMS DGS 横向纵向重叠","L3","candidate",limit=1)[0]
            self.assertEqual(hit["id"],"triband-overlap")

    def test_four_port_reference_reader_preserves_direction(self):
        # Nonreciprocal format fixture. The first row contains S12, the next starts at S21.
        fixture = ("! synthetic parser fixture\n# GHz S RI R 50\n"
                   "1 0 0 0.125 0 0 0 0 0\n0.25 0 0 0 0 0 0 0\n"
                   "0 0 0 0 0 0 0 0\n0 0 0 0 0 0 0 0\n")
        with patch.object(sys, "path", [str(corpus.ROOT/"src"), *sys.path]):
            from emdesignarena.touchstone import read_touchstone
        matrix = read_touchstone(fixture, ports=4).points[0].s
        self.assertEqual(matrix[0][1], 0.125)
        self.assertEqual(matrix[1][0], 0.25)

    def test_hfss_evidence(self):
        trace = corpus.read_json("hub/rag/episodes/tandem-mitre.json")
        c = deepcopy(trace)
        c["details"]["exports"] = ["hub/data/synthetic/coupler_after.s4p"]
        with self.assertRaises(ValueError):
            corpus.check_card(c)
        c = deepcopy(trace)
        c["details"]["project"] = "designs/20261030_ps_rtps_128/hfss/em_section/section.aedt"
        with self.assertRaises(ValueError):
            corpus.check_card(c)
        c = deepcopy(trace)
        c["layer"], c["kind"] = "L4","paired_calibration"
        with self.assertRaises((ValueError,KeyError)):
            corpus.check_card(c)
        c = deepcopy(trace)
        c["kind"] = "reviewed_intervention"
        with self.assertRaises(ValueError):
            corpus.check_card(c)

    def test_old_index_survives_failed_rebuild(self):
        before = self.db.read_bytes()
        with patch.object(rag,"checked_records",side_effect=ValueError("source changed")):
            with self.assertRaises(ValueError):
                rag.build(self.db)
        self.assertEqual(before,self.db.read_bytes())

    def test_native_case_binding_and_reserved_method_retrieval(self):
        card = corpus.read_json("hub/rag/episodes/ch9-m1-m4-circulator.json")
        corpus.check_card(deepcopy(card))
        swapped = deepcopy(card)
        runs = swapped["details"]["native_runs"]
        runs[-1]["log"] = runs[0]["log"]
        with self.assertRaises(ValueError):
            corpus.check_card(swapped)
        with closing(sqlite3.connect(self.db)) as con:
            query = "Kramers–Kronig 因果性核对"
            self.assertEqual(rag.search(con, query, topic="rf_methods", status="candidate", limit=1)[0]["id"],
                             "report-phscv-20")
            self.assertNotIn("report-phscv-20", [c["id"] for c in rag.search(con, query, topic="rf_methods")])

    def test_synthetic_file_cannot_be_relabelled_as_vna(self):
        sample = "hub/data/synthetic/coupler_after.s4p"
        record = dict.fromkeys(corpus.read_json("hub/schemas/MeasurementResult.schema.json")["required"],"fixture")
        record.update(schema_version="0.1.0", data_origin="measurement",
                      touchstone=dict(path=sample,format="touchstone",sha256=corpus.digest(corpus.path_for(sample))))
        d = dict.fromkeys(("pcb_batch","stackup","fixture","comparison_grid","uncertainty","port_mapping",
                           "design_id","prototype_id"),"fixture")
        d.update(measurement_record="test-record",exports=[])
        original = corpus.read_json
        with patch.object(corpus,"read_json",side_effect=lambda p: record if p=="test-record" else original(p)):
            with self.assertRaisesRegex(ValueError,"合成"):
                corpus.check_measurement(d)

    def test_rolled_back_sources_and_index(self):
        with closing(sqlite3.connect(self.db)) as con:
            self.assertGreater(rag.verify(con)["records"],0)
            con.execute("UPDATE cards SET payload='{}' WHERE id='fixed-states'")
            with self.assertRaises(ValueError):
                rag.verify(con)
            con.rollback()

    def test_ideal_matching_relations(self):
        spec = importlib.util.spec_from_file_location("smith_checks",corpus.path_for(corpus.CHECKER))
        matching = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(matching)
        self.assertGreater(matching.verify(),0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
