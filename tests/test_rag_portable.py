"""Portable offline tests for the four-layer RAG knowledge base and FTS5 index."""
from contextlib import closing
import json
import shutil
import sqlite3
import time
from pathlib import Path

from hub.rag import rag
from rf_agent import knowledge


def test_rag_portable_verify_and_multilayer_search():
    with closing(rag.connect()) as db:
        inv = rag.verify(db, check_sources=False)
        assert inv["mode"] == "index_only"
        assert inv["records"] >= 430
        assert inv["source_files"] >= 9000
        assert any(k.startswith("L1 ") for k in inv["layer_status"])
        assert any(k.startswith("L2 ") for k in inv["layer_status"])
        assert any(k.startswith("L3 ") for k in inv["layer_status"])
        assert any(k.startswith("L4 ") for k in inv["layer_status"])

        l2_hits = rag.search(db, "分支线耦合器", layer="L2", status="published", limit=3)
        assert l2_hits
        assert all(c["layer"] == "L2" and c["status"] == "published" for c in l2_hits)

        l4_hits = rag.search(db, "MXD8262K02", layer="L4", status="published", limit=3)
        assert l4_hits
        assert l4_hits[0]["id"] == "mxd8262k02-vna"

        # Candidate isolation: candidate cards stay excluded from published queries
        cand_hits = rag.search(db, "耦合器", layer="L3", status="candidate", limit=5)
        pub_ids = {c["id"] for c in rag.search(db, "耦合器", layer="L3", status="published", limit=20)}
        assert all(c["status"] == "candidate" for c in cand_hits)
        for c in cand_hits:
            assert c["id"] not in pub_ids


def test_rag_portable_verify_detects_tampering(tmp_path):
    copy_db = tmp_path / "rag_copy.sqlite3"
    shutil.copy2(rag.DATABASE, copy_db)
    with closing(sqlite3.connect(copy_db)) as db:
        db.execute("UPDATE cards SET layer='L4' WHERE rowid=1")
        db.commit()
    with closing(sqlite3.connect(copy_db.as_uri() + "?mode=ro", uri=True)) as db:
        try:
            rag.verify(db, check_sources=False)
            raised = False
        except ValueError as exc:
            raised = "不一致" in str(exc)
        assert raised


def test_knowledge_query_cards_is_fast_and_grounded():
    t0 = time.perf_counter()
    res = knowledge.query_cards("史密斯圆图阻抗匹配", layer="L2", limit=3)
    dt = time.perf_counter() - t0
    assert dt < 2.0, f"query_cards took {dt:.2f}s"
    assert res["status"] == "OK"
    assert res["current_device_performance_evidence"] is False
    assert res["inventory"]["mode"] == "index_only"
    assert res["cards"]
    for c in res["cards"]:
        assert c["current_device_performance_evidence"] is False
        assert "verified_source_files" in c
