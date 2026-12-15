"""A live Windows reader must not prevent atomic publication of the completed RF index."""
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from hub.rag.rag import _publish_index

class CatalogPublicationTest(unittest.TestCase):
    def test_design_mcp_search_preserves_published_and_run_scope(self):
        from rf_agent.capabilities import tool_response
        from rf_agent.tool_policy import ToolPolicy

        request = dict(query="coupler", layer="L3", topic="passive_rf", kind="reviewed_intervention", limit=2)
        expected = dict(cards=[], match_status="NO_MATCH")
        with patch("rf_agent.knowledge.query_cards", return_value=expected) as query:
            allowed = tool_response("rf_query_knowledge", request, policy=ToolPolicy())
            self.assertEqual(allowed, {"ok": True, "result": expected})
            query.assert_called_once_with("coupler", layer="L3", topic="passive_rf", status="published",
                                          kind="reviewed_intervention", limit=2)
            restricted = ToolPolicy(readable_runs=frozenset())
            blocked = tool_response("rf_query_knowledge", request, policy=restricted)
            self.assertEqual(blocked["error"]["code"], "CASE_SCOPE_DENIED")
            self.assertFalse(tool_response("rf_query_knowledge", {**request, "status": "raw"},
                                           policy=ToolPolicy())["ok"])
            self.assertEqual(query.call_count, 1)

    def test_retrieval_rechecks_publication_and_preserves_integrity_failures(self):
        from contextlib import nullcontext
        from rf_agent.knowledge import query_cards
        with patch('rf_agent.case_library._catalog_lock', return_value=nullcontext()) as lock:
            with patch('rf_agent.knowledge._verified_query', side_effect=[ValueError('changing index'), {'cards':[]}]):
                self.assertEqual(query_cards('coupler'), {'cards':[]})
            lock.assert_called_once()
            with patch('rf_agent.knowledge._verified_query', side_effect=ValueError('wrong fingerprint')):
                with self.assertRaisesRegex(ValueError, 'wrong fingerprint'):
                    query_cards('coupler')

    def test_idle_reader_observes_complete_replacement(self):
        with tempfile.TemporaryDirectory() as folder:
            old, new = (Path(folder)/name for name in ('old.sqlite3','new.sqlite3'))
            for path, ids in [(old, ['previous']), (new, ['high','low'])]:
                with closing(sqlite3.connect(path)) as db, db:
                    db.execute('create table cards(id text)')
                    db.executemany('insert into cards values(?)', [(k,) for k in ids])
            denial = PermissionError("file is in use")
            denial.winerror = 32
            with closing(sqlite3.connect(old.as_uri()+'?mode=ro', uri=True)) as reader:
                self.assertEqual(reader.execute('select * from cards').fetchall(), [('previous',)])
                with patch('hub.rag.rag.os.replace', side_effect=denial):
                    _publish_index(new, old)
                self.assertEqual(reader.execute('select * from cards order by id').fetchall(), [('high',),('low',)])
