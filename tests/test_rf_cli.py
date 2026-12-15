"""Regression checks for the public RF-Agent terminal conversation."""
from contextlib import redirect_stdout
import io
import unittest
from unittest.mock import patch

from rf_agent.__main__ import design_conversation


class ConversationCliTests(unittest.TestCase):
    def test_reset_starts_new_submission_identity_but_retry_reuses_it(self):
        request = "按当前尺寸开始 HFSS 求解，最多修正 0 次"
        replies = [request, request, "重新开始。", "设计 3.5 GHz 的 Wilkinson 功分器", request, "/exit"]
        with (
            patch("builtins.input", side_effect=replies),
            patch("rf_agent.jobs.submit_job", return_value={"id": "j_123", "state": "queued"}) as submit,
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(design_conversation("设计 3.5 GHz 的 Wilkinson 功分器"), 0)

        first, retry, fresh = submit.call_args_list
        self.assertEqual(first.args, retry.args)
        self.assertEqual(first.kwargs["request_id"], retry.kwargs["request_id"])
        self.assertEqual(first.args, fresh.args)
        self.assertNotEqual(first.kwargs["request_id"], fresh.kwargs["request_id"])
