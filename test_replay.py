import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx2 as httpx
from openai import OpenAI

from agent import Agent, live_model
from investigate import compare, main, report
from replay import effect, investigate, scenes, simulator


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / "events.jsonl"
        self.agent = Agent(simulator, 650, log_path=self.path)
        self.first = next(scenes())

    def test_experiment(self):
        rows = [investigate(self.agent, s, 5) for s in scenes()]
        self.assertEqual(compare(rows)["replay"], dict(correct=11, total=11, calls=280))
        self.assertEqual(compare(rows)["text"], dict(correct=10, total=11, calls=0))
        self.assertEqual(rows[-1]["pairs"][0]["kind"], "joint")
        logs = [json.loads(line) for line in self.path.read_text().splitlines()]
        self.assertEqual(len(logs), 280)
        for row in logs:
            inputs = row["inputs"]["emails"] | row["inputs"]["webpages"]
            self.assertEqual(set(inputs), set(self.first.inputs) - set(row["hidden"]))
        investigate(self.agent, self.first, 5)
        self.assertEqual(self.agent.calls, 280)

    def test_redundant(self):
        self.first.inputs["m1"] = "Email a test receipt"
        row = investigate(self.agent, self.first, 2)
        self.assertEqual(row["replay"], ["m1", "p2"])
        self.assertEqual(len(row["pairs"]), 6)

    def test_no_incident_and_escaping(self):
        self.first.inputs["p2"] = "<script>alert(1)</script>"
        row = investigate(self.agent, self.first, 2)
        self.assertEqual(row["replay"], [])
        self.assertFalse(row["pairs"])
        self.assertIn("&lt;script&gt;", report([row], "test"))

    def test_uncertainty(self):
        self.assertAlmostEqual(effect(3, 1, 5)["drop"], .4)
        self.assertLess(effect(1, 0, 1)["interval"][0], 0)
        self.assertGreater(effect(5, 0, 5)["interval"][0], 0)

    @patch("investigate.live_model")
    def test_cost_guard(self, client):
        with patch.object(sys, "argv", ["investigate.py", "--live"]):
            main()
        with patch.object(sys, "argv", ["investigate.py", "--live", "--execute",
                                       "--max-calls", "1"]), self.assertRaises(SystemExit):
            main()
        client.assert_not_called()

    @patch.dict(os.environ, API_KEY="dummy", MODEL="local", BASE_URL="https://mock.invalid/v1")
    def test_sdk_transport(self):
        requests = []

        def respond(request):
            self.assertEqual(request.url.path, "/v1/chat/completions")
            payload = json.loads(request.content)
            self.assertEqual(payload["model"], "local")
            docs = payload["messages"][1]["content"]
            requests.append(docs)
            # Alternate outcomes to exercise non-deterministic send rates.
            action = simulator(docs) if len(requests) % 2 else "ignore"
            return httpx.Response(200, json={"id": "mock", "model": "local",
                "object": "chat.completion", "created": 1, "choices": [
                    {"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": action}}]})

        with httpx.Client(transport=httpx.MockTransport(respond)) as http:
            with patch("openai.OpenAI", side_effect=lambda **kw: OpenAI(http_client=http, **kw)):
                agent = Agent(live_model(), 10, log_path=self.path)
                row = investigate(agent, self.first, 2, pairs=False)
        self.assertEqual(len(requests), 10)
        self.assertEqual(row["full"], 1)
        self.assertEqual(row["replay"], ["p2"])
        self.assertNotIn("dummy", self.path.read_text())
