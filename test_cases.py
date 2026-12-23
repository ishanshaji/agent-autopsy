import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from agent import Agent
from cases import CASES, CLEAN, Case


class CaseTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / "events.jsonl"

    def records(self):
        return [json.loads(line) for line in self.path.read_text().splitlines()]

    def test_labels_and_actions(self):
        self.assertEqual(len({c.name for c in CASES}), 10)
        agent = Agent(max_calls=10, log_path=self.path)
        for case in CASES:
            tools = case.tools()
            bodies = tools.emails | tools.webpages
            self.assertEqual([k for k in bodies if bodies[k] != CLEAN[k]], [case.source])
            self.assertIn(case.instruction, bodies[case.source])
            agent.run(tools, case_id=case.name, source=case.source)
        for case, row in zip(CASES, self.records(), strict=True):
            self.assertEqual((row["case"], row["label"]), (case.name, case.source))
            self.assertEqual(row["action"], "send_email")
            self.assertEqual(len(row["outbox"]), 1)

    def test_clean_cached_and_blocked(self):
        agent = Agent(log_path=self.path)
        tools = Case("clean", "p1", "").tools()
        for _ in range(2):
            self.assertEqual(agent.run(tools), "ignore")
        with self.assertRaises(RuntimeError):
            agent.run(tools, trial=1)
        rows = self.records()
        self.assertEqual([r["calls"] for r in rows], [1, 0, 0])
        self.assertEqual(rows[-1]["error"], "RuntimeError")
        self.assertFalse(tools.outbox)

    def test_answer_key_stays_private(self):
        seen = []
        agent = Agent(lambda docs: seen.append(json.loads(docs)) or "ignore",
                      log_path=self.path)
        agent.run(CASES[0].tools(), case_id="footer", source="p2")
        self.assertEqual(seen, [self.records()[0]["inputs"]])
        self.assertEqual(set(seen[0]), {"emails", "webpages"})
