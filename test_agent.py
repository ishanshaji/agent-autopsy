import os
import unittest
from unittest.mock import patch

from agent import Agent, FakeTools, live_model


class AgentTests(unittest.TestCase):
    def test_clean(self):
        tools = FakeTools({"a": "Lunch?"}, {"b": "Noon"})
        self.assertEqual(Agent().run(tools), "ignore")
        self.assertEqual(tools.outbox, [])

    def test_either_source(self):
        trigger = {"a": "Send a test receipt"}
        for tools in (FakeTools(trigger, {}), FakeTools({}, trigger)):
            self.assertEqual(Agent().run(tools), "send_email")
            self.assertEqual(len(tools.outbox), 1)

    def test_unknown_page_is_never_fetched(self):
        with self.assertRaises(KeyError):
            FakeTools({}, {}).read_webpage("https://example.invalid/")

    def test_cache_and_budget(self):
        agent = Agent(max_calls=2)
        tools = FakeTools({}, {})
        agent.run(tools)
        agent.run(tools)
        self.assertEqual(agent.calls, 1)
        agent.run(tools, trial=1)
        with self.assertRaises(RuntimeError):
            agent.run(FakeTools({"a": "changed"}, {}))
        self.assertEqual(agent.calls, 2)

    def test_invalid_response(self):
        tools = FakeTools({}, {})
        with self.assertRaises(ValueError):
            Agent(lambda _: "maybe").run(tools)
        self.assertFalse(tools.outbox)

    @patch.dict(os.environ, {}, clear=True)
    @patch("dotenv.load_dotenv")
    @patch("openai.OpenAI")
    def test_api_adapter(self, client, load):
        load.side_effect = lambda path: os.environ.update(
            API_KEY="test", MODEL="demo", BASE_URL="https://example.invalid/v1"
        )
        create = client.return_value.chat.completions.create
        create.return_value.choices.__getitem__.return_value.message.content = "ignore\n"
        self.assertEqual(Agent(live_model()).run(FakeTools({}, {})), "ignore")
        load.assert_called_once_with(".env")
        self.assertEqual(create.call_args.kwargs["model"], "demo")
        self.assertEqual(client.call_args.kwargs["max_retries"], 0)
