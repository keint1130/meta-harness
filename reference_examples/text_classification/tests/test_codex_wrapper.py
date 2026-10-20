import json
import unittest

import codex_wrapper


class CodexWrapperTests(unittest.TestCase):
    def test_build_command_sets_requested_model_and_effort(self):
        cmd = codex_wrapper.build_command(
            "do work", model="gpt-6.1-sol", cwd="repo", effort="high"
        )

        self.assertEqual(cmd[:3], ["codex", "exec", "--json"])
        self.assertIn("--ephemeral", cmd)
        self.assertIn("--approve-for-me", cmd)
        self.assertNotIn("--sandbox", cmd)
        self.assertNotIn("model_provider=\"openai\"", cmd)
        self.assertEqual(cmd[cmd.index("--model") + 1], "gpt-6.1-sol")
        self.assertIn('model_reasoning_effort="high"', cmd)

    def test_parse_events_extracts_usage(self):
        stdout = "\n".join(
            json.dumps(event)
            for event in [
                {"type": "thread.started", "thread_id": "thread-1"},
                {
                    "type": "item.completed",
                    "item": {"type": "agent_message", "text": "done"},
                },
                {
                    "type": "turn.completed",
                    "usage": {
                        "input_tokens": 10,
                        "cached_input_tokens": 3,
                        "output_tokens": 4,
                    },
                },
            ]
        )

        result = codex_wrapper.parse_events(stdout, "prompt", None, 1.5, 0)

        self.assertEqual(result.session_id, "thread-1")
        self.assertEqual(result.text, "done")
        self.assertEqual(result.token_usage["input_tokens"], 10)
        self.assertEqual(result.token_usage["cached_input_tokens"], 3)
        self.assertEqual(result.token_usage["output_tokens"], 4)


if __name__ == "__main__":
    unittest.main()
