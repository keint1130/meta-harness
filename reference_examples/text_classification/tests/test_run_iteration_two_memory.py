"""Stub-only interface and mechanism checks for the current run's candidates."""
import json
import unittest
from concurrent.futures import ThreadPoolExecutor

from text_classification.agents.answer_factor_memory import AnswerFactorMemory, _parts, _separator
from text_classification.agents.discriminative_cue_memory import DiscriminativeCueMemory
from text_classification.agents.query_cover_memory import QueryCoverMemory
from text_classification.inner_loop import load_memory_system
from text_classification.memory_features import example_text


SYSTEMS = (QueryCoverMemory, DiscriminativeCueMemory, AnswerFactorMemory)


def result(text, target, **extra):
    return {"input": f"Instructions\n{text}\nEnd", "raw_question": text,
            "ground_truth": target, "prediction": "untrusted prediction",
            "was_correct": False, "metadata": {}, **extra}


class IterationTwoTests(unittest.TestCase):
    def test_cold_start_and_loader(self):
        for cls in SYSTEMS:
            with self.subTest(system=cls.__name__):
                memory = load_memory_system(f"agents/{cls.__module__.rsplit('.', 1)[-1]}.py",
                                            lambda prompt: '```json\n{"final_answer":"ok"}\n```')
                self.assertIs(type(memory), cls)
                self.assertEqual(memory.predict("unseen")[0], "ok")
                self.assertEqual(memory.get_context_length(), 0)
                self.assertEqual(json.loads(memory.get_state()), {"examples": []})
                self.assertIsNotNone(memory.get_last_prompt_info()["prompt_hash"])

    def test_incremental_learning_restore_and_concurrent_prediction(self):
        batch = [result("alpha. beta.", "red;blue"), result("alpha. gamma.", "red;green"),
                 result("delta. epsilon.", "blue"), result("zeta.", "round, smooth")]
        for cls in SYSTEMS:
            with self.subTest(system=cls.__name__):
                calls = []
                def stub(prompt):
                    calls.append(prompt)
                    return '{"final_answer":"ok"}'
                memory = cls(stub)
                memory.learn_from_batch(batch[:2])
                memory._ensure_cards()
                memory.learn_from_batch(batch[2:])
                memory.learn_from_batch(batch)
                memory.learn_from_batch([])
                self.assertEqual(calls, [])
                self.assertEqual(len(memory.examples), 4)
                self.assertEqual(memory.examples[0]["target"], "red;blue")
                self.assertNotIn("untrusted prediction", memory._context("alpha beta")[0])
                before = memory.get_state()
                clone = cls(stub)
                clone.set_state(before)
                self.assertEqual(memory._context("alpha beta"), clone._context("alpha beta"))
                with ThreadPoolExecutor(max_workers=4) as executor:
                    predictions = list(executor.map(memory.predict, ["alpha beta", "gamma"] * 4))
                self.assertTrue(all(answer == "ok" and meta["llm_calls"] == 1
                                    for answer, meta in predictions))
                self.assertEqual(len(calls), 8)
                self.assertEqual(memory.get_state(), before)
                memory.set_state('{"examples":[]}')
                self.assertEqual(memory._context("alpha beta"), ("", [], []))

    def test_query_cover_keeps_complementary_source_fragments(self):
        memory = QueryCoverMemory(lambda prompt: '{"final_answer":"ok"}')
        memory.learn_from_batch([result("alpha. beta.", "together"), result("unrelated.", "other")])
        context, labels, selected = memory._context("alpha beta")
        self.assertEqual(labels[0], "together")
        cards, _ = memory._ensure_cards()
        chosen = [cards[i]["input"] for i in selected if cards[i]["target"] == "together"]
        self.assertTrue(any("alpha" in text for text in chosen))
        self.assertTrue(any("beta" in text for text in chosen))
        for card in cards:
            self.assertIn(card["input"], example_text(memory.examples[card["source"]]))
        self.assertIn("Source 0", context)

    def test_competing_target_evidence_downweights_a_previously_exclusive_cue(self):
        memory = DiscriminativeCueMemory(lambda prompt: '{"final_answer":"ok"}')
        memory.learn_from_batch([result("signal exclusive", "A"), result("neutral unrelated", "B")])
        memory._ensure_cards()
        before = memory._cue_vectors[0]["w:signal"] / memory._cue_vectors[0]["w:exclusive"]
        memory.learn_from_batch([result("signal neutral", "B")])
        memory._ensure_cards()
        after = memory._cue_vectors[0]["w:signal"] / memory._cue_vectors[0]["w:exclusive"]
        self.assertLess(after, before)
        context, _, _ = memory._context("signal")
        self.assertIn('"other_target_sources": 1', context)

    def test_factorization_retains_atomic_punctuation_and_joint_provenance(self):
        self.assertIsNone(_separator(["a;b"]))
        self.assertIsNone(_separator(["a;b", "a;b"]))
        self.assertEqual(_parts("a;;b", ";"), ["a;;b"])
        self.assertEqual(_parts("round, smooth", ";"), ["round, smooth"])
        memory = AnswerFactorMemory(lambda prompt: '{"final_answer":"ok"}')
        memory.learn_from_batch([result("first", "round, smooth;blue"),
                                 result("second", "round, smooth;green"), result("third", "blue")])
        cards, _ = memory._ensure_cards()
        atoms = {card["target"]: card for card in cards}
        self.assertEqual(set(atoms), {"round, smooth", "blue", "green"})
        self.assertEqual(atoms["round, smooth"]["solo_support"], 0)
        self.assertEqual(atoms["blue"]["solo_support"], 1)
        for card in cards:
            self.assertIn(card["target"], _parts(card["source_bundle"], memory._separator))
        context, complete, _ = memory._context("first")
        self.assertEqual(set(complete), {"round, smooth;blue", "round, smooth;green", "blue"})
        self.assertIn("COMPLETE correct answer", context)

    def test_prompt_packing_handles_oversized_targets_and_short_items(self):
        for cls in SYSTEMS:
            with self.subTest(system=cls.__name__):
                memory = cls(lambda prompt: '{"final_answer":"ok"}')
                memory.learn_from_batch([result("large source.", "x" * 31000),
                                         result("small source.", "short")])
                answer, metadata = memory.predict("small source")
                self.assertEqual(answer, "ok")
                self.assertLessEqual(metadata["memory_context_chars"], 30000)
                context = memory._context("small source")[0]
                self.assertIn('"short"', context)
                self.assertEqual(memory.get_context_length(), len(context))


if __name__ == "__main__":
    unittest.main()
