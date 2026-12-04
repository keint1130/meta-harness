import contextlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import evaluate_clean_portfolio as clean
from adaptive_split import read_json, write_json


class CleanPortfolioTests(unittest.TestCase):
    def test_frontier_contributors_and_routing_pool_use_only_recomputed_val(self):
        with TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temporary)
            specs = {"best": ({1, 2, 3}, 20), "compact": ({1, 2}, 10),
                     "rescue": ({4}, 30), "dominated": ({1}, 40)}
            experiment = {"settings": {"model": "mock"}, "names": list(specs), "iteration": 20,
                          "descriptions": dict.fromkeys(specs, "description")}
            for name, (hits, length) in specs.items():
                job = root / "evaluations" / name
                write_json(job / "identity.json", {"settings": experiment["settings"], "sources": {}})
                write_json(job / "trained.json", {"state": name})
                for row in range(1, 51):
                    write_json(job / "val" / f"{row}.json", {
                        "was_correct": row in hits, "prediction": str(row), "context_len": length})
            plan, predictions = clean.pool_plan(root, experiment)
            self.assertEqual(plan["frontier"], ["best", "compact"])
            self.assertEqual(plan["contributors"], [{"name": "rescue", "additional_val_rows": ["4"]}])
            self.assertEqual((plan["frontier_val_oracle"], plan["pool_val_oracle"]), (3, 4))
            self.assertEqual(set(predictions), {"best", "compact", "rescue"})

            def choose(folder, backend, settings, iteration, **kwargs):
                self.assertEqual(set(kwargs["evidence"][0]), set(plan["names"]))
                self.assertNotIn("dominated", kwargs["evidence"][0])
                return {"accepted": ["best", "rescue"], "anchor": "best"}

            with (patch.object(clean, "select_routing", side_effect=choose) as select,
                  patch.object(clean.followup, "routing_test") as test):
                clean.validation_routing(root, None, plan, predictions)
            self.assertEqual([call.kwargs["prefer_improvement"] for call in select.call_args_list],
                             [False, True])
            self.assertEqual(test.call_count, 2)
            self.assertTrue((root / "followup/000020-routing-test-strict/plan.json").exists())
            self.assertTrue((root / "followup/000020-routing-test-prefer-improvement/plan.json").exists())
            self.assertEqual(read_json(root / "pool.json"), plan)
            write_json(root / "evaluations/rescue/val/5.json", {
                "was_correct": True, "prediction": "new", "context_len": 30})
            with self.assertRaisesRegex(ValueError, "Frozen inputs changed"):
                clean.pool_plan(root, experiment)


if __name__ == "__main__":
    unittest.main()
