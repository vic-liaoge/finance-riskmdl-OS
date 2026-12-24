"""Plan B regressions: feature rule versions and honest evaluation evidence."""
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from uuid import uuid4

from risk_os.config import defaults
from risk_os.store import Problem, read_obj
from risk_os.workflow import Engine
from tests.test_workflow import SPLIT, sample


class FeatureRuleVersions(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.engine = Engine(self.root)
        self.addCleanup(self.engine.close)

    def run_stage(self, pid, action, **args):
        state = self.engine.state(pid)
        jid = self.engine.submit(pid, state["revision"], uuid4().hex, action, args, wait=True)
        job = self.engine.job(jid)
        self.assertEqual(job["status"], "succeeded", job)
        return self.engine.state(pid)

    def prepared(self):
        raw = sample()
        pid = self.engine.import_data(io.BytesIO(raw), len(raw), "rules.csv")["id"]
        self.run_stage(pid, "freeze", config=SPLIT)
        return self.run_stage(
            pid, "analyze", rules={"ratio": {"cuts": [20, 40, 70], "upper": 95}}
        )

    def test_feature_adjustment_is_isolated_and_repeat_is_a_noop(self):
        state = self.prepared()
        pid = state["id"]
        before = copy.deepcopy(state)
        parent = state["active_rule_versions"]["ratio"]
        pipeline = read_obj(self.root / pid / state["pipeline"] / "pipeline.json")

        changed = self.run_stage(
            pid,
            "adjust_feature",
            feature="ratio",
            parent_version=parent,
            rule={"cuts": [10, 50, 75], "upper": 90},
            reason="按业务分箱复核",
        )
        target = next(f for f in changed["features"] if f["name"] == "ratio")
        self.assertEqual(target["version_number"], 2)
        self.assertEqual(target["adjustment_count"], 1)
        self.assertEqual(len(changed["feature_versions"]["ratio"]), 2)
        self.assertNotIn("training", changed)
        for old in before["features"]:
            if old["name"] == "ratio":
                continue
            current = next(f for f in changed["features"] if f["name"] == old["name"])
            self.assertEqual(current, old)
            self.assertEqual(changed["feature_versions"][old["name"]], before["feature_versions"][old["name"]])
        new_pipeline = read_obj(self.root / pid / changed["pipeline"] / "pipeline.json")
        for name in pipeline["features"]:
            if name != "ratio":
                self.assertEqual(new_pipeline["features"][name], pipeline["features"][name])

        request = dict(
            feature="ratio", parent_version=parent,
            rule={"cuts": [10, 50, 75], "upper": 90}, reason="重复提交",
        )
        jid = self.engine.submit(pid, changed["revision"], uuid4().hex, "adjust_feature", request, wait=True)
        job = self.engine.job(jid)
        self.assertEqual(job["status"], "succeeded", job)
        repeated = self.engine.state(pid)
        self.assertEqual(repeated["revision"], changed["revision"])
        self.assertEqual(repeated["active_rule_versions"]["ratio"], target["version_id"])
        self.assertEqual(repeated["feature_versions"]["ratio"], changed["feature_versions"]["ratio"])

    def test_adjustment_limit_is_per_feature_and_enforced_by_backend(self):
        state = self.prepared()
        pid = state["id"]
        limit = defaults()["feature_adjustment_limit"]
        for i in range(limit):
            parent = self.engine.state(pid)["active_rule_versions"]["ratio"]
            state = self.run_stage(
                pid, "adjust_feature", feature="ratio", parent_version=parent,
                rule={"cuts": [5 + i, 40 + i, 70 + i], "upper": 95 - i},
            )
        self.assertEqual(next(f for f in state["features"] if f["name"] == "ratio")["adjustment_count"], limit)
        parent = state["active_rule_versions"]["ratio"]
        before = copy.deepcopy(state)
        with self.assertRaises(Problem):
            self.run_stage(pid, "adjust_feature", feature="ratio", parent_version=parent,
                           rule={"cuts": [3, 45, 80], "upper": 99})
        after = self.engine.state(pid)
        self.assertEqual(len(after["feature_versions"]["ratio"]), limit + 1)
        self.assertEqual(after["feature_versions"]["ratio"], before["feature_versions"]["ratio"])
        # Adjusting another feature does not inherit the exhausted ratio counter.
        count_name = next(n for n in after["feature_versions"] if n != "ratio")
        self.run_stage(pid, "adjust_feature", feature=count_name,
                       parent_version=after["active_rule_versions"][count_name],
                       rule={"max_bins": 4})
        changed = self.engine.state(pid)
        target = next(f for f in changed["features"] if f["name"] == "ratio")
        self.assertEqual(target["adjustment_count"], limit)

    def test_training_uses_an_explicit_historical_rule_version(self):
        state = self.prepared()
        pid = state["id"]
        first = state["active_rule_versions"]["ratio"]
        state = self.run_stage(pid, "adjust_feature", feature="ratio", parent_version=first,
                               rule={"cuts": [10, 50, 75], "upper": 90})
        second = state["active_rule_versions"]["ratio"]
        state = self.run_stage(pid, "use_version", feature="ratio", version_id=first)
        self.assertEqual(state["active_rule_versions"]["ratio"], first)
        self.assertEqual(next(f for f in state["features"] if f["name"] == "ratio")["version_number"], 1)
        trained = self.run_stage(
            pid, "train", selected=["ratio", "count_num"], algo="lr", method="fixed",
            budget=1, space={}, objective="ap", rule_set_id=state["current_rule_set"],
        )
        self.assertEqual(trained["training"]["rule_set"]["feature_versions"]["ratio"], first)
        self.assertEqual(trained["training"]["rule_set"]["id"], state["current_rule_set"])
        self.assertEqual(trained["feature_versions"]["ratio"][-1]["id"], second)
        # Old report-snapshot behavior still protects historical evidence.
        reported = self.run_stage(pid, "report", days=7)
        report_id = reported["report"]["id"]
        changed = self.run_stage(pid, "use_version", feature="ratio", version_id=second)
        saved = self.engine.report(report_id)
        self.assertEqual(saved["training"]["rule_set"]["feature_versions"]["ratio"], first)
        self.assertEqual(saved["id"], changed["id"])


if __name__ == "__main__":
    unittest.main()
