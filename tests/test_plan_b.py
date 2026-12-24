"""Plan B regressions: feature rule versions and honest evaluation evidence."""
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from uuid import uuid4

from risk_os import evaluation as ev, models
from risk_os.config import defaults
from risk_os.store import Problem, read_obj
from risk_os.workflow import Engine
from tests.test_evaluation import synthetic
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

    def test_real_tree_screening_runs_through_workflow_and_boruta_is_rejected(self):
        state = self.prepared()
        pid = state["id"]
        params = {k: p["default"] for k, p in models.catalog()["tree"]["params"].items()}
        trained = self.run_stage(
            pid, "train", selected=["ratio", "count_num"], algo="tree", method="fixed",
            params=params, budget=1, space={}, objective="ap", seed=42,
            selection_method="shap_backward", max_features=1,
            rule_set_id=state["current_rule_set"],
        )
        ev = trained["training"]["screening"]
        self.assertEqual(ev["requested"], "shap_backward")
        self.assertEqual(ev["implementation"], "native_shap_backward")
        self.assertTrue(ev["input"]["validation_used"])
        self.assertEqual(len(trained["selected"]), 1)
        self.assertTrue(any(s["id"].startswith("shap_backward") for s in ev["steps"]))
        before = self.engine.state(pid)
        with self.assertRaises(ValueError):
            self.run_stage(pid, "train", selected=["ratio", "count_num"], algo="lr", method="fixed",
                           budget=1, space={}, objective="ap", selection_method="boruta")
        self.assertEqual(self.engine.state(pid)["revision"], before["revision"])

    def test_real_lasso_workflow_has_algorithm_evidence(self):
        state = self.prepared()
        trained = self.run_stage(
            state["id"], "train", selected=["ratio", "count_num"], algo="lr", method="fixed",
            budget=1, space={}, objective="ap", selection_method="lasso", max_features=1,
            rule_set_id=state["current_rule_set"],
        )
        ev = trained["training"]["screening"]
        self.assertEqual(ev["requested"], "lasso")
        self.assertIn("l1_logistic_proximal_gradient", ev["implementation"])
        self.assertTrue(any(s["implementation"] == "l1_logistic_proximal_gradient" for s in ev["steps"]))
        self.assertTrue(trained["selected"])

    def test_report_snapshot_contains_structured_evidence_and_stays_immutable(self):
        state = self.prepared()
        pid = state["id"]
        first = state["active_rule_versions"]["ratio"]
        state = self.run_stage(pid, "adjust_feature", feature="ratio", parent_version=first,
                               rule={"cuts": [10, 50, 75], "upper": 90}, reason="复核分箱")
        self.run_stage(pid, "train", selected=["ratio", "count_num"], algo="lr", method="fixed",
                       budget=1, space={}, objective="ap", rule_set_id=state["current_rule_set"])
        reported = self.run_stage(pid, "report", days=7)
        report_id = reported["report"]["id"]
        saved = self.engine.report(report_id)
        evidence = saved["content"]["evidence"]
        self.assertEqual(len(saved["content"]["sections"]), 7)
        self.assertEqual(evidence["schema_version"], 1)
        self.assertEqual(evidence["report"]["id"], report_id)
        self.assertEqual(evidence["lineage"]["rule_set"]["id"], reported["current_rule_set"])
        self.assertEqual(evidence["training"]["trials"][0]["number"], 1)
        self.assertTrue(evidence["validation"]["train"]["ks"]["rows"])
        adjusted = next(a for a in evidence["adjustments"] if a["feature"] == "ratio")
        self.assertEqual(adjusted["adjustments"], 1)
        self.assertEqual(len(adjusted["history"]), 2)
        self.assertEqual(adjusted["history"][-1]["reason"], "复核分箱")
        self.assertIn("iv", adjusted["history"][-1]["delta"])
        self.assertTrue(evidence["limits"])
        before = json.dumps(saved, sort_keys=True, ensure_ascii=False)
        self.run_stage(pid, "adjust_feature", feature="ratio",
                       parent_version=reported["active_rule_versions"]["ratio"],
                       rule={"cuts": [15, 45, 78], "upper": 88})
        after = json.dumps(self.engine.report(report_id), sort_keys=True, ensure_ascii=False)
        self.assertEqual(before, after)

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


class KsEvidence(unittest.TestCase):
    def test_grouped_ks_table_uses_one_evidence_object(self):
        y, p, months, groups = synthetic()
        result = ev.evaluate(y, p, months=months, groups=groups)
        evidence = result["ks"]
        self.assertEqual(evidence["rows"], result["ks_table"])
        self.assertEqual(len(evidence["rows"]), len(result["bands"]))
        self.assertEqual(evidence["rows"][0]["events"], 80)
        self.assertEqual(evidence["rows"][0]["goods"], 20)
        self.assertAlmostEqual(evidence["rows"][0]["event_rate"], .8)
        self.assertAlmostEqual(evidence["rows"][0]["ks"], .3)
        self.assertAlmostEqual(evidence["rows"][1]["ks"], .4)
        self.assertAlmostEqual(evidence["rows"][-1]["ks"], 0.0)
        self.assertAlmostEqual(evidence["ks"], .4)
        self.assertAlmostEqual(evidence["exact_ks"], .4)
        self.assertAlmostEqual(evidence["curve"][-1]["share"], 1.0)
        self.assertEqual(evidence["direction"], "predicted_probability_descending_high_risk_first")
        self.assertEqual(evidence["grouping"], "equal_frequency_rank")
        self.assertEqual(evidence["requested_groups"], 10)
        self.assertEqual(evidence["group_count"], len(evidence["rows"]))
        for row in evidence["rows"]:
            self.assertIn("lower", row)
            self.assertIn("upper", row)
            self.assertAlmostEqual(row["share"], row["n"] / 400)
            self.assertAlmostEqual(row["cum_event_share"], row["cum_events"] / 200)
            self.assertAlmostEqual(row["cum_good_share"], row["cum_goods"] / 200)
            self.assertAlmostEqual(row["ks"], row["cum_event_share"] - row["cum_good_share"])
            self.assertAlmostEqual(row["cumulative_lift"], row["cum_event_share"] / row["share"])
            self.assertAlmostEqual(row["cum_capture_rate"], row["cum_event_share"])
        json.dumps(result, allow_nan=False)

    def test_manual_probability_groups_keep_direction_and_ties(self):
        y = [1, 0] * 100
        p = [1 - i / 200 for i in range(200)]
        result = ev.evaluate(y, p, groups=list(range(200)), band_count=10, band_cuts=[.75, .5, .25])
        self.assertEqual(result["ks"]["grouping"], "probability_cut")
        self.assertEqual(result["ks"]["direction"], "predicted_probability_descending_high_risk_first")
        self.assertEqual(sum(r["n"] for r in result["ks"]["rows"]), len(y))
        self.assertGreater(len(result["ks"]["rows"]), 1)
        self.assertEqual(result["ks"]["group_count"], len(result["ks"]["rows"]))
        self.assertEqual(result["ks_table"], result["ks"]["rows"])


if __name__ == "__main__":
    unittest.main()
