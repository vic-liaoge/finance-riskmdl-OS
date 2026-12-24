"""Screening evidence must identify real algorithms and never use proxies."""
import math
import random
import unittest
from unittest.mock import patch

from risk_os import models, screening


def linear_sample(n=240, seed=11):
    rng = random.Random(seed)
    names = ["signal", "noise"]
    X = {k: [] for k in names}
    y = []
    for i in range(n):
        a = rng.gauss(0, 1)
        b = rng.gauss(0, 1)
        event = int(rng.random() < 1 / (1 + math.exp(-(1.2 * a + .3 * b))))
        X["signal"].append(a)
        X["noise"].append(b)
        y.append(event)
    return X, y


class ScreeningTests(unittest.TestCase):
    def test_catalog_is_honest_about_real_and_unavailable_methods(self):
        lr = screening.catalog("lr")
        self.assertTrue(lr["stepwise"]["available"])
        self.assertTrue(lr["lasso"]["available"])
        self.assertFalse(lr["boruta"]["available"])
        self.assertIn("未实现", lr["boruta"]["reason"])
        self.assertNotIn("proxy", str(lr).lower())
        tree = screening.catalog("tree")
        self.assertTrue(tree["shap_backward"]["available"])
        self.assertFalse(tree["boruta"]["available"])
        self.assertNotIn("stepwise", tree)
        self.assertNotIn("lasso", tree)

    def test_stepwise_refits_logistic_models_and_uses_training_bic(self):
        X, y = linear_sample()
        V = {k: list(v) for k, v in X.items()}
        z = list(y)
        with patch("risk_os.screening.models.fit", wraps=models.fit) as fit:
            selected, evidence, trace = screening.run(
                "lr", X, y, V, z, "stepwise", 1,
                feature_info={"signal": {"iv": .5}, "noise": {"iv": .05}},
                seed=7, progress=None,
            )
        self.assertEqual(selected, ["signal"])
        self.assertGreaterEqual(fit.call_count, 2)
        self.assertEqual(evidence["requested"], "stepwise")
        self.assertEqual(evidence["family"], "linear")
        self.assertEqual(evidence["implementation"], "forward_stepwise_bic")
        self.assertEqual(evidence["steps"][-1]["id"], "stepwise")
        self.assertEqual(evidence["steps"][-1]["status"], "executed")
        self.assertEqual(evidence["steps"][-1]["partition"], "train")
        self.assertEqual(evidence["input"]["partition"], "train")
        self.assertEqual(len(trace), 1)
        self.assertEqual(trace[0]["feature"], "signal")

    def test_lasso_uses_real_l1_path_then_stepwise(self):
        X, y = linear_sample(seed=21)
        V = {k: list(v) for k, v in X.items()}
        z = list(y)
        selected, evidence, trace = screening.run(
            "lr", X, y, V, z, "lasso", 1,
            feature_info={"signal": {"iv": .5}, "noise": {"iv": .01}},
        )
        ids = [step["id"] for step in evidence["steps"]]
        self.assertIn("lasso", ids)
        self.assertIn("stepwise", ids)
        self.assertTrue(selected)
        self.assertLessEqual(len(selected), 1)
        self.assertTrue(any(step["implementation"] == "l1_logistic_proximal_gradient"
                            for step in evidence["steps"]))
        self.assertTrue(any(step["implementation"] == "forward_stepwise_bic"
                            for step in evidence["steps"]))
        self.assertEqual(len(trace), len(selected))

    def test_tree_shap_backward_really_refits_and_records_validation_use(self):
        X, y = linear_sample(seed=31)
        V = {k: list(v) for k, v in X.items()}
        z = list(y)
        params = {k: p["default"] for k, p in models.catalog()["tree"]["params"].items()}
        with patch("risk_os.screening.models.explain", wraps=models.explain) as explain:
            selected, evidence, trace = screening.run(
                "tree", X, y, V, z, "shap_backward", 1,
                feature_info={"signal": {"iv": .5}, "noise": {"iv": .01}},
                params=params, seed=7,
            )
        self.assertEqual(len(selected), 1)
        self.assertEqual(evidence["implementation"], "native_shap_backward")
        self.assertEqual(evidence["input"]["transform"], "woe_v1")
        self.assertTrue(evidence["input"]["validation_used"])
        self.assertTrue(any(step["id"].startswith("shap_backward") for step in evidence["steps"]))
        self.assertGreaterEqual(explain.call_count, 1)
        self.assertEqual(len(trace), 1)
        self.assertEqual(trace[0]["feature"], selected[0])

    def test_unavailable_or_wrong_family_methods_are_rejected(self):
        X, y = linear_sample(40)
        V = {k: list(v) for k, v in X.items()}
        for algo, method in (("lr", "boruta"), ("tree", "lasso"), ("tree", "stepwise")):
            with self.subTest(algo=algo, method=method), self.assertRaises(ValueError):
                screening.run(algo, X, y, V, list(y), method, 1)

    def test_invalid_sizes_and_determinism(self):
        X, y = linear_sample(120, seed=41)
        V = {k: list(v) for k, v in X.items()}
        z = list(y)
        for limit in (0, 3, 1.5, True):
            with self.assertRaises(ValueError):
                screening.run("lr", X, y, V, z, "stepwise", limit)
        one = screening.run("lr", X, y, V, z, "stepwise", 1, seed=9)
        two = screening.run("lr", X, y, V, z, "stepwise", 1, seed=9)
        self.assertEqual(one, two)


if __name__ == "__main__":
    unittest.main()
