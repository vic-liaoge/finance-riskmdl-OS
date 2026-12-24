"""Synthetic acceptance tests. No network, vendor secret, or project CSV required."""
import json
import math
import unittest
from itertools import permutations
from unittest.mock import patch

from risk_os import evaluation as ev, insights


def synthetic():
    # 100 independent units in each score band, calibrated by construction.
    y, scores, months = bytearray(), [], []
    for k, count in enumerate((20, 40, 60, 80)):
        y.extend([1]*count + [0]*(100-count))
        scores.extend([count/100]*100)
        months.extend(["202501" if k < 2 else "2025-03"]*100)
    return y, scores, months, list(range(400))


class EvaluationTests(unittest.TestCase):
    def test_known_metrics(self):
        expected = dict(auc=.75, ks=.5, ap=5/6, brier=.325, lift10=2, top10_share=.25)
        for pairs in permutations(((.9,1),(.8,0),(.2,1),(.1,0))):
            p, y = zip(*pairs)
            m = ev.metrics(y,p)
            for key, val in expected.items():
                self.assertAlmostEqual(m[key],val)

    def test_ties_and_direction(self):
        for y in permutations([0,1,0,1]):
            m = ev.metrics(y,[.5]*4)
            self.assertEqual([m[k] for k in ("auc","ks","ap","lift5","top5_share")],
                             [.5,0,.5,1,1])
        r = ev.evaluate([1,0],[0,1])
        self.assertEqual(r["metrics"]["auc"],0)
        self.assertEqual(r["metrics"]["ks_sign"],-1)
        self.assertTrue(any("方向" in msg for msg in r["warnings"]))
        self.assertTrue(math.isfinite(r["metrics"]["logloss"]))

    def test_malformed_and_single_class(self):
        for y,p in [([],[]),([0,1],[.2]),([2],[.3]),([1],[math.nan]),([0],[-.1])]:
            with self.assertRaises(ValueError):
                ev.metrics(y,p)
        res = ev.evaluate([1]*20,[.8]*20)
        self.assertIsNone(res["metrics"]["auc"])
        self.assertIsNone(res["metrics"]["ap"])
        self.assertIsNone(res["metrics"]["ks"])
        self.assertIsNone(res["psi"])
        self.assertFalse(res["publishable"])

    def test_stability_and_score(self):
        self.assertEqual(ev.psi([90,10,0],[900,100,0]),0)
        self.assertGreater(ev.psi([90,10,0],[0,0,1]),0)
        for a,b in [([0],[1]),([1,1],[1]),([1,-1],[1,2])]:
            with self.assertRaises(ValueError):
                ev.psi(a,b)
        self.assertAlmostEqual(ev.score_from_pd(1/51),600)
        self.assertAlmostEqual(ev.score_from_pd(1/101),620)
        self.assertTrue(ev.score_from_pd(0)>ev.score_from_pd(1))

    def test_frozen_train_support(self):
        y,p,_,g = synthetic()
        train = ev.evaluate(y,[.5]*len(y),groups=g)
        shifted = ev.evaluate(y,p,groups=g,reference=train["reference"])
        self.assertEqual(shifted["reference"],train["reference"])
        self.assertEqual(train["psi"],0)
        self.assertGreater(shifted["psi"],0)
        self.assertIsNone(train["calibration"]["slope"])
        self.assertTrue(train["threshold"]["suppressed"])
        self.assertEqual(len(train["bands"]),1)

    def test_reliability_and_bands(self):
        y,p,months,g = synthetic()
        r = ev.evaluate(y,p,months,groups=g)
        self.assertTrue(r["publishable"])
        self.assertEqual([m["month"] for m in r["monthly"]],["202501","202503"])
        self.assertTrue(all(m["psi"]>0 for m in r["monthly"]))
        self.assertAlmostEqual(r["calibration"]["slope"],1.0)
        self.assertAlmostEqual(r["calibration"]["intercept"],0.0)
        self.assertEqual(r["threshold"]["share"],.5)
        self.assertAlmostEqual(r["threshold"]["precision"],.7)
        self.assertAlmostEqual(r["threshold"]["recall"],.7)
        self.assertEqual(sum(b["n"] for b in r["bands"]),400)
        self.assertEqual(sum(b["events"] for b in r["bands"]),200)
        self.assertEqual([b["rate"] for b in r["bands"]],[.8,.6,.4,.2])
        self.assertEqual(r["curve"][-1]["tpr"],1)
        self.assertEqual(r["curve"][-1]["fpr"],1)
        self.assertTrue(all(a["fpr"]<=b["fpr"] for a,b in zip(r["curve"],r["curve"][1:])))
        json.dumps(r,allow_nan=False)

    def test_clustered_interval_reproducible(self):
        y,p,_,g = synthetic()
        a = ev.evaluate(y,p,groups=g)["rate_interval"]
        if a is None:
            self.skipTest("binomialvariate requires Python 3.12+")
        self.assertEqual(a,ev.evaluate(y,p,groups=g)["rate_interval"])
        self.assertEqual(a["unit"],"customer")
        self.assertLess(a["low"],.5)
        self.assertGreater(a["high"],.5)

    def test_suppression_and_complement(self):
        y,p,_,g = synthetic()
        months = ["202501"]*3 + ["202502"]*197 + ["202503"]*200
        r = ev.evaluate(y,p,months,groups=g)
        self.assertEqual([x["n"] for x in r["monthly"]],[None,None,200])
        self.assertEqual(r["monthly"][0]["events"],None)
        duplicate = ev.evaluate(y,p,months,groups=[0]*len(y))
        self.assertEqual(duplicate["bands"],[])
        self.assertEqual(duplicate["monthly"],[])
        self.assertFalse(duplicate["publishable"])
        self.assertFalse(ev.evaluate(y,p)["publishable"])
        with self.assertRaises(ValueError):
            ev.evaluate(y,p,months=["malicious"]*len(y))
        with self.assertRaises(ValueError):
            ev.evaluate(y,p,groups=[0])


class InsightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        y,p,months,g = synthetic()
        valid = ev.evaluate(y,p,months,groups=g)
        cls.state = dict(strict=True, id="PRIVATE_ID", name="PRIVATE_NAME",
                         business={"label":"PRIVATE_LABEL"}, selected=["PRIVATE_FEATURE"],
                         shap={"importance":[{"feature":"PRIVATE_FEATURE","value":1}]},
                         training={"algo":"lr","train":valid,"validation":valid},
                         test={"metrics":{"rate":.1234567,"unknown":"PRIVATE_HOLDOUT"}})
        cls.facts = insights.summary(cls.state)

    def test_private_projection(self):
        self.assertEqual(set(self.facts),{"status","train","validation"})
        self.assertEqual(set(self.facts["validation"]),{"auc","ap","ks","brier","rate"})
        self.assertEqual(insights.summary({}),{"status":"insufficient_support"})
        body = json.dumps(insights.preview("openai","",self.facts))
        for marker in ("PRIVATE", "0.1234567", "threshold", "events", "reference"):
            self.assertNotIn(marker,body)

    @patch("risk_os.insights._post")
    def test_vendor_no_disclosure(self, post):
        for invalid in ({},dict(self.facts, path="unsafe"),
                        dict(self.facts,validation=dict(self.facts["validation"],auc=.12345)),
                        dict(self.facts,validation=dict(self.facts["validation"],ks=math.inf))):
            insights.interpret("openai","placeholder","",invalid)
        insights.interpret("openai","placeholder","not-registered",self.facts)
        insights.interpret("https://not-allowed.invalid","placeholder","",self.facts)
        insights.interpret("local","placeholder","",self.facts)
        insights.interpret("kimi","","",self.facts)
        post.assert_not_called()

    @patch("risk_os.insights._post")
    def test_all_providers(self, post):
        post.return_value = {"topics":["ranking","stability"]}
        for key,(host,path,models) in insights.PROVIDERS.items():
            body = insights.preview(key,models[0],self.facts)
            text = insights.interpret(key,"placeholder",models[0],self.facts)
            self.assertIn("模型建议",text)
            self.assertNotIn("placeholder",str(body))
            post.assert_called_with(host,path,"placeholder",body)
        self.assertEqual(post.call_count,4)

    @patch("risk_os.insights._post")
    def test_reject_injected_responses(self, post):
        for reply in ({"topics":["ranking","0.9999"]},{"topics":["ranking","ranking"]},
                      {"topics":["ranking","stability"],"comment":"PRIVATE"}):
            post.return_value = reply
            result = insights.interpret("deepseek","placeholder","",self.facts)
            self.assertIn("本地规则",result)
            self.assertNotIn("0.9999",result)
            self.assertNotIn("PRIVATE",result)
        post.side_effect = TimeoutError("PRIVATE")
        self.assertNotIn("PRIVATE",insights.interpret("deepseek","placeholder","",self.facts))

    @patch("risk_os.insights.HTTPSConnection")
    def test_http_error_is_not_forwarded(self, connection):
        client = connection.return_value
        for code in (301,401,429,500):
            client.getresponse.return_value.status = code
            out = insights.interpret("kimi","placeholder","",self.facts)
            self.assertIn("本地规则",out)
            self.assertNotIn("placeholder",out)
        self.assertEqual(client.request.call_count,4)
        self.assertEqual(client.close.call_count,4)

    def test_local_report(self):
        for state in ({},self.state):
            r = insights.report(state)
            self.assertEqual(len(r["sections"]),7)
            self.assertIn("草稿",r["title"])
            self.assertIn("证据",r["sections"][0]["body"])
            self.assertNotIn("PRIVATE_HOLDOUT",str(r))
            self.assertNotIn("PRIVATE_FEATURE",str(r))


if __name__ == "__main__":
    unittest.main()
