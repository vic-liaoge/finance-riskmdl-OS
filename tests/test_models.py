"""Run from v1 with python3 -B -m unittest discover -s tests -p 'test_models.py'."""
from array import array
import itertools
import json
import math
import os
import random
from unittest.mock import patch
import unittest

from risk_os import models


def fixture():
    x = array("d", (float(i % 9)-4 for i in range(360)))
    z = array("d", ((i // 9) % 5 for i in range(360)))
    return {"feature_x":x, "noise":z}, bytearray(t>=0 for t in x)


class Learners(unittest.TestCase):
    def setUp(self):
        self.X, self.y = fixture()

    def check_learner(self, algo, params):
        progress = []
        model = models.fit(algo,self.X,self.y,params,
                           progress=lambda fraction,message:progress.append(fraction))
        stored = json.loads(json.dumps(model,allow_nan=False))
        self.assertEqual(progress[0],0)
        self.assertEqual(progress[-1],1)
        self.assertEqual(sorted(progress),progress)
        scores = models.predict(stored,self.X)
        self.assertEqual(len(scores),len(self.y))
        self.assertTrue(all(0<=v<=1 for v in scores))
        self.assertGreater(scores[8],scores[0])
        self.assertEqual(scores,models.predict(model,dict(reversed(list(self.X.items())))))
        details = models.explain(stored,self.X,self.y,limit=100,seed=75)
        self.assertEqual(details["n"],100)
        self.assertLessEqual(details["max_error"],1e-5)
        self.assertEqual(details["importance"][0]["feature"],"feature_x")
        self.assertEqual(len(details["importance"]),2)
        self.assertNotIn("rows",details)
        self.assertNotIn("predictions",details)

    def test_standard_library_models(self):
        for algo,p in (("lr",{}),("tree",{}),("gbdt",{"n_estimators":12})):
            with self.subTest(algo=algo):
                self.check_learner(algo,p)

    def test_xgboost(self):
        if not models.catalog()["xgb"]["available"]:
            self.skipTest("optional XGBoost unavailable")
        self.check_learner("xgb",dict(n_estimators=12,colsample_bytree=1.0))

    def test_lightgbm(self):
        if not models.catalog()["lgb"]["available"]:
            self.skipTest("optional LightGBM unavailable")
        self.check_learner("lgb",dict(n_estimators=12,min_child_samples=10))

    def test_unavailable_is_not_silently_replaced(self):
        for algo in ("xgb","lgb"):
            if not models.catalog()[algo]["available"]:
                with self.assertRaises(ValueError):
                    models.fit(algo,self.X,self.y,{})

    def test_linear_closed_form_and_gradient(self):
        model = models.fit("lr",self.X,self.y,{"C":0.4})
        scores = models.predict(model,self.X)
        self.assertTrue(model["converged"])
        self.assertLess(abs(sum(scores)-sum(self.y)),1e-4)
        for coef,mean,col in zip(model["coef"],model["means"],self.X.values()):
            variance = sum((x-mean)**2 for x in col)/len(col)
            derivative = sum((x-mean)*(p-y) for x,p,y in zip(col,scores,self.y))
            derivative += coef*variance/0.4
            self.assertLess(abs(derivative),1e-3)
        _,baseline,shap = models._local_shap(model)
        row = [col[3] for col in self.X.values()]
        phi,z = shap(row)
        self.assertAlmostEqual(sum(phi)+baseline,z)
        self.assertAlmostEqual(phi[0],(row[0]-model["means"][0])*model["coef"][0])

    def test_one_class_and_invalid_features(self):
        with self.assertRaises(ValueError):
            models.fit("tree",self.X,bytearray(len(self.y)),{})
        model = models.fit("tree",self.X,self.y,{})
        for invalid in ({"feature_x":[1]}, {"feature_x":[1],"noise":[1,2]},
                        {"feature_x":[math.inf],"noise":[1]},
                        {"feature_x":[math.nan],"noise":[1]},
                        {**self.X,"unknown":self.y}):
            with self.assertRaises(ValueError):
                models.predict(model,invalid)

    def test_constants_and_single_output(self):
        X = {"constant":[3]*100}
        y = bytearray([0]*90+[1]*10)
        for algo in ("lr","tree","gbdt"):
            p = {"n_estimators":4} if algo=="gbdt" else {}
            model = models.fit(algo,X,y,p)
            self.assertAlmostEqual(models.predict(model,X)[0],0.1)
            report = models.explain(model,X,y,limit=1000)
            self.assertEqual(report["n"],100)
            self.assertEqual(report["importance"][0]["value"],0.0)

    def test_path_shap_matches_all_coalitions(self):
        # Feature 0 appears twice on the same path. Feature 2 is a dummy.
        tree = [0, 1.5, 0.7, [1, 2.0, 0.4, 0.1, [0, 1.0, 0.25, 0.3, 0.2]], 0.9]
        model = dict(algo="tree",trees=[tree],intercept=0.0)
        _,baseline,shap = models._local_shap(model)
        for row in itertools.product((0.5,1.0,1.25,2.0),(1.0,3.0),(1.0,)):
            def coalition(present,node=tree):
                if not isinstance(node,list):
                    return node
                j,cut,left,yes,no = node
                if j in present:
                    return coalition(present,yes if row[j]<=cut else no)
                return left*coalition(present,yes)+(1-left)*coalition(present,no)
            oracle = [0.0]*3
            for order in itertools.permutations(range(3)):
                mask = set()
                previous = coalition(mask)
                for j in order:
                    mask.add(j)
                    current = coalition(mask)
                    oracle[j] += (current-previous)/6
                    previous = current
            effects,score = shap(row)
            self.assertAlmostEqual(baseline,coalition(set()))
            self.assertAlmostEqual(score,coalition(set(range(3))))
            for actual,expected in zip(effects,oracle):
                self.assertAlmostEqual(actual,expected)

    def test_stratified_population_weight(self):
        X = {"flag":[0]*480+[1]*20}
        y = bytearray(X["flag"])
        model = models.fit("tree",X,y,{})
        d = models.explain(model,X,y,limit=30,stratified=True)
        self.assertEqual(d["events"],15)
        self.assertAlmostEqual(d["importance"][0]["mean"],0.0)
        self.assertAlmostEqual(d["importance"][0]["value"],2*0.96*0.04)
        self.assertEqual(d,models.explain(model,X,y,limit=30,stratified=True))
        with self.assertRaises(ValueError):
            models.explain(model,X,y,limit=1,stratified=True)

    def test_tied_scores_and_acceleration_parity(self):
        rng = random.Random(728)
        X = {str(j): array("d", rng.choices(range(10+j),k=1500)) for j in range(6)}
        # Rows come in identical pairs, deliberately including many score ties.
        for col in X.values():
            col[1::2] = col[::2]
        y = bytearray(rng.random() < (0.1 + v/19) for v in X["0"])
        for algo, params in (("tree",{"max_depth":6}),
                             ("gbdt",{"n_estimators":8,"subsample":0.7})):
            model = models.fit(algo,X,y,params)
            scores = models.predict(model,X)
            self.assertEqual(scores[::2], scores[1::2])
            with patch.dict(os.environ,{"RISK_OS_ACCELERATE":"0"}):
                plain = models.fit(algo,X,y,params)
            self.assertEqual(model,plain)
            self.assertEqual(models.predict(plain,X),scores)
            report = models.explain(model,X,y,limit=200,stratified=True)
            self.assertLess(report["max_error"],1e-10)

    def test_cancel(self):
        class Cancelled(Exception):
            pass
        def cancel(fraction,message):
            if fraction>0:
                raise Cancelled
        for algo in ("lr","tree","gbdt"):
            with self.assertRaises(Cancelled):
                models.fit(algo,self.X,self.y,{},progress=cancel)
        model = models.fit("lr",self.X,self.y,{})
        with self.assertRaises(Cancelled):
            models.explain(model,self.X,self.y,progress=cancel)


class Search(unittest.TestCase):
    def test_catalog_defaults(self):
        catalog = models.catalog()
        self.assertEqual(set(catalog),{"lr","tree","gbdt","xgb","lgb"})
        for algo, spec in catalog.items():
            defaults = {k:s["default"] for k,s in spec["params"].items()}
            self.assertEqual(models.candidates(algo,{},"fixed",{},1),[defaults])
            choices = {k:s["space"] for k,s in spec["params"].items()}
            self.assertTrue(models.candidates(algo,{},"grid",choices,3))

    def test_validation(self):
        for args in [
            ("lr",{"C":0},"fixed",{},1), ("lr",{"C":True},"fixed",{},1),
            ("lr",{"max_iter":2.2},"fixed",{},1), ("tree",{"C":1},"fixed",{},1),
            ("lr",{},"fixed",{"C":[1]},1), ("lr",{},"random",{},1),
            ("tree",{},"grid",{"max_depth":[None]},2),
            ("tree",{},"grid",{"max_depth":[2]},51),
            ("lgb",{},"grid",{"max_depth":[2],"num_leaves":[15]},4),
            ("lgb",{"max_depth":3,"num_leaves":15},"fixed",{},1),
            ("lr",{},"grid",{"C":[math.nan]},3),
            ("gbdt",{},"bad",{},4),
        ]:
            with self.subTest(args=args),self.assertRaises(ValueError):
                models.candidates(*args)

    def test_grid_random_constraints(self):
        space = {"max_depth":[2,3,4,4],"num_leaves":[4,7,12]}
        grid = models.candidates("lgb",{},"grid",space,50)
        self.assertEqual(len(grid),6)
        self.assertTrue(all(p["num_leaves"]<=2**p["max_depth"] for p in grid))
        options = models.candidates("lgb",{},"random",space,4,seed=17)
        self.assertEqual(options,models.candidates("lgb",{},"random",space,4,seed=17))
        self.assertEqual(len({tuple(p.items()) for p in options}),4)

    def test_optional_tpe(self):
        space = {"C":[0.1,0.5,1.0,2.0]}
        if not models.tpe_available():
            with self.assertRaises(ValueError):
                models.tpe_candidate("lr",{},space,[])
            self.skipTest("optional Optuna unavailable")
        history = []
        for _ in range(4):
            p = models.tpe_candidate("lr",{},space,history)
            self.assertNotIn(p,[previous for previous,_ in history])
            history.append((p,-abs(p["C"]-1)))
        with self.assertRaises(ValueError):
            models.tpe_candidate("lr",{},space,history)


if __name__ == "__main__":
    unittest.main()
