"""Cross-stage regressions using temporary stores and deterministic generated data."""
import io
import json
from pathlib import Path
import random
import tempfile
from threading import Event
import unittest
from unittest.mock import patch
from uuid import uuid4

from risk_os import features, insights
from risk_os.store import Problem
from risk_os.workflow import Engine


SPLIT = {
    "target":"target", "group":"customer_id", "mode":"flag", "flag":"split_flag",
    "flag_map":{"A":"train", "B":"validation", "C":"test"}
}
SELECTION = ["ratio","count_num"]


def sample(change_holdout=False, reorder=False):
    rng = random.Random(781)
    rows = []
    for i in range(1200):
        tag = "A" if i<700 else ("B" if i<950 else "C")
        ratio = rng.randint(0,99)
        count = rng.randint(0,8)
        event = int(rng.random() < (0.10+0.003*ratio+0.013*count))
        if tag=="C" and change_holdout:
            ratio, count, event = 400-ratio, count+20, 1-event
        rows.append(f"HIDDEN_CUSTOMER_{i},{tag},{event},{ratio},{count}")
    if reorder:
        rows.reverse()
    return ("customer_id,split_flag,target,ratio,count_num\n"+"\n".join(rows)+"\n").encode()


class Workflow(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.engine = Engine(self.root)
        self.addCleanup(self.engine.close)

    def upload(self, raw=None, strict=True):
        raw = raw if raw is not None else sample()
        state = self.engine.import_data(io.BytesIO(raw),len(raw),"Private test",strict=strict)
        return state["id"]

    def run_stage(self, pid, action, **args):
        revision = self.engine.state(pid)["revision"]
        jid = self.engine.submit(pid,revision,uuid4().hex,action,args,wait=True)
        self.assertEqual(self.engine.job(jid)["status"],"succeeded")
        state = self.engine.state(pid)
        self.assertEqual(state["revision"],revision+1)
        return state

    def freeze(self, pid):
        return self.run_stage(pid,"freeze",config=SPLIT)

    def train(self, pid):
        self.run_stage(pid,"analyze",rules={"ratio":{"cuts":[20,40,70],"upper":95}})
        return self.run_stage(pid,"train",selected=SELECTION,algo="lr",method="grid",
                              budget=2,space={"C":[0.1,1.0]},objective="ap")

    def test_idempotent_retries_stale_revision_and_strict_split(self):
        pid = self.upload()
        revision = self.engine.state(pid)["revision"]
        cmd = (pid,revision,uuid4().hex,"freeze")
        jid = self.engine.submit(*cmd,{"config":SPLIT},wait=True)
        self.assertEqual(jid,self.engine.submit(*cmd,{"config":SPLIT},wait=True))
        with self.assertRaises(Problem):
            self.engine.submit(*cmd,{"config":{"target":"target"}},wait=True)
        with self.assertRaises(Problem):
            self.engine.submit(pid,revision,uuid4().hex,"analyze",{},wait=True)
        with self.assertRaises(Problem):
            self.freeze(pid)
        state = self.engine.state(pid)
        self.assertEqual(state["revision"],revision+1)
        self.assertEqual(state["stage"],"frozen")
        self.assertEqual(sum(r["action"]=="freeze" for r in state["audit"]),1)
        self.assertEqual(state["summary"]["profile"]["n"],950)
        self.assertNotIn("test",state["summary"]["counts"])
        self.assertNotIn("n",state["dataset"])
        self.assertNotIn("HIDDEN_CUSTOMER",json.dumps(state))

    def test_decline_role_columns_preconditions_and_forbidden_objective(self):
        pid = self.upload()
        with self.assertRaises(Problem):
            self.run_stage(pid,"train",selected=SELECTION,algo="tree")
        self.freeze(pid)
        state = self.run_stage(pid,"analyze")
        for invalid in ({"selected":["target"]}, {"selected":["customer_id"]},
                        {"selected":["split_flag"]}, {"objective":"test"},
                        {"objective":"oot"}, {"params":{"unknown_key":True}},
                        {"selected":["ratio","ratio"]}):
            args = dict(algo="tree",selected=SELECTION)
            args.update(invalid)
            with self.subTest(invalid=invalid),self.assertRaises(ValueError):
                self.run_stage(pid,"train",**args)
        self.assertEqual(self.engine.state(pid)["revision"],state["revision"])
        self.assertNotIn("training",self.engine.state(pid))

    def test_test_label_and_feature_mutation_cannot_influence_training(self):
        observations = []
        seen = []
        open_file = Path.open
        for mutate in (False,True):
            pid = self.upload(sample(change_holdout=mutate))
            s = self.freeze(pid)
            folder = self.root/pid
            test_dir = folder/s["split"]/"test"
            def check_reads(path,*args,**kwargs):
                if path == folder/"source.csv" or test_dir in path.parents:
                    seen.append(path.name)
                return open_file(path,*args,**kwargs)
            with patch.object(Path,"open",check_reads):
                trained = self.train(pid)
                explained = self.run_stage(pid,"explain",limit=100,stratified=True)
            run = trained["training"]
            observations.append((trained["summary"], trained["features"], run["trials"],
                                 run["winner"], run["params"], run["validation"],
                                 explained["shap"], insights.summary(explained),
                                 (folder/trained["pipeline"]/"pipeline.json").read_bytes(),
                                 (folder/trained["run"]/"model.json").read_bytes()))
        self.assertEqual(seen,[])
        self.assertEqual(observations[0],observations[1])

    def test_explain_only_after_fit_and_before_holdout_only_validation(self):
        pid = self.upload()
        self.freeze(pid)
        trained = self.train(pid)
        with self.assertRaises(Problem):
            self.run_stage(pid,"evaluate",confirm=True)
        with self.assertRaises(Problem):
            self.run_stage(pid,"lock",confirm=False)
        with self.assertRaises(Problem):
            self.run_stage(pid,"explain",limit=1)
        with self.assertRaises(Problem):
            self.run_stage(pid,"explain",part="test")
        for size in (40,100):
            s = self.run_stage(pid,"explain",limit=size,stratified=True)
            self.assertEqual(s["shap"]["n"],size)
            self.assertLessEqual(s["shap"]["max_error"],1e-5)
            self.assertEqual(s["training"],trained["training"])
            self.assertEqual(s["holdout"]["state"],"unused")
        self.run_stage(pid,"lock",confirm=True)
        with self.assertRaises(Problem):
            self.run_stage(pid,"evaluate",confirm=False)
        final = self.run_stage(pid,"evaluate",confirm=True)
        self.assertEqual(final["holdout"]["state"],"evaluated")
        self.assertEqual(final["test"]["metrics"]["n"],250)
        self.assertEqual(insights.summary(final),insights.summary(trained))
        self.assertEqual(insights.summary(final)["status"],"development_only")
        self.assertNotIn("test",insights.summary(final))
        s = self.run_stage(pid,"explain",part="test",limit=80)
        self.assertEqual(s["shap"]["part"],"test")
        self.assertEqual(s["test"],final["test"])
        with self.assertRaises(Problem):
            self.run_stage(pid,"evaluate",confirm=True)

    def test_failed_holdout_read_stays_open_only_to_same_candidate(self):
        pid = self.upload()
        self.freeze(pid)
        self.train(pid)
        self.run_stage(pid,"lock",confirm=True)
        with patch.object(features,"transform",side_effect=RuntimeError("PRIVATE_SENTINEL")):
            with self.assertRaises(RuntimeError):
                self.run_stage(pid,"evaluate",confirm=True)
        state = self.engine.state(pid)
        self.assertEqual(state["holdout"]["state"],"opened")
        self.assertNotIn("PRIVATE_SENTINEL",str(state["job"]))
        self.assertNotIn("test",state)
        other = self.upload()
        self.freeze(other)
        self.train(other)
        self.run_stage(other,"lock",confirm=True)
        with self.assertRaises(Problem):
            self.run_stage(other,"evaluate",confirm=True)
        self.assertEqual(self.run_stage(pid,"evaluate",confirm=True)["stage"],"evaluated")
        self.assertEqual(self.engine.state(other)["holdout"]["state"],"evaluated")

    def test_reupload_cannot_reset_consumed_holdout(self):
        pid = self.upload()
        self.freeze(pid)
        self.train(pid)
        self.run_stage(pid,"lock",confirm=True)
        self.run_stage(pid,"evaluate",confirm=True)
        second = self.upload()
        self.assertEqual(self.engine.state(second)["holdout"]["state"],"evaluated")
        self.freeze(second)
        self.train(second)
        self.run_stage(second,"lock",confirm=True)
        with self.assertRaises(Problem):
            self.run_stage(second,"evaluate",confirm=True)

    def test_reordered_reupload_and_mutated_source_do_not_repartition(self):
        pid = self.upload()
        self.run_stage(pid,"freeze",config={"target":"target"})
        other = self.upload(sample(reorder=True))
        with self.assertRaises(Problem):
            self.run_stage(other,"freeze",config={"target":"target"})
        self.assertEqual(self.engine.state(other)["stage"],"imported")
        third = self.upload(sample(change_holdout=True))
        (self.root/third/"source.csv").write_bytes(sample())
        with self.assertRaises(Problem):
            self.freeze(third)
        self.assertEqual(self.engine.state(third)["stage"],"imported")

    def test_exploration_is_disclosed_after_reupload(self):
        self.upload(strict=False)
        pid = self.upload(strict=True)
        self.assertTrue(self.engine.state(pid)["holdout"]["exposed"])
        self.freeze(pid)
        self.train(pid)
        self.run_stage(pid,"lock",confirm=True)
        evaluated = self.run_stage(pid,"evaluate",confirm=True)
        self.assertTrue(evaluated["exploratory"])

    def test_snapshot_survives_feature_edit_revocation_and_expiry(self):
        pid = self.upload()
        self.freeze(pid)
        self.train(pid)
        reported = self.run_stage(pid,"report",days=1)
        rid = reported["report"]["id"]
        report = self.engine.report(rid)
        self.assertTrue(report["content"])
        self.assertNotIn("HIDDEN_CUSTOMER",str(report))
        changed = self.run_stage(pid,"analyze",rules={"ratio":{"cuts":[10,50,75]}})
        for key in ("training","shap","locked","test","report","run"):
            self.assertNotIn(key,changed)
        old = self.engine.state(pid,reported["revision"])
        self.assertEqual(old["pipeline"],reported["pipeline"])
        self.assertNotEqual(old["pipeline"],changed["pipeline"])
        self.assertEqual(self.engine.report(rid),report)
        with patch("risk_os.store.time.time",return_value=report["expiry"]+1):
            with self.assertRaises(Problem):
                self.engine.report(rid)
        self.engine.report(rid,revoke=True)
        with self.assertRaises(Problem):
            self.engine.report(rid)

    def test_damaged_evidence_is_blocked_before_holdout(self):
        pid=self.upload()
        self.freeze(pid)
        self.train(pid)
        s=self.run_stage(pid,"lock",confirm=True)
        for stage,name in (("pipeline","pipeline.json"),("run","model.json")):
            path=self.root/pid/s[stage]/name
            original=path.read_bytes()
            path.write_text('{"unexpected":true}')
            for action in ("report","evaluate","explain"):
                with self.assertRaisesRegex(Problem,"版本不一致"):
                    self.run_stage(pid,action,confirm=True)
            self.assertEqual(self.engine.state(pid)["holdout"]["state"],"unused")
            path.write_bytes(original)
        self.assertTrue(self.run_stage(pid,"evaluate",confirm=True)["test"])

    def test_gap_rule_boundary(self):
        for auc,ks,expected in ((.8,.4,False),(.801,.4,True),(.8,.401,True)):
            facts={"train":{"auc":auc,"ks":ks},"validation":{"auc":.75,"ks":.3,"rate":.1}}
            self.assertEqual("gap" in insights._topics(facts),expected)

    def test_cancellation_does_not_publish_partial_work(self):
        pid = self.upload()
        s = self.freeze(pid)
        gate = Event()
        self.engine.pool.submit(gate.wait,5)
        try:
            jid = self.engine.submit(pid,s["revision"],uuid4().hex,"analyze",{})
            with self.assertRaises(Problem):
                self.engine.submit(pid,s["revision"],uuid4().hex,"analyze",{})
            self.engine.job(jid,cancel=True)
        finally:
            gate.set()
        # One worker, so this barrier waits for cancellation without timing guesses.
        self.engine.pool.submit(lambda:None).result(timeout=10)
        self.assertEqual(self.engine.job(jid)["status"],"cancelled")
        self.assertEqual(self.engine.state(pid)["revision"],s["revision"])
        self.assertFalse((self.root/pid/jid).exists())

    def test_failed_commit_rolls_back_revision(self):
        pid = self.upload()
        s = self.freeze(pid)
        audit = self.engine.audit
        def fail_commit(connection,project,action,ref=""):
            if action=="analyze":
                raise OSError("audit unavailable")
            audit(connection,project,action,ref)
        with patch.object(self.engine,"audit",side_effect=fail_commit):
            with self.assertRaises(OSError):
                self.run_stage(pid,"analyze")
        state = self.engine.state(pid)
        self.assertEqual(state["revision"],s["revision"])
        self.assertEqual(state["job"]["status"],"failed")
        self.assertFalse((self.root/pid/state["job"]["id"]).exists())


if __name__ == "__main__":
    unittest.main()
