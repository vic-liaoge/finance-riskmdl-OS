import io
import tempfile
import unittest
from pathlib import Path
from uuid import uuid4

from risk_os.store import Problem
from risk_os.workflow import Engine
from tests.test_workflow import SPLIT, sample

class V2Iteration(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.engine=Engine(Path(self.tmp.name))
        self.addCleanup(self.engine.close)

    def run_stage(self,pid,action,**args):
        rev=self.engine.state(pid)["revision"]
        jid=self.engine.submit(pid,rev,uuid4().hex,action,args,wait=True)
        job=self.engine.job(jid)
        self.assertEqual(job["status"],"succeeded",job)
        return self.engine.state(pid)

    def ready(self):
        raw=sample()
        pid=self.engine.import_data(io.BytesIO(raw),len(raw),"iteration.csv")["id"]
        self.run_stage(pid,"freeze",config=SPLIT)
        self.run_stage(pid,"analyze",rules={})
        return pid

    def test_attach_hash_and_size_guard(self):
        pid=self.engine.import_data(io.BytesIO(sample()),len(sample()),"base.csv")["id"]
        attached=self.engine.attach_data(pid,io.BytesIO(b"a,b\n1,2\n"),8,"extra.csv")
        self.assertEqual(len(attached["sha256"]),64)
        with self.assertRaises(Problem):
            self.engine.import_data(io.BytesIO(b"x"),201*1024**2,"too-large.csv")

    def test_training_screening_trace_is_training_only(self):
        pid=self.ready()
        state=self.run_stage(pid,"train",selected=["ratio","count_num"],algo="lr",method="fixed",
                             budget=1,space={},objective="ap",selection_method="stepwise",max_features=1)
        self.assertEqual(state["training"]["selection_method"],"stepwise")
        self.assertEqual(len(state["selected"]),1)
        self.assertEqual(len(state["training"]["screening_trace"]),1)
        self.assertEqual(state["training"]["candidate_features"],["ratio","count_num"])

    def test_reband_loads_model_and_probability_cuts(self):
        pid=self.ready()
        self.run_stage(pid,"train",selected=["ratio","count_num"],algo="lr",method="fixed",
                       budget=1,space={},objective="ap")
        state=self.run_stage(pid,"reband",band_count=10,band_cuts=[.2,.5,.8])
        self.assertEqual(state["band_config"]["cuts"],[.2,.5,.8])
        self.assertGreaterEqual(len(state["training"]["validation"]["bands"]),1)

if __name__=='__main__':
    unittest.main()
