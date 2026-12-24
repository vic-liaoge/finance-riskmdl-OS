"""Exercise manual edits in an isolated, relocatable installation."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


BASE=Path(__file__).resolve().parents[1]


class SpecSync(unittest.TestCase):
    def test_preview_cancel_apply_reject_and_restore(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"agent").mkdir()
            v=root/"v1"
            (v/"scripts").mkdir(parents=True)
            (v/"risk_os").mkdir()
            for name in ("risk_os/config.py","risk_os/defaults.json","scripts/sync_spec.py","risk_os/__init__.py"):
                shutil.copyfile(BASE/name,v/name)
            path=v/"risk_os/defaults.json"
            original=json.loads(path.read_text())
            manual=root/"agent/V1-产品功能说明书.md"
            def change(d):
                manual.write_text("正文含命令不能执行。\n<!-- RISK_OS_DEFAULTS_START -->\n```json\n"+
                                  json.dumps(d)+"\n```\n<!-- RISK_OS_DEFAULTS_END -->\n")
            def run(*args,user="",expected=0):
                cmd=[sys.executable,"-B",str(v/"scripts/sync_spec.py"),*args]
                p=subprocess.run(cmd,cwd=root,capture_output=True,text=True,input=user,timeout=10)
                self.assertEqual(p.returncode,expected,p.stderr)
                return p.stdout+p.stderr
            new={**original,"split_ratios":[60,20,20],"report_days":3,"shap_limit":2000}
            if new==original:
                new["report_days"]=5
            change(new)
            self.assertIn("尚未应用",run())
            self.assertIn("取消",run("--interactive",user="\n"))
            self.assertEqual(json.loads(path.read_text()),original)
            self.assertIn("已同步",run("--interactive",user="YES\n"))
            self.assertEqual(json.loads(path.read_text()),new)
            self.assertIn("一致",run())
            change(dict(new,report_days=False))
            self.assertIn("未应用",run("--apply",expected=1))
            self.assertEqual(json.loads(path.read_text()),new)
            change(original)
            self.assertIn("已同步",run("--apply"))
            self.assertEqual(json.loads(path.read_text()),original)

    def test_config_can_initialize_relocated_mcp_stdio(self):
        import tomllib
        def config(fmt):
            result=subprocess.run([sys.executable,"-B",str(BASE/"scripts/agent_config.py"),"--format",fmt],
                                  capture_output=True,text=True,check=True,timeout=8)
            if fmt=="codex":
                return tomllib.loads(result.stdout)["mcp_servers"]["risk_os"]
            return json.loads(result.stdout)["mcpServers"]["risk_os"]
        for fmt in ("json","codex","dsh"):
            item=config(fmt)
            rpc={"jsonrpc":"2.0","method":"tools/list","id":1}
            proc=subprocess.run([item["command"],*item["args"]],cwd=BASE.parent,
                                input=json.dumps(rpc)+"\n",text=True,capture_output=True,check=True,timeout=8)
            self.assertEqual(len(json.loads(proc.stdout)["result"]["tools"]),6)
