"""Service to UI contract tests. No browser, network or external business data."""
from pathlib import Path
import io
import json
import shutil
import subprocess
import tempfile
import unittest

from risk_os.config import FILE,defaults
from risk_os.server import Application, web_view
from risk_os.store import token
from risk_os.workflow import Engine
from risk_os.evaluation import evaluate
from scripts.sync_spec import parse

BASE=Path(__file__).resolve().parents[1]


class WebTests(unittest.TestCase):
    def test_defaults_whitelist(self):
        def block(text):
            return '<!-- RISK_OS_DEFAULTS_START -->\n```json\n'+text+'\n```\n<!-- RISK_OS_DEFAULTS_END -->'
        src=FILE.read_text()
        self.assertEqual(parse(block(src)),defaults())
        for bad in (block(src)*2,block(src.replace('{','{"seed":42,',1)),"missing"):
            with self.assertRaises(ValueError):
                parse(bad)
        for change in (dict(split_ratios=[50,30,10]),dict(threshold=True),dict(algorithm="fake"),
                       dict(shap_limit=1),dict(report_days=91),dict(permit_export=True),dict(seed=-1)):
            with self.assertRaises(ValueError):
                parse(block(json.dumps({**defaults(),**change})))

    def test_whole_group_suppression(self):
        y=[0,1]*15+[1,0]*15
        v=evaluate(y,[.9]*30+[.1]*30,groups=list(range(30))*2)
        self.assertFalse(v['publishable'])
        self.assertIsNone(v['metrics']['lift10'])
        self.assertIsNone(v['metrics']['top5_share'])

    def test_html_assets(self):
        for page in ('index','review'):
            import re
            html=(BASE/'web'/(page+'.html')).read_text(encoding='utf8')
            self.assertEqual(len(set(re.findall(r' id="(.*?)"',html))),html.count(' id="'))
            for ref in re.findall(r'(?:src|href)="/([^"]+)"',html):
                self.assertTrue((BASE/'web'/ref).is_file())
            self.assertNotIn('https://',html)

    @unittest.skipUnless(shutil.which('node'),'Node needed for JS unit tests')
    def test_views_with_live_engine_snapshots(self):
        with tempfile.TemporaryDirectory() as home:
            e=Engine(home)
            try:
                app=Application(e,12345)
                s=app.api('/api/demo',{})
                pid=s['id']
                fixtures=[web_view(s)]
                for action,args in [
                    ('freeze',{'config':dict(target='target',date='application_date',group='customer_id',mode='ratio')}),
                    ('analyze',{}),('train',dict(algo='lr',selected=['debt_ratio','queries','income_band'])),
                    ('explain',dict(limit=500,stratified=True)),('lock',dict(confirm=True)),
                    ('evaluate',dict(confirm=True)),('report',dict(days=7))
                ]:
                    e.submit(pid,fixtures[-1]['revision'],token(),action,args,wait=True)
                    fixtures.append(app.api('/api/state',dict(project=pid)))
                report=app.api('/api/review',dict(id=fixtures[-1]['report']['id']))
                self.assertNotIn('reference',report['training']['validation'])
                self.assertNotIn('source_digest',report)
                self.assertNotIn('rules',report)
                self.assertNotIn('trials',report['training'])
                packet=dict(init=app.api('/api/init',{}),states=fixtures,report=report)
                proc=subprocess.run(['node',str(BASE/'tests'/'views.cjs')],
                    capture_output=True,text=True,input=json.dumps(packet),timeout=12)
                self.assertEqual(proc.returncode,0,proc.stderr[:1600])
                self.assertIn("UI contract OK",proc.stdout)
            finally:
                e.close()


if __name__=='__main__':
    unittest.main()
