"""Exercise actual HTTP parsing and stdio framing without opening a listening port."""
import http.client
import json
import os
import socket
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from risk_os import insights, mcp
from risk_os.server import Application, Handler
from risk_os.workflow import Engine


ROOT = Path(__file__).resolve().parents[1]


def rpc(method, params=None, request_id=1):
    return {"jsonrpc": "2.0", "method": method, "params": params or {}, "id": request_id}


def call(name, **args):
    return rpc("tools/call", {"name": "risk_"+name, "arguments": args})


class LocalProtocol(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.engine = Engine(self.home)
        self.addCleanup(self.engine.close)
        self.app = Application(self.engine, 14321)

    def handle(self, peer):
        with peer:
            Handler(peer, ("127.0.0.1", 1), SimpleNamespace(app=self.app))

    def exchange(self, path, data=None, *, method="POST", token="web", headers=None,
                 extra=(), mime="application/json", truncated=False):
        raw = data if isinstance(data, bytes) else json.dumps(data or {}).encode()
        hdr = {"Host": self.app.host, "Origin": self.app.origin, "Connection": "close"}
        if token:
            key = {"web": self.app.secret, "agent": self.app.mcp}.get(token, token)
            hdr["Authorization"] = "Bearer " + key
        if method == "POST":
            hdr.update({"Content-Type": mime, "Content-Length": str(len(raw) + int(truncated))})
        else:
            raw = b""
        hdr.update(headers or {})
        lines = [f"{method} {path} HTTP/1.1"]
        lines.extend(f"{k}: {v}" for k,v in [*hdr.items(), *extra] if v is not None)
        wire = ("\r\n".join(lines) + "\r\n\r\n").encode() + raw
        local, peer = socket.socketpair()
        with ThreadPoolExecutor(max_workers=1) as server, local, peer:
            local.settimeout(10)
            if truncated:
                # Preload these tiny frames and signal EOF before the handler starts,
                # so even early rejection cannot race shutdown on macOS.
                local.sendall(wire)
                local.shutdown(socket.SHUT_WR)
            job = server.submit(self.handle, peer)
            if not truncated:
                local.sendall(wire)
            with http.client.HTTPResponse(local) as response:
                response.begin()
                payload = response.read()
                self.assertEqual(int(response.getheader("Content-Length")), len(payload))
                self.assertIn("no-store", response.getheader("Cache-Control"))
                self.assertEqual(response.getheader("Referrer-Policy"), "no-referrer")
                self.assertIn("frame-ancestors 'none'", response.getheader("Content-Security-Policy"))
                self.assertEqual(response.getheader("X-Frame-Options"), "DENY")
                self.assertNotIn(self.app.secret.encode(), payload)
                self.assertNotIn(self.app.mcp.encode(), payload)
                self.assertNotIn(bytes(self.home), payload)
            job.result(timeout=5)
        return response.status, payload

    def post(self, path, data=None, *, expected=200, **opts):
        status, data = self.exchange(path, data, **opts)
        self.assertEqual(status, expected, data[:100])
        return json.loads(data)

    def test_public_shell_has_no_data_or_file_routes(self):
        for path in ("/", "/review/"+("a"*32)):
            status, raw = self.exchange(path, method="GET", token=None)
            self.assertEqual(status, 200)
            self.assertIn(b"<html", raw.lower())
        for path in ("/source.csv", "/reports.xlsx", "/api/state", "/risk_os/store.py",
                     "/model.json", "/state.sqlite3", "/download"):
            self.assertEqual(self.exchange(path, method="GET", token=None)[0], 404)

    def test_origin_host_and_authorization_boundaries(self):
        for headers in ({"Origin": "https://unrelated.invalid"}, {"Host": "unrelated.invalid"},
                        {"Sec-Fetch-Site":"cross-site"}, {"Host": None}):
            self.post("/api/init", headers=headers, expected=403)
        for name in ("Host","Origin","Authorization","Content-Type"):
            self.post("/api/init", extra=[(name,"duplicate")], expected=403)
        self.post("/api/init",headers={"Sec-Fetch-Site":"same-origin"},
                  extra=[("Sec-Fetch-Site","same-origin")],expected=403)
        for token in (None, "different", "agent"):
            self.post("/api/init", token=token, expected=403)
        self.post("/agent", {"command":"projects"}, token="web", expected=403)
        self.assertEqual(self.post("/agent", {"command":"projects"}, token="agent"), [])
        self.assertIn("catalog", self.post("/api/init"))
        self.app.expires = -1
        self.post("/api/init", expected=403)
        self.post("/agent", {"command":"projects"}, token="agent", expected=403)

    def test_bad_framing_and_unknown_endpoints(self):
        for length in (None, "", "-1", "0", "+2", "0_2", "2.0", "2,2", str(3*1024*1024)):
            with self.subTest(length=length):
                self.post("/api/init", headers={"Content-Length":length}, expected=409)
        for params in ({"headers":{"Transfer-Encoding":"chunked"}},
                       {"headers":{"Transfer-Encoding":""}},
                       {"mime":"text/plain"},
                       {"extra":[("Content-Length","2")]}):
            with self.subTest(params=params):
                self.post("/api/init", expected=409, **params)
        self.post("/api/init", b"not json", expected=400)
        self.post("/api/init", b"[]", expected=409)
        self.post("/api/download", expected=409)
        self.assertEqual(self.engine.projects(), [])

    def test_short_read_rejects_even_valid_json_and_csv_before_commit(self):
        self.post("/api/demo", b"{}", truncated=True, expected=409)
        self.post("/api/upload?name=early-eof&strict=1", b"x,y\n1,0\n2,1\n",
                  mime="text/csv", truncated=True, expected=409)
        self.assertFalse(list(self.home.glob("*/source.csv")))
        self.assertEqual(self.engine.projects(), [])

    def test_csv_upload_and_explicit_web_consent(self):
        raw = b"target,feature\r\n1,ROW_SENTINEL\r\n0,2\r\n"
        route = "/api/upload?name=PRIVATE_TITLE&strict=1"
        self.post(route, raw, mime="application/octet-stream", expected=409)
        self.post(route, b"target,target\n1,ROW_SENTINEL\n", mime="text/csv", expected=400)
        state = self.post(route, raw, mime="text/csv")
        self.assertNotIn("ROW_SENTINEL", str(state))
        self.assertNotIn("n", state["dataset"])
        pid = state["id"]
        run = dict(project=pid, revision=state["revision"], key="approval-check",
                   action="freeze", args={"config":{"target":"target"}})
        for unapproved in (False, 1, "yes", None):
            self.post("/api/run", dict(run,approved=unapproved), expected=409)
        self.assertIsNone(self.engine.state(pid)["job"])
        for cmd in ("projects","state","summary"):
            response = self.post("/agent", {"command": cmd, "project":pid}, token="agent")
            for sentinel in ("PRIVATE_TITLE","ROW_SENTINEL","dataset","feature"):
                self.assertNotIn(sentinel, str(response))
        for cmd in ("train","upload","lock","evaluate","approve","report","interpret"):
            self.post("/agent", {"command":cmd,"project":pid}, token="agent", expected=409)

    def test_http_demo_through_report_and_revocation(self):
        state = self.post("/api/demo")
        pid = state["id"]
        def stage(action,**args):
            nonlocal state
            req = dict(project=pid,revision=state["revision"],key="job-"+action,
                       action=action,args=args,approved=True)
            job = self.post("/api/run",req)
            self.engine.pool.submit(lambda:None).result(timeout=30)
            self.assertEqual(self.post("/api/job",job)["status"],"succeeded")
            self.assertEqual(self.post("/api/run",req),job)
            state = self.post("/api/state",{"project":pid})
            self.assertEqual(state["revision"],req["revision"]+1)
            self.assertFalse(set(state) & {"source_digest","split","pipeline","run"})
        stage("freeze",config={"target":"target","group":"customer_id","date":"application_date"})
        stage("analyze")
        stage("train",selected=["queries","debt_ratio"],algo="lr")
        stage("explain",limit=120,stratified=True)
        stage("lock",confirm=True)
        stage("evaluate",confirm=True)
        stage("report",days=1)
        rid = state["report"]["id"]
        self.post("/api/review",{"id":rid},token="agent",expected=403)
        ticket=state["report"]["ticket"]
        self.assertNotEqual(ticket,self.app.secret)
        self.post("/api/state",{"project":pid},token=ticket,expected=403)
        self.post("/api/revoke",{"id":rid},token=ticket,expected=403)
        self.post("/api/review/"+rid,{"id":"b"*32},token=ticket,expected=403)
        self.post("/api/review/"+("c"*32),{"id":"c"*32},token=ticket,expected=403)
        result = self.post("/api/review/"+rid,{"id":rid},token=ticket)
        self.assertEqual(result,self.post("/api/review",{"id":rid}))
        self.assertTrue(result["content"])
        self.assertNotIn("trials",result["training"])
        self.assertFalse(set(result) & {"dataset","source_digest","pipeline","rules","business","config"})
        self.assertNotIn("reference",result["training"]["train"])
        self.assertNotIn("reference",result["test"])
        info = self.post("/agent",{"command":"summary","project":pid},token="agent")
        self.assertEqual(set(info),{"status","train","validation"})
        self.assertEqual(set(info["validation"]),{"auc","ks","ap","brier","rate"})
        review = {"command":"review","project":pid}
        with patch("risk_os.server.webbrowser.open",return_value=True) as opened:
            response = self.post("/agent",review,token="agent")
            self.assertEqual(response["url"],self.app.origin+"/review/"+rid)
            self.assertNotIn("content",response)
            self.assertNotIn(self.app.secret,opened.call_args.args[0])
            self.assertIn(ticket,opened.call_args.args[0])
            self.post("/api/revoke",{"id":rid})
            self.post("/api/review/"+rid,{"id":rid},token=ticket,expected=409)
            disabled=self.post("/api/state",{"project":pid})["report"]
            self.assertTrue(disabled["inactive"])
            self.assertNotIn("ticket",disabled)
            self.post("/agent",review,token="agent",expected=409)
            opened.assert_called_once()
        self.post("/api/review",{"id":rid},expected=409)

    def test_external_preview_is_single_use_and_bound_to_model(self):
        aggregate = dict(metrics=dict(n=1000, events=100, auc=.81, ap=.45, ks=.44,
                                      brier=.10, rate=.10), publishable=True)
        state = dict(id="a"*32, revision=11, training=dict(train=aggregate,validation=aggregate),
                     test="HOLDOUT_SECRET", name="PROJECT_SECRET")
        request = dict(project=state["id"],provider="openai",model=insights.PROVIDERS["openai"][2][0])
        with patch.object(self.engine,"state",return_value=state), \
             patch.object(insights,"_post",return_value={"topics":["ranking","calibration"]}) as send:
            preview = self.post("/api/preview", request)
            self.assertNotIn("SECRET", str(preview))
            auth = dict(request,nonce=preview["nonce"],approved=True,apiKey="MOCK_API_KEY")
            send.assert_not_called()
            response = self.post("/api/interpret", auth)
            self.assertNotIn("MOCK_API_KEY", str(response))
            self.assertEqual(send.call_args.args[-1], preview["body"])
            self.post("/api/interpret", auth, expected=409)
            for change in ("model","revision","expired","consent"):
                nonce = self.post("/api/preview",request)["nonce"]
                proposal = dict(auth,nonce=nonce)
                if change=="model":
                    proposal["model"] = insights.PROVIDERS["openai"][2][1]
                elif change=="revision":
                    state["revision"] += 1
                elif change=="expired":
                    self.app.prompts[nonce] = (self.app.prompts[nonce][0], -1)
                else:
                    proposal["approved"] = False
                self.post("/api/interpret",proposal,expected=409)
            send.assert_called_once()
        self.assertNotIn(b"MOCK_API_KEY", self.engine.db.read_bytes())

    @unittest.skipUnless(hasattr(os,"getuid"),"POSIX bridge ownership")
    def test_mcp_transport_marker_and_real_handler(self):
        marker = self.home/"bridge.json"
        marker.write_text(json.dumps(dict(port=14321,token=self.app.mcp)))
        marker.chmod(0o644)
        with patch.object(http.client.HTTPConnection,"connect") as connect:
            reply = mcp.dispatch(call("projects"),self.home)
            self.assertTrue(reply["result"]["isError"])
            connect.assert_not_called()
        marker.chmod(0o600)
        local,peer = socket.socketpair()
        def attach(connection):
            self.assertEqual((connection.host,connection.port), ("127.0.0.1",14321))
            connection.sock = local
        with ThreadPoolExecutor(max_workers=1) as pool,local:
            local.settimeout(10)
            job = pool.submit(self.handle,peer)
            with patch.object(http.client.HTTPConnection,"connect",attach):
                result = mcp.dispatch(call("projects"),self.home)
            job.result(timeout=5)
        self.assertEqual(json.loads(result["result"]["content"][0]["text"]),[])
        self.assertNotIn(self.app.mcp,str(result))

    def test_mcp_rpc_allowlist_is_closed(self):
        listed = mcp.dispatch(rpc("tools/list"),self.home)["result"]["tools"]
        self.assertEqual({t["name"] for t in listed},
                         {"risk_projects","risk_start","risk_continue","risk_review","risk_state","risk_summary"})
        for tool in listed:
            self.assertIs(tool["inputSchema"]["additionalProperties"],False)
        with patch.object(mcp,"bridge") as bridge:
            for request in (call("projects",path="source.csv"),call("read_rows"),
                            call("lock",project="a"*32),call("summary",project="not-a-project"),
                            call("state",project=10**31),
                            call("state",project="a"*32,approved=True),call("continue"),
                            call("start",apiKey="MOCK_API_KEY")):
                result = mcp.dispatch(request,self.home)
                self.assertEqual(result["error"]["code"],-32602)
                self.assertNotIn("MOCK_API_KEY",str(result))
            bridge.assert_not_called()
        self.assertEqual(mcp.dispatch(rpc("unlisted"),self.home)["error"]["code"], -32601)

    def test_mcp_stdio_framing(self):
        frames = [rpc("initialize",{"protocolVersion":"2025-06-18"}),
                  {"jsonrpc":"2.0","method":"notifications/initialized"},
                  rpc("ping",request_id=2),rpc("tools/list",request_id=3)]
        wire = b"not-json\n"+b"".join(json.dumps(req).encode()+b"\n" for req in frames)
        result = subprocess.run([sys.executable,"-B",str(ROOT/"launch.py"),"--home",
                                 str(self.home),"--mcp"],input=wire,capture_output=True,
                                check=True,timeout=15)
        replies = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual([r["id"] for r in replies], [None,1,2,3])
        self.assertEqual(replies[0]["error"]["code"],-32700)
        self.assertEqual(replies[1]["result"]["protocolVersion"],"2025-06-18")
        self.assertEqual(replies[2]["result"],{})
        self.assertEqual(len(replies[3]["result"]["tools"]),6)
        self.assertNotIn(bytes(self.home),result.stdout)


if __name__ == "__main__":
    unittest.main()
