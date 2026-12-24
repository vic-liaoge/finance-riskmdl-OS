"""Loopback web host. No generic filesystem, SQL, export or model upload endpoint."""
import hmac
import io
import json
import secrets
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from . import insights, models, screening
from .config import defaults
from .workflow import Engine, demo
from .store import Problem, digest, encode, token


WEB=Path(__file__).resolve().parent.parent/"web"
MIME={"index.html":"text/html","style.css":"text/css","app.js":"text/javascript",
      "report.js":"text/javascript","review.html":"text/html","favicon.svg":"image/svg+xml"}
TITLES={"imported":"确认目标与分区","frozen":"确认特征画像","analyzed":"配置并确认训练",
        "trained":"查看验证并确认下一步","locked":"在本机确认留出评估","evaluated":"复核解释，生成报告",
        "reported":"查看评审报告"}


def web_view(state,review=False):
    """Only local UI evidence, never internal training references or model artifacts."""
    for key in ("source_digest","model_digest","pipeline_digest","artifact_dir","split","pipeline","run","locked"):
        if key=="locked" and state.get(key):
            state[key]=True
        else:
            state.pop(key,None)
    training=state.get("training",{})
    for result in (training.get("train"),training.get("validation"),state.get("test")):
        if result:
            result.pop("reference",None)
    if review:
        for key in ("business","strict","synthetic","config","summary","rules","locked",
                    "feature_versions","active_rule_versions","rule_sets","current_rule_set",
                    "features_order"):
            state.pop(key,None)
        training.pop("trials",None)
        state["features"]=[{k:f.get(k) for k in ("name","iv","missing_rate","method","recommendation")}
                           for f in state["features"] if f["name"] in state["selected"]]
    return state


class Application:
    def __init__(self,engine,port):
        self.engine=engine
        self.host=f"127.0.0.1:{port}"
        self.origin="http://"+self.host
        self.secret=secrets.token_urlsafe(36)
        self.mcp=secrets.token_urlsafe(36)
        self.expires=time.monotonic()+12*3600
        self.prompts={}
        self.guard=threading.Lock()

    def review_ticket(self,rid):
        # Bind a fresh browser view to a single read-only report for this session.
        return hmac.digest(self.secret.encode(),("review/"+rid).encode(),"sha256").hex()

    def url(self,pid="",report=""):
        path="/review/"+report if report else "/"
        return self.origin+path+"#auth="+(self.review_ticket(report) if report else self.secret)+("&project="+pid if pid else "")

    def agent(self,d):
        """MCP may ask for a local confirmation, never sign one or read a file."""
        cmd=d.get("command")
        pid=d.get("project","")
        if cmd=="start":
            webbrowser.open(self.url()+"&guided=1")
            return {"status":"needs_user_input","next":"本机选择 CSV 或生成合成演示，确认字段后继续。"}
        if cmd=="projects":
            return [{"project":p["id"],"stage":p["stage"],"revision":p["rev"]}
                    for p in self.engine.projects()[:20]]
        s=self.engine.state(pid)
        if cmd=="summary":
            return insights.summary(s)
        if cmd=="review":
            if not s.get("report"):
                raise Problem("尚未生成报告。")
            rid=s["report"]["id"]
            self.engine.report(rid)
            webbrowser.open(self.url(report=rid))
            return {"status":"ok","url":self.origin+"/review/"+rid,"access":"仅已登录的本机窗口"}
        if cmd not in ("state","continue"):
            raise Problem("不支持的操作。")
        if cmd=="continue":
            webbrowser.open(self.url(s["id"])+"&guided=1")
        busy=(s["job"] or {}).get("status") in ("queued","running","cancelling")
        return {"status":"running" if busy else "needs_user_input","project":pid,"revision":s["revision"],
                "stage":s["stage"],"next":TITLES[s["stage"]],"job":(s["job"] or {}).get("status")}

    def api(self,path,d):
        e=self.engine
        if path=="/api/init":
            catalog=models.catalog()
            return dict(defaults=defaults(),catalog=catalog,tpe=models.tpe_available(),
                        screening={algo:screening.catalog(algo) for algo in catalog},
                        providers={k:v[2] for k,v in insights.PROVIDERS.items()},projects=e.projects())
        if path=="/api/demo":
            raw=demo()
            return e.import_data(io.BytesIO(raw),len(raw),"消费信贷 · 合成演练",True,True)
        if path=="/api/attach":
            return e.attach_data(d["project"],io.BytesIO(d["content"].encode()),len(d["content"].encode()),d.get("name","supplement.csv"),d.get("role","supplement"))
        if path=="/api/state":
            state=web_view(e.state(d["project"],d.get("revision")))
            if state.get("report") and not state["report"].get("inactive"):
                state["report"]["ticket"]=self.review_ticket(state["report"]["id"])
            return state
        if path=="/api/run":
            if d.get("approved") is not True:
                raise Problem("请先确认该操作。")
            return {"id":e.submit(d["project"],d["revision"],d["key"],d["action"],d["args"])}
        if path in ("/api/job","/api/cancel"):
            return e.job(d["id"],path=="/api/cancel")
        if path in ("/api/review","/api/revoke"):
            return e.report(d["id"],True) if path=="/api/revoke" else web_view(e.report(d["id"]),True)
        if path in ("/api/preview","/api/interpret"):
            s=e.state(d["project"])
            summary=insights.summary(s)
            provider,model=d["provider"],d["model"]
            body=insights.preview(provider,model,summary)
            ref=digest([s["id"],s["revision"],provider,model,body])
            if path=="/api/preview":
                nonce=token()
                with self.guard:
                    now=time.monotonic()
                    self.prompts={k:v for k,v in self.prompts.items() if v[1]>now}
                    self.prompts[nonce]=(ref,now+180)
                return {"body":body,"nonce":nonce,"host":insights.PROVIDERS[provider][0]}
            with self.guard:
                row=self.prompts.pop(d.get("nonce"),None)
            if not row or row[0]!=ref or row[1]<=time.monotonic() or d.get("approved") is not True:
                raise Problem("预览已变化或过期，需重新授权。")
            with e.tx() as c:
                e.audit(c,s["id"],"outbound_"+provider,ref)
            return {"text":insights.interpret(provider,d["apiKey"],model,summary)}
        raise Problem("接口不存在。")


class Handler(BaseHTTPRequestHandler):
    server_version="RiskOS"
    sys_version=""
    def log_message(self,*args):
        pass

    def setup(self):
        super().setup()
        self.connection.settimeout(120)

    def reply(self,status,obj,mime="application/json"):
        raw=obj if isinstance(obj,bytes) else encode(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type",mime+"; charset=utf-8")
        self.send_header("Content-Length",str(len(raw)))
        self.send_header("Cache-Control","no-store, private")
        self.send_header("X-Content-Type-Options","nosniff")
        self.send_header("Referrer-Policy","no-referrer")
        self.send_header("X-Frame-Options","DENY")
        self.send_header("Content-Security-Policy",
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
            "connect-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
        self.end_headers()
        self.wfile.write(raw)

    def valid(self):
        return (self.headers.get_all("Host")==[self.server.app.host] and
                all(len(self.headers.get_all(name,[]))<=1 for name in
                    ("Origin","Authorization","Sec-Fetch-Site","Content-Type")) and
                self.headers.get("Origin",self.server.app.origin)==self.server.app.origin and
                self.headers.get("Sec-Fetch-Site","none") in ("none","same-origin"))

    def do_GET(self):
        if not self.valid():
            return self.reply(403,{"error":"仅允许本机同源访问。"})
        path=urlsplit(self.path).path
        file="index.html" if path=="/" else "review.html" if path.startswith("/review/") else path[1:]
        if file not in MIME or path.startswith("//"):
            return self.reply(404,{"error":"页面不存在。"})
        self.reply(200,(WEB/file).read_bytes(),MIME[file])

    def do_POST(self):
        app=self.server.app
        url=urlsplit(self.path)
        secret=app.mcp if url.path=="/agent" else app.secret
        scoped=url.path.removeprefix("/api/review/") if url.path.startswith("/api/review/") else None
        if scoped is not None:
            if len(scoped)!=32 or any(c not in "0123456789abcdef" for c in scoped):
                return self.reply(403,{"error":"无效报告。"})
            secret=app.review_ticket(scoped)
        if (not self.valid() or time.monotonic()>app.expires or
                not secrets.compare_digest(self.headers.get("Authorization","").encode(),("Bearer "+secret).encode())):
            return self.reply(403,{"error":"请通过本机启动器重新打开工作台。"})
        try:
            if ("Transfer-Encoding" in self.headers or len(self.headers.get_all("Content-Length",[]))!=1
                or not self.headers["Content-Length"].isascii() or not self.headers["Content-Length"].isdecimal()
                or len(self.headers["Content-Length"])>10):
                raise Problem("缺少有效的请求长度。")
            length=int(self.headers["Content-Length"])
            if url.path=="/api/upload":
                args=parse_qs(url.query,max_num_fields=4)
                if self.headers.get_content_type()!="text/csv" or args["strict"][0] not in ("0","1"):
                    raise Problem("仅支持 CSV。")
                result=app.engine.import_data(self.rfile,length,args["name"][0],args["strict"][0]=="1")
            elif url.path=="/api/attach":
                args=parse_qs(url.query,max_num_fields=4)
                if self.headers.get_content_type()!="text/csv" or not args.get("project"):
                    raise Problem("补充文件请求格式无效。")
                result=app.engine.attach_data(args["project"][0],self.rfile,length,args.get("name",["supplement.csv"])[0],args.get("role",["supplement"])[0])
            else:
                if self.headers.get_content_type()!="application/json" or not 1<=length<=2*1024**2:
                    raise Problem("请求格式或大小不合法。")
                raw=self.rfile.read(length)
                if len(raw)!=length:
                    raise Problem("请求未传输完整。")
                d=json.loads(raw)
                if not isinstance(d,dict):
                    raise Problem("请求应为对象。")
                if scoped is not None:
                    if d!={"id":scoped}:
                        return self.reply(403,{"error":"报告编号不匹配。"})
                    result=app.api("/api/review",d)
                else:
                    result=app.agent(d) if url.path=="/agent" else app.api(url.path,d)
            self.reply(200,web_view(result) if url.path in ("/api/upload","/api/demo") else result)
        except Problem as exc:
            self.reply(409,{"error":str(exc)})
        except (ValueError,TypeError,KeyError,IndexError,AttributeError,OverflowError) as exc:
            msg=str(exc) if type(exc) is ValueError and url.path in ("/api/upload","/api/preview") else "参数错误、摘要未达到披露条件或请求不合法。"
            self.reply(400,{"error":msg[:180]})
        except Exception:
            self.reply(500,{"error":"本机服务处理失败，请检查磁盘和依赖状态。"})


class LocalHTTP(ThreadingHTTPServer):
    daemon_threads=True
    def handle_error(self,*args):
        pass
