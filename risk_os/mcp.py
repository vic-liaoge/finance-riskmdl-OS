"""Narrow JSON-RPC over stdio. Does not open datasets, learned pipelines or credentials."""
import http.client
import json
import os
import re
import sys

TOOLS={
    "start":"介绍本机建模流程并在本机打开工作台。数据只通过本地文件选择器导入。",
    "projects":"仅列出项目随机编号和状态，不含名称与路径。",
    "state":"查询阶段、版本和下一步待办。",
    "continue":"在本机浏览器恢复此项目，由用户确认下一步。",
    "summary":"只返回达到披露门槛的开发段指标，不返回测试指标或数据字段。",
    "review":"仅在本机打开有效的只读报告，不返回报告正文。"
}
VERSIONS=("2025-11-25","2025-06-18","2025-03-26","2024-11-05")


def tools():
    specs=[]
    for key,desc in TOOLS.items():
        schema={"type":"object","properties":{},"additionalProperties":False}
        if key not in ("start","projects"):
            schema.update(properties={"project":{"type":"string","pattern":"^[0-9a-f]{32}$"}},required=["project"])
        specs.append(dict(name="risk_"+key,description=desc,inputSchema=schema))
    return specs


def bridge(home,payload):
    marker=home/"bridge.json"
    if marker.is_symlink() or marker.stat().st_uid!=os.getuid() or marker.stat().st_mode & 0o077:
        raise ValueError()
    info=json.loads(marker.read_text())
    con=http.client.HTTPConnection("127.0.0.1",int(info["port"]),timeout=8)
    try:
        con.request("POST","/agent",body=json.dumps(payload),headers={
            "Content-Type":"application/json","Authorization":"Bearer "+info["token"]})
        resp=con.getresponse()
        if resp.status!=200:
            raise ValueError()
        return json.loads(resp.read(32768))
    finally:
        con.close()


def dispatch(request,home):
    if not isinstance(request,dict) or request.get("jsonrpc")!="2.0":
        return dict(jsonrpc="2.0",id=None,error=dict(code=-32600,message="Invalid Request"))
    method=request.get("method")
    if "id" not in request:
        return None
    reply=dict(jsonrpc="2.0",id=request["id"])
    params=request.get("params") or {}
    if not isinstance(params,dict):
        return dict(reply,error=dict(code=-32602,message="Invalid params"))
    if method=="initialize":
        version=params.get("protocolVersion")
        result=dict(protocolVersion=version if version in VERSIONS else VERSIONS[0],
                    capabilities={"tools":{"listChanged":False}},
                    serverInfo={"name":"risk-os","version":"1.0.0-rc.1"},
                    instructions="首先介绍五个建模环节。用户同意后用 risk_start 打开本机入口，不向聊天上传样本或密钥。")
    elif method=="ping":
        result={}
    elif method=="tools/list":
        result={"tools":tools()}
    elif method=="tools/call":
        name=params.get("name","")
        args=params.get("arguments",{})
        if not isinstance(name,str) or not name.startswith("risk_") or name[5:] not in TOOLS:
            return dict(reply,error=dict(code=-32602,message="Unknown tool"))
        cmd=name[5:]
        expected=set() if cmd in ("start","projects") else {"project"}
        if (not isinstance(args,dict) or set(args)!=expected or
            (expected and (not isinstance(args["project"],str) or not re.fullmatch(r"[a-f0-9]{32}",args["project"])))):
            return dict(reply,error=dict(code=-32602,message="Invalid arguments"))
        try:
            body=bridge(home,dict(command=cmd,**args))
            result={"content":[{"type":"text","text":json.dumps(body,ensure_ascii=False)}]}
        except Exception:
            result={"isError":True,"content":[{"type":"text","text":"本机工作台未启动、授权已到期或该操作不可用。"}]}
    else:
        return dict(reply,error=dict(code=-32601,message="Method not found"))
    return dict(reply,result=result)


def serve(home):
    for line in sys.stdin.buffer:
        try:
            if len(line)>65536:
                raise ValueError()
            reply=dispatch(json.loads(line),home)
        except Exception:
            reply=dict(jsonrpc="2.0",id=None,error=dict(code=-32700,message="Parse error"))
        if reply is not None:
            print(json.dumps(reply,ensure_ascii=False),flush=True)
