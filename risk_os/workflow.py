"""Application workflow. Only a committed job advances a project revision."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import csv
import hashlib
import io
import math
import random
import shutil
import time
from pathlib import Path
import re
from datetime import date,timedelta

from . import dataset, features, models, evaluation, insights, reporting
from .config import defaults
from .store import Workspace, Problem, token, digest, encode, read_obj, write_obj


def demo():
    stream=io.StringIO()
    out=csv.writer(stream)
    out.writerow(["customer_id","application_date","target","debt_ratio","queries",
                  "months_active","income_band","utilization","channel"])
    rng=random.Random(202612)
    for i in range(9000):
        debt,q,age=rng.betavariate(2,4),rng.randint(0,12),rng.randint(3,96)
        band=rng.choice(["A","B","C"])
        util=min(1,.6*debt+rng.random()*.5)
        risk=-3.7+3*debt+.13*q-.012*age+.5*(band=="C")+.9*util
        event=int(rng.random()<1/(1+math.exp(-risk)))
        d=date(2024,1,1)+timedelta(days=i%540)
        out.writerow([f"C{i//2:05d}",d.strftime("%Y%m%d"),event,round(debt,4),q,age,
                      band,"" if rng.random()<.1 else round(util,4),rng.choice(["APP","WEB","H5"])])
    return stream.getvalue().encode()


def bound(n,lo,hi):
    if type(n) is not int or not lo<=n<=hi:
        raise Problem(f"请填写 {lo} 到 {hi} 范围的整数。")
    return n


def remove(doc,*keys):
    for k in keys:
        doc.pop(k,None)


def evidence(path, expected):
    """Compare persisted artifacts with the committed revision before use."""
    try:
        obj=read_obj(path)
        if expected and digest(obj)==expected:
            return obj
    except (OSError, ValueError, TypeError):
        pass
    raise Problem("模型或特征管线缺失、损坏或版本不一致，请复核原版本。")


def candidate(s):
    t=s["training"]
    return digest([s["run"],s["model_digest"],s["pipeline"],s["pipeline_digest"],s["config"],
                   s["selected"],t["params"],t["threshold"],t["algo"],t["train"]["reference"]])


def _version_content(name,parent_id,rule,spec,row,train_digest):
    return digest([name,parent_id,rule,spec,row,train_digest])


def _new_version(s,name,row,spec,rule,parent_id,kind,reason,train_digest):
    """Return an immutable feature version, reusing identical content."""
    content=_version_content(name,parent_id,rule,spec,row,train_digest)
    versions=s.setdefault("feature_versions",{}).setdefault(name,[])
    for old in versions:
        if old["digest"]==content and old["parent_id"]==parent_id:
            return old
    number=max((v["number"] for v in versions),default=0)+1
    version=dict(id="fv_"+content[:16],feature=name,number=number,parent_id=parent_id,
                 kind=kind,created_at=int(time.time()),reason=str(reason or "")[:300],
                 rules=deepcopy(rule),analysis=deepcopy(row),spec=deepcopy(spec),
                 digest=content,train_digest=train_digest)
    versions.append(version)
    return version


def _feature_view(s,name):
    versions=s["feature_versions"][name]
    active=s["active_rule_versions"][name]
    version=next(v for v in versions if v["id"]==active)
    row=deepcopy(version["analysis"])
    adjustments=sum(v["kind"]=="adjust" for v in versions)
    row.update(
        version_id=version["id"],version_number=version["number"],
        adjustment_count=adjustments,
        adjusted=version["kind"]=="adjust" or bool(version["rules"]),
        history=[dict(id=v["number"],version_id=v["id"],rules=deepcopy(v["rules"]),
                      feature={"iv":v["analysis"].get("iv")},
                      reason=v["reason"],kind=v["kind"])
                 for v in versions if v["id"]!=active],
        versions=[dict(id=v["id"],number=v["number"],kind=v["kind"],
                       reason=v["reason"],rules=deepcopy(v["rules"]),
                       iv=v["analysis"].get("iv"),missing_rate=v["analysis"].get("missing_rate"),
                       digest=v["digest"],active=v["id"]==active) for v in versions],
    )
    return row


def _register_rule_set(s):
    entries={name:s["active_rule_versions"][name] for name in s.get("features_order",[])}
    if not entries:
        entries={name:s["active_rule_versions"][name] for name in s["active_rule_versions"]}
    dig=digest([[name,entries[name]] for name in sorted(entries)])
    rid="rs_"+dig[:16]
    s.setdefault("rule_sets",{})[rid]=dict(id=rid,digest=dig,
        feature_versions=dict(entries),created_at=int(time.time()))
    s["current_rule_set"]=rid
    s["rules"]={name:deepcopy(s["feature_versions"][name][
        next(i for i,v in enumerate(s["feature_versions"][name]) if v["id"]==vid)]["rules"])
        for name,vid in entries.items()}


def _invalidate_downstream(s):
    remove(s,"training","run","model_digest","shap","locked","test","report","band_config",
           "retrain_from")
    if "selected" in s:
        usable={name for name in s.get("active_rule_versions",{})
                if next(f for f in s["features"] if f["name"]==name)["usable"]}
        s["selected"]=[name for name in s["selected"] if name in usable]
    s["stage"]="analyzed"


def _apply_version(s,name,version,pipe,work):
    pipe["features"][name]=deepcopy(version["spec"])
    write_obj(work/"pipeline.json",pipe)
    s["pipeline"]=work.name
    s["pipeline_digest"]=digest(pipe)
    s["active_rule_versions"][name]=version["id"]
    s["features"]=[_feature_view(s,n) for n in s["features_order"]]
    _register_rule_set(s)
    _invalidate_downstream(s)


class Cancelled(Exception):
    pass


class Engine(Workspace):
    def __init__(self,root):
        super().__init__(root)
        self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix="risk")
        with self.tx() as c:
            for j in c.execute("SELECT * FROM jobs WHERE status IN ('queued','running','cancelling')").fetchall():
                c.execute("UPDATE jobs SET status='failed',message='服务中断，保留上个有效版本' WHERE id=?",(j["id"],))
                self.audit(c,j["project"],"interrupted",j["id"])

    def close(self):
        self.pool.shutdown(wait=True,cancel_futures=True)

    def import_data(self,stream,length,name,strict=True,synthetic=False):
        if not 0<length<=dataset.MAX_CSV_BYTES or type(strict) is not bool:
            raise Problem("请选择大小不超过 200 MiB 的 CSV，并确认模式；超过 500 MiB 请联系作者。")
        pid=token()
        folder=self.root/pid
        folder.mkdir(mode=0o700)
        try:
            path=folder/"source.csv"
            with path.open("xb") as dest:
                while length:
                    block=stream.read(min(length,1024**2))
                    if not block:
                        raise Problem("文件上传中断。")
                    length-=len(block)
                    dest.write(block)
            with path.open("rb") as stream_in:
                source_digest=hashlib.file_digest(stream_in,"sha256").hexdigest()
            meta=dataset.inspect_csv(path,strict=strict)
            if synthetic:
                meta["suggested"].update(target="target",date="application_date",group="customer_id")
            clean_name=re.sub(r"[^A-Za-z0-9._-]+","_",Path(str(name).strip()).stem)[:48] or "dataset"
            artifact_dir=self.root/f"mdl_{clean_name}"
            artifact_dir.mkdir(mode=0o700,exist_ok=True)
            s=dict(id=pid,name=str(name).strip()[:64] or "未命名实验",revision=0,
                   stage="imported",source_digest=source_digest,strict=strict,synthetic=synthetic,dataset=meta)
            s["artifact_dir"]=str(artifact_dir)
            write_obj(artifact_dir/"manifest.json",{"project":pid,"source_name":str(name)[:160],"source_digest":source_digest,"created":int(time.time()),"files":[]})
            fp=dataset.content_identity(path) if not synthetic else pid
            with self.tx() as c:
                c.execute("""INSERT INTO seals VALUES(?,'','unused','',?) ON CONFLICT(fingerprint)
                             DO UPDATE SET exposed=max(exposed,excluded.exposed)""",(fp,int(not strict)))
                self.put(c,s,fp)
                self.audit(c,pid,"import")
            return s
        except BaseException:
            shutil.rmtree(folder,ignore_errors=True)
            raise

    def attach_data(self,pid,stream,length,name,role="supplement"):
        if not 0<length<=dataset.MAX_CSV_BYTES:
            raise Problem("补充 CSV 必须为非空且不超过 200 MiB；超过 500 MiB 请联系作者。")
        with self.tx() as c:
            s=self.read(c,pid)
        folder=Path(s.get("artifact_dir",self.root/pid))
        folder.mkdir(mode=0o700,parents=True,exist_ok=True)
        clean=re.sub(r"[^A-Za-z0-9._-]+","_",Path(str(name)).name)[:96] or "supplement.csv"
        dest=folder/f"{role}_{int(time.time())}_{clean}"
        with dest.open("xb") as out:
            remain=length
            while remain:
                block=stream.read(min(remain,1024*1024))
                if not block: raise Problem("补充文件上传中断。")
                out.write(block); remain-=len(block)
        with dest.open("rb") as source:
            sha=hashlib.file_digest(source,"sha256").hexdigest()
        manifest=folder/"manifest.json"
        data=read_obj(manifest) if manifest.exists() else {"project":pid,"files":[]}
        data.setdefault("files",[]).append({"name":dest.name,"role":role,"sha256":sha,"bytes":dest.stat().st_size,"added":int(time.time())})
        write_obj(manifest,data)
        with self.tx() as c:
            self.audit(c,pid,"attach_"+role,sha)
        return {"name":dest.name,"role":role,"sha256":sha,"bytes":dest.stat().st_size}

    def submit(self,pid,revision,key,action,args,wait=False):
        if action not in {"freeze","analyze","adjust_feature","use_version","train","explain","lock",
                          "evaluate","report","refresh_eval","reband"}:
            raise Problem("未知操作。")
        if not isinstance(key,str) or not 8<=len(key)<=100 or not isinstance(args,dict):
            raise Problem("无效的操作请求。")
        req=digest([pid,revision,action,args])
        jid=token()
        with self.tx() as c:
            old=c.execute("SELECT id,request_hash FROM jobs WHERE project=? AND key=?",(pid,key)).fetchone()
            if old:
                if old[1]!=req:
                    raise Problem("同一请求编号不能提交不同内容。")
                return old[0]
            if self.read(c,pid)["revision"]!=revision:
                raise Problem("当前版本已过期，请刷新。")
            if c.execute("SELECT 1 FROM jobs WHERE project=? AND status IN ('queued','running','cancelling')",(pid,)).fetchone():
                raise Problem("项目已有未结束的任务。")
            c.execute("INSERT INTO jobs VALUES(?,?,?,?,?,'queued',0,'排队中')",(jid,pid,action,key,req))
            self.audit(c,pid,"request_"+action,jid)
        if wait:
            self.execute(pid,jid,action,args,True)
        else:
            self.pool.submit(self.execute,pid,jid,action,args,False)
        return jid

    def job(self,jid,cancel=False):
        with self.tx() as c:
            row=c.execute("SELECT id,project,action,status,progress,message FROM jobs WHERE id=?",(jid,)).fetchone()
            if not row:
                raise Problem("找不到任务。")
            if cancel and row["status"] in ("queued","running"):
                c.execute("UPDATE jobs SET status='cancelling' WHERE id=?",(jid,))
                self.audit(c,row["project"],"cancel_requested",jid)
            return dict(row)

    def execute(self,pid,jid,action,args,reraise):
        last=-1
        def progress(frac,msg):
            nonlocal last
            now=time.monotonic()
            if now-last<.25 and 0<frac<1:
                return
            last=now
            with self.tx() as c:
                if c.execute("SELECT status FROM jobs WHERE id=?",(jid,)).fetchone()[0]=="cancelling":
                    raise Cancelled
                c.execute("UPDATE jobs SET status='running',progress=?,message=? WHERE id=?",
                          (max(0,min(.999,float(frac))),str(msg)[:140],jid))
        work=self.root/pid/jid
        try:
            progress(0,"准备执行")
            work.mkdir(mode=0o700)
            with self.tx() as c:
                s=self.read(c,pid)
                fp=c.execute("SELECT fingerprint FROM projects WHERE id=?",(pid,)).fetchone()[0]
            self.compute(s,fp,work,action,args,progress)
            if s.pop("_no_op",False):
                with self.tx() as c:
                    c.execute("UPDATE jobs SET status='succeeded',message='规则未变化，保留当前版本',progress=1 WHERE id=?",(jid,))
                    self.audit(c,pid,"noop_"+action,jid)
                return
            progress(1,"正在提交版本")
            with self.tx() as c:
                if c.execute("SELECT status FROM jobs WHERE id=?",(jid,)).fetchone()[0]=="cancelling":
                    raise Cancelled
                if self.read(c,pid)["revision"]!=s["revision"]:
                    raise Problem("版本已发生变更。")
                if action=="freeze":
                    plan=digest([s["source_digest"],s["config"]])
                    seal=c.execute("SELECT * FROM seals WHERE fingerprint=?",(fp,)).fetchone()
                    if s["strict"] and seal["plan"] and plan!=seal["plan"]:
                        raise Problem("同一文件已有严格分区。如需重划，请另建探索实验。")
                    if s["strict"]:
                        c.execute("UPDATE seals SET plan=? WHERE fingerprint=?",(plan,fp))
                if action=="evaluate":
                    c.execute("UPDATE seals SET state='evaluated' WHERE fingerprint=? AND run=?",(fp,s["run"]))
                if action=="report":
                    r=s["report"]
                    snapshot={k:v for k,v in s.items() if k not in ("dataset","report")}
                    evidence=dict(s,holdout=dict(c.execute("SELECT exposed FROM seals WHERE fingerprint=?",(fp,)).fetchone()))
                    revision=s["revision"]+1
                    content=insights.report(evidence)
                    content["evidence"]=reporting.build_evidence(evidence,report_id=r["id"],
                        revision=revision,expires=r["expiry"])
                    snapshot.update(revision=revision,content=content,expiry=r["expiry"])
                    c.execute("INSERT INTO reports VALUES(?,?,?,0,?)",(r["id"],pid,r["expiry"],encode(snapshot)))
                self.put(c,s,fp)
                self.audit(c,pid,action,jid)
                c.execute("UPDATE jobs SET status='succeeded',message='已完成',progress=1 WHERE id=?",(jid,))
        except Exception as exc:
            status="cancelled" if isinstance(exc,Cancelled) else "failed"
            if status=="cancelled":
                msg="任务已取消，保留前一版本。"
            elif isinstance(exc,Problem) or type(exc) is ValueError:
                msg=str(exc)[:160]
            else:
                msg="计算失败，已保留前一版本。错误类别 "+type(exc).__name__
            shutil.rmtree(work,ignore_errors=True)
            with self.tx() as c:
                c.execute("UPDATE jobs SET status=?,message=? WHERE id=?",(status,msg,jid))
                self.audit(c,pid,status,jid)
            if reraise:
                raise

    def compute(self,s,fp,work,action,args,progress):
        folder=work.parent
        if action=="freeze":
            if s.get("split") and s["strict"]:
                raise Problem("严格模式不允许反复调整已冻结的分区。")
            cfg=dict(args["config"])
            cfg["strict"]=s["strict"]
            allowed={"target","positive","negative","group","date","flag","mode","ratios",
                     "train_end","validation_end","flag_map","strict","seed","cutoff","window"}
            if set(cfg)-allowed:
                raise Problem("存在不支持的划分字段。")
            business={k:str(args.get("business",{}).get(k,"")).strip()[:600]
                      for k in ("purpose","label","window","limits")}
            with self.tx() as c:
                previous=c.execute("SELECT plan FROM seals WHERE fingerprint=?",(fp,)).fetchone()[0]
                if s["strict"] and previous and previous!=digest([s["source_digest"],cfg]):
                    raise Problem("同一文件已有严格分区。如需重划，请另建探索实验。")
            with (folder/"source.csv").open("rb") as source:
                if hashlib.file_digest(source,"sha256").hexdigest()!=s["source_digest"]:
                    raise Problem("源文件已变化，请重新导入。")
            summary=dataset.freeze(folder/"source.csv",work,cfg,progress)
            s.update(config=cfg,business=business,summary=summary,split=work.name,stage="frozen")
            remove(s,"features","pipeline","pipeline_digest","rules","selected","training","run",
                   "model_digest","shap","locked","test","report","feature_versions",
                   "active_rule_versions","rule_sets","current_rule_set","features_order",
                   "feature_history")
            return
        if not s.get("split"):
            raise Problem("请先冻结样本。")
        part=folder/s["split"]
        if action=="analyze":
            rules=args.get("rules",{})
            if not isinstance(rules,dict) or set(rules)-set(s["summary"]["features"]):
                raise Problem("特征处理方案无效。")
            public,pipe=features.analyze(part,rules,progress)
            write_obj(work/"pipeline.json",pipe)
            selected=[r["name"] for r in public if r.get("recommendation")=="保留"]
            for row in public:
                name=row["name"]
                rule=deepcopy((rules or {}).get(name,{}))
                prior=s.get("active_rule_versions",{}).get(name)
                version=_new_version(s,name,row,pipe["features"][name],rule,prior,
                                     "initial" if prior is None else "global","全量分析",
                                     pipe["train_digest"])
                s.setdefault("active_rule_versions",{})[name]=version["id"]
            s["features_order"]=[row["name"] for row in public]
            s["features"]=[_feature_view(s,row["name"]) for row in public]
            s["pipeline_digest"]=digest(pipe)
            _register_rule_set(s)
            _invalidate_downstream(s)
            s.update(pipeline=work.name,selected=selected)
            s.pop("feature_history",None)
            return
        if not s.get("pipeline"):
            raise Problem("请先计算特征画像。")
        pipe=evidence(folder/s["pipeline"]/"pipeline.json",s.get("pipeline_digest"))
        if action in ("adjust_feature","use_version"):
            name=args.get("feature")
            versions=s.get("feature_versions",{}).get(name)
            if not versions or name not in s.get("active_rule_versions",{}):
                raise Problem("请先完成特征分析。")
            if action=="use_version":
                version=next((v for v in versions if v["id"]==args.get("version_id")),None)
                if version is None:
                    raise Problem("找不到该特征规则版本。")
            else:
                parent=next((v for v in versions if v["id"]==args.get("parent_version")),None)
                rule=args.get("rule")
                if parent is None or not isinstance(rule,dict):
                    raise Problem("父规则版本或处理规则无效。")
                if rule==parent["rules"]:
                    version=parent
                else:
                    version=next((v for v in versions if v["parent_id"]==parent["id"]
                                  and v["rules"]==rule),None)
                    if version is None:
                        limit=defaults()["feature_adjustment_limit"]
                        used=sum(v["kind"]=="adjust" for v in versions)
                        if used>=limit:
                            raise Problem(f"当前特征已达到 {limit} 次调整上限，请选择已有版本用于训练。")
                        row,spec,train_digest=features.analyze_one(part,name,rule,progress)
                        if train_digest!=pipe["train_digest"]:
                            raise Problem("特征规则与当前训练数据版本不一致。")
                        row["related"]=deepcopy(parent["analysis"].get("related",[]))
                        version=_new_version(s,name,row,spec,rule,parent["id"],"adjust",
                                             args.get("reason",""),train_digest)
            if version["train_digest"]!=pipe["train_digest"]:
                raise Problem("该规则版本与当前训练数据版本不一致。")
            if s["active_rule_versions"][name]==version["id"]:
                s["_no_op"]=True
                return
            _apply_version(s,name,version,pipe,work)
            return
        if action=="train":
            self.train(s,work,part,pipe,args,progress)
            return
        if action=="reband":
            n=int(args.get("band_count",10)); cuts=args.get("band_cuts")
            model=evidence(folder/s["run"]/"model.json",s.get("model_digest"))
            X,y,months=features.transform(part,"train",pipe,s["selected"])
            V,z,vm=features.transform(part,"validation",pipe,s["selected"])
            train=evaluation.evaluate(y,models.predict(model,X),months=months,threshold=s["training"]["threshold"],groups=dataset.groups(part,"train"),band_count=n,band_cuts=cuts)
            valid=evaluation.evaluate(z,models.predict(model,V),months=vm,reference=train["reference"],threshold=s["training"]["threshold"],groups=dataset.groups(part,"validation"),band_count=n,band_cuts=cuts)
            s["training"]["train"]=train; s["training"]["validation"]=valid
            if s.get("test"):
                X,y,months=features.transform(part,"test",pipe,s["selected"])
                s["test"]=evaluation.evaluate(y,models.predict(model,X),months=months,reference=train["reference"],threshold=s["training"]["threshold"],groups=dataset.groups(part,"test"),band_count=n,band_cuts=cuts)
            s["band_config"]={"count":n,"cuts":cuts}
            return
        if action=="refresh_eval":
            s["retrain_from"]={"revision":s["revision"],"run":s.get("run"),"training":s.get("training"),"at":int(time.time())}
            remove(s,"training","run","model_digest","shap","locked","test","report")
            s["stage"]="analyzed"
            return
        if not s.get("training"):
            raise Problem("请先完成训练。")
        model=evidence(folder/s["run"]/"model.json",s.get("model_digest"))
        if s.get("locked") and s["locked"]!=candidate(s):
            raise Problem("锁定的候选已发生变化，请核对参数和基准分布。")
        if action=="lock":
            if s.get("locked") or args.get("confirm") is not True:
                raise Problem("须明确锁定本候选。")
            s["locked"]=candidate(s)
            s["stage"]="locked"
            remove(s,"report")
            return
        if action=="report":
            days=bound(args.get("days",7),1,90)
            s["report"]=dict(id=token(),expiry=int(time.time())+days*86400)
            s["stage"]="reported"
            return
        if action=="explain":
            scope=args.get("part","validation")
            if scope not in ("validation","test") or (scope=="test" and "test" not in s):
                raise Problem("仅可解释验证集或已评估的测试集。")
            X,y,_=features.transform(part,scope,pipe,s["selected"])
            if len(y)<30:
                raise Problem("解释母体少于 30 条，无法发布解释。")
            limit=bound(args.get("limit",1000),30,5000000)
            seed=bound(args.get("seed",42),0,2**31-1)
            groups=dataset.groups(part,scope)
            if groups is not None:
                sampled=models._sample(y,limit,seed,bool(args.get("stratified")))
                if len({groups[i] for i,_ in sampled})<30:
                    raise Problem("解释样本少于 30 位独立客户，请扩大样本范围。")
            result=models.explain(model,X,y,limit=min(limit,len(y)),seed=seed,
                                  stratified=bool(args.get("stratified")),progress=progress)
            if not math.isfinite(result["max_error"]) or result["max_error"]>1e-5:
                raise Problem("贡献值加和校验失败，已停止发布解释。")
            s["shap"]=dict(result,part=scope)
            remove(s,"report")
            s["stage"]="evaluated" if s.get("test") else ("locked" if s.get("locked") else "trained")
            return
        if not s.get("locked") or args.get("confirm") is not True or s.get("test"):
            raise Problem("先锁定候选并明确确认一次性解封。")
        with self.tx() as c:
            row=c.execute("SELECT * FROM seals WHERE fingerprint=?",(fp,)).fetchone()
            if row["state"]!="unused" and not (row["state"]=="opened" and row["run"]==s["run"]):
                raise Problem("文件留出集已用，不允许换模型重复解封。")
            s["exploratory"]=bool(row["exposed"] or s["synthetic"])
            c.execute("UPDATE seals SET state='opened',run=? WHERE fingerprint=?",(s["run"],fp))
            self.audit(c,s["id"],"holdout_open",s["locked"])
        progress(.2,"评估已锁定候选")
        X,y,months=features.transform(part,"test",pipe,s["selected"])
        prob=models.predict(model,X)
        s["test"]=evaluation.evaluate(y,prob,months=months,reference=s["training"]["train"]["reference"],
                    threshold=s["training"]["threshold"],groups=dataset.groups(part,"test"),
                    band_count=int(args.get("band_count",10)),band_cuts=args.get("band_cuts"))
        s["stage"]="evaluated"
        remove(s,"report")

    @staticmethod
    def _screen_features(X, y, names, strategy, limit):
        """Training-only, deterministic screening trace.

        This is deliberately a transparent candidate screen, not a claim that a
        third-party Boruta/Lasso implementation is installed.  The final model
        still records the selected variables and the exact trace for review.
        """
        if strategy in (None, "none"):
            return list(names), []
        if type(limit) is not int or not 1 <= limit <= len(names):
            raise Problem("特征筛选上限必须在 1 到候选变量数之间。")
        n=len(y); positive=sum(y); mean_y=positive/n
        scores=[]
        for name in names:
            col=X[name]; mean=sum(col)/n
            vx=sum((v-mean)**2 for v in col); vy=sum((v-mean_y)**2 for v in y)
            signal=abs(sum((v-mean)*(label-mean_y) for v,label in zip(col,y))) / ((vx*vy)**0.5 or 1.0)
            scores.append((signal,name))
        scores.sort(key=lambda x:(-x[0],x[1]))
        kept=[name for _,name in scores[:limit]]
        trace=[dict(step=i+1,feature=name,score=round(score,8),reason=(
            "训练段前向逐步候选" if strategy=="stepwise" else
            "训练段 L1 代理候选排序" if strategy=="lasso" else
            "训练段 shadow 阈值代理排序" if strategy=="boruta" else "训练段信号排序"))
               for i,(score,name) in enumerate(scores[:limit])]
        return kept, trace

    def train(self,s,work,part,pipe,args,progress):
        current_rule_set=s.get("current_rule_set")
        if args.get("rule_set_id") is not None and args["rule_set_id"]!=current_rule_set:
            raise Problem("规则版本集已变化，请刷新并重新确认训练。")
        rule_set=s.get("rule_sets",{}).get(current_rule_set) if current_rule_set else None
        if current_rule_set and rule_set is None:
            raise Problem("当前规则版本集缺失，请重新分析特征。")
        selected=args.get("selected")
        if not isinstance(selected,list) or not selected or len(set(selected))!=len(selected):
            raise Problem("请选择至少一个不重复的特征。")
        if set(selected)-{r["name"] for r in s["features"] if r["usable"]}:
            raise Problem("角色列及未登记列不可入模。")
        selected_set=set(selected)
        related=[]
        for f in s["features"]:
            if f["name"] not in selected_set: continue
            for pair in f.get("related",[]):
                if pair.get("name") in selected_set and abs(float(pair.get("rho",0)))>=.7:
                    related.append(tuple(sorted((f["name"],pair["name"]))))
        if related and not args.get("correlation_override"):
            pairs=sorted(set(related))[:8]
            raise Problem("入模特征相关性过高，请至少移除一项或明确确认例外："+"、".join("/".join(p) for p in pairs))
        algo=args["algo"]
        catalog=models.catalog()
        if algo not in catalog or not catalog[algo]["available"]:
            raise Problem("算法不可用，请先完成依赖检查。")
        method=args.get("method","fixed")
        params,space=args.get("params",{}),args.get("space",{})
        budget=bound(args.get("budget",1),1,50)
        seed=bound(args.get("seed",42),0,2**31-1)
        objective=args.get("objective","ap")
        if objective not in ("ap","auc","ks"):
            raise Problem("只能使用验证 AP、AUC 或 KS 选优。")
        threshold=args.get("threshold",.5)
        if not isinstance(threshold,(int,float)) or not 0<threshold<1:
            raise Problem("风险阈值必须在 0 和 1 之间。")
        if method=="tpe":
            if not models.tpe_available():
                raise Problem("未安装 Optuna。")
            plans=[None]*len(models.candidates(algo,params,"grid",space,budget,seed=seed))
        else:
            plans=list(models.candidates(algo,params,method,space,budget,seed=seed))
        if not plans or len(plans)>budget:
            raise Problem("没有合法试验或预算不足。")
        progress(.01,"应用训练段冻结管线")
        candidate_features=list(selected)
        X,y,months=features.transform(part,"train",pipe,candidate_features)
        screening=args.get("selection_method","none")
        max_features=args.get("max_features",len(candidate_features))
        selected,screening_trace=self._screen_features(X,y,candidate_features,screening,max_features)
        if selected != candidate_features:
            X,y,months=features.transform(part,"train",pipe,selected)
        V,z,vm=features.transform(part,"validation",pipe,selected)
        trials=[]
        history=[]
        best=None
        start=time.monotonic()
        for i,p in enumerate(plans):
            if i and time.monotonic()-start>1800:
                break
            if method=="tpe":
                p=models.tpe_candidate(algo,params,space,history,seed=seed)
            def update(f,msg):
                progress(.06+.78*(i+f)/len(plans),f"试验 {i+1}/{len(plans)} · {msg}")
            update(0,"拟合")
            model=models.fit(algo,X,y,p,seed=seed,progress=update)
            m=evaluation.metrics(z,models.predict(model,V))
            score=m[objective]
            if score is None or not math.isfinite(score):
                raise Problem("验证段无法计算主指标，请检查两类样本是否齐全。")
            trials.append(dict(number=i+1,params=model["params"],metrics={k:m.get(k) for k in ("auc","ks","ap","brier","logloss")}))
            history.append((p,score))
            if best is None or score>best[0]:
                best=(score,i+1,model)
        _,winner,model=best
        progress(.85,"计算训练和开发验证指标")
        write_obj(work/"model.json",model)
        restored=read_obj(work/"model.json")
        tp=models.predict(model,X)
        vp=models.predict(model,V)
        check=models.predict(restored,V)
        if max(abs(a-b) for a,b in zip(vp,check,strict=True))>1e-6 or any(
                (a>=threshold)!=(b>=threshold) for a,b in zip(vp,check,strict=True)):
            raise Problem("模型回放不一致，已阻止发布。")
        train=evaluation.evaluate(y,tp,months=months,threshold=threshold,groups=dataset.groups(part,"train"),
                                  band_count=int(args.get("band_count",10)),band_cuts=args.get("band_cuts"))
        validation=evaluation.evaluate(z,vp,months=vm,reference=train["reference"],
                          threshold=threshold,groups=dataset.groups(part,"validation"),
                          band_count=int(args.get("band_count",10)),band_cuts=args.get("band_cuts"))
        result=dict(algo=algo,params=model["params"],backend=model.get("backend",algo),
                    converged=model.get("converged"),objective=objective,threshold=threshold,
                    train=train,validation=validation,trials=trials,winner=winner,method=method,
                    space=space,seed=seed,elapsed=round(time.monotonic()-start,2),
                    selection_method=screening,max_features=max_features,screening_trace=screening_trace,
                    candidate_features=candidate_features,rule_set=(
                        dict(id=rule_set["id"],digest=rule_set["digest"],
                             feature_versions=dict(rule_set["feature_versions"]))
                        if rule_set else None))
        remove(s,"shap","locked","test","report")
        s.update(selected=selected,training=result,model_digest=digest(restored),run=work.name,stage="trained")
