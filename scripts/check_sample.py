"""Explicit local acceptance run. Never requests a holdout unlock or prints records."""
import argparse
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from risk_os.workflow import Engine
from risk_os.store import token


def main():
    p=argparse.ArgumentParser(description="仅供本项目样本的本机开发段验收，不解封测试。")
    p.add_argument("csv",type=Path)
    args=p.parse_args()
    os.umask(0o077)
    start=time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="risk-check-") as folder:
        e=Engine(folder)
        try:
            with args.csv.open("rb") as f:
                s=e.import_data(f,args.csv.stat().st_size,"本机功能检查",True)
            elapsed={"import":round(time.perf_counter()-start,2)}
            def run(action,**kwargs):
                nonlocal s
                begin=time.perf_counter()
                e.submit(s["id"],s["revision"],token(),action,kwargs,True)
                s=e.state(s["id"])
                if s["holdout"]["state"]!="unused" or "test" in s or "test" in s["summary"]["counts"]:
                    raise RuntimeError("测试边界异常，终止。")
                elapsed[action]=round(time.perf_counter()-begin,2)

            run("freeze",config=dict(target="y_label",group="fin_cust_id",date="credit_create_date",
                                      flag="split_flag",mode="ratio",seed=42))
            run("analyze")
            n=len(s["selected"])
            run("train",algo="lr",selected=s["selected"][:8])
            run("explain",limit=1000,stratified=True)
            run("report")
            report=e.report(s["report"]["id"])
            mem=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if sys.platform=="darwin" else 1024)
            output=dict(seconds=elapsed,peak_MiB=round(mem,1),
                        partitions=s["summary"]["counts"],features=len(s["features"]),recommended=n,
                        selected=len(s["selected"]),
                        validation={k:round(s["training"]["validation"]["metrics"][k],6)
                                    for k in ("auc","ks","ap","brier")},
                        shap_n=s["shap"]["n"],shap_max_error=s["shap"]["max_error"],
                        sections=len(report["content"]["sections"]),holdout=s["holdout"]["state"])
            print(json.dumps(output,ensure_ascii=False,indent=2))
        finally:
            e.close()


if __name__=="__main__":
    main()
