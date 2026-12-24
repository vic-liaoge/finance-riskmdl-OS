"""Strictly typed UI defaults. No security switches or external addresses."""
import json
from pathlib import Path
import math


FILE=Path(__file__).with_name('defaults.json')


def validate(d):
    if not isinstance(d,dict) or d.keys()!={"schema_version","split_ratios","seed","algorithm","objective",
                                            "trial_budget","feature_adjustment_limit","threshold",
                                            "shap_limit","report_days"}:
        raise ValueError("配置字段集合不匹配，请检查说明书的默认配置区。")
    for k,lo,hi in (("schema_version",1,1),("seed",0,2147483647),("trial_budget",1,50),
                    ("feature_adjustment_limit",1,20),("shap_limit",30,5000000),("report_days",1,90)):
        if type(d[k]) is not int or not lo<=d[k]<=hi:
            raise ValueError(f"{k} 需要 {lo} 至 {hi} 的整数")
    ratios=d["split_ratios"]
    if (not isinstance(ratios,list) or len(ratios)!=3 or
        any(type(x) not in (int,float) or not 0<x<100 for x in ratios) or
        not math.isclose(sum(ratios),100,abs_tol=1e-8,rel_tol=0)):
        raise ValueError("split_ratios 要求三个正数且合计 100")
    if d["algorithm"] not in ("lr","tree","gbdt","xgb","lgb"):
        raise ValueError("未知算法")
    if d["objective"] not in ("ap","ks","auc"):
        raise ValueError("主指标不受支持")
    if type(d["threshold"]) not in (int,float) or not 0<d["threshold"]<1:
        raise ValueError("风险阈值须在 0 与 1 之间")
    return d


def defaults():
    return validate(json.loads(FILE.read_text(encoding="utf8")))
