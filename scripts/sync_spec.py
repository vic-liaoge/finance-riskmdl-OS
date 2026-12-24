"""Check or apply the single approved JSON block of the product manual."""
import argparse
import json
import os
from pathlib import Path
import re
import sys
import tempfile

BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE))
from risk_os.config import FILE, defaults, validate


def unique(pairs):
    result={}
    for k,v in pairs:
        if k in result:
            raise ValueError("重复键 "+k)
        result[k]=v
    return result


def parse(text):
    rows=re.findall(r"^<!-- RISK_OS_DEFAULTS_START -->\s*```json\n(.*?)\n```\s*<!-- RISK_OS_DEFAULTS_END -->\s*$",text,re.S|re.M)
    if (text.count("<!-- RISK_OS_DEFAULTS_START -->")!=1 or text.count("<!-- RISK_OS_DEFAULTS_END -->")!=1
            or len(rows)!=1 or len(rows[0])>4096):
        raise ValueError("必须保留且仅保留一个默认配置区，最多 4096 字符。")
    return validate(json.loads(rows[0],object_pairs_hook=unique))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--manual',type=Path,default=BASE.parent/'agent'/'V1-产品功能说明书.md')
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--apply',action='store_true')
    mode.add_argument('--interactive',action='store_true')
    args=p.parse_args()
    before=defaults()
    target=parse(args.manual.read_text(encoding="utf8"))
    delta=[k for k in target if before[k]!=target[k]]
    for k in delta:
        print(f"{k}  {before[k]} → {target[k]}")
    if not delta:
        print("说明书与应用默认值一致。")
        return
    if args.interactive:
        if input("输入 YES 并回车应用以上差异，直接回车取消。 ").strip()!="YES":
            print("已取消，未应用。")
            return
    elif not args.apply:
        print("校验通过，尚未应用。")
        return
    with tempfile.NamedTemporaryFile(mode="w",encoding="utf8",dir=FILE.parent,delete=False) as out:
        json.dump(target,out,ensure_ascii=False,indent=2,allow_nan=False)
        out.write("\n")
        out.flush()
        os.fsync(out.fileno())
    os.replace(out.name,FILE)
    print("已同步默认值。请刷新页面。不会重新计算或覆盖历史版本。")


if __name__=='__main__':
    try:
        main()
    except (OSError,ValueError,EOFError) as exc:
        raise SystemExit(f"配置未应用。{exc}")
