"""Print client-side stdio examples only. Does not edit host configuration."""
import argparse
import json
from pathlib import Path
import sys


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--format",choices=["json","codex","dsh"],default="json")
    p.add_argument("--home",type=Path,help="Match the launcher's private data directory.")
    ns=p.parse_args()
    argv=["-B",str(Path(__file__).resolve().parents[1]/"launch.py"),"--mcp"]
    if ns.home is not None:
        argv.extend(["--home",str(ns.home.expanduser().resolve())])
    config={"command":sys.executable,"args":argv}
    if ns.format=="codex":
        print("[mcp_servers.risk_os]")
        for key,value in config.items():
            print(key,"=",json.dumps(value,ensure_ascii=False))
    else:
        if ns.format=="dsh":
            config["transport"]="stdio"
        print(json.dumps({"mcpServers":{"risk_os":config}},ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
