#!/usr/bin/env python3
"""Start the interactive workbench or the restricted stdio adapter."""
import argparse
import os
from pathlib import Path
import sys


def main():
    if sys.version_info<(3,12):
        raise SystemExit("需要 Python 3.12 或 3.13，建议 3.13.13。")
    os.umask(0o077)
    p=argparse.ArgumentParser(description="Risk OS 本地建模工作台")
    p.add_argument("--home",type=Path,default=Path.home()/".risk-mdl-os"/"dsh-v1")
    p.add_argument("--port",type=int,default=0)
    p.add_argument("--mcp",action="store_true")
    p.add_argument("--check",action="store_true")
    p.add_argument("--no-browser",action="store_true")
    args=p.parse_args()
    if args.mcp:
        from risk_os.mcp import serve
        serve(args.home.expanduser())
        return
    from risk_os import models
    from risk_os.server import Application,LocalHTTP,Handler
    from risk_os.workflow import Engine
    from risk_os.store import write_obj
    import webbrowser
    if args.check:
        print("Python",sys.version.split()[0])
        for k,v in models.catalog().items():
            print(k,"可用" if v["available"] else v["reason"])
        print("Optuna TPE","可用" if models.tpe_available() else "未安装")
        return
    if not 0<=args.port<=65535:
        p.error("无效端口")
    import fcntl
    home=args.home.expanduser().resolve()
    home.mkdir(mode=0o700,parents=True,exist_ok=True)
    if home.stat().st_mode & 0o077:
        raise SystemExit("数据目录必须为当前用户私有，权限 700。")
    with (home/"instance.lock").open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("该数据目录已有运行中的工作台。")
        try:
            host=LocalHTTP(("127.0.0.1",args.port),Handler)
        except OSError as exc:
            raise SystemExit(f"无法启动本地回环服务，请检查端口和应用权限。{exc}")
        with host:
            engine=Engine(home)
            app=host.app=Application(engine,host.server_port)
            marker=home/"bridge.json"
            try:
                marker.with_suffix(".tmp").unlink(missing_ok=True)
                write_obj(marker,{"port":host.server_port,"token":app.mcp})
                print(f"Risk OS 已启动 · {app.origin} · 按 Ctrl+C 停止")
                if args.no_browser or not webbrowser.open(app.url()):
                    print("请在本机浏览器打开以下临时入口，勿转发")
                    print(app.url())
                host.serve_forever()
            except KeyboardInterrupt:
                print("正在关闭工作台。")
            finally:
                marker.unlink(missing_ok=True)
                engine.close()


if __name__=="__main__":
    main()
