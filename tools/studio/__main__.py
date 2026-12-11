"""python -m tools.studio serve | chat | show | run"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser

from tools.studio.core import ROOT


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="RFDesignBench 浏览器与命令行工作台")
    parser.add_argument("command", nargs="?", choices=["serve", "open", "chat", "show", "run", "cancel"], default="serve")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="打开浏览器")
    parser.add_argument("--session", help="继续一个已保存会话")
    parser.add_argument("--message", help="单次对话；不传则进入交互终端")
    parser.add_argument("--with-hfss", action="store_true")
    parser.add_argument("--ads-rounds", type=int, default=3)
    parser.add_argument("--acknowledge-dfm", action="store_true")
    args = parser.parse_args()
    base = f"http://127.0.0.1:{args.port}"
    if args.command == "serve":
        from tools.studio.server import make_server
        server = make_server(args.port)
        print(f"RFDesignBench Studio: {base}", flush=True)
        if args.open:
            webbrowser.open(base)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
        return

    def request(path, payload=None, token=None):
        headers = {"Content-Type": "application/json"}
        if token:
            headers["X-Studio-Token"] = token
        req = urllib.request.Request(base + path, headers=headers,
                                     data=json.dumps(payload).encode() if payload is not None else None)
        try:
            with urllib.request.urlopen(req, timeout=15) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            raise RuntimeError(json.load(exc).get("error", str(exc))) from exc

    try:
        boot = request("/api/bootstrap")
    except urllib.error.URLError:
        logs = ROOT / "runs/studio"
        logs.mkdir(parents=True, exist_ok=True)
        with (logs / "server.log").open("a", encoding="utf-8") as output:
            subprocess.Popen([sys.executable, "-m", "tools.studio", "serve", "--port", str(args.port)],
                             cwd=ROOT, stdout=output, stderr=subprocess.STDOUT,
                             creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        for _ in range(40):
            time.sleep(0.25)
            try:
                boot = request("/api/bootstrap")
                break
            except urllib.error.URLError:
                continue
        else:
            raise RuntimeError("本地服务启动失败，请查看 runs/studio/server.log")
    if boot.get("app") != "RFDesignBench Studio":
        raise RuntimeError("指定端口不是本项目服务")
    token = boot["token"]
    config = {key: os.environ[env] for key, env in [("api_key", "OPENAI_API_KEY"),
              ("base_url", "OPENAI_BASE_URL"), ("model", "RFDB_LLM_MODEL")] if os.environ.get(env)}
    if config:
        request("/api/config", config, token)
    sid = args.session or (boot["sessions"][0]["id"] if boot["sessions"] else request("/api/sessions", {}, token)["id"])
    endpoint = f"/api/sessions/{sid}"
    print(f"会话 {sid}\n浏览器 {base}/?session={sid}")
    if args.open or args.command == "open":
        webbrowser.open(base + "/?session=" + sid)
    if args.command == "open":
        return

    def wait():
        last = 0
        while True:
            data = request(endpoint)
            for event in data["events"][last:]:
                print(f"[{event['role']}] {event['status']}", flush=True)
            last = len(data["events"])
            if not data["busy"]:
                return data
            time.sleep(1)

    def run():
        request(endpoint + "/run", {"ads_rounds": args.ads_rounds, "with_hfss": args.with_hfss,
                                    "acknowledge_dfm": args.acknowledge_dfm}, token)
        data = wait()
        print(json.dumps(data["jobs"][-1], ensure_ascii=False, indent=2))

    if args.command == "show":
        print(json.dumps(request(endpoint), ensure_ascii=False, indent=2))
    elif args.command == "cancel":
        print(json.dumps(request(endpoint + "/cancel", {}, token), ensure_ascii=False))
    elif args.command == "run":
        run()
    else:
        print("命令：/show 参数与方案，/files 产物，/run 仿真，/cancel 取消，/exit 退出")
        while True:
            message = args.message or input("\n你 > ").strip()
            if message == "/exit":
                break
            if message == "/show":
                state = request(endpoint)
                print(json.dumps({"plan": state["plan"], "params": state["params"]}, ensure_ascii=False, indent=2))
            elif message == "/files":
                print(json.dumps(request(endpoint + "/artifacts"), ensure_ascii=False, indent=2))
            elif message == "/run":
                run()
            elif message == "/cancel":
                print(json.dumps(request(endpoint + "/cancel", {}, token), ensure_ascii=False))
            elif message:
                request(endpoint + "/chat", {"message": message}, token)
                state = wait()
                print("\nAgent > " + state["messages"][-1]["content"])
            if args.message:
                break


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, EOFError, KeyboardInterrupt) as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1)
