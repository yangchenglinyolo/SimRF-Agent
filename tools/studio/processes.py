"""One solver slot per backend, with cancellation of only the owned process tree."""
import os
import signal
import subprocess
import threading
import time

from tools.agent.team_runtime import Cancelled

SOLVER_SLOT = threading.Lock()


def terminate(process):
    if process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    else:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def run_process(command, *, cwd, env, stdout, cancelled, timeout=7200):
    if cancelled():
        raise Cancelled("仿真任务已取消")
    kwargs = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {"start_new_session": True}
    process = subprocess.Popen(command, cwd=cwd, env=env, stdout=stdout, stderr=subprocess.STDOUT, **kwargs)
    started = time.monotonic()
    try:
        while process.poll() is None:
            if cancelled():
                raise Cancelled("仿真任务已取消，已停止所属命令行进程树")
            if time.monotonic() - started > timeout:
                raise TimeoutError("仿真任务超时")
            time.sleep(0.2)
        if cancelled():
            raise Cancelled("仿真已结束，但任务已取消，结果不提交当前设计")
        return subprocess.CompletedProcess(command, process.returncode)
    finally:
        terminate(process)
