"""把清单里的 GitHub 仓库下载并解包到 hub/。

只做三件事：下 tarball、解包、记录 Manfiest；不执行任何仓库代码、不安装依赖。
codeload 的 tarball 根目录名形如 <repo>-<commit-sha>/，因此无需 GitHub API 即可锁版本。
选择性子目录用 keep 前缀控制，避免把 50 MB 级仓库整个塞进项目目录。
"""
import hashlib
import json
import os
import shutil
import sys
import tarfile
import ntpath
import time
import urllib.request
from pathlib import Path

HUB = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
CACHE = HUB / ".cache"

TARGETS = [
    # (owner/repo, 目标子目录, keep 前缀列表或 None=全量, 角色说明)
    ("ansys/pyaedt-mcp", "mcp/pyaedt-mcp", None, "Ansys 官方 PyAEDT MCP Server（执行层候选）"),
    ("Kk5212/Multi_Agent_Design_with_HFSS_MCP_Server", "mcp/multi-agent-hfss-mcp", None, "HFSS 多智能体原型（直接相关）"),
    ("AI4Science-WestlakeU/BuildArena", "repos/BuildArena", None, "五角色 P-D-R-G-B 与六维难度（核心参考）"),
    ("build-arena/BuildArena-2.0", "repos/BuildArena-2.0", None, "BuildArena 2.0，MCP 工具集成"),
    ("ansys/pyaedt-examples", "repos/pyaedt-examples", ["examples/high_frequency"], "Ansys 官方高频/HFSS 全波示例"),
    ("langchain-ai/langgraph-supervisor-py", "repos/langgraph-supervisor-py", None, "LangGraph 多智能体 supervisor 示例"),
    ("microsoft/agent-framework", "repos/agent-framework", None, "五种编排模式参考"),
    ("FoundationAgents/MetaGPT", "repos/MetaGPT", None, "SOP 角色分工参考"),
    ("camel-ai/camel", "repos/camel", ["docs", "README.md", "README_EN.md"], "Role-playing / Critic 方法（仅文档）"),
    ("crewAIInc/crewAI", "repos/crewAI", ["docs", "README.md", "LICENSE"], "Crew / Flow 状态管理（仅文档）"),
    ("openai/openai-agents-python", "repos/openai-agents-python", None, "Agent-as-Tool / Handoff / Guardrails"),
    ("jdilla1277/agentcad", "repos/agentcad", None, "CAD 脚本执行与几何检查"),
    ("gurul/gencad", "repos/gencad", None, "FreeCAD Headless + MCP"),
    ("gNucleus-AI/freecad-validator", "repos/freecad-validator", None, "CAD 可编辑性验证器"),
    ("noahshinn/reflexion", "repos/reflexion", None, "反馈反思式重试基线"),
    ("hkuds/cli-anything", "repos/cli-anything", ["freecad/agent-harness/cli_anything/freecad"], "FreeCAD agent harness（仅 freecad 子目录）"),
    ("vamseeachanta/workspace-hub", "repos/workspace-hub", [".agents/skills/engineering/cad/freecad-automation"], "FreeCAD 自动化 skill（仅该 skill）"),
    ("CadQuery/cadquery-contrib", "repos/cadquery-contrib", ["mcp-server"], "CadQuery MCP Server"),
    ("tuzengji/pyaedt-hfss-antenna", "skills/pyaedt-hfss-antenna", None, "PyAEDT HFSS 天线 9 步工作流 skill"),
    ("LZT001107/hfss-api-skill", "skills/hfss-api-skill", None, "HFSS API 建模 / 导出 skill"),
    ("anthropics/skills", "skills/anthropic-skills", None, "Anthropic 官方 skill 范例"),
    ("crewAIInc/skills", "skills/crewai-skills", None, "CrewAI skill 组织方式"),
    ("agentskills/agentskills", "skills/agentskills-spec", None, "Agent Skills 格式规范"),
]


def download(url, dest, tries=4):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "emdesignarena-hub-fetch"})
            h = hashlib.sha256()
            size = 0
            with urllib.request.urlopen(req, timeout=300) as r, open(dest, "wb") as fh:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    fh.write(chunk)
                    h.update(chunk)
                    size += len(chunk)
            return size, h.hexdigest()
        except Exception as exc:
            print(f"      重试 {i + 1}/{tries}: {exc}", flush=True)
            if i + 1 < tries:
                time.sleep(3 * (i + 1))
    return None


def _win_ext(p):
    """Windows 扩展长度路径前缀，绕过 260 字符限制（无需改注册表）。"""
    if os.name != "nt":
        return str(p)
    p = str(p)
    if p.startswith("\\\\?\\"):
        return p
    return "\\\\?\\" + os.path.abspath(p)


def extract(tar_path, dest, keep):
    dest.mkdir(parents=True, exist_ok=True)
    ext_dest = _win_ext(dest)
    n = 0
    root = None
    with tarfile.open(tar_path, "r:gz") as tf:
        for m in tf:
            parts = m.name.split("/", 1)
            if root is None and len(parts) == 2:
                root = parts[0]
            if len(parts) < 2:
                continue
            rel = parts[1]
            if keep is not None and not any(rel == k or rel.startswith(k.rstrip("/") + "/") for k in keep):
                continue
            normalized = rel.replace("\\", "/")
            if ntpath.splitdrive(normalized)[0] or normalized.startswith("/") or ".." in normalized.split("/"):
                raise ValueError("unsafe archive member: " + m.name)
            resolved = (dest / normalized).resolve()
            if not resolved.is_relative_to(dest.resolve()):
                raise ValueError("archive member escapes destination: " + m.name)
            rel_win = str(Path(normalized))
            if m.isdir():
                os.makedirs(os.path.join(ext_dest, rel_win), exist_ok=True)
                n += 1
            elif m.isfile():
                target = os.path.join(ext_dest, rel_win)
                os.makedirs(os.path.dirname(target), exist_ok=True)
                src = tf.extractfile(m)
                if src is None:
                    continue
                with src, open(target, "wb") as fh:
                    shutil.copyfileobj(src, fh)
                n += 1
    return n, root


def dir_size(p):
    total = 0
    for root, _dirs, files in os.walk(_win_ext(p)):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    records = []
    old = {}
    manifest_path = HUB / "MANIFEST.json"
    if manifest_path.exists():
        try:
            old = {r["repo"]: r for r in json.loads(manifest_path.read_text(encoding="utf-8")).get("targets", [])}
        except Exception:
            old = {}
    for full, sub, keep, role in TARGETS:
        target = HUB / sub
        if target.exists() and any(target.iterdir()):
            rec = dict(old.get(full) or {"repo": full, "path": sub, "role": role, "keep": keep})
            rec["status"] = "skipped-exists"
            records.append(rec)
            print(f"[skip] {full} 已存在", flush=True)
            continue
        rec = {"repo": full, "path": sub, "role": role, "keep": keep, "status": "pending"}
        tmp = CACHE / f"{full.replace('/', '__')}.tar.gz"
        url = f"https://codeload.github.com/{full}/tar.gz/HEAD"
        print(f"[get ] {full} …", flush=True)
        got = download(url, tmp)
        if not got:
            rec["status"] = "download-failed"
            records.append(rec)
            print(f"[fail] {full} 下载失败", flush=True)
            continue
        rec["tarball_bytes"], rec["tarball_sha256"] = got
        rec["source_url"] = url
        try:
            n, root = extract(tmp, target, keep)
            rec["status"] = "ok"
            rec["entries"] = n
            rec["extracted_bytes"] = dir_size(target)
            if root and "-" in root:
                tail = root.rsplit("-", 1)[1]
                if 7 <= len(tail) <= 40 and all(c in "0123456789abcdef" for c in tail.lower()):
                    rec["commit_sha"] = tail
                    rec["short_sha"] = tail[:12]
        except Exception as exc:
            rec["status"] = f"extract-failed: {exc}"
            print(f"[fail] {full} 解包: {exc}", flush=True)
        finally:
            tmp.unlink(missing_ok=True)
        rec["fetched_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        print(f"[ok  ] {full} -> {sub}  ({rec.get('extracted_bytes', 0)/1e6:.1f} MB, {rec.get('entries', 0)} 项, {rec.get('short_sha','?')})", flush=True)
        records.append(rec)
    shutil.rmtree(CACHE, ignore_errors=True)
    manifest_path.write_text(
        json.dumps({"generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "source": "GitHub codeload tarballs (HEAD); commit sha parsed from tarball root; sha256 = archive digest",
                    "targets": records},
                   ensure_ascii=False, indent=2),
        encoding="utf-8")
    print("MANIFEST 写出：", manifest_path)


if __name__ == "__main__":
    main()
