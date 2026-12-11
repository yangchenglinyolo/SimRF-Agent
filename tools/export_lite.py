"""Create a source-only RFDesignBench transfer kit with scoped project lessons."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import zipfile

ROOT=Path(__file__).resolve().parents[1]
TEXT={".py",".json",".yaml",".yml",".toml",".md",".html",".css",".js",".svg",".bib",".ps1",".cmd"}
SKIP={"__pycache__",".pytest_cache",".git",".venv","node_modules","runs","audit","results","work","output","outputs","llm_calls"}


def walk(folder):
    for parent,dirs,files in os.walk(folder):
        dirs[:]=[d for d in dirs if d not in SKIP and not d.endswith((".aedtresults",".pyaedt"))]
        for name in files:
            yield Path(parent)/name


def write(path,text):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(text,encoding="utf-8")


def copy_text(source,destination):
    for path in walk(source):
        if path.suffix.lower() in TEXT and path.stat().st_size<2_000_000:
            target=destination/path.relative_to(ROOT)
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(path,target)


def experiences(target):
    notes=target/"项目经验库"
    write(notes/"00_阅读顺序.md","""# RFDesignBench 项目经验库

先读建模与物理反馈经验，再按项目索引阅读各工程记录。这里保留方法、适用条件、失败教训和来源，不携带仿真原始数据。历史报告中的 PASS 只属于当时精确版本与范围；迁移后必须重新建模、求解和验收。摘录不是独立复核，未决因果解释仍是待检验假设。

各电脑的新运行用 `python tools/collect_experience.py runs --output 新电脑经验.json` 汇总，再将这些小文件复制到本文件夹的“新增经验”中。不同机器结果不要互相覆盖，记录软件版本、任务身份、参数和复现命令。
""")
    write(notes/"01_建模经验.md","""# 建模经验

1. 用物理公式产生初值，用固定模板编译几何；LLM 只提出受约束的设计修改。
2. 叠层统一决定 z 坐标。板厂标称厚度与材料来源须明确，不能为优化随意改成自定义薄层。
3. 本项目新线宽采用 0.1 mm 网格；先量化，再评价真实几何，旧小数尺寸模型不能冒充当前模型。
4. 有限厚度铜优先；孔壁、钻孔、焊盘、避空、回流各有对象与依赖。实心铜柱不能自动声称等价于镀铜孔。
5. 预期导体接触应显式声明；避免只检查包围盒或顶点距离。布尔顺序与工具对象生命周期必须固定。
6. 参数、稳定对象名、坐标系和端口锚点驱动模型；不要依赖 faces[0] 等可变编号。
7. 端口积分线、参考导体、参考面、端口角色必须与真实传输结构一致；旋转/镜像后重新验证。
8. 铜形、走线中心线、电长度不是一回事。多层馈网必须记录解析长度、CAD 误差及所处介质，不能用等图长代替等电长度。
9. 天线单元到子阵/阵列会改变邻域、互耦与激励条件，不能直接继承单元性能通过。
10. 每个候选用新目录，保留原工程。BUILD_VERIFIED 只证明对应构建门禁，不等于 SOLVE_VERIFIED 或 RF PASS。

来源：PGGS、双闭环运行记录、HFSS/ADS 建模规范、Wilkinson/过渡/天线及馈网项目说明。详细历史摘录见项目记录。
""")
    write(notes/"02_物理反馈经验.md","""# 物理反馈经验

1. INVALID 是求解或数据不可用；FAIL 是可信性能不达标。不能用无效数据推断物理根因。
2. ADS 达标不保证 HFSS 达标。本轮短臂 Wilkinson：ADS 两轮由 FAIL 到 PASS，HFSS 原生构建及求解可信，但隔离度 9.039 dB 低于 15 dB，按一轮 HFSS 预算停止。
3. 几何变化后重新过建模门禁；旧结果只可作为历史预测，不能作为新候选的全波证据。
4. 竞争假设先写预期响应，再做单参数受控干预；改善支持该局部修复，但未必唯一确定根因。
5. 三端口功分器同时检查全部端口匹配、两输出隔离、额外插损、功分误差和幅相；别把理想分功损耗当成额外损耗。
6. 移相器必须绑定全部冻结控制状态、参考状态、状态映射及器件模型。电路/EM 混合通过不等于完整开关与偏置物理链路通过。
7. 反射式移相器要同时评价相位覆盖、步进、匹配、损耗；理想电桥替代试验只能支持诊断，不能直接证明全部差距只来自某个器件。
8. 阵列使用真实激励下的主动反射、互耦、轴比、增益与方向图；只有 S11 或阵列因子不能证明完整阵列验收。
9. 局部模型或独立模块通过不等于装配通过；参考面、邻域耦合与回流结构可能要求联合 EM。
10. 固定硬指标与预算，失败不能用事后放宽标准消除。保留最佳可信候选；独立验收与搜索判据分开。

精确数值只属于原始任务身份。本包没有原始求解数据，因此这里的历史数值不构成迁移后的验收证据。
""")
    write(notes/"03_迁移与多机实验.md","""# 迁移与多机实验

- 每台电脑各自安装 Python、ADS/HFSS 与许可证；本包不包含解释器、软件安装包、许可证或 API 密钥。
- 每机创建独立环境、独立 ASCII 工作目录与 run ID，设置求解器路径后先做离线预检。
- 相同任务卡、参数、模板与求解设置才能比较；记录实际软件版本、收敛信息、端口与材料假设。
- 不搬运旧缓存和求解结果，避免旧身份命中；需要复核历史结论时回原机找原始数据。
- 经验分为 PROPOSED、TESTED、VERIFIED_IN_SCOPE；未经新证据确认的推测不得升级为已验证规律。
- 机器间只交换本文件夹的小型经验记录。后续大数据留在各自电脑，按需单独归档。
""")
    write(notes/"04_新项目经验模板.md","""# 新项目经验记录

项目 / 机器 / 日期：
需求与任务卡版本：
模板与代码身份：
频段 / 叠层来源 / 端口 / 控制状态 / 邻域：
实际软件版本与复现命令：
建模问题与失败规则：
修复补丁及边界：
竞争物理假设与预期响应：
真实干预结果及代价：
构建 / 求解可信性 / 性能 / 独立验收状态：
可复用经验与适用范围：
尚未验证的解释：
原始证据在本机的位置与哈希：

这里只写摘要与证据索引，不粘贴全量 S 参数、场数据或大型日志。
""")
    projects=[p for p in sorted((ROOT/"designs").iterdir()) if p.is_dir() and not p.name.startswith("_")] if (ROOT/"designs").is_dir() else []
    projects += [ROOT/"closure_20261027",ROOT/"closure_20261027/deliverables/wilkinson_1to4"]
    projects += [ROOT/"closure_20261027/antenna"/name for name in ["a1_element","a2_subarray","a4_array","t1_transition"]]
    projects += [ROOT/"closure_20261027/srf16"/name for name in ["coupon90","srf4","srf16"]]
    index=[]
    for number,project in enumerate(projects,1):
        if not project.is_dir(): continue
        reports=[]
        # Prune large solver trees and only read small human-written summaries.
        for path in walk(project):
            if path.suffix.lower()==".md" and len(path.relative_to(project).parts)<=3 and path.stat().st_size<500_000:
                reports.append(path)
        reports.sort(key=lambda p:(len(p.relative_to(project).parts),-p.stat().st_mtime,p.name))
        filename=f"{number:02d}_{project.name}.md"
        body=f"# {project.name}\n\n来源目录：`{project.relative_to(ROOT).as_posix()}`\n\n性质：历史项目经验摘录；不携带数据、不重新授予验证状态。正文中的原机路径只作来源定位。\n"
        used=[]
        for path in reports[:5]:
            excerpt=path.read_text(encoding="utf-8-sig",errors="replace")[:16000]
            body+=f"\n## 来源：{path.relative_to(ROOT).as_posix()}\n\n{excerpt}\n"
            used.append(str(path.relative_to(ROOT)))
        if not used:
            body+="\n该工程目录没有可用的简短项目说明，未据脚本名或仿真文件推断 PASS。请使用新项目经验模板补录；其模型或数据留在原机。\n"
        write(notes/"项目记录"/filename,body)
        index.append({"project":str(project.relative_to(ROOT)),"record":filename,"sources":used,"raw_data_included":False})
    write(notes/"项目索引.json",json.dumps(index,ensure_ascii=False,indent=2))
    from tools.collect_experience import collect
    write(notes/"历史运行结论摘要.json",json.dumps({"schema":"rfdb.experience.v1","runs":collect(ROOT/"runs")},ensure_ascii=False,indent=2))
    inherited=ROOT.parent/"项目经验库"
    if inherited.is_dir() and inherited.resolve()!=notes.resolve():
        for source in walk(inherited):
            if source.suffix.lower() in {".md",".json"} and source.stat().st_size<2_000_000:
                dest=notes/"继承经验"/source.relative_to(inherited)
                dest.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(source,dest)


def examples(target):
    folder=target/"简单建模"
    write(folder/"README.md","""# 无数据的简单建模项目

这里只保存参数与命令，不保存图像、原生工程或仿真结果。先在“程序”文件夹安装依赖，然后运行本目录的 `run_example.py`。默认只做离线几何/DFM 预览，不求解；输出目录由你指定，建议放在本机工作目录。

```powershell
python 简单建模/run_example.py --list
python 简单建模/run_example.py antenna_element --output-dir C:/RFDB_work/my_element_preview
python 简单建模/run_example.py array_4x4 --output-dir C:/RFDB_work/my_array_preview
```

如要真正构建或求解，进入“程序”使用统一 CLI 的 `--mode build/solve/optimize`。各 family 支持范围见程序/docs/DUAL_LOOP_RUNTIME.md。模板默认频率与层叠是既有工程范围，不能任意改频率后继承通过结论。
""")
    for family in ["antenna_element","subarray_2x2","array_4x4","via_transition","coupler","feed_1to4","feed_1to16"]:
        write(folder/f"{family}.json",json.dumps({"family":family,"mode":"preview","parameters":{}},indent=2))
    shutil.copy2(ROOT/"benchmarks/pggs/microstrip.json",folder/"microstrip_recipe.json")
    write(folder/"microstrip.json",json.dumps({"family":"microstrip","recipe":"microstrip_recipe.json"},indent=2))
    write(folder/"wilkinson.json",json.dumps({"family":"wilkinson","parameters":{"arm_end_x_mm":22.0}},indent=2))
    write(folder/"run_example.py",'''import argparse,json,subprocess,sys
from pathlib import Path
base=Path(__file__).resolve().parent
program=base.parent/"程序"
p=argparse.ArgumentParser()
p.add_argument("name",nargs="?")
p.add_argument("--list",action="store_true")
p.add_argument("--output-dir",type=Path)
a=p.parse_args()
choices={f.stem:f for f in base.glob("*.json") if f.name!="microstrip_recipe.json"}
if a.list:
    print("\\n".join(sorted(choices)));raise SystemExit(0)
if a.name not in choices or not a.output_dir:p.error("choose a listed example and --output-dir")
spec=json.loads(choices[a.name].read_text(encoding="utf-8"))
if spec["family"]=="microstrip":
    raise SystemExit(subprocess.call([sys.executable,str(program/"tools/pggs_preview.py"),str(base/spec["recipe"]),"--output",str(a.output_dir.resolve()/"geometry_recipe.json")],cwd=program))
if spec["family"]=="wilkinson":
    sys.path.insert(0,str(program))
    from tools.agent.design import merge_known,derive_layout
    output=a.output_dir.resolve()
    output.mkdir(parents=True,exist_ok=False)
    (output/"geometry_recipe.json").write_text(json.dumps({"maturity":"PREVIEW","simulation_allowed":False,"geometry":derive_layout(merge_known(spec["parameters"]))},indent=2),encoding="utf-8")
    print("PREVIEW: geometry only; no solver data")
    raise SystemExit(0)
raise SystemExit(subprocess.call([sys.executable,"-m","tools.agent.run_design","--family",spec["family"],"--mode","preview","--output-dir",str(a.output_dir.resolve())],cwd=program))
''')


def launchers(program):
    write(program/"start_studio.ps1",'''param([ValidateSet('Browser','CLI')][string]$Mode='Browser',[int]$Port=8765)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$pythonPath=Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) { throw 'Create .venv and install dependencies first; see ../开始使用.md' }
$env:PYTHONIOENCODING='utf-8'
if ($Mode -eq 'CLI') { & $pythonPath -m tools.studio chat --port $Port } else { & $pythonPath -m tools.studio open --port $Port }
exit $LASTEXITCODE
''')
    for name,mode in [("launch_RFStudio.cmd","Browser"),("launch_RFStudio_CLI.cmd","CLI")]:
        write(program/name,f'@echo off\npowershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0start_studio.ps1" -Mode {mode}\npause\n')


def manifest_for(output):
    manifest=[]
    for path in sorted(output.rglob("*")):
        if path.is_file() and path!=output/"文件清单.json":
            manifest.append({"path":path.relative_to(output).as_posix(),"bytes":path.stat().st_size,"sha256":hashlib.sha256(path.read_bytes()).hexdigest()})
    write(output/"文件清单.json",json.dumps({"schema":"rfdb.lite.v1","raw_simulation_data_included":False,"files":manifest},ensure_ascii=False,indent=2))
    return manifest


def export(output):
    output=Path(output).resolve()
    output.mkdir(parents=True,exist_ok=False)
    program=output/"程序"
    for name in ["src","tools","benchmarks","docs","hub/standards","hub/knowledge_base","validation"]:
        copy_text(ROOT/name,program)
    for name in ["pyproject.toml","README.md",".gitignore"]:
        path=program/name;path.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,path)
    for relative in ["closure_20261027/antenna/a1_element.py","closure_20261027/antenna/a2_subarray.py","closure_20261027/antenna/a4_array.py","closure_20261027/antenna/t1_transition.py"]:
        path=program/relative;path.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/relative,path)
    for path in (ROOT/"closure_20261027/srf16").glob("*.py"):
        dest=program/path.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dest)
    for name in ["srf16_task_card.json","srf16_task_card_v2.json"]:
        shutil.copy2(ROOT/"closure_20261027/srf16"/name,program/"closure_20261027/srf16"/name)
    for name in ["test_metrics.py","test_pggs.py","test_dual_loop_runtime.py","test_system_graph.py","test_cooptimization.py","test_system_planner.py"]:
        path=program/"tests"/name;path.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/"tests"/name,path)
    experiences(output)
    examples(output)
    launchers(program)
    write(output/"开始使用.md","""# RFDesignBench 轻量迁移包

三个目录：“程序”是可运行代码；“项目经验库”是历史经验和小型结论；“简单建模”是无数据参数示例。未附带任何仿真原始数据、求解结果树、原生 CAD 工程、图片、PDF、Office 文件、软件安装包或模型密钥。运行时会在新电脑产生新文件，安装依赖和求解软件所占空间另计。

## 新电脑安装

建议 Python 3.11–3.13，先安装本机 ADS/HFSS（仅离线预览不需要它们）。在 PowerShell 中：

```powershell
cd 程序
python -m venv .venv
.venv/Scripts/python.exe -m pip install -e ".[dev,engineering]"
# 需要 HFSS 时再安装：
.venv/Scripts/python.exe -m pip install -e ".[hfss]"
$env:RFDESIGNBENCH_WORK_ROOT='C:/RFDB_work'
$env:RFDESIGNBENCH_ADS_PYTHON='C:/Program Files/Keysight/ADS2026/tools/python/python.exe'
$env:ANSYSEM_ROOT261='C:/Program Files/ANSYS Inc/v261/AnsysEM'
$env:A1_AEDT_VERSION='2026.1'
.venv/Scripts/python.exe -m tools.agent.run_design --list
.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider
```

以上软件路径按新电脑实际位置修改，目录必须有写权限；原生求解工作根目录使用 ASCII 路径。ADS 使用其自带 Python，不能用普通 Python 代替。PowerShell 环境变量只作用于本会话。

先跑无需求解器的例子，再运行真实构建/求解：

```powershell
.venv/Scripts/python.exe -m tools.agent.run_design --family antenna_element --mode preview --output-dir C:/RFDB_work/element_preview_001
.venv/Scripts/python.exe -m tools.agent.run_design --family subarray_2x2 --mode preview --output-dir C:/RFDB_work/subarray_preview_001
```

每次使用新的输出目录。程序/docs/DUAL_LOOP_RUNTIME.md 说明每类器件的实际能力；移相器目前是多状态数据评价，整机目前是模块依赖调度，不冒充完整自主修复或联合 EM 验收。程序中的历史研究文档可能引用未携带的大文件，属于原机证据索引，不能当成包内文件。

## 汇总多机经验

每台电脑运行后，在“程序”中执行 `python tools/collect_experience.py runs --output ../项目经验库/新增经验/电脑名_日期.json`。使用不同文件名，将这些 JSON 汇总回一个“项目经验库”即可。详细建模与物理诊断经验使用其中的 Markdown 模板追加，保持证据成熟度和适用条件。

`文件清单.json` 提供每个交付文件的字节数和 SHA256。不携带历史数据意味着此包不能在离线状态下复核历史仿真数值；它用于重新生成模型、运行新项目并累积经验。
""")
    return manifest_for(output)


def archive(output):
    path=Path(str(output)+".zip")
    with zipfile.ZipFile(path,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for file in sorted(output.rglob("*")):
            if file.is_file():z.write(file,Path(output.name)/file.relative_to(output))
    return path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir",type=Path,required=True)
    args=p.parse_args()
    manifest=export(args.output_dir)
    zipped=archive(args.output_dir.resolve())
    print(json.dumps({"folder":str(args.output_dir.resolve()),"zip":str(zipped),"files":len(manifest)+1,"uncompressed_bytes":sum(r["bytes"] for r in manifest),"zip_bytes":zipped.stat().st_size},ensure_ascii=False,indent=2))


if __name__=="__main__":
    # Support both module and direct script invocation.
    import sys
    sys.path.insert(0,str(ROOT))
    main()
