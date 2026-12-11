"""User-facing RF agent commands. Run from the project root or via RF-Agent.cmd."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def print_json(value):
    print(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))


def run_job(kind, payload, timeout, background):
    from . import jobs
    job = jobs.submit_job(kind, payload, timeout)
    if background:
        print_json(job)
        return 0
    print(f"作业 {job['id']} 已提交，可在其他终端用 RF-Agent.cmd jobs status {job['id']} 查看。", file=sys.stderr)
    state = None
    while job["state"] in ("queued","running"):
        if state != job["state"]:
            state = job["state"]
            print(f"{job['id']} {state}",file=sys.stderr)
        time.sleep(1)
        job = jobs.get_job(job["id"])
    if job["state"] != "completed":
        print_json(job)
        return 1
    if kind in jobs.NATIVE_DEVICE_JOBS:
        from .capabilities import invoke
        verified = invoke("rf_job_status", {"job_id": job["id"]})
        report = invoke("rf_get_run", {"device": kind, "run_id": verified["run_id"]})
        print_json({**verified, "metrics": report["metrics"]})
        return 0 if verified["delivery_passed"] else 2
    if kind == "standalone":
        from .capabilities import invoke
        verified = invoke("rf_job_status", {"job_id": job["id"]})
        report = invoke("rf_get_run", {"run_id": verified["run_id"]})
        print_json({**verified, "solver": report["solver"], "band_ghz": report["band_ghz"],
                    "metrics": report["metrics"], "pvs": report["pvs"]})
        return 0 if verified.get("delivery_passed", report["passed"]) else 2
    result = json.loads(Path(job["result_path"]).read_text("utf-8"))
    print_json(dict(job_id=job["id"],result_path=job["result_path"],result=result))
    return 0


def design_conversation(first_message=None):
    import hashlib
    from uuid import uuid4
    from . import jobs
    from .open_dialogue import process_turn

    print("对话设计  ·  直接描述器件和工作频率，输入 /exit 退出，/new 开始新设计。")
    state = None
    session = uuid4().hex[:12]
    message = first_message
    while True:
        try:
            if message is None:
                message = input("你 > ")
        except (EOFError, KeyboardInterrupt):
            return 0
        text = message.strip()
        message = None
        if text.lower() in ("/exit", "/quit", "退出"):
            return 0
        if text.lower() == "/new":
            state, session = None, uuid4().hex[:12]
            print("已开始新设计。")
            continue
        if not text:
            continue
        try:
            turn = process_turn(text, state)
            state = turn["state"]
            if turn.get("reset"):
                session = uuid4().hex[:12]
            print("RF-Agent >", turn["reply"])
            geometry = turn.get("geometry_ir")
            if geometry and turn["stage"] == "candidate":
                print_json(geometry["parameters"])
            action = turn.get("action")
            if turn["stage"] == "submit" and action:
                encoded = json.dumps(action, sort_keys=True, allow_nan=False).encode()
                key = session + "_" + hashlib.sha256(encoded).hexdigest()[:24]
                job = jobs.submit_job(action["kind"], action["payload"], timeout_s=3600, request_id=key)
                print(f"作业 {job['id']}  ·  {job['state']}。查询命令：RF-Agent.cmd jobs status {job['id']}")
        except (ValueError, RuntimeError, OSError) as exc:
            print(str(exc), file=sys.stderr)


def console():
    print("RF-Agent  ·  射频器件设计")
    print("1  评价已登记的 HFSS 电桥\n2  交给四个角色完成设计和物理修正\n3  查看验收记录\n"
          "4  设计并验证分支线电桥\n5  设计并验证 Wilkinson 功分器\n6  查看器件与尺寸计算能力\n7  设计并验证 180° 环形电桥\n8  对话设计\n0  退出")
    while True:
        try:
            cmd = input("输入设计需求，或选择 0–8 > ").strip()
            if cmd in ("0","q","exit"):
                return 0
            if cmd == "1":
                main(["ask",input("评价问题（回车使用默认问题） > ") or "评价电桥的全带约束。"])
            elif cmd == "2":
                task = input("设计目标 > ").strip()
                if task:
                    main(["design","--task",task])
            elif cmd == "3":
                main(["status"])
            elif cmd == "4":
                main(["standalone"])
            elif cmd == "5":
                main(["standalone", "--device", "wilkinson"])
            elif cmd == "6":
                main(["devices"])
            elif cmd == "7":
                main(["standalone", "--device", "rat_race"])
            elif cmd == "8":
                design_conversation()
            elif cmd:
                design_conversation(cmd)
        except (EOFError, KeyboardInterrupt):
            return 0
        except (ValueError, RuntimeError, OSError) as exc:
            print(str(exc), file=sys.stderr)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["jobs"]:
        from . import jobs
        return jobs.main(argv[1:])
    if argv[:1] == ["tools"]:
        from .capabilities import main as tools_main
        return tools_main(argv[1:])
    if argv == ["mcp"]:
        from .mcp_server import main as mcp_main
        return mcp_main()
    if argv[:1] == ["ui"]:
        from .integrations.dsh import launch
        return launch.main(argv[1:])
    parser = argparse.ArgumentParser(prog="RF-Agent", description="RF 建模与物理反馈智能体")
    commands = parser.add_subparsers(dest="command")
    chat = commands.add_parser("chat", help="用自然语言多轮生成 HFSS 几何、修改尺寸并按指令提交求解")
    chat.add_argument("message", nargs="?", help="作为对话首轮的设计要求")
    commands.add_parser("tools", help="查看或调用 DSH、MCP 与 Skill 共用的 RF 工具")
    commands.add_parser("mcp", help="在标准输入输出运行 RF MCP 服务")
    commands.add_parser("devices", help="列出器件、端口定义和可用操作")
    size = commands.add_parser("size", help="计算电桥候选尺寸，查看连续线宽、栅格尺寸与 AEDT 变量")
    from .device_families import FAMILIES
    size.add_argument("--device", choices=list(FAMILIES), default="branchline")
    size.add_argument("--task", help="原样传入简短中文尺寸要求，由工具核对拓扑与数值")
    size.add_argument("--f0-ghz", type=float)
    size.add_argument("--reference-ohm", type=float, default=50)
    size.add_argument("--height-mm", type=float, default=.762)
    size.add_argument("--er", type=float, default=3.66)
    size.add_argument("--load-ohm", type=float, help="二端口阻抗变换器的实数负载阻抗")
    size.add_argument("--reference", help="指定标定工程；省略时使用 RO4350B 电桥的固定开发标定集")
    size.add_argument("--calibration-runs", nargs="+", help="参与标定的工程 ID，须包含参考工程")
    size.add_argument("--json", action="store_true", help="输出完整的尺寸工作表、IR 和证据")
    standalone = commands.add_parser("standalone", help="用项目自有决策循环完成电桥建模与修正")
    standalone.add_argument("--device", choices=[k for k,v in FAMILIES.items() if v["native_band_ghz"]], default="branchline")
    source = standalone.add_mutually_exclusive_group()
    source.add_argument("--ir", type=Path, help="指定新建模型的 Geometry IR")
    source.add_argument("--baseline", help="从既有 HFSS 归档开始")
    source.add_argument("--synthesize-from", dest="synthesis_run_id", help="指定综合参考工程；省略时使用固定开发标定集")
    standalone.add_argument("--calibration-runs", dest="calibration_run_ids", nargs="+",
                            help="显式指定尺寸校准用的 HFSS 工程 ID，须包括综合参考工程")
    standalone.add_argument("--max-repairs", type=int, default=5)
    standalone.add_argument("--timeout", type=int, default=3600)
    standalone.add_argument("--background", action="store_true")
    commands.add_parser("ui", help="启动 DSH 界面与 RF 工具")
    evaluate = commands.add_parser("evaluate", help="从已登记 HFSS 工程及 S4P 复算反馈")
    evaluate.add_argument("--simulation-id", default="COUPLER_3P5_BRANCHLINE__result__run001")
    evaluate.add_argument("--design-id", default="COUPLER_3P5_BRANCHLINE")
    ask = commands.add_parser("ask", help="通过本地模型和 DSH 的只读工具评价电桥")
    ask.add_argument("question", nargs="?", default="请评价这个电桥并列出违反的指标。")
    ask.add_argument("--simulation-id", default="COUPLER_3P5_BRANCHLINE__result__run001")
    ask.add_argument("--design-id", default="COUPLER_3P5_BRANCHLINE")
    for name, desc in [("build","从几何 IR 创建全新可编辑工程并求解"),("repair","依据真实全带指标诊断并修正"),
                       ("design","通过 DSH 多角色完成设计任务"),("bench","执行六方法配对消融")]:
        command = commands.add_parser(name,help=desc)
        command.add_argument("--background",action="store_true",help="提交后立即返回 Job ID")
        command.add_argument("--timeout",type=int,default=3600,help="启动后的最长作业秒数")
        if name == "build":
            command.add_argument("--ir",type=Path,help="Geometry IR JSON，省略时使用受控基准")
        if name in ("repair","design","bench"):
            default = {"repair":"baseline_002","design":None,"bench":"pvda_gate6_fault"}[name]
            command.add_argument("--baseline",default=default,help="runs/rf_agent 中的基准 run ID")
        if name == "repair":
            command.add_argument("--device", choices=[k for k,v in FAMILIES.items() if v["native_band_ghz"]], default="branchline")
        if name in ("repair","design"):
            command.add_argument("--max-repairs",type=int,default=1)
        if name == "design":
            command.add_argument("--task", help="RF 设计要求")
            command.add_argument("--device", choices=list(FAMILIES), help="显式指定器件类型")
            command.add_argument("--knowledge",action="store_true",help="允许规划和诊断从 hub/rag 引用已发布卡片")
        if name == "repair":
            command.add_argument("--controlled-fault",action="store_true",help="另求解一次受控故障作为实验起点")
        if name == "bench":
            command.add_argument("--experiment-id")
            method=command.add_mutually_exclusive_group()
            method.add_argument("--paired-pso",action="store_true",help="执行预注册的 Full PVDA 与粒子群等预算配对")
            method.add_argument("--cma-es",action="store_true",help="以同一起点、搜索空间和预算运行 CMA-ES")
    commands.add_parser("jobs",help="提交、查询、重试或处理后台仿真作业")
    validate = commands.add_parser("validate",help="在启动 HFSS 前检查可编辑输入的拓扑、尺寸、栅格和间距")
    validate.add_argument("--ir",type=Path,help="待验证的 Geometry IR，省略时使用基准模板")
    validate.add_argument("--device", choices=[k for k,v in FAMILIES.items() if v["native_band_ghz"]])
    verify = commands.add_parser("verify",help="复核已登记求解的四个对象、原生证据与 S4P，并重算反馈")
    verify.add_argument("run_id",help="已登记 HFSS run ID")
    verify.add_argument("--device", choices=[k for k,v in FAMILIES.items() if v["native_band_ghz"]], default="branchline")
    search=commands.add_parser("knowledge",help="从项目离线索引读取规则、方法、经验和校准来源")
    search.add_argument("query")
    search.add_argument("--layer",choices=["L1","L2","L3","L4"])
    search.add_argument("--kind",help="证据类型")
    search.add_argument("--topic",choices=["ads"],help="只查指定专题")
    search.add_argument("--status",default="published",help="默认 published，候选需显式选择 candidate")
    search.add_argument("--limit",type=int,default=3)
    commands.add_parser("status", help="查看各阶段的验收证据")
    args = parser.parse_args(argv)
    if args.command == "chat":
        return design_conversation(args.message)
    if args.command == "devices":
        from .device_families import catalog
        print_json(catalog())
        return 0
    if args.command == "size":
        from .capabilities import invoke
        if args.task is not None:
            typed_flags = ("--device","--f0-ghz","--reference-ohm","--height-mm","--er","--load-ohm","--reference","--calibration-runs")
            if any(arg.split("=",1)[0] in typed_flags for arg in argv):
                raise ValueError("请使用原文任务或显式器件与参数，两种输入方式可分别使用")
            print_json(invoke("rf_size_device", {"task":args.task}))
            return 0
        custom_stack = (args.f0_ghz not in (None, 3.5)
                        or (args.reference_ohm, args.height_mm, args.er) != (50, .762, 3.66))
        if args.device != "branchline" or custom_stack or args.load_ohm is not None:
            if args.reference or args.calibration_runs:
                raise ValueError("Archived branchline calibration requires its matching topology and stack")
            parameters = {k:getattr(args,k) for k in ("device","f0_ghz","reference_ohm","height_mm","er","load_ohm")
                          if getattr(args,k) is not None}
            print_json(invoke("rf_size_device", parameters))
            return 0
        arguments = {"run_id": args.reference} if args.reference else {}
        if args.calibration_runs:
            arguments["calibration_run_ids"] = args.calibration_runs
        result = invoke("rf_synthesize_geometry", arguments)
        if args.json:
            print_json(result)
            return 0
        sheet = result["dimensioning"]
        print(f"候选尺寸 · {sheet['f0_ghz']} GHz 分支线电桥 · {sheet['notice']}")
        for name, arm in sheet["classical_equal_split_seed"]["arms"].items():
            label = {"series": "串联臂", "shunt": "并联臂"}[name]
            print(f"{label}初算  连续线宽 {arm['continuous_width_mm']:.3f} mm，栅格线宽 {arm['width_mm']:.1f} mm，"
                  f"四分之一导波波长 {arm['quarter_wave_centerline_mm']:.3f} mm")
        print("交给 HFSS 的候选尺寸（mm）")
        for entry in sheet["aedt_parameters"].values():
            print(f"  {entry['variable']:<20} {entry['value_mm']:>5.1f}")
        for name in ("model", "touchstone"):
            print(result["reference_artifacts"][name]["path"])
        return 0
    if args.command=="knowledge":
        from .knowledge import query_cards
        print_json(query_cards(args.query,layer=args.layer,status=args.status,kind=args.kind,limit=args.limit,topic=args.topic))
        return 0
    if args.command=="validate":
        from .capabilities import invoke
        fields = {"geometry":json.loads(args.ir.read_text("utf-8"))} if args.ir else {}
        if args.device:
            fields["device"] = args.device
        print_json(invoke("rf_validate_geometry", fields))
        return 0
    if args.command=="verify":
        from . import builder, records
        if not builder.SAFE_NAME.fullmatch(args.run_id):
            raise ValueError("Invalid run ID")
        if args.device != "branchline":
            from .capabilities import invoke
            print_json(invoke("rf_get_run", {"device":args.device,"run_id":args.run_id}))
            return 0
        record=records.read(builder.ARCHIVE/args.run_id/"records/DesignSpec.json")
        out=records.read_feedback("rf:"+args.run_id,record["design_id"])
        print_json(dict(status="VERIFIED",report=out))
        return 0
    if args.command in {"design","build","repair","bench","standalone"}:
        payload = {}
        if args.command == "build" and args.ir:
            from .capabilities import invoke
            ir = invoke("rf_validate_geometry", {"geometry":json.loads(args.ir.read_text("utf-8"))})["geometry_ir"]
            if ir["topology"] != "single_section_microstrip_branchline":
                from .device_families import LAYOUTS
                kind = next(k for k,v in LAYOUTS.items() if v[0] == ir["topology"])
                return run_job(kind, {"ir": ir, "max_repairs": 0}, args.timeout, args.background)
        if args.command == "repair" and args.device != "branchline":
            if args.controlled_fault:
                raise ValueError("For this device submit an explicit fault geometry for a fresh HFSS solve")
            from .device_families import inspect_device
            inspect_device(args.device, args.baseline)
            return run_job(args.device, {"max_repairs": args.max_repairs, "baseline_run_id":args.baseline}, args.timeout, args.background)
        if args.command == "design":
            from .conversation import divider_output_count
            aliases = {"wilkinson": ("wilkinson","威尔金森","等分二功分","二路等分功分器"),
                       "rat_race": ("rat-race","rat race","环形电桥","鼠笼电桥"),
                       "quarter_wave_transformer": ("四分之一波阻抗变换器","quarter-wave transformer"),
                       "branchline": ("分支线电桥","分支线耦合器","branchline","branch-line")}
            matches = {key for key, terms in aliases.items() if any(t in (args.task or "").lower() for t in terms)}
            if divider_output_count(args.task or "") == 4:
                matches.discard("wilkinson")
                matches.add("wilkinson_1to4")
            if args.device:
                matches.add(args.device)
            if len(matches) > 1:
                raise ValueError("The task names different device families. Choose one device per design job")
            if not matches and args.task and any(t in args.task for t in ("功分器","滤波器","耦合器","电桥","变换器","天线")):
                raise ValueError("请选择具体器件拓扑。用 RF-Agent.cmd devices 查看当前支持范围")
            device = next(iter(matches), "branchline")
            if not FAMILIES[device]["native_band_ghz"]:
                raise ValueError(f"该器件当前可用尺寸计算：RF-Agent.cmd size --device {device}")
            from .device_families import check_native_task
            check_native_task(device, args.task, max_repairs=args.max_repairs)
            if device != "branchline":
                if args.baseline or args.knowledge:
                    raise ValueError("This native device uses its own reference and task")
                return run_job(device, {"max_repairs": args.max_repairs}, args.timeout, args.background)
            if args.task is None:
                args.task = "设计并验证 3.5 GHz 四端口分支线电桥，优先改善匹配和隔离。"
        if args.command == "standalone" and args.device != "branchline":
            if args.synthesis_run_id or args.calibration_run_ids:
                raise ValueError("This device uses its own geometry and sizing specification")
            payload["max_repairs"] = args.max_repairs
            if args.ir:
                payload["ir"] = json.loads(args.ir.read_text("utf-8"))
            if args.baseline:
                payload["baseline_run_id"] = args.baseline
            return run_job(args.device, payload, args.timeout, args.background)
        if getattr(args,"ir",None):
            payload["ir"] = json.loads(args.ir.read_text("utf-8"))
        if getattr(args,"baseline",None):
            payload["baseline_run_id"] = args.baseline
        for key in ("task","max_repairs","controlled_fault","experiment_id","paired_pso","cma_es","knowledge","synthesis_run_id","calibration_run_ids"):
            if getattr(args,key,None) is not None:
                payload[key]=getattr(args,key)
        return run_job(args.command,payload,args.timeout,args.background)
    if args.command == "ask":
        from .session import ask
        result = ask(args.question, args.simulation_id, args.design_id)
        print_json(result)
        return 0 if result["status"] == "OK" else 1
    if args.command == "evaluate":
        from phase1.rf_tool.evaluate_sparameters import evaluate_sparameters
        result = evaluate_sparameters(args.simulation_id, args.design_id)
        print_json(result)
        return 0 if result["status"] == "OK" else 1
    if args.command == "status":
        record = json.loads((ROOT / "phase1/logs/sequential_acceptance.json").read_text("utf-8"))
        print_json(record["steps"])
        return 0
    if not argv and sys.stdin.isatty():
        return console()
    parser.print_help()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError,ValueError,RuntimeError) as exc:
        print_json(dict(status="ERROR",error_code=type(exc).__name__,message=str(exc)))
        sys.exit(1)
