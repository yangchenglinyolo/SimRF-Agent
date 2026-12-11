"""Ground RF dialogue in user requirements and verified HFSS evidence."""

import logging
import math
from pathlib import Path
import re

from . import conversation
_QUESTION = re.compile(r"为什么|怎么选|怎么看|如何|能否解释|解释一下|有什么区别|what |why |how ", re.I)
_PLANNING = re.compile(
    r"滤波器|功分器|分配器|耦合器|电桥|混合器|移相器|匹配|传输线|微带|支节|波导|过孔|巴伦|双工器|"
    r"天线|阵列|子阵|馈网|馈电网络|filter|splitter|divider|coupler|hybrid|matching|microstrip|diplexer|"
    r"stub|balun|transition|antenna|phased array|subarray|feed network", re.I
)
_ARRAY = re.compile(r"相控阵|天线阵列|阵列天线|子阵|phased\s+array|subarray", re.I)
_DIVIDER = re.compile(r"功分器|splitter|divider|分配器", re.I)
_FREQUENCY = re.compile(rf"({conversation.NUMBER})\s*({conversation.FREQ})")
_CENTER = re.compile(rf"(?:中心(?:频率)?|工作频率|f0|center frequency)[^，。\d\n]{{0,8}}{_FREQUENCY.pattern}", re.I)
_BAND = re.compile(rf"({conversation.NUMBER})\s*({conversation.FREQ})?\s*[-~–—至到]\s*{_FREQUENCY.pattern}")
_BAND_HINT = re.compile(r"带宽|通带|阻带|扫描|扫频|抑制|bandwidth|stopband|passband|sweep", re.I)
_ANTENNA = re.compile(r"天线|antenna", re.I)
_CONTINUE = re.compile(r"(?:请)?\s*(?:继续(?:吧|做|设计|下一步)?|接着来|下一步|然后呢|continue|go on)[.!?。！？，,\s]*", re.I)
_MATERIAL = re.compile(r"(?:ro(?:gers)?[- ]?|rt[/ ]?duroid\s*)\d{3,4}[a-z]*|fr[- ]?4|\b(?:ptfe|teflon)\b", re.I)
_HEIGHT = re.compile(rf"(?:板厚|基板厚度|介质厚度|{_MATERIAL.pattern}){conversation.SET}({conversation.NUMBER})\s*({conversation.LENGTH})")
_REMOVE_MATERIAL = re.compile(rf"(?:不要|不用|不选|不使用|不采用|去掉|取消)\s*({_MATERIAL.pattern})")
_SELECT_MATERIAL = re.compile(rf"(?:使用|采用|选用|用|改用|确定为|换成|改为)\s*({_MATERIAL.pattern})")
_COMPARE_MATERIAL = re.compile(r"对比|比较|备选|候选|还在选")
_RESEARCH = re.compile(r"论文|文献|参考资料|奇偶模|成熟结构|调研|paper|literature|even.odd", re.I)
_FEEDBACK = re.compile(r"怎么|为什么|评估|对比|复核|诊断|失配|失败|电流|场分布|实测|VNA|\breview\b", re.I)
_TRACE = re.compile(r"(?<![a-z0-9_])S([1-9])([1-9])(?![a-z0-9_])", re.I)
_ENGINEERING = re.compile(r"用\s*ADS|场分布|电流分布|打板|实测|VNA|换一种|几节|太多节|加工文件", re.I)
_CHANGE = re.compile(r"改成|改为|调整为|变成|换成|换为|切换|锁定|冻结|只改|增加|添加|加入|去掉|移除|至少|不超过")


def _facts(turns):
    normalized = [conversation._normalized(turn) for turn in turns]
    facts = {"frequency_ghz": None, "frequency_band_ghz": None, "frequency_bands_ghz": [],
             "port_count": None, "stackup": ""}
    material, height_mm = "", None
    for source, turn in zip(turns, normalized):
        if _discussion(source):
            continue
        bands = {(conversation._freq(match[1], match[2] or match[4]), conversation._freq(match[3], match[4]))
                 for match in _BAND.finditer(turn)}
        bands = {band for band in bands if 0 < band[0] < band[1] and all(map(math.isfinite, band))}
        frequency_text = _BAND.sub(" ", turn)
        centers = list(_CENTER.finditer(frequency_text))
        if bands:
            facts["frequency_bands_ghz"] = [list(band) for band in sorted(bands)]
            facts["frequency_band_ghz"] = facts["frequency_bands_ghz"][0] if len(bands) == 1 else None
            facts["frequency_ghz"] = None
        if not centers and not bands and not _BAND_HINT.search(frequency_text):
            centers = list(_FREQUENCY.finditer(frequency_text))
        values = {conversation._freq(*match.groups()) for match in centers}
        if len(values) == 1:
            value = next(iter(values))
            if math.isfinite(value) and value > 0:
                facts["frequency_ghz"] = value
        ports = {conversation._number(match[1]) for match in re.finditer(conversation._PORT_COUNT, turn)}
        if len(ports) == 1:
            facts["port_count"] = next(iter(ports)) or None
        for removed in _REMOVE_MATERIAL.findall(turn):
            if removed.upper() == material:
                material, height_mm = "", None
        selection = _REMOVE_MATERIAL.sub(" ", turn)
        chosen = _SELECT_MATERIAL.search(selection)
        mentioned = {match[0].upper() for match in _MATERIAL.finditer(selection)}
        if not _COMPARE_MATERIAL.search(selection):
            chosen_material = chosen[1].upper() if chosen else next(iter(mentioned)) if len(mentioned) == 1 else ""
            if chosen_material and chosen_material != material:
                material, height_mm = chosen_material, None
        height = _HEIGHT.search(selection) if len(mentioned) < 2 and not _COMPARE_MATERIAL.search(selection) else None
        if height:
            mm = conversation._length(height[1], height[2])
            if math.isfinite(mm) and mm > 0:
                height_mm = mm
    facts["stackup"] = "，".join(filter(None, (material, f"板厚 {height_mm:g} mm" if height_mm is not None else "")))
    return "\n".join(normalized), facts


def _array_plan(turns):
    from src.emdesignarena.contracts import ContractError
    from src.emdesignarena.contracts.architecture_proposal import REQUIREMENTS_SCHEMA
    from src.emdesignarena.planning import parse_requirements, plan_system

    requirements = {"schema": REQUIREMENTS_SCHEMA, "system_id": "array_request"}
    conflicts = set()
    for turn in turns:
        if _discussion(turn):
            continue
        try:
            parsed = parse_requirements(turn)
        except (ContractError, OverflowError) as exc:
            logging.info("Array input requires review: %s", exc)
            conflicts.add("array_input")
            continue
        for field in parsed["conflicting_fields"]:
            requirements.pop(field.removesuffix("_requires_review"), None)
            conflicts.add(field)
        for field in parsed["extracted_fields"]:
            requirements[field] = parsed["requirements"][field]
            conflicts.discard(field)
            conflicts.discard(field + "_requires_review")
    plan = plan_system(requirements)
    candidates = [{key: candidate[key] for key in ("architecture_id", "status", "structural_status",
                   "execution_status", "reasons", "physics_verified")} |
                  {"task_count": len(candidate["tasks"])} for candidate in plan["candidates"]]
    return {"status": plan["status"], "solver_started": plan["solver_started"],
            "physics_verified": plan["physics_verified"], "requirements": plan["requirements"],
            "unresolved_requirements": plan["unresolved_requirements"],
            "conflicting_fields": sorted(conflicts), "architectures": candidates}


def _initial_plan(turns, reply, text, facts):
    if _ARRAY.search(text):
        title, topology, ports = "阵列系统设计", "功分馈网、移相通道、过渡和阵元按端口组合", None
        questions = ["阵列规模、工作频带和扫描角分别是多少？"]
        steps = ["冻结阵列频带、扫描角和叠层", "分别建模并验收功分、移相、过渡和阵元",
                 "对齐接口和参考面，检查子阵互耦", "做整阵联合求解及独立验收"]
    elif _ANTENNA.search(text):
        title, topology, ports = "天线设计草案", "待比较辐射体与馈电方式", None
        questions = ["各工作频带的上下限和结构高度上限是多少？"]
        steps = ["记录各频带、板框、高度和隔离目标", "比较共用辐射体与独立辐射体的结构",
                 "确认馈点、参考地和板材后再综合尺寸", "比较单辐射体与组合模型的匹配和隔离"]
    elif re.search(r"滤波器|filter", text):
        title, topology, ports = "滤波器设计", "按频带、带宽和抑制度选择谐振器与耦合结构", None
        questions = ["希望的通带范围和阻带抑制是多少？"]
        steps = ["确定滤波器阶数和叠层", "计算谐振器尺寸与耦合间距", "校验实体间距、端口参考面和扫频"]
    elif _DIVIDER.search(text):
        outputs = next((n for turn in reversed(turns) if (n := conversation.divider_output_count(turn)) is not None), None)
        title = f"一分{outputs}馈电网络" if outputs else "功分网络设计"
        topology, ports = "根据分路数、比例与相位关系选择馈电拓扑", outputs + 1 if outputs else None
        questions = (["各路需要等分同相，还是有指定功率比和相位？"] if outputs else
                     ["希望分成几路，各路等分同相还是有指定的比例和相位？"])
        steps = ["确认各路功率、相位和板材叠层", "综合功分单元、隔离网络与路径等长",
                 "核对实体接触、端口编号和参考面", "对同次 HFSS 导出重算各路指标与全输出对隔离"]
    else:
        title, topology, ports = "射频设计草案", "", None
        questions = ["请描述器件的用途、目标频率或工作频带。"]
        steps = ["明确器件工作方式和端口", "确定叠层、真实铜厚与规范化参数",
                 "检查实体连接、端口与边界", "建立 HFSS 模型并检查求解证据"]
    return {
        "reply": f"我先记录这项设计。{questions[0]}" if _PLANNING.search(text) else reply,
        "draft": {"title": title, "topology": topology, "steps": steps, "questions": questions,
                  **facts, "port_count": facts["port_count"] if facts["port_count"] is not None else ports},
    }


def _continue_plan(answer, turns, text):
    position = next((index for index, turn in enumerate(reversed(turns)) if not _CONTINUE.fullmatch(turn)), len(turns))
    steps = answer["draft"]["steps"]
    if _ANTENNA.search(text) and position <= 3:
        draft = answer["draft"]
        scope = ("工作频带已记录。先确定每个频带对应的辐射任务，并填写板框、高度和去耦目标。"
                 if draft["frequency_ghz"] is not None or draft["frequency_bands_ghz"] else
                 "先把每个频带分别列成低端、高端和用途，再确定板框和高度。现有描述里没有明确频带，先保留空项。")
        replies = [scope,
                   "现在可比较共用辐射体与独立辐射体。先看各频带的馈电关系、参考地和空间，再列出两种结构各自要验证的耦合路径。",
                   "把验证拆成单辐射体基线、保留两个辐射体的组合模型、最后加入去耦结构。对照时固定馈点参考面和叠层，每次只改变一个结构。"]
        return replies[position - 1]
    if position < len(steps):
        return f"下一项可以先做这项准备：{steps[position - 1]}。"
    needed = "".join(answer["draft"]["questions"][:1])
    return "草案的准备步骤已列出。继续综合尺寸或建模需要补充当前条件。" + needed


def _references(message, turns):
    from .knowledge import query_cards
    query = " ".join(turns[:1] + [message])[:350] if len(turns) > 1 else message[:350]
    try:
        hits = query_cards(query, layer="L2", limit=3)["cards"]
    except (OSError, ValueError) as exc:
        logging.info("Local RF research lookup unavailable: %s", type(exc).__name__)
        return []
    return [{key: hit[key] for key in ("id", "title", "summary", "source", "locator", "scope")} for hit in hits]


def wants_feedback(message):
    return isinstance(message, str) and bool(_FEEDBACK.search(message) or _TRACE.search(message))


def _discussion(message):
    if _CHANGE.search(message) or conversation._solve_requested(message):
        return False
    return bool(_QUESTION.search(message) or _RESEARCH.search(message) or _ENGINEERING.search(message)
                or re.search(r"[?？]$|S\d{2}.{0,5}(?:怎么|好差)", message, re.I))


def _trace_observation(message, artifacts, band):
    trace = _TRACE.search(message)
    if not trace or not band or set(artifacts) != {"model", "touchstone"}:
        return None
    from tools.hfss.hfss_common import sha256_file
    from tools.hfss.hfss_evidence import read_snp

    file = Path(artifacts["touchstone"]["path"])
    output, drive = map(int, trace.groups())
    ext = re.fullmatch(r"\.s(\d+)p", file.suffix.lower())
    if ext is None or max(output, drive) > int(ext[1]):
        return None
    frequency, matrix, _ = read_snp(file, int(ext[1]))
    if sha256_file(file) != artifacts["touchstone"]["sha256"]:
        raise ValueError("Touchstone changed during dialogue review")
    points = [(abs(row[output - 1][drive - 1]), f) for f, row in zip(frequency, matrix)
              if band[0] - 1e-7 <= f <= band[1] + 1e-7]
    if not points:
        return None
    amplitude, frequency_ghz = max(points, key=lambda point: point[0])
    return {"channel": f"S{output}{drive}", "db": 20 * math.log10(amplitude) if amplitude else None,
            "frequency_ghz": frequency_ghz}


def review_feedback(report, job, message):
    metrics = report["metrics"]
    rows = ([{**row, "metric": name} for name, row in metrics.items()]
            if isinstance(metrics, dict) else metrics)
    failed = [row for row in rows if row.get("passed") is False or row.get("status") == "FAIL"]
    source = report.get("artifacts") or report.get("evidence") or {}
    artifacts = {name: source[name] for name in ("model", "touchstone") if isinstance(source.get(name), dict)}
    observation = _trace_observation(message, artifacts, report.get("band_ghz"))
    return {"job_id": job["id"], "run_id": job["run_id"], "device": job.get("device", "branchline"),
            "passed": report["passed"], "metrics": failed, "artifacts": artifacts,
            "band_ghz": report.get("band_ghz"), "observation": observation}


def _feedback_reply(feedback, message):
    observation = feedback.get("observation")
    measured = (f"归档 {feedback['run_id']} 的 {observation['channel']} 带内最大值为 "
                f"{observation['db']:.2f} dB，出现在 {observation['frequency_ghz']:.4g} GHz。"
                if observation and observation["db"] is not None else "")
    if feedback["passed"]:
        return measured + "这次归档的 HFSS 数据通过了当时冻结的约束。若要继续改善，可先检查对应参考面，再对补偿候选单独复验。"
    names = " ".join(row["metric"] for row in feedback["metrics"][:6]).lower()
    if re.search(r"current|电流|场分布", message, re.I):
        step = "先在相关激励和失败频点提取场数据，对比电流热点、连续回流和两路对称性。"
    elif re.search(r"return|reflection|match|s11", names):
        step = "先在最差频点核对输入参考面、端口积分线和复数 S11，再看史密斯轨迹。建议冻结核心，只扰动端口过渡做同协议对照。"
    elif "isolation" in names:
        step = "先核对隔离支路和输出配对，检查接触面与回流路径，再做单变量全波对照。"
    else:
        step = "先定位最差输出对和频点，对照各路电长度、转角和不连续处，再做一次同协议的单变量验证。"
    return measured + "上一版 HFSS 结果有约束未通过。" + step + " 这些是诊断假设，需要新的场数据或 HFSS 对照来验证。"


def process_turn(message, history=None, *, allow_archive=True, feedback=None):
    result = conversation.process_turn(message, history, allow_archive=allow_archive, is_discussion=_discussion)
    if re.search(r'(?:多轮|很多轮|好几轮|连续几轮|反复).{0,18}(?:无改善|没改善|没有改善|没效果|达不到|未达标|不达标)', message):
        return {**result, 'stage': 'diagnosis', 'action': None, 'diagnostic_plan': 'field_comparison',
                'reply': '先对照已收敛候选，定位限制指标的端口和频点，检查输入阻抗与互耦。'
                         '在相同激励、端接、频点和色标下对比基线与候选的表面电流幅度和相位，沿馈线、支节和接地回路定位差异。'
                         '记录一个可验证的原因和预期变化，再在授权预算内做单变量试验。'}
    if "archive_diagnosis" in result or result.get("reset") or not result["state"]["turns"]:
        return result
    turns = result["state"]["turns"]
    continuing = bool(_CONTINUE.fullmatch(message))
    array_request = _ARRAY.search(" ".join(turns))
    research_requested = _RESEARCH.search(message)
    discuss = _discussion(message)
    if feedback and wants_feedback(message) and not result.get("action"):
        return {**result, "stage": "diagnosis", "feedback": feedback, "reply": _feedback_reply(feedback, message)}
    if not array_request and (result.get("action") or (
        result["stage"] == "candidate" and (result.get("geometry_ir") or not allow_archive)
        and not discuss
    )):
        if continuing and result.get("geometry_ir") and conversation.devices.FAMILIES[result["device"]].get("native_build"):
            result["reply"] = "当前几何候选已通过尺寸预检。下一步可以修改具体尺寸，或明确要求按当前规格开始 HFSS 求解。"
        return result
    if not array_request and result["stage"] == "clarify" and result.get("device") and not discuss:
        return result
    if result["stage"] == "clarify" and not discuss:
        combined = " ".join(turns)
        if not _PLANNING.search(combined) or (not array_request and _DIVIDER.search(combined)
                                             and conversation.divider_output_count(combined) is None):
            if continuing and all(_CONTINUE.fullmatch(turn) for turn in turns):
                result["reply"] = "请先告诉我要设计的器件和已知条件，例如工作频带、用途或现有工程。"
            return result
    text, facts = _facts(turns)
    answer = _initial_plan(turns, result["reply"], text, facts)
    if array_request:
        plan = _array_plan(turns)
        req = plan["requirements"]
        rows, cols = req["rows"], req["cols"]
        if rows is not None and cols is not None:
            answer["draft"]["title"] = f"{rows}×{cols} 阵列系统设计"
        if req["frequency_hz"] is not None:
            answer["draft"]["frequency_band_ghz"] = [value / 1e9 for value in req["frequency_hz"]]
        answer["draft"]["questions"] = [question for missing, question in (
            (rows is None or cols is None, "阵列计划做几行几列？"),
            (req["frequency_hz"] is None, "整阵的工作频带是多少？"),
            (req["scan_max_deg"] is None, "需要多大的扫描角？"),
            (req["stackup_revision"] is None, "有固定的板材和叠层吗？"),
        ) if missing][:2]
        answer["reply"] = "已按馈网、移相通道、过渡和阵元拆分阵列需求。" + "".join(answer["draft"]["questions"])
        answer["system_plan"] = plan
    elif not continuing:
        if research_requested:
            research = _references(message, turns)
            answer["research"] = research
            if research:
                answer["reply"] += "\n项目知识库可先核对“" + "”“".join(item["title"] for item in research) + "”。"
        if result.get("geometry_ir") and answer["draft"]["port_count"] is None:
            from .device_families import FAMILIES
            answer["draft"]["port_count"] = FAMILIES[result["device"]]["ports"]
    if continuing:
        answer["reply"] = _continue_plan(answer, turns, text)
    if result.get("spec", {}).get("local_edit_scope"):
        answer["reply"] = "已记录核心冻结，只允许修改端口和过渡。" + answer["reply"]
    return {**result, **answer, "stage": "draft", "action": None}
