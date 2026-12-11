"""Assemble bounded, citable RF knowledge records from local, offline sources."""
import hashlib
import json
import math
import re
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
KB = "hub/knowledge_base/"
CATALOG = KB + "device_catalog_v0_1.json"
RULES = KB + "zhang2017_matching/rules_v0_1.json"
CHECKER = KB + "zhang2017_matching/verify_relations.py"
REVIEW = "hub/rag/review_20261119.json"
ADS_COMPONENTS = "hub/rag/ads/components.json"
ADS_METHODS = "hub/rag/ads/methods.json"
NOTICE = "电路级预测，未经 HFSS 验证"
LAYERS = ("L1", "L2", "L3", "L4")
STATES = ("published", "raw", "candidate", "reviewed", "deprecated")
_verified_mesh_inputs = {}
_proof_lock = threading.Lock()


def path_for(name):
    path = (ROOT / name).resolve()
    if not path.is_relative_to(ROOT) or Path(name).is_absolute():
        raise ValueError(f"需提供项目内相对文件路径 {name}")
    if not path.is_file():
        raise ValueError(f"来源文件缺失 {name}")
    return path


def read_json(name):
    return json.loads(path_for(name).read_text(encoding="utf-8-sig"))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def catalog_cards():
    books = {e["id"]: e["local_file"] for e in read_json(KB+"sources_v0_1.json")["sources"]
             if "local_file" in e}
    book_labels = {"Pozar": "pozar_microwave_engineering_4e", "Balanis": "balanis_antenna_theory_4e",
                   "Steer II": "steer_mrd_ii_transmission_lines", "Steer III": "steer_mrd_iii_networks",
                   "Steer IV": "steer_mrd_iv_modules"}
    for entry in read_json(CATALOG)["device_families"]:
        topics = " ".join(entry["source_topics"]).replace("Steer II/IV", "Steer II and Steer IV")
        files = [books[key] for label, key in book_labels.items() if re.search(r"\b"+label+r"\b", topics)]
        # Entries whose equations still await source-level review stay candidates.
        yield dict(id="family-"+entry["id"], layer="L1", kind="theory_index",
                   status="candidate" if entry["maturity"] == "needs_equation_review" else "published",
                   title=entry["name"], summary=entry["design_principle"],
                   tags=entry["id"].replace("_", " ")+" "+entry["class"], source=CATALOG,
                   locator="device_families[id="+entry["id"]+"]",
                   details=dict(scope=entry["assumptions"], maturity=entry["maturity"],
                                topics=entry["source_topics"], files=files, checks=entry["validity_checks"],
                                reference=KB+"sources_v0_1.json",
                                notice=NOTICE))
    for rule in read_json(RULES)["rules"]:
        method = rule["provenance_kind"] == "project_protocol"
        yield dict(id="matching-"+rule["id"], layer="L2" if method else "L1",
                   kind="protocol" if method else "rule", status="published",
                   title=rule["title"], summary=rule["relationship"], tags="阻抗匹配 Smith 圆图 "+rule["id"].replace("_"," "),
                   source=RULES, locator="rules[id="+rule["id"]+"]",
                   details=dict(scope=rule["preconditions"], attribution=rule["source"],
                                basis=rule["provenance_kind"], maturity=rule["evidence_status"],
                                probe=rule["controlled_intervention"], notice=NOTICE,
                                **({"tool":CHECKER} if rule["evidence_status"]=="source_checked_and_algebra_checked" else {})))


def vna_card():
    folder = "hub/MXD8262K02/02snp/"
    paths = [folder+f"{i}.S1P" for i in range(64)]
    for name in paths:
        lines = path_for(name).read_text("ascii").splitlines()
        if (not lines or not lines[0].startswith("!Agilent Technologies,E5071B,")
                or "!Freq\tS11:SOLT2(ON)" not in lines or "# Hz S dB R 50" not in lines):
            raise ValueError(f"器件测量来源或格式发生变化 {name}")
        touchstone_grid(lines, 1)
    return dict(id="mxd8262k02-vna", layer="L4", kind="component_measurement", status="published",
                title="MXD8262K02 可调电容的 VNA 单端口状态文件",
                summary="按文件编号取对应 S1P。文件头记录 Agilent E5071B 和 SOLT2(ON)。应用前须核实夹具、参考面与编号到控制字的映射。",
                tags="MXD8262K02 可调电容 器件 S1P SOLT VNA 实测 校准 可调负载",
                source=paths[0], locator="各状态 S1P 的仪器、校准和格式头",
                details=dict(scope="器件级资产。整板样机、PCB 批次、夹具去嵌与仿真实测偏差尚待配对。",
                             states="0–63；按文件编号定位", files=paths,
                             datasheet="hub/MXD8262K02/01数据手册/可调电容数据手册MXD8262K02_DS_Rev1.1_N.pdf"))


def touchstone_grid(lines, ports):
    """Check finite full-matrix Touchstone 1.x samples in their stored order."""
    width = 1 + 2 * ports**2
    values = []
    for line in lines:
        data = line.partition("!")[0].strip()
        if data and not data.startswith("#"):
            values.extend(float(v) for v in data.split())
    freqs = values[::width]
    if (not freqs or len(values) % width or not all(map(math.isfinite, values))
            or freqs[0] < 0 or any(b <= a for a, b in zip(freqs, freqs[1:]))):
        raise ValueError("Touchstone 采样不完整或频率非递增")
    return freqs


def check_trace(details):
    model = path_for(details["project"])
    if model.suffix.lower() != ".aedt":
        raise ValueError("缺少 AEDT 工程")
    project = model.read_bytes()
    log = path_for(details["log"]).read_bytes().decode("utf-8", errors="replace").replace("\\","/")
    exports = details["exports"]
    if not isinstance(exports, list) or not exports or len(set(exports)) != len(exports):
        raise ValueError("HFSS 导出清单为空或重复")
    designs = []
    for name in exports:
        data = path_for(name)
        lines = data.read_text("ascii").splitlines()
        header = "\n".join(lines[:40])
        design = re.search(r"^!\s*Design:\s*(\S.*?)\s*$", header, re.M)
        if (data.suffix.lower() != ".s4p" or not design or
                not header.startswith("! Touchstone file exported from HFSS") or
                not re.search(r"^#\s+(?:Hz|kHz|MHz|GHz)\s+S\s+(?:MA|DB|RI)\s+R\s+", header, re.M|re.I)):
            raise ValueError(f"未识别 HFSS 四端口导出头 {name}")
        label = design[1].strip()
        if ("$begin '"+label+"'").encode() not in project:
            raise ValueError(f"导出设计未在工程中找到 {label}")
        events = log.split("Added design '")
        if not any(event.startswith(label+"'") and re.search(r"setup \S+ solved correctly", event)
                   and "Touchstone correctly exported to" in event
                   and any(name in line or "/"+name.split("/hfss/")[-1] in line
                           for line in event.splitlines() if "Touchstone correctly exported to" in line)
                   for event in events):
            raise ValueError(f"日志缺少对应求解和导出记录 {name}")
        touchstone_grid(lines, 4)
        designs.append(label)
    return designs


def _check_mesh_pair(first, second, donor, files, verified_pairs):
    from rf_agent.volume_mesh_identity import verify_frozen_pair
    if verified_pairs is None:
        return verify_frozen_pair(first, second, donor, files, path_for, digest)

    # Several cards cite the same native pair. Every use rehashes the files read by the
    # original validator and checks the receiving card's pins before sharing that proof.
    key = (verify_frozen_pair, json.dumps([first, second, donor], sort_keys=True))
    with _proof_lock:
        prior = verified_pairs.get(key)
    if prior is not None and prior.keys() <= set(files):
        if all(digest(path_for(name)) == checksum for name, checksum in prior.items()):
            return

    inputs = {}
    def track(name):
        path = path_for(name)
        if name not in inputs:
            inputs[name] = digest(path)
        return path
    verify_frozen_pair(first, second, donor, files, track, digest)
    if any(digest(path_for(name)) != checksum for name,checksum in inputs.items()):
        raise ValueError("共网格核对期间来源文件发生变化")
    with _proof_lock:
        if key not in verified_pairs and len(verified_pairs)>=64:
            verified_pairs.pop(next(iter(verified_pairs)))
        verified_pairs[key] = inputs


def check_native_runs(details, minimum_runs, verified_pairs=None):
    """Validate separately solved AEDT projects using their original native session records."""
    runs = details["native_runs"]
    if not isinstance(runs, list) or len(runs) < minimum_runs:
        raise ValueError("缺少对应类型要求的原生工程")
    if [r["export"] for r in runs] != details["exports"] or len({r["project"] for r in runs}) != len(runs):
        raise ValueError("原生工程与导出的对应关系有误")
    if len(set(details["exports"])) != len(runs) or not any(
        r["project"] == details["project"] and r["log"] == details["log"] for r in runs
    ):
        raise ValueError("缺少与候选工程配对的原生会话")
    designs = []
    verified_mesh_pairs = set()
    donors = details.get("mesh_donors", [])
    if donors:
        donor_names = {d["arm"] for d in donors}
        if (len(donor_names) != len(donors) or any("mesh_source_arm" in d for d in donors)
                or donor_names != {r["mesh_source_arm"] for r in runs}
                or donor_names.intersection(r["arm"] for r in runs)
                or {d["project"] for d in donors}.intersection(r["project"] for r in runs)):
            raise ValueError("自适应源网格与固定网格工况对应关系有误")
        # Donors and receivers can have different sweep grids. Validate each cohort independently.
        check_native_runs(dict(native_runs=donors, exports=[d["export"] for d in donors],
                               project=donors[0]["project"], log=donors[0]["log"], files=details["files"]), 1, verified_pairs)
    for run in runs:
        required = {run[k] for k in ("project", "export", "log", "readback", "convergence", "profile")}
        if not required <= set(details["files"]):
            raise ValueError("原生工程证据未全部纳入指纹核对")
        model = path_for(run["project"])
        export = path_for(run["export"])
        session_text = path_for(run["log"]).read_text(encoding="utf-8-sig")
        # One legacy AEDT rebuild log serialized this boolean as Python True.
        session_text = re.sub(r'(?m)^(\s*"native_validation"\s*:\s*)True(\s*[,}])',
                              r'\g<1>true\2', session_text)
        session = json.loads(session_text)
        gate = read_json(run["readback"])
        model_hash = session.get("final_sha256") or session.get("solved_sha256") or session.get("final_model_sha256")
        if (model.suffix.lower() != ".aedt" or model.parent != export.parent or session.get("errors") != []
                or model_hash != digest(model) or not (gate.get("pass") is True or gate.get("gate") == "PASS")):
            raise ValueError("工程指纹、原生会话或磁盘读回不匹配 " + run["project"])
        lines = export.read_text("utf-8-sig").splitlines()
        header = "\n".join(lines[:40])
        model_name = re.search(r"^!\s*File:\s*(.+?)\s*$", header, re.M)
        design = re.search(r"^!\s*Design:\s*(.+?)\s*$", header, re.M)
        if (not header.startswith("! Touchstone file exported from HFSS")
                or not model_name or model_name[1].replace("\\", "/") != run["original_project"]
                or run["original_project"].rsplit("/", 1)[-1] != model.name or not design
                or design[1] != run["design"] or design[1].encode() not in model.read_bytes()
                or not re.search(r"^#\s+GHz\s+S\s+MA\s+R\s+50(?:\.0*)?\s*$", header, re.I | re.M)
                or not re.fullmatch(r"\.s(?:[2346]|10)p", export.suffix.lower())):
            raise ValueError("原生 Touchstone 与工程或端口设置不匹配 " + run["export"])
        grid = touchstone_grid(lines, int(export.suffix[2:-1]))
        if designs and grid != reference_grid:
            raise ValueError("同族工程扫频不一致")
        reference_grid = grid
        if "Normal Completion" not in path_for(run["profile"]).read_text(errors="replace"):
            raise ValueError("原生收敛记录或求解日志未通过")
        if "mesh_source_arm" in run:
            parents = [r for r in [*runs, *donors] if r.get("arm") == run["mesh_source_arm"]]
            peers = [r for r in runs if r.get("arm") == run["mesh_partner_arm"]]
            if len(parents) != 1 or len(peers) != 1:
                raise ValueError("共网格复算缺少唯一对应的自适应基准或配对工况")
            pair = tuple(sorted((run["project"],peers[0]["project"])))
            if pair not in verified_mesh_pairs:
                _check_mesh_pair(run, peers[0], parents[0], details["files"], verified_pairs)
                verified_mesh_pairs.add(pair)
        elif not re.search(r"^Converged\s*:\s*Yes\s*$", path_for(run["convergence"]).read_text(), re.M):
            raise ValueError("原生收敛记录或求解日志未通过")
        designs.append(design[1])
    return designs


def check_card(c, verified_pairs=None):
    required = ("id","kind","title","summary","source","locator","tags")
    if any(not isinstance(c.get(k),str) or not c[k].strip() for k in required):
        raise ValueError(f"卡片字段不完整 {c.get('id')}")
    if c["layer"] not in LAYERS or c["status"] not in STATES or not c["details"].get("scope"):
        raise ValueError(f"卡片层级、状态或适用条件有误 {c['id']}")
    path_for(c["source"])
    if c["kind"] == "method":
        for field in ("principle","initialize","geometry","validation","repair"):
            if not c["details"].get(field):
                raise ValueError(f"{c['id']} 缺少 {field}")
    if c["status"] == "deprecated" and not c["details"].get("retirement_reason"):
        raise ValueError("退役记录须注明作废原因及依据")
    if c["status"] != "published":
        return
    allowed = {"L1":{"theory_index","rule"}, "L2":{"method","protocol","literature"},
               "L3":{"hfss_trace","reviewed_intervention","verified_run","verified_reproduction"}, "L4":{"protocol","component_measurement","paired_calibration"}}
    if c["kind"] not in allowed[c["layer"]]:
        raise ValueError(f"证据类型无法发布 {c['id']}")
    if c["kind"] in {"hfss_trace","reviewed_intervention","paired_calibration"}:
        details = c["details"]
        if c["kind"] in {"hfss_trace","reviewed_intervention"} and "native_runs" in details:
            details["designs"] = check_native_runs(details, 2 if c["kind"] == "reviewed_intervention" else 1, verified_pairs)
        else:
            details["designs"] = check_trace(details)
    if c["kind"] == "verified_run":
        d = c["details"]
        evidence = d["evidence_sha256"]
        project = path_for(d["project"])
        exports = [path_for(name) for name in d["exports"]]
        convergence = (project.parent / "convergence.prop").relative_to(ROOT).as_posix()
        if (project.suffix.lower() != ".aedt" or len(exports) != 1 or exports[0].parent != project.parent
                or exports[0].suffix.lower() not in {".s2p", ".s3p", ".s4p", ".s5p"}
                or set(evidence) != set(d["files"])
                or not {c["source"], d["project"], convergence, *d["exports"]} <= evidence.keys()
                or any(digest(path_for(name)) != value for name, value in evidence.items())):
            raise ValueError("已验收工程案例的证据或摘要不一致 " + c["id"])
        touchstone_grid(exports[0].read_text("utf-8-sig").splitlines(), int(exports[0].suffix[2]))
    if c["kind"] == "verified_reproduction":
        d = c["details"]
        evidence = d["evidence_sha256"]
        if (not isinstance(d.get("files"), list) or not d["files"]
                or set(evidence) != set(d["files"])
                or not {c["source"], *d["files"]} <= evidence.keys()
                or not isinstance(d.get("claims"), list) or not d["claims"]
                or not d.get("paper_doi")
                or any(digest(path_for(name)) != value for name, value in evidence.items())):
            raise ValueError("已验证复现案例的证据或声明不完整 " + c["id"])
        # A reproduction whose attached HFSS model has not been solved is not verified.
        candidate = d.get("geometry_candidate")
        if isinstance(candidate, dict) and str(candidate.get("status", "")).endswith("unsolved"):
            raise ValueError("所附 HFSS 模型尚未求解，复现案例只能以 candidate 发布 " + c["id"])
    if c["kind"] == "reviewed_intervention":
        d = c["details"]
        if len(d["exports"]) < 2 or not d.get("intervention") or not d.get("controlled_conditions"):
            raise ValueError("修正经验需要前后对照、干预变量和受控条件")
        check_review(d, c["id"], ["convergence","ports","frequency_grid","physical_checks","tradeoffs"])
    if c["kind"] == "component_measurement" and c != vna_card():
        raise ValueError("器件资料须经对应仪器数据适配器核验")
    if c["kind"] == "paired_calibration":
        check_measurement(c["details"])
        check_review(c["details"], c["id"], ["prototype_match","reference_planes","uncertainty","port_mapping"])


def check_review(d, card_id, checks):
    review = read_json(d["review_file"])
    if (review.get("card_id") != card_id or review.get("decision") != "accepted"
            or not review.get("reviewer") or not review.get("reviewed_on")):
        raise ValueError("发布需要绑定本卡片的具名复核记录")
    paths = [d["project"], d["log"], *d["exports"]]
    if "native_runs" in d:
        paths.extend(d["files"])
    if "measured_touchstone" in d:
        paths.extend([d["measurement_record"], d["measured_touchstone"]])
    if review.get("file_sha256") != {p:digest(path_for(p)) for p in paths}:
        raise ValueError("复核采用的证据版本与当前文件不一致")
    for name in checks:
        finding = review.get("checks",{}).get(name,{})
        if finding.get("passed") is not True or not finding.get("basis"):
            raise ValueError("复核项缺少通过依据 "+name)


def check_measurement(d):
    """Require a separately reviewed same-prototype pairing and pinned raw data."""
    meta = read_json(d["measurement_record"])
    contract = read_json("hub/schemas/MeasurementResult.schema.json")
    if not set(contract["required"]) <= meta.keys() or meta.get("schema_version") != "0.1.0":
        raise ValueError("实测记录缺少必填字段或版本不匹配")
    for field in ("prototype_id","design_id","instrument","calibration_method","reference_plane","deembedding"):
        if not isinstance(meta.get(field),str) or not meta[field].strip():
            raise ValueError(f"实测缺少 {field}")
    for field in ("pcb_batch","stackup","fixture","comparison_grid","uncertainty","port_mapping","prototype_id","design_id"):
        if not d.get(field):
            raise ValueError(f"校准记录缺少 {field}")
    if any(d[field] != meta[field] for field in ("prototype_id","design_id")):
        raise ValueError("复核对象与测量记录的样机和版本不匹配")
    measured = path_for(meta["touchstone"]["path"])
    if (meta.get("data_origin") != "measurement" or measured.suffix.lower() != ".s4p"
            or meta["touchstone"].get("format") != "touchstone"
            or measured in [path_for(name) for name in d["exports"]]
            or meta["touchstone"]["sha256"] != digest(measured)):
        raise ValueError("样机原始四端口测量或其摘要有误")
    lines = measured.read_text("ascii").splitlines()
    if any(re.search(r"exported from hfss|\bsynthetic\b", line, re.I) for line in lines if line.startswith("!")):
        raise ValueError("仿真或合成文件不可作为样机实测数据")
    ports = meta["ports"]
    if (not isinstance(ports,list) or len(ports) != 4
            or {p.get("port") for p in ports} != {1,2,3,4}
            or any(not p.get("name") or not p.get("role") or not p.get("reference_ohm",0)>0 for p in ports)):
        raise ValueError("四端口测量的端口编号、名称、角色与参考阻抗须齐备")
    if not any(re.match(r"^#\s+(?:Hz|kHz|MHz|GHz)\s+S\s+(?:MA|DB|RI)\s+R\s+", line, re.I) for line in lines):
        raise ValueError("缺少实测 S 参数的单位与参考阻抗")
    touchstone_grid(lines, 4)
    d["measured_touchstone"] = meta["touchstone"]["path"]


def ads_components():
    catalog = read_json(ADS_COMPONENTS)
    for item in catalog["components"]:
        lib, cell = item["library"], item["cell"]
        yield dict(id="ads-component-"+cell.lower().replace("_","-"), layer="L1", kind="theory_index",
                   status="published", title=f"{cell} · {item['title']}（{lib}）",
                   summary=item["summary"], tags=f"ADS 元件库 器件符号 {cell} {lib} {item['title']}",
                   source=ADS_COMPONENTS, locator=f"components[library={lib},cell={cell}]",
                   details=dict(topic="ads", scope=catalog["release"]+" 原理图元件定位和模型选用。",
                                checked_on=catalog["checked_on"], maturity="已核对安装库符号与本版帮助",
                                binding=f"{lib}:{cell}:symbol", installation_symbol=item["symbol"],
                                symbol_sha256=item["symbol_sha256"], installation_help=[item["help"]],
                                help_sha256={item["help"]:item["help_sha256"]}, notice=NOTICE))


def cards():
    data = read_json("hub/rag/cards.json") + list(catalog_cards()) + [vna_card()]
    data.extend(read_json("hub/rag/report_methods.json"))
    for path in sorted((HERE/"episodes").glob("*.json")):
        data.append(read_json(path.relative_to(ROOT).as_posix()))
    review = read_json(REVIEW)
    data.extend(review["cards"])
    if set(review["annotations"]) - {c["id"] for c in data}:
        raise ValueError("联网审核引用了不存在的卡片")
    for c in data:
        refs = c.pop("web", review["annotations"].get(c["id"], []))
        if refs:
            c["details"]["checked_on"] = review["reviewed_on"]
            c["details"]["web_sources"] = [review["sources"][key] for key in refs]

    ads = read_json(ADS_METHODS)
    included = set(ads["include_existing"])
    if included - {c["id"] for c in data}:
        raise ValueError("ADS 专题引用了不存在的卡片")
    for c in data:
        if c["id"] in included:
            c["details"]["topic"] = "ads"
            c["details"]["topic_catalog"] = ADS_METHODS
    data.extend(ads_components())
    for c in ads["cards"]:
        d = c["details"]
        d.update(topic="ads", topic_catalog=ADS_METHODS, checked_on=ads["reviewed_on"], notice=NOTICE)
        pages = d.pop("help_pages", [])
        if pages:
            d["help_sha256"] = {p:ads["help_sha256"][p] for p in pages}
            d["installation_help"] = pages
        refs = c.pop("web")
        if refs:
            d["web_sources"] = [ads["sources"][key] for key in refs]
            d["web_catalog"] = ADS_METHODS
        data.append(c)
    ids = set()
    for c in data:
        check_card(c, _verified_mesh_inputs)
        if c["id"] in ids:
            raise ValueError("重复 ID "+c["id"])
        ids.add(c["id"])
    for c in data:
        if not set(c["details"].get("related",[])) <= ids:
            raise ValueError("卡片交叉引用缺失 "+c["id"])
    return data


def sources(c):
    d = c["details"]
    paths = [c["source"]]
    if d.get("web_sources"):
        paths.append(d.get("web_catalog", REVIEW))
    for key in ("topic_catalog","tool","reference","project","log","datasheet","measurement_record","review_file","measured_touchstone"):
        if key in d:
            paths.append(d[key])
    for key in ("tools","files","exports"):
        paths.extend(d.get(key,[]))
    return list(dict.fromkeys(paths))
