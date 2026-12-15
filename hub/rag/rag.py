"""Build and search the offline RFDesignBench knowledge index."""
import argparse
import hashlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import tempfile
import time
import unicodedata

if __package__:
    from .corpus import HERE, LAYERS, STATES, cards, digest, path_for, sources
else:
    from corpus import HERE, LAYERS, STATES, cards, digest, path_for, sources

DATABASE = HERE / "rf_knowledge.sqlite3"
TOPICS = ("ads", "passive_rf", "rf_methods")
LOCK = HERE / "sources.lock.json"
WORDS = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?|[\u3400-\u9fff]+")
TERMS = {
    "s参数": "sparameters", "s参数矩阵": "sparameters", "散射参数": "sparameters",
    "电桥": "hybrid", "分支线": "branchline", "功分器": "divider", "功率分配器": "divider",
    "滤波器": "filter", "移相器": "phase shifter", "史密斯": "smith", "圆图": "smith",
    "反射式": "reflection", "变容管": "varactor", "级联": "cascade", "去嵌": "deembedding",
    "矢量网络分析仪": "vna", "实测": "measurement", "校准": "calibration",
    "阻抗匹配": "matching", "奇偶模": "even odd", "切角": "mitre", "码本": "码表",
    "状态表": "码表", "缺陷微带结构": "dms", "缺陷地结构": "dgs",
}


def tokens(text):
    text = unicodedata.normalize("NFKC", text).lower()
    words = []
    for token in WORDS.findall(text):
        if "\u3400" <= token[0] <= "\u9fff" and len(token) > 1:
            words.extend(token[i:i+2] for i in range(len(token)-1))
        else:
            words.append(token)
    for phrase, english in TERMS.items():
        if phrase in text:
            words.extend(english.split())
    return words


def _hash_paths(paths):
    def hash_source(name):
        return digest(path_for(name))
    with ThreadPoolExecutor(max_workers=4) as pool:
        return dict(zip(paths, pool.map(hash_source, paths), strict=True))

def fingerprint(records):
    return _hash_paths(sorted({p for c in records for p in sources(c)}))


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True)


def snapshot(records, pinned):
    for c in records:
        c["source_sha256"] = pinned[c["source"]]
        evidence = {p:pinned[p] for p in sources(c)}
        # Expose the exact hashes of simulation/measurement pairings with each hit.
        if c["kind"] in {"hfss_trace","reviewed_intervention","paired_calibration","verified_run","verified_reproduction"}:
            c["file_sha256"] = evidence
        c["use"] = {
            "verified_reproduction":"复跑论文闭式综合与核对", "verified_run":"复查已验收原生工程及其修正轨迹", "hfss_trace":"复查历史求解与对照条件", "hypothesis":"候选诊断与对照实验",
            "method":"候选设计流程", "component_measurement":"定位器件级原始测量",
            "paired_calibration":"复核特定样机的仿真与实测偏差",
            "reviewed_intervention":"按记录的边界条件复查已审干预",
        }.get(c["kind"], "理论、规程或来源定位")
        c["revision"] = hashlib.sha256(dump([c,evidence]).encode()).hexdigest()
    return records


def checked_records():
    expected = json.loads(LOCK.read_text("utf-8-sig"))
    # The locked paths are already known. Rehash them while validating the card contents,
    # then require both the exact inventory and all digests to match.
    with ThreadPoolExecutor(max_workers=1) as pool:
        verification = pool.submit(_hash_paths, sorted(expected))
        records = cards()
        declared = {p for card in records for p in sources(card)}
        actual = verification.result()
    changed = sorted((expected.keys() ^ declared) | {p for p in expected if expected[p]!=actual[p]})
    if changed:
        raise ValueError("来源已变化，请复核出处和卡片后更新来源锁定清单\n"+"\n".join(changed))
    return snapshot(records, actual)


def index_fields(c):
    details = c["details"]
    scope = details["scope"]
    body = [c["summary"]," ".join(scope) if isinstance(scope,list) else scope]
    body.extend(details.get("chapters", []))
    for field in ("formula","principle","initialize","geometry","validation","repair","probe","workflow"):
        if field in details:
            body.append(details[field])
    tags = c["tags"]+" "+c["id"]
    if c["kind"] == "method":
        tags += " 建模 初始化 设计方法 模板 geometry design"
    return [" ".join(tokens(s)) for s in (c["title"], tags, " ".join(body))]


def _publish_index(tmp, path):
    try:
        os.replace(tmp, path)
        return
    except PermissionError as exc:
        if getattr(exc, "winerror", None) not in (5, 32, 33) or not path.is_file():
            raise

    # Windows can deny rename even to an idle SQLite reader. SQLite's backup
    # commits the complete replacement in one transaction while keeping that handle valid.
    deadline = time.monotonic() + 10
    def check_busy(status, remaining, total):
        if status in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED) and time.monotonic() >= deadline:
            raise TimeoutError("A SQLite transaction is blocking RF index publication")

    with closing(sqlite3.connect(Path(tmp).resolve().as_uri()+"?mode=ro", uri=True)) as source:
        with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=rw", uri=True, timeout=1)) as target:
            source.backup(target, pages=-1, progress=check_busy, sleep=.05)


def build(path=DATABASE):
    records = checked_records()
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".sqlite3")
    os.close(fd)
    try:
        with closing(sqlite3.connect(tmp)) as con, con:
            con.execute("CREATE TABLE cards (id TEXT PRIMARY KEY, layer TEXT, status TEXT, kind TEXT, payload TEXT)")
            con.execute("CREATE VIRTUAL TABLE ft USING fts5(title, tags, body)")
            for c in records:
                row = con.execute("INSERT INTO cards VALUES(?,?,?,?,?)",
                                  (c["id"], c["layer"], c["status"], c["kind"], dump(c)))
                con.execute("INSERT INTO ft(rowid,title,tags,body) VALUES(?,?,?,?)",
                            (row.lastrowid, *index_fields(c)))
            con.execute("INSERT INTO ft(ft) VALUES('integrity-check')")
        _publish_index(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)
    return len(records)


def connect():
    return sqlite3.connect(DATABASE.as_uri()+"?mode=ro", uri=True)


def search(con, query, layer=None, status="published", limit=5, kind=None, topic=None):
    terms = list(dict.fromkeys(tokens(query)))
    if not terms or not query.strip():
        return []
    if len(terms)>200 or not 1<=limit<=50:
        raise ValueError("查询最多 200 个检索词，返回数量须为 1–50")
    match = " OR ".join('"'+t+'"' for t in terms)
    # Explicit sequential-rotation queries need evidence of that feed method.
    # Generic words such as 'circular' alone also match circular waveguides.
    normalized = unicodedata.normalize('NFKC', query).lower()
    rotation_terms = ('sequential rotation', 'sequentially rotated', '顺序旋转', '序旋馈电')
    if any(phrase in normalized.replace('-', ' ') for phrase in rotation_terms):
        phrases = ['"' + ' '.join(tokens(phrase)) + '"' for phrase in rotation_terms]
        match = '(' + ' OR '.join(phrases) + ') AND (' + match + ')'
    where, args = ["ft MATCH ?","status=?"],[match,status]
    if layer:
        where.append("layer=?")
        args.append(layer)
    if kind:
        where.append("kind=?")
        args.append(kind)
    if topic is not None:
        where.append("json_extract(payload,'$.details.topic')=?")
        args.append(topic)
    sql = ("SELECT payload FROM ft JOIN cards ON ft.rowid=cards.rowid WHERE "
           +" AND ".join(where)+" ORDER BY bm25(ft,8,5,1), id LIMIT ?")
    return [json.loads(r[0]) for r in con.execute(sql,(*args,limit))]


def verify(con, *, check_sources: bool = True):
    if check_sources:
        current = checked_records()
        stored = {r[0]:r[1:] for r in con.execute("SELECT id,layer,status,kind,payload FROM cards")}
        if stored != {c["id"]:(c["layer"],c["status"],c["kind"],dump(c)) for c in current}:
            raise ValueError("查询库与当前来源不一致，请重新 build")
        indexed = {r[0]:list(r[1:]) for r in con.execute(
            "SELECT id,title,tags,body FROM cards JOIN ft ON ft.rowid=cards.rowid")}
        if indexed != {c["id"]:index_fields(c) for c in current}:
            raise ValueError("检索词与卡片不一致")
        return {"records":len(current),"source_files":len(json.loads(LOCK.read_text("utf-8-sig"))),
                "layer_status":dict(sorted(Counter(c["layer"]+" "+c["status"] for c in current).items()))}

    qc = con.execute("PRAGMA quick_check").fetchone()
    if not qc or qc[0] != "ok":
        raise ValueError("SQLite quick_check failed for RF knowledge index")
    locked = json.loads(LOCK.read_text("utf-8-sig"))
    stored_cards = con.execute("SELECT rowid,id,layer,status,kind,payload FROM cards").fetchall()
    stored_ft = {
        r[0]: [r[1], r[2], r[3]]
        for r in con.execute("SELECT rowid,title,tags,body FROM ft")
    }
    if len(stored_cards) != len(stored_ft):
        raise ValueError("索引卡片数与全文索引行数不一致")
    layer_status = Counter()
    for rowid, cid, layer, status, kind, payload_raw in stored_cards:
        c = json.loads(payload_raw)
        if (c.get("id"), c.get("layer"), c.get("status"), c.get("kind")) != (cid, layer, status, kind):
            raise ValueError(f"索引卡片字段不一致: {cid}")
        if c.get("source") not in locked or c.get("source_sha256") != locked[c["source"]]:
            raise ValueError(f"索引来源摘要与 sources.lock.json 不一致: {cid}")
        if stored_ft.get(rowid) != index_fields(c):
            raise ValueError(f"索引检索词与卡片不一致: {cid}")
        layer_status[f"{layer} {status}"] += 1
    return {
        "records": len(stored_cards),
        "source_files": len(locked),
        "layer_status": dict(sorted(layer_status.items())),
        "mode": "index_only",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="action",required=True)
    for name in ("build","verify","stats","fingerprints"):
        cmd.add_parser(name)
    find = cmd.add_parser("search")
    find.add_argument("query")
    find.add_argument("--layer",choices=LAYERS)
    find.add_argument("--status",choices=STATES,default="published")
    find.add_argument("--kind")
    find.add_argument("--topic",choices=TOPICS)
    find.add_argument("--limit",type=int,default=5)
    find.add_argument("--json",action="store_true")
    args = parser.parse_args()
    if args.action=="fingerprints":
        print(json.dumps(fingerprint(cards()),ensure_ascii=False,indent=2))
        return
    if args.action=="build":
        print(f"已构建 {build()} 张卡片")
        return
    with closing(connect()) as con:
        if args.action=="verify":
            result=verify(con)
        elif args.action=="stats":
            result=[dict(layer=r[0],status=r[1],kind=r[2],count=r[3]) for r in con.execute(
                "SELECT layer,status,kind,count(*) FROM cards GROUP BY layer,status,kind ORDER BY 1,2,3")]
        else:
            result=search(con,args.query,args.layer,args.status,args.limit,args.kind,args.topic)
            if not args.json:
                for c in result:
                    print(f"[{c['layer']} | {c['status']} | {c['kind']}] {c['title']} ({c['id']})")
                    print(c["summary"])
                    details = c["details"]
                    scope = details["scope"]
                    print("适用范围", "，".join(scope) if isinstance(scope,list) else scope)
                    for field, label in (("formula","公式"),("initialize","初值"),("geometry","建模"),
                                         ("validation","验证"),("repair","修正"),("probe","对照实验"),
                                         ("workflow","流程"),("maturity","来源核对状态")):
                        if field in details:
                            print(label, details[field])
                    if c["details"].get("notice"):
                        print(c["details"]["notice"])
                    print("来源",c["source"],c["locator"])
                    if "binding" in details:
                        print("ADS 元件", details["binding"])
                    for page in details.get("installation_help", []):
                        print("安装目录下的帮助", page)
                    for chapter in details.get("chapters", []):
                        print(chapter)
                    for source in details.get("web_sources", []):
                        print("联网核对", source["title"], source["url"])
                    for field in ("project","exports","measured_touchstone"):
                        if field in c["details"]:
                            print(field,c["details"][field])
                    print()
                if not result:
                    print("当前筛选条件下无匹配卡片。")
                return
        print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, sqlite3.Error) as exc:
        sys.exit(f"RAG: {exc}")
