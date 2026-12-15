"""Replay an archived native DSH retrieval and audit the installed, read-only knowledge corpus."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import subprocess
import sys

from hub.rag import corpus, rag
from .knowledge import PHASE, ROOT, TOOL, query_cards


def check(condition, name):
    if not condition:
        raise ValueError(name)


def verify_retrieval(path):
    path = Path(path).resolve(strict=True)
    response = json.loads(path.read_bytes())
    files = {}
    for name in ("request", "session", "stream"):
        p = Path(response[name+"_path"]).resolve(strict=True)
        check(p.is_relative_to(path.parent) and corpus.digest(p)==response[name+"_sha256"], name+" digest or location")
        files[name] = p
    request = json.loads(files["request"].read_bytes())
    expected = query_cards(**request)
    check(all(response[k]==v for k,v in expected.items()), "saved retrieval differs from live source-locked index")
    native, stream = ([json.loads(line) for line in files[k].read_bytes().splitlines()] for k in ("session", "stream"))
    check(native[0]["id"]==stream[0]["sessionId"]==response["session_id"]==stream[-1]["sessionId"], "session IDs")
    check(stream[-1]["reason"]["kind"]=="completed" and response["tool"]==TOOL, "session completion")
    model = json.loads((PHASE/"local_model_runtime.json").read_bytes())["model"]
    headers = [e["data"]["header"] for e in native if e["type"]=="request/header"]
    check(headers and all(h["config"]["model"]==model and h["config"]["provider"]=="rf-local" and
          [x["name"] for x in h.get("tools",[])]==[TOOL] for h in headers), "native DSH policy mask")
    calls = [e["data"] for e in native if e["type"]=="tool/call"]
    results = [e["data"] for e in native if e["type"]=="tool/result"]
    cli_calls = [e for e in stream if e["type"]=="tool_call"]
    cli_results = [e for e in stream if e["type"]=="tool_result"]
    check(len(calls)==len(results)==len(cli_calls)==len(cli_results)==1, "expected one tool call and reply")
    call, result, cli, reply = calls[0], results[0], cli_calls[0], cli_results[0]
    check(call["name"]==cli["tool"]==TOOL and json.loads(call["arguments"])==cli["input"]=={"query":request["query"]}
          and response["call_id"]==call["callId"]==cli["callId"]==reply["callId"]==result["message"]["toolCallId"]
          and not result["message"]["isError"] and reply["status"]=="completed" and result["meta"]==expected,
          "native/CLI query, result or call ID")
    check(result["message"]["content"]==[{"type":"text","text":reply["result"]}], "visible tool response")
    visible = json.loads(reply["result"])
    check(visible["match_status"]==expected["match_status"] and len(visible["cards"])==len(expected["cards"]), "visible cards")
    for hit, shown in zip(expected["cards"],visible["cards"]):
        check(all(shown[k]==hit[k] for k in ("id","revision","title","layer","kind","status","summary","use","scope",
                  "source","locator","source_sha256","current_device_performance_evidence")) and
              shown.get("notice")==hit["details"].get("notice") and shown["current_device_performance_evidence"] is False,
              "source, scope or applicability label")
    return {"session_id":response["session_id"], "session_path":response["session_path"],
            "session_sha256":response["session_sha256"], "tool":TOOL, "query":request, "cards":[{
                k:c[k] for k in ("id","layer","kind","status","source","locator","source_sha256","scope","revision")
            } for c in expected["cards"]], "retrieval":str(path), "retrieval_sha256":corpus.digest(path)}


def acceptance(path):
    # The upstream test suite builds, mutates and removes only its own TemporaryDirectory.
    protected = [p for p in rag.HERE.rglob("*") if p.is_file()]
    before = {p.relative_to(rag.HERE).as_posix():corpus.digest(p) for p in protected}
    replay = verify_retrieval(path)
    tests = subprocess.run([sys.executable, "-X", "utf8", "-B", str(rag.HERE/"test_rag.py")],
                           timeout=90, capture_output=True, encoding="utf-8", check=True)
    with closing(rag.connect()) as db:
        inventory = rag.verify(db)
        groups = [dict(layer=l,status=s,kind=k,count=n) for l,s,k,n in db.execute(
            "SELECT layer,status,kind,COUNT(*) FROM cards GROUP BY layer,status,kind ORDER BY layer,status,kind")]
        try:
            db.execute("BEGIN")
            db.execute("UPDATE cards SET status=status WHERE 0")
        except rag.sqlite3.OperationalError as exc:
            check("readonly" in str(exc).lower(), "expected a read-only database")
        else:
            raise ValueError("write attempt was permitted")
    cases = [
        ("no_match", "zzzzxyz", None, None, []), ("default_hides_candidates","槽中心偏移","L3",None,[]),
        ("explicit_candidate","槽中心偏移","L3","candidate",["triband-slot"]),
        ("historical_trace","串联耦合器的切角 HFSS 对照","L3",None,["tandem-mitre"]),
        ("component_measurement","MXD8262K02","L4",None,["mxd8262k02-vna"]),
    ]
    checked = {}
    for name,query,layer,status,expected in cases:
        result = query_cards(query,layer,status,1)
        check([c["id"] for c in result["cards"]]==expected and
              all(c["current_device_performance_evidence"] is False for c in result["cards"]), name)
        checked[name] = {"ids":expected, "status_filter":result["status_filter"], "match_status":result["match_status"]}
    after = {p.relative_to(rag.HERE).as_posix():corpus.digest(p) for p in rag.HERE.rglob("*") if p.is_file()}
    check(before==after, "hub/rag changed during audit")
    return {"status":"VERIFIED","inventory":inventory,"groups":groups,"read_only_database":True,
            "hub_rag_sha256":before,"corpus_tests":tests.stderr.splitlines(),"policy_checks":checked,"native_call":replay}


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("retrieval",type=Path)
    args = p.parse_args()
    out = args.retrieval.resolve().with_name("verification.json")
    out.write_text(json.dumps(acceptance(args.retrieval),ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(out)
