"""Read verified cards from hub/rag, or retrieve them in an isolated stock DSH Session."""
from contextlib import closing
import json
import os
from pathlib import Path
import re
import sys
from uuid import uuid4

from hub.rag import corpus, rag
from .session import PHASE, ROOT, runtime

TOOL = "rf_query_knowledge"
PROFILE = Path(__file__).with_name("knowledge.patch.yml")


def _request(query, layer, status, limit, kind, topic=None):
    if not isinstance(query, str) or not query.strip():
        raise ValueError("A nonempty knowledge query is required")
    if len(set(rag.tokens(query))) > 200:
        raise ValueError("Knowledge queries support at most 200 distinct search terms")
    if layer is not None and layer not in corpus.LAYERS:
        raise ValueError("Expected L1, L2, L3 or L4")
    status = "published" if status is None else status
    if status not in corpus.STATES:
        raise ValueError("Unknown knowledge card status")
    if type(limit) is not int or not 1 <= limit <= 50:
        raise ValueError("Knowledge result limit must be an integer from 1 to 50")
    if kind is not None and (not isinstance(kind, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", kind)):
        raise ValueError("Invalid knowledge card kind")
    request = dict(query=query.strip(), layer=layer, status=status, limit=limit, kind=kind)
    if topic is not None:
        if topic not in rag.TOPICS:
            raise ValueError("Unknown knowledge topic")
        request["topic"] = topic
    return request


def query_cards(query, layer=None, status=None, limit=3, kind=None, topic=None):
    request = _request(query, layer, status, limit, kind, topic)
    try:
        return _verified_query(request)
    except ValueError:
        # Retry once under the publication lock in case an index refresh raced the read.
        from .case_library import _catalog_lock

        with _catalog_lock():
            return _verified_query(request)


def _verified_query(request):
    db_hash, lock_hash = corpus.digest(rag.DATABASE), corpus.digest(rag.LOCK)
    with closing(rag.connect()) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        strict_sources = os.environ.get("RF_RAG_STRICT_SOURCES", "").strip() == "1"
        inventory = rag.verify(db, check_sources=strict_sources)
        hits = rag.search(db, **request)
        locked_sources = json.loads(rag.LOCK.read_bytes())
        cards = [
            {
                **hit,
                "scope": hit["details"]["scope"],
                "current_device_performance_evidence": False,
                "verified_source_files": {p: locked_sources[p] for p in corpus.sources(hit)},
            }
            for hit in hits
        ]
    if db_hash != corpus.digest(rag.DATABASE) or lock_hash != corpus.digest(rag.LOCK):
        raise ValueError("The knowledge index or its source manifest changed during retrieval")
    return {
        "status": "OK",
        "query": request["query"],
        "layer": request["layer"],
        "status_filter": request["status"],
        **({"topic": request["topic"]} if "topic" in request else {}),
        "kind": request["kind"],
        "limit": request["limit"],
        "match_status": "MATCH" if cards else "NO_MATCH",
        "cards": cards,
        "index_path": rag.DATABASE.relative_to(ROOT).as_posix(),
        "db_sha256": db_hash,
        "source_lock_path": rag.LOCK.relative_to(ROOT).as_posix(),
        "source_lock_sha256": lock_hash,
        "inventory": inventory,
        "current_device_performance_evidence": False,
    }


def retrieve_for_role(
    query,
    *,
    output_dir=None,
    runtime_options=None,
    layer=None,
    status=None,
    limit=3,
    kind=None,
    topic=None,
):
    request = _request(query, layer, status, limit, kind, topic)
    local = runtime_options or runtime()
    path = Path(output_dir or ROOT / "runs/rf_knowledge" / uuid4().hex).resolve()
    path.mkdir(parents=True, exist_ok=False)
    packet = path / "request.json"
    packet.write_text(json.dumps(request, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    sys.path.insert(0, str(PHASE))
    from dsh_local_session import run_session

    args = {"query": request["query"]}
    prompt = (
        "Retrieve the approved RF knowledge request. Call rf_query_knowledge exactly once with these exact arguments. Copy the query verbatim including punctuation.\n"
        + json.dumps(args, ensure_ascii=False)
    )
    env = {
        "RF_DSH_ROOT": str(local["dsh"]),
        "RF_BACKEND_PYTHON": sys.executable,
        "RF_KNOWLEDGE_REQUEST": str(packet),
        "RF_KNOWLEDGE_REQUEST_SHA256": corpus.digest(packet),
    }
    for attempt in (1, 2):
        run = path / f"attempt_{attempt}"
        stream, events, session = run_session(
            **local,
            task=prompt,
            files={},
            output=run,
            environment=env,
            profiles=[PHASE / "local_read.patch.yml", PROFILE],
        )
        headers = [e["data"]["header"] for e in events if e["type"] == "request/header"]
        if not headers or any(
            h["config"]["model"] != local["model"]
            or h["config"]["provider"] != "rf-local"
            or [t["name"] for t in h.get("tools", [])] != [TOOL]
            for h in headers
        ):
            raise RuntimeError("DSH knowledge capability mask or local model differs")
        calls = [e["data"] for e in events if e["type"] == "tool/call"]
        results = [e["data"] for e in events if e["type"] == "tool/result"]
        wire = [r for r in stream if r["type"] == "tool_call"]
        replies = [r for r in stream if r["type"] == "tool_result"]
        if (
            len(calls) == len(results) == len(wire) == len(replies) == 1
            and calls[0]["name"] == wire[0]["tool"] == TOOL
            and json.loads(calls[0]["arguments"]) == wire[0]["input"] == args
            and calls[0]["callId"] == wire[0]["callId"] == replies[0]["callId"] == results[0]["message"]["toolCallId"]
            and not results[0]["message"]["isError"]
            and replies[0]["status"] == "completed"
            and stream[-1].get("reason", {}).get("kind") == "completed"
        ):
            answer = results[0]["meta"]
            direct = query_cards(**request)
            if answer != direct:
                raise ValueError("DSH knowledge result differs from independent, source-verified retrieval")
            delivered = json.loads(replies[0]["result"])
            expected_fields = (
                "id",
                "revision",
                "title",
                "layer",
                "kind",
                "status",
                "summary",
                "use",
                "scope",
                "source",
                "locator",
                "source_sha256",
                "current_device_performance_evidence",
            )
            if (
                delivered.get("cards")
                != [
                    {k: c[k] for k in expected_fields} | {"notice": c["details"].get("notice")}
                    for c in direct["cards"]
                ]
                or delivered.get("match_status") != direct["match_status"]
                or results[0]["message"]["content"] != [{"type": "text", "text": replies[0]["result"]}]
            ):
                raise ValueError("Agent-visible card citations differ from the verified response")
            result = dict(
                answer,
                session_path=str(session),
                session_sha256=corpus.digest(session),
                session_id=events[0]["id"],
                call_id=calls[0]["callId"],
                tool=TOOL,
                request_path=str(packet),
                request_sha256=corpus.digest(packet),
                stream_path=str(run / "stream.jsonl"),
                stream_sha256=corpus.digest(run / "stream.jsonl"),
            )
            (path / "retrieval.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            return result
        prompt += "\nSubmit the exact supplied query unchanged with the available tool."
    raise RuntimeError("Expected one verified DSH knowledge call; inspect " + str(path))


def backend():
    try:
        args = json.loads(sys.stdin.buffer.read())
        response = query_cards(**args)
    except (TypeError, ValueError, OSError, KeyError, rag.sqlite3.Error) as exc:
        response = {"status": "ERROR", "error_code": "KNOWLEDGE_REJECTED", "message": str(exc)}
    print(json.dumps(response, ensure_ascii=True, allow_nan=False))


if __name__ == "__main__":
    backend()
