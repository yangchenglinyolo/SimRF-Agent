"""Archive every model exchange in full so a trial can be traced from request to score."""
from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path
from typing import Any


def canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def record_exchange(path: Path, request: dict[str, Any], response: dict[str, Any], *,
                    attachments: dict[str, str] | None = None) -> dict[str, Any]:
    """Write {request, response, hashes} once. An existing record is never overwritten.

    `attachments` maps a label to the SHA-256 of a file the request refers to but
    does not embed, such as a source PDF.
    """
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Exchange already recorded: {path}")
    record = {
        "request": request,
        "response": response,
        "request_sha256": canonical_sha256(request),
        "response_sha256": canonical_sha256(response),
        "attachments": attachments or {},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)
    return record


def verify_exchange(path: Path) -> dict[str, Any]:
    record = json.loads(Path(path).read_bytes())
    for part in ("request", "response"):
        if canonical_sha256(record[part]) != record[part + "_sha256"]:
            raise ValueError(f"Recorded {part} does not match its hash: {path}")
    return record


def chat(url: str, request: dict[str, Any], record_path: Path, *, timeout_s: int = 600,
         headers: dict[str, str] | None = None, attachments: dict[str, str] | None = None) -> dict[str, Any]:
    """One stateless completion, recorded in full before the caller sees the reply."""
    if Path(record_path).exists():
        raise FileExistsError(f"Exchange already recorded: {record_path}")
    call = urllib.request.Request(url, data=json.dumps(request).encode("utf-8"),
                                  headers={"Content-Type": "application/json", **(headers or {})})
    with urllib.request.urlopen(call, timeout=timeout_s) as reply:
        response = json.load(reply)
    record_exchange(record_path, request, response, attachments=attachments)
    return response
