"""Host-provided authorization and frozen RF archive access."""
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re


ID = r"[A-Za-z0-9][A-Za-z0-9_-]{0,47}"


class ToolError(ValueError):
    def __init__(self, code, message, *, field=None, retryable=False):
        super().__init__(message)
        self.error = dict(code=code, field=field, message=message, retryable=retryable)


def unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON fields")
    return obj


@dataclass(frozen=True)
class ToolPolicy:
    scope: str | None = None
    solve_budget: int = 0
    readable_runs: frozenset | None = None
    calibration_runs: frozenset | None = None
    archive_sha256: str = ""
    read_only: bool = False

    @property
    def can_submit(self):
        return self.scope is not None and not self.read_only

    @property
    def queue_scope(self):
        # The same scope name under a different frozen archive gets a distinct queue namespace.
        return f"{self.scope or 'read-only'}:{self.archive_sha256}"

    def require_run(self, run_id, field, *, calibration=False, device="branchline"):
        allowed = self.calibration_runs if calibration else self.readable_runs
        key = run_id if device == "branchline" else f"{device}:{run_id}"
        if allowed is not None and key not in allowed:
            raise ToolError("RUN_NOT_PERMITTED", "Run is outside the permitted archive scope", field=field)

    def calibration_inputs(self, reference, run_ids, *, reference_field):
        if self.calibration_runs is not None and reference is None and not run_ids:
            raise ToolError("CALIBRATION_SCOPE_REQUIRED", "Select an explicit permitted reference or calibration list",
                            field=reference_field)
        if reference is not None:
            self.require_run(reference, reference_field, calibration=True)
        for run_id in run_ids or ():
            self.require_run(run_id, "calibration_run_ids", calibration=True)


def host_policy(*, read_only=False):
    scope = os.environ.get("RF_TOOL_WRITE_SCOPE")
    limit = os.environ.get("RF_TOOL_SOLVE_BUDGET")
    file = os.environ.get("RF_TOOL_ARCHIVE_SCOPE")
    expected = os.environ.get("RF_TOOL_ARCHIVE_SHA256")
    try:
        if (scope is None) != (limit is None):
            raise ValueError("Configure both RF_TOOL_WRITE_SCOPE and RF_TOOL_SOLVE_BUDGET")
        if scope is not None and (not re.fullmatch(ID, scope) or not re.fullmatch(r"[0-9]{1,9}", limit)):
            raise ValueError("Write scope must be a short ASCII ID and the solve budget a nonnegative decimal integer")
        if (file is None) != (expected is None):
            raise ValueError("Configure both RF_TOOL_ARCHIVE_SCOPE and RF_TOOL_ARCHIVE_SHA256")
        read = calibration = None
        digest = ""
        if file is not None:
            raw = Path(file).read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            if digest != expected.lower():
                raise ValueError("Archive scope does not match its pinned SHA-256")
            manifest = json.loads(raw, object_pairs_hook=unique_object)
            if not isinstance(manifest, dict) or set(manifest) != {"readable_runs", "calibration_runs"}:
                raise ValueError("Archive scope must list readable_runs and calibration_runs")
            for entries in manifest.values():
                if (not isinstance(entries, list)
                        or any(not isinstance(v, str) or not re.fullmatch(rf"(?:(?:wilkinson(?:_1to4)?|rat_race):)?{ID}", v) for v in entries)
                        or len(entries) != len(set(entries))):
                    raise ValueError("Archive scope must use arrays of distinct run IDs")
            read = frozenset(manifest["readable_runs"])
            calibration = frozenset(manifest["calibration_runs"])
            if not calibration <= read or any(":" in run_id for run_id in calibration):
                raise ValueError("Calibration runs must be readable branchline run IDs")
    except OSError as exc:
        raise ToolError("INVALID_POLICY", "Cannot read the host archive scope") from exc
    except ValueError as exc:
        raise ToolError("INVALID_POLICY", str(exc)) from exc
    return ToolPolicy(scope, int(limit or 0), read, calibration, digest, read_only)
