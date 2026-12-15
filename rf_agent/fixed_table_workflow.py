"""Read the explicit workflow closure for the registered fixed-table campaign."""
import json
from pathlib import Path


def workflow_closed(queue, state=None):
    queue = Path(queue)
    if state is None:
        if not queue.is_file():
            return False
        state = json.loads(queue.read_bytes())
    if state.get("state") != "closed_by_workflow_change":
        return False
    record = queue.with_name("fixed_table_dispatch_closed.json")
    if Path(state.get("workflow_record", "")).resolve() != record.resolve() or not record.is_file():
        return False
    close = json.loads(record.read_bytes())
    protocol = json.loads(queue.with_name("protocol.json").read_bytes())["settings"]
    return (close.get("state") == "closed_by_workflow_change"
            and close.get("table_sha256") == protocol["pins"][protocol["table"]])
