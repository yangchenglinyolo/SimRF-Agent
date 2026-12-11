"""Portable defaults; environment variables override per-machine solver paths."""
import os
import tempfile
from pathlib import Path


def work_root():
    return Path(os.environ.get("RFDESIGNBENCH_WORK_ROOT",str(Path(tempfile.gettempdir())/"RFDesignBench")))
