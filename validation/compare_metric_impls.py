#!/usr/bin/env python3
"""比较主评测器与独立 Touchstone 复核器的逐指标结果。

主评测器：``src/emdesignarena/metrics.py``（只在这个比较脚本中调用）。
独立复核器：``validation/independent_sparam_checker.py`` 的输出 JSON（不导入主评测器）。

输出：``validation/metric_comparison.csv``
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from emdesignarena.metrics import evaluate_task  # noqa: E402
from emdesignarena.touchstone import read_touchstone  # noqa: E402

RUNS = ROOT / "runs" / "hfss_baselines_v011"
TASKS = ROOT / "benchmarks" / "tasks"

ARTIFACTS = {
    "divider_3p5_wilkinson": ("wilkinson_3p5", "divider_3p5_baseline.s3p"),
    "coupler_3p5_branchline": ("branchline_3p5_protocol_v1", "coupler_3p5_baseline.s4p"),
    "filter_3p5_3rd_order_bpf": ("bpf_3p5_protocol_v1", "filter_3p5_baseline.s2p"),
    "phase_shifter_3p5_reflective": ("rtps_3p5", None),
}
PHASE_STATES = {
    "state_0": "phase_shifter_3p5_state_0.s2p",
    "state_1": "phase_shifter_3p5_state_1.s2p",
    "state_2": "phase_shifter_3p5_state_2.s2p",
}


def load_task(task_id: str) -> dict:
    return json.loads((TASKS / f"{task_id}.json").read_text(encoding="utf-8"))


def load_reference_data(task: dict):
    task_id = task["task_id"]
    subdir, filename = ARTIFACTS[task_id]
    run_dir = RUNS / subdir
    if task["device"] == "phase_shifter":
        return {
            name: read_touchstone(str(run_dir / fname), ports=2)
            for name, fname in PHASE_STATES.items()
        }
    return read_touchstone(str(run_dir / filename), ports=task["ports"])


def numeric_diff(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return None, None, (bool(a) is bool(b))
    if a is None or b is None:
        return None, None, a is None and b is None
    try:
        fa, fb = float(a), float(b)
    except (TypeError, ValueError):
        return None, None, a == b
    diff = abs(fa - fb)
    rel = diff / max(abs(fa), abs(fb), 1e-15)
    return diff, rel, (diff <= 1e-6 or rel <= 1e-9)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--independent", type=Path, default=ROOT / "validation" / "independent_metrics.json"
    )
    parser.add_argument(
        "--out", type=Path, default=ROOT / "validation" / "metric_comparison.csv"
    )
    args = parser.parse_args()

    independent = json.loads(args.independent.read_text(encoding="utf-8"))
    rows = []
    for task_id in ARTIFACTS:
        task = load_task(task_id)
        try:
            data = load_reference_data(task)
            reference = evaluate_task(task, data).to_dict()
            ref_metrics = {
                item["metric"]: item for item in reference.get("metrics", [])
            }
            error = ""
        except Exception as exc:
            reference = {"status": "INVALID", "metrics": []}
            ref_metrics = {}
            error = f"{type(exc).__name__}: {exc}"

        indep = independent["datasets"].get(task_id, {})
        indep_metrics = indep.get("metrics", {})
        all_names = sorted(set(ref_metrics) | set(indep_metrics))
        for name in all_names:
            ref_item = ref_metrics.get(name, {})
            ind_item = indep_metrics.get(name, {})
            ref_value = ref_item.get("value")
            ind_value = ind_item.get("value")
            diff, rel, value_match = numeric_diff(ref_value, ind_value)
            status_match = ref_item.get("status") == ind_item.get("status")
            note = ""
            if not ref_item:
                note = "missing_in_reference"
            elif not ind_item:
                note = "missing_in_independent"
            elif not value_match:
                note = "value_mismatch"
            elif not status_match:
                note = "status_mismatch"
            rows.append(
                {
                    "task_id": task_id,
                    "metric": name,
                    "reference_value": ref_value,
                    "independent_value": ind_value,
                    "abs_diff": "" if diff is None else f"{diff:.12g}",
                    "rel_diff": "" if rel is None else f"{rel:.12g}",
                    "reference_status": ref_item.get("status", ""),
                    "independent_status": ind_item.get("status", ""),
                    "status_match": status_match,
                    "value_match": value_match,
                    "note": note,
                }
            )
        rows.append(
            {
                "task_id": task_id,
                "metric": "__task_status__",
                "reference_value": reference.get("status"),
                "independent_value": indep.get("status"),
                "abs_diff": "",
                "rel_diff": "",
                "reference_status": reference.get("status"),
                "independent_status": indep.get("status"),
                "status_match": reference.get("status") == indep.get("status"),
                "value_match": reference.get("status") == indep.get("status"),
                "note": error,
            }
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    mismatches = [r for r in rows if not r["status_match"] or not r["value_match"]]
    print(f"wrote {args.out} ({len(rows)} rows)")
    print(f"mismatches: {len(mismatches)}")
    for row in mismatches:
        print(
            f"  {row['task_id']} {row['metric']}: "
            f"ref={row['reference_value']} ({row['reference_status']}) "
            f"indep={row['independent_value']} ({row['independent_status']}) "
            f"{row['note']}"
        )
    return 1 if mismatches else 0


if __name__ == "__main__":
    raise SystemExit(main())
