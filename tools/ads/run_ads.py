"""ADS 单次仿真 CLI（调试用）。

与 Agent 闭环共用 tools.ads.ads_env，不复制任何几何或求解逻辑。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.ads.ads_env import run_ads
from tools.ads.ads_metrics import evaluate_wilkinson


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parameters-json", type=Path, required=True,
                        help="参数 JSON；缺省键由 design.default_params 补齐")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--metrics", action="store_true", help="用独立指标实现评一次")
    parser.add_argument("--task", type=Path, default=None, help="任务卡路径（默认冻结卡）")
    args = parser.parse_args()

    params = json.loads(args.parameters_json.read_text(encoding="utf-8"))
    result = run_ads(params, args.output_dir)

    summary = {
        "status": result.get("status"),
        "reason": result.get("reason"),
        "point_count": result.get("point_count"),
        "port_names": result.get("port_names"),
        "elapsed_s": result.get("elapsed_s"),
        "artifacts": result.get("artifacts"),
    }
    if args.metrics and result.get("status") == "VALID":
        task = json.loads(args.task.read_text(encoding="utf-8")) if args.task else None
        metrics = evaluate_wilkinson(result["points"], task)
        summary["metrics"] = {
            key: {"value": m.get("value"), "limit": m.get("limit"),
                  "passed": m.get("passed"), "role": m.get("role")}
            for key, m in metrics["metrics"].items()
        }
        summary["nulls"] = metrics.get("nulls")
        summary["center_snapshot"] = metrics.get("center_snapshot")
        summary["metric_status"] = metrics.get("status")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if result.get("status") == "VALID" else 2


if __name__ == "__main__":
    raise SystemExit(main())
