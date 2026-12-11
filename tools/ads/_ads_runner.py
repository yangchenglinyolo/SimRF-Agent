"""在 ADS 自带 Python 中运行 netlist，并把 dataset 转成 JSON。

主项目 Python 没有 keysight 包，因此必须由 ADS Python 子进程执行本脚本。
输入一个 JSON spec，输出 ``result.json``；失败时写 ERROR 而不是伪造数据。
"""

from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path


def _newest_dataset(output_dir: Path, started: float) -> Path:
    files = sorted((p for p in output_dir.rglob("*.ds") if p.stat().st_mtime >= started), key=lambda p: p.stat().st_mtime, reverse=True)
    if not files:
        raise RuntimeError(f"ADS 未生成 dataset: {output_dir}")
    return files[0]


def main() -> int:
    spec_path = Path(sys.argv[1])
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    out_dir = Path(spec["output_dir"])
    result_path = Path(spec["result_path"])
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    payload: dict = {
        "status": "ERROR",
        "ads_python": sys.version,
        "netlist_path": spec["netlist_path"],
        "output_dir": str(out_dir),
    }
    try:
        from keysight.ads.dataset import open_dataset_for_reading
        from keysight.edatoolbox.ads import CircuitSimulator

        netlist = Path(spec["netlist_path"]).read_text(encoding="utf-8")
        CircuitSimulator().run_netlist(netlist=netlist, output_dir=str(out_dir))
        dataset = _newest_dataset(out_dir, started)

        ds = open_dataset_for_reading(str(dataset))
        blocks = list(ds.keys())
        preferred = spec.get("dataset_block", "SP1.SP")
        if preferred not in blocks:
            raise RuntimeError(f"缺少指定 dataset block {preferred}; available={blocks}")
        block = preferred
        frame = ds.get(block).to_dataframe()

        freq_ghz = [float(f) / 1e9 for f in frame.index]
        ports = int(spec.get("ports", 3))
        s_params: list[list[list[list[float]]]] = []
        for i in range(1, ports + 1):
            row = []
            for j in range(1, ports + 1):
                column = frame[f"S[{i},{j}]"].to_numpy()
                row.append([[float(z.real), float(z.imag)] for z in column])
            s_params.append(row)

        port_names = []
        for i in range(1, ports + 1):
            key = f"PortName[{i}]"
            port_names.append(str(frame[key].iloc[0]) if key in frame.columns else f"P{i}")
        port_z = []
        for i in range(1, ports + 1):
            key = f"PortZ[{i}]"
            port_z.append(float(frame[key].iloc[0].real) if key in frame.columns else 50.0)

        payload.update({
            "status": "OK",
            "dataset_path": str(dataset),
            "dataset_block": block,
            "freq_GHz": freq_ghz,
            "s": s_params,
            "port_names": port_names,
            "port_z_ohm": port_z,
            "point_count": len(freq_ghz),
        })
    except Exception as exc:  # 保留完整栈，方便判断是语法、许可还是解析问题
        payload["error"] = f"{type(exc).__name__}: {exc}"
        payload["traceback"] = traceback.format_exc()
        result_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"ADS RUN FAILED: {payload['error']}", file=sys.stderr)
        return 1

    payload["elapsed_s"] = round(time.time() - started, 3)
    result_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"ADS OK: {payload['point_count']} points -> {payload['dataset_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
