"""最小 Touchstone (``.sNp``) 解析器。

只实现评测需要的子集：
- 选项行 ``# GHZ S MA R 50`` / ``DB`` / ``RI``；
- 频率单位 HZ / KHZ / MHZ / GHZ；
- S 参数按 Touchstone 的列优先顺序排列：
  二端口为 S11, S21, S12, S22；三端口及以上按行排列。

不支持 Y/Z/G/H 参数、噪声参数和混合模式；遇到这些直接报错，
避免把错误数据静默送进指标提取器。
"""

from __future__ import annotations

import cmath
import math
import re
from pathlib import Path

from .metrics import Dataset, MetricError, SPoint


_FREQ_SCALE = {"HZ": 1e-9, "KHZ": 1e-6, "MHZ": 1e-3, "GHZ": 1.0}


def _ports_from_name(name: str) -> int | None:
    match = re.search(r"\.s(\d+)p$", name, re.IGNORECASE)
    if not match:
        return None
    ports = int(match.group(1))
    if ports < 1:
        raise MetricError("touchstone_invalid_port_count", f"端口数非法: {ports}")
    return ports


def _load_text(source: str) -> tuple[str, int | None]:
    """接受文件路径或直接文本；返回 (文本, 从扩展名推断的端口数)。"""
    if "\n" in source or "\r" in source:
        return source, None
    path = Path(source)
    if path.exists():
        return path.read_text(encoding="utf-8", errors="replace"), _ports_from_name(path.name)
    return source, None


def _parse_option(line: str) -> dict:
    tokens = line.lstrip("#").split()
    option = {
        "unit": "GHZ",
        "parameter": "S",
        "format": "MA",
        "resistance": 50.0,
    }
    i = 0
    while i < len(tokens):
        token = tokens[i].upper()
        if token in _FREQ_SCALE:
            option["unit"] = token
        elif token in {"S", "Y", "Z", "G", "H"}:
            option["parameter"] = token
        elif token in {"MA", "DB", "RI"}:
            option["format"] = token
        elif token == "R" and i + 1 < len(tokens):
            try:
                option["resistance"] = float(tokens[i + 1])
            except ValueError as exc:
                raise MetricError("touchstone_invalid_resistance", "参考阻抗必须为数值") from exc
            i += 1
        else:
            raise MetricError("touchstone_unknown_option", f"不支持的选项: {token}")
        i += 1
    if option["parameter"] != "S":
        raise MetricError(
            "touchstone_unsupported_parameter",
            f"只支持 S 参数，当前为 {option['parameter']}",
        )
    if option["format"] not in {"MA", "DB", "RI"}:
        raise MetricError(
            "touchstone_unsupported_format",
            f"不支持的 Touchstone 格式: {option['format']}",
        )
    if not math.isfinite(option["resistance"]) or option["resistance"] != 50.0:
        raise MetricError("touchstone_reference_impedance", "当前评测只支持 50 ohm，其他阻抗须先重归一化")
    return option


def _to_complex(a: float, b: float, fmt: str) -> complex:
    if fmt == "MA":
        return cmath.rect(a, math.radians(b))
    if fmt == "DB":
        return cmath.rect(10.0 ** (a / 20.0), math.radians(b))
    if fmt == "RI":
        return complex(a, b)
    raise MetricError("touchstone_unsupported_format", f"不支持的格式: {fmt}")


def read_touchstone(source: str, ports: int | None = None) -> Dataset:
    """读取 Touchstone 文本/文件并返回 ``Dataset``。

    ``ports`` 未给出时从 ``.sNp`` 扩展名推断；直接传文本时必须显式给出。
    """
    text, inferred_ports = _load_text(source)
    ports = inferred_ports if ports is None else ports
    if isinstance(ports, bool) or (ports is not None and (not isinstance(ports, int) or ports < 1)):
        raise MetricError("touchstone_invalid_port_count", "ports 必须为正整数")
    if inferred_ports is not None and ports != inferred_ports:
        raise MetricError("touchstone_port_count_mismatch", "ports 与文件扩展名不一致")
    if ports is None:
        raise MetricError(
            "touchstone_unknown_port_count",
            "无法从文件名推断端口数，请显式传入 ports",
        )

    option = {
        "unit": "GHZ",
        "parameter": "S",
        "format": "MA",
        "resistance": 50.0,
    }
    data_tokens: list[str] = []
    for raw in text.splitlines():
        line = raw.split("!", 1)[0].strip()
        if not line:
            continue
        if line.startswith("#"):
            option = _parse_option(line)
            continue
        if line.startswith("["):
            raise MetricError("touchstone_unsupported_version", "暂不支持 Touchstone 2.x 关键字")
        data_tokens.extend(line.split())

    if not data_tokens:
        raise MetricError("touchstone_no_data", "Touchstone 中没有数据行")

    try:
        numbers = [float(token) for token in data_tokens]
    except ValueError as exc:
        raise MetricError("touchstone_non_numeric", f"Touchstone 数据含非数字: {exc}")

    if not all(math.isfinite(v) for v in numbers):
        raise MetricError("touchstone_non_finite", "Touchstone 含 NaN/Inf")
    per_point = 1 + 2 * ports * ports
    if len(numbers) % per_point != 0:
        raise MetricError(
            "touchstone_incomplete_record",
            f"数据点不完整：{len(numbers)} 个数值不能被每条 {per_point} 个整除",
        )

    scale = _FREQ_SCALE[option["unit"]]
    points: list[SPoint] = []
    for offset in range(0, len(numbers), per_point):
        record = numbers[offset : offset + per_point]
        freq_ghz = record[0] * scale
        pairs = record[1:]
        matrix = [[0j for _ in range(ports)] for _ in range(ports)]
        # Touchstone 1.x: 仅二端口使用列优先；N>=3 按行。
        for col in range(ports):
            for row in range(ports):
                idx = 2 * (col * ports + row if ports == 2 else row * ports + col)
                matrix[row][col] = _to_complex(pairs[idx], pairs[idx + 1], option["format"])
        points.append(
            SPoint(
                freq_ghz=freq_ghz,
                s=tuple(tuple(row) for row in matrix),
            )
        )

    if not points:
        raise MetricError("touchstone_no_data", "Touchstone 没有解析出任何频点")
    for a, b in zip(points, points[1:]):
        if b.freq_ghz <= a.freq_ghz:
            raise MetricError(
                "touchstone_frequency_not_monotonic",
                f"Touchstone 频率未严格递增: {a.freq_ghz} -> {b.freq_ghz}",
            )
    return Dataset(points=points, ports=ports, state="nominal", source="touchstone")
