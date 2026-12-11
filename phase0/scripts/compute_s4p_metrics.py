#!/usr/bin/env python3
"""Compute the frozen Stage 0 coupler metrics directly from an HFSS S4P."""
from __future__ import annotations

import argparse
import cmath
import json
import math
from pathlib import Path


GHZ_SCALE = {"HZ": 1e-9, "KHZ": 1e-6, "MHZ": 1e-3, "GHZ": 1.0}


def parse_options(line: str) -> tuple[float, str]:
    """Apply Touchstone v1 defaults and reject unsupported or conflicting options."""
    fields = iter(line[1:].upper().split())
    scale, fmt = 1.0, "MA"
    seen = set()
    for field in fields:
        if field in GHZ_SCALE:
            key, scale = "unit", GHZ_SCALE[field]
        elif field in {"MA", "DB", "RI"}:
            key, fmt = "format", field
        elif field == "S":
            key = "parameter"
        elif field == "R":
            key = "impedance"
            if float(next(fields, "nan")) != 50.0:
                raise ValueError("Stage 0 requires 50 ohm S parameters")
        else:
            raise ValueError(f"unsupported Touchstone option: {field}")
        if key in seen:
            raise ValueError(f"duplicate Touchstone option: {key}")
        seen.add(key)
    return scale, fmt


def parse_s4p(path: Path) -> tuple[list[float], list[list[list[complex]]], str]:
    options = None
    tokens: list[str] = []
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.split("!", 1)[0].strip()
        if not line:
            continue
        if line.startswith("#"):
            if options is not None or tokens:
                raise ValueError("Touchstone requires a single option line before data")
            options = parse_options(line)
            continue
        tokens.extend(line.split())
    if options is None:
        raise ValueError("missing Touchstone option line")
    scale, fmt = options
    width = 1 + 2 * 16
    values = [float(token) for token in tokens]
    if not all(math.isfinite(value) for value in values):
        raise ValueError("non-finite frequency or S parameter")
    if len(values) % width:
        raise ValueError("incomplete S4P record")
    freqs: list[float] = []
    matrices: list[list[list[complex]]] = []
    for offset in range(0, len(values), width):
        row = values[offset : offset + width]
        if row[0] < 0:
            raise ValueError("negative Touchstone frequency")
        freqs.append(row[0] * scale)
        matrix = [[0j for _ in range(4)] for _ in range(4)]
        for index in range(16):
            a, b = row[1 + 2 * index : 3 + 2 * index]
            if fmt == "MA":
                if a < 0:
                    raise ValueError("negative MA magnitude")
                value = cmath.rect(a, math.radians(b))
            elif fmt == "DB":
                try:
                    value = cmath.rect(10 ** (a / 20), math.radians(b))
                except OverflowError as exc:
                    raise ValueError("DB magnitude exceeds floating point range") from exc
            else:
                value = complex(a, b)
            if not math.isfinite(math.hypot(value.real, value.imag)):
                raise ValueError("S parameter magnitude exceeds floating point range")
            matrix[index // 4][index % 4] = value
        matrices.append(matrix)
    if not freqs or any(b <= a for a, b in zip(freqs, freqs[1:])):
        raise ValueError("S4P frequencies must be strictly increasing")
    return freqs, matrices, fmt


def db(value: complex) -> float:
    magnitude = abs(value)
    return -300.0 if magnitude <= 0 else 20.0 * math.log10(magnitude)


def wrap180(value: float) -> float:
    return (value + 180.0) % 360.0 - 180.0


def evaluate(path: Path, band: tuple[float, float] = (3.1, 3.9)) -> dict:
    low, high = band
    if not (math.isfinite(low) and math.isfinite(high) and 0 <= low < high):
        raise ValueError("invalid target frequency band")
    freqs, matrices, fmt = parse_s4p(path)
    # Allow only rounding from Hz-to-GHz conversion at the two requested edges.
    start = low - 4 * math.ulp(low)
    stop = high + 4 * math.ulp(high)
    selected = [(f, m) for f, m in zip(freqs, matrices) if start <= f <= stop]
    if len(selected) < 5:
        raise ValueError("target band has fewer than five S4P points")
    if selected[0][0] > low + 4 * math.ulp(low) or selected[-1][0] < high - 4 * math.ulp(high):
        raise ValueError("missing S4P samples at the target band edges")
    target_coupling = 20.0 * math.log10(1.0 / math.sqrt(2.0))
    samples = []
    for frequency, matrix in selected:
        s11, s21, s31, s41 = matrix[0][0], matrix[1][0], matrix[2][0], matrix[3][0]
        s23 = matrix[1][2]
        if s21 == 0 or s31 == 0:
            raise ValueError(f"undefined output phase at {frequency} GHz (zero S21 or S31)")
        ratio = s21 / s31
        if ratio == 0 or not math.isfinite(math.hypot(ratio.real, ratio.imag)):
            raise ValueError(f"S21/S31 outside floating point range at {frequency} GHz")
        phase_difference = math.degrees(cmath.phase(ratio))
        samples.append({
            "frequency_ghz": frequency,
            "return_loss_db": -db(s11),
            "coupling_error_db": abs(db(s21) - target_coupling),
            "isolation_db": min(-db(s41), -db(s23)),
            "amplitude_imbalance_db": abs(db(ratio)),
            "phase_imbalance_deg": abs(wrap180(phase_difference) - 90.0),
        })
    definitions = {
        "return_loss_db": ("gte", 10.0, "dB"),
        "coupling_error_db": ("lte", 1.0, "dB"),
        "isolation_db": ("gte", 15.0, "dB"),
        "amplitude_imbalance_db": ("lte", 1.0, "dB"),
        "phase_imbalance_deg": ("lte", 10.0, "deg"),
    }
    metrics = []
    violation_sum = 0.0
    for name, (direction, threshold, unit) in definitions.items():
        if direction == "gte":
            point = min(samples, key=lambda item: item[name])
            value = point[name]
            violation = max(0.0, threshold - value)
        else:
            point = max(samples, key=lambda item: item[name])
            value = point[name]
            violation = max(0.0, value - threshold)
        violation_sum += violation / max(abs(threshold), 1.0)
        metrics.append({
            "metric": name,
            "worst_value": value,
            "worst_frequency_ghz": point["frequency_ghz"],
            "threshold": threshold,
            "unit": unit,
            "passed": violation <= 1e-12,
            "violation": violation,
        })
    return {
        "source_path": str(path).replace("\\", "/"),
        "format": fmt,
        "frequency_range_ghz": [freqs[0], freqs[-1]],
        "frequency_points": len(freqs),
        "evaluation_band_ghz": list(band),
        "metrics": metrics,
        "all_constraints_passed": all(item["passed"] for item in metrics),
        "pvs": math.exp(-violation_sum),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("s4p", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        result = evaluate(args.s4p)
        exit_code = 0
    except (ValueError, OSError) as exc:
        result = {"status": "INVALID", "source_path": args.s4p.as_posix(), "message": str(exc)}
        exit_code = 1
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    if exit_code:
        raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
