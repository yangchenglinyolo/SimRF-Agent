"""把 hub/papers/MANIFEST.json 渲染成按元器件分组的 INDEX.md。"""

from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "papers"
MANIFEST = ROOT / "MANIFEST.json"
OUT = ROOT / "INDEX.md"

ORDER = ["filters", "couplers", "phase-shifters", "power-dividers"]
LABEL = {
    "filters": "滤波器",
    "couplers": "电桥 / 耦合器",
    "phase-shifters": "移相器",
    "power-dividers": "功分器",
}


def fmt_license(url: str) -> str:
    # https://creativecommons.org/licenses/by-nc-nd/4.0/ -> CC BY-NC-ND 4.0
    import re
    m = re.search(r"creativecommons\.org/licenses/([a-z-]+)/([\d.]+)", url)
    if not m:
        return url
    return "CC " + m.group(1).upper() + " " + m.group(2)


def fmt(p: dict) -> str:
    flags = ("实测" if p["has_measured"] else "—") + "/" + ("仿真" if p["has_simulated"] else "—")
    lic = fmt_license(p["license"])
    pdf = p["pdf"]
    if pdf.startswith("papers/"):
        pdf = pdf[len("papers/"):]
    return (f"| {p['year'] or ''} | [{p['title']}](https://doi.org/{p['doi']}) | {p['venue']} | "
            f"{flags} | {lic} | [{Path(pdf).name}]({pdf}) |")


def main() -> int:
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    groups: OrderedDict[str, list[dict]] = OrderedDict((k, []) for k in ORDER)
    for p in data["papers"]:
        groups.setdefault(p["category"], []).append(p)

    lines = ["# 论文索引（按元器件）", ""]
    lines.append("只收录 Crossref 元数据里带 CC 许可证的开放获取论文；"
                 "`实测/仿真` 表示 PDF 正文中是否出现对应关键词，不代表数值一定完整。")
    lines.append("指标句摘录在 `MANIFEST.json` 的 `metric_snippets` 字段，阈值汇总见 `../standards/RF_COMPONENT_SPECS.md`。")
    lines.append("")
    for cat in ORDER:
        papers = sorted(groups.get(cat, []), key=lambda x: (x.get("year") or 0), reverse=True)
        lines.append(f"## {LABEL.get(cat, cat)}（{len(papers)} 篇）")
        lines.append("")
        if not papers:
            lines.append("_暂无_")
            lines.append("")
            continue
        lines.append("| 年份 | 标题 | 期刊 | 实测/仿真 | 许可 | PDF |")
        lines.append("|---|---|---|---|---|---|")
        lines.extend(fmt(p) for p in papers)
        lines.append("")
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUT} ({sum(len(v) for v in groups.values())} papers)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
