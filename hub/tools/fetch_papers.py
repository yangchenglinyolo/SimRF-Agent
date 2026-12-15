"""按“四类基础器件”抓取开放获取论文（Crossref 检索 + CC 许可证校验 + PDF 直链下载）。

对应文档里的任务矩阵：滤波器 / 电桥与耦合器 / 移相器 / 功分器。
只下载 Crossref 元数据里明确标注 CC 许可证的版本；每篇记录实测/仿真关键词是否出现，
并把含指标的句子摘到 MANIFEST，供人工核对与制定阈值。

用法：
    python hub/tools/fetch_papers.py                # 全部类别
    python hub/tools/fetch_papers.py filters        # 只跑某一类
幂等：已存在且通过 PDF 校验的文件会跳过。
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "papers"
UA = "EMDesignArena/0.1 (research archive; mailto:local@example.com)"
CROSSREF = "https://api.crossref.org/works"

CATEGORIES = {
    "filters": {
        "label": "滤波器",
        "queries": [
            "microstrip bandpass filter measured simulated",
            "substrate integrated waveguide bandpass filter measured",
            "millimeter wave bandpass filter 5G",
            "hairpin bandpass filter measured",
            "wideband bandpass filter measured",
            "bandpass filter fabricated measured 2.4 GHz",
            "filter measured S21 S11 microstrip",
            "dual-band bandpass filter measured",
            "tunable bandpass filter varactor measured",
            "bandpass filter substrate integrated waveguide measured",
            "compact bandpass filter defected ground measured",
            "bandpass filter millimeter wave measured fabricated",
            "wideband bandpass filter 5G measured",
        ],
        "title_terms": ["filter", "diplexer", "duplexer"],
        "target": 10,
    },
    "couplers": {
        "label": "电桥/耦合器",
        "queries": [
            "branch-line coupler measured simulated",
            "microstrip directional coupler measured",
            "wideband hybrid coupler measured",
            "coupled line coupler measured",
            "Lange coupler measured",
            "quadrature hybrid coupler measured",
            "rat-race coupler measured",
            "directional coupler substrate integrated waveguide measured",
            "3 dB coupler 5G measured",
            "coupler phase balance measured",
            "butler matrix coupler measured",
            "tight coupling directional coupler measured",
        ],
        "title_terms": ["coupler", "hybrid", "butler"],
        "target": 10,
    },
    "phase-shifters": {
        "label": "移相器",
        "queries": [
            "microstrip phase shifter measured simulated",
            "switched-line phase shifter measured",
            "reflection-type phase shifter measured",
            "phase shifter measured phase error",
            "6-bit phase shifter measured",
            "loaded-line phase shifter measured",
            "reflective phase shifter varactor measured",
            "phase shifter 5G millimeter wave measured",
            "liquid crystal phase shifter measured",
            "switchable phase shifter measured",
            "phase shifter insertion loss phase error measured",
            "3-bit phase shifter measured",
        ],
        "title_terms": ["phase shifter", "phaser", "phase-shifting"],
        "target": 10,
    },
    "power-dividers": {
        "label": "功分器",
        "queries": [
            "Wilkinson power divider measured simulated",
            "Gysel power divider measured",
            "filtering power divider measured",
            "unequal power divider measured",
            "dual-band power divider measured",
            "broadband power divider measured microstrip",
            "power divider isolation measured",
            "compact Wilkinson power divider fabricated",
        ],
        "title_terms": ["power divider", "splitter", "combiner"],
        "target": 10,
    },
}

# MDPI 的 PDF 直链走 mdpi-res.com；mdpi.com/.../pdf 直接请求会 403。
# 路径规则：{slug}-{volume}-{article:05d}，例如 micromachines-15-00142。
ISSN_SLUG = {
    "2072-666X": "micromachines",
    "2079-9292": "electronics",
    "1424-8220": "sensors",
    "2076-3417": "applsci",
    "2304-6732": "photonics",
    "2227-7080": "technologies",
    "2673-4001": "telecom",
    "1996-1944": "materials",
    "2073-4352": "crystals",
    "2073-8994": "symmetry",
    "2075-1702": "machines",
    "2076-0825": "actuators",
    "2079-6374": "biosensors",
    "2227-9040": "chemosensors",
    "1996-1073": "energies",
}
VENUE_SLUG = {
    "micromachines": "micromachines", "electronics": "electronics", "sensors": "sensors",
    "applied sciences": "applsci", "photonics": "photonics", "technologies": "technologies",
    "telecom": "telecom", "materials": "materials", "crystals": "crystals",
    "symmetry": "symmetry", "machines": "machines", "actuators": "actuators",
    "biosensors": "biosensors", "chemosensors": "chemosensors", "energies": "energies",
}

METRIC_RE = re.compile(
    r"(insertion loss|return loss|isolation|amplitude imbalance|phase imbalance|"
    r"phase error|phase shift|bandwidth|fractional bandwidth|rejection|ripple|directivity|"
    r"coupling|VSWR|group delay|power handling|S11|S21|S31|S41)",
    re.I,
)


def _get_json(url: str, tries: int = 4, backoff: float = 5.0) -> dict | None:
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=45) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code in (429, 503):
                time.sleep(backoff * (i + 1))
                continue
            return None
        except Exception:
            time.sleep(2)
    return None


def crossref(term: str, rows: int = 40) -> list[dict]:
    url = (f"{CROSSREF}?query.bibliographic={urllib.parse.quote(term)}"
           "&filter=type:journal-article,from-pub-date:2016-01-01"
           f"&rows={rows}&select=DOI,title,container-title,issued,license,link")
    d = _get_json(url)
    return d["message"]["items"] if d else []


def mdpi_res_url(pdf_url: str, venue: str) -> str | None:
    m = re.search(r"mdpi\.com/([^/]+)/(\d+)/(\d+)/(\d+)/pdf", pdf_url or "")
    if not m:
        return None
    issn, vol, _issue, art = m.groups()
    slug = ISSN_SLUG.get(issn.upper()) or VENUE_SLUG.get((venue or "").strip().lower())
    if not slug:
        return None
    version = re.search(r"version=(\d+)", pdf_url)
    base = f"{slug}-{vol}-{int(art):05d}"
    suffix = f"?version={version.group(1)}" if version else ""
    return f"https://mdpi-res.com/d_attachment/{slug}/{base}/article_deploy/{base}.pdf{suffix}"


def resolve_pdf(item: dict) -> str | None:
    """从 Crossref link 里挑一个可直接下载的 PDF 地址。"""
    venue = (item.get("container-title") or [""])[0]
    for link in item.get("link", []):
        url = link.get("URL", "")
        if not url:
            continue
        if "mdpi.com" in url:
            resolved = mdpi_res_url(url, venue)
            if resolved:
                return resolved
        if re.search(r"\.pdf(\?.*)?$", url, re.I):
            if "api.elsevier.com" in url or "xplorestaging.ieee.org" in url:
                continue  # 付费墙/暂存域名，跳过
            return url
    return None


def cc_license(item: dict) -> str | None:
    for lic in item.get("license", []):
        url = lic.get("URL", "")
        if "creativecommons.org" in url:
            return url
    return None


def _safe_unlink(path: Path) -> None:
    """Windows 上杀毒/索引可能短暂占用文件，删不掉就留到下次覆盖。"""
    for _ in range(3):
        try:
            path.unlink(missing_ok=True)
            return
        except OSError:
            time.sleep(0.5)


def download(url: str, dest: Path) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    curl = ["curl", "-sL", "--max-time", "120", "-A",
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64)", "-o", str(tmp), url]
    try:
        subprocess.run(curl, check=False, timeout=180)
    except Exception:
        return False
    if not tmp.exists() or tmp.stat().st_size < 50_000:
        _safe_unlink(tmp)
        return False
    with tmp.open("rb") as f:
        if f.read(5) != b"%PDF-":
            _safe_unlink(tmp)
            return False
    tmp.replace(dest)
    return True


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pdf_signals(path: Path) -> tuple[bool, bool, int, list[str]]:
    """返回 (是否提到实测, 是否提到仿真, 页数, 含数值的指标句摘录)。"""
    try:
        from pypdf import PdfReader
    except Exception:
        return False, False, 0, []
    try:
        reader = PdfReader(str(path))
        pages = len(reader.pages)
        text = "\n".join((reader.pages[i].extract_text() or "") for i in range(min(pages, 14)))
    except Exception:
        return False, False, 0, []
    measured = bool(re.search(r"\bmeasur|\bexperiment|\bfabricat", text, re.I))
    simulated = bool(re.search(r"\bsimulat", text, re.I))
    hits: list[str] = []
    for s in re.split(r"(?<=[.!?])\s+|\n", text):
        s = " ".join(s.split())
        if not (40 <= len(s) <= 400) or not re.search(r"\d", s):
            continue
        # 指标术语句，或“实测/仿真 + 数值单位”句，都收进来；后续人工核对。
        signal = re.search(r"\b(measur|simulat)", s, re.I) and re.search(
            r"\d+(\.\d+)?\s*(dB|°|deg|%|GHz|dBm|Ω|ohm)", s, re.I)
        if METRIC_RE.search(s) or signal:
            hits.append(s)
        if len(hits) >= 60:
            break
    return measured, simulated, pages, hits


def main(argv: list[str]) -> int:
    # Windows 控制台默认 GBK，论文标题里常有细空格/希腊字母，直接 print 会崩。
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    only = set(argv[1:]) or set(CATEGORIES)
    manifest_path = ROOT / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"papers": []}

    for cat, cfg in CATEGORIES.items():
        if cat not in only:
            continue
        outdir = ROOT / cat
        got = sum(1 for p in manifest["papers"] if p["category"] == cat)
        print(f"\n== {cat} ({cfg['label']}) 已有 {got}/{cfg['target']}", flush=True)
        if got >= cfg["target"]:
            continue

        seen: set[str] = set()
        for term in cfg["queries"]:
            if got >= cfg["target"]:
                break
            print(f"-- 检索: {term}", flush=True)
            for item in crossref(term):
                if got >= cfg["target"]:
                    break
                doi = (item.get("DOI") or "").lower()
                title = (item.get("title") or [""])[0]
                if not doi or doi in seen:
                    continue
                seen.add(doi)
                if not any(t in title.lower() for t in cfg["title_terms"]):
                    continue
                if "withdrawn" in title.lower():
                    continue
                lic = cc_license(item)
                if not lic:
                    continue
                pdf_url = resolve_pdf(item)
                if not pdf_url:
                    continue
                fname = re.sub(r"[^A-Za-z0-9._-]+", "_", doi.replace("/", "_"))[:120] + ".pdf"
                dest = outdir / fname
                already = any(p["category"] == cat and p["doi"].lower() == doi for p in manifest["papers"])
                if already and dest.exists():
                    continue  # 已归档，不计入本轮新增
                if not dest.exists() or dest.stat().st_size < 50_000:
                    print(f"   下载 {doi} :: {title[:70]}", flush=True)
                    if not download(pdf_url, dest):
                        print("   失败/非 PDF，跳过", flush=True)
                        continue
                measured, simulated, pages, hits = pdf_signals(dest)
                if not (measured and simulated):
                    # 任务要求“实测 + 仿真”都有；只有单一来源的不入库。
                    print(f"   跳过（实测={measured} 仿真={simulated}）：{doi}", flush=True)
                    _safe_unlink(dest)
                    continue
                rec = {
                    "category": cat,
                    "category_label": cfg["label"],
                    "doi": doi,
                    "title": title,
                    "venue": (item.get("container-title") or [""])[0],
                    "year": ((item.get("issued", {}).get("date-parts") or [[None]])[0][0]),
                    "license": lic,
                    "pdf_url": pdf_url,
                    "pdf": str(dest.relative_to(ROOT.parent)).replace("\\", "/"),
                    "bytes": dest.stat().st_size,
                    "sha256": sha256(dest),
                    "pages": pages,
                    "has_measured": measured,
                    "has_simulated": simulated,
                    "metric_snippets": hits,
                }
                manifest["papers"] = [p for p in manifest["papers"]
                                      if not (p["category"] == cat and p["doi"].lower() == doi)]
                manifest["papers"].append(rec)
                manifest["generated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
                got += 1
                print(f"   OK {pages}p measured={measured} simulated={simulated} {dest.stat().st_size//1024}KB", flush=True)
    print("\n完成。", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
