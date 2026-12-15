"""Build curated IEEE download board (HTML) + markdown index from candidates.json.
Scoring prefers IEEE journals, recent years, and measured/simulated keywords.
"""
import json, pathlib, re, html

ROOT = pathlib.Path(r"D:/Users/admin/Desktop/相控阵系统/RFDesignBench Evaluating Simulation-Grounded Language Agents for RF Engineering Design/hub/papers")
CAND = pathlib.Path(r"D:/Users/admin/Desktop/相控阵系统/RFDesignBench Evaluating Simulation-Grounded Language Agents for RF Engineering Design/hub/tools/ieee_candidates.json")
MAXPF = 12

FOLDER_CN = {
    "array": "相控阵 / 波束成形 (array)",
    "antena": "天线 (antena)",
    "filters": "滤波器 (filters)",
    "couplers": "电桥 / 耦合器 (couplers)",
    "phase-shifters": "移相器 (phase-shifters)",
    "power-dividers": "功分器 (power-dividers)",
}

KW = re.compile(r"measur|fabricat|simulat|experiment|prototyp|tested", re.I)

def score(it):
    s = 0
    v = it.get("venue", "")
    if "Transactions on" in v: s += 3
    elif "Letters" in v: s += 2
    try: y = int(it.get("year", 0))
    except: y = 0
    if y >= 2024: s += 2
    elif y >= 2020: s += 1
    if KW.search(it.get("title", "")): s += 1
    return s, y

def main():
    data = json.loads(CAND.read_text(encoding="utf-8"))
    curated = {}
    for folder, items in data.items():
        seen = set(); scored = []
        for it in items:
            if it["arnumber"] in seen: continue
            seen.add(it["arnumber"]); scored.append(it)
        scored.sort(key=lambda x: score(x), reverse=True)
        curated[folder] = scored[:MAXPF]

    # ---- markdown ----
    md = ["# IEEE 论文下载清单（校园网订阅 · 天津大学 IEL）", "",
         "> 来源：IEEE Xplore 检索（已确认 TIANJIN UNIVERSITY / IEL 订阅）。",
         "> 自动化下载被 IEEE Akamai 反爬拦截，以下为**直连 PDF 链接**，请在你的浏览器（已登录校园网）中点击下载，",
         "> 下载后存入对应 `hub/papers/<目录>/`。PDF 链接：`stampPDF/getPDF.jsp?arnumber=...`", ""]
    total = 0
    for folder, items in curated.items():
        md.append(f"## {FOLDER_CN.get(folder, folder)}（{len(items)} 篇）")
        md.append("")
        md.append("| # | 年份 | 期刊/会议 | 标题 | 作者 | PDF | 文章 |")
        md.append("|---|---|---|---|---|---|---|")
        for i, it in enumerate(items, 1):
            t = it["title"].replace("|", "/")
            a = it["authors"].replace("|", "/")
            md.append(f"| {i} | {it['year']} | {it['venue']} | {t} | {a} | "
                      f"[PDF]({it['pdf']}) | [文章]({it['article']}) |")
            total += 1
        md.append("")
    md.insert(2, f"> 共 **{total}** 篇（每类约 {MAXPF} 篇，按期刊/年份/实测仿真打分筛选）。")
    (ROOT / "IEEE_candidates.md").write_text("\n".join(md), encoding="utf-8")

    # ---- HTML board ----
    secs = []
    for folder, items in curated.items():
        rows = []
        for i, it in enumerate(items, 1):
            rows.append(f"""      <tr>
        <td>{i}</td><td>{it['year']}</td>
        <td class="v">{html.escape(it['venue'])}</td>
        <td class="t">{html.escape(it['title'])}<div class="a">{html.escape(it['authors'])}</div></td>
        <td><a class="pdf" href="{it['pdf']}" target="_blank" rel="noopener">PDF</a>
            <a class="art" href="{it['article']}" target="_blank" rel="noopener">文章</a></td>
      </tr>""")
        secs.append(f"""  <section>
    <h2>{html.escape(FOLDER_CN.get(folder, folder))} <span class="cnt">({len(items)})</span></h2>
    <button class="dall" data-folder="{folder}">⬇ 下载本类全部 (慢速)</button>
    <table><thead><tr><th>#</th><th>年</th><th>期刊/会议</th><th>标题 / 作者</th><th>链接</th></tr></thead>
    <tbody>{''.join(rows)}</tbody></table>
  </section>""")

    allpdf = []
    for items in curated.values():
        allpdf += [it["pdf"] for it in items]
    pdfjson = json.dumps(allpdf)

    H = f"""<!doctype html><html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>IEEE 论文下载板（天津大学 IEL · 校园网）</title>
<style>
 body{{font-family:-apple-system,Segoe UI,Roboto,'Microsoft YaHei',sans-serif;margin:0;background:#f5f7fa;color:#1f2a37}}
 header{{background:#0b3d91;color:#fff;padding:18px 24px}} header h1{{margin:0;font-size:20px}}
 header p{{margin:6px 0 0;font-size:13px;opacity:.9}}
 main{{max-width:1100px;margin:0 auto;padding:18px}}
 section{{background:#fff;border:1px solid #e3e8ef;border-radius:10px;padding:14px 16px;margin:16px 0;box-shadow:0 1px 3px rgba(0,0,0,.05)}}
 h2{{font-size:16px;margin:0 0 8px;color:#0b3d91}} .cnt{{color:#7a8694;font-weight:400}}
 table{{width:100%;border-collapse:collapse;font-size:13px}}
 th,td{{text-align:left;padding:7px 8px;border-bottom:1px solid #eef1f5;vertical-align:top}}
 th{{background:#f0f3f8;color:#465061;font-weight:600}}
 .v{{color:#5a6675;white-space:nowrap}} .t{{font-weight:600}} .a{{color:#8a94a3;font-weight:400;font-size:12px;margin-top:2px}}
 a.pdf{{display:inline-block;background:#0b3d91;color:#fff;padding:3px 10px;border-radius:6px;text-decoration:none;font-size:12px}}
 a.art{{display:inline-block;margin-left:6px;color:#0b3d91;text-decoration:none;font-size:12px}}
 .dall{{background:#10b981;color:#fff;border:0;border-radius:6px;padding:5px 12px;cursor:pointer;font-size:12px;margin-bottom:8px}}
 .note{{background:#fff8e6;border:1px solid #ffe2a8;padding:10px 14px;border-radius:8px;font-size:13px;color:#7a5b00}}
</style></head><body>
<header><h1>IEEE 论文下载板 · 天津大学 IEL 订阅</h1>
<p>已确认校园网订阅（TIANJIN UNIVERSITY / IEL）。点击 PDF 在你的浏览器中下载；下载后请归入 hub/papers 对应目录。</p></header>
<main>
<div class="note">⚠️ 这些链接依赖你的浏览器校园网会话。若 PDF 打不开，请先在浏览器登录 ieeexplore.ieee.org 后再点。
“下载本类全部”会按 4 秒间隔逐个打开，避免触发限流；文件存到浏览器默认下载目录，再移动到 hub/papers/&lt;目录&gt;。</div>
{''.join(secs)}
</main>
<script>
const ALL={pdfjson};
document.querySelectorAll('.dall').forEach(b=>{{
  b.onclick=async()=>{{
    const sec=b.closest('section'); const links=[...sec.querySelectorAll('a.pdf')].map(a=>a.href);
    b.disabled=true; b.textContent='下载中…';
    for(const u of links){{ window.open(u,'_blank'); await new Promise(r=>setTimeout(r,4000)); }}
    b.disabled=false; b.textContent='⬇ 下载本类全部 (慢速)';
  }};
}});
</script></body></html>"""
    (ROOT / "IEEE_download_board.html").write_text(H, encoding="utf-8")
    print("WROTE IEEE_download_board.html and IEEE_candidates.md ; total curated =", sum(len(v) for v in curated.values()))

if __name__ == "__main__":
    main()
