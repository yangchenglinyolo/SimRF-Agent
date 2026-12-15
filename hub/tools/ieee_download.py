"""Batch download IEEE PDFs via headless Edge using a real user profile copy
+ anti-automation flags, capturing bytes via CDP Network.getResponseBody.
Usage: python3 ieee_download.py [candidates.json] [max_per_folder]
"""
import sys, json, time, pathlib, base64, os

EDGE = r"C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"
PROFILE = r"D:/tmp_edge_profile"
ROOT = r"D:/Users/admin/Desktop/相控阵系统/RFDesignBench Evaluating Simulation-Grounded Language Agents for RF Engineering Design/hub/papers"
CAND = sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(ROOT) / "ieee_candidates.json"
MAXPF = int(sys.argv[2]) if len(sys.argv) > 2 else 12

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36 Edge/120.0.0.0")

from playwright.sync_api import sync_playwright

def capture_pdf(page, cdp, url, timeout=35):
    state = {}
    cdp.send("Network.enable")
    def on_resp(e):
        u = e["response"]["url"]; m = e["response"].get("mimeType", "")
        if "getPDF" in u or "application/pdf" in m:
            state["req"] = e["requestId"]
    cdp.on("Network.responseReceived", on_resp)
    cdp.on("Network.loadingFinished", lambda e: state.__setitem__("fin", e["requestId"]) if e["requestId"] == state.get("req") else None)
    try:
        page.goto(url, wait_until="load", timeout=40000)
    except Exception as e:
        return None, f"goto:{e}"
    t0 = time.time()
    while time.time() - t0 < timeout:
        if state.get("req") and state.get("fin") == state.get("req"):
            try:
                res = cdp.send("Network.getResponseBody", {"requestId": state["req"]})
                data = base64.b64decode(res["body"]) if res.get("base64Encoded") else res["body"].encode()
                return data, None
            except Exception as e:
                return None, f"body:{e}"
        time.sleep(0.5)
    return None, "timeout"

def main():
    cands = json.loads(pathlib.Path(CAND).read_text(encoding="utf-8"))
    log = []
    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=EDGE, headless=True,
            user_data_dir=PROFILE,
            args=["--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu",
                  "--disable-blink-features=AutomationControlled"])
        ctx = browser.new_context(accept_downloads=True, user_agent=UA)
        ctx.add_init_script("Object.defineProperty(navigator,'webdriver',{get:()=>false});"
                            "Object.defineProperty(navigator,'plugins',{get:()=>[1,2,3]});")
        for folder, items in cands.items():
            outdir = pathlib.Path(ROOT) / folder
            outdir.mkdir(parents=True, exist_ok=True)
            taken = 0
            for it in items:
                if taken >= MAXPF:
                    break
                an = it["arnumber"]
                dest = outdir / f"ieee_{an}.pdf"
                if dest.exists() and dest.stat().st_size > 10000:
                    taken += 1
                    continue
                page = ctx.new_page()
                cdp = ctx.new_cdp_session(page)
                data, err = capture_pdf(page, cdp, it["pdf"])
                page.close()
                if data and data[:4] == b"%PDF":
                    dest.write_bytes(data)
                    taken += 1
                    msg = f"OK {folder}/{dest.name} {len(data)}B"
                    print(msg); log.append(msg)
                else:
                    msg = f"FAIL {folder} {an} {err or (len(data) if data else 'none')}"
                    print(msg); log.append(msg)
                time.sleep(3)
        browser.close()
    pathlib.Path(ROOT).joinpath("ieee_download_log.txt").write_text("\n".join(log), encoding="utf-8")
    print("=== DONE ===", len(log), "attempts")

if __name__ == "__main__":
    main()
