"""Record a live screen capture of the running app (python app.py must be running).

Types new questions into the real interface, waits for the real answers and records the
browser at 1280x720. Writes docs/build/video/demo.webm and demo_events.json
(timestamps + the answers that were actually shown, used to align the narration).

    python docs/video/record_demo.py
"""
import json
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "build" / "video"
URL = "http://127.0.0.1:7860"

QUESTIONS = [
    ("easy", "How quickly must a company notify the supervisory authority after a personal data breach?"),
    ("turkish", "Kişisel veri ihlali denetim makamına kaç saat içinde bildirilmelidir?"),
    ("difficult", "What fines does the EU AI Act set for prohibited AI practices?"),
]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    events = []
    with sync_playwright() as p:
        browser = p.chromium.launch()
        ctx = browser.new_context(viewport={"width": 1920, "height": 1080}, device_scale_factor=1,
                                  record_video_dir=str(OUT), record_video_size={"width": 1920, "height": 1080})
        page = ctx.new_page()
        t0 = time.perf_counter()
        page.goto(URL)
        page.wait_for_selector("#ask")
        page.evaluate("document.body.style.zoom = '1.35'")  # same layout as 1280x720 at 0.9, rendered at 1080p
        page.wait_for_timeout(1500)
        events.append({"event": "ready", "t": time.perf_counter() - t0})
        for tag, q in QUESTIONS:
            box = page.locator("#question textarea")
            box.click()
            box.fill("")
            events.append({"event": f"{tag}_typing", "t": time.perf_counter() - t0})
            box.press_sequentially(q, delay=28)
            page.click("#ask")
            events.append({"event": f"{tag}_asked", "t": time.perf_counter() - t0})
            page.wait_for_function(
                "(q) => { const t = document.querySelector('#metrics').innerText; return t.includes('Total') && t.includes(q); }",
                arg="Question: " + q[:40], timeout=120_000)
            page.wait_for_timeout(300)
            events.append({"event": f"{tag}_answered", "t": time.perf_counter() - t0,
                           "answer": page.inner_text("#answer"), "sources": page.inner_text("#sources")[:400],
                           "metrics": page.inner_text("#metrics")})
            page.wait_for_timeout(6500)
        events.append({"event": "end", "t": time.perf_counter() - t0})
        video = page.video.path()
        ctx.close()
        browser.close()
    Path(video).replace(OUT / "demo.webm")
    (OUT / "demo_events.json").write_text(json.dumps(events, indent=2, ensure_ascii=False), encoding="utf-8")
    for e in events:
        print(f"{e['t']:6.1f}s {e['event']}" + (f"  | {e['answer'][:90]!r}" if "answer" in e else ""))


if __name__ == "__main__":
    main()
