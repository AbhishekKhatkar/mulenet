"""
Screenshots of the dashboard, for the report and for the slides.

    python scripts/screenshot.py

Expects the API on :8000 and the built dashboard being served on :4173
(`cd dashboard && npm run build && npx vite preview --port 4173`).
Writes artifacts/figures/ui_*.png.
"""

import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "figures"
URL = "http://127.0.0.1:4173"
SHOTS = [("overview", None), ("alerts", "network"), ("rings", None)]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1560, "height": 1000})
        page.goto(URL, wait_until="networkidle")
        time.sleep(2)

        for tab, sub in SHOTS:
            page.click(f"header nav button:has-text('{tab}')")
            time.sleep(2.5)
            if sub:
                # the alerts view opens on the case note; switch to the graph
                page.click(f"button.act:has-text('{sub}')")
                time.sleep(4)   # cytoscape cose layout needs a moment to settle
            path = OUT / f"ui_{tab}.png"
            page.screenshot(path=str(path), full_page=False)
            print(f"  {path.name}")

        browser.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"screenshot failed: {e}", file=sys.stderr)
        print("is the api on :8000 and the dashboard preview on :4173?", file=sys.stderr)
        sys.exit(1)
