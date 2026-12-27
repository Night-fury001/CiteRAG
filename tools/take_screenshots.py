"""Capture real working screenshots of CiteRAG with headless Chromium.

Prereqs: backend running on :8000 with demo PDF + code ZIP ingested.
"""
import asyncio
from pathlib import Path

from playwright.async_api import async_playwright

BASE = "http://127.0.0.1:8000"
OUT = Path(__file__).resolve().parent.parent / "screenshots"
QUESTION = ("How does CiteRAG prevent the LLM from inventing page numbers "
            "and line numbers, and which function verifies citations and "
            "drops fabricated evidence IDs?")


async def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    async with async_playwright() as pw:
        # Use a locally installed Chrome Headless Shell when Playwright's
        # own browser build is absent (set CITERAG_CHROME to override).
        import glob
        import os
        candidates = [os.environ.get("CITERAG_CHROME", "")] + glob.glob(
            "/tmp/browsers/chrome-headless-shell/*/chrome-headless-shell-linux64/chrome-headless-shell")
        exe = next((c for c in candidates if c and os.path.exists(c)), None)
        browser = await pw.chromium.launch(
            executable_path=exe,
            args=["--no-sandbox"],
        )
        page = await browser.new_page(viewport={"width": 1600, "height": 1000})
        await page.goto(BASE, wait_until="networkidle")
        await page.wait_for_selector(".source-row", timeout=15000)
        await page.wait_for_timeout(700)
        await page.screenshot(path=str(OUT / "01-interface.png"))

        await page.fill('[data-testid="ask-input"]', QUESTION)
        await page.click('[data-testid="ask-button"]')
        await page.wait_for_selector('[data-testid="citation-pill"]', timeout=20000)
        await page.wait_for_timeout(900)
        await page.screenshot(path=str(OUT / "02-answer-citations.png"))

        # PDF citation -> viewer at cited page with highlight.
        await page.click('[data-testid="citation-pill"][data-kind="pdf"]')
        await page.wait_for_selector(".pdf-page", timeout=15000)
        await page.wait_for_timeout(1200)
        await page.screenshot(path=str(OUT / "03-pdf-citation.png"))

        # Code citation -> code viewer with highlighted lines.
        await page.click('[data-testid="citation-pill"][data-kind="code"]')
        await page.wait_for_selector(".code-line.highlighted", timeout=15000)
        await page.wait_for_timeout(1200)
        await page.screenshot(path=str(OUT / "04-code-citation.png"))

        # FastAPI interactive docs.
        await page.goto(f"{BASE}/docs", wait_until="networkidle")
        await page.wait_for_timeout(1500)
        await page.screenshot(path=str(OUT / "05-api-docs.png"))

        await browser.close()
    print("screenshots written to", OUT)


if __name__ == "__main__":
    asyncio.run(main())
