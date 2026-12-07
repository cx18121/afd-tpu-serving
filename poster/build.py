#!/usr/bin/env python3
"""Build poster/poster.pdf (42 x 40 in).

usage: python3 poster/build.py
Writes poster.html (gen_poster.py), measures each figure slot (<img data-fig=...>)
in the laid-out page, redraws the charts at exactly those sizes (make_figures.py),
then prints the PDF. Fails if any column's content overflows the page.
"""
import json
import subprocess
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
subprocess.run([sys.executable, str(HERE / "gen_poster.py")], check=True)

with sync_playwright() as p:
    try:
        browser = p.chromium.launch()
    except Exception:
        shells = sorted(Path.home().glob("Library/Caches/ms-playwright/chromium_headless_shell-*/chrome-*/chrome-headless-shell"))
        browser = p.chromium.launch(executable_path=str(shells[-1])) if shells else p.chromium.launch(executable_path="/Applications/Helium.app/Contents/MacOS/Helium")
    page = browser.new_page(viewport={"width": 42 * 96, "height": 40 * 96})
    page.goto((HERE / "poster.html").as_uri())
    page.wait_for_load_state("networkidle")
    sizes = page.evaluate("""() => Object.fromEntries([...document.querySelectorAll('img[data-fig]')]
        .map(i => { const r = i.parentElement.getBoundingClientRect();
                    return [i.dataset.fig, [r.width / 96, r.height / 96]]; }))""")
    (HERE / "fig_sizes.json").write_text(json.dumps(sizes, indent=1))
    subprocess.run([sys.executable, str(HERE / "make_figures.py")], check=True)
    page.reload()
    page.wait_for_load_state("networkidle")
    overflow = page.evaluate("""() => [...document.querySelectorAll('main > *')]
        .map((s, i) => ({col: i + 1, over: s.scrollHeight - s.clientHeight}))
        .filter(x => x.over > 1)""")
    page.pdf(path=str(HERE / "poster.pdf"), width="42in", height="40in",
             print_background=True, prefer_css_page_size=True)
    browser.close()

if overflow:
    print("OVERFLOW (in px at 96/in):", overflow)
    sys.exit(1)
print(f"wrote {HERE / 'poster.pdf'}")
