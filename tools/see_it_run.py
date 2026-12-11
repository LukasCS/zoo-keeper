"""Checks everything a visitor is told, against the real thing.

    python tools/see_it_run.py                                        tools/check.py in Python 3.13 (Docker): unit tests,
                                                                      12 simulated weeks with MLflow, the weekly tick and
                                                                      the server; then the result page in Chrome
    python tools/see_it_run.py https://lukascs.github.io/zoo-keeper/  only the published result page

Needs Docker, Playwright and an installed Chrome. Exit code 1 when a check fails.
"""
import functools
import http.server
import pathlib
import re
import subprocess
import sys
import threading

from playwright.sync_api import sync_playwright

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
results = []


def check(name, good, detail=""):
    results.append(bool(good))
    print(("ok   " if good else "FAIL ") + name, detail, flush=True)


def checks_in_docker():
    # The image installs the pinned requirements and runs the whole story; it writes results/ and docs/index.html.
    ran = subprocess.run(["docker", "run", "--rm", "-v", f"{ROOT}:/src", "-w", "/src",
                          "-e", "MLFLOW_DISABLE_TELEMETRY=true", "-e", "DO_NOT_TRACK=true", "python:3.13", "sh", "-c",
                          "pip install -q --root-user-action=ignore -r requirements.txt && python tools/check.py"],
                         capture_output=True, timeout=900)
    said = ran.stdout.decode("utf-8", "replace")
    last = said.strip().splitlines()[-1] if said.strip() else ""
    check("tools/check.py passes: 11 of 11 (unit tests, 12 weeks, the weekly tick, the server)",
          ran.returncode == 0 and last.startswith("11 of 11 checks passed"), last)
    if ran.returncode:
        print(said[-3000:], ran.stderr.decode("utf-8", "replace")[-2000:])
    totals = re.search(r"\((\d+) runs, (\d+) model versions, (\d+) promotions, (\d+) rollbacks\)", said)
    check("MLflow holds 25 runs and 13 versions, with 9 promotions and 2 rollbacks, as the README says",
          totals is not None and totals.groups() == ("25", "13", "9", "2"), totals.group(0) if totals else "")
    canary = re.search(r"canary v\d+ got ([\d.]+)% of 3000 players, 3000/3000 answers match", said)
    check("the server sends about 10% of players to the canary and every answer matches the registry",
          canary is not None and 8 <= float(canary.group(1)) <= 12, canary.group(0) if canary else "")


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def page_checks(p, url):
    browser = p.chromium.launch(channel="chrome", headless=True)
    page = browser.new_page(viewport={"width": 1100, "height": 1400})
    problems = []
    page.on("pageerror", lambda e: problems.append(str(e)))
    page.goto(url)
    page.wait_for_selector("table")
    weeks = page.locator("table tr:has(td)")
    cell = lambda week, column: weeks.nth(week - 1).locator("td").nth(column).text_content().strip()
    check("the page lists 12 weeks", weeks.count() == 12, str(weeks.count()))
    check("week 7, the game patch, raises the drift alarm", cell(7, 6) != "no", cell(7, 6))
    check("week 11 rolls the broken v11 canary back", "rolled back" in cell(11, 5) and "v11" in cell(11, 5), cell(11, 5))
    check("v11 never serves as champion", all(cell(w, 1) != "v11" for w in range(1, 13)))
    check("the chart marks the two alarm weeks", page.locator("svg rect.alarm").count() == 2)
    check("the page says 11 of 11 checks", "11 of 11" in page.locator("h2").nth(2).text_content())
    if not url.startswith("https"):
        page.screenshot(path=ROOT / "docs" / "weeks.png", full_page=True)
    check("no script errors", not problems, "; ".join(problems))
    browser.close()


def main():
    url = sys.argv[1] if len(sys.argv) > 1 else None
    static = None
    try:
        with sync_playwright() as p:
            if not url:
                checks_in_docker()
                static = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(ROOT / "docs")))
                threading.Thread(target=static.serve_forever, daemon=True).start()
            page_checks(p, url or f"http://127.0.0.1:{static.server_address[1]}/")
    finally:
        if static:
            static.shutdown()
    print(sum(results), "of", len(results))
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
