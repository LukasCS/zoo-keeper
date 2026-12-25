"""Build docs/index.html from results/timeline.json and results/check.json."""
import html
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    tl = json.load(open(os.path.join(ROOT, "results", "timeline.json")))
    ck = json.load(open(os.path.join(ROOT, "results", "check.json")))
    weeks = [r for r in tl if r["week"] >= 1]
    W, H, L, T = 760, 260, 50, 20
    x = lambda w: L + (w - 1) * (W - L - 20) / 11
    y = lambda a: T + (0.9 - a) * (H - T - 40) / 0.4
    pts = " ".join(f"{x(r['week']):.1f},{y(r['champion_live_accuracy']):.1f}" for r in weeks)
    marks = []
    for r in weeks:
        if r["drift_alarm"]:
            marks.append(f"<rect x='{x(r['week'])-14:.1f}' y='{T}' width='28' height='{H-T-40}' class='alarm'/>")
        d = r.get("decision") or ""
        if "rolled back" in d:
            marks.append(f"<text x='{x(r['week']):.1f}' y='{H-8}' class='rb'>rollback</text>")
        elif "promoted" in d:
            marks.append(f"<text x='{x(r['week']):.1f}' y='{H-8}' class='pr'>v{d.split('v')[-1]}</text>")
    grid = "".join(f"<line x1='{L}' x2='{W-20}' y1='{y(a):.1f}' y2='{y(a):.1f}' class='grid'/>"
                   f"<text x='{L-6}' y='{y(a)+4:.1f}' class='ax' text-anchor='end'>{a:.1f}</text>"
                   for a in (0.5, 0.6, 0.7, 0.8, 0.9))
    xs = "".join(f"<text x='{x(r['week']):.1f}' y='{H-24}' class='ax' text-anchor='middle'>{r['week']}</text>"
                 for r in weeks)
    dots = "".join(f"<circle cx='{x(r['week']):.1f}' cy='{y(r['champion_live_accuracy']):.1f}' r='4'/>"
                   for r in weeks)
    svg = (f"<svg viewBox='0 0 {W} {H}' role='img' aria-label='Champion accuracy per week'>"
           f"{''.join(marks[i] for i in range(len(marks)) if marks[i].startswith('<rect'))}{grid}{xs}"
           f"<polyline points='{pts}' class='line'/>{dots}"
           f"{''.join(m for m in marks if m.startswith('<text'))}</svg>")
    rows = []
    for r in weeks:
        rows.append("<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in [
            r["week"], f"v{r['champion']}", f"v{r['challenger']}" if r["challenger"] else "",
            r["champion_live_accuracy"], r.get("canary_accuracy", ""),
            r.get("decision", ""), "yes: " + "; ".join(r["drift_reasons"]) if r["drift_alarm"] else "no",
            f"weeks {r['trained_on_weeks'][0]}-{r['trained_on_weeks'][-1]}"
            if len(r["trained_on_weeks"]) > 1 else f"week {r['trained_on_weeks'][0]}",
            f"v{r['new_challenger']}" if r.get("new_challenger") else "gate failed"]) + "</tr>")
    checks = "".join(f"<li>{'✔' if c['passed'] else '✘'} {html.escape(c['check'])}"
                     f"{': ' + html.escape(c['detail']) if c['detail'] else ''}</li>" for c in ck["checks"])
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Zoo Keeper: a model that keeps itself fed</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:68rem;margin:2rem auto;padding:0 1rem;color:#1d2a24;background:#f6f8f3}}
svg{{width:100%;max-width:760px;background:#fff;border:1px solid #ccd}} .line{{fill:none;stroke:#2f7d4a;stroke-width:2.5}}
circle{{fill:#2f7d4a}} .grid{{stroke:#e3e6e0}} .ax{{font-size:11px;fill:#555}} .alarm{{fill:#f6c7c0}}
.rb{{font-size:11px;fill:#b3261e;text-anchor:middle}} .pr{{font-size:10px;fill:#2f7d4a;text-anchor:middle}}
table{{border-collapse:collapse;font-size:.85rem;width:100%}} td,th{{border:1px solid #ccd;padding:.3rem;text-align:left;vertical-align:top}}
th{{background:#e8eee4}}
@media (max-width: 640px) {{ table {{ display: block; overflow-x: auto; }} }}
</style></head><body>
<h1>Zoo Keeper</h1>
<p>A small model for an online game predicts which players come back next week. Every week it is
retrained, checked for drift, and each new version runs as a canary on 10% of players before it
can replace the champion. MLflow tracks every run and keeps the champion and challenger as
registry aliases. Everything runs locally on a CPU.</p>
<p>This page is built from the last run of <code>tools/check.py</code>: 12 weeks, {ck['players_per_week']} players a
week, {ck['simulation_seconds']} s, {ck['promotions']} promotions, {ck['rollbacks']} rollbacks,
{ck['mlflow_runs']} MLflow runs, {ck['model_versions']} model versions.
Patch 2.0 arrives in week 7. An export bug corrupts the training data in week 10.</p>
<h2>Champion accuracy on live players</h2>
{svg}
<p>Red columns: weeks with a drift alarm. Labels under the axis: promotions (new champion version) and rollbacks.</p>
<h2>Week by week</h2>
<table><tr><th>Week</th><th>Champion</th><th>Canary</th><th>Champion accuracy</th><th>Canary accuracy</th>
<th>Canary decision</th><th>Drift alarm</th><th>Retrained on</th><th>Next canary</th></tr>
{''.join(rows)}</table>
<h2>Checks ({ck['passed']} of {ck['total']})</h2><ul>{checks}</ul>
<p><a href="https://github.com/LukasCS/zoo-keeper">Source</a></p>
</body></html>
"""
    os.makedirs(os.path.join(ROOT, "docs"), exist_ok=True)
    open(os.path.join(ROOT, "docs", "index.html"), "w").write(page)


if __name__ == "__main__":
    main()
