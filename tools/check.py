"""Run everything and check the story the README tells.

1. Unit tests.
2. Simulate 12 weeks in a fresh folder (MLflow tracking + registry in SQLite).
3. Check: no drift alarm before the patch, an alarm in the patch week, the
   alarm clears, accuracy recovers, the export bug passes the offline gate
   but its canary is rolled back and it never becomes champion, and MLflow
   holds every run and version.
4. The weekly timer path: two `tick` calls in another fresh folder.
5. The HTTP server: the canary gets about 10% of players, and answers match
   the registry models.
Writes results/timeline.json, results/check.json and docs/index.html.
"""
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("DO_NOT_TRACK", "true")

checks = []


def ok(name, cond, detail=""):
    checks.append({"check": name, "passed": bool(cond), "detail": detail})
    print(("ok   " if cond else "FAIL ") + name + (f" ({detail})" if detail else ""), flush=True)


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def main():
    r = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-t", "."],
                       cwd=ROOT, capture_output=True, text=True)
    ok("unit tests", r.returncode == 0, r.stderr.strip().splitlines()[-1])

    from zookeeper import data, keeper
    import mlflow
    work = tempfile.mkdtemp(prefix="zoo-check-")
    home = os.path.join(work, "home")
    t0 = time.time()
    tl = keeper.simulate(home, weeks=12, bug_week=10)
    sim_seconds = round(time.time() - t0, 1)
    weeks = {r["week"]: r for r in tl}
    D = data.DRIFT_WEEK

    ok("no drift alarm before the patch", not any(weeks[w]["drift_alarm"] for w in range(1, D)),
       "max PSI before: " + str(max(weeks[w]["max_psi"] for w in range(1, D))))
    ok("drift alarm in the patch week", weeks[D]["drift_alarm"], "; ".join(weeks[D]["drift_reasons"]))
    cleared = next((w for w in range(D + 1, 13) if not weeks[w]["drift_alarm"]), None)
    ok("alarm clears after retraining", cleared is not None, f"first week without alarm: {cleared}")
    low = weeks[D]["champion_live_accuracy"]
    end = weeks[12]["champion_live_accuracy"]
    pre = weeks[D - 1]["champion_live_accuracy"]
    ok("accuracy falls in the patch week and recovers", low < pre - 0.05 and end > low + 0.1,
       f"week {D-1}: {pre}, week {D}: {low}, week 12: {end}")

    bug = weeks[10]
    bad_version = bug.get("new_challenger")
    ok("export bug passes the offline gate", bug["gate_passed"] and bad_version is not None,
       f"v{bad_version}: holdout {bug['candidate_holdout_accuracy']} vs champion {bug.get('champion_holdout_accuracy')} on the same broken holdout")
    nxt = weeks[11]
    ok("its canary is rolled back", nxt["challenger"] == bad_version and "rolled back" in nxt.get("decision", ""),
       f"{nxt.get('decision')}; canary {nxt.get('canary_accuracy')} vs champion {nxt.get('champion_accuracy_on_canary_players')}, p={nxt['canary_test']['p_value']}")
    ok("the broken model never serves as champion", all(r.get("champion") != bad_version for r in tl))

    keeper.setup(home)
    client = mlflow.MlflowClient()
    versions = client.search_model_versions(f"name='{keeper.MODEL}'")
    runs = mlflow.search_runs(experiment_names=["zoo-keeper"])
    promoted = sum(1 for r in tl if "promoted" in (r.get("decision") or ""))
    rolled = sum(1 for r in tl if "rolled back" in (r.get("decision") or ""))
    ok("MLflow has every run and version", len(runs) == 25 and len(versions) == 13,
       f"{len(runs)} runs, {len(versions)} model versions, {promoted} promotions, {rolled} rollbacks")

    # 4. timer path
    home2 = os.path.join(work, "home2")
    outs = []
    for _ in range(2):
        p = subprocess.run([sys.executable, "-m", "zookeeper", "tick", home2], cwd=ROOT,
                           capture_output=True, text=True)
        outs.append(json.loads(p.stdout.strip().splitlines()[-1]))
    ok("weekly tick: bootstrap, then week 1", outs[0].get("event") == "first champion" and outs[1].get("week") == 1)

    # 5. server
    port = free_port()
    srv = subprocess.Popen([sys.executable, "-m", "zookeeper", "serve", home, str(port)], cwd=ROOT,
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    try:
        base = f"http://127.0.0.1:{port}"
        for _ in range(200):
            try:
                models = json.load(urllib.request.urlopen(base + "/models", timeout=1))
                break
            except OSError:
                time.sleep(0.2)
        players = data.week(13).drop(columns=["returned"])
        body = json.dumps({"players": players.to_dict("records")}).encode()
        t1 = time.time()
        req = urllib.request.Request(base + "/predict", body, {"Content-Type": "application/json"})
        res = json.load(urllib.request.urlopen(req, timeout=60))["predictions"]
        ms = round((time.time() - t1) * 1000)
        canary = sum("canary" in p["model"] for p in res) / len(res)
        champ = keeper.load("champion").predict(players)
        chal = keeper.load("challenger").predict(players)
        agree = sum(int(p["returns"]) == int(chal[i] if "canary" in p["model"] else champ[i])
                    for i, p in enumerate(res))
        ok("server splits traffic and matches the registry",
           0.08 < canary < 0.12 and agree == len(res),
           f"champion v{models['champion']}, canary v{models['challenger']} got {canary:.1%} of {len(res)} players, "
           f"{agree}/{len(res)} answers match, {ms} ms for the batch")
        listen = urllib.request.urlopen(base + "/models").status == 200
    finally:
        srv.terminate()
        srv.wait(timeout=10)
    shutil.rmtree(work, ignore_errors=True)

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "timeline.json"), "w") as f:
        json.dump(tl, f, indent=1)
        f.write("\n")
    summary = {"simulation_seconds": sim_seconds, "weeks": 12, "players_per_week": data.PLAYERS_PER_WEEK,
               "promotions": promoted, "rollbacks": rolled, "mlflow_runs": len(runs),
               "model_versions": len(versions), "checks": checks,
               "passed": sum(c["passed"] for c in checks), "total": len(checks)}
    with open(os.path.join(ROOT, "results", "check.json"), "w") as f:
        json.dump(summary, f, indent=1)
        f.write("\n")
    subprocess.run([sys.executable, "tools/make_docs.py"], cwd=ROOT, check=True)
    print(f"\n{summary['passed']} of {summary['total']} checks passed; simulation {sim_seconds} s")
    return 0 if summary["passed"] == summary["total"] else 1


if __name__ == "__main__":
    sys.exit(main())
