"""Command line.

  python -m zookeeper simulate HOME [--weeks 12] [--bug-week 10]
        run 12 weeks in about half a minute (week 0 bootstrap included)
  python -m zookeeper tick HOME
        run the cycle for the next week; this is what the weekly timer calls
  python -m zookeeper every SECONDS HOME
        run tick in a loop, one simulated week every SECONDS
  python -m zookeeper serve HOME [PORT]
        prediction server on 127.0.0.1 with the canary split
"""
import argparse
import json
import os
import time

from . import keeper, server


def tick(home):
    state_file = os.path.join(home, "state.json")
    if not os.path.exists(state_file):
        k = keeper.Keeper(home)
        result = k.bootstrap()
        nxt = 1
    else:
        nxt = json.load(open(state_file))["next_week"]
        result = keeper.Keeper(home).end_of_week(nxt)
        nxt += 1
    with open(state_file, "w") as f:
        json.dump({"next_week": nxt}, f)
    with open(os.path.join(home, "timeline.jsonl"), "a") as f:
        f.write(json.dumps(result) + "\n")
    return result


def main():
    ap = argparse.ArgumentParser(prog="zookeeper")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("simulate")
    s.add_argument("home")
    s.add_argument("--weeks", type=int, default=12)
    s.add_argument("--bug-week", type=int, default=10)
    s.add_argument("--out")
    t = sub.add_parser("tick")
    t.add_argument("home")
    e = sub.add_parser("every")
    e.add_argument("seconds", type=float)
    e.add_argument("home")
    v = sub.add_parser("serve")
    v.add_argument("home")
    v.add_argument("port", nargs="?", type=int, default=8077)
    a = ap.parse_args()
    if a.cmd == "simulate":
        timeline = keeper.simulate(a.home, a.weeks, a.bug_week)
        text = json.dumps(timeline, indent=1)
        if a.out:
            open(a.out, "w").write(text + "\n")
        else:
            print(text)
    elif a.cmd == "tick":
        print(json.dumps(tick(a.home)))
    elif a.cmd == "every":
        while True:
            print(json.dumps(tick(a.home)), flush=True)
            time.sleep(a.seconds)
    else:
        server.serve(a.home, a.port)


if __name__ == "__main__":
    main()
