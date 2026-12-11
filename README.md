# Zoo Keeper

A small model that looks after itself. It predicts which players of an online
game come back next week, and every week it:

1. scores last week's players and records the live accuracy,
2. judges last week's canary (the new version served to 10% of players) with a
   paired test against the champion, then promotes it or rolls it back,
3. checks for drift (population stability index per feature, and the drop from
   the champion's validation accuracy),
4. retrains on the last two weeks (only the newest week after a drift alarm),
   and if the new version passes the offline gate it becomes the next canary.

MLflow tracks every run (parameters, metrics, the training reference data and
the model) in a local SQLite store, and the model registry holds the
`champion` and `challenger` aliases. Everything runs locally on a CPU; no
cloud service is used.

The data is synthetic so the story can be checked: a game patch changes player
behaviour in week 7, and an export bug writes minutes as seconds in week 10.

## Measured result

From the last run of `python tools/check.py` (4 CPU cores, 12 weeks,
3,000 players a week; full table in `docs/index.html`):

| | |
|---|---|
| Simulation time | 33.9 s |
| Champion accuracy, weeks 1 to 6 | 0.727 to 0.742 |
| Week 7 (patch) | drift alarm, max PSI 1.58, accuracy 0.589 |
| Week 8 | canary v8 scores 0.812, promoted |
| Week 9 | alarm clears, accuracy 0.806 |
| Week 10 (export bug) | broken v11 passes the offline gate (0.816 vs 0.409 on the broken holdout) |
| Week 11 | v11 canary scores 0.745 vs champion 0.800, rolled back (p = 0.020) |
| Week 12 | accuracy 0.810 |
| Totals | 25 MLflow runs, 13 model versions, 9 promotions, 2 rollbacks |
| Server | 3,000 predictions in one request in 46 ms, canary share 10.2% |

The week-10 case is the point of the canary: the offline gate compares models
on a holdout made from the same broken export, so it cannot see the bug. Live
players can.

## Run it

```
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python tools/check.py                    # everything, about a minute
python -m zookeeper simulate home        # 12 weeks into ./home
mlflow ui --backend-store-uri sqlite:///home/mlflow.db   # look at runs and the registry
python -m zookeeper serve home 8077      # POST /predict, GET /models, POST /reload
```

`python -m zookeeper tick home` runs one weekly cycle; the first call trains
the first champion. `deploy/` has a systemd user timer that calls it every
Monday at 03:00. The timer files were not run here (no systemd in the build
machine); `tools/check.py` runs the same `tick` command directly.

## Parts

- `zookeeper/data.py`: synthetic weekly player data, the patch and the bug
- `zookeeper/drift.py`: PSI and the drift alarm (PSI above 0.2, or accuracy
  0.04 below validation)
- `zookeeper/router.py`: stable 10% canary split by a hash of the player id
- `zookeeper/keeper.py`: training, the offline gate, the canary verdict
  (exact McNemar test, roll back when the canary is worse at p < 0.05),
  promotion and rollback with registry aliases
- `zookeeper/server.py`: HTTP prediction server on 127.0.0.1
- `tools/check.py`: unit tests, simulation, timer path and server, 11 checks

## License

MIT
