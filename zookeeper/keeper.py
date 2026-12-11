"""The weekly cycle. Each call to end_of_week() does, in order:

1. Score the week that just ended, now that its labels are known.
2. Judge the canary (if one ran): promote it or roll it back.
3. Check for drift against the champion's training data.
4. Retrain on the last two weeks and, if the new model passes the offline
   gate, register it as the next canary.

Everything is logged to MLflow: training runs, weekly monitoring runs,
and model versions with the aliases "champion" and "challenger".
"""
import json
import os
import tempfile
import warnings

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import infer_signature
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score

from . import data, drift, model
from .router import Router

MODEL = "player-return"
CANARY_SHARE = 0.10
ROLLBACK_P = 0.05         # roll back when the canary is worse with p below this (paired test)
GATE_MARGIN = 0.01        # offline gate: candidate vs champion on the same holdout
TRAIN_WEEKS = 2


def setup(home):
    """Point MLflow at the SQLite store in `home` and select the experiment.

    Creates `home`, the `zoo-keeper` experiment (artifacts under
    `home/artifacts`) and turns MLflow telemetry off.

    Returns:
        An `MlflowClient` for the same store.
    """
    os.makedirs(home, exist_ok=True)
    warnings.filterwarnings("ignore", module="mlflow")
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    os.environ.setdefault("DO_NOT_TRACK", "true")
    mlflow.set_tracking_uri(f"sqlite:///{os.path.join(home, 'mlflow.db')}")
    exp = mlflow.get_experiment_by_name("zoo-keeper")
    if exp is None:
        mlflow.create_experiment("zoo-keeper", artifact_location=os.path.join(home, "artifacts"))
    mlflow.set_experiment("zoo-keeper")
    return MlflowClient()


def _alias_version(client, alias):
    try:
        return client.get_model_version_by_alias(MODEL, alias)
    except mlflow.exceptions.MlflowException:
        return None


def canary_verdict(y, champion_pred, challenger_pred):
    """Paired comparison on the same players (an exact McNemar test).

    Only players where the two models disagree count. Roll back when the
    canary is wrong on more of them and the difference is unlikely to be
    chance (one-sided p < ROLLBACK_P). A small canary slice is noisy, so a
    plain accuracy margin would roll back good models by luck.
    """
    champ_only = int(((champion_pred == y) & (challenger_pred != y)).sum())
    chal_only = int(((challenger_pred == y) & (champion_pred != y)).sum())
    n = champ_only + chal_only
    p = binomtest(champ_only, n, 0.5, alternative="greater").pvalue if n else 1.0
    return {"champion_right_canary_wrong": champ_only, "canary_right_champion_wrong": chal_only,
            "p_value": round(float(p), 5), "rollback": bool(champ_only > chal_only and p < ROLLBACK_P)}


def load(alias):
    """Load the registered model version that has `alias` ("champion" or "challenger")."""
    return mlflow.sklearn.load_model(f"models:/{MODEL}@{alias}")


def reference_for(client, version):
    """The training reference sample (`reference.csv`) logged with a model version's run."""
    run_id = version.run_id
    path = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="reference.csv")
    return pd.read_csv(path)


def train(client, frames, label, champion=None):
    """Train a candidate, log it to MLflow and register it if it passes the gate.

    The offline gate scores the candidate and the champion on the same
    holdout. The candidate passes if its accuracy is at least the
    champion's minus `GATE_MARGIN` (0.01). The gate cannot see problems
    that are in the training data itself, because the holdout comes from
    the same data.

    Args:
        client: The MLflow client from `setup()`.
        frames: Weekly data frames to train on.
        label: Text for the run name and the `trained_on` tag, such as "weeks 5-6".
        champion: The current champion model, or None for the first model.

    Returns:
        A dict with `run_id`, `holdout` (candidate scores),
        `champion_on_holdout`, `gate_passed` and `version` (None when the
        gate failed).
    """
    df = pd.concat(frames, ignore_index=True)
    tr, ho = model.split(df)
    m = model.make().fit(tr, tr["returned"])
    cand = model.score(m, ho)
    champ = model.score(champion, ho) if champion is not None else None
    passed = champ is None or cand["accuracy"] >= champ["accuracy"] - GATE_MARGIN
    with mlflow.start_run(run_name=f"train {label}") as run:
        mlflow.log_params({"weeks": label, "rows": len(df), "model": "logistic regression",
                           "features": ",".join(data.FEATURES)})
        mlflow.log_metrics({"holdout_accuracy": cand["accuracy"], "holdout_auc": cand["auc"]})
        if champ:
            mlflow.log_metrics({"champion_holdout_accuracy": champ["accuracy"]})
        mlflow.set_tag("gate", "passed" if passed else "failed")
        with tempfile.TemporaryDirectory() as d:
            ref = os.path.join(d, "reference.csv")
            tr[data.FEATURES].sample(min(2000, len(tr)), random_state=0).to_csv(ref, index=False)
            mlflow.log_artifact(ref)
        sig = infer_signature(tr[data.FEATURES], m.predict(tr[data.FEATURES]))
        info = mlflow.sklearn.log_model(m, name="model", signature=sig,
                                        input_example=tr[data.FEATURES].head(3))
    version = None
    if passed:
        mv = mlflow.register_model(info.model_uri, MODEL)
        client.set_model_version_tag(MODEL, mv.version, "validation_accuracy", str(cand["accuracy"]))
        client.set_model_version_tag(MODEL, mv.version, "trained_on", label)
        version = mv.version
    return {"run_id": run.info.run_id, "holdout": cand, "champion_on_holdout": champ,
            "gate_passed": passed, "version": version}


class Keeper:
    def __init__(self, home, seed=2026):
        """Keep the model in `home` (MLflow store, artifacts and the training store).

        Args:
            home: Folder for all state. Created if missing.
            seed: Seed for the synthetic weekly data.
        """
        self.home = home
        self.seed = seed
        self.client = setup(home)
        self.store = os.path.join(home, "training-store")
        os.makedirs(self.store, exist_ok=True)

    # The training store is what the export job wrote. It can be wrong (see bug weeks).
    def export(self, n, df):
        df.to_csv(os.path.join(self.store, f"week-{n:02d}.csv"), index=False)

    def stored(self, n):
        return pd.read_csv(os.path.join(self.store, f"week-{n:02d}.csv"))

    def bootstrap(self):
        """Train on week 0 and make that version the first champion."""
        df = data.week(0, self.seed)
        self.export(0, df)
        result = train(self.client, [df], "week 0")
        self.client.set_registered_model_alias(MODEL, "champion", result["version"])
        return {"week": 0, "event": "first champion", "version": result["version"],
                "holdout": result["holdout"]}

    def end_of_week(self, n, export_bug=False):
        """Run the whole cycle for week n. export_bug=True makes the export job
        write minutes_played in seconds, which the offline gate cannot see."""
        live = data.week(n, self.seed)
        self.export(n, data.week(n, self.seed, minutes_in_seconds=export_bug))
        champ_v = _alias_version(self.client, "champion")
        chal_v = _alias_version(self.client, "challenger")
        champion = load("champion")
        challenger = load("challenger") if chal_v else None
        router = Router(champion, challenger, CANARY_SHARE)
        preds, canary_mask = router.route(live)
        y = live["returned"].to_numpy()
        record = {"week": n, "champion": int(champ_v.version),
                  "challenger": int(chal_v.version) if chal_v else None,
                  "players": len(live), "canary_players": int(canary_mask.sum())}
        main = ~canary_mask
        record["champion_live_accuracy"] = round(float(accuracy_score(y[main], preds[main])), 4)
        record["served_accuracy"] = round(float(accuracy_score(y, preds)), 4)

        # 2. canary decision, both models scored on the same canary players
        if challenger is not None:
            slice_ = live.loc[canary_mask]
            shadow = champion.predict(slice_)
            ch = float(accuracy_score(y[canary_mask], preds[canary_mask]))
            cp = float(accuracy_score(y[canary_mask], shadow))
            record["canary_accuracy"] = round(ch, 4)
            record["champion_accuracy_on_canary_players"] = round(cp, 4)
            verdict = canary_verdict(y[canary_mask], shadow, preds[canary_mask])
            record["canary_test"] = verdict
            if not verdict["rollback"]:
                self.client.set_registered_model_alias(MODEL, "champion", chal_v.version)
                self.client.set_model_version_tag(MODEL, chal_v.version, "promoted_week", str(n))
                record["decision"] = f"promoted v{chal_v.version}"
            else:
                self.client.set_model_version_tag(MODEL, chal_v.version, "rolled_back_week", str(n))
                record["decision"] = f"rolled back v{chal_v.version}, kept v{champ_v.version}"
            self.client.delete_registered_model_alias(MODEL, "challenger")

        # 3. drift check against the training data of the champion that served this week
        ref = reference_for(self.client, champ_v)
        val_acc = float(champ_v.tags.get("validation_accuracy", "nan"))
        d = drift.check(ref, live, data.FEATURES, val_acc, record["champion_live_accuracy"])
        record["drift_alarm"] = d["alarm"]
        record["drift_reasons"] = d["reasons"]
        record["max_psi"] = max(d["psi"].values())

        # 4. scheduled retrain on the last TRAIN_WEEKS weeks from the training store.
        # After a drift alarm, older weeks describe a game that no longer exists,
        # so train on the newest week only.
        span = 1 if d["alarm"] else TRAIN_WEEKS
        weeks = [w for w in range(n - span + 1, n + 1) if w >= 0]
        frames = [self.stored(w) for w in weeks]
        if export_bug:
            frames = [data.week(w, self.seed, minutes_in_seconds=True) for w in weeks]
        current = load("champion")
        label = f"week {weeks[0]}" if len(weeks) == 1 else f"weeks {weeks[0]}-{weeks[-1]}"
        t = train(self.client, frames, label, current)
        record["trained_on_weeks"] = weeks
        record["candidate_holdout_accuracy"] = t["holdout"]["accuracy"]
        if t["champion_on_holdout"]:
            record["champion_holdout_accuracy"] = t["champion_on_holdout"]["accuracy"]
        record["gate_passed"] = t["gate_passed"]
        if t["version"]:
            self.client.set_registered_model_alias(MODEL, "challenger", t["version"])
            record["new_challenger"] = int(t["version"])

        with mlflow.start_run(run_name=f"monitor week {n}"):
            mlflow.log_metrics({k: v for k, v in record.items()
                                if isinstance(v, float)} | {"drift_alarm": int(d["alarm"])})
            mlflow.log_dict(d, "drift.json")
            mlflow.set_tags({"week": str(n), "decision": record.get("decision", "no canary"),
                             "export_bug": str(export_bug)})
        return record


def simulate(home, weeks=12, bug_week=10, seed=2026):
    """Run the bootstrap and `weeks` weekly cycles in `home`.

    Args:
        home: Folder for all state. Use a new folder for each simulation.
        weeks: Number of weeks after week 0.
        bug_week: The week whose export writes minutes as seconds (0 for none).
        seed: Seed for the synthetic data.

    Returns:
        One record per week (week 0 first), as written by `end_of_week()`.
    """
    k = Keeper(home, seed)
    timeline = [k.bootstrap()]
    for n in range(1, weeks + 1):
        timeline.append(k.end_of_week(n, export_bug=(n == bug_week)))
    return timeline


if __name__ == "__main__":
    import sys
    print(json.dumps(simulate(sys.argv[1] if len(sys.argv) > 1 else "zoo-home"), indent=1))
