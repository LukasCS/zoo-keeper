"""Zoo Keeper: a player-return model that retrains itself every week,
watches for drift, and ships each new version as a canary first."""
import os

# Set before MLflow is imported: no telemetry, and no hint lines for coding tools.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("DO_NOT_TRACK", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
