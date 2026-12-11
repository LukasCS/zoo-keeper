"""The model: scaled features into logistic regression. Small and CPU-only."""
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data import FEATURES


def make():
    return Pipeline([
        ("features", ColumnTransformer([("scale", StandardScaler(), FEATURES)])),
        ("model", LogisticRegression(max_iter=1000)),
    ])


def split(df, seed=0):
    return train_test_split(df, test_size=0.25, random_state=seed, stratify=df["returned"])


def score(model, df):
    proba = model.predict_proba(df)[:, 1]
    return {"accuracy": round(float(accuracy_score(df["returned"], proba >= 0.5)), 4),
            "auc": round(float(roc_auc_score(df["returned"], proba)), 4)}
