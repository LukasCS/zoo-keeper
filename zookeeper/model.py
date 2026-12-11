"""The model: scaled features into logistic regression. Small and CPU-only."""
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data import FEATURES


def make():
    """A new, unfitted pipeline: standard scaling of `data.FEATURES`, then logistic regression."""
    return Pipeline([
        ("features", ColumnTransformer([("scale", StandardScaler(), FEATURES)])),
        ("model", LogisticRegression(max_iter=1000)),
    ])


def split(df, seed=0):
    """Split a frame into 75% training and 25% holdout, stratified on `returned`."""
    return train_test_split(df, test_size=0.25, random_state=seed, stratify=df["returned"])


def score(model, df):
    """Accuracy (threshold 0.5) and ROC AUC of `model` on `df`, rounded to 4 places."""
    proba = model.predict_proba(df)[:, 1]
    return {"accuracy": round(float(accuracy_score(df["returned"], proba >= 0.5)), 4),
            "auc": round(float(roc_auc_score(df["returned"], proba)), 4)}
