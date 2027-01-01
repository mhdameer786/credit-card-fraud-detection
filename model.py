"""Training and scoring. Run: python model.py [creditcard.csv]"""
import sys
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

SEED = 42


def demo_data(n=40000, fraud_rate=0.01):
    """Synthetic card payments. Not real customer data."""
    rng = np.random.default_rng(SEED)
    y = (rng.random(n) < fraud_rate).astype(int)
    pick = lambda normal, fraud: np.where(y == 1, fraud, normal)
    return pd.DataFrame({
        "amount": pick(rng.lognormal(3.5, 1, n), rng.lognormal(5, 1.2, n)).round(2),
        "hour": pick(rng.normal(14, 4, n), rng.normal(3, 5, n)).astype(int) % 24,
        "km_from_home": pick(rng.exponential(12, n), rng.exponential(150, n)).round(1),
        "payments_last_24h": pick(rng.poisson(2, n), rng.poisson(6, n)),
        "new_device": (rng.random(n) < pick(0.05, 0.55)).astype(int),
        "foreign_country": (rng.random(n) < pick(0.04, 0.4)).astype(int),
        "Class": y,
    })


def check(df):
    if "Class" not in df:
        raise ValueError("The file needs a 'Class' column (1 = fraud, 0 = genuine).")
    df = df.select_dtypes("number").dropna()
    counts = df["Class"].value_counts()
    if set(counts.index) != {0, 1} or counts.min() < 30 or df.shape[1] < 2:
        raise ValueError("Need numeric features and at least 30 rows each of Class 0 and 1.")
    return df


def pick_threshold(y, p, target_recall):
    """Highest cut-off that still catches the target share of fraud."""
    fraud_scores = np.sort(p[y == 1])[::-1]
    k = int(np.ceil(target_recall * len(fraud_scores))) - 1
    return float(fraud_scores[k])


def train(df, target_recall=0.92):
    df = check(df)
    X, y = df.drop(columns="Class"), df["Class"].astype(int).to_numpy()
    # 60% train, 20% validation (choose model and cut-off), 20% untouched test
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.4, stratify=y, random_state=SEED)
    X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=SEED)
    models = {
        "Logistic Regression": lambda: LogisticRegression(max_iter=2000),
        "Random Forest": lambda: RandomForestClassifier(100, min_samples_leaf=3, n_jobs=-1, random_state=SEED),
        "XGBoost": lambda: XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.08,
                                         eval_metric="aucpr", n_jobs=-1, random_state=SEED),
    }
    samplers = {
        "SMOTE": lambda: SMOTE(sampling_strategy=0.2, random_state=SEED),
        "Undersampling": lambda: RandomUnderSampler(sampling_strategy=0.2, random_state=SEED),
    }
    rows, fitted = [], {}
    for m, make_model in models.items():
        for s, make_sampler in samplers.items():
            # the pipeline resamples training rows only, so nothing leaks into evaluation
            pipe = Pipeline([("scale", StandardScaler()), ("sample", make_sampler()),
                             ("model", make_model())]).fit(X_tr, y_tr)
            name = f"{m} + {s}"
            p_va = pipe.predict_proba(X_va)[:, 1]
            p_te = pipe.predict_proba(X_te)[:, 1]
            t = pick_threshold(y_va, p_va, target_recall)
            pred = p_te >= t
            rows.append({"model": name,
                         "validation PR-AUC": average_precision_score(y_va, p_va),
                         "test precision": precision_score(y_te, pred, zero_division=0),
                         "test recall": recall_score(y_te, pred),
                         "test ROC-AUC": roc_auc_score(y_te, p_te)})
            fitted[name] = (pipe, t, p_va, p_te)
    table = pd.DataFrame(rows).sort_values("validation PR-AUC", ascending=False)
    best = table.iloc[0]["model"]
    pipe, review_at, p_va, p_te = fitted[best]
    # Block only where validation precision is at least 98%
    block_at = 1.01
    for t in np.unique(p_va[p_va >= review_at]):
        if y_va[p_va >= t].mean() >= 0.98:
            block_at = float(t)
            break
    return {"pipe": pipe, "name": best, "table": table, "review_at": review_at,
            "block_at": block_at, "features": list(X.columns),
            "X_test": X_te.reset_index(drop=True), "y_test": y_te, "p_test": p_te}


def decide(p, review_at, block_at):
    return np.select([p >= block_at, p >= review_at], ["Block", "Review"], "Approve")


def outcome(y, p, t):
    tn, fp, fn, tp = confusion_matrix(y, p >= t, labels=[0, 1]).ravel()
    return {"fraud caught": int(tp), "fraud missed": int(fn), "genuine flagged": int(fp)}


if __name__ == "__main__":
    import joblib
    r = train(pd.read_csv(sys.argv[1]) if len(sys.argv) > 1 else demo_data())
    print(r["table"].round(3).to_string(index=False))
    print(f"\nBest: {r['name']} | review >= {r['review_at']:.3f} | block >= {r['block_at']:.3f}")
    print(outcome(r["y_test"], r["p_test"], r["review_at"]))
    joblib.dump({k: r[k] for k in ("pipe", "features", "review_at", "block_at")}, "fraud_model.joblib")
