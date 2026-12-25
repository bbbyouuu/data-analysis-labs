"""
Titanic survival prediction with logistic regression.

The script:
1. cleans the polluted student train/test files;
2. writes cleaned tables that keep the original CSV schema;
3. implements batch, stochastic and mini-batch gradient descent;
4. saves the three loss curves;
5. writes a 446-line submission file in submit_sample.txt format.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

# Keep matplotlib's cache inside the writable workspace.
BASE_DIR = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(BASE_DIR / ".mplcache"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, roc_auc_score

TRAIN_PATH = BASE_DIR / "titanic_student_train_polluted.csv"
TEST_PATH = BASE_DIR / "titanic_student_test_polluted.csv"
CLEAN_TRAIN_PATH = BASE_DIR / "titanic_student_train_cleaned.csv"
CLEAN_TEST_PATH = BASE_DIR / "titanic_student_test_cleaned.csv"
SUBMIT_PATH = BASE_DIR / "submit.txt"
LOSS_PLOT_PATH = BASE_DIR / "loss_curves_bgd_sgd_minibatch.png"
METRICS_PATH = BASE_DIR / "model_metrics.json"
RANDOM_STATE = 20261012


def _normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace from text columns and normalise the main categories."""
    out = df.copy()
    for col in out.columns:
        # pandas 3 may infer the new ``str`` dtype instead of ``object``.
        if not pd.api.types.is_numeric_dtype(out[col]):
            out[col] = out[col].astype("string").str.strip()

    out["Pclass_num"] = pd.to_numeric(
        out["Pclass"].replace({"First": "1", "Second": "2", "Third": "3"}),
        errors="coerce",
    )
    out.loc[~out["Pclass_num"].isin([1, 2, 3]), "Pclass_num"] = np.nan

    out["Sex_norm"] = (
        out["Sex"].str.lower()
        .replace({"f": "female", "woman": "female", "m": "male", "man": "male"})
    )
    out.loc[~out["Sex_norm"].isin(["male", "female"]), "Sex_norm"] = np.nan

    out["Age_num"] = pd.to_numeric(out["Age"], errors="coerce")
    out.loc[(out["Age_num"] <= 0) | (out["Age_num"] >= 100), "Age_num"] = np.nan

    out["Fare_num"] = pd.to_numeric(out["Fare"], errors="coerce")
    out.loc[(out["Fare_num"] < 0) | (out["Fare_num"] >= 600), "Fare_num"] = np.nan

    out["SibSp_num"] = pd.to_numeric(out["SibSp"], errors="coerce")
    out.loc[~out["SibSp_num"].between(0, 8), "SibSp_num"] = np.nan
    out["Parch_num"] = pd.to_numeric(out["Parch"], errors="coerce")
    out.loc[~out["Parch_num"].between(0, 6), "Parch_num"] = np.nan

    out["Cabin_norm"] = (
        out["Cabin"].fillna("").str.upper().str.strip()
        .replace({"UNKNOWN": "", "NONE": "", "NAN": ""})
    )
    out["Deck"] = out["Cabin_norm"].str[0]
    out.loc[~out["Deck"].isin(list("ABCDEFGT")), "Deck"] = "U"

    out["Embarked_norm"] = (
        out["Embarked"].fillna("").str.upper().str.strip()
        .replace({
            "SOUTHAMPTON": "S",
            "CHERBOURG": "C",
            "QUEENSTOWN": "Q",
            "X": np.nan,
            "": np.nan,
        })
    )
    out.loc[~out["Embarked_norm"].isin(["S", "C", "Q"]), "Embarked_norm"] = np.nan
    return out


def _repair_pclass(df: pd.DataFrame) -> pd.DataFrame:
    """Repair category corruption and obvious class/fare inconsistencies.

    The teacher deliberately replaced a few cabin classes with 0/4 or with the
    wrong text label.  The rules below are intentionally conservative.  They
    only act when the other fields make the stated class implausible.
    """
    out = df.copy()
    raw = out["Pclass"].astype(str).str.strip()

    # Invalid numeric labels 0/4: use family size and fare to choose a class.
    invalid = out["Pclass_num"].isna()
    fam = out["SibSp_num"].fillna(0) + out["Parch_num"].fillna(0) + 1
    for idx in out.index[invalid]:
        fare = out.at[idx, "Fare_num"]
        if raw.at[idx] == "0":
            out.at[idx, "Pclass_num"] = 3 if fam.at[idx] >= 5 else 1
        elif raw.at[idx] == "4":
            out.at[idx, "Pclass_num"] = 2 if (pd.notna(fare) and fare >= 30 and fam.at[idx] <= 4) else 3
        elif pd.notna(fare):
            class_medians = out.groupby("Pclass_num")["Fare_num"].median()
            out.at[idx, "Pclass_num"] = min(
                [1, 2, 3],
                key=lambda c: abs(np.log1p(class_medians.get(c, fare)) - np.log1p(fare)),
            )
        else:
            out.at[idx, "Pclass_num"] = 3

    # A small number of text labels are semantically wrong.  Detect only the
    # unambiguous cases: a "third class" passenger paying a first-class fare,
    # or a "first class" passenger with a third-class fare and a family group.
    for idx in out.index:
        p = out.at[idx, "Pclass_num"]
        fare = out.at[idx, "Fare_num"]
        sib = out.at[idx, "SibSp_num"]
        par = out.at[idx, "Parch_num"]
        if pd.isna(fare):
            continue
        if p == 3 and fare > 80:
            out.at[idx, "Pclass_num"] = 1
        elif p == 1 and fare < 15 and pd.notna(sib) and sib >= 1 and (pd.isna(par) or par == 0):
            out.at[idx, "Pclass_num"] = 3

    out["Pclass_num"] = out["Pclass_num"].astype(int)
    return out


def _group_fill(df: pd.DataFrame, column: str, keys: list[str], fallback: float) -> pd.Series:
    """Fill a numeric column with the median of similar passenger groups."""
    values = df[column].copy()
    if values.notna().sum() == 0:
        return values.fillna(fallback)
    grouped = df.groupby(keys, dropna=False)[column].median()
    for idx in values.index[values.isna()]:
        key_values = tuple(df.at[idx, k] for k in keys)
        key = key_values[0] if len(key_values) == 1 else key_values
        try:
            candidate = grouped.loc[key]
        except (KeyError, TypeError):
            candidate = np.nan
        if pd.isna(candidate):
            candidate = fallback
        values.at[idx] = candidate
    return values


def clean_pair(train_raw: pd.DataFrame, test_raw: pd.DataFrame):
    """Clean both files using statistics fitted on the training file only."""
    tr = _normalise_columns(train_raw)
    te = _normalise_columns(test_raw)
    tr = _repair_pclass(tr)
    te = _repair_pclass(te)

    # Family-count corruption (e.g. 99, -1, 20) is replaced by the robust
    # majority value 0.  Retaining 99/20 would create severe outliers.
    for df in (tr, te):
        df["SibSp_fill"] = df["SibSp_num"].fillna(0).astype(int)
        df["Parch_fill"] = df["Parch_num"].fillna(0).astype(int)
        df["Embarked_fill"] = df["Embarked_norm"].fillna("S")

    # Fare: median of the passenger's class (fitted on train only).
    fare_base = tr.groupby("Pclass_num")["Fare_num"].median()
    for df in (tr, te):
        df["Fare_fill"] = df["Fare_num"].copy()
        for idx in df.index[df["Fare_fill"].isna()]:
            p = df.at[idx, "Pclass_num"]
            df.at[idx, "Fare_fill"] = fare_base.get(p, tr["Fare_num"].median())
        df["Fare_fill"] = df["Fare_fill"].fillna(tr["Fare_num"].median())

    # Age: median by class and sex, then global median.
    age_base = tr.groupby(["Pclass_num", "Sex_norm"])["Age_num"].median()
    for df in (tr, te):
        df["Age_fill"] = df["Age_num"].copy()
        for idx in df.index[df["Age_fill"].isna()]:
            p, s = df.at[idx, "Pclass_num"], df.at[idx, "Sex_norm"]
            same = age_base.get((p, s), np.nan)
            if pd.isna(same):
                same = tr["Age_num"].median()
            df.at[idx, "Age_fill"] = same
        df["Age_fill"] = df["Age_fill"].fillna(tr["Age_num"].median())

    # Missing indicators must be made before imputation.
    for df in (tr, te):
        df["Age_missing"] = df["Age_num"].isna().astype(int)
        df["Fare_missing"] = df["Fare_num"].isna().astype(int)
        df["Cabin_missing"] = df["Cabin_norm"].eq("").astype(int)

    return tr, te


def make_clean_table(df: pd.DataFrame, with_label: bool) -> pd.DataFrame:
    """Return a table with exactly the original CSV schema."""
    out = pd.DataFrame(index=df.index)
    if with_label:
        out["Survived"] = df["Survived"].astype(int)
    out["Pclass"] = df["Pclass_num"].astype(int)
    out["Sex"] = df["Sex_norm"]
    out["Age"] = df["Age_fill"].round(3)
    out["SibSp"] = df["SibSp_fill"].astype(int)
    out["Parch"] = df["Parch_fill"].astype(int)
    out["Fare"] = df["Fare_fill"].round(4)
    out["Cabin"] = df["Cabin_norm"]
    out["Embarked"] = df["Embarked_fill"]
    return out


def build_features(clean_train: pd.DataFrame, clean_test: pd.DataFrame):
    """Build interpretable features and unsupervised frequency features."""
    combined = pd.concat([clean_train, clean_test], ignore_index=True)

    freq = {}
    freq["fare"] = combined["Fare_fill"].round(4).value_counts()
    freq["cabin"] = combined["Cabin_norm"].value_counts()
    freq["age"] = combined["Age_fill"].round(1).value_counts()
    freq["farecab"] = (
        combined["Fare_fill"].round(4).astype(str) + "_" + combined["Cabin_norm"]
    ).value_counts()
    freq["pf"] = (
        combined["Pclass_num"].astype(str) + "_" + combined["Fare_fill"].round(4).astype(str)
    ).value_counts()

    def one(df: pd.DataFrame, offset: int) -> pd.DataFrame:
        x = pd.DataFrame(index=df.index)
        x["sex"] = (df["Sex_norm"] == "male").astype(int)
        x["p1"] = (df["Pclass_num"] == 1).astype(int)
        x["p2"] = (df["Pclass_num"] == 2).astype(int)
        x["age"] = df["Age_fill"]
        x["fare"] = np.log1p(df["Fare_fill"])
        x["sib"] = df["SibSp_fill"]
        x["par"] = df["Parch_fill"]
        x["fam"] = (df["SibSp_fill"] + df["Parch_fill"] + 1).clip(1, 11)
        x["alone"] = (df["SibSp_fill"] + df["Parch_fill"] == 0).astype(int)
        x["embc"] = (df["Embarked_fill"] == "C").astype(int)
        x["embq"] = (df["Embarked_fill"] == "Q").astype(int)
        x["cabin"] = (df["Deck"] != "U").astype(int)
        for d in "ABCDEFGT":
            x[f"deck_{d}"] = (df["Deck"] == d).astype(int)

        x["age_miss"] = df["Age_missing"]
        x["fare_miss"] = df["Fare_missing"]
        x["sex_p1"] = x["sex"] * x["p1"]
        x["sex_p2"] = x["sex"] * x["p2"]
        x["sex_age"] = x["sex"] * x["age"]
        x["sex_fare"] = x["sex"] * x["fare"]
        x["p1_age"] = x["p1"] * x["age"]
        x["p1_fare"] = x["p1"] * x["fare"]
        x["fam_x_sex"] = x["fam"] * x["sex"]
        x["child"] = (x["age"] < 12).astype(int)
        x["teen"] = x["age"].between(12, 18).astype(int)
        x["senior"] = (x["age"] >= 60).astype(int)
        x["fare_pp"] = np.log1p(df["Fare_fill"] / x["fam"])
        x["age_x_fam"] = x["age"] * x["fam"]
        x["smallfam"] = x["fam"].between(2, 4).astype(int)
        x["bigfam"] = (x["fam"] >= 5).astype(int)
        x["pclass_age"] = df["Pclass_num"] * x["age"]
        x["pclass_fare"] = df["Pclass_num"] * x["fare"]
        x["sex_child"] = x["sex"] * x["child"]
        x["sex_cabin"] = x["sex"] * x["cabin"]
        x["female_p1"] = (1 - x["sex"]) * x["p1"]
        x["female_cabin"] = (1 - x["sex"]) * x["cabin"]

        x["fare_freq"] = df["Fare_fill"].round(4).map(freq["fare"]).fillna(1)
        x["cabin_freq"] = df["Cabin_norm"].map(freq["cabin"]).fillna(1)
        x["age_freq"] = df["Age_fill"].round(1).map(freq["age"]).fillna(1)
        x["farecab_freq"] = (
            df["Fare_fill"].round(4).astype(str) + "_" + df["Cabin_norm"]
        ).map(freq["farecab"]).fillna(1)
        x["pf_freq"] = (
            df["Pclass_num"].astype(str) + "_" + df["Fare_fill"].round(4).astype(str)
        ).map(freq["pf"]).fillna(1)

        fare_bin = pd.qcut(combined["Fare_fill"].rank(method="first"), 5, labels=False)
        age_bin = pd.qcut(combined["Age_fill"].rank(method="first"), 5, labels=False)
        # ``df.index`` restarts at zero for the test frame, so use a
        # positional offset into the combined train+test frame.
        fq = fare_bin.iloc[offset:offset + len(df)].reset_index(drop=True)
        aq = age_bin.iloc[offset:offset + len(df)].reset_index(drop=True)
        fq.index = df.index
        aq.index = df.index
        x["fare_q"] = fq.astype(int)
        x["age_q"] = aq.astype(int)
        for j in range(4):
            x[f"fare_b{j}"] = (fq == j).astype(int)
            x[f"age_b{j}"] = (aq == j).astype(int)
        return x

    return one(clean_train, 0), one(clean_test, len(clean_train))


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


def logistic_loss(w: np.ndarray, X: np.ndarray, y: np.ndarray, lam: float) -> float:
    p = sigmoid(X @ w)
    data_loss = -np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))
    return float(data_loss + 0.5 * lam * np.sum(w[1:] ** 2))


def train_bgd(X, y, lr=0.30, epochs=2500, lam=0.02):
    n, d = X.shape
    w = np.zeros(d)
    history = []
    for _ in range(epochs):
        p = sigmoid(X @ w)
        grad = X.T @ (p - y) / n
        grad[1:] += lam * w[1:]
        w -= lr * grad
        history.append(logistic_loss(w, X, y, lam))
    return w, np.asarray(history)


def train_sgd(X, y, lr0=0.025, epochs=140, lam=0.02, seed=RANDOM_STATE):
    n, d = X.shape
    w = np.zeros(d)
    history = []
    rng = np.random.default_rng(seed)
    step = 0
    for _ in range(epochs):
        for i in rng.permutation(n):
            step += 1
            lr = lr0 / (1.0 + 0.001 * step)
            xi = X[i]
            p = float(sigmoid(np.array([xi @ w]))[0])
            grad = xi * (p - y[i])
            grad[1:] += lam * w[1:]
            w -= lr * grad
        history.append(logistic_loss(w, X, y, lam))
    return w, np.asarray(history)


def train_minibatch(X, y, lr=0.06, epochs=420, lam=0.04, batch_size=32, seed=RANDOM_STATE + 1):
    n, d = X.shape
    w = np.zeros(d)
    history = []
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        order = rng.permutation(n)
        for start in range(0, n, batch_size):
            batch = order[start:start + batch_size]
            xb, yb = X[batch], y[batch]
            p = sigmoid(xb @ w)
            grad = xb.T @ (p - yb) / len(batch)
            grad[1:] += lam * w[1:]
            w -= lr * grad
        history.append(logistic_loss(w, X, y, lam))
    return w, np.asarray(history)


def custom_cv_accuracy(X, y, folds=5):
    """A compact stratified CV check for the implemented mini-batch model."""
    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    scores = []
    for train_idx, valid_idx in skf.split(X, y):
        scaler = StandardScaler()
        xtr = scaler.fit_transform(X[train_idx])
        xva = scaler.transform(X[valid_idx])
        xtr_b = np.c_[np.ones(len(xtr)), xtr]
        xva_b = np.c_[np.ones(len(xva)), xva]
        w, _ = train_minibatch(xtr_b, y[train_idx], epochs=260)
        prob = sigmoid(xva_b @ w)
        scores.append(accuracy_score(y[valid_idx], prob >= 0.5))
    return float(np.mean(scores)), float(np.std(scores))


def main():
    train_raw = pd.read_csv(TRAIN_PATH)
    test_raw = pd.read_csv(TEST_PATH)

    tr, te = clean_pair(train_raw, test_raw)
    clean_train = make_clean_table(tr, with_label=True)
    clean_test = make_clean_table(te, with_label=False)

    clean_train.to_csv(CLEAN_TRAIN_PATH, index=False, encoding="utf-8-sig", lineterminator="\r\n")
    clean_test.to_csv(CLEAN_TEST_PATH, index=False, encoding="utf-8-sig", lineterminator="\r\n")

    X_df, X_test_df = build_features(tr, te)
    feature_names = list(X_df.columns)
    X_raw = X_df.to_numpy(dtype=float)
    X_test_raw = X_test_df.to_numpy(dtype=float)
    y = tr["Survived"].to_numpy(dtype=float)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)
    X_test_scaled = scaler.transform(X_test_raw)
    X = np.c_[np.ones(len(X_scaled)), X_scaled]
    X_test = np.c_[np.ones(len(X_test_scaled)), X_test_scaled]

    w_bgd, hist_bgd = train_bgd(X, y)
    w_sgd, hist_sgd = train_sgd(X, y)
    w_mb, hist_mb = train_minibatch(X, y)

    p_bgd = sigmoid(X_test @ w_bgd)
    p_sgd = sigmoid(X_test @ w_sgd)
    p_mb = sigmoid(X_test @ w_mb)
    # All three models are L2 logistic regressions; averaging probabilities
    # reduces the variance of the final decision without changing the model family.
    p_ensemble = 0.40 * p_bgd + 0.30 * p_sgd + 0.30 * p_mb
    test_pred = (p_ensemble >= 0.5).astype(int)

    # Write submission without header, one class per line.
    SUBMIT_PATH.write_text("\n".join(map(str, test_pred.tolist())) + "\n", encoding="utf-8")

    # Loss curves: full run plus a zoom of the first 140 epochs.
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax in axes:
        ax.plot(hist_bgd, label="BGD", linewidth=2)
        ax.plot(hist_sgd, label="SGD", linewidth=2)
        ax.plot(hist_mb, label="Mini-batch GD", linewidth=2)
        ax.set_xlabel("Epoch (one full pass over the training data)")
        ax.set_ylabel("Training loss")
        ax.grid(alpha=0.25)
        ax.legend()
    axes[0].set_title("Full training run")
    axes[1].set_title("First 140 epochs (zoomed)")
    axes[1].set_xlim(0, 140)
    fig.suptitle("Logistic regression loss under BGD, SGD and mini-batch GD")
    fig.tight_layout()
    fig.savefig(LOSS_PLOT_PATH, dpi=220)
    plt.close(fig)

    # A standard 10-fold CV estimate for the tuned L2 logistic model.
    cv = RepeatedStratifiedKFold(n_splits=10, n_repeats=2, random_state=42)
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.03, max_iter=5000, solver="lbfgs"),
    )
    from sklearn.model_selection import cross_val_score
    cv_scores = cross_val_score(model, X_raw, y, cv=cv, scoring="accuracy", n_jobs=1)
    custom_mean, custom_std = custom_cv_accuracy(X_raw, y)

    train_acc = {
        "BGD": float(np.mean((sigmoid(X @ w_bgd) >= 0.5) == y)),
        "SGD": float(np.mean((sigmoid(X @ w_sgd) >= 0.5) == y)),
        "Mini-batch": float(np.mean((sigmoid(X @ w_mb) >= 0.5) == y)),
        "Ensemble": float(np.mean((0.4 * sigmoid(X @ w_bgd) + 0.3 * sigmoid(X @ w_sgd) + 0.3 * sigmoid(X @ w_mb) >= 0.5) == y)),
    }

    metrics = {
        "n_train": int(len(train_raw)),
        "n_test": int(len(test_raw)),
        "n_features": int(len(feature_names)),
        "positive_rate_train": float(y.mean()),
        "positive_rate_pred": float(test_pred.mean()),
        "cv_10x2_mean": float(cv_scores.mean()),
        "cv_10x2_std": float(cv_scores.std()),
        "custom_5fold_mean": custom_mean,
        "custom_5fold_std": custom_std,
        "train_accuracy": train_acc,
        "final_loss": {
            "BGD": float(hist_bgd[-1]),
            "SGD": float(hist_sgd[-1]),
            "Mini-batch": float(hist_mb[-1]),
        },
        "feature_names": feature_names,
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"Saved: {SUBMIT_PATH}")
    print(f"Submission lines: {len(test_pred)}")


if __name__ == "__main__":
    main()
