"""Titanic KNN and NumPy neural network experiment.

The script reproduces the preprocessing, KNN comparison, NumPy ANN training,
and the figures used in the report. Run with Python 3.12.
"""

from pathlib import Path
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "SimSun",
    "font.size": 10,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "text.color": "black",
    "axes.labelcolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "legend.labelcolor": "black",
    "axes.unicode_minus": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

SEED = 42
ROOT = Path(__file__).resolve().parent
OUT = ROOT
TRAIN_PATH = ROOT / "titanic_student_train_polluted.csv"
TEST_PATH = ROOT / "titanic_student_test_polluted.csv"
TRUTH_PATH = ROOT / "titanic_teacher_test_ground_truth.csv"


def map_pclass(x):
    s = "" if pd.isna(x) else str(x).strip().lower()
    return {
        "1": 1, "first": 1,
        "2": 2, "second": 2,
        "3": 3, "third": 3,
    }.get(s, np.nan)


def map_sex(x):
    s = "" if pd.isna(x) else str(x).strip().lower()
    if s in {"male", "m", "man"}:
        return "male"
    if s in {"female", "f", "woman"}:
        return "female"
    return np.nan


def map_embarked(x):
    s = "" if pd.isna(x) else str(x).strip().lower()
    return {
        "s": "S", "southampton": "S",
        "c": "C", "cherbourg": "C",
        "q": "Q", "queenstown": "Q",
    }.get(s, np.nan)


def structure_clean(df):
    df = df.copy()
    df["Pclass"] = df["Pclass"].map(map_pclass)
    df["Sex"] = df["Sex"].map(map_sex)
    df["Embarked"] = df["Embarked"].map(map_embarked)
    for col in ["Age", "Fare"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df.loc[(df["Age"] <= 0) | (df["Age"] > 100), "Age"] = np.nan
    df.loc[(df["Fare"] < 0) | (df["Fare"] >= 1000), "Fare"] = np.nan
    df.loc[(df["SibSp"] < 0) | (df["SibSp"] > 8), "SibSp"] = np.nan
    df.loc[(df["Parch"] < 0) | (df["Parch"] > 6), "Parch"] = np.nan
    return df.drop(columns="Cabin")


def prepare_data():
    train_raw = pd.read_csv(TRAIN_PATH)
    test_raw = pd.read_csv(TEST_PATH)
    y_train = train_raw.pop("Survived").astype(int)
    y_test = pd.read_csv(TRUTH_PATH)["Survived"].astype(int)

    train = structure_clean(train_raw)
    test = structure_clean(test_raw)

    # Fit all imputation rules on the training set only.
    for col in ["Pclass", "Sex", "Embarked"]:
        mode = train[col].mode().iloc[0]
        train[col] = train[col].fillna(mode)
        test[col] = test[col].fillna(mode)

    age_map = train.groupby(["Pclass", "Sex"])["Age"].median()
    age_fallback = train["Age"].median()

    def fill_age(df):
        group_median = pd.Series(
            pd.MultiIndex.from_frame(df[["Pclass", "Sex"]]).map(age_map),
            index=df.index,
        )
        return df["Age"].fillna(group_median).fillna(age_fallback)

    train["Age"] = fill_age(train)
    test["Age"] = fill_age(test)

    fare_map = train.groupby("Pclass")["Fare"].median()
    fare_fallback = train["Fare"].median()

    def fill_fare(df):
        return (
            df["Fare"]
            .fillna(df["Pclass"].map(fare_map))
            .fillna(fare_fallback)
        )

    train["Fare"] = fill_fare(train)
    test["Fare"] = fill_fare(test)

    for col in ["SibSp", "Parch"]:
        median = train[col].median()
        train[col] = train[col].fillna(median)
        test[col] = test[col].fillna(median)

    for col in ["Pclass", "SibSp", "Parch"]:
        train[col] = train[col].astype(int)
        test[col] = test[col].astype(int)

    for df in (train, test):
        df["Fare_log"] = np.log1p(df["Fare"])
        df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
        df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
        df.drop(columns=["Fare", "SibSp", "Parch"], inplace=True)

    cat_cols = ["Pclass", "Sex", "Embarked"]
    x_train = pd.get_dummies(train, columns=cat_cols, drop_first=True, dtype=int)
    x_test = pd.get_dummies(test, columns=cat_cols, drop_first=True, dtype=int)
    x_test = x_test.reindex(columns=x_train.columns, fill_value=0)

    scale_cols = ["Age", "Fare_log", "FamilySize"]
    scaler = StandardScaler()
    x_train[scale_cols] = scaler.fit_transform(x_train[scale_cols])
    x_test[scale_cols] = scaler.transform(x_test[scale_cols])

    assert x_train.isna().sum().sum() == 0
    assert x_test.isna().sum().sum() == 0
    assert list(x_train.columns) == list(x_test.columns)
    assert len(x_train) == 445 and len(x_test) == 446
    return x_train, x_test, y_train.reset_index(drop=True), y_test.reset_index(drop=True)


def run_knn(x_train, x_test, y_train, y_test):
    params = dict(
        weights="uniform",
        metric="minkowski",
        p=2,
        algorithm="brute",
        n_jobs=1,
    )
    rows = []
    repeat = 20
    for k in [3, 5, 7, 11]:
        model = KNeighborsClassifier(n_neighbors=k, **params)
        model.fit(x_train, y_train)
        model.predict(x_test)  # warm-up
        times = []
        for _ in range(repeat):
            start = time.perf_counter()
            y_pred = model.predict(x_test)
            times.append(time.perf_counter() - start)
        rows.append({
            "k": k,
            "accuracy": accuracy_score(y_test, y_pred),
            "prediction_time_s": float(np.mean(times)),
            "time_std_ms": float(np.std(times) * 1000),
        })
    results = pd.DataFrame(rows)
    best = results.sort_values(
        ["accuracy", "prediction_time_s"], ascending=[False, True]
    ).iloc[0]
    results.to_csv(OUT / "knn_results.csv", index=False)
    return results, int(best["k"])


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def binary_cross_entropy(y, p):
    p = np.clip(p, 1e-8, 1 - 1e-8)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def init_parameters(n_input, n_hidden=16, seed=SEED):
    rng = np.random.default_rng(seed)
    w1 = rng.normal(0, np.sqrt(2.0 / n_input), (n_input, n_hidden))
    b1 = np.zeros((1, n_hidden))
    w2 = rng.normal(0, np.sqrt(1.0 / n_hidden), (n_hidden, 1))
    b2 = np.zeros((1, 1))
    return w1, b1, w2, b2


def forward(x, w1, b1, w2, b2):
    z1 = x @ w1 + b1
    hidden = np.maximum(0, z1)
    probability = sigmoid(hidden @ w2 + b2)
    return z1, hidden, probability


def train_ann(x, y, learning_rate, epochs=1000, n_hidden=16, seed=SEED):
    w1, b1, w2, b2 = init_parameters(x.shape[1], n_hidden, seed)
    losses = []
    m = len(x)
    for _ in range(epochs):
        z1, hidden, probability = forward(x, w1, b1, w2, b2)
        losses.append(binary_cross_entropy(y, probability))

        dz2 = (probability - y) / m
        dw2 = hidden.T @ dz2
        db2 = np.sum(dz2, axis=0, keepdims=True)

        dh = dz2 @ w2.T
        dz1 = dh * (z1 > 0)
        dw1 = x.T @ dz1
        db1 = np.sum(dz1, axis=0, keepdims=True)

        w1 -= learning_rate * dw1
        b1 -= learning_rate * db1
        w2 -= learning_rate * dw2
        b2 -= learning_rate * db2
    return losses, (w1, b1, w2, b2)


def predict_ann(x, params):
    _, _, probability = forward(x, *params)
    return (probability >= 0.5).astype(int).ravel()


def run_ann(x_train, x_test, y_train, y_test):
    x = x_train.to_numpy(dtype=float)
    x_test_array = x_test.to_numpy(dtype=float)
    y = np.asarray(y_train, dtype=float).reshape(-1, 1)
    y_test_array = np.asarray(y_test, dtype=int)

    learning_rates = [0.1, 0.01, 0.001, 0.0001]
    histories = {}
    rows = []

    for lr in learning_rates:
        losses, params = train_ann(x, y, lr)
        y_pred = predict_ann(x_test_array, params)
        histories[lr] = losses
        rows.append({
            "learning_rate": lr,
            "final_train_loss": float(losses[-1]),
            "accuracy": accuracy_score(y_test_array, y_pred),
            "macro_f1": f1_score(y_test_array, y_pred, average="macro"),
            "confusion_matrix": confusion_matrix(y_test_array, y_pred).tolist(),
        })

    results = pd.DataFrame(rows)
    results.drop(columns=["confusion_matrix"]).to_csv(
        OUT / "ann_results.csv", index=False
    )

    plt.figure(figsize=(9, 5.4), dpi=300)
    colors = {0.1: "#c0392b", 0.01: "#e67e22", 0.001: "#2980b9", 0.0001: "#27ae60"}
    for lr in learning_rates:
        acc = results.loc[results["learning_rate"] == lr, "accuracy"].iloc[0]
        plt.plot(
            np.arange(1, 1001), histories[lr], linewidth=2, color=colors[lr],
            label=f"学习率={lr:g}（测试准确率={acc:.3f}）",
        )
    plt.xlabel("训练轮数")
    plt.ylabel("训练集二元交叉熵损失")
    plt.title("四种学习率下的训练损失曲线")
    plt.legend(frameon=False)
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(OUT / "ann_loss_curves.png", bbox_inches="tight")
    plt.close()
    return results


def make_missingness_figure():
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    columns = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Cabin", "Embarked"]
    train_missing = [int(train[c].isna().sum()) for c in columns]
    test_missing = [int(test[c].isna().sum()) for c in columns]
    x = np.arange(len(columns))
    width = 0.38
    fig, ax = plt.subplots(figsize=(9, 5.0), dpi=300)
    bars1 = ax.bar(x - width / 2, train_missing, width, label="训练集", color="#2E5A88")
    bars2 = ax.bar(x + width / 2, test_missing, width, label="测试集", color="#D9822B")
    ax.set_xticks(x)
    ax.set_xticklabels(columns)
    ax.set_ylabel("缺失值数量")
    ax.set_title("清洗前各列缺失值数量")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)
    for bars in (bars1, bars2):
        for bar in bars:
            height = bar.get_height()
            if height > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, height + 5,
                        str(int(height)), ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "missing_values_before_cleaning.png", bbox_inches="tight")
    plt.close(fig)


def make_comparison_figure(knn_results, ann_results):
    knn_acc = 100 * knn_results.loc[knn_results["k"] == 7, "accuracy"].iloc[0]
    ann_acc = 100 * ann_results.loc[ann_results["learning_rate"] == 0.1, "accuracy"].iloc[0]
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=300)
    bars = ax.bar(["KNN（k=7）", "ANN（学习率=0.1）"], [knn_acc, ann_acc],
                  color=["#2E5A88", "#C0392B"], width=0.55)
    ax.set_ylim(0, 100)
    ax.set_ylabel("测试准确率（%）")
    ax.set_title("两种模型最佳测试准确率")
    ax.grid(axis="y", alpha=0.2)
    for bar, value in zip(bars, [knn_acc, ann_acc]):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 1.8,
                f"{value:.2f}%", ha="center", va="bottom", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "model_accuracy_comparison.png", bbox_inches="tight")
    plt.close(fig)


def main():
    x_train, x_test, y_train, y_test = prepare_data()
    print("Processed data:", x_train.shape, x_test.shape)
    print("Features:", list(x_train.columns))

    make_missingness_figure()
    knn_results, best_k = run_knn(x_train, x_test, y_train, y_test)
    ann_results = run_ann(x_train, x_test, y_train, y_test)
    make_comparison_figure(knn_results, ann_results)

    print("\nKNN results:\n", knn_results.to_string(index=False))
    print("\nBest k:", best_k)
    print("\nANN results:\n",
          ann_results.drop(columns=["confusion_matrix"]).to_string(index=False))


if __name__ == "__main__":
    main()