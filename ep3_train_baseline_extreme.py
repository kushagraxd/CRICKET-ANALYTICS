import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =========================
# CONFIG
# =========================
DATA_PATH = "data/processed/match_state_ball.csv"

MODEL_DIR = "outputs/models"
PLOTS_DIR = "outputs/plots"
REPORT_DIR = "outputs/reports"

MODEL_OUT_JSON = os.path.join(MODEL_DIR, "baseline_logreg.json")
METRICS_OUT_TXT = os.path.join(REPORT_DIR, "ep3_metrics.txt")

SEED = 42
TEST_MATCH_FRAC = 0.2

FEATURES = [
    "runs_remaining",
    "balls_remaining",
    "wickets_remaining",
    "CRR",
    "RRR",
    "pressure",
    "last_12_runs",
    "last_12_wkts",
]
TARGET_COL = "chase_win"


# =========================
# UTILS
# =========================
def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def sigmoid(z):
    z = np.clip(z, -35, 35)
    return 1.0 / (1.0 + np.exp(-z))

def standardize_fit(X):
    mu = X.mean(axis=0)
    sigma = X.std(axis=0)
    sigma = np.where(sigma == 0, 1.0, sigma)
    return mu, sigma

def standardize_apply(X, mu, sigma):
    return (X - mu) / sigma

def train_test_split_by_match(df, test_frac=0.2, seed=42):
    rng = np.random.default_rng(seed)
    match_ids = df["match_id"].dropna().unique()
    rng.shuffle(match_ids)
    n_test = int(np.ceil(len(match_ids) * test_frac))
    test_ids = set(match_ids[:n_test])
    train_df = df[~df["match_id"].isin(test_ids)].copy()
    test_df = df[df["match_id"].isin(test_ids)].copy()
    return train_df, test_df

def log_loss(y_true, p_pred, eps=1e-12):
    p = np.clip(p_pred, eps, 1 - eps)
    return -np.mean(y_true * np.log(p) + (1 - y_true) * np.log(1 - p))

def brier_score(y_true, p_pred):
    return np.mean((p_pred - y_true) ** 2)

def auc_roc(y_true, p_pred):
    y_true = np.asarray(y_true, dtype=int)
    p_pred = np.asarray(p_pred, dtype=float)
    order = np.argsort(-p_pred)
    y = y_true[order]
    pos = (y == 1).sum()
    neg = (y == 0).sum()
    if pos == 0 or neg == 0:
        return np.nan
    tps = np.cumsum(y == 1)
    fps = np.cumsum(y == 0)
    tpr = tps / pos
    fpr = fps / neg
    return np.trapz(tpr, fpr)

def accuracy(y_true, p_pred, threshold=0.5):
    y_hat = (p_pred >= threshold).astype(int)
    return (y_hat == y_true).mean()

def plot_calibration(y_true, p_pred, filename):
    df = pd.DataFrame({"y": y_true, "p": p_pred}).dropna()
    df["bin"] = pd.cut(df["p"], bins=np.linspace(0, 1, 11), include_lowest=True)
    agg = df.groupby("bin").agg(avg_p=("p", "mean"), win_rate=("y", "mean"), n=("y", "size")).reset_index()
    plt.figure()
    plt.plot([0, 1], [0, 1])
    plt.scatter(agg["avg_p"], agg["win_rate"])
    plt.xlabel("Average predicted probability")
    plt.ylabel("Actual win rate")
    plt.title("Calibration (Reliability Diagram)")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, filename), dpi=220)
    plt.close()

def plot_roc(y_true, p_pred, filename):
    y_true = np.asarray(y_true, dtype=int)
    p_pred = np.asarray(p_pred, dtype=float)
    order = np.argsort(-p_pred)
    y = y_true[order]
    pos = (y == 1).sum()
    neg = (y == 0).sum()
    if pos == 0 or neg == 0:
        return
    tps = np.cumsum(y == 1)
    fps = np.cumsum(y == 0)
    tpr = tps / pos
    fpr = fps / neg
    plt.figure()
    plt.plot(fpr, tpr)
    plt.plot([0, 1], [0, 1])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, filename), dpi=220)
    plt.close()

def plot_coefficients(feature_names, weights, filename):
    w = np.asarray(weights[1:], dtype=float)  # skip bias
    order = np.argsort(np.abs(w))[::-1]
    names = [feature_names[i] for i in order]
    vals = w[order]
    plt.figure()
    plt.bar(range(len(vals)), vals)
    plt.xticks(range(len(vals)), names, rotation=45, ha="right")
    plt.ylabel("Coefficient (standardized)")
    plt.title("Baseline Logistic Regression Coefficients")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, filename), dpi=220)
    plt.close()

def plot_one_match_probability_curve(df_one_match, p_pred, filename):
    tmp = df_one_match.copy()
    tmp = tmp.sort_values("legal_balls_bowled")
    plt.figure()
    plt.plot(tmp["legal_balls_bowled"], p_pred)
    plt.xlabel("Legal balls bowled in chase")
    plt.ylabel("Predicted win probability")
    plt.title(f"Win Probability Curve — match_id {int(tmp['match_id'].iloc[0])}")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, filename), dpi=220)
    plt.close()


# =========================
# MODEL: Logistic Regression (pure numpy)
# =========================
def fit_logistic_regression(X, y, lr=0.05, epochs=900, l2=0.5):
    n, d = X.shape
    Xb = np.hstack([np.ones((n, 1)), X])
    w = np.zeros(d + 1)
    for _ in range(epochs):
        p = sigmoid(Xb @ w)
        grad = (Xb.T @ (p - y)) / n
        reg = np.r_[0.0, l2 * w[1:]]  # don't regularize bias
        w -= lr * (grad + reg)
    return w

def predict_proba(X, weights):
    n = X.shape[0]
    Xb = np.hstack([np.ones((n, 1)), X])
    return sigmoid(Xb @ weights)


# =========================
# EXTRA: what-if simulator
# =========================
def simulate_what_if(sample_row, mu, sigma, weights):
    """
    Take a single row (Series) and show how win prob changes if we tweak values.
    """
    base = sample_row.copy()

    def proba_from_row(row):
        x = row[FEATURES].to_numpy(dtype=float)
        x_s = (x - mu) / sigma
        return float(predict_proba(x_s.reshape(1, -1), weights)[0])

    base_p = proba_from_row(base)

    # Scenario A: remove 10 runs remaining (easier chase)
    a = base.copy()
    a["runs_remaining"] = max(0, a["runs_remaining"] - 10)
    a["RRR"] = (a["runs_remaining"] / max(1, a["balls_remaining"])) * 6.0
    a["pressure"] = a["RRR"] - a["CRR"]
    a_p = proba_from_row(a)

    # Scenario B: lose 1 wicket (harder chase)
    b = base.copy()
    b["wickets_remaining"] = max(0, b["wickets_remaining"] - 1)
    b_p = proba_from_row(b)

    return base_p, a_p, b_p


# =========================
# MAIN
# =========================
def main():
    ensure_dir(MODEL_DIR)
    ensure_dir(PLOTS_DIR)
    ensure_dir(REPORT_DIR)

    print("Loading:", DATA_PATH)
    df = pd.read_csv(DATA_PATH)

    required = ["match_id", "legal_balls_bowled", TARGET_COL] + FEATURES
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in match_state_ball.csv: {missing}")

    # Mini data audit (extra credibility)
    work = df[required].replace([np.inf, -np.inf], np.nan).dropna().copy()
    n_matches = work["match_id"].nunique()
    base_winrate = work.groupby("match_id")[TARGET_COL].max().mean()

    # Split by match_id
    train_df, test_df = train_test_split_by_match(work, test_frac=TEST_MATCH_FRAC, seed=SEED)

    X_train = train_df[FEATURES].to_numpy(dtype=float)
    y_train = train_df[TARGET_COL].to_numpy(dtype=int)
    X_test = test_df[FEATURES].to_numpy(dtype=float)
    y_test = test_df[TARGET_COL].to_numpy(dtype=int)

    # Standardize
    mu, sigma = standardize_fit(X_train)
    X_train_s = standardize_apply(X_train, mu, sigma)
    X_test_s = standardize_apply(X_test, mu, sigma)

    # Train model
    weights = fit_logistic_regression(X_train_s, y_train, lr=0.05, epochs=900, l2=0.5)

    # Predict
    p_train = predict_proba(X_train_s, weights)
    p_test = predict_proba(X_test_s, weights)

    # Metrics
    metrics = {
        "rows_total": int(len(work)),
        "matches_total": int(n_matches),
        "baseline_match_winrate": float(base_winrate),

        "rows_train": int(len(train_df)),
        "rows_test": int(len(test_df)),
        "matches_train": int(train_df["match_id"].nunique()),
        "matches_test": int(test_df["match_id"].nunique()),

        "train_logloss": float(log_loss(y_train, p_train)),
        "test_logloss": float(log_loss(y_test, p_test)),
        "train_brier": float(brier_score(y_train, p_train)),
        "test_brier": float(brier_score(y_test, p_test)),
        "train_auc": float(auc_roc(y_train, p_train)),
        "test_auc": float(auc_roc(y_test, p_test)),
        "train_acc_0.5": float(accuracy(y_train, p_train, 0.5)),
        "test_acc_0.5": float(accuracy(y_test, p_test, 0.5)),
    }

    # Save model
    model_payload = {
        "type": "baseline_logreg_numpy",
        "features": FEATURES,
        "mu": mu.tolist(),
        "sigma": sigma.tolist(),
        "weights": weights.tolist(),  # bias first
        "seed": SEED,
        "test_match_frac": TEST_MATCH_FRAC,
    }
    with open(MODEL_OUT_JSON, "w") as f:
        json.dump(model_payload, f, indent=2)

    # Save metrics report
    with open(METRICS_OUT_TXT, "w") as f:
        for k, v in metrics.items():
            f.write(f"{k}: {v}\n")

    # Core plots
    plot_calibration(y_test, p_test, "ep3_calibration_test.png")
    plot_roc(y_test, p_test, "ep3_roc_test.png")
    plot_coefficients(FEATURES, weights, "ep3_coefficients.png")

    # Bonus plot: one match probability curve (take first match from test)
    example_match_id = int(test_df["match_id"].iloc[0])
    one_match = test_df[test_df["match_id"] == example_match_id].copy()
    X_one = one_match[FEATURES].to_numpy(dtype=float)
    X_one_s = standardize_apply(X_one, mu, sigma)
    p_one = predict_proba(X_one_s, weights)
    plot_one_match_probability_curve(one_match, p_one, "ep3_one_match_winprob_curve.png")

    # Bonus: what-if simulator (pick a mid-innings state from that match)
    one_match_sorted = one_match.sort_values("legal_balls_bowled")
    mid_idx = len(one_match_sorted) // 2
    sample = one_match_sorted.iloc[mid_idx]
    base_p, easier_p, harder_p = simulate_what_if(sample, mu, sigma, weights)

    print("\nSaved model:", MODEL_OUT_JSON)
    print("Saved metrics:", METRICS_OUT_TXT)
    print("\nSaved plots:")
    print(" - outputs/plots/ep3_calibration_test.png")
    print(" - outputs/plots/ep3_roc_test.png")
    print(" - outputs/plots/ep3_coefficients.png")
    print(" - outputs/plots/ep3_one_match_winprob_curve.png")

    print("\nMini demo (what-if simulator):")
    print(f" Example match_id: {example_match_id}")
    print(f" Base state win prob: {base_p:.3f}")
    print(f" If runs_remaining - 10 => win prob: {easier_p:.3f}")
    print(f" If wickets_remaining - 1 => win prob: {harder_p:.3f}")

    print("\nKey test metrics:")
    for k in ["test_logloss", "test_brier", "test_auc", "test_acc_0.5"]:
        print(f" {k}: {metrics[k]}")

if __name__ == "__main__":
    main()
