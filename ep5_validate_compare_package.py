import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =========================
# CONFIG
# =========================
DATA_PATH = "data/processed/match_state_ball.csv"
BASELINE_MODEL_PATH = "outputs/models/baseline_logreg.json"

OUT_MODELS_DIR = "outputs/models"
OUT_REPORTS_DIR = "outputs/reports"
OUT_PLOTS_DIR = "outputs/plots"

SEED = 42

# Train/Val/Test split by match_id
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
TEST_FRAC = 0.15

# L2 logistic regression training
LR = 0.05
EPOCHS = 3000
L2_LAMBDA = 0.8          # increase for stronger regularization
CHECK_EVERY = 50         # check val loss every N epochs
PATIENCE = 10            # stop if no improvement for PATIENCE checks

FEATURES = [
    "runs_remaining",
    "balls_remaining",
    "wickets_remaining",
    "CRR",
    "RRR",
    "pressure",
    "last_12_runs",
    "last_12_wkts"
]
TARGET = "chase_win"


# =========================
# UTILS
# =========================
def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def sigmoid(z):
    z = np.clip(z, -35, 35)
    return 1.0 / (1.0 + np.exp(-z))

def safe_clip(p, eps=1e-12):
    return np.clip(p, eps, 1 - eps)

def standardize_fit(X):
    mu = X.mean(axis=0)
    sigma = X.std(axis=0)
    sigma = np.where(sigma == 0, 1.0, sigma)
    return mu, sigma

def standardize_apply(X, mu, sigma):
    return (X - mu) / sigma

def train_val_test_split_by_match(df, seed=42):
    rng = np.random.default_rng(seed)
    match_ids = df["match_id"].dropna().unique()
    rng.shuffle(match_ids)

    n = len(match_ids)
    n_train = int(TRAIN_FRAC * n)
    n_val = int(VAL_FRAC * n)

    train_ids = set(match_ids[:n_train])
    val_ids = set(match_ids[n_train:n_train + n_val])
    test_ids = set(match_ids[n_train + n_val:])

    train_df = df[df["match_id"].isin(train_ids)].copy()
    val_df = df[df["match_id"].isin(val_ids)].copy()
    test_df = df[df["match_id"].isin(test_ids)].copy()

    return train_df, val_df, test_df

def log_loss(y_true, p_pred):
    p = safe_clip(p_pred)
    y = y_true.astype(float)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

def brier_score(y_true, p_pred):
    return np.mean((p_pred - y_true) ** 2)

def accuracy(y_true, p_pred, thr=0.5):
    return np.mean((p_pred >= thr).astype(int) == y_true.astype(int))

def auc_roc(y_true, p_pred):
    y_true = np.asarray(y_true, dtype=int)
    p_pred = np.asarray(p_pred, dtype=float)
    order = np.argsort(-p_pred)
    y = y_true[order]
    pos = (y == 1).sum()
    neg = (y == 0).sum()
    if pos == 0 or neg == 0:
        return np.nan, np.array([0, 1]), np.array([0, 1])

    tps = np.cumsum(y == 1)
    fps = np.cumsum(y == 0)
    tpr = tps / pos
    fpr = fps / neg
    tpr = np.insert(tpr, 0, 0.0)
    fpr = np.insert(fpr, 0, 0.0)
    auc = np.trapz(tpr, fpr)
    return auc, fpr, tpr


# =========================
# BASELINE MODEL LOADER
# =========================
def load_baseline_model(path: str):
    with open(path, "r") as f:
        m = json.load(f)
    # expected keys from EP3
    weights = np.array(m["weights"], dtype=float)
    bias = float(m["bias"])
    features = m["features"]
    mean = np.array(m["mean"], dtype=float)
    std = np.array(m["std"], dtype=float)
    return {"weights": weights, "bias": bias, "features": features, "mean": mean, "std": std}

def predict_with_saved(model, X_raw):
    Xs = standardize_apply(X_raw, model["mean"], model["std"])
    z = Xs @ model["weights"] + model["bias"]
    return sigmoid(z)


# =========================
# L2 LOGREG TRAINING + EARLY STOP
# =========================
def fit_logreg_l2(X_train, y_train, X_val, y_val, lr=0.05, epochs=3000, l2=0.8, check_every=50, patience=10):
    n, d = X_train.shape
    w = np.zeros(d, dtype=float)
    b = 0.0

    best_val = float("inf")
    best_state = None
    bad_checks = 0

    for epoch in range(1, epochs + 1):
        # forward
        z = X_train @ w + b
        p = sigmoid(z)

        # gradients
        err = (p - y_train)
        dw = (X_train.T @ err) / n + (2 * l2 * w)
        db = np.mean(err)

        # update
        w -= lr * dw
        b -= lr * db

        # early stopping checks
        if epoch % check_every == 0:
            p_val = sigmoid(X_val @ w + b)
            val_loss = log_loss(y_val, p_val)

            # print progress
            print(f"Epoch {epoch}: val_logloss={val_loss:.4f}")

            if val_loss + 1e-6 < best_val:
                best_val = val_loss
                best_state = (w.copy(), float(b), epoch, float(val_loss))
                bad_checks = 0
            else:
                bad_checks += 1
                if bad_checks >= patience:
                    print(f"Early stopping at epoch {epoch}. Best epoch={best_state[2]} val_logloss={best_state[3]:.4f}")
                    break

    if best_state is None:
        best_state = (w.copy(), float(b), epochs, float("nan"))

    w_best, b_best, best_epoch, best_val_loss = best_state
    return w_best, b_best, best_epoch, best_val_loss


# =========================
# PLOTS
# =========================
def plot_roc_overlay(fpr_a, tpr_a, auc_a, fpr_b, tpr_b, auc_b, out_path):
    plt.figure(figsize=(8, 6))
    plt.plot(fpr_a, tpr_a, label=f"Baseline ROC (AUC={auc_a:.3f})" if auc_a == auc_a else "Baseline ROC (AUC=NA)")
    plt.plot(fpr_b, tpr_b, label=f"L2 ROC (AUC={auc_b:.3f})" if auc_b == auc_b else "L2 ROC (AUC=NA)")
    plt.plot([0, 1], [0, 1], "k--", label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("EP5 ROC Overlay")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()

def calibration_points(y_true, p_pred, bins=10):
    df = pd.DataFrame({"y": y_true, "p": p_pred}).replace([np.inf, -np.inf], np.nan).dropna()
    df["bin"] = pd.cut(df["p"], bins=np.linspace(0, 1, bins + 1), include_lowest=True)
    agg = df.groupby("bin").agg(avg_p=("p", "mean"), win_rate=("y", "mean"), n=("y", "size")).reset_index()
    return agg["avg_p"].to_numpy(), agg["win_rate"].to_numpy()

def plot_calibration_overlay(y_true, p_a, p_b, out_path):
    xa, ya = calibration_points(y_true, p_a)
    xb, yb = calibration_points(y_true, p_b)
    plt.figure(figsize=(8, 6))
    plt.plot([0, 1], [0, 1], "k--", label="Perfect")
    plt.plot(xa, ya, marker="o", label="Baseline")
    plt.plot(xb, yb, marker="o", label="L2")
    plt.xlabel("Mean predicted probability")
    plt.ylabel("Actual win rate")
    plt.title("EP5 Calibration Overlay")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()

def plot_coeff_compare(features, w_base, w_l2, out_path):
    # sort by baseline abs weight
    order = np.argsort(np.abs(w_base))[::-1]
    feats = [features[i] for i in order]
    base_vals = w_base[order]
    l2_vals = w_l2[order]

    x = np.arange(len(feats))
    width = 0.42

    plt.figure(figsize=(11, 6))
    plt.bar(x - width/2, base_vals, width, label="Baseline")
    plt.bar(x + width/2, l2_vals, width, label="L2")
    plt.xticks(x, feats, rotation=45, ha="right")
    plt.ylabel("Coefficient (standardized)")
    plt.title("EP5 Coefficient Comparison")
    plt.grid(True, axis="y", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


# =========================
# MAIN
# =========================
def main():
    ensure_dir(OUT_MODELS_DIR)
    ensure_dir(OUT_REPORTS_DIR)
    ensure_dir(OUT_PLOTS_DIR)

    print("Loading:", DATA_PATH)
    df = pd.read_csv(DATA_PATH)

    # filter innings 2 and drop junk
    required = ["match_id", "innings", TARGET] + FEATURES
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in match_state_ball.csv: {missing}")

    df = df[df["innings"] == 2].copy()
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURES + [TARGET, "match_id"]).copy()

    train_df, val_df, test_df = train_val_test_split_by_match(df, seed=SEED)

    # arrays
    X_train_raw = train_df[FEATURES].to_numpy(dtype=float)
    y_train = train_df[TARGET].to_numpy(dtype=int)

    X_val_raw = val_df[FEATURES].to_numpy(dtype=float)
    y_val = val_df[TARGET].to_numpy(dtype=int)

    X_test_raw = test_df[FEATURES].to_numpy(dtype=float)
    y_test = test_df[TARGET].to_numpy(dtype=int)

    # standardize using TRAIN only
    mu, sigma = standardize_fit(X_train_raw)
    X_train = standardize_apply(X_train_raw, mu, sigma)
    X_val = standardize_apply(X_val_raw, mu, sigma)
    X_test = standardize_apply(X_test_raw, mu, sigma)

    # Load baseline model from EP3
    print("\nLoading baseline model:", BASELINE_MODEL_PATH)
    baseline = load_baseline_model(BASELINE_MODEL_PATH)

    # Baseline predictions on test (baseline has its own mean/std)
    p_base_test = predict_with_saved(baseline, X_test_raw)
    base_logloss = log_loss(y_test, p_base_test)
    base_brier = brier_score(y_test, p_base_test)
    base_acc = accuracy(y_test, p_base_test)
    base_auc, base_fpr, base_tpr = auc_roc(y_test, p_base_test)

    # Train L2 + early stopping model (uses EP5 train mean/std)
    print("\nTraining improved model: Logistic Regression + L2 + Early Stopping")
    w_l2, b_l2, best_epoch, best_val = fit_logreg_l2(
        X_train, y_train, X_val, y_val,
        lr=LR, epochs=EPOCHS, l2=L2_LAMBDA, check_every=CHECK_EVERY, patience=PATIENCE
    )

    p_l2_test = sigmoid(X_test @ w_l2 + b_l2)
    l2_logloss = log_loss(y_test, p_l2_test)
    l2_brier = brier_score(y_test, p_l2_test)
    l2_acc = accuracy(y_test, p_l2_test)
    l2_auc, l2_fpr, l2_tpr = auc_roc(y_test, p_l2_test)

    # Save comparison report
    report_path = os.path.join(OUT_REPORTS_DIR, "ep5_compare_models.txt")
    with open(report_path, "w") as f:
        f.write("EP5 Model Comparison\n")
        f.write("=" * 50 + "\n")
        f.write(f"Test set rows: {len(test_df)}\n")
        f.write(f"Test matches: {test_df['match_id'].nunique()}\n\n")

        f.write("Baseline (EP3)\n")
        f.write(f"  logloss: {base_logloss:.6f}\n")
        f.write(f"  brier  : {base_brier:.6f}\n")
        f.write(f"  acc@0.5: {base_acc:.6f}\n")
        f.write(f"  auc    : {base_auc:.6f}\n\n")

        f.write("Improved (EP5 L2 + Early Stop)\n")
        f.write(f"  best_epoch: {best_epoch}\n")
        f.write(f"  best_val_logloss: {best_val:.6f}\n")
        f.write(f"  logloss: {l2_logloss:.6f}\n")
        f.write(f"  brier  : {l2_brier:.6f}\n")
        f.write(f"  acc@0.5: {l2_acc:.6f}\n")
        f.write(f"  auc    : {l2_auc:.6f}\n")

    print("\nSaved report:", report_path)

    # Save improved model JSON
    l2_model_path = os.path.join(OUT_MODELS_DIR, "logreg_l2.json")
    l2_payload = {
        "type": "logreg_l2_numpy",
        "features": FEATURES,
        "weights": w_l2.tolist(),
        "bias": float(b_l2),
        "mean": mu.tolist(),
        "std": sigma.tolist(),
        "l2_lambda": float(L2_LAMBDA),
        "best_epoch": int(best_epoch),
        "best_val_logloss": float(best_val),
    }
    with open(l2_model_path, "w") as f:
        json.dump(l2_payload, f, indent=2)
    print("Saved improved model:", l2_model_path)

    # Plots
    roc_path = os.path.join(OUT_PLOTS_DIR, "ep5_roc_overlay.png")
    cal_path = os.path.join(OUT_PLOTS_DIR, "ep5_calibration_overlay.png")
    coef_path = os.path.join(OUT_PLOTS_DIR, "ep5_coeff_compare.png")

    plot_roc_overlay(base_fpr, base_tpr, base_auc, l2_fpr, l2_tpr, l2_auc, roc_path)
    plot_calibration_overlay(y_test, p_base_test, p_l2_test, cal_path)
    plot_coeff_compare(FEATURES, baseline["weights"], w_l2, coef_path)

    print("Saved plots:")
    print(" -", roc_path)
    print(" -", cal_path)
    print(" -", coef_path)

    # Final “release pack” JSON (baseline + improved + metrics)
    final_pack_path = os.path.join(OUT_MODELS_DIR, "final_model_pack.json")
    final_payload = {
        "series": "NIIT Cricket Win Predictor",
        "version": "v1",
        "features": FEATURES,
        "baseline_ep3": {
            "path": BASELINE_MODEL_PATH,
            "metrics_test": {
                "logloss": float(base_logloss),
                "brier": float(base_brier),
                "accuracy": float(base_acc),
                "auc": float(base_auc),
            }
        },
        "improved_ep5_l2": {
            "path": l2_model_path,
            "metrics_test": {
                "logloss": float(l2_logloss),
                "brier": float(l2_brier),
                "accuracy": float(l2_acc),
                "auc": float(l2_auc),
            },
            "train_config": {
                "lr": float(LR),
                "epochs": int(EPOCHS),
                "check_every": int(CHECK_EVERY),
                "patience": int(PATIENCE),
                "l2_lambda": float(L2_LAMBDA),
                "split": {"train": TRAIN_FRAC, "val": VAL_FRAC, "test": TEST_FRAC},
                "seed": int(SEED)
            }
        }
    }

    with open(final_pack_path, "w") as f:
        json.dump(final_payload, f, indent=2)
    print("\nSaved final pack:", final_pack_path)

    print("\nDone ✅")


if __name__ == "__main__":
    main()