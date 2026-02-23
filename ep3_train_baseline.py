import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json
import os
import sys

# Set random seed for reproducibility
np.random.seed(42)

# =========================
# HELPERS
# =========================
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def ensure_dirs():
    os.makedirs("outputs/plots", exist_ok=True)
    os.makedirs("outputs/models", exist_ok=True)
    os.makedirs("outputs/reports", exist_ok=True)

def safe_clip_probs(p, eps=1e-15):
    return np.clip(p, eps, 1 - eps)

# =========================
# LOGISTIC REGRESSION (NUMPY)
# =========================
class LogisticRegressionNumPy:
    def __init__(self, learning_rate=0.01, num_iterations=1000):
        self.learning_rate = learning_rate
        self.num_iterations = num_iterations
        self.weights = None
        self.bias = None
        self.losses = []

    def fit(self, X, y):
        n_samples, n_features = X.shape

        # Initialize weights and bias
        self.weights = np.zeros(n_features, dtype=float)
        self.bias = 0.0

        for i in range(self.num_iterations):
            # Forward pass
            linear_model = np.dot(X, self.weights) + self.bias
            y_predicted = sigmoid(linear_model)

            # Gradients
            dw = (1 / n_samples) * np.dot(X.T, (y_predicted - y))
            db = (1 / n_samples) * np.sum(y_predicted - y)

            # Update
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

            # Log loss (for monitoring)
            y_pred_clipped = safe_clip_probs(y_predicted)
            loss = -np.mean(y * np.log(y_pred_clipped) + (1 - y) * np.log(1 - y_pred_clipped))
            self.losses.append(loss)

            if i % 100 == 0:
                print(f"Iteration {i}: Loss {loss:.4f}")

    def predict_proba(self, X):
        linear_model = np.dot(X, self.weights) + self.bias
        return sigmoid(linear_model)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)

# =========================
# DATA LOADING / PREP
# =========================
def load_and_preprocess_data(filepath):
    print("Loading data...")
    df = pd.read_csv(filepath)

    # Filter for 2nd innings
    df = df[df["innings"] == 2].copy()

    features = [
        "runs_remaining", "balls_remaining", "wickets_remaining",
        "CRR", "RRR", "pressure", "last_12_runs", "last_12_wkts"
    ]
    target = "chase_win"

    # Basic validation
    missing = [c for c in (["match_id", "innings"] + features + [target]) if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in input CSV: {missing}")

    # Replace inf with NaN and drop rows with missing features/target
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(subset=features + [target], inplace=True)

    print(f"Data shape after filtering: {df.shape}")
    return df, features, target

def split_train_test_by_match(df, test_size=0.2):
    unique_matches = df["match_id"].unique()
    np.random.shuffle(unique_matches)

    n_test = int(len(unique_matches) * test_size)
    test_matches = unique_matches[:n_test]
    train_matches = unique_matches[n_test:]

    train_df = df[df["match_id"].isin(train_matches)].copy()
    test_df = df[df["match_id"].isin(test_matches)].copy()

    print(f"Training set matches: {len(train_matches)}, Rows: {len(train_df)}")
    print(f"Test set matches: {len(test_matches)}, Rows: {len(test_df)}")
    return train_df, test_df

def normalize_features(X_train, X_test):
    mean = np.mean(X_train, axis=0)
    std = np.std(X_train, axis=0)
    std[std == 0] = 1.0

    X_train_scaled = (X_train - mean) / std
    X_test_scaled = (X_test - mean) / std
    return X_train_scaled, X_test_scaled, mean, std

# =========================
# METRICS
# =========================
def evaluate_model(y_true, y_prob):
    y_true = y_true.astype(int)
    y_prob = y_prob.astype(float)
    y_pred = (y_prob >= 0.5).astype(int)

    # Log Loss
    y_prob_clipped = safe_clip_probs(y_prob)
    logloss = -np.mean(y_true * np.log(y_prob_clipped) + (1 - y_true) * np.log(1 - y_prob_clipped))

    # Brier Score
    brier = np.mean((y_true - y_prob) ** 2)

    # Accuracy
    accuracy = np.mean(y_true == y_pred)

    # AUC via ROC curve trapezoid
    order = np.argsort(y_prob)[::-1]
    y_sorted = y_true[order]

    n_pos = np.sum(y_true)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        auc = np.nan
        fpr = np.array([0, 1])
        tpr = np.array([0, 1])
        return logloss, brier, accuracy, auc, fpr, tpr

    tpr = np.cumsum(y_sorted) / n_pos
    fpr = np.cumsum(1 - y_sorted) / n_neg

    # include origin
    tpr = np.insert(tpr, 0, 0.0)
    fpr = np.insert(fpr, 0, 0.0)

    auc = np.trapz(tpr, fpr)
    return logloss, brier, accuracy, auc, fpr, tpr

# =========================
# PLOTS
# =========================
def plot_roc_curve(fpr, tpr, auc, output_path):
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f"ROC (AUC = {auc:.3f})" if auc == auc else "ROC (AUC = NA)")
    plt.plot([0, 1], [0, 1], "k--", label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve - Win Probability Model")
    plt.legend()
    plt.grid(True)
    plt.savefig(output_path, dpi=220)
    plt.close()

def plot_calibration_curve(y_true, y_prob, output_path, n_bins=10):
    bins = np.linspace(0, 1, n_bins + 1)
    bin_ids = np.digitize(y_prob, bins)  # 1..n_bins+1

    xs, ys = [], []
    for b in range(1, n_bins + 1):
        mask = bin_ids == b
        if np.any(mask):
            xs.append(np.mean(y_prob[mask]))
            ys.append(np.mean(y_true[mask]))

    plt.figure(figsize=(8, 6))
    plt.plot(xs, ys, marker="o", label="Model")
    plt.plot([0, 1], [0, 1], "k--", label="Perfect")
    plt.xlabel("Mean Predicted Probability")
    plt.ylabel("Fraction of Positives")
    plt.title("Calibration Plot")
    plt.legend()
    plt.grid(True)
    plt.savefig(output_path, dpi=220)
    plt.close()

def plot_coefficients(features, weights, output_path):
    plt.figure(figsize=(10, 6))
    plt.barh(features, weights)
    plt.xlabel("Coefficient")
    plt.title("Logistic Regression Coefficients")
    plt.grid(True, axis="x")
    plt.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close()

def plot_match_curve(match_id, df_match, model, mean, std, features, output_path):
    # Sort in a robust way even if over_raw/ball_in_over_raw are absent
    sort_cols = []
    if "legal_balls_bowled" in df_match.columns:
        sort_cols = ["legal_balls_bowled"]
    elif "over_raw" in df_match.columns and "ball_in_over_raw" in df_match.columns:
        sort_cols = ["over_raw", "ball_in_over_raw"]
    elif "ball" in df_match.columns:
        sort_cols = ["ball"]

    if sort_cols:
        df_match = df_match.sort_values(sort_cols).copy()

    X = df_match[features].values
    X_scaled = (X - mean) / std
    probs = model.predict_proba(X_scaled)

    plt.figure(figsize=(10, 6))
    x_axis = np.arange(len(probs))
    plt.plot(x_axis, probs, label="Win Probability")
    plt.axhline(0.5, linestyle="--", alpha=0.6)
    plt.ylim(0, 1)
    plt.xlabel("Ball index in chase")
    plt.ylabel("Win Probability")
    plt.title(f"Win Probability Curve - Match {match_id}")
    plt.legend()
    plt.grid(True)
    plt.savefig(output_path, dpi=220)
    plt.close()

# =========================
# MAIN
# =========================
def main():
    try:
        ensure_dirs()

        # 1) Load Data
        df, features, target = load_and_preprocess_data("data/processed/match_state_ball.csv")

        # 2) Split by match_id (no leakage)
        train_df, test_df = split_train_test_by_match(df, test_size=0.2)

        # Arrays
        X_train = train_df[features].values.astype(float)
        y_train = train_df[target].values.astype(int)
        X_test = test_df[features].values.astype(float)
        y_test = test_df[target].values.astype(int)

        # 3) Normalize
        X_train_scaled, X_test_scaled, mean, std = normalize_features(X_train, X_test)

        # 4) Train model
        print("Training Logistic Regression Model...")
        model = LogisticRegressionNumPy(learning_rate=0.01, num_iterations=2000)
        model.fit(X_train_scaled, y_train)
        print("Training complete.")

        # 5) Predict + Evaluate
        y_prob_test = model.predict_proba(X_test_scaled)
        logloss, brier, accuracy, auc, fpr, tpr = evaluate_model(y_test, y_prob_test)

        print(f"Test Metrics - LogLoss: {logloss:.4f}, Brier: {brier:.4f}, "
              f"Accuracy: {accuracy:.4f}, AUC: {auc:.4f}" if auc == auc else
              f"Test Metrics - LogLoss: {logloss:.4f}, Brier: {brier:.4f}, "
              f"Accuracy: {accuracy:.4f}, AUC: NA")

        # 6) Save metrics report
        with open("outputs/reports/ep3_metrics.txt", "w") as f:
            f.write(f"Log Loss: {logloss:.6f}\n")
            f.write(f"Brier Score: {brier:.6f}\n")
            f.write(f"Accuracy: {accuracy:.6f}\n")
            f.write(f"AUC: {auc:.6f}\n" if auc == auc else "AUC: NA\n")

        # 7) Save model to JSON (weights + normalization stats)
        model_data = {
            "weights": model.weights.tolist(),
            "bias": float(model.bias),
            "features": features,
            "mean": mean.tolist(),
            "std": std.tolist()
        }
        with open("outputs/models/baseline_logreg.json", "w") as f:
            json.dump(model_data, f, indent=4)

        # 8) Plots
        print("Generating plots...")
        plot_roc_curve(fpr, tpr, auc, "outputs/plots/roc_curve.png")
        plot_calibration_curve(y_test, y_prob_test, "outputs/plots/calibration_plot.png")
        plot_coefficients(features, model.weights, "outputs/plots/coefficients_bar_chart.png")

        # Pick a test match for visualization
        sample_match_id = test_df["match_id"].iloc[0]
        sample_match_df = test_df[test_df["match_id"] == sample_match_id].copy()
        plot_match_curve(sample_match_id, sample_match_df, model, mean, std, features,
                         "outputs/plots/one_match_win_prob_curve.png")

        # 9) What-if simulation (runs_remaining -10 and wickets_remaining -1)
        print("\n--- What-If Simulation (delta) ---")
        base_row = X_test[0].copy()

        # Base probability
        base_scaled = ((base_row - mean) / std).reshape(1, -1)
        base_prob = model.predict_proba(base_scaled)[0]

        # Apply delta (runs_remaining - 10, wickets_remaining - 1)
        mod_row = base_row.copy()
        # indices per features list:
        # 0 runs_remaining, 1 balls_remaining, 2 wickets_remaining, 3 CRR, 4 RRR, 5 pressure
        mod_row[0] = max(0.0, mod_row[0] - 10.0)
        mod_row[2] = max(0.0, mod_row[2] - 1.0)

        # Recompute RRR and pressure to stay consistent
        balls_remaining = mod_row[1]
        if balls_remaining > 0:
            overs_remaining = balls_remaining / 6.0
            mod_row[4] = mod_row[0] / overs_remaining  # RRR
        mod_row[5] = mod_row[4] - mod_row[3]          # pressure = RRR - CRR

        mod_scaled = ((mod_row - mean) / std).reshape(1, -1)
        mod_prob = model.predict_proba(mod_scaled)[0]

        print(f"Base State: runs_remaining={base_row[0]:.0f}, wickets_remaining={base_row[2]:.0f}, "
              f"balls_remaining={base_row[1]:.0f} -> Win Prob={base_prob:.4f}")
        print(f"Modified  : runs_remaining={mod_row[0]:.0f}, wickets_remaining={mod_row[2]:.0f}, "
              f"balls_remaining={mod_row[1]:.0f} -> Win Prob={mod_prob:.4f}")
        print(f"Change    : {mod_prob - base_prob:+.4f}")

        print("\nSaved:")
        print(" - outputs/models/baseline_logreg.json")
        print(" - outputs/reports/ep3_metrics.txt")
        print(" - outputs/plots/roc_curve.png")
        print(" - outputs/plots/calibration_plot.png")
        print(" - outputs/plots/coefficients_bar_chart.png")
        print(" - outputs/plots/one_match_win_prob_curve.png")

    except Exception as e:
        print(f"An error occurred: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
