import os
import json
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATA_PATH = "data/processed/match_state_ball.csv"
MODEL_PATH = "outputs/models/baseline_logreg.json"

OUT_PRED_DIR = "outputs/predictions"
OUT_PLOTS_DIR = "outputs/plots"
OUT_REPORTS_DIR = "outputs/reports"

EPS = 1e-12


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def sigmoid(z):
    z = np.clip(z, -50, 50)
    return 1.0 / (1.0 + np.exp(-z))


def normalize(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    std = std.copy()
    std[std == 0] = 1.0
    return (X - mean) / std


def load_model_json(path: str) -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model not found: {path}. Run EP3 first.")
    with open(path, "r") as f:
        m = json.load(f)

    for k in ["weights", "bias", "features", "mean", "std"]:
        if k not in m:
            raise ValueError(f"Model JSON missing key: {k}")

    m["weights"] = np.array(m["weights"], dtype=float)
    m["bias"] = float(m["bias"])
    m["mean"] = np.array(m["mean"], dtype=float)
    m["std"] = np.array(m["std"], dtype=float)
    return m


def select_match_innings2(df: pd.DataFrame, match_id: int) -> pd.DataFrame:
    sub = df[(df["match_id"] == match_id) & (df["innings"] == 2)].copy()
    if sub.empty:
        raise ValueError(f"No innings=2 rows for match_id={match_id}")

    sort_cols = ["legal_balls_bowled"]
    for c in ["over_raw", "ball_in_over_raw"]:
        if c in sub.columns:
            sort_cols.append(c)

    sub = sub.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)
    return sub


def predict_probs(df: pd.DataFrame, model: dict) -> np.ndarray:
    feats = model["features"]
    X = df[feats].values.astype(float)
    Xs = normalize(X, model["mean"], model["std"])
    z = Xs @ model["weights"] + model["bias"]
    return sigmoid(z)


def compute_logit_and_contribs(df: pd.DataFrame, model: dict):
    """
    Returns:
      logits: (n,)
      contribs: (n, n_features) where contribs[i,j] = Xs[i,j]*w[j]
    """
    feats = model["features"]
    X = df[feats].values.astype(float)
    Xs = normalize(X, model["mean"], model["std"])
    w = model["weights"]
    logits = Xs @ w + model["bias"]
    contribs = Xs * w  # per-feature contribution to logit (without bias)
    return logits, contribs


def add_over_column(df_match: pd.DataFrame) -> pd.DataFrame:
    tmp = df_match.copy()
    tmp["over"] = ((tmp["legal_balls_bowled"] - 1) // 6 + 1).clip(lower=1).astype(int)
    return tmp


def over_level_snapshot(df_match: pd.DataFrame) -> pd.DataFrame:
    tmp = add_over_column(df_match)
    over_end = tmp.groupby("over", as_index=False).tail(1).reset_index(drop=True)
    return over_end


def top_swings(df_match: pd.DataFrame, k=10) -> pd.DataFrame:
    tmp = df_match.copy()
    tmp["delta_prob"] = tmp["win_prob"].diff().fillna(0.0)
    tmp["abs_delta"] = tmp["delta_prob"].abs()
    out = tmp.sort_values("abs_delta", ascending=False).head(k)
    cols = [
        "legal_balls_bowled", "ball", "runs_remaining", "balls_remaining",
        "wickets_remaining", "win_prob", "delta_prob", "current_score", "RRR", "pressure"
    ]
    cols = [c for c in cols if c in out.columns]
    return out[cols].reset_index(drop=True)


def explain_row(contrib_row: np.ndarray, features: list, topn=3):
    pairs = list(zip(features, contrib_row.tolist()))
    pairs_sorted = sorted(pairs, key=lambda x: x[1])
    neg = pairs_sorted[:topn]
    pos = pairs_sorted[-topn:][::-1]
    return pos, neg


def plot_ball_curve(df_match: pd.DataFrame, match_id: int, out_path: str):
    x = df_match["legal_balls_bowled"].values
    y = df_match["win_prob"].values
    plt.figure(figsize=(10, 6))
    plt.plot(x, y, label="Win Probability (ball-by-ball)")
    plt.axhline(0.5, linestyle="--", alpha=0.6)
    plt.ylim(0, 1)
    plt.xlabel("Legal balls bowled (2nd innings)")
    plt.ylabel("Win Probability")
    plt.title(f"EP4: Ball-by-ball Win Probability (match_id={match_id})")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


def plot_over_curve(df_over: pd.DataFrame, match_id: int, out_path: str):
    x = df_over["over"].values
    y = df_over["win_prob"].values
    plt.figure(figsize=(10, 6))
    plt.plot(x, y, marker="o", label="Win Probability (end of over)")
    plt.axhline(0.5, linestyle="--", alpha=0.6)
    plt.ylim(0, 1)
    plt.xlabel("Over (2nd innings)")
    plt.ylabel("Win Probability")
    plt.title(f"EP4: Over-by-over Win Probability (match_id={match_id})")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


def plot_overlay(df_base: pd.DataFrame, df_alt: pd.DataFrame, match_id: int, title: str, out_path: str):
    x = df_base["legal_balls_bowled"].values
    plt.figure(figsize=(10, 6))
    plt.plot(x, df_base["win_prob"].values, label="Base")
    plt.plot(x, df_alt["win_prob"].values, label="What-if", linestyle="--")
    plt.axhline(0.5, linestyle="--", alpha=0.4)
    plt.ylim(0, 1)
    plt.xlabel("Legal balls bowled (2nd innings)")
    plt.ylabel("Win Probability")
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


def apply_whatif(df_match: pd.DataFrame, from_ball: int, delta_runs: int, delta_wkts: int):
    """
    Apply deltas from a chosen legal ball onward.
    Runs remaining cannot go below 0.
    Wickets remaining cannot go below 0.
    Recompute RRR and pressure to remain consistent.
    """
    df2 = df_match.copy()
    mask = df2["legal_balls_bowled"] >= from_ball
    df2.loc[mask, "runs_remaining"] = np.maximum(0, df2.loc[mask, "runs_remaining"] + delta_runs)
    df2.loc[mask, "wickets_remaining"] = np.maximum(0, df2.loc[mask, "wickets_remaining"] + delta_wkts)

    balls = df2["balls_remaining"].values.astype(float)
    rr = df2["runs_remaining"].values.astype(float)
    rrr = np.where(balls > 0, rr / (balls / 6.0), np.inf)
    df2["RRR"] = rrr
    df2["pressure"] = df2["RRR"] - df2["CRR"]
    return df2


def write_summary(df_match: pd.DataFrame, match_id: int, out_path: str):
    start = df_match.iloc[0]
    end = df_match.iloc[-1]
    mid_idx = min(len(df_match) - 1, 60)  # around 10 overs (60 legal balls)
    mid = df_match.iloc[mid_idx]

    lines = []
    lines.append(f"EP4 Summary Report (match_id={match_id})")
    lines.append("=" * 50)
    lines.append(
        f"Start: runs_rem={int(start['runs_remaining'])}, balls_rem={int(start['balls_remaining'])}, "
        f"wkts_rem={int(start['wickets_remaining'])}, prob={start['win_prob']:.3f}"
    )
    lines.append(
        f"Mid  : runs_rem={int(mid['runs_remaining'])}, balls_rem={int(mid['balls_remaining'])}, "
        f"wkts_rem={int(mid['wickets_remaining'])}, prob={mid['win_prob']:.3f}"
    )
    lines.append(
        f"End  : runs_rem={int(end['runs_remaining'])}, balls_rem={int(end['balls_remaining'])}, "
        f"wkts_rem={int(end['wickets_remaining'])}, prob={end['win_prob']:.3f}"
    )
    lines.append("")
    lines.append("Notes:")
    lines.append("- Ball-by-ball probability reacts strongly to wickets and required rate pressure.")
    lines.append("- Use swings.csv for top turning points.")

    with open(out_path, "w") as f:
        f.write("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(
        description="EP4+: Match inference + turning points + explainability + what-if overlay."
    )
    parser.add_argument("--match_id", type=int, required=True)
    parser.add_argument("--every_over", type=int, default=1)

    # what-if overlay controls
    parser.add_argument("--overlay", type=int, default=1, help="1 to generate overlay what-if plot")
    parser.add_argument("--from_ball", type=int, default=85, help="apply what-if deltas from this legal ball onward")
    parser.add_argument("--delta_runs", type=int, default=-10, help="delta to runs_remaining (negative makes chase easier)")
    parser.add_argument("--delta_wkts", type=int, default=-1, help="delta to wickets_remaining (negative makes chase harder)")

    parser.add_argument("--topk_swings", type=int, default=10)
    args = parser.parse_args()

    # Ensure dirs
    ensure_dir(OUT_PRED_DIR)
    ensure_dir(OUT_PLOTS_DIR)
    ensure_dir(OUT_REPORTS_DIR)

    # Load
    model = load_model_json(MODEL_PATH)
    df = pd.read_csv(DATA_PATH)

    # Select match
    df_match = select_match_innings2(df, args.match_id)

    # Predict base
    df_match["win_prob"] = predict_probs(df_match, model)

    # Explainability
    logits, contribs = compute_logit_and_contribs(df_match, model)
    df_match["logit"] = logits

    # Print checkpoints + drivers (SAFE for short chases)
    feats = model["features"]
    print("\n==============================")
    print(f"EP4+ INFERENCE (match_id={args.match_id})")
    print("==============================")

    max_lb = int(df_match["legal_balls_bowled"].max())
    raw_checkpoints = [
        ("Start", 1),
        ("Mid (10 ov)", 60),
        ("Death (16 ov)", 96),
        ("End", max_lb),
    ]
    checkpoints = [(lab, lb) for (lab, lb) in raw_checkpoints if lb <= max_lb]

    for lab, lb in checkpoints:
        subset = df_match[df_match["legal_balls_bowled"] >= lb]
        if subset.empty:
            print(f"\n[{lab}] skipped (match ended before legal ball {lb})")
            continue

        row = subset.iloc[0]
        i = int(row.name)
        pos, neg = explain_row(contribs[i], feats, topn=3)

        print(
            f"\n[{lab}] legal_balls={int(row['legal_balls_bowled'])} "
            f"runs_rem={int(row['runs_remaining'])} balls_rem={int(row['balls_remaining'])} "
            f"wkts_rem={int(row['wickets_remaining'])}"
        )
        print(f"win_prob={row['win_prob']:.3f} | logit={row['logit']:.3f}")
        print("Top positive drivers:")
        for f, v in pos:
            print(f"  + {f}: {v:+.3f}")
        print("Top negative drivers:")
        for f, v in neg:
            print(f"  - {f}: {v:+.3f}")

    # Over-level snapshot
    df_over = over_level_snapshot(df_match)

    # Turning points
    swings = top_swings(df_match, k=args.topk_swings)
    swings_path = os.path.join(OUT_REPORTS_DIR, f"ep4_match_{args.match_id}_swings.csv")
    swings.to_csv(swings_path, index=False)
    print(f"\nSaved turning points CSV: {swings_path}")
    print("\nTop turning points (largest swings):")
    print(swings.head(min(10, len(swings))).to_string(index=False))

    # Save predictions
    pred_path = os.path.join(OUT_PRED_DIR, f"match_{args.match_id}_probs.csv")
    df_match.to_csv(pred_path, index=False)
    print(f"\nSaved full match predictions: {pred_path}")

    # Plots
    ball_plot = os.path.join(OUT_PLOTS_DIR, f"ep4_match_{args.match_id}_winprob_ball.png")
    over_plot = os.path.join(OUT_PLOTS_DIR, f"ep4_match_{args.match_id}_winprob_over.png")
    plot_ball_curve(df_match, args.match_id, ball_plot)
    plot_over_curve(df_over, args.match_id, over_plot)
    print(f"Saved plot: {ball_plot}")
    print(f"Saved plot: {over_plot}")

    # What-if overlay
    if args.overlay == 1:
        df_alt = apply_whatif(
            df_match,
            from_ball=args.from_ball,
            delta_runs=args.delta_runs,
            delta_wkts=args.delta_wkts,
        )
        df_alt["win_prob"] = predict_probs(df_alt, model)

        overlay_path = os.path.join(OUT_PLOTS_DIR, f"ep4_match_{args.match_id}_overlay_whatif.png")
        title = f"EP4: What-if Overlay (from ball {args.from_ball}, runs {args.delta_runs}, wkts {args.delta_wkts})"
        plot_overlay(df_match, df_alt, args.match_id, title, overlay_path)
        print(f"Saved plot: {overlay_path}")

        base_end = float(df_match.iloc[-1]["win_prob"])
        alt_end = float(df_alt.iloc[-1]["win_prob"])
        print("\n--- What-if impact ---")
        print(f"Base end prob: {base_end:.3f}")
        print(f"What-if end prob: {alt_end:.3f}")
        print(f"Delta: {alt_end - base_end:+.3f}")

    # Summary report
    summary_path = os.path.join(OUT_REPORTS_DIR, f"ep4_match_{args.match_id}_summary.txt")
    write_summary(df_match, args.match_id, summary_path)
    print(f"\nSaved summary report: {summary_path}")

    print("\nDone ✅")


if __name__ == "__main__":
    main()
