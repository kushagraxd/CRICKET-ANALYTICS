import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =========================
# CONFIG
# =========================
DATA_PATH = "data/raw/ball_by_ball.csv"
OUT_BALL = "data/processed/match_state_ball.csv"
OUT_OVER = "data/processed/match_state_over.csv"
PLOTS_DIR = "outputs/plots"

BALLS_PER_INNINGS = 120
WICKETS_PER_INNINGS = 10
MOMENTUM_WINDOW = 12  # last 12 legal balls


# If your CSV already has headers, we’ll use them.
# If not, we assign this 22-column schema automatically.
DEFAULT_COLS_22 = [
    "match_id", "season", "start_date", "venue",
    "innings", "ball",
    "batting_team", "bowling_team",
    "striker", "non_striker", "bowler",
    "runs_off_bat", "extras",
    "noballs", "byes", "legbyes", "wides", "penalty",
    "wicket_type", "player_dismissed",
    "other_wicket_type", "other_player_dismissed"
]


# =========================
# UTILS
# =========================
def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def safe_div(numer, denom):
    numer = np.asarray(numer, dtype="float64")
    denom = np.asarray(denom, dtype="float64")
    out = np.full_like(numer, np.nan, dtype="float64")
    mask = denom != 0
    out[mask] = numer[mask] / denom[mask]
    return out

def has_header(filepath: str) -> bool:
    """Heuristic: if first cell is non-numeric or contains 'match', treat as header."""
    first = pd.read_csv(filepath, nrows=1, header=None)
    v = str(first.iloc[0, 0]).strip().lower()
    if "match" in v:
        return True
    # numeric match_id is expected; if not numeric -> header
    try:
        float(v)
        return False
    except ValueError:
        return True

def coerce_numeric(df: pd.DataFrame, cols):
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)

def parse_ball_components(ball_series: pd.Series):
    """
    ball like 5.2, 0.7. We keep:
    - over_raw = floor(ball)
    - ball_in_over_raw = (ball - over_raw) * 10 rounded
    This counts extra deliveries too (7,8...) which is OK for sorting.
    """
    ball = pd.to_numeric(ball_series, errors="coerce")
    over_raw = np.floor(ball).astype("Int64")
    frac = (ball - np.floor(ball)) * 10
    ball_in_over_raw = np.round(frac).astype("Int64")
    return over_raw, ball_in_over_raw


# =========================
# LOAD
# =========================
def load_data() -> pd.DataFrame:
    if has_header(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
    else:
        df = pd.read_csv(DATA_PATH, header=None, names=DEFAULT_COLS_22)

    # Minimal required columns check
    required = ["match_id", "innings", "ball", "runs_off_bat", "extras"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}. "
                         f"Your file headers differ—share the header row and we’ll map it.")

    # Clean numeric columns
    numeric_cols = ["match_id", "innings", "ball", "runs_off_bat", "extras", "wides", "noballs", "byes", "legbyes", "penalty"]
    coerce_numeric(df, numeric_cols)

    # Total runs per delivery
    df["total_runs"] = df["runs_off_bat"] + df["extras"]

    # Wicket flag (1 if wicket_type is non-empty)
    if "wicket_type" in df.columns:
        df["is_wicket"] = df["wicket_type"].fillna("").astype(str).str.strip().ne("").astype(int)
    else:
        df["is_wicket"] = 0

    # Detect legal delivery:
    # Wide or No-ball = NOT legal (does not consume a ball in the 120)
    wides = df["wides"] if "wides" in df.columns else 0
    noballs = df["noballs"] if "noballs" in df.columns else 0
    df["is_legal"] = ((wides == 0) & (noballs == 0)).astype(int)

    # Sorting helpers from ball float
    df["over_raw"], df["ball_in_over_raw"] = parse_ball_components(df["ball"])

    # Stable sort for correct sequence
    df = df.sort_values(
        ["match_id", "innings", "over_raw", "ball_in_over_raw"],
        kind="mergesort"
    ).reset_index(drop=True)

    return df


# =========================
# MATCH STATE (BALL LEVEL)
# =========================
def build_match_state_ball(df: pd.DataFrame) -> pd.DataFrame:
    # innings 1 totals per match (target = innings1_total + 1)
    inn1 = df[df["innings"] == 1].copy()
    inn1_totals = inn1.groupby("match_id")["total_runs"].sum().rename("innings1_runs")

    # chase = innings 2
    chase = df[df["innings"] == 2].copy()
    chase = chase.merge(inn1_totals, on="match_id", how="left")
    chase["innings1_runs"] = chase["innings1_runs"].fillna(0).astype(int)

    chase["target"] = chase["innings1_runs"] + 1

    # Cumulative chase score and wickets (include all deliveries)
    chase["current_score"] = chase.groupby("match_id")["total_runs"].cumsum()
    chase["wickets_lost"] = chase.groupby("match_id")["is_wicket"].cumsum()

    # Legal balls bowled (only legal deliveries count toward 120)
    chase["legal_balls_bowled"] = chase.groupby("match_id")["is_legal"].cumsum()

    chase["balls_remaining"] = (BALLS_PER_INNINGS - chase["legal_balls_bowled"]).clip(lower=0)
    chase["runs_remaining"] = (chase["target"] - chase["current_score"]).clip(lower=0)
    chase["wickets_remaining"] = (WICKETS_PER_INNINGS - chase["wickets_lost"]).clip(lower=0)

    overs_bowled = chase["legal_balls_bowled"] / 6.0
    overs_remaining = chase["balls_remaining"] / 6.0

    chase["CRR"] = safe_div(chase["current_score"], overs_bowled)
    chase["RRR"] = safe_div(chase["runs_remaining"], overs_remaining)

    # -------------------------
    # Momentum (last 12 legal balls)
    # Compute rolling on only legal deliveries, then forward-fill to all rows.
    # -------------------------
    chase["_row_id"] = np.arange(len(chase))

    legal = chase[chase["is_legal"] == 1].copy()
    legal["last_12_runs"] = (
        legal.groupby("match_id")["total_runs"]
        .rolling(MOMENTUM_WINDOW, min_periods=1)
        .sum()
        .reset_index(level=0, drop=True)
    )
    legal["last_12_wkts"] = (
        legal.groupby("match_id")["is_wicket"]
        .rolling(MOMENTUM_WINDOW, min_periods=1)
        .sum()
        .reset_index(level=0, drop=True)
    )

    chase = chase.merge(
        legal[["_row_id", "last_12_runs", "last_12_wkts"]],
        on="_row_id",
        how="left"
    )
    chase["last_12_runs"] = chase.groupby("match_id")["last_12_runs"].ffill().fillna(0)
    chase["last_12_wkts"] = chase.groupby("match_id")["last_12_wkts"].ffill().fillna(0)

    # Extra segment features
    chase["pressure"] = chase["RRR"] - chase["CRR"]
    chase["req_boundaries"] = safe_div(chase["runs_remaining"], 4.0)

    # Label: did chasing team win?
    final_scores = chase.groupby("match_id")["current_score"].max()
    targets = chase.groupby("match_id")["target"].max()
    chase_win = (final_scores >= targets).astype(int).rename("chase_win").reset_index()
    chase = chase.merge(chase_win, on="match_id", how="left")

    # Cut off timeline once chase is achieved (first row where runs_remaining == 0)
    chase["_finished"] = (chase["runs_remaining"] == 0)
    finish_row = chase[chase["_finished"]].groupby("match_id")["_row_id"].min().rename("finish_row")
    chase = chase.merge(finish_row, on="match_id", how="left")
    chase = chase[(chase["finish_row"].isna()) | (chase["_row_id"] <= chase["finish_row"])].copy()
    chase.drop(columns=["_finished", "finish_row"], inplace=True)

    out_cols = [
        "match_id",
        "innings",
        "ball",
        "over_raw",
        "ball_in_over_raw",
        "is_legal",
        "legal_balls_bowled",
        "balls_remaining",
        "target",
        "current_score",
        "runs_remaining",
        "wickets_lost",
        "wickets_remaining",
        "CRR",
        "RRR",
        "last_12_runs",
        "last_12_wkts",
        "pressure",
        "req_boundaries",
        "chase_win",
    ]

    return chase[out_cols].reset_index(drop=True)


# =========================
# MATCH STATE (OVER LEVEL)
# =========================
def build_match_state_over(ms_ball: pd.DataFrame) -> pd.DataFrame:
    # Define over number based on LEGAL balls bowled
    tmp = ms_ball.copy()
    tmp["over"] = ((tmp["legal_balls_bowled"] - 1) // 6 + 1).clip(lower=1).astype(int)

    # Take last row in each over snapshot (chronologically)
    ms_over = (
        tmp.sort_values(["match_id", "legal_balls_bowled"], kind="mergesort")
        .groupby(["match_id", "over"], as_index=False)
        .tail(1)
        .reset_index(drop=True)
    )

    keep = [
        "match_id", "over",
        "legal_balls_bowled", "balls_remaining",
        "target",
        "current_score", "runs_remaining",
        "wickets_lost", "wickets_remaining",
        "CRR", "RRR",
        "last_12_runs", "last_12_wkts",
        "pressure", "req_boundaries",
        "chase_win"
    ]
    return ms_over[keep]


# =========================
# PLOTS
# =========================
def plot_winrate_by_bins(df: pd.DataFrame, col: str, bins, title: str, filename: str):
    tmp = df.copy()
    tmp = tmp.replace([np.inf, -np.inf], np.nan).dropna(subset=[col, "chase_win"])
    tmp["bin"] = pd.cut(tmp[col], bins=bins, include_lowest=True)
    agg = tmp.groupby("bin")["chase_win"].mean().reset_index()

    plt.figure()
    plt.bar(agg["bin"].astype(str), agg["chase_win"])
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Win rate")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, filename), dpi=220)
    plt.close()

def run_sanity_plots(ms_ball: pd.DataFrame):
    ensure_dir(PLOTS_DIR)

    plot_winrate_by_bins(
        ms_ball, "runs_remaining",
        [0, 10, 25, 50, 75, 100, 140, 200, 300],
        "Win rate vs Runs Remaining",
        "winrate_runs_remaining.png"
    )
    plot_winrate_by_bins(
        ms_ball, "wickets_remaining",
        [0, 2, 4, 6, 8, 10],
        "Win rate vs Wickets Remaining",
        "winrate_wickets_remaining.png"
    )
    plot_winrate_by_bins(
        ms_ball, "RRR",
        [0, 6, 8, 10, 12, 14, 16, 20, 50],
        "Win rate vs Required Run Rate (RRR)",
        "winrate_rrr.png"
    )
    plot_winrate_by_bins(
        ms_ball, "pressure",
        [-10, -4, -2, 0, 2, 4, 6, 10, 50],
        "Win rate vs Pressure (RRR - CRR)",
        "winrate_pressure.png"
    )


# =========================
# MAIN
# =========================
def main():
    ensure_dir("data/processed")
    ensure_dir(PLOTS_DIR)

    df = load_data()
    ms_ball = build_match_state_ball(df)
    ms_over = build_match_state_over(ms_ball)

    ms_ball.to_csv(OUT_BALL, index=False)
    ms_over.to_csv(OUT_OVER, index=False)
    run_sanity_plots(ms_ball)

    print("Saved outputs:")
    print(" -", OUT_BALL)
    print(" -", OUT_OVER)
    print(" - plots in", PLOTS_DIR)

    print("\nBall-level preview:")
    print(ms_ball.head(10).to_string(index=False))
    print("\nOver-level preview:")
    print(ms_over.head(10).to_string(index=False))

if __name__ == "__main__":
    main()
