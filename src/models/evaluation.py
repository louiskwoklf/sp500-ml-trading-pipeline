"""Model evaluation and backtesting (T8)."""
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Sequence

from src.config import (
    BACKTEST_COST_RATE,
    BACKTEST_COST_RATE_SENSITIVITY,
    LABEL_HORIZON_DAYS,
    LOOKBACK_DAYS,
    MA_LONG_WINDOW,
    MA_SHORT_WINDOW,
    RETURN_THRESHOLD,
)
from src.data.features import build_dataset_t5
from src.data.storage import _sqlite_connect
from src.metrics import _accuracy, _confusion_3, _macro_f1
from src.models.training import _load_seq_npz, _predict_torch
from src.utils import (
    _finalize_plot,
    _require_matplotlib,
    _require_numpy,
    _require_pandas,
    _require_torch,
    _write_json,
    utc_now_iso,
)

def _save_confusion_plot(path: Path, cm, title: str) -> None:
    """Save a confusion matrix plot."""
    plt = _require_matplotlib(logging.getLogger("pipeline"))
    fig = plt.figure(figsize=(5.5, 5.0))
    ax = fig.add_subplot(111)
    im = ax.imshow(cm, aspect="auto")
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks([0, 1, 2])
    ax.set_yticks([0, 1, 2])
    ax.set_xticklabels(["Sell", "Hold", "Buy"])
    ax.set_yticklabels(["Sell", "Hold", "Buy"])
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(int(cm[i][j])), ha="center", va="center")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    _finalize_plot(fig, path, plt, dpi=220)

def _apply_action_long_only(prev_pos: int, action: int) -> int:
    """Apply a Buy/Hold/Sell action to a *long-only* position state.

    Position state:
    - 0 = flat (no SPY exposure)
    - 1 = long (fully invested in SPY)

    Action labels (dataset convention):
    - 0 = Sell  -> exit to flat
    - 1 = Hold  -> keep current position
    - 2 = Buy   -> enter/keep long

    Notes:
    - Repeated Buy when already long is a no-op (equivalent to Hold).
    - Repeated Sell when already flat is a no-op (equivalent to Hold).
    - Shorting/leverage is NOT used (assignment brief does not specify it).
    """
    a = int(action)
    p = int(prev_pos)
    if a == 2:
        return 1
    if a == 0:
        return 0
    return 1 if p == 1 else 0

def _compute_equity_curve(
    dates: Sequence[str],
    closes: Sequence[float],
    actions: Sequence[int],
    cost_rate: float,
):
    """Backtest a long-only equity curve.

    Framing:
    - We assume the policy chooses an action at each date `t` using information up to
      the close of `t`.
    - The resulting position is held over the next close-to-close interval (t -> t+1).

    Transaction costs:
    - `cost_rate` is applied *once per position change* (enter or exit).
    - No cost is charged for no-op repeated actions.

    Returns dict with keys: dates, equity, positions.
    """
    if len(dates) != len(closes) or len(dates) != len(actions):
        raise RuntimeError("Backtest inputs must have same length")
    if len(dates) < 2:
        return {"dates": list(dates), "equity": [1.0], "positions": [0]}

    equity = [1.0]
    positions: List[int] = []
    prev_pos = 0

    for i in range(len(dates) - 1):

        pos = _apply_action_long_only(prev_pos, int(actions[i]))
        positions.append(int(pos))

        c0 = float(closes[i])
        c1 = float(closes[i + 1])
        if math.isnan(c0) or math.isnan(c1) or c0 <= 0.0 or c1 <= 0.0:

            ret = 0.0
        else:
            ret = (c1 / c0) - 1.0

        traded = 1 if int(pos) != int(prev_pos) else 0
        cost = float(cost_rate) * float(traded)

        pnl = float(pos) * float(ret) - float(cost)
        equity.append(float(equity[-1] * (1.0 + pnl)))
        prev_pos = int(pos)

    positions.append(int(prev_pos))
    return {"dates": list(dates), "equity": equity, "positions": positions}

def _save_equity_plot(
    path: Path,
    _dates: Sequence[str],
    equity: Sequence[float],
    bench: Sequence[float],
    title: str,
) -> None:
    """Save equity curve plot vs benchmark."""
    plt = _require_matplotlib(logging.getLogger("pipeline"))
    fig = plt.figure(figsize=(9, 4.6))
    ax = fig.add_subplot(111)
    ax.plot(list(range(len(equity))), list(equity), label="Policy")
    ax.plot(list(range(len(bench))), list(bench), label="Buy&Hold")
    ax.set_title(title)
    ax.set_xlabel("Time step")
    ax.set_ylabel("Equity")
    ax.legend()
    fig.tight_layout()
    _finalize_plot(fig, path, plt, dpi=220)

def _read_close_series_for_dates(db_path: str, dates: Sequence[str], logger: logging.Logger):
    """Fetch close prices for the given dates from SQLite clean_prices."""
    pd = _require_pandas(logger)
    conn = _sqlite_connect(Path(db_path))
    try:
        placeholders = ",".join(["?"] * len(dates))
        q = f"SELECT date, close FROM clean_prices WHERE date IN ({placeholders})"
        df = pd.read_sql_query(q, conn, params=list(dates))
    finally:
        conn.close()

    if df.empty:
        raise RuntimeError("No close prices returned for requested dates")

    mp = {str(r["date"]): float(r["close"]) for _, r in df.iterrows()}
    closes = []
    missing = 0
    for d in dates:
        if d in mp:
            closes.append(mp[d])
        else:
            closes.append(float("nan"))
            missing += 1
    if missing > 0:
        logger.warning("Missing close prices for %d/%d backtest dates", missing, len(dates))
    return closes

def _ma_crossover_actions(
    db_path: str,
    dates: Sequence[str],
    short_w: int,
    long_w: int,
    logger: logging.Logger,
):
    """Moving-average crossover baseline producing actions in {0,1,2} (long-only).

    Interpretation:
    - If short MA > long MA => action=2 (Buy / be long)
    - If short MA < long MA => action=0 (Sell / be flat)
    - Else or insufficient history => action=1 (Hold)

    Note: This baseline does NOT short; it simply toggles between flat and long.
    """
    pd = _require_pandas(logger)

    conn = _sqlite_connect(Path(db_path))
    try:
        df = pd.read_sql_query("SELECT date, close FROM clean_prices ORDER BY date ASC;", conn)
    finally:
        conn.close()

    df["date"] = df["date"].astype(str)
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df.dropna(subset=["close"]).copy()

    df["ma_s"] = df["close"].rolling(window=short_w, min_periods=short_w).mean()
    df["ma_l"] = df["close"].rolling(window=long_w, min_periods=long_w).mean()

    def _sig(ms, ml):
        if pd.isna(ms) or pd.isna(ml):
            return 1
        if float(ms) > float(ml):
            return 2
        if float(ms) < float(ml):
            return 0
        return 1

    df["action"] = [int(_sig(ms, ml)) for ms, ml in zip(df["ma_s"], df["ma_l"])]

    mp = {str(r["date"]): int(r["action"]) for _, r in df.iterrows()}
    return [int(mp.get(str(d), 1)) for d in dates]

def run_evaluation_t8(  # pylint: disable=too-many-locals,too-many-statements
    paths: Dict[str, Path],
    logger: logging.Logger,
    db_path: str,
    checkpoint_path: str,
) -> Dict[str, Any]:
    """T8: Evaluate once on test split, compute baselines, and run a coded backtest."""
    torch = _require_torch(logger)
    np = _require_numpy(logger)
    pd = _require_pandas(logger)

    metrics_dir = paths["metrics"]
    figs_dir = paths["figures"]
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    out_json = metrics_dir / "t8_test_results.json"
    out_csv = metrics_dir / "t8_test_results_table.csv"

    if out_json.exists() and out_csv.exists():
        logger.info("T8 test results already exist; skipping test evaluation")
        return {
            "test_results_json": out_json.as_posix(),
            "test_results_csv": out_csv.as_posix(),
            "skipped": True,
        }

    if not Path(checkpoint_path).exists():
        raise RuntimeError(f"Checkpoint not found: {checkpoint_path}")

    try:
        obj = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except TypeError:
        obj = torch.load(checkpoint_path, map_location="cpu")
    cfg = obj.get("config", {})
    decision_rule = cfg.get("decision_rule", {"type": "argmax"})
    mu = obj.get("mu")
    sd = obj.get("sd")
    state = obj.get("state_dict")

    if state is None or mu is None or sd is None:
        raise RuntimeError("Checkpoint missing required fields (state_dict/mu/sd)")

    series_ids = cfg.get("series_ids", [])
    lookback = int(cfg.get("lookback", LOOKBACK_DAYS))
    horizon = int(cfg.get("H", LABEL_HORIZON_DAYS))
    theta = float(cfg.get("theta", RETURN_THRESHOLD))

    ds = build_dataset_t5(paths, logger, db_path, series_ids, lookback, horizon, theta)
    loaded = _load_seq_npz(ds["npz_path"], logger)

    x_test = loaded["X_test"]
    y_test = loaded["y_test"]
    d_test = [str(x) for x in loaded["d_test"].tolist()]

    device_str = str(cfg.get("device", "cpu"))

    y_pred = _predict_torch(
        state,
        mu,
        sd,
        x_test,
        device_str=device_str,
        logger=logger,
        decision_rule=decision_rule if isinstance(decision_rule, dict) else None,
    )

    true_counts = {
        "sell": int((y_test == 0).sum()),
        "hold": int((y_test == 1).sum()),
        "buy": int((y_test == 2).sum()),
    }
    pred_arr = np.asarray([int(x) for x in y_pred], dtype=int)
    pred_counts = {
        "sell": int((pred_arr == 0).sum()),
        "hold": int((pred_arr == 1).sum()),
        "buy": int((pred_arr == 2).sum()),
    }
    logger.info("T8 test label counts: %s", true_counts)
    logger.info("T8 test pred  counts: %s", pred_counts)

    y_true_list = [int(x) for x in y_test.tolist()]
    model_acc = _accuracy(y_true_list, y_pred)
    model_f1 = _macro_f1(y_true_list, y_pred)
    cm = _confusion_3(y_true_list, y_pred)

    cm_path = figs_dir / "t8_confusion_matrix_test.png"
    _save_confusion_plot(cm_path, cm, title="T8 Confusion Matrix (Test 2025)")

    hold_pred = [1 for _ in y_pred]
    hold_acc = _accuracy(y_true_list, hold_pred)
    hold_f1 = _macro_f1(y_true_list, hold_pred)

    sell_pred = [0 for _ in y_pred]
    sell_acc = _accuracy(y_true_list, sell_pred)
    sell_f1 = _macro_f1(y_true_list, sell_pred)

    buy_pred = [2 for _ in y_pred]
    buy_acc = _accuracy(y_true_list, buy_pred)
    buy_f1 = _macro_f1(y_true_list, buy_pred)

    ma_actions = _ma_crossover_actions(
        db_path=db_path,
        dates=d_test,
        short_w=MA_SHORT_WINDOW,
        long_w=MA_LONG_WINDOW,
        logger=logger,
    )
    ma_acc = _accuracy(y_true_list, ma_actions)
    ma_f1 = _macro_f1(y_true_list, ma_actions)

    closes = _read_close_series_for_dates(db_path=db_path, dates=d_test, logger=logger)

    bench_actions = [2] + [1 for _ in range(max(0, len(d_test) - 1))]

    cost_rate = BACKTEST_COST_RATE
    cost_rate_sensitivity = BACKTEST_COST_RATE_SENSITIVITY
    eq_model = _compute_equity_curve(d_test, closes, y_pred, cost_rate=cost_rate)
    eq_bench = _compute_equity_curve(d_test, closes, bench_actions, cost_rate=0.0)
    eq_model_cost = _compute_equity_curve(d_test, closes, y_pred, cost_rate=cost_rate_sensitivity)

    eq_path = figs_dir / "t8_equity_curve_test.png"
    _save_equity_plot(
        eq_path,
        eq_model["dates"],
        eq_model["equity"],
        eq_bench["equity"],
        title="T8 Backtest (Test 2025): Long-only",
    )

    rows = [
        {
            "model": "LSTMPolicyNet",
            "split": "test",
            "accuracy": float(model_acc),
            "macro_f1": float(model_f1),
        },
        {
            "model": "AlwaysHold",
            "split": "test",
            "accuracy": float(hold_acc),
            "macro_f1": float(hold_f1),
        },
        {
            "model": "AlwaysSell",
            "split": "test",
            "accuracy": float(sell_acc),
            "macro_f1": float(sell_f1),
        },
        {
            "model": "AlwaysBuy",
            "split": "test",
            "accuracy": float(buy_acc),
            "macro_f1": float(buy_f1),
        },
        {
            "model": f"MACrossover({MA_SHORT_WINDOW},{MA_LONG_WINDOW})",
            "split": "test",
            "accuracy": float(ma_acc),
            "macro_f1": float(ma_f1),
        },
    ]
    pd.DataFrame(rows).to_csv(out_csv, index=False)

    out = {
        "generated_at_utc": utc_now_iso(),
        "config": {
            "lookback": lookback,
            "H": horizon,
            "theta": float(theta),
            "series_ids": list(series_ids),
        },
        "metrics": {
            "lstm_policy": {
                "accuracy": float(model_acc),
                "macro_f1": float(model_f1),
                "confusion": cm,
                "true_counts": true_counts,
                "pred_counts": pred_counts,
            },
            "always_hold": {"accuracy": float(hold_acc), "macro_f1": float(hold_f1)},
            "always_sell": {"accuracy": float(sell_acc), "macro_f1": float(sell_f1)},
            "always_buy": {"accuracy": float(buy_acc), "macro_f1": float(buy_f1)},
            "ma_crossover": {
                "short": MA_SHORT_WINDOW,
                "long": MA_LONG_WINDOW,
                "accuracy": float(ma_acc),
                "macro_f1": float(ma_f1),
            },
        },
        "backtest": {
            "transaction_cost_rate": float(cost_rate),
            "equity_final_policy": (
                float(eq_model["equity"][-1]) if eq_model["equity"] else None
            ),
            "equity_final_buy_hold": (
                float(eq_bench["equity"][-1]) if eq_bench["equity"] else None
            ),
            "sensitivity": {
                "transaction_cost_rate": float(cost_rate_sensitivity),
                "equity_final_policy": (
                    float(eq_model_cost["equity"][-1]) if eq_model_cost["equity"] else None
                ),
            },
            "equity_curve_plot": eq_path.as_posix(),
        },
        "artifacts": {
            "results_table_csv": out_csv.as_posix(),
            "confusion_plot": cm_path.as_posix(),
            "equity_plot": eq_path.as_posix(),
            "dataset_npz": ds["npz_path"],
            "dataset_summary": ds["summary_path"],
        },
        "notes": [
            (
                "Test evaluation is written once; subsequent pipeline runs will not overwrite "
                "it unless you delete the results files."
            ),
            (
                "Backtest is long-only (flat/long). Actions are applied as a state machine; "
                "transaction costs apply only when the position changes (enter/exit)."
            ),
            (
                "Default backtest uses zero transaction cost (not specified in the assignment); "
                "a small-cost sensitivity is also reported."
            ),
            (
                "Buy & Hold benchmark is implemented as a single Buy on the first day "
                "followed by Hold thereafter."
            ),
        ],
    }

    _write_json(out_json, out)
    logger.info("T8 wrote test results: %s", out_json.as_posix())
    logger.info("T8 wrote results table: %s", out_csv.as_posix())

    return {
        "test_results_json": out_json.as_posix(),
        "test_results_csv": out_csv.as_posix(),
        "skipped": False,
    }
