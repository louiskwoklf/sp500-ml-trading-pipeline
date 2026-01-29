"""Feature engineering and dataset construction."""
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Sequence

from src.config import (
    RET_WINDOW_LONG,
    RET_WINDOW_SHORT,
    TIME_SPLIT_TEST_START,
    TIME_SPLIT_TRAIN_END,
    TIME_SPLIT_VAL_END,
)
from src.data.storage import _read_clean_tables_from_sqlite
from src.utils import _require_numpy, _require_pandas, _write_json, utc_now_iso


def _build_feature_frame(
    prices_df,
    external_long_df,
    series_ids: Sequence[str],
    logger: logging.Logger,
):
    """Build a single aligned feature frame indexed by date.

    Leakage guardrail: features are computed using information available at or before each date.
    """
    pd = _require_pandas(logger)

    prices = prices_df.copy()
    prices.columns = [str(c).strip().lower() for c in prices.columns]
    prices["date"] = pd.to_datetime(prices["date"], errors="coerce")
    prices = prices.dropna(subset=["date"]).sort_values("date").copy()

    # External: pivot to wide features by series_id
    ext = external_long_df.copy()
    ext.columns = [str(c).strip().lower() for c in ext.columns]
    if ext.empty:
        # Still allow a prices-only dataset
        wide = pd.DataFrame(index=prices["date"]).reset_index().rename(columns={"index": "date"})
        for sid in series_ids:
            wide[sid] = pd.NA
    else:
        ext["date"] = pd.to_datetime(ext["date"], errors="coerce")
        ext = ext.dropna(subset=["date"]).copy()
        wide = ext.pivot_table(index="date", columns="series_id", values="value", aggfunc="last").reset_index()

    # Merge on date (clean_external is already aligned to SPY trading days)
    df = prices.merge(wide, on="date", how="left")
    df = df.sort_values("date").reset_index(drop=True)

    # --- Price-derived features ---
    # Note: using close and volume at date t is permitted (end-of-day decision framing).
    df["log_close"] = df["close"].apply(lambda x: math.log(x) if x and x > 0 else float("nan"))
    df["log_volume"] = df["volume"].apply(lambda x: math.log1p(x) if x is not None and x >= 0 else float("nan"))
    df["close_ret_1d"] = df["close"].pct_change()

    # Rolling statistics (past-looking)
    df[f"ret_mean_{RET_WINDOW_SHORT}"] = df["close_ret_1d"].rolling(
        window=RET_WINDOW_SHORT, min_periods=RET_WINDOW_SHORT
    ).mean()
    df[f"ret_std_{RET_WINDOW_SHORT}"] = df["close_ret_1d"].rolling(
        window=RET_WINDOW_SHORT, min_periods=RET_WINDOW_SHORT
    ).std()
    df[f"ret_mean_{RET_WINDOW_LONG}"] = df["close_ret_1d"].rolling(
        window=RET_WINDOW_LONG, min_periods=RET_WINDOW_LONG
    ).mean()
    df[f"ret_std_{RET_WINDOW_LONG}"] = df["close_ret_1d"].rolling(
        window=RET_WINDOW_LONG, min_periods=RET_WINDOW_LONG
    ).std()

    # External features: level + daily change (when meaningful)
    for sid in series_ids:
        if sid in df.columns:
            df[f"{sid}_level"] = pd.to_numeric(df[sid], errors="coerce")
            df[f"{sid}_chg_1d"] = df[f"{sid}_level"].diff()
        else:
            df[f"{sid}_level"] = pd.NA
            df[f"{sid}_chg_1d"] = pd.NA

    # Keep a stable, explicit feature list
    feature_cols: List[str] = [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "log_close",
        "log_volume",
        "close_ret_1d",
        f"ret_mean_{RET_WINDOW_SHORT}",
        f"ret_std_{RET_WINDOW_SHORT}",
        f"ret_mean_{RET_WINDOW_LONG}",
        f"ret_std_{RET_WINDOW_LONG}",
    ]
    for sid in series_ids:
        feature_cols.extend([f"{sid}_level", f"{sid}_chg_1d"])

    # Ensure numeric
    for c in feature_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # Date as YYYY-MM-DD string for artifacts/splits
    df["date_str"] = df["date"].dt.date.astype(str)

    logger.info("Built feature frame with %d rows and %d features", len(df), len(feature_cols))
    return df, feature_cols


def _make_labels(df, horizon: int, theta: float, logger: logging.Logger):
    """Create Buy/Hold/Sell labels using forward returns over horizon H with threshold theta.

    y in {0,1,2} corresponds to {Sell, Hold, Buy}.
    """
    pd = _require_pandas(logger)

    if horizon <= 0:
        raise RuntimeError("horizon must be positive")
    if theta <= 0:
        raise RuntimeError("theta must be positive")

    out = df.copy()
    out["fwd_close"] = out["close"].shift(-horizon)
    out["fwd_ret"] = (out["fwd_close"] / out["close"]) - 1.0

    def _label(r: float) -> int:
        if r > theta:
            return 2  # Buy
        if r < -theta:
            return 0  # Sell
        return 1  # Hold

    out["y"] = out["fwd_ret"].apply(lambda r: _label(float(r)) if pd.notna(r) else pd.NA)

    logger.info("Created labels with horizon=%d and theta=%.6f", horizon, theta)
    return out


def _build_sequence_arrays(
    df,
    feature_cols: Sequence[str],
    lookback: int,
    logger: logging.Logger,
):
    """Convert a labeled feature frame into sequence arrays.

    Produces X shape [N, L, F], y shape [N], dates shape [N].
    """
    np = _require_numpy(logger)

    if lookback <= 1:
        raise RuntimeError("lookback must be > 1")

    # Drop rows with missing features or missing label
    work = df.copy()
    needed = list(feature_cols) + ["y", "date_str"]
    work = work.dropna(subset=needed).reset_index(drop=True)

    values = work[list(feature_cols)].to_numpy(dtype=float)
    labels = work["y"].to_numpy(dtype=int)
    dates = work["date_str"].to_numpy(dtype=str)

    if len(work) < lookback:
        raise RuntimeError("Not enough rows after cleaning to create a single sequence")

    xs = []
    ys = []
    ds = []
    for i in range(lookback - 1, len(work)):
        x_win = values[i - lookback + 1 : i + 1, :]
        xs.append(x_win)
        ys.append(int(labels[i]))
        ds.append(str(dates[i]))

    X = np.asarray(xs, dtype=float)
    y = np.asarray(ys, dtype=int)
    d = np.asarray(ds, dtype=str)

    logger.info("Built sequences: X=%s y=%s", str(X.shape), str(y.shape))
    return X, y, d


def _split_by_date(dates: Sequence[str]):
    """Assign split labels based on end-of-window date.

    Policy (fixed for this coursework run):
    - Train: <= TIME_SPLIT_TRAIN_END
    - Val:   (TIME_SPLIT_TRAIN_END+1) .. TIME_SPLIT_VAL_END
    - Test:  >= TIME_SPLIT_TEST_START
    """
    out = []
    for ds in dates:
        if ds <= TIME_SPLIT_TRAIN_END:
            out.append("train")
        elif ds <= TIME_SPLIT_VAL_END:
            out.append("val")
        else:
            out.append("test")
    return out


def build_dataset_t5(
    paths: Dict[str, Path],
    logger: logging.Logger,
    db_path: str,
    series_ids: Sequence[str],
    lookback: int,
    horizon: int,
    theta: float,
) -> Dict[str, Any]:
    """T5: Dataset construction + sampling.

    - Reads CLEAN tables from SQLite
    - Builds a feature frame aligned by date
    - Creates Buy/Hold/Sell labels from forward returns (H, theta)
    - Builds sequence dataset for LSTM: X [N, L, F], y [N]
    - Applies a strict time-based split (train/val/test)
    - Writes dataset artifacts under artifacts/data/datasets/

    Returns a dict with artifact paths and dataset sizes.
    """
    pd = _require_pandas(logger)
    np = _require_numpy(logger)

    prices_df, external_df = _read_clean_tables_from_sqlite(db_path=db_path, logger=logger)
    feat_df, feature_cols = _build_feature_frame(
        prices_df=prices_df,
        external_long_df=external_df,
        series_ids=series_ids,
        logger=logger,
    )

    labeled = _make_labels(feat_df, horizon=horizon, theta=theta, logger=logger)

    # Important: the last `horizon` rows have no label; drop them before sequencing
    labeled = labeled.iloc[:-horizon].copy() if horizon > 0 and len(labeled) > horizon else labeled.copy()

    # Optional: drop early warmup rows where rolling/external are not yet populated
    # We do this implicitly via dropna in _build_sequence_arrays.

    X, y, d = _build_sequence_arrays(
        df=labeled,
        feature_cols=feature_cols,
        lookback=lookback,
        logger=logger,
    )

    splits = _split_by_date(d)
    splits_arr = np.asarray(splits)

    def _take(mask):
        return X[mask], y[mask], d[mask]

    train_mask = splits_arr == "train"
    val_mask = splits_arr == "val"
    test_mask = splits_arr == "test"

    X_train, y_train, d_train = _take(train_mask)
    X_val, y_val, d_val = _take(val_mask)
    X_test, y_test, d_test = _take(test_mask)

    if len(y_train) == 0 or len(y_val) == 0 or len(y_test) == 0:
        raise RuntimeError(
            "One of the splits is empty. Check date range and split boundaries. "
            f"train={len(y_train)} val={len(y_val)} test={len(y_test)}"
        )

    # Class balance summary
    def _balance(y_arr):
        counts = {
            "sell": int((y_arr == 0).sum()),
            "hold": int((y_arr == 1).sum()),
            "buy": int((y_arr == 2).sum()),
        }
        total = int(len(y_arr))
        return {"total": total, **counts}

    datasets_dir = paths["data"] / "datasets"
    datasets_dir.mkdir(parents=True, exist_ok=True)

    tag = f"L{lookback}_H{horizon}_theta{theta:.6f}"
    npz_path = datasets_dir / f"seq_dataset_{tag}.npz"
    summary_path = datasets_dir / f"seq_dataset_{tag}_summary.json"

    np.savez_compressed(
        npz_path,
        X_train=X_train,
        y_train=y_train,
        d_train=d_train,
        X_val=X_val,
        y_val=y_val,
        d_val=d_val,
        X_test=X_test,
        y_test=y_test,
        d_test=d_test,
        feature_names=np.asarray(list(feature_cols), dtype=str),
        config=np.asarray([tag], dtype=str),
    )

    summary = {
        "generated_at_utc": utc_now_iso(),
        "db_path": db_path,
        "parameters": {
            "lookback_L": lookback,
            "horizon_H": horizon,
            "theta": float(theta),
            "label_mapping": {"0": "Sell", "1": "Hold", "2": "Buy"},
            "split_policy": {
                "train_end": TIME_SPLIT_TRAIN_END,
                "val_end": TIME_SPLIT_VAL_END,
                "test_start": TIME_SPLIT_TEST_START,
            },
        },
        "shapes": {
            "N_total": int(len(y)),
            "L": int(lookback),
            "F": int(len(feature_cols)),
            "train": {"X": list(X_train.shape), "y": list(y_train.shape)},
            "val": {"X": list(X_val.shape), "y": list(y_val.shape)},
            "test": {"X": list(X_test.shape), "y": list(y_test.shape)},
        },
        "date_ranges": {
            "train": {"min": str(min(d_train)), "max": str(max(d_train))},
            "val": {"min": str(min(d_val)), "max": str(max(d_val))},
            "test": {"min": str(min(d_test)), "max": str(max(d_test))},
        },
        "class_balance": {
            "train": _balance(y_train),
            "val": _balance(y_val),
            "test": _balance(y_test),
        },
        "feature_names": list(feature_cols),
        "artifacts": {
            "npz_path": npz_path.as_posix(),
            "summary_path": summary_path.as_posix(),
        },
        "notes": [
            "Sequences are built using a rolling lookback window ending at each date.",
            "Labels use forward returns (close[t+H]/close[t]-1) with threshold ±theta.",
            "Splits are strictly time-based to avoid leakage.",
        ],
    }

    _write_json(summary_path, summary)
    logger.info("Wrote dataset: %s", npz_path.as_posix())
    logger.info("Wrote dataset summary: %s", summary_path.as_posix())

    # Extra sanity checks: no NaNs
    if np.isnan(X_train).any() or np.isnan(X_val).any() or np.isnan(X_test).any():
        raise RuntimeError("NaNs found in one of the split feature tensors")

    return {
        "npz_path": npz_path.as_posix(),
        "summary_path": summary_path.as_posix(),
        "N_total": int(len(y)),
        "N_train": int(len(y_train)),
        "N_val": int(len(y_val)),
        "N_test": int(len(y_test)),
        "L": int(lookback),
        "F": int(len(feature_cols)),
    }
