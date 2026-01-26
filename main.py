"""
An AI-Based Decision System for Trading Policies on the S&P 500
"""

import logging
import sys
import os
import random
import time
import platform
import json
import hashlib
import math
import io
import urllib.error
import urllib.request
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class RunConfig:
    """Configuration for a single pipeline run."""
    artifacts_dir: Path
    seed: int
    log_level: str


@dataclass(frozen=True)
class PriceRow:
    """A single daily OHLCV row for SPY (validated)."""
    date: str  # YYYY-MM-DD
    open: float
    high: float
    low: float
    close: float
    volume: float


@dataclass(frozen=True)
class ExternalRow:
    """A single external observation in long format (validated)."""
    date: str  # YYYY-MM-DD
    series_id: str
    value: float


def utc_now_iso() -> str:
    """Return current UTC time as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


def ensure_artifacts_layout(artifacts_dir: Path) -> Dict[str, Path]:
    """Create the standard artifacts directory layout and return subpaths."""
    subdirs = {
        "root": artifacts_dir,
        "logs": artifacts_dir / "logs",
        "figures": artifacts_dir / "figures",
        "models": artifacts_dir / "models",
        "metrics": artifacts_dir / "metrics",
        "data": artifacts_dir / "data",
    }
    for p in subdirs.values():
        p.mkdir(parents=True, exist_ok=True)
    return subdirs


def setup_logging(logs_dir: Path, level: str) -> logging.Logger:
    """Configure logging to both console and a file under artifacts/logs/."""
    logger = logging.getLogger("pipeline")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.propagate = False    # prevent duplicate logs if re-run in same process

    # Clear handlers if re-invoked (e.g., tests / interactive runs)
    while logger.handlers:
        logger.handlers.pop()

    log_path = logs_dir / "pipeline.log"

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    logger.addHandler(console)

    fileh = logging.FileHandler(log_path, encoding="utf-8")
    fileh.setFormatter(fmt)
    logger.addHandler(fileh)

    logger.info("Logging to %s", log_path.as_posix())
    return logger


def set_global_seeds(seed: int, logger: Optional[logging.Logger] = None) -> None:
    """Best-effort deterministic seeding across common libs."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    if logger:
        logger.info("Set PYTHONHASHSEED and random.seed(%d)", seed)
    
    try:
        import numpy as np  # type: ignore
        np.random.seed(seed)
        if logger:
            logger.info("Set numpy.random.seed(%d)", seed)
    except Exception:
        if logger:
            logger.info("NumPy not available; skipping numpy seeding")

    try:
        import torch    # type: ignore
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # If torch supports it, prefer deterministic algorithms
        try:
            torch.use_deterministic_algorithms(True)
        except Exception:
            pass
        if logger:
            logger.info("Set torch seeds (CPU/CUDA) with seed=%d", seed)
    except Exception:
        if logger:
            logger.info("PyTorch not available; skipping torch seeding")


def log_stage(logger: logging.Logger, name: str) -> float:
    """Log stage start; return start time."""
    logger.info("==> START: %s", name)
    return time.time()


def end_stage(logger: logging.Logger, name: str, t0: float) -> None:
    """Log stage end and duration."""
    dt = time.time() - t0
    logger.info("<== END:   %s (%.2fs)", name, dt)


def _require_pandas(logger: logging.Logger):
    """Import pandas lazily and raise a helpful error if unavailable."""
    try:
        import pandas as pd  # type: ignore
        return pd
    except Exception as exc:  # pragma: no cover
        logger.error(
            "pandas is required for data acquisition. Ensure it is installed in environment.yml."
        )
        raise RuntimeError("Missing dependency: pandas") from exc



def _require_numpy(logger: logging.Logger):
    """Import numpy lazily and raise a helpful error if unavailable."""
    try:
        import numpy as np  # type: ignore
        return np
    except Exception as exc:  # pragma: no cover
        logger.error(
            "numpy is required for dataset construction. Ensure it is installed in environment.yml."
        )
        raise RuntimeError("Missing dependency: numpy") from exc


# Helper: Lazy import matplotlib with Agg backend for headless environments
def _require_matplotlib(logger: logging.Logger):
    """Import matplotlib.pyplot as plt with 'Agg' backend, raise error if unavailable."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore
        return plt
    except Exception as exc:  # pragma: no cover
        logger.error(
            "matplotlib is required for plotting. Ensure it is installed in environment.yml."
        )
        raise RuntimeError("Missing dependency: matplotlib") from exc


def _require_torch(logger: logging.Logger):
    """Import torch lazily and raise a helpful error if unavailable."""
    try:
        import torch  # type: ignore
        return torch
    except Exception as exc:  # pragma: no cover
        logger.error(
            "PyTorch is required for training/evaluation (T8). Ensure it is installed in environment.yml."
        )
        raise RuntimeError("Missing dependency: torch") from exc


def _sha256_bytes(data: bytes) -> str:
    """Return SHA-256 hex digest for a byte string."""
    return hashlib.sha256(data).hexdigest()


def _download_bytes(url: str, timeout_s: int, logger: logging.Logger) -> bytes:
    """Download a URL and return response bytes."""
    logger.info("Downloading: %s", url)
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (compatible; ELEC0136-pipeline/1.0; +https://ucl.ac.uk)"
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return resp.read()
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"HTTP error downloading {url}: {exc.code}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Network error downloading {url}: {exc.reason}") from exc


def _read_csv_bytes(data: bytes, logger: logging.Logger):
    """Parse CSV bytes into a pandas DataFrame."""
    pd = _require_pandas(logger)
    return pd.read_csv(io.BytesIO(data))


def _write_bytes(path: Path, data: bytes) -> None:
    """Write bytes to disk, creating parent directories if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _write_json(path: Path, payload: object) -> None:
    """Write a JSON payload with stable formatting."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _load_json_if_exists(path: Path) -> Dict:
    """Load JSON dict if path exists; otherwise return empty dict."""
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _date_to_ymd(dt_obj: object) -> str:
    """Convert a datetime-like object to YYYY-MM-DD."""
    # pandas Timestamp supports .date(); datetime supports .date(); string passthrough
    if isinstance(dt_obj, str):
        return dt_obj[:10]
    try:
        d = dt_obj.date()  # type: ignore[attr-defined]
        return d.isoformat()
    except Exception:
        return str(dt_obj)[:10]


def _db_path(paths: Dict[str, Path]) -> Path:
    """Return the SQLite DB path under artifacts/data/."""
    paths["data"].mkdir(parents=True, exist_ok=True)
    return paths["data"] / "marketdata.sqlite"


def _sqlite_connect(db_path: Path) -> sqlite3.Connection:
    """Create a SQLite connection with sensible defaults."""
    conn = sqlite3.connect(db_path.as_posix())
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    return conn


def _create_tables(conn: sqlite3.Connection) -> None:
    """Create RAW/CLEAN tables for prices and external series (long format)."""
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS raw_prices (
            date TEXT PRIMARY KEY,
            open REAL,
            high REAL,
            low REAL,
            close REAL,
            volume REAL
        );

        CREATE TABLE IF NOT EXISTS clean_prices (
            date TEXT PRIMARY KEY,
            open REAL,
            high REAL,
            low REAL,
            close REAL,
            volume REAL
        );

        CREATE TABLE IF NOT EXISTS raw_external (
            date TEXT NOT NULL,
            series_id TEXT NOT NULL,
            value REAL,
            PRIMARY KEY (date, series_id)
        );

        CREATE TABLE IF NOT EXISTS clean_external (
            date TEXT NOT NULL,
            series_id TEXT NOT NULL,
            value REAL,
            PRIMARY KEY (date, series_id)
        );

        CREATE TABLE IF NOT EXISTS series_metadata (
            series_id TEXT PRIMARY KEY,
            source TEXT,
            url TEXT,
            frequency TEXT,
            retrieved_at_utc TEXT,
            sha256 TEXT,
            notes TEXT
        );
        """
    )


def _upsert_prices_table(conn: sqlite3.Connection, table: str, df, logger: logging.Logger) -> int:
    """Idempotently upsert a prices DataFrame into a given table."""
    required = {"date", "open", "high", "low", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        raise RuntimeError(f"Prices df missing columns: {sorted(missing)}")

    rows: List[Tuple[str, float, float, float, float, float]] = []
    for r in df.itertuples(index=False):
        rows.append(
            (
                _date_to_ymd(getattr(r, "date")),
                float(getattr(r, "open")),
                float(getattr(r, "high")),
                float(getattr(r, "low")),
                float(getattr(r, "close")),
                float(getattr(r, "volume")),
            )
        )

    sql = (
        f"INSERT INTO {table} (date, open, high, low, close, volume) "
        "VALUES (?, ?, ?, ?, ?, ?) "
        "ON CONFLICT(date) DO UPDATE SET "
        "open=excluded.open, high=excluded.high, low=excluded.low, close=excluded.close, volume=excluded.volume;"
    )
    conn.executemany(sql, rows)
    logger.info("Upserted %d rows into %s", len(rows), table)
    return len(rows)


def _upsert_external_table(conn: sqlite3.Connection, table: str, df, logger: logging.Logger) -> int:
    """Idempotently upsert external long-format observations into a given table."""
    required = {"date", "series_id", "value"}
    missing = required - set(df.columns)
    if missing:
        raise RuntimeError(f"External df missing columns: {sorted(missing)}")

    rows: List[Tuple[str, str, Optional[float]]] = []
    for r in df.itertuples(index=False):
        date_str = _date_to_ymd(getattr(r, "date"))
        sid = str(getattr(r, "series_id"))
        val = getattr(r, "value")
        rows.append((date_str, sid, None if val is None else (float(val) if val == val else None)))

    sql = (
        f"INSERT INTO {table} (date, series_id, value) "
        "VALUES (?, ?, ?) "
        "ON CONFLICT(date, series_id) DO UPDATE SET value=excluded.value;"
    )
    conn.executemany(sql, rows)
    logger.info("Upserted %d rows into %s", len(rows), table)
    return len(rows)


def _validate_prices(df, logger: logging.Logger):
    """Validate and clean SPY OHLCV. Returns (clean_df, report_dict)."""
    pd = _require_pandas(logger)
    report: Dict[str, Any] = {"input_rows": int(len(df))}

    # Normalize columns
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]

    # Required columns
    required = ["date", "open", "high", "low", "close", "volume"]
    for col in required:
        if col not in df.columns:
            raise RuntimeError(f"SPY prices missing required column: {col}")

    # Parse dates
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    before = len(df)
    df = df.dropna(subset=["date"]).copy()
    report["dropped_bad_dates"] = int(before - len(df))

    # Sort and deduplicate
    df = df.sort_values("date")
    before = len(df)
    df = df.drop_duplicates(subset=["date"], keep="last").copy()
    report["dropped_duplicate_dates"] = int(before - len(df))

    # Coerce numeric
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop rows with missing critical numeric values
    before = len(df)
    df = df.dropna(subset=["open", "high", "low", "close", "volume"]).copy()
    report["dropped_nan_ohlcv"] = int(before - len(df))

    # Basic range checks
    invalid = (
        (df["open"] <= 0)
        | (df["high"] <= 0)
        | (df["low"] <= 0)
        | (df["close"] <= 0)
        | (df["volume"] < 0)
        | (df["high"] < df[["open", "close", "low"]].max(axis=1))
        | (df["low"] > df[["open", "close", "high"]].min(axis=1))
        | (df["high"] < df["low"])
    )
    before = len(df)
    df = df.loc[~invalid].copy()
    report["dropped_invalid_ranges"] = int(before - len(df))

    # Trading-day coverage (approximate): report missing business days (not necessarily exact trading calendar)
    if not df.empty:
        all_bdays = pd.bdate_range(df["date"].min(), df["date"].max())
        present = pd.DatetimeIndex(df["date"].dt.normalize().unique())
        report["approx_missing_business_days"] = int(len(all_bdays.difference(present)))

    # Final format: date -> YYYY-MM-DD strings
    df["date"] = df["date"].dt.date.astype(str)

    report["output_rows"] = int(len(df))
    report["date_min"] = str(df["date"].min()) if not df.empty else None
    report["date_max"] = str(df["date"].max()) if not df.empty else None

    logger.info(
        "Validated prices: in=%d out=%d (dropped bad_dates=%d dup_dates=%d nan_ohlcv=%d invalid=%d)",
        report["input_rows"],
        report["output_rows"],
        report["dropped_bad_dates"],
        report["dropped_duplicate_dates"],
        report["dropped_nan_ohlcv"],
        report["dropped_invalid_ranges"],
    )
    return df.reset_index(drop=True), report


def _validate_external_long(df, expected_series: Sequence[str], logger: logging.Logger):
    """Validate external long-format observations. Returns (clean_df, report_dict)."""
    pd = _require_pandas(logger)
    report: Dict[str, Any] = {"input_rows": int(len(df))}

    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]

    required = ["date", "series_id", "value"]
    for col in required:
        if col not in df.columns:
            raise RuntimeError(f"External long missing required column: {col}")

    df["series_id"] = df["series_id"].astype(str)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    before = len(df)
    df = df.dropna(subset=["date"]).copy()
    report["dropped_bad_dates"] = int(before - len(df))

    # Keep only expected series if provided
    expected_set = set(str(s) for s in expected_series)
    before = len(df)
    df = df[df["series_id"].isin(expected_set)].copy()
    report["dropped_unexpected_series"] = int(before - len(df))

    # Coerce numeric, keep NaN (will forward-fill later)
    df["value"] = pd.to_numeric(df["value"], errors="coerce")

    # Sort and deduplicate by (date, series_id)
    df = df.sort_values(["series_id", "date"])
    before = len(df)
    df = df.drop_duplicates(subset=["date", "series_id"], keep="last").copy()
    report["dropped_duplicate_keys"] = int(before - len(df))

    # Report missingness by series (pre-alignment)
    miss = df.groupby("series_id")["value"].apply(lambda s: float(s.isna().mean())).to_dict()
    report["missing_rate_by_series_raw"] = miss

    # Final format: date -> YYYY-MM-DD strings
    df["date"] = df["date"].dt.date.astype(str)

    report["output_rows"] = int(len(df))
    logger.info(
        "Validated external long: in=%d out=%d (dropped bad_dates=%d unexpected_series=%d dup_keys=%d)",
        report["input_rows"],
        report["output_rows"],
        report["dropped_bad_dates"],
        report["dropped_unexpected_series"],
        report["dropped_duplicate_keys"],
    )
    return df.reset_index(drop=True), report


def _align_external_to_spy_dates(prices_df, external_long_df, series_ids: Sequence[str], logger: logging.Logger):
    """Align external series to SPY trading days and forward-fill macro series.

    Leakage guardrail: this uses only past values via forward-fill (no backfill).
    Returns aligned long-format DataFrame with one row per (date, series_id).
    """
    pd = _require_pandas(logger)

    # Ensure date columns are strings (YYYY-MM-DD)
    prices_dates = pd.to_datetime(prices_df["date"], errors="coerce")
    spy_days = pd.DatetimeIndex(prices_dates.dt.normalize().unique()).sort_values()

    ext = external_long_df.copy()
    ext["date"] = pd.to_datetime(ext["date"], errors="coerce")
    ext = ext.dropna(subset=["date"]).copy()

    # Pivot to wide. Important: some macro series (e.g., weekly ICSA) use observation
    # dates that can fall on non-trading days. If we reindex directly to SPY days,
    # we'd drop those observations and forward-fill would have nothing to carry.
    # Strategy: union the indices first, forward-fill on the union, then select SPY days.
    wide = ext.pivot_table(index="date", columns="series_id", values="value", aggfunc="last")

    full_index = wide.index.union(spy_days)
    wide = wide.reindex(full_index).sort_index().ffill()  # no backfill
    wide = wide.reindex(spy_days)

    # Ensure all requested series columns exist
    for sid in series_ids:
        if sid not in wide.columns:
            wide[sid] = pd.NA

    long_aligned = (
        wide.reset_index()
        .rename(columns={"index": "date"})
        .melt(id_vars=["date"], var_name="series_id", value_name="value")
    )
    long_aligned["date"] = pd.to_datetime(long_aligned["date"]).dt.date.astype(str)

    # Report missingness post alignment (will be used later to decide warmup cut)
    miss_post = long_aligned.groupby("series_id")["value"].apply(lambda s: float(s.isna().mean())).to_dict()
    logger.info("External missing rate after align+ffill (by series): %s", miss_post)
    return long_aligned.reset_index(drop=True), miss_post


def validate_and_store_sqlite(
    paths: Dict[str, Path],
    logger: logging.Logger,
    spy_raw_csv: str,
    external_raw_csv: str,
    series_ids: Sequence[str],
    provenance_path: str,
) -> Dict[str, Any]:
    """T4: Object model + validation + SQLite storage (RAW + CLEAN).

    - Loads raw CSV snapshots produced in T3
    - Validates and cleans prices + external
    - Aligns external series to SPY trading days (ffill only)
    - Stores RAW tables and CLEAN tables in SQLite with idempotent upserts
    - Writes a validation report artifact for the report (T4)
    """
    pd = _require_pandas(logger)

    # Load raw snapshots
    prices_raw = pd.read_csv(spy_raw_csv)
    external_raw = pd.read_csv(external_raw_csv)

    prices_clean, prices_report = _validate_prices(prices_raw, logger)
    external_clean, external_report = _validate_external_long(external_raw, series_ids, logger)

    external_aligned, miss_post = _align_external_to_spy_dates(prices_clean, external_clean, series_ids, logger)

    # Persist human-readable clean CSVs as artifacts
    clean_dir = paths["data"] / "clean"
    clean_dir.mkdir(parents=True, exist_ok=True)
    prices_clean_path = clean_dir / "clean_prices.csv"
    external_clean_path = clean_dir / "clean_external_long.csv"
    external_aligned_path = clean_dir / "clean_external_aligned_long.csv"

    prices_clean.to_csv(prices_clean_path, index=False)
    external_clean.to_csv(external_clean_path, index=False)
    external_aligned.to_csv(external_aligned_path, index=False)

    # SQLite storage
    db_path = _db_path(paths)
    conn = _sqlite_connect(db_path)
    try:
        _create_tables(conn)

        # RAW tables store what we downloaded (but normalized/deduped by PK to avoid duplicates)
        _upsert_prices_table(conn, "raw_prices", prices_raw.rename(columns={c: str(c).strip().lower() for c in prices_raw.columns}), logger)
        _upsert_external_table(conn, "raw_external", external_raw.rename(columns={c: str(c).strip().lower() for c in external_raw.columns}), logger)

        # CLEAN tables store validated prices and aligned external
        _upsert_prices_table(conn, "clean_prices", prices_clean, logger)
        _upsert_external_table(conn, "clean_external", external_aligned, logger)

        conn.commit()
    finally:
        conn.close()

    # Validation report artifact
    report = {
        "generated_at_utc": utc_now_iso(),
        "inputs": {
            "spy_raw_csv": spy_raw_csv,
            "external_raw_csv": external_raw_csv,
            "provenance_path": provenance_path,
        },
        "prices": prices_report,
        "external": {
            **external_report,
            "missing_rate_by_series_post_align_ffill": miss_post,
        },
        "outputs": {
            "db_path": db_path.as_posix(),
            "prices_clean_csv": prices_clean_path.as_posix(),
            "external_clean_csv": external_clean_path.as_posix(),
            "external_aligned_csv": external_aligned_path.as_posix(),
        },
        "notes": [
            "External series are aligned to SPY trading days and forward-filled only (no backfill) to avoid leakage.",
            "SQLite writes are idempotent via PKs and ON CONFLICT upserts.",
        ],
    }

    validation_path = paths["data"] / "validation_report.json"
    _write_json(validation_path, report)
    logger.info("Wrote validation report: %s", validation_path.as_posix())

    return {
        "db_path": db_path.as_posix(),
        "validation_report": validation_path.as_posix(),
        "prices_clean_rows": int(len(prices_clean)),
        "external_aligned_rows": int(len(external_aligned)),
    }


# === T5 Dataset Construction ===

def _read_clean_tables_from_sqlite(db_path: str, logger: logging.Logger):
    """Read clean_prices and clean_external tables from SQLite into DataFrames."""
    pd = _require_pandas(logger)

    if not Path(db_path).exists():
        raise RuntimeError(f"SQLite DB not found at: {db_path}")

    conn = _sqlite_connect(Path(db_path))
    try:
        prices = pd.read_sql_query(
            "SELECT date, open, high, low, close, volume FROM clean_prices ORDER BY date ASC;",
            conn,
        )
        external = pd.read_sql_query(
            "SELECT date, series_id, value FROM clean_external ORDER BY date ASC;",
            conn,
        )
    finally:
        conn.close()

    if prices.empty:
        raise RuntimeError("clean_prices is empty; cannot build dataset")

    return prices, external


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
    df["ret_mean_5"] = df["close_ret_1d"].rolling(window=5, min_periods=5).mean()
    df["ret_std_5"] = df["close_ret_1d"].rolling(window=5, min_periods=5).std()
    df["ret_mean_20"] = df["close_ret_1d"].rolling(window=20, min_periods=20).mean()
    df["ret_std_20"] = df["close_ret_1d"].rolling(window=20, min_periods=20).std()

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
        "ret_mean_5",
        "ret_std_5",
        "ret_mean_20",
        "ret_std_20",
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
    - Train: <= 2023-12-31
    - Val:   2024-01-01 .. 2024-12-31
    - Test:  >= 2025-01-01
    """
    out = []
    for ds in dates:
        if ds <= "2023-12-31":
            out.append("train")
        elif ds <= "2024-12-31":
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
                "train_end": "2023-12-31",
                "val_end": "2024-12-31",
                "test_start": "2025-01-01",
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


# === T7 Feature Analysis + Representation/Feature Impact ===

def _macro_f1(y_true, y_pred) -> float:
    """Compute macro-F1 for 3-class labels {0,1,2} without external deps."""
    # Confusion-based per-class precision/recall
    classes = [0, 1, 2]
    f1s = []
    for c in classes:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp == c)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != c and yp == c)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp != c)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
    return float(sum(f1s) / len(f1s))


def _nearest_centroid_fit(X, y):
    """Fit a simple nearest-centroid classifier. Returns (centroids, classes)."""
    np = __import__("numpy")
    classes = np.unique(y)
    centroids = {}
    for c in classes:
        centroids[int(c)] = X[y == c].mean(axis=0)
    return centroids, classes


def _nearest_centroid_predict(X, centroids, classes):
    """Predict using nearest centroid (euclidean distance)."""
    np = __import__("numpy")
    preds = []
    for row in X:
        best_c = None
        best_d = None
        for c in classes:
            c_int = int(c)
            d = float(np.sum((row - centroids[c_int]) ** 2))
            if best_d is None or d < best_d:
                best_d = d
                best_c = c_int
        preds.append(int(best_c) if best_c is not None else 1)
    return preds


def _standardize_train_apply(X_train, X_other):
    """Z-score standardize using train mean/std; guard against zero std."""
    np = __import__("numpy")
    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0)
    sd = np.where(sd == 0, 1.0, sd)
    return (X_train - mu) / sd, (X_other - mu) / sd


def _save_barplot(path: Path, labels: Sequence[str], values: Sequence[float], title: str, xlabel: str, ylabel: str, top_k: int = 30) -> None:
    """Save a simple bar plot for the top_k absolute values."""
    plt = _require_matplotlib(logging.getLogger("pipeline"))

    pairs = list(zip(labels, values))
    pairs = sorted(pairs, key=lambda x: abs(float(x[1])), reverse=True)
    pairs = pairs[: min(top_k, len(pairs))]

    labs = [p[0] for p in pairs][::-1]
    vals = [float(p[1]) for p in pairs][::-1]

    fig = plt.figure(figsize=(10, max(4, int(0.25 * len(labs)))))
    ax = fig.add_subplot(111)
    ax.barh(range(len(labs)), vals)
    ax.set_yticks(range(len(labs)))
    ax.set_yticklabels(labs)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.as_posix(), dpi=200)
    plt.close(fig)


def _save_hist(path: Path, series, title: str, xlabel: str) -> None:
    """Save a histogram for a numeric pandas Series."""
    plt = _require_matplotlib(logging.getLogger("pipeline"))
    data = [float(x) for x in series.dropna().to_list()]
    fig = plt.figure(figsize=(8, 4.5))
    ax = fig.add_subplot(111)
    ax.hist(data, bins=60)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Count")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.as_posix(), dpi=200)
    plt.close(fig)



def _save_corr_heatmap(path: Path, corr_df, title: str) -> None:
    """Save a correlation heatmap for a small correlation DataFrame."""
    plt = _require_matplotlib(logging.getLogger("pipeline"))

    mat = corr_df.to_numpy()
    labels = list(corr_df.columns)

    fig = plt.figure(figsize=(10, 9))
    ax = fig.add_subplot(111)
    im = ax.imshow(mat, vmin=-1.0, vmax=1.0, aspect="auto")
    ax.set_title(title)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.as_posix(), dpi=220)
    plt.close(fig)


# === T8 Training + Evaluation Protocol ===

class _SeqDataset:
    """Torch dataset for sequence classification."""

    def __init__(self, X, y):
        self.X = X
        self.y = y

    def __len__(self):
        return int(self.y.shape[0])

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def _load_seq_npz(npz_path: str, logger: logging.Logger):
    """Load the sequence dataset NPZ produced by T5."""
    np = _require_numpy(logger)
    if not Path(npz_path).exists():
        raise RuntimeError(f"Dataset NPZ not found: {npz_path}")
    d = np.load(npz_path, allow_pickle=False)
    out = {
        "X_train": d["X_train"],
        "y_train": d["y_train"],
        "d_train": d["d_train"],
        "X_val": d["X_val"],
        "y_val": d["y_val"],
        "d_val": d["d_val"],
        "X_test": d["X_test"],
        "y_test": d["y_test"],
        "d_test": d["d_test"],
        "feature_names": d["feature_names"],
    }
    logger.info(
        "Loaded NPZ: train=%s val=%s test=%s",
        str(out["X_train"].shape),
        str(out["X_val"].shape),
        str(out["X_test"].shape),
    )
    return out


def _standardize_sequences_train_apply(X_train, X_other, logger: logging.Logger):
    """Standardize sequences using train mean/std across (N,L)."""
    np = _require_numpy(logger)
    mu = X_train.reshape(-1, X_train.shape[-1]).mean(axis=0)
    sd = X_train.reshape(-1, X_train.shape[-1]).std(axis=0)
    sd = np.where(sd == 0, 1.0, sd)
    X_train_s = (X_train - mu) / sd
    X_other_s = (X_other - mu) / sd
    return X_train_s, X_other_s, mu, sd


def _accuracy(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """Compute accuracy."""
    if not y_true:
        return 0.0
    correct = sum(1 for yt, yp in zip(y_true, y_pred) if int(yt) == int(yp))
    return float(correct / len(y_true))


def _confusion_3(y_true: Sequence[int], y_pred: Sequence[int]):
    """3x3 confusion matrix for labels {0,1,2}."""
    m = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
    for yt, yp in zip(y_true, y_pred):
        yt_i = int(yt)
        yp_i = int(yp)
        if 0 <= yt_i <= 2 and 0 <= yp_i <= 2:
            m[yt_i][yp_i] += 1
    return m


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
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.as_posix(), dpi=220)
    plt.close(fig)


def _policy_actions_from_logits(logits):
    """Policy layer: map logits -> action labels in {0,1,2}."""
    return logits.argmax(dim=-1)


def _action_to_position(action: int) -> int:
    """Map action label to trading position."""
    if int(action) == 2:
        return 1
    if int(action) == 0:
        return -1
    return 0


def _compute_equity_curve(dates: Sequence[str], closes: Sequence[float], actions: Sequence[int], cost_rate: float):
    """Backtest equity curve using close-to-close returns and transaction costs on position changes."""
    if len(dates) != len(closes) or len(dates) != len(actions):
        raise RuntimeError("Backtest inputs must have same length")
    if len(dates) < 2:
        return {"dates": list(dates), "equity": [1.0], "positions": [0]}

    equity = [1.0]
    positions = []
    prev_pos = 0

    for i in range(len(dates) - 1):
        pos = _action_to_position(int(actions[i]))
        positions.append(pos)
        ret = (float(closes[i + 1]) / float(closes[i])) - 1.0
        turnover = abs(pos - prev_pos)
        cost = float(cost_rate) * float(turnover)
        pnl = float(pos) * float(ret) - cost
        equity.append(float(equity[-1] * (1.0 + pnl)))
        prev_pos = pos

    positions.append(prev_pos)
    return {"dates": list(dates), "equity": equity, "positions": positions}


def _save_equity_plot(path: Path, dates: Sequence[str], equity: Sequence[float], bench: Sequence[float], title: str) -> None:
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
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.as_posix(), dpi=220)
    plt.close(fig)


def _read_close_series_for_dates(db_path: str, dates: Sequence[str], logger: logging.Logger):
    """Fetch close prices for the given dates from SQLite clean_prices."""
    pd = _require_pandas(logger)
    conn = _sqlite_connect(Path(db_path))
    try:
        q = "SELECT date, close FROM clean_prices WHERE date IN ({})".format(",".join(["?"] * len(dates)))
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


def _ma_crossover_actions(db_path: str, dates: Sequence[str], short_w: int, long_w: int, logger: logging.Logger):
    """Moving-average crossover baseline producing actions in {0,1,2}."""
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

    df["action"] = [int(_sig(ms, ml)) for ms, ml in zip(df["ma_s"], df["ma_l"]) ]

    mp = {str(r["date"]): int(r["action"]) for _, r in df.iterrows()}
    return [int(mp.get(str(d), 1)) for d in dates]


def _train_one_seed_torch(
    X_train,
    y_train,
    X_val,
    y_val,
    seed: int,
    time_budget_s: float,
    device_str: str,
    logger: logging.Logger,
):
    """Train LSTM policy network for one seed with a hard wall-clock cutoff."""
    torch = _require_torch(logger)
    np = _require_numpy(logger)

    set_global_seeds(seed, logger)

    device = torch.device(device_str)

    Xtr_s, Xva_s, mu, sd = _standardize_sequences_train_apply(X_train, X_val, logger)

    Xtr_t = torch.tensor(Xtr_s, dtype=torch.float32)
    ytr_t = torch.tensor(y_train.astype(int), dtype=torch.long)
    Xva_t = torch.tensor(Xva_s, dtype=torch.float32)
    yva_t = torch.tensor(y_val.astype(int), dtype=torch.long)

    batch_size = 64
    train_ds = _SeqDataset(Xtr_t, ytr_t)
    val_ds = _SeqDataset(Xva_t, yva_t)

    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    class LSTMPolicyNet(torch.nn.Module):
        """Linear(128) -> LSTM(128) -> LSTM(128) -> Linear(128) + policy head."""

        def __init__(self, n_features: int):
            super().__init__()
            self.inp = torch.nn.Linear(n_features, 128)
            self.act = torch.nn.ReLU()
            self.lstm = torch.nn.LSTM(input_size=128, hidden_size=128, num_layers=2, batch_first=True)
            self.fc = torch.nn.Linear(128, 128)
            self.out = torch.nn.Linear(128, 3)

        def forward(self, x):
            z = self.act(self.inp(x))
            z, _ = self.lstm(z)
            z_last = z[:, -1, :]
            z2 = self.act(self.fc(z_last))
            logits = self.out(z2)
            return logits

    model = LSTMPolicyNet(n_features=int(X_train.shape[-1])).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    crit = torch.nn.CrossEntropyLoss()

    t_start = time.time()
    history = []
    best_val_f1 = -1.0
    best_state = None

    max_epochs = 50
    for epoch in range(1, max_epochs + 1):
        if (time.time() - t_start) > time_budget_s:
            logger.warning("Time budget hit during training; stopping at epoch %d", epoch)
            break

        model.train()
        total_loss = 0.0
        n_seen = 0
        for xb, yb in train_loader:
            if (time.time() - t_start) > time_budget_s:
                break
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad()
            logits = model(xb)
            loss = crit(logits, yb)
            loss.backward()
            opt.step()
            bs = int(yb.shape[0])
            total_loss += float(loss.item()) * bs
            n_seen += bs

        train_loss = float(total_loss / max(1, n_seen))

        model.eval()
        y_pred = []
        y_true = []
        val_loss_total = 0.0
        val_n = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                logits = model(xb)
                loss = crit(logits, yb)
                bs = int(yb.shape[0])
                val_loss_total += float(loss.item()) * bs
                val_n += bs
                acts = _policy_actions_from_logits(logits).detach().cpu().numpy().tolist()
                y_pred.extend([int(a) for a in acts])
                y_true.extend([int(v) for v in yb.detach().cpu().numpy().tolist()])

        val_loss = float(val_loss_total / max(1, val_n))
        val_f1 = _macro_f1(y_true, y_pred)
        val_acc = _accuracy(y_true, y_pred)

        history.append(
            {
                "epoch": int(epoch),
                "train_loss": float(train_loss),
                "val_loss": float(val_loss),
                "val_macro_f1": float(val_f1),
                "val_acc": float(val_acc),
                "elapsed_s": float(time.time() - t_start),
            }
        )

        if val_f1 > best_val_f1:
            best_val_f1 = float(val_f1)
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    if best_state is None:
        best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    return {
        "best_val_macro_f1": float(best_val_f1),
        "history": history,
        "state_dict": best_state,
        "mu": np.asarray(mu, dtype=float),
        "sd": np.asarray(sd, dtype=float),
    }


def _predict_torch(
    state_dict,
    mu,
    sd,
    X,
    device_str: str,
    logger: logging.Logger,
):
    """Predict actions using a saved state dict and train normalization."""
    torch = _require_torch(logger)

    device = torch.device(device_str)

    class LSTMPolicyNet(torch.nn.Module):
        def __init__(self, n_features: int):
            super().__init__()
            self.inp = torch.nn.Linear(n_features, 128)
            self.act = torch.nn.ReLU()
            self.lstm = torch.nn.LSTM(input_size=128, hidden_size=128, num_layers=2, batch_first=True)
            self.fc = torch.nn.Linear(128, 128)
            self.out = torch.nn.Linear(128, 3)

        def forward(self, x):
            z = self.act(self.inp(x))
            z, _ = self.lstm(z)
            z_last = z[:, -1, :]
            z2 = self.act(self.fc(z_last))
            return self.out(z2)

    model = LSTMPolicyNet(n_features=int(X.shape[-1])).to(device)
    model.load_state_dict(state_dict)
    model.eval()

    Xs = (X - mu) / sd
    X_t = torch.tensor(Xs, dtype=torch.float32).to(device)

    with torch.no_grad():
        logits = model(X_t)
        acts = _policy_actions_from_logits(logits).detach().cpu().numpy().tolist()
    return [int(a) for a in acts]


def run_training_t8(
    paths: Dict[str, Path],
    logger: logging.Logger,
    db_path: str,
    series_ids: Sequence[str],
    lookback: int,
    grid_horizons: Sequence[int],
    grid_thetas: Sequence[float],
    time_budget_minutes: int,
    seeds: Sequence[int],
) -> Dict[str, Any]:
    """T8: Model selection on validation + training (time-budgeted)."""
    torch = _require_torch(logger)
    np = _require_numpy(logger)
    pd = _require_pandas(logger)

    device_str = "cuda" if torch.cuda.is_available() else "cpu"

    models_dir = paths["models"]
    models_dir.mkdir(parents=True, exist_ok=True)

    selected_cfg_path = models_dir / "t8_selected_config.json"
    checkpoint_path = models_dir / "t8_model_best.pt"
    train_log_csv = paths["metrics"] / "t8_training_history.csv"

    if selected_cfg_path.exists() and checkpoint_path.exists() and train_log_csv.exists():
        logger.info("T8 training artifacts already exist; skipping retraining")
        return {
            "selected_config": selected_cfg_path.as_posix(),
            "checkpoint": checkpoint_path.as_posix(),
            "training_history_csv": train_log_csv.as_posix(),
            "device": device_str,
            "skipped": True,
        }

    t_stage_start = time.time()
    total_budget_s = float(time_budget_minutes) * 60.0

    candidates = []
    for H in grid_horizons:
        for th in grid_thetas:
            candidates.append((int(H), float(th)))
    candidates = candidates[: max(1, min(6, len(candidates)))]

    best = {"H": None, "theta": None, "val_macro_f1": -1.0, "npz_path": None, "summary_path": None}
    grid_rows = []

    grid_seed = int(seeds[0]) if seeds else 42

    for (H, th) in candidates:
        if (time.time() - t_stage_start) > (0.6 * total_budget_s):
            logger.warning("Stopping grid search early due to time budget")
            break

        ds = build_dataset_t5(
            paths=paths,
            logger=logger,
            db_path=db_path,
            series_ids=series_ids,
            lookback=lookback,
            horizon=int(H),
            theta=float(th),
        )
        loaded = _load_seq_npz(ds["npz_path"], logger)

        remaining = total_budget_s - (time.time() - t_stage_start)
        per_cfg_budget = max(60.0, min(240.0, remaining * 0.2))

        tr = _train_one_seed_torch(
            X_train=loaded["X_train"],
            y_train=loaded["y_train"],
            X_val=loaded["X_val"],
            y_val=loaded["y_val"],
            seed=int(grid_seed),
            time_budget_s=float(per_cfg_budget),
            device_str=device_str,
            logger=logger,
        )

        val_f1 = float(tr["best_val_macro_f1"])
        grid_rows.append({"H": int(H), "theta": float(th), "val_macro_f1": float(val_f1), "npz_path": ds["npz_path"]})

        if val_f1 > float(best["val_macro_f1"]):
            best = {"H": int(H), "theta": float(th), "val_macro_f1": float(val_f1), "npz_path": ds["npz_path"], "summary_path": ds["summary_path"]}

    if best["H"] is None:
        best = {"H": 5, "theta": 0.005, "val_macro_f1": -1.0, "npz_path": None, "summary_path": None}

    if best["npz_path"] is None:
        ds_best = build_dataset_t5(
            paths=paths,
            logger=logger,
            db_path=db_path,
            series_ids=series_ids,
            lookback=lookback,
            horizon=int(best["H"]),
            theta=float(best["theta"]),
        )
        best["npz_path"] = ds_best["npz_path"]
        best["summary_path"] = ds_best["summary_path"]

    loaded = _load_seq_npz(str(best["npz_path"]), logger)

    X_train = loaded["X_train"]
    y_train = loaded["y_train"]
    X_val = loaded["X_val"]
    y_val = loaded["y_val"]

    seed_rows = []
    all_hist = []
    best_overall = {"seed": None, "val_macro_f1": -1.0, "state_dict": None, "mu": None, "sd": None, "history": None}

    remaining_total = total_budget_s - (time.time() - t_stage_start)
    per_seed_budget = max(120.0, min(420.0, remaining_total / max(1, len(seeds))))

    for s in seeds:
        if (time.time() - t_stage_start) > total_budget_s:
            logger.warning("Total T8 training budget exhausted before finishing all seeds")
            break

        tr = _train_one_seed_torch(
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            seed=int(s),
            time_budget_s=float(per_seed_budget),
            device_str=device_str,
            logger=logger,
        )
        seed_rows.append({"seed": int(s), "best_val_macro_f1": float(tr["best_val_macro_f1"])})

        for h in tr["history"]:
            h2 = dict(h)
            h2["seed"] = int(s)
            h2["H"] = int(best["H"])
            h2["theta"] = float(best["theta"])
            all_hist.append(h2)

        if float(tr["best_val_macro_f1"]) > float(best_overall["val_macro_f1"]):
            best_overall = {
                "seed": int(s),
                "val_macro_f1": float(tr["best_val_macro_f1"]),
                "state_dict": tr["state_dict"],
                "mu": tr["mu"],
                "sd": tr["sd"],
                "history": tr["history"],
            }

    pd.DataFrame(all_hist).to_csv(train_log_csv, index=False)

    save_obj = {
        "state_dict": best_overall["state_dict"],
        "mu": np.asarray(best_overall["mu"], dtype=float),
        "sd": np.asarray(best_overall["sd"], dtype=float),
        "config": {
            "lookback": int(lookback),
            "H": int(best["H"]),
            "theta": float(best["theta"]),
            "series_ids": list(series_ids),
            "device": device_str,
            "label_mapping": {"0": "Sell", "1": "Hold", "2": "Buy"},
        },
        "selected_by": {
            "grid": grid_rows,
            "best_grid_val_macro_f1": float(best["val_macro_f1"]),
            "seed_results": seed_rows,
            "best_seed": int(best_overall["seed"]) if best_overall["seed"] is not None else None,
        },
        "generated_at_utc": utc_now_iso(),
    }

    torch.save(save_obj, checkpoint_path.as_posix())

    selected_cfg = {
        "generated_at_utc": utc_now_iso(),
        "selected": {
            "lookback": int(lookback),
            "H": int(best["H"]),
            "theta": float(best["theta"]),
            "series_ids": list(series_ids),
        },
        "selection": {
            "grid": grid_rows,
            "best_grid_val_macro_f1": float(best["val_macro_f1"]),
        },
        "stability": {
            "seeds": [int(s) for s in seeds],
            "seed_results": seed_rows,
        },
        "artifacts": {
            "checkpoint": checkpoint_path.as_posix(),
            "training_history_csv": train_log_csv.as_posix(),
            "dataset_npz": str(best["npz_path"]),
            "dataset_summary": str(best["summary_path"]),
        },
    }
    _write_json(selected_cfg_path, selected_cfg)

    logger.info("T8 selected (H,theta)=(%d, %.6f)", int(best["H"]), float(best["theta"]))
    logger.info("T8 wrote checkpoint: %s", checkpoint_path.as_posix())
    logger.info("T8 wrote config: %s", selected_cfg_path.as_posix())

    return {
        "selected_config": selected_cfg_path.as_posix(),
        "checkpoint": checkpoint_path.as_posix(),
        "training_history_csv": train_log_csv.as_posix(),
        "device": device_str,
        "skipped": False,
    }


def run_evaluation_t8(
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
        return {"test_results_json": out_json.as_posix(), "test_results_csv": out_csv.as_posix(), "skipped": True}

    if not Path(checkpoint_path).exists():
        raise RuntimeError(f"Checkpoint not found: {checkpoint_path}")

    # PyTorch 2.6 changed torch.load default weights_only=True, which blocks loading
    # non-tensor objects (e.g., numpy arrays) in our checkpoint. This checkpoint is
    # created locally by this pipeline, so it is trusted.
    try:
        obj = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except TypeError:
        # Older torch versions may not support weights_only.
        obj = torch.load(checkpoint_path, map_location="cpu")
    cfg = obj.get("config", {})
    mu = obj.get("mu")
    sd = obj.get("sd")
    state = obj.get("state_dict")

    if state is None or mu is None or sd is None:
        raise RuntimeError("Checkpoint missing required fields (state_dict/mu/sd)")

    series_ids = cfg.get("series_ids", [])
    lookback = int(cfg.get("lookback", 60))
    H = int(cfg.get("H", 5))
    theta = float(cfg.get("theta", 0.005))

    ds = build_dataset_t5(
        paths=paths,
        logger=logger,
        db_path=db_path,
        series_ids=series_ids,
        lookback=lookback,
        horizon=H,
        theta=theta,
    )
    loaded = _load_seq_npz(ds["npz_path"], logger)

    X_test = loaded["X_test"]
    y_test = loaded["y_test"]
    d_test = [str(x) for x in loaded["d_test"].tolist()]

    device_str = str(cfg.get("device", "cpu"))

    y_pred = _predict_torch(state, mu, sd, X_test, device_str=device_str, logger=logger)

    y_true_list = [int(x) for x in y_test.tolist()]
    model_acc = _accuracy(y_true_list, y_pred)
    model_f1 = _macro_f1(y_true_list, y_pred)
    cm = _confusion_3(y_true_list, y_pred)

    cm_path = figs_dir / "t8_confusion_matrix_test.png"
    _save_confusion_plot(cm_path, cm, title="T8 Confusion Matrix (Test 2025)")

    hold_pred = [1 for _ in y_pred]
    hold_acc = _accuracy(y_true_list, hold_pred)
    hold_f1 = _macro_f1(y_true_list, hold_pred)

    ma_actions = _ma_crossover_actions(db_path=db_path, dates=d_test, short_w=10, long_w=50, logger=logger)
    ma_acc = _accuracy(y_true_list, ma_actions)
    ma_f1 = _macro_f1(y_true_list, ma_actions)

    closes = _read_close_series_for_dates(db_path=db_path, dates=d_test, logger=logger)

    bench_actions = [2 for _ in d_test]

    cost_rate = 0.0005
    eq_model = _compute_equity_curve(d_test, closes, y_pred, cost_rate=cost_rate)
    eq_bench = _compute_equity_curve(d_test, closes, bench_actions, cost_rate=0.0)

    eq_path = figs_dir / "t8_equity_curve_test.png"
    _save_equity_plot(eq_path, eq_model["dates"], eq_model["equity"], eq_bench["equity"], title="T8 Backtest (Test 2025)")

    rows = [
        {"model": "LSTMPolicyNet", "split": "test", "accuracy": float(model_acc), "macro_f1": float(model_f1)},
        {"model": "AlwaysHold", "split": "test", "accuracy": float(hold_acc), "macro_f1": float(hold_f1)},
        {"model": "MACrossover(10,50)", "split": "test", "accuracy": float(ma_acc), "macro_f1": float(ma_f1)},
    ]
    pd.DataFrame(rows).to_csv(out_csv, index=False)

    out = {
        "generated_at_utc": utc_now_iso(),
        "config": {"lookback": lookback, "H": H, "theta": float(theta), "series_ids": list(series_ids)},
        "metrics": {
            "lstm_policy": {"accuracy": float(model_acc), "macro_f1": float(model_f1), "confusion": cm},
            "always_hold": {"accuracy": float(hold_acc), "macro_f1": float(hold_f1)},
            "ma_crossover": {"short": 10, "long": 50, "accuracy": float(ma_acc), "macro_f1": float(ma_f1)},
        },
        "backtest": {
            "transaction_cost_rate": float(cost_rate),
            "equity_final_policy": float(eq_model["equity"][-1]) if eq_model["equity"] else None,
            "equity_final_buy_hold": float(eq_bench["equity"][-1]) if eq_bench["equity"] else None,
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
            "Test evaluation is written once; subsequent pipeline runs will not overwrite it unless you delete the results files.",
            "Backtest uses close-to-close returns and applies transaction costs on position changes.",
        ],
    }

    _write_json(out_json, out)
    logger.info("T8 wrote test results: %s", out_json.as_posix())
    logger.info("T8 wrote results table: %s", out_csv.as_posix())

    return {"test_results_json": out_json.as_posix(), "test_results_csv": out_csv.as_posix(), "skipped": False}


def run_feature_analysis_t7(
    paths: Dict[str, Path],
    logger: logging.Logger,
    db_path: str,
    series_ids: Sequence[str],
    lookback: int,
    horizon: int,
    theta: float,
) -> Dict[str, Any]:
    """T7: Feature analysis + representation impact.

    What this produces (artifacts):
    - Missingness report + bar plot
    - Basic distribution histograms for key features
    - Correlation redundancy report (+ optional heatmap)
    - Validation-only ablations using a simple nearest-centroid proxy model

    Notes:
    - All model/feature selection signals are computed on TRAIN/VAL only.
    - This stage is designed to be lightweight and dependency-minimal.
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

    # Drop last horizon rows (no label)
    if horizon > 0 and len(labeled) > horizon:
        labeled = labeled.iloc[:-horizon].copy()

    # Split rows by date for feature analysis (train/val only to avoid peeking)
    labeled["split"] = labeled["date_str"].apply(lambda d: "train" if d <= "2023-12-31" else ("val" if d <= "2024-12-31" else "test"))

    # --- Missingness (train+val only) ---
    tv = labeled[labeled["split"].isin(["train", "val"])].copy()
    miss_rates = {c: float(tv[c].isna().mean()) for c in feature_cols}

    miss_items = sorted(miss_rates.items(), key=lambda x: x[1], reverse=True)
    miss_csv = paths["metrics"] / "t7_missingness.csv"
    pd.DataFrame(miss_items, columns=["feature", "missing_rate"]).to_csv(miss_csv, index=False)

    miss_plot = paths["figures"] / "t7_missingness_top30.png"
    _save_barplot(
        path=miss_plot,
        labels=[k for k, _ in miss_items],
        values=[v for _, v in miss_items],
        title="T7 Missingness rate by feature (train+val)",
        xlabel="Missing rate",
        ylabel="Feature",
        top_k=30,
    )

    # --- Distribution sanity (train+val only) ---
    hist_paths: List[str] = []
    key_hists = [
        ("close_ret_1d", "Daily close return"),
        ("ret_std_20", "20d return volatility"),
    ]
    # Add a couple of externals if present
    for sid in ["VIXCLS", "DGS10", "UNRATE", "CPIAUCSL", "ICSA"]:
        col = f"{sid}_level"
        if col in tv.columns:
            key_hists.append((col, f"{sid} level"))

    for col, title in key_hists:
        if col in tv.columns:
            p = paths["figures"] / f"t7_hist_{col}.png"
            _save_hist(p, tv[col], title=f"T7 Distribution: {title} (train+val)", xlabel=col)
            hist_paths.append(p.as_posix())

    # --- Outlier counts (robust z using MAD) ---
    out_rows = []
    for c in feature_cols:
        s = tv[c]
        s_non = s.dropna()
        if s_non.empty:
            continue
        med = float(s_non.median())
        mad = float((s_non - med).abs().median())
        if mad == 0:
            continue
        rz = 0.6745 * (s_non - med) / mad
        out_count = int((rz.abs() > 6.0).sum())
        out_rows.append((c, out_count, float(out_count) / float(len(s_non))))

    out_csv = paths["metrics"] / "t7_outliers_robust.csv"
    pd.DataFrame(out_rows, columns=["feature", "n_outliers_rz_gt6", "rate"]).sort_values(
        by=["n_outliers_rz_gt6", "rate"], ascending=False
    ).to_csv(out_csv, index=False)

    # --- Correlation / redundancy (train+val only) ---
    tv_num = tv[feature_cols].copy()
    corr = tv_num.corr(method="pearson", min_periods=200)

    # Top highly correlated pairs
    pairs = []
    cols = list(corr.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            v = corr.iloc[i, j]
            if pd.notna(v) and abs(float(v)) >= 0.95:
                pairs.append((cols[i], cols[j], float(v)))
    pairs = sorted(pairs, key=lambda x: abs(x[2]), reverse=True)

    corr_pairs_csv = paths["metrics"] / "t7_corr_pairs_abs_ge_0p95.csv"
    pd.DataFrame(pairs, columns=["feature_a", "feature_b", "corr"]).to_csv(corr_pairs_csv, index=False)

    # Heatmap for a manageable subset: all price features + external levels (not chg)
    subset = [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "log_close",
        "log_volume",
        "close_ret_1d",
        "ret_mean_5",
        "ret_std_5",
        "ret_mean_20",
        "ret_std_20",
    ]
    for sid in series_ids:
        lev = f"{sid}_level"
        if lev in corr.columns:
            subset.append(lev)

    subset = [c for c in subset if c in corr.columns]
    if len(subset) >= 2:
        corr_subset = corr.loc[subset, subset]
        corr_heat = paths["figures"] / "t7_corr_heatmap_subset.png"
        _save_corr_heatmap(corr_heat, corr_subset, title="T7 Correlation heatmap (subset, train+val)")
    else:
        corr_heat = None

    # --- Validation ablations (proxy model) ---
    # Use last timestep features from sequence windows to match the eventual LSTM decision point.
    # Build sequences from labeled frame to ensure the same cleaning rules apply.
    X_all, y_all, d_all = _build_sequence_arrays(df=labeled, feature_cols=feature_cols, lookback=lookback, logger=logger)
    splits = _split_by_date(d_all)
    splits_arr = np.asarray(splits)

    def _select_last_step(X):
        return X[:, -1, :]

    X_last = _select_last_step(X_all)

    train_mask = splits_arr == "train"
    val_mask = splits_arr == "val"

    X_tr = X_last[train_mask]
    y_tr = y_all[train_mask]
    X_va = X_last[val_mask]
    y_va = y_all[val_mask]

    # Feature index lookup
    fname_to_idx = {n: i for i, n in enumerate(feature_cols)}

    def _cols_for_series(sids: Sequence[str]) -> List[str]:
        cols2 = []
        for sid in sids:
            cols2.extend([f"{sid}_level", f"{sid}_chg_1d"])
        return cols2

    price_cols = [c for c in feature_cols if not any(c.startswith(f"{sid}_") for sid in series_ids)]
    market_sids = [sid for sid in ["VIXCLS", "NASDAQCOM"] if sid in series_ids]
    macro_sids = [sid for sid in series_ids if sid not in market_sids]

    ablations = {
        "prices_only": price_cols,
        "prices_plus_market": price_cols + _cols_for_series(market_sids),
        "prices_plus_macro": price_cols + _cols_for_series(macro_sids),
        "all_features": list(feature_cols),
    }

    ablation_rows = []
    for name, cols_sel in ablations.items():
        idxs = [fname_to_idx[c] for c in cols_sel if c in fname_to_idx]
        if not idxs:
            continue
        Xtr = X_tr[:, idxs]
        Xva = X_va[:, idxs]

        Xtr_s, Xva_s = _standardize_train_apply(Xtr, Xva)
        centroids, classes = _nearest_centroid_fit(Xtr_s, y_tr)
        y_pred = _nearest_centroid_predict(Xva_s, centroids, classes)

        mf1 = _macro_f1(list(y_va), y_pred)
        ablation_rows.append((name, int(len(idxs)), float(mf1)))

    ablation_rows = sorted(ablation_rows, key=lambda x: x[2], reverse=True)
    ablation_csv = paths["metrics"] / "t7_ablations_val_macro_f1.csv"
    pd.DataFrame(ablation_rows, columns=["setting", "n_features", "val_macro_f1"]).to_csv(ablation_csv, index=False)

    # Also create a bar plot for ablations
    abl_plot = paths["figures"] / "t7_ablations_val_macro_f1.png"
    _save_barplot(
        path=abl_plot,
        labels=[r[0] for r in ablation_rows],
        values=[r[2] for r in ablation_rows],
        title="T7 Validation ablations (proxy model): macro-F1",
        xlabel="Validation macro-F1",
        ylabel="Ablation setting",
        top_k=20,
    )

    # Write a single summary JSON for the report
    summary = {
        "generated_at_utc": utc_now_iso(),
        "parameters": {"lookback_L": int(lookback), "horizon_H": int(horizon), "theta": float(theta)},
        "missingness": {
            "csv": miss_csv.as_posix(),
            "plot": miss_plot.as_posix(),
            "worst_5": miss_items[:5],
        },
        "distributions": {"histograms": hist_paths},
        "outliers": {"csv": out_csv.as_posix()},
        "correlation": {
            "pairs_csv": corr_pairs_csv.as_posix(),
            "heatmap": corr_heat.as_posix() if corr_heat is not None else None,
            "n_pairs_abs_ge_0p95": int(len(pairs)),
        },
        "ablations": {
            "csv": ablation_csv.as_posix(),
            "plot": abl_plot.as_posix(),
            "rows": ablation_rows,
            "note": "Proxy nearest-centroid classifier on last-step features (train->val) to estimate feature-set impact.",
        },
        "notes": [
            "All statistics and ablations are computed on train/val only; test is not used for selection.",
            "External series are already aligned to SPY trading days and forward-filled (no backfill).",
        ],
    }

    summary_path = paths["metrics"] / "t7_feature_analysis_summary.json"
    _write_json(summary_path, summary)

    logger.info("T7 wrote: %s", summary_path.as_posix())
    logger.info("T7 figures: %s", paths["figures"].as_posix())
    logger.info("T7 metrics:  %s", paths["metrics"].as_posix())

    return {
        "summary_json": summary_path.as_posix(),
        "missingness_csv": miss_csv.as_posix(),
        "outliers_csv": out_csv.as_posix(),
        "corr_pairs_csv": corr_pairs_csv.as_posix(),
        "ablations_csv": ablation_csv.as_posix(),
    }


def acquire_spy_from_stooq(
    paths: Dict[str, Path],
    logger: logging.Logger,
    start_date: str,
    end_date: str,
    spy_symbol: str,
):
    """Acquire daily SPY OHLCV from Stooq (no API key required).

    Source interface:
    - Endpoint: https://stooq.com/q/d/l/?s=<symbol>&i=d
    - Returns CSV with columns like Date,Open,High,Low,Close,Volume

    This function caches a filtered snapshot to artifacts/data/raw.
    """
    pd = _require_pandas(logger)

    cache_name = f"prices_{spy_symbol}_stooq_{start_date}_{end_date}.csv"
    cache_path = paths["data"] / "raw" / cache_name
    url = f"https://stooq.com/q/d/l/?s={spy_symbol}&i=d"

    if cache_path.exists():
        logger.info("Cache hit: %s", cache_path.as_posix())
        df = pd.read_csv(cache_path)
        return df, {
            "dataset_id": "prices_spy",
            "source": "stooq",
            "url": url,
            "cached": True,
            "path": cache_path.as_posix(),
        }

    raw = _download_bytes(url=url, timeout_s=30, logger=logger)
    sha = _sha256_bytes(raw)
    df = _read_csv_bytes(raw, logger=logger)

    # Normalize columns
    df.columns = [c.strip().lower() for c in df.columns]
    if "date" not in df.columns:
        raise RuntimeError("Stooq CSV missing 'Date' column")

    df["date"] = pd.to_datetime(df["date"], utc=False)
    df = df.sort_values("date")

    # Filter to requested window
    start = pd.to_datetime(start_date)
    end = pd.to_datetime(end_date)
    df = df[(df["date"] >= start) & (df["date"] <= end)].copy()

    # Basic sanity
    df = df.drop_duplicates(subset=["date"], keep="last")
    if df.empty:
        raise RuntimeError("Downloaded SPY data is empty after date filtering")

    # Save filtered snapshot (raw-for-our-run)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_path, index=False)
    logger.info("Wrote SPY snapshot: %s", cache_path.as_posix())

    meta = {
        "dataset_id": "prices_spy",
        "source": "stooq",
        "url": url,
        "retrieved_at_utc": utc_now_iso(),
        "sha256": sha,
        "cached": False,
        "path": cache_path.as_posix(),
        "start_date": start_date,
        "end_date": end_date,
        "frequency": "daily",
        "notes": "Daily OHLCV. Alignment anchor for macro series happens later.",
    }
    return df, meta


def acquire_fred_series(
    paths: Dict[str, Path],
    logger: logging.Logger,
    series_id: str,
    start_date: str,
    end_date: str,
):
    """Acquire a FRED series as a (date,value) DataFrame (no API key required).

    Source interface:
    - Endpoint: https://fred.stlouisfed.org/graph/fredgraph.csv?id=<series_id>
    - Returns CSV with DATE and <series_id> columns

    This function caches a filtered snapshot to artifacts/data/raw.
    """
    pd = _require_pandas(logger)

    cache_name = f"fred_{series_id}_{start_date}_{end_date}.csv"
    cache_path = paths["data"] / "raw" / cache_name
    url = (
        "https://fred.stlouisfed.org/graph/fredgraph.csv"
        f"?id={series_id}&cosd={start_date}&coed={end_date}"
    )

    if cache_path.exists():
        logger.info("Cache hit: %s", cache_path.as_posix())
        df = pd.read_csv(cache_path)
        return df, {
            "dataset_id": f"fred_{series_id}",
            "source": "fred",
            "url": url,
            "cached": True,
            "path": cache_path.as_posix(),
        }

    raw = _download_bytes(url=url, timeout_s=30, logger=logger)
    sha = _sha256_bytes(raw)
    df = _read_csv_bytes(raw, logger=logger)

    # FRED can label the date column as DATE or observation_date depending on endpoint/version.
    cols_map = {str(c).strip().upper(): str(c) for c in df.columns}
    date_col = cols_map.get("DATE") or cols_map.get("OBSERVATION_DATE")
    if date_col is None:
        preview = raw[:200].decode("utf-8", errors="replace")
        raise RuntimeError(
            f"FRED CSV missing a date column for {series_id}. Columns={list(df.columns)}; "
            f"response_preview={preview!r}"
        )

    series_key = str(series_id).strip().upper()
    value_col = cols_map.get(series_key)

    # Heuristic fallback: if series column name differs, take the single non-DATE column.
    if value_col is None:
        non_date_cols = [c for c in df.columns if str(c) != str(date_col)]
        if len(non_date_cols) == 1:
            value_col = str(non_date_cols[0])
        else:
            preview = raw[:200].decode("utf-8", errors="replace")
            raise RuntimeError(
                f"FRED CSV missing expected series column for {series_id}. Columns={list(df.columns)}; "
                f"response_preview={preview!r}"
            )

    df = df.rename(columns={date_col: "date", value_col: "value"})
    df["date"] = pd.to_datetime(df["date"], utc=False, errors="coerce")
    df = df.dropna(subset=["date"]).copy()

    start = pd.to_datetime(start_date)
    end = pd.to_datetime(end_date)
    df = df[(df["date"] >= start) & (df["date"] <= end)].copy()
    df = df.sort_values("date")
    df = df.drop_duplicates(subset=["date"], keep="last")

    # Coerce missing '.' to NaN and numeric conversion
    df["value"] = pd.to_numeric(df["value"], errors="coerce")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_path, index=False)
    logger.info("Wrote FRED snapshot for %s: %s", series_id, cache_path.as_posix())

    meta = {
        "dataset_id": f"fred_{series_id}",
        "source": "fred",
        "url": url,
        "retrieved_at_utc": utc_now_iso(),
        "sha256": sha,
        "cached": False,
        "path": cache_path.as_posix(),
        "start_date": start_date,
        "end_date": end_date,
        "frequency": "varies (daily/weekly/monthly)",
        "notes": (
            "FRED series frequency varies by series. "
            "Later, we align to SPY trading days and forward-fill macro series."
        ),
    }
    return df, meta


def collect_data(
    paths: Dict[str, Path],
    logger: logging.Logger,
    start_date: str,
    end_date: str,
    spy_symbol: str,
    fred_series_ids: list,
) -> Dict[str, object]:
    """Collect SPY prices and a superset of external macro series.

    Responsibilities (T3):
    - Download data from public sources (no credentials)
    - Cache snapshots so repeated runs are idempotent
    - Record provenance metadata (source, URL, timestamp, hashes)
    - Store a combined external long-format CSV for downstream steps

    Returns a small dict summary used for logging and run metadata.
    """
    pd = _require_pandas(logger)

    # Folder layout under artifacts/data/
    raw_dir = paths["data"] / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Provenance manifest (append/update by dataset_id)
    provenance_path = paths["data"] / "provenance.json"
    provenance: Dict[str, Dict] = _load_json_if_exists(provenance_path)

    # --- Prices (SPY) ---
    spy_df, spy_meta = acquire_spy_from_stooq(
        paths=paths,
        logger=logger,
        start_date=start_date,
        end_date=end_date,
        spy_symbol=spy_symbol,
    )
    provenance[spy_meta["dataset_id"]] = spy_meta

    # --- External (FRED superset) ---
    external_frames = []
    for sid in fred_series_ids:
        df, meta = acquire_fred_series(
            paths=paths,
            logger=logger,
            series_id=sid,
            start_date=start_date,
            end_date=end_date,
        )
        provenance[meta["dataset_id"]] = meta

        long_df = df.copy()
        long_df["series_id"] = sid
        external_frames.append(long_df[["date", "series_id", "value"]])

    external_long = pd.concat(external_frames, ignore_index=True)
    external_long = external_long.sort_values(["series_id", "date"]).reset_index(drop=True)

    external_long_path = raw_dir / f"external_fred_long_{start_date}_{end_date}.csv"
    external_long.to_csv(external_long_path, index=False)
    logger.info("Wrote external long snapshot: %s", external_long_path.as_posix())

    provenance["external_long"] = {
        "dataset_id": "external_long",
        "source": "fred",
        "components": fred_series_ids,
        "path": external_long_path.as_posix(),
        "retrieved_at_utc": utc_now_iso(),
        "notes": (
            "Long format: (date, series_id, value). "
            "Alignment to SPY trading days and forward-fill happens later."
        ),
    }

    _write_json(provenance_path, provenance)
    logger.info("Wrote provenance manifest: %s", provenance_path.as_posix())

    return {
        "spy_rows": int(len(spy_df)),
        "external_rows": int(len(external_long)),
        "provenance_path": provenance_path.as_posix(),
        "spy_raw_csv": str(provenance.get("prices_spy", {}).get("path", "")),
        "external_long_raw_csv": external_long_path.as_posix(),
    }


def stub_pipeline(seed: int, paths: Dict[str, Path], logger: logging.Logger) -> None:
    """Run the end-to-end pipeline.

    Note: Later steps are still stubs, but data acquisition (T3) is implemented.
    Step 5 runs T7 feature analysis and writes figures/metrics.
    """
    # 1) Collect data (T3: discovery + acquisition)
    t0 = log_stage(logger, "collect_data")
    acquisition = collect_data(
        paths=paths,
        logger=logger,
        start_date="2020-01-01",
        end_date="2025-12-31",
        spy_symbol="spy.us",
        fred_series_ids=[
            "VIXCLS",
            "NASDAQCOM",
            "DGS10",
            "DFF",
            "CPIAUCSL",
            "UNRATE",
            "ICSA",
        ],
    )
    logger.info(
        "Acquired datasets: SPY rows=%d; external rows=%d; wrote manifest=%s",
        acquisition["spy_rows"],
        acquisition["external_rows"],
        acquisition["provenance_path"],
    )
    end_stage(logger, "collect_data", t0)

    # 2) Validate data
    t0 = log_stage(logger, "validate_data")
    result = validate_and_store_sqlite(
        paths=paths,
        logger=logger,
        spy_raw_csv=str(acquisition["spy_raw_csv"]),
        external_raw_csv=str(acquisition["external_long_raw_csv"]),
        series_ids=[
            "VIXCLS",
            "NASDAQCOM",
            "DGS10",
            "DFF",
            "CPIAUCSL",
            "UNRATE",
            "ICSA",
        ],
        provenance_path=str(acquisition["provenance_path"]),
    )
    logger.info(
        "SQLite ready: db=%s; validation_report=%s; clean_prices_rows=%d; clean_external_rows=%d",
        result["db_path"],
        result["validation_report"],
        result["prices_clean_rows"],
        result["external_aligned_rows"],
    )
    end_stage(logger, "validate_data", t0)

    # 3) Store data
    t0 = log_stage(logger, "store_data")
    logger.info("Storage already completed as part of T4 (validate_and_store_sqlite)")
    end_stage(logger, "store_data", t0)

    # 4) Dataset construction + sampling (T5)
    t0 = log_stage(logger, "build_dataset_t5")
    dataset_result = build_dataset_t5(
        paths=paths,
        logger=logger,
        db_path=str(result["db_path"]),
        series_ids=[
            "VIXCLS",
            "NASDAQCOM",
            "DGS10",
            "DFF",
            "CPIAUCSL",
            "UNRATE",
            "ICSA",
        ],
        lookback=60,
        horizon=5,
        theta=0.005,
    )
    logger.info(
        "Dataset ready: npz=%s; summary=%s; N=%d (train=%d val=%d test=%d) L=%d F=%d",
        dataset_result["npz_path"],
        dataset_result["summary_path"],
        dataset_result["N_total"],
        dataset_result["N_train"],
        dataset_result["N_val"],
        dataset_result["N_test"],
        dataset_result["L"],
        dataset_result["F"],
    )
    end_stage(logger, "build_dataset_t5", t0)

    # 5) Analyse + save plots (runs T7 feature analysis and writes figures/metrics)
    t0 = log_stage(logger, "analyse_data_and_save_plots")
    t7_result = run_feature_analysis_t7(
        paths=paths,
        logger=logger,
        db_path=str(result["db_path"]),
        series_ids=[
            "VIXCLS",
            "NASDAQCOM",
            "DGS10",
            "DFF",
            "CPIAUCSL",
            "UNRATE",
            "ICSA",
        ],
        lookback=60,
        horizon=5,
        theta=0.005,
    )
    logger.info("T7 feature analysis summary: %s", t7_result["summary_json"])
    end_stage(logger, "analyse_data_and_save_plots", t0)

    # 6) Train model (T8)
    t0 = log_stage(logger, "train_model")
    t8_train = run_training_t8(
        paths=paths,
        logger=logger,
        db_path=str(result["db_path"]),
        series_ids=[
            "VIXCLS",
            "NASDAQCOM",
            "DGS10",
            "DFF",
            "CPIAUCSL",
            "UNRATE",
            "ICSA",
        ],
        lookback=60,
        grid_horizons=[1, 5, 10],
        grid_thetas=[0.0025, 0.005],
        time_budget_minutes=15,
        seeds=[42, 43, 44],
    )
    logger.info(
        "T8 training done: config=%s checkpoint=%s history=%s device=%s skipped=%s",
        t8_train["selected_config"],
        t8_train["checkpoint"],
        t8_train["training_history_csv"],
        t8_train.get("device"),
        t8_train.get("skipped"),
    )
    end_stage(logger, "train_model", t0)

    # 7) Evaluate model (T8) — test once, baselines + backtest
    t0 = log_stage(logger, "evaluate_model")
    t8_eval = run_evaluation_t8(
        paths=paths,
        logger=logger,
        db_path=str(result["db_path"]),
        checkpoint_path=str(t8_train["checkpoint"]),
    )
    logger.info(
        "T8 evaluation done: results_json=%s results_csv=%s skipped=%s",
        t8_eval["test_results_json"],
        t8_eval["test_results_csv"],
        t8_eval.get("skipped"),
    )
    end_stage(logger, "evaluate_model", t0)

    # Write "proof of run" metadata artifact
    meta = {
        "status": "ok",
        "timestamp_utc": utc_now_iso(),
        "seed": seed,
        "data_paths": {
            "provenance": (paths["data"] / "provenance.json").as_posix(),
            "raw_dir": (paths["data"] / "raw").as_posix(),
        },
        "dataset": {
            "npz_path": dataset_result["npz_path"],
            "summary_path": dataset_result["summary_path"],
        },
        "python": sys.version,
        "platform": platform.platform(),
    }
    (paths["root"] / "run_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    logger.info("Wrote %s", (paths["root"] / "run_metadata.json").as_posix())


def main() -> int:
    """Entrypoint of program."""
    seed = 42
    log_level = "INFO"
    artifacts_dir_name = "artifacts"

    # Ensure artifacts live relative to repo root
    repo_root = Path(__file__).resolve().parent
    artifacts_dir = (repo_root / artifacts_dir_name).resolve()

    paths = ensure_artifacts_layout(artifacts_dir)
    logger = setup_logging(paths["logs"], log_level)

    logger.info("Repo root: %s", repo_root.as_posix())
    logger.info("Artifacts: %s", artifacts_dir.as_posix())

    set_global_seeds(seed, logger)

    start = time.time()
    logger.info("Pipeline started (UTC): %s", utc_now_iso())

    try:
        stub_pipeline(seed, paths, logger)
    except Exception:
        logger.exception("Pipeline crashed unexpectedly.")
        return 1
    
    logger.info("Pipeline finished in %.2fs", time.time() - start)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
