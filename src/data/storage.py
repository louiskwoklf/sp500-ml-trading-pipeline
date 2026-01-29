"""SQLite storage and validation helpers."""
import logging
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.utils import _date_to_ymd, _require_pandas, _write_json, utc_now_iso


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
