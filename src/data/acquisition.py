"""Data acquisition from Stooq and FRED."""
import logging
from pathlib import Path
from typing import Dict, List

from src.utils import (
    _download_bytes,
    _load_json_if_exists,
    _read_csv_bytes,
    _require_pandas,
    _sha256_bytes,
    _write_json,
    utc_now_iso,
)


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
