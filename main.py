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
import io
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from datetime import datetime, timezone
from typing import Dict, Optional


@dataclass(frozen=True)
class RunConfig:
    """Configuration for a single pipeline run."""
    artifacts_dir: Path
    seed: int
    log_level: str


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
        "spy_path": provenance.get("prices_spy", {}).get("path", ""),
        "external_long_path": external_long_path.as_posix(),
    }


def stub_pipeline(seed: int, paths: Dict[str, Path], logger: logging.Logger) -> None:
    """Run the end-to-end pipeline.

    Note: Later steps are still stubs, but data acquisition (T3) is implemented.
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
    # TODO: schema checks, missing values, duplicates, outliers
    end_stage(logger, "validate_data", t0)

    # 3) Store data
    t0 = log_stage(logger, "store_data")
    # TODO: persist to local DB / parquet
    end_stage(logger, "store_data", t0)

    # 4) Analyse + save plots
    t0 = log_stage(logger, "analyse_data_and_save_plots")
    # TODO: generate figures and save under paths["figures"]
    end_stage(logger, "analyse_data_and_save_plots", t0)

    # 5) Train model
    t0 = log_stage(logger, "train_model")
    # TODO: train DNN (Linear->LSTM->LSTM->Linear + policy head), save checkpoint under paths["models"]
    end_stage(logger, "train_model", t0)

    # 6) Evaluate model
    t0 = log_stage(logger, "evaluate_model")
    # TODO: compute metrics, baselines; save outputs under paths["metrics"]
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
