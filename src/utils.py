"""Utility helpers for the pipeline."""
# pylint: disable=import-outside-toplevel,duplicate-code
import hashlib
import io
import json
import logging
import os
import random
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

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
    logger.propagate = False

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
        import numpy as np
        np.random.seed(seed)
        if logger:
            logger.info("Set numpy.random.seed(%d)", seed)
    except (ImportError, OSError):
        if logger:
            logger.info("NumPy not available; skipping numpy seeding")

    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        try:
            torch.use_deterministic_algorithms(True)
        except (AttributeError, RuntimeError):
            pass
        if logger:
            logger.info("Set torch seeds (CPU/CUDA) with seed=%d", seed)
    except (ImportError, OSError, RuntimeError, AttributeError):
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
        import pandas as pd
        return pd
    except (ImportError, OSError) as exc:
        logger.error(
            "pandas is required for data acquisition. Ensure it is installed in environment.yml."
        )
        raise RuntimeError("Missing dependency: pandas") from exc

def _require_numpy(logger: logging.Logger):
    """Import numpy lazily and raise a helpful error if unavailable."""
    try:
        import numpy as np
        return np
    except (ImportError, OSError) as exc:
        logger.error(
            "numpy is required for dataset construction. Ensure it is installed in environment.yml."
        )
        raise RuntimeError("Missing dependency: numpy") from exc

def _require_matplotlib(logger: logging.Logger):
    """Import matplotlib.pyplot as plt with 'Agg' backend, raise error if unavailable."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except (ImportError, OSError, RuntimeError) as exc:
        logger.error(
            "matplotlib is required for plotting. Ensure it is installed in environment.yml."
        )
        raise RuntimeError("Missing dependency: matplotlib") from exc

def _finalize_plot(fig, path: Path, plt, dpi: int = 220) -> None:
    """Save and close a matplotlib figure."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.as_posix(), dpi=dpi)
    plt.close(fig)

def _require_torch(logger: logging.Logger):
    """Import torch lazily and raise a helpful error if unavailable."""
    try:
        import torch
        return torch
    except (ImportError, OSError, RuntimeError) as exc:
        logger.error(
            "PyTorch is required for training/evaluation (T8). "
            "Ensure it is installed in environment.yml."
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
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return {}

def _date_to_ymd(dt_obj: object) -> str:
    """Convert a datetime-like object to YYYY-MM-DD."""

    if isinstance(dt_obj, str):
        return dt_obj[:10]
    try:
        d = dt_obj.date()
        return d.isoformat()
    except (AttributeError, TypeError, ValueError):
        return str(dt_obj)[:10]
