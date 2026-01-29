"""An AI-Based Decision System for Trading Policies on the S&P 500"""

import time
from pathlib import Path

from src.config import ARTIFACTS_DIR_NAME, DEFAULT_LOG_LEVEL, DEFAULT_SEED
from src.pipeline import run_pipeline
from src.utils import ensure_artifacts_layout, set_global_seeds, setup_logging, utc_now_iso


def main() -> int:
    """Entrypoint of program."""
    seed = DEFAULT_SEED
    log_level = DEFAULT_LOG_LEVEL
    artifacts_dir_name = ARTIFACTS_DIR_NAME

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
        run_pipeline(seed, paths, logger)
    except (RuntimeError, OSError, ValueError) as exc:
        logger.exception("Pipeline crashed unexpectedly: %s", exc)
        return 1

    logger.info("Pipeline finished in %.2fs", time.time() - start)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
