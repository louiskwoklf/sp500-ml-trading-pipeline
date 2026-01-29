"""End-to-end pipeline runner."""
import json
import logging
import platform
import sys
import time
from pathlib import Path
from typing import Dict

from src.analysis.feature_analysis import run_feature_analysis_t7
from src.config import (
    DATA_END_DATE,
    DATA_START_DATE,
    FRED_SERIES_IDS,
    LABEL_HORIZON_DAYS,
    LOOKBACK_DAYS,
    RETURN_THRESHOLD,
    SPY_SYMBOL,
    T8_GRID_HORIZONS,
    T8_GRID_THETAS,
    T8_SEEDS,
    T8_TIME_BUDGET_MINUTES,
)
from src.data.acquisition import collect_data
from src.data.features import build_dataset_t5
from src.data.storage import validate_and_store_sqlite
from src.models.evaluation import run_evaluation_t8
from src.models.training import run_training_t8
from src.utils import end_stage, log_stage, utc_now_iso


def run_pipeline(seed: int, paths: Dict[str, Path], logger: logging.Logger) -> None:
    """Run the end-to-end pipeline from acquisition through evaluation."""
    # 1) Collect data (T3: discovery + acquisition)
    t0 = log_stage(logger, "collect_data")
    acquisition = collect_data(
        paths=paths,
        logger=logger,
        start_date=DATA_START_DATE,
        end_date=DATA_END_DATE,
        spy_symbol=SPY_SYMBOL,
        fred_series_ids=list(FRED_SERIES_IDS),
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
        series_ids=list(FRED_SERIES_IDS),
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
        series_ids=list(FRED_SERIES_IDS),
        lookback=LOOKBACK_DAYS,
        horizon=LABEL_HORIZON_DAYS,
        theta=RETURN_THRESHOLD,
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
        series_ids=list(FRED_SERIES_IDS),
        lookback=LOOKBACK_DAYS,
        horizon=LABEL_HORIZON_DAYS,
        theta=RETURN_THRESHOLD,
    )
    logger.info("T7 feature analysis summary: %s", t7_result["summary_json"])
    end_stage(logger, "analyse_data_and_save_plots", t0)

    # 6) Train model (T8)
    t0 = log_stage(logger, "train_model")
    t8_train = run_training_t8(
        paths=paths,
        logger=logger,
        db_path=str(result["db_path"]),
        series_ids=list(FRED_SERIES_IDS),
        lookback=LOOKBACK_DAYS,
        grid_horizons=T8_GRID_HORIZONS,
        grid_thetas=T8_GRID_THETAS,
        time_budget_minutes=T8_TIME_BUDGET_MINUTES,
        seeds=T8_SEEDS,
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
