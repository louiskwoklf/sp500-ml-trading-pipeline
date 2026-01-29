"""Feature analysis and representation impact (T7)."""
# pylint: disable=invalid-name

import logging
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from src.config import (
    RET_WINDOW_LONG,
    T7_FIXED_HORIZON,
    T7_FIXED_THRESHOLD,
    T7_HIST_SERIES_IDS,
    T7_PROBE_MAX_EPOCHS,
    T7_PROBE_PATIENCE,
    T7_PROBE_SEED,
    TIME_SPLIT_TRAIN_END,
    TIME_SPLIT_VAL_END,
)
from src.data.features import (
    BASE_FEATURE_COLUMNS,
    _build_sequence_arrays,
    _load_and_label_frame,
    _split_by_date,
)
from src.metrics import _macro_f1
from src.utils import (
    _finalize_plot,
    _require_matplotlib,
    _require_numpy,
    _require_pandas,
    _require_torch,
    _write_json,
    set_global_seeds,
    utc_now_iso,
)

def _standardize_train_apply(X_train, X_other):
    """Z-score standardize using train mean/std; guard against zero std."""
    np = __import__("numpy")
    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0)
    sd = np.where(sd == 0, 1.0, sd)
    return (X_train - mu) / sd, (X_other - mu) / sd

def _train_linear_probe_torch(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    X_train,
    y_train,
    X_val,
    y_val,
    seed: int,
    max_epochs: int,
    patience: int,
    logger: logging.Logger,
):
    """Train a deterministic multinomial logistic-regression probe in PyTorch.

    Train on TRAIN only. Select by VAL macro-F1. This replaces the nearest-centroid proxy.
    """
    torch = _require_torch(logger)
    np = _require_numpy(logger)

    set_global_seeds(int(seed), logger)

    device = torch.device("cpu")

    Xtr = torch.tensor(np.asarray(X_train, dtype=float), dtype=torch.float32, device=device)
    ytr = torch.tensor(np.asarray(y_train, dtype=int), dtype=torch.long, device=device)
    Xva = torch.tensor(np.asarray(X_val, dtype=float), dtype=torch.float32, device=device)
    yva = torch.tensor(np.asarray(y_val, dtype=int), dtype=torch.long, device=device)

    n_features = int(Xtr.shape[1])
    model = torch.nn.Linear(n_features, 3, bias=True).to(device)

    counts = np.asarray(
        np.bincount(np.asarray(y_train, dtype=int), minlength=3),
        dtype=float,
    )
    safe = np.maximum(counts, 1.0)
    w = (safe.sum() / (3.0 * safe))
    w = w / max(1e-12, float(w.mean()))
    w_t = torch.tensor(w, dtype=torch.float32, device=device)

    try:
        crit = torch.nn.CrossEntropyLoss(weight=w_t, label_smoothing=0.0)
    except TypeError:
        crit = torch.nn.CrossEntropyLoss(weight=w_t)

    opt = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=1e-4)

    best_f1 = -1.0
    best_state = None
    no_improve = 0

    for _epoch in range(1, int(max_epochs) + 1):
        model.train()
        opt.zero_grad()
        logits = model(Xtr)
        loss = crit(logits, ytr)
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            va_logits = model(Xva)
            va_pred = np.asarray(
                va_logits.argmax(dim=-1).detach().cpu().numpy(),
                dtype=int,
            ).tolist()
        va_true = np.asarray(yva.detach().cpu().numpy(), dtype=int).tolist()
        va_f1 = float(_macro_f1(va_true, va_pred))

        if va_f1 > best_f1 + 1e-12:
            best_f1 = float(va_f1)
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= int(patience):
            break

    if best_state is None:
        best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    return {"best_val_macro_f1": float(best_f1), "state_dict": best_state}

def _predict_linear_probe_torch(state_dict, X, logger: logging.Logger):
    """Predict with a trained linear probe."""
    torch = _require_torch(logger)
    np = _require_numpy(logger)

    device = torch.device("cpu")
    X_t = torch.tensor(np.asarray(X, dtype=float), dtype=torch.float32, device=device)

    model = torch.nn.Linear(int(X_t.shape[1]), 3, bias=True).to(device)
    model.load_state_dict(state_dict)
    model.eval()

    with torch.no_grad():
        logits = model(X_t)
        pred = logits.argmax(dim=-1).detach().cpu().numpy().astype(int).tolist()
    return [int(x) for x in pred]

def _save_barplot(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    path: Path,
    labels: Sequence[str],
    values: Sequence[float],
    title: str,
    xlabel: str,
    ylabel: str,
    top_k: int = 30,
) -> None:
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
    _finalize_plot(fig, path, plt, dpi=200)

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
    _finalize_plot(fig, path, plt, dpi=200)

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
    _finalize_plot(fig, path, plt, dpi=220)

def run_feature_analysis_t7(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals,too-many-branches,too-many-statements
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
    - Validation-only ablations using a linear probe (multinomial logistic regression in PyTorch)

    Notes:
    - All statistics and ablations are computed on TRAIN/VAL only.
    - This stage is designed to be lightweight and dependency-minimal.
    """
    pd = _require_pandas(logger)
    np = _require_numpy(logger)

    args_received = {
        "lookback": int(lookback),
        "H": int(horizon),
        "theta": float(theta),
        "series_ids": list(series_ids),
    }

    horizon = int(T7_FIXED_HORIZON)
    theta = float(T7_FIXED_THRESHOLD)

    used_cfg = {
        "lookback": int(lookback),
        "H": int(horizon),
        "theta": float(theta),
        "series_ids": list(series_ids),
    }
    logger.info("T7 using fixed config: %s (args_received=%s)", used_cfg, args_received)

    labeled, feature_cols = _load_and_label_frame(db_path, series_ids, horizon, theta, logger)

    def _split_label(d: str) -> str:
        if d <= TIME_SPLIT_TRAIN_END:
            return "train"
        if d <= TIME_SPLIT_VAL_END:
            return "val"
        return "test"

    labeled["split"] = labeled["date_str"].apply(_split_label)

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

    hist_paths: List[str] = []
    key_hists = [
        ("close_ret_1d", "Daily close return"),
        (f"ret_std_{RET_WINDOW_LONG}", f"{RET_WINDOW_LONG}d return volatility"),
    ]

    for sid in T7_HIST_SERIES_IDS:
        col = f"{sid}_level"
        if col in tv.columns:
            key_hists.append((col, f"{sid} level"))

    for col, title in key_hists:
        if col in tv.columns:
            p = paths["figures"] / f"t7_hist_{col}.png"
            _save_hist(p, tv[col], title=f"T7 Distribution: {title} (train+val)", xlabel=col)
            hist_paths.append(p.as_posix())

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

    tv_num = tv[feature_cols].copy()
    corr = tv_num.corr(method="pearson", min_periods=200)

    pairs = []
    cols = list(corr.columns)
    for i, col_i in enumerate(cols):
        for j in range(i + 1, len(cols)):
            v = corr.iloc[i, j]
            if pd.notna(v) and abs(float(v)) >= 0.95:
                pairs.append((col_i, cols[j], float(v)))
    pairs = sorted(pairs, key=lambda x: abs(x[2]), reverse=True)

    corr_pairs_csv = paths["metrics"] / "t7_corr_pairs_abs_ge_0p95.csv"
    pd.DataFrame(pairs, columns=["feature_a", "feature_b", "corr"]).to_csv(
        corr_pairs_csv,
        index=False,
    )

    subset = list(BASE_FEATURE_COLUMNS)
    for sid in series_ids:
        lev = f"{sid}_level"
        if lev in corr.columns:
            subset.append(lev)

    subset = [c for c in subset if c in corr.columns]
    if len(subset) >= 2:
        corr_subset = corr.loc[subset, subset]
        corr_heat = paths["figures"] / "t7_corr_heatmap_subset.png"
        _save_corr_heatmap(
            corr_heat,
            corr_subset,
            title="T7 Correlation heatmap (subset, train+val)",
        )
    else:
        corr_heat = None

    X_all, y_all, d_all = _build_sequence_arrays(
        df=labeled,
        feature_cols=feature_cols,
        lookback=lookback,
        logger=logger,
    )
    splits = _split_by_date(d_all)
    splits_arr = np.asarray(splits)

    X_last = X_all[:, -1, :]

    train_mask = splits_arr == "train"
    val_mask = splits_arr == "val"

    Xtr_all = X_last[train_mask]
    ytr = y_all[train_mask]
    Xva_all = X_last[val_mask]
    yva = y_all[val_mask]

    if len(ytr) == 0 or len(yva) == 0:
        raise RuntimeError(
            "T7 ablations require non-empty train/val splits; "
            f"train={len(ytr)} val={len(yva)}"
        )

    feat_names = [str(x) for x in list(feature_cols)]
    name_to_idx = {n: i for i, n in enumerate(feat_names)}

    price_core = [name_to_idx[n] for n in BASE_FEATURE_COLUMNS if n in name_to_idx]

    ext_level = [i for i, n in enumerate(feat_names) if n.endswith("_level")]
    ext_chg = [i for i, n in enumerate(feat_names) if n.endswith("_chg_1d")]

    base_idxs = list(range(len(feat_names)))

    ablations: List[Tuple[str, List[int]]] = []

    ablations.append(("ALL", base_idxs))
    ablations.append(("PRICE_ONLY", price_core))
    ablations.append(("EXTERNAL_ONLY", ext_level + ext_chg))
    ablations.append(("NO_EXT_CHG", price_core + ext_level))
    ablations.append(("NO_EXT_LEVEL", price_core + ext_chg))

    for sid in list(series_ids):
        keep = [
            i
            for i, n in enumerate(feat_names)
            if n not in (f"{sid}_level", f"{sid}_chg_1d")
        ]
        ablations.append((f"DROP_{sid}", keep))

    results = []
    seed_for_t7 = T7_PROBE_SEED
    yva_list = [int(x) for x in yva.tolist()]

    for name, keep_idxs in ablations:
        if not keep_idxs:
            continue

        Xtr = Xtr_all[:, keep_idxs]
        Xva = Xva_all[:, keep_idxs]

        Xtr_s, Xva_s = _standardize_train_apply(Xtr, Xva)

        tr_out = _train_linear_probe_torch(
            X_train=Xtr_s,
            y_train=ytr,
            X_val=Xva_s,
            y_val=yva,
            seed=int(seed_for_t7),
            max_epochs=T7_PROBE_MAX_EPOCHS,
            patience=T7_PROBE_PATIENCE,
            logger=logger,
        )
        yhat = _predict_linear_probe_torch(tr_out["state_dict"], Xva_s, logger)
        mf1 = float(_macro_f1(yva_list, [int(x) for x in yhat]))

        results.append(
            {
                "ablation": str(name),
                "n_features": int(len(keep_idxs)),
                "val_macro_f1": float(mf1),
            }
        )

    results_df = pd.DataFrame(results).sort_values("val_macro_f1", ascending=False)
    ablation_csv = paths["metrics"] / "t7_ablations_val_macro_f1.csv"
    results_df.to_csv(ablation_csv, index=False)

    abl_plot = paths["figures"] / "t7_ablations_val_macro_f1.png"
    _save_barplot(
        path=abl_plot,
        labels=results_df["ablation"].astype(str).tolist(),
        values=results_df["val_macro_f1"].astype(float).tolist(),
        title="T7 Feature Ablations (Validation macro-F1)",
        xlabel="macro-F1",
        ylabel="Ablation",
        top_k=20,
    )

    t7_ablations_artifacts = {
        "csv": ablation_csv.as_posix(),
        "plot": abl_plot.as_posix(),
        "note": (
            "Linear probe (multinomial logistic regression) trained on last-timestep "
            "features; evaluated on validation macro-F1."
        ),
    }

    summary = {
        "generated_at_utc": utc_now_iso(),
        "parameters": {
            "lookback_L": int(lookback),
            "horizon_H": int(horizon),
            "theta": float(theta),
            "series_ids": list(series_ids),
        },
        "t7_t8_consistency": {
            "mode": "hardcoded_to_final_t8_choice",
            "hardcoded": {"H": int(T7_FIXED_HORIZON), "theta": float(T7_FIXED_THRESHOLD)},
            "args_received": args_received,
            "used": used_cfg,
        },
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
        "ablations": t7_ablations_artifacts,
        "notes": [
            (
                "All statistics and ablations are computed on train/val only; test is "
                "not used for selection."
            ),
            (
                "External series are already aligned to SPY trading days and "
                "forward-filled (no backfill)."
            ),
            (
                "Ablations are computed using a trained linear probe on last-timestep "
                "features (train->val)."
            ),
            (
                "For report consistency, (H,theta) are manually frozen to match the "
                "final T8 configuration."
            ),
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
        "ablations": t7_ablations_artifacts,
    }
