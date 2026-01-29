"""Training helpers for the T8 model."""
# pylint: disable=invalid-name

import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from src.config import DEFAULT_SEED, LABEL_HORIZON_DAYS, RETURN_THRESHOLD
from src.data.features import build_dataset_t5
from src.metrics import _accuracy, _macro_f1
from src.utils import (
    _require_numpy,
    _require_pandas,
    _require_torch,
    _write_json,
    set_global_seeds,
    utc_now_iso,
)

_DEFAULT_SELL_PROB_THRESHOLD = 0.55
_DEFAULT_SELL_MARGIN = 0.05
_DEFAULT_BUY_PROB_THRESHOLD = 0.0
_DEFAULT_BUY_MARGIN = 0.0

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

def _policy_actions_from_logits(logits):
    """Legacy policy layer: argmax over logits -> action labels in {0,1,2}.

    Note: the main pipeline now supports a calibrated decision rule (sell-gating)
    applied on softmax probabilities to reduce false sells.
    """
    return logits.argmax(dim=-1)

def _actions_from_probs_long_only(
    probs,
    decision_rule: Optional[Dict[str, float]] = None,
    logger: Optional[logging.Logger] = None,
):
    """Map class probabilities -> actions {0,1,2} using a long-only decision rule.

    Default behavior is argmax. If `decision_rule` is provided with type `sell_gate`,
    it applies a stricter Sell condition to reduce false sells.

    decision_rule keys (all floats):
      - sell_prob_threshold: minimum P(Sell) required to output Sell
      - sell_margin: minimum margin P(Sell) - max(P(Hold), P(Buy))
      - buy_prob_threshold: optional minimum P(Buy) to output Buy (default 0.0)
      - buy_margin: optional margin P(Buy) - P(Hold) to output Buy (default 0.0)

    If Sell condition fails, the rule defaults to choosing between Hold/Buy.
    """
    if logger is None:
        logger = logging.getLogger("pipeline")
    torch = _require_torch(logger)
    if decision_rule is None:
        return probs.argmax(dim=-1)

    rule_type = str(decision_rule.get("type", "sell_gate"))
    if rule_type != "sell_gate":
        return probs.argmax(dim=-1)

    sell_thr = float(decision_rule.get("sell_prob_threshold", _DEFAULT_SELL_PROB_THRESHOLD))
    sell_margin = float(decision_rule.get("sell_margin", _DEFAULT_SELL_MARGIN))
    buy_thr = float(decision_rule.get("buy_prob_threshold", _DEFAULT_BUY_PROB_THRESHOLD))
    buy_margin = float(decision_rule.get("buy_margin", _DEFAULT_BUY_MARGIN))

    p_sell = probs[:, 0]
    p_hold = probs[:, 1]
    p_buy = probs[:, 2]

    sell_ok = (p_sell >= sell_thr) & ((p_sell - torch.maximum(p_hold, p_buy)) >= sell_margin)
    buy_ok = (p_buy >= buy_thr) & ((p_buy - p_hold) >= buy_margin)

    return torch.where(
        sell_ok,
        torch.zeros_like(p_sell, dtype=torch.long),
        torch.where(
            buy_ok,
            torch.full_like(p_sell, 2, dtype=torch.long),
            torch.ones_like(p_sell, dtype=torch.long),
        ),
    )

def _train_one_seed_torch(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals,too-many-statements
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

    train_batch_size = 64
    max_epochs = 50
    imbalance_ratio_threshold = 2.0

    set_global_seeds(seed, logger)

    device = torch.device(device_str)

    Xtr_s, Xva_s, mu, sd = _standardize_sequences_train_apply(X_train, X_val, logger)

    y_train_arr = np.asarray(y_train, dtype=int)
    y_val_arr = np.asarray(y_val, dtype=int)

    Xtr_t = torch.tensor(Xtr_s, dtype=torch.float32)
    ytr_t = torch.tensor(y_train_arr, dtype=torch.long)
    Xva_t = torch.tensor(Xva_s, dtype=torch.float32)
    yva_t = torch.tensor(y_val_arr, dtype=torch.long)

    counts_tr = np.bincount(y_train_arr, minlength=3)
    counts_va = np.bincount(y_val_arr, minlength=3)
    logger.info(
        "T8 class counts (train): sell=%d hold=%d buy=%d",
        int(counts_tr[0]),
        int(counts_tr[1]),
        int(counts_tr[2]),
    )
    logger.info(
        "T8 class counts (val):   sell=%d hold=%d buy=%d",
        int(counts_va[0]),
        int(counts_va[1]),
        int(counts_va[2]),
    )

    safe = np.maximum(np.asarray(counts_tr, dtype=float), 1.0)
    w = (safe.sum() / (3.0 * safe))
    w = w / max(1e-12, float(w.mean()))
    class_w_t = torch.tensor(w, dtype=torch.float32).to(device)
    logger.info(
        "T8 class weights (train, normalized inv-freq): %s",
        [float(x) for x in w.tolist()],
    )

    imbalance_ratio = float(safe.max() / max(1.0, safe.min()))

    train_ds = _SeqDataset(Xtr_t, ytr_t)
    val_ds = _SeqDataset(Xva_t, yva_t)

    gen = torch.Generator()
    gen.manual_seed(int(seed))

    if imbalance_ratio >= imbalance_ratio_threshold:
        inv_freq = 1.0 / safe
        sample_w = inv_freq[y_train_arr]
        sample_w_t = torch.tensor(sample_w, dtype=torch.float32)
        sampler = torch.utils.data.WeightedRandomSampler(
            weights=sample_w_t,
            num_samples=int(len(sample_w_t)),
            replacement=True,
            generator=gen,
        )
        train_loader = torch.utils.data.DataLoader(
            train_ds, batch_size=train_batch_size, sampler=sampler, shuffle=False
        )
        logger.info("Using WeightedRandomSampler (imbalance_ratio=%.2f)", imbalance_ratio)
    else:
        train_loader = torch.utils.data.DataLoader(
            train_ds, batch_size=train_batch_size, shuffle=True, generator=gen
        )
        logger.info("Using shuffled DataLoader (imbalance_ratio=%.2f)", imbalance_ratio)

    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=train_batch_size, shuffle=False)

    class LSTMPolicyNet(torch.nn.Module):
        """Linear(128) -> LSTM(128) -> LSTM(128) -> Linear(128) + policy head."""

        def __init__(self, n_features: int):
            super().__init__()
            self.inp = torch.nn.Linear(n_features, 128)
            self.act = torch.nn.ReLU()
            self.lstm = torch.nn.LSTM(
                input_size=128,
                hidden_size=128,
                num_layers=2,
                batch_first=True,
            )
            self.fc = torch.nn.Linear(128, 128)
            self.out = torch.nn.Linear(128, 3)

        def forward(self, x):
            """Compute logits for each action class."""
            z = self.act(self.inp(x))
            z, _ = self.lstm(z)
            z_last = z[:, -1, :]
            z2 = self.act(self.fc(z_last))
            logits = self.out(z2)
            return logits

    model = LSTMPolicyNet(n_features=int(X_train.shape[-1])).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    try:
        crit = torch.nn.CrossEntropyLoss(weight=class_w_t, label_smoothing=0.0)
    except TypeError:
        crit = torch.nn.CrossEntropyLoss(weight=class_w_t)

    t_start = time.time()
    history = []
    best_val_f1 = -1.0
    best_state = None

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
        "class_counts_train": [int(x) for x in list(counts_tr)],
        "class_counts_val": [int(x) for x in list(counts_va)],
        "class_weights": [float(x) for x in w.tolist()],
    }

def _predict_torch(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    state_dict,
    mu,
    sd,
    X,
    device_str: str,
    logger: logging.Logger,
    decision_rule: Optional[Dict[str, float]] = None,
):
    """Predict actions using a saved state dict and train normalization."""
    torch = _require_torch(logger)

    device = torch.device(device_str)

    class LSTMPolicyNet(torch.nn.Module):
        """Linear(128) -> LSTM(128) -> LSTM(128) -> Linear(128) + policy head."""

        def __init__(self, n_features: int):
            super().__init__()
            self.inp = torch.nn.Linear(n_features, 128)
            self.act = torch.nn.ReLU()
            self.lstm = torch.nn.LSTM(
                input_size=128,
                hidden_size=128,
                num_layers=2,
                batch_first=True,
            )
            self.fc = torch.nn.Linear(128, 128)
            self.out = torch.nn.Linear(128, 3)

        def forward(self, x):
            """Compute logits for each action class."""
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
        probs = torch.softmax(logits, dim=-1)
        acts_t = _actions_from_probs_long_only(probs, decision_rule=decision_rule, logger=logger)
        acts = acts_t.detach().cpu().numpy().tolist()
    return [int(a) for a in acts]

def _calibrate_sell_gate_on_val(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    state_dict,
    mu,
    sd,
    X_val,
    y_val,
    device_str: str,
    logger: logging.Logger,
) -> Dict[str, Any]:
    """Calibrate a sell-gating decision rule using ONLY validation data.

    We grid-search (sell_prob_threshold, sell_margin) to maximize validation macro-F1.
    If multiple settings tie on macro-F1, prefer the one with fewer false-sell errors.

    Returns a dict suitable for storing in checkpoint config under `decision_rule`.
    """
    torch = _require_torch(logger)
    np = _require_numpy(logger)

    device = torch.device(device_str)

    class LSTMPolicyNet(torch.nn.Module):
        """Linear(128) -> LSTM(128) -> LSTM(128) -> Linear(128) + policy head."""

        def __init__(self, n_features: int):
            super().__init__()
            self.inp = torch.nn.Linear(n_features, 128)
            self.act = torch.nn.ReLU()
            self.lstm = torch.nn.LSTM(
                input_size=128,
                hidden_size=128,
                num_layers=2,
                batch_first=True,
            )
            self.fc = torch.nn.Linear(128, 128)
            self.out = torch.nn.Linear(128, 3)

        def forward(self, x):
            """Compute logits for each action class."""
            z = self.act(self.inp(x))
            z, _ = self.lstm(z)
            z_last = z[:, -1, :]
            z2 = self.act(self.fc(z_last))
            return self.out(z2)

    model = LSTMPolicyNet(n_features=int(X_val.shape[-1])).to(device)
    model.load_state_dict(state_dict)
    model.eval()

    Xs = (X_val - mu) / sd
    X_t = torch.tensor(Xs, dtype=torch.float32).to(device)
    y_true = [int(x) for x in np.asarray(y_val, dtype=int).tolist()]

    with torch.no_grad():
        logits = model(X_t)
        probs = torch.softmax(logits, dim=-1).detach().cpu()

    sell_prob_thresholds = [0.33, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
    sell_margins = [0.00, 0.02, 0.05, 0.08, 0.10, 0.15, 0.20]

    best = {
        "type": "sell_gate",
        "sell_prob_threshold": 0.0,
        "sell_margin": 0.0,
        "buy_prob_threshold": 0.0,
        "buy_margin": 0.0,
        "val_macro_f1": -1.0,
        "val_false_sells": None,
        "val_pred_sell": None,
    }

    base_pred = probs.argmax(dim=-1).numpy().tolist()
    best["val_macro_f1"] = float(_macro_f1(y_true, base_pred))

    best["val_false_sells"] = int(
        sum(1 for yt, yp in zip(y_true, base_pred) if yp == 0 and yt != 0)
    )
    best["val_pred_sell"] = int(sum(1 for yp in base_pred if yp == 0))

    for thr in sell_prob_thresholds:
        for mar in sell_margins:
            rule = {
                "type": "sell_gate",
                "sell_prob_threshold": float(thr),
                "sell_margin": float(mar),
                "buy_prob_threshold": 0.0,
                "buy_margin": 0.0,
            }
            acts_t = _actions_from_probs_long_only(probs, decision_rule=rule, logger=logger)
            y_pred = acts_t.numpy().tolist()
            mf1 = float(_macro_f1(y_true, y_pred))
            false_sells = int(sum(1 for yt, yp in zip(y_true, y_pred) if yp == 0 and yt != 0))
            pred_sell = int(sum(1 for yp in y_pred if yp == 0))

            better = False
            if mf1 > float(best["val_macro_f1"]):
                better = True
            elif abs(mf1 - float(best["val_macro_f1"])) < 1e-12:

                if best["val_false_sells"] is None or false_sells < int(best["val_false_sells"]):
                    better = True
                elif (
                    false_sells == int(best["val_false_sells"])
                    and best["val_pred_sell"] is not None
                    and pred_sell < int(best["val_pred_sell"])
                ):
                    better = True

            if better:
                best.update(
                    {
                        "sell_prob_threshold": float(thr),
                        "sell_margin": float(mar),
                        "val_macro_f1": float(mf1),
                        "val_false_sells": int(false_sells),
                        "val_pred_sell": int(pred_sell),
                    }
                )

    logger.info(
        (
            "T8 calibrated decision_rule (val): sell_thr=%.2f sell_margin=%.2f "
            "val_macro_f1=%.4f false_sells=%s pred_sell=%s"
        ),
        float(best["sell_prob_threshold"]),
        float(best["sell_margin"]),
        float(best["val_macro_f1"]),
        str(best["val_false_sells"]),
        str(best["val_pred_sell"]),
    )

    return {
        "type": "sell_gate",
        "sell_prob_threshold": float(best["sell_prob_threshold"]),
        "sell_margin": float(best["sell_margin"]),
        "buy_prob_threshold": 0.0,
        "buy_margin": 0.0,
        "calibrated_on": "val",
        "val_macro_f1": float(best["val_macro_f1"]),
        "val_false_sells": (
            int(best["val_false_sells"]) if best["val_false_sells"] is not None else None
        ),
        "val_pred_sell": int(best["val_pred_sell"]) if best["val_pred_sell"] is not None else None,
    }

def run_training_t8(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals,too-many-branches,too-many-statements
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
    max_grid_candidates = 6
    grid_budget_fraction = 0.6
    per_cfg_budget_min_s = 60.0
    per_cfg_budget_max_s = 240.0
    per_cfg_budget_fraction = 0.2
    per_seed_budget_min_s = 120.0
    per_seed_budget_max_s = 420.0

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
    for horizon in grid_horizons:
        for theta in grid_thetas:
            candidates.append((int(horizon), float(theta)))
    candidates = candidates[: max(1, min(max_grid_candidates, len(candidates)))]

    best = {"H": None, "theta": None, "val_macro_f1": -1.0, "npz_path": None, "summary_path": None}
    grid_rows = []

    grid_seed = int(seeds[0]) if seeds else DEFAULT_SEED

    for (horizon, theta) in candidates:
        if (time.time() - t_stage_start) > (grid_budget_fraction * total_budget_s):
            logger.warning("Stopping grid search early due to time budget")
            break

        ds = build_dataset_t5(
            paths,
            logger,
            db_path,
            series_ids,
            lookback,
            int(horizon),
            float(theta),
        )
        loaded = _load_seq_npz(ds["npz_path"], logger)

        remaining = total_budget_s - (time.time() - t_stage_start)
        per_cfg_budget = max(
            per_cfg_budget_min_s,
            min(per_cfg_budget_max_s, remaining * per_cfg_budget_fraction),
        )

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
        grid_rows.append(
            {
                "H": int(horizon),
                "theta": float(theta),
                "val_macro_f1": float(val_f1),
                "npz_path": ds["npz_path"],
            }
        )

        if val_f1 > float(best["val_macro_f1"]):
            best = {
                "H": int(horizon),
                "theta": float(theta),
                "val_macro_f1": float(val_f1),
                "npz_path": ds["npz_path"],
                "summary_path": ds["summary_path"],
            }

    if best["H"] is None:
        best = {
            "H": LABEL_HORIZON_DAYS,
            "theta": RETURN_THRESHOLD,
            "val_macro_f1": -1.0,
            "npz_path": None,
            "summary_path": None,
        }

    if best["npz_path"] is None:
        ds_best = build_dataset_t5(
            paths,
            logger,
            db_path,
            series_ids,
            lookback,
            int(best["H"]),
            float(best["theta"]),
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
    best_overall = {
        "seed": None,
        "val_macro_f1": -1.0,
        "state_dict": None,
        "mu": None,
        "sd": None,
        "history": None,
    }

    remaining_total = total_budget_s - (time.time() - t_stage_start)
    per_seed_budget = max(
        per_seed_budget_min_s,
        min(per_seed_budget_max_s, remaining_total / max(1, len(seeds))),
    )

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

    def _ci95_from_values(values):
        """Compute mean/std and 95% CI using normal approximation."""
        np_vals = np.asarray(values, dtype=float)
        if np_vals.size < 2:
            return {
                "n": int(np_vals.size),
                "mean": float(np_vals.mean()) if np_vals.size == 1 else None,
                "std": None,
                "sem": None,
                "ci95_low": None,
                "ci95_high": None,
                "method": "normal_approx",
            }
        mean = float(np_vals.mean())
        std = float(np_vals.std(ddof=1))
        sem = float(std / max(1, np_vals.size) ** 0.5)
        z = 1.96
        return {
            "n": int(np_vals.size),
            "mean": float(mean),
            "std": float(std),
            "sem": float(sem),
            "ci95_low": float(mean - z * sem),
            "ci95_high": float(mean + z * sem),
            "method": "normal_approx",
        }

    seed_vals = [float(r["best_val_macro_f1"]) for r in seed_rows]
    seed_ci = _ci95_from_values(seed_vals)

    pd.DataFrame(all_hist).to_csv(train_log_csv, index=False)

    decision_rule = None
    if (
        best_overall.get("state_dict") is not None
        and best_overall.get("mu") is not None
        and best_overall.get("sd") is not None
    ):
        try:
            decision_rule = _calibrate_sell_gate_on_val(
                state_dict=best_overall["state_dict"],
                mu=best_overall["mu"],
                sd=best_overall["sd"],
                X_val=X_val,
                y_val=y_val,
                device_str=device_str,
                logger=logger,
            )
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            logger.warning(
                "T8 decision rule calibration failed; falling back to argmax. Error: %s",
                str(exc),
            )
            decision_rule = None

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
            "decision_rule": decision_rule if decision_rule is not None else {"type": "argmax"},
            "loss": {
                "type": "CrossEntropyLoss",
                "class_weighting": "inverse_frequency_from_train_split_normalized",
                "weighted_sampler": "WeightedRandomSampler_if_imbalance_ratio_ge_2",
            },
        },
        "selected_by": {
            "grid": grid_rows,
            "best_grid_val_macro_f1": float(best["val_macro_f1"]),
            "seed_results": seed_rows,
            "seed_val_macro_f1_ci95": seed_ci,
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
            "seed_val_macro_f1_ci95": seed_ci,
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
