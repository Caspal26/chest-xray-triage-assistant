"""
Train the CXR triage model and write every artifact the app needs.

Pipeline:
  1. Load the official PneumoniaMNIST splits (real, de-identified, public).
  2. Train the small CNN on TRAIN only, selecting the epoch by VAL ROC-AUC.
  3. Temperature-scale the logits on VAL — queue ordering is only as good as
     the probabilities it ranks on, so calibration is not cosmetic here.
  4. Choose both triage cut-points on VAL against operational targets.
  5. Score TEST once, with everything frozen, and save honest metrics.

Run:  .venv/Scripts/python.exe -m src.train
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

from .data import load_splits, summary
from .model import SmallCXRNet, n_params
from .triage import band_report, choose_bands, precision_at_prevalence, simulate_worklist

ART = Path(__file__).resolve().parent.parent / "artifacts"
SEED = 20260816
EPOCHS = 14
BATCH = 64
LR = 1.5e-3


def _augment(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Light augmentation: horizontal flip + up to 4px translation."""
    out = x.copy()
    flip = rng.random(len(out)) < 0.5
    out[flip] = out[flip][:, :, :, ::-1]
    dy, dx = rng.integers(-4, 5, size=2)
    if dy or dx:
        out = np.roll(out, shift=(int(dy), int(dx)), axis=(2, 3))
    return np.ascontiguousarray(out)


@torch.no_grad()
def _logits(model: nn.Module, x: np.ndarray, batch: int = 256) -> np.ndarray:
    model.eval()
    chunks = []
    for i in range(0, len(x), batch):
        xb = torch.as_tensor(x[i : i + batch], dtype=torch.float32)
        chunks.append(model(xb).numpy())
    return np.concatenate(chunks)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """1-D temperature scaling by grid + local refinement on validation NLL."""
    y = labels.astype(np.float64)

    def nll(t: float) -> float:
        p = np.clip(_sigmoid(logits / t), 1e-9, 1 - 1e-9)
        return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())

    grid = np.linspace(0.25, 6.0, 240)
    best = min(grid, key=nll)
    fine = np.linspace(max(best - 0.05, 0.05), best + 0.05, 101)
    return float(min(fine, key=nll))


def train() -> dict:
    ART.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)

    splits = load_splits()
    tr, va, te = splits["train"], splits["val"], splits["test"]
    print("Data:", json.dumps(summary(splits), indent=2))

    model = SmallCXRNet()
    print(f"Model: SmallCXRNet, {n_params(model):,} trainable parameters")

    n_pos = int(tr.labels.sum())
    pos_weight = torch.tensor([(len(tr) - n_pos) / max(n_pos, 1)], dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    best_auc, best_state, history = -1.0, None, []
    t0 = time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        idx = rng.permutation(len(tr))
        running = 0.0
        for i in range(0, len(idx), BATCH):
            sel = idx[i : i + BATCH]
            xb = torch.as_tensor(_augment(tr.images[sel], rng), dtype=torch.float32)
            yb = torch.as_tensor(tr.labels[sel], dtype=torch.float32)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            running += float(loss) * len(sel)
        sched.step()

        val_auc = roc_auc_score(va.labels, _logits(model, va.images))
        history.append({"epoch": epoch, "train_loss": running / len(tr), "val_auc": float(val_auc)})
        flag = ""
        if val_auc > best_auc:
            best_auc = float(val_auc)
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            flag = "  <- best"
        print(f"  epoch {epoch:2d}  loss {running/len(tr):.4f}  val ROC-AUC {val_auc:.4f}{flag}")

    model.load_state_dict(best_state)
    print(f"Training done in {time.time()-t0:.1f}s (best val ROC-AUC {best_auc:.4f})")

    # --- calibrate on validation -------------------------------------------
    val_logits = _logits(model, va.images)
    temperature = fit_temperature(val_logits, va.labels)
    p_val = _sigmoid(val_logits / temperature)
    print(f"Temperature scaling: T = {temperature:.3f}")

    # --- choose triage cut-points on validation ----------------------------
    bands = choose_bands(
        p_val,
        va.labels,
        stat_precision_target=0.90,
        clear_sensitivity_target=0.98,
        operating_prevalence=0.20,
    )
    print(
        f"Bands (validation-derived, PPV re-expressed at {bands.operating_prevalence:.0%} "
        f"worklist prevalence): STAT >= {bands.t_stat:.4f}, cleared < {bands.t_clear:.4f}"
    )

    # --- score test once ---------------------------------------------------
    p_test = _sigmoid(_logits(model, te.images) / temperature)
    y_test = te.labels
    pred50 = (p_test >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred50).ravel()

    stat_mask = p_test >= bands.t_stat
    cleared_mask = p_test < bands.t_clear
    n_pos_t, n_neg_t = int(y_test.sum()), int((y_test == 0).sum())
    stat_sens = float(y_test[stat_mask].sum()) / n_pos_t
    stat_spec = 1.0 - float((y_test[stat_mask] == 0).sum()) / n_neg_t
    metrics = {
        "dataset": "PneumoniaMNIST 64px (MedMNIST v2 / Kermany et al. 2018), real de-identified public data",
        "splits": summary(splits),
        "model": "SmallCXRNet CNN",
        "parameters": n_params(model),
        "epochs": EPOCHS,
        "best_val_roc_auc": round(best_auc, 4),
        "temperature": round(temperature, 4),
        "test": {
            "n": int(len(y_test)),
            "prevalence": round(float(y_test.mean()), 4),
            "roc_auc": round(float(roc_auc_score(y_test, p_test)), 4),
            "pr_auc": round(float(average_precision_score(y_test, p_test)), 4),
            "brier": round(float(brier_score_loss(y_test, p_test)), 4),
            "accuracy_at_0.5": round(float(accuracy_score(y_test, pred50)), 4),
            "f1_at_0.5": round(float(f1_score(y_test, pred50)), 4),
            "sensitivity_at_0.5": round(float(tp / (tp + fn)), 4),
            "specificity_at_0.5": round(float(tn / (tn + fp)), 4),
            "confusion_at_0.5": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        },
        "triage_bands": bands.to_dict(),
        "band_report_test": band_report(p_test, y_test, bands),
        "stat_band_test": {
            "studies": int(stat_mask.sum()),
            "precision_raw": round(float(y_test[stat_mask].mean()), 4) if stat_mask.any() else None,
            "precision_at_operating_prevalence": round(
                precision_at_prevalence(stat_sens, stat_spec, bands.operating_prevalence), 4
            ),
            "sensitivity": round(stat_sens, 4),
            "specificity": round(stat_spec, 4),
            "recall_of_all_pneumonia": round(float(y_test[stat_mask].sum() / y_test.sum()), 4),
        },
        "cleared_band_test": {
            "studies": int(cleared_mask.sum()),
            "missed_pneumonia": int(y_test[cleared_mask].sum()),
            "miss_rate_of_all_pneumonia": round(float(y_test[cleared_mask].sum() / y_test.sum()), 4),
            "npv_raw": round(float((y_test[cleared_mask] == 0).mean()), 4) if cleared_mask.any() else None,
        },
        "history": history,
    }

    # --- how well did a validation-chosen operating point travel? ----------
    v_stat = p_val >= bands.t_stat
    v_sens = float(va.labels[v_stat].sum()) / max(int(va.labels.sum()), 1)
    v_spec = 1.0 - float((va.labels[v_stat] == 0).sum()) / max(int((va.labels == 0).sum()), 1)
    # what cut-point would have been needed on TEST — knowable only in hindsight
    hindsight = choose_bands(
        p_test, y_test, stat_precision_target=0.90, clear_sensitivity_target=0.98,
        operating_prevalence=bands.operating_prevalence,
    )
    metrics["generalisation_gap"] = {
        "note": (
            "The STAT cut-point was fitted on validation. MedMNIST's validation split is "
            "carved out of the same pool as train, while the test split is a separately "
            "collected hold-out — so this is the gap you get from a distribution shift, "
            "not merely from finite-sample noise."
        ),
        "stat_specificity_val": round(v_spec, 4),
        "stat_specificity_test": round(stat_spec, 4),
        "stat_sensitivity_val": round(v_sens, 4),
        "stat_sensitivity_test": round(stat_sens, 4),
        "stat_precision_at_operating_prevalence_val": round(
            precision_at_prevalence(v_sens, v_spec, bands.operating_prevalence), 4
        ),
        "stat_precision_at_operating_prevalence_test": round(
            precision_at_prevalence(stat_sens, stat_spec, bands.operating_prevalence), 4
        ),
        "t_stat_chosen_on_val": round(bands.t_stat, 4),
        "t_stat_that_test_would_have_needed": round(hindsight.t_stat, 4),
    }

    def _clean(sim: dict) -> dict:
        return {k: v for k, v in sim.items() if k != "results"} | {
            "results": {
                name: {kk: vv for kk, vv in r.items() if not kk.startswith("_")}
                for name, r in sim["results"].items()
            }
        }

    # (a) the whole test split as one worklist — as-measured, but 62.5% pneumonia
    metrics["worklist_simulation_default"] = _clean(
        simulate_worklist(p_test, y_test, bands, minutes_per_study=4.0, n_radiologists=2, seed=7)
    )

    # (b) a realistically-shaped worklist: 300 studies at the operating prevalence
    sim_rng = np.random.default_rng(7)
    pos_i = np.flatnonzero(y_test == 1)
    neg_i = np.flatnonzero(y_test == 0)
    # 250 keeps the negative draw (200) inside what the test split actually holds
    n_list = 250
    n_p = int(round(n_list * bands.operating_prevalence))
    sel = np.concatenate(
        [sim_rng.choice(pos_i, n_p, replace=False), sim_rng.choice(neg_i, n_list - n_p, replace=False)]
    )
    metrics["worklist_simulation_realistic"] = _clean(
        simulate_worklist(
            p_test[sel], y_test[sel], bands, minutes_per_study=4.0, n_radiologists=2, seed=7
        )
    ) | {
        "note": (
            f"{n_list} test studies resampled without replacement to "
            f"{bands.operating_prevalence:.0%} pneumonia prevalence"
        )
    }

    torch.save(model.state_dict(), ART / "model.pt")
    np.savez_compressed(
        ART / "predictions.npz",
        p_val=p_val,
        y_val=va.labels,
        p_test=p_test,
        y_test=y_test,
    )
    (ART / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\nArtifacts -> {ART}")
    print(json.dumps({k: metrics[k] for k in ("test", "stat_band_test", "cleared_band_test")}, indent=2))
    return metrics


if __name__ == "__main__":
    train()
