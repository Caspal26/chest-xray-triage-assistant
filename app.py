"""
Chest X-Ray Triage Assistant — Streamlit app.

NOT A MEDICAL DEVICE. This is an educational demonstration of radiology
worklist prioritisation. It does not diagnose, and no output here should be
used for the care of any patient.

Run:  .venv/Scripts/python.exe -m streamlit run app.py --server.port 8508
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)

from src.data import load_splits
from src.gradcam import gradcam, overlay
from src.model import SmallCXRNet
from src.triage import BAND_ORDER, CLEARED, STAT, Bands, band_report, simulate_worklist

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"

st.set_page_config(page_title="Chest X-Ray Triage Assistant", page_icon="🫁", layout="wide")

DISCLAIMER = (
    "**Not a medical device.** This is an educational demonstration of radiology "
    "worklist prioritisation built on a public, de-identified research dataset. "
    "It does not diagnose pneumonia or any other condition, it has not been "
    "clinically validated, and it must never be used in the care of a patient. "
    "Every study still requires a full read by a qualified radiologist."
)


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------


@st.cache_resource(show_spinner="Loading model…")
def load_model():
    import torch

    model = SmallCXRNet()
    model.load_state_dict(torch.load(ART / "model.pt", map_location="cpu"))
    model.eval()
    return model


@st.cache_data(show_spinner="Loading artifacts…")
def load_artifacts():
    metrics = json.loads((ART / "metrics.json").read_text(encoding="utf-8"))
    preds = np.load(ART / "predictions.npz")
    b = metrics["triage_bands"]
    bands = Bands(
        t_stat=b["t_stat"],
        t_clear=b["t_clear"],
        stat_precision_target=b["stat_precision_target"],
        clear_sensitivity_target=b["clear_sensitivity_target"],
        operating_prevalence=b["operating_prevalence"],
    )
    return metrics, {k: preds[k] for k in preds.files}, bands


@st.cache_data(show_spinner="Loading radiographs…")
def load_images():
    return load_splits()["test"].images


if not (ART / "metrics.json").exists():
    st.error(
        "Artifacts not found. Train the model first:\n\n"
        "`.venv/Scripts/python.exe -m src.train`"
    )
    st.stop()

metrics, preds, BANDS = load_artifacts()
p_test, y_test = preds["p_test"], preds["y_test"]
p_val, y_val = preds["p_val"], preds["y_val"]
T = metrics["test"]

st.title("🫁 Chest X-Ray Triage Assistant")
st.caption(
    "Reading-queue prioritisation for chest radiographs · real de-identified public data "
    "(PneumoniaMNIST / MedMNIST v2) · screening & prioritisation aid only"
)
st.warning(DISCLAIMER)

tabs = st.tabs(
    [
        "Overview",
        "Model performance",
        "Worklist triage simulator",
        "Study explorer",
        "Method & honest limits",
    ]
)

# --------------------------------------------------------------------------
# 1. Overview
# --------------------------------------------------------------------------
with tabs[0]:
    st.subheader("What this does")
    st.markdown(
        """
A radiology reading list is normally worked first-in-first-out. A study with
a dense consolidation can sit behind forty normal films purely because it
arrived later. **Triage does not try to replace the read — it changes the
order of the list.**

This tool scores every incoming chest radiograph and sorts each study into one
of three lanes:

| Lane | Meaning |
|---|---|
| **STAT — read first** | High-confidence suspicious. Jumps the queue. Tuned to be *precise* so the lane stays trustworthy. |
| **ROUTINE — normal queue** | The model is not confident either way. Keeps its normal place; the human decides. |
| **DE-PRIORITISED — read last** | Confidently unremarkable. Moves to the back. Tuned to be *safe*, so a true positive is rarely buried. |

Both cut-points are chosen on the validation split against those operational
targets, then applied unchanged to the held-out test split.
"""
    )

    c = st.columns(4)
    c[0].metric("Test ROC-AUC", f"{T['roc_auc']:.3f}")
    c[1].metric("Test PR-AUC", f"{T['pr_auc']:.3f}")
    c[2].metric("Sensitivity @0.5", f"{T['sensitivity_at_0.5']*100:.1f}%")
    c[3].metric("Specificity @0.5", f"{T['specificity_at_0.5']*100:.1f}%")

    sim0 = metrics["worklist_simulation_realistic"]
    st.subheader("Headline: what triage buys you")
    c = st.columns(4)
    c[0].metric(
        "Median wait, pneumonia study (FIFO)",
        f"{sim0['results']['FIFO (no AI)']['median_wait_positive_min']:.0f} min",
    )
    c[1].metric(
        "Median wait, pneumonia study (AI-ordered)",
        f"{sim0['results']['AI-prioritised']['median_wait_positive_min']:.0f} min",
        delta=f"-{sim0['median_wait_reduction_min']:.0f} min "
              f"({sim0['median_wait_reduction_pct']*100:.0f}%)",
        delta_color="inverse",
    )
    c[2].metric(
        "Perfect-oracle floor",
        f"{sim0['results']['Perfect oracle']['median_wait_positive_min']:.0f} min",
    )
    c[3].metric(
        "Pneumonia read within 60 min",
        f"{sim0['results']['AI-prioritised']['positives_read_within_60min']*100:.0f}%",
        delta=f"from {sim0['results']['FIFO (no AI)']['positives_read_within_60min']*100:.0f}% under FIFO",
        delta_color="off",
    )
    st.caption(
        f"Simulated on {sim0['n_studies']} held-out studies resampled to a realistic "
        f"{sim0['prevalence']*100:.0f}% pneumonia prevalence, "
        f"{sim0['n_radiologists']} readers at {sim0['minutes_per_study']:.0f} min/study, "
        "using the model's real test-set probabilities — its real errors are already baked "
        "into that number. Normal studies pay for it: they wait "
        f"{sim0['results']['FIFO (no AI)']['median_wait_negative_min']:.0f} → "
        f"{sim0['results']['AI-prioritised']['median_wait_negative_min']:.0f} min."
    )

    st.subheader("Data")
    st.markdown(
        """
**PneumoniaMNIST (MedMNIST v2, 64×64 grayscale)** — a repackaging of the
pediatric chest X-ray collection of Kermany et al. (2018), Guangzhou Women and
Children's Medical Center. Public, de-identified, CC BY 4.0. The official
train/validation/test split is used exactly as published, so there is no
possibility of split leakage and the numbers are comparable to the literature.
"""
    )
    st.dataframe(pd.DataFrame(metrics["splits"]), width="stretch", hide_index=True)

# --------------------------------------------------------------------------
# 2. Model performance
# --------------------------------------------------------------------------
with tabs[1]:
    st.subheader("Held-out test performance")
    st.caption(
        f"{T['n']} studies · prevalence {T['prevalence']*100:.1f}% · "
        f"model = {metrics['model']} ({metrics['parameters']:,} parameters) · "
        f"probabilities temperature-scaled on validation (T={metrics['temperature']})"
    )

    m = st.columns(5)
    m[0].metric("ROC-AUC", f"{T['roc_auc']:.3f}")
    m[1].metric("PR-AUC", f"{T['pr_auc']:.3f}")
    m[2].metric("Accuracy @0.5", f"{T['accuracy_at_0.5']*100:.1f}%")
    m[3].metric("F1 @0.5", f"{T['f1_at_0.5']:.3f}")
    m[4].metric("Brier", f"{T['brier']:.3f}")

    left, right = st.columns(2)
    with left:
        fpr, tpr, _ = roc_curve(y_test, p_test)
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(fpr, tpr, lw=2, label=f"CNN (AUC {T['roc_auc']:.3f})")
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="chance")
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.set_title("ROC — test split")
        ax.legend(loc="lower right")
        ax.grid(alpha=0.3)
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    with right:
        prec, rec, _ = precision_recall_curve(y_test, p_test)
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(rec, prec, lw=2, label=f"CNN (AP {T['pr_auc']:.3f})")
        ax.axhline(T["prevalence"], ls="--", c="k", lw=1, label=f"prevalence {T['prevalence']:.2f}")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title("Precision–recall — test split")
        ax.legend(loc="lower left")
        ax.grid(alpha=0.3)
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    left, right = st.columns(2)
    with left:
        st.markdown("**Calibration** — queue ordering ranks on these probabilities, so their reliability matters.")
        bins = np.linspace(0, 1, 11)
        idx = np.clip(np.digitize(p_test, bins) - 1, 0, 9)
        xs, ys, ns = [], [], []
        for b in range(10):
            m_ = idx == b
            if m_.sum() >= 5:
                xs.append(p_test[m_].mean())
                ys.append(y_test[m_].mean())
                ns.append(int(m_.sum()))
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
        ax.plot(xs, ys, "o-", lw=2, label="model")
        for x, y_, n in zip(xs, ys, ns):
            ax.annotate(f"n={n}", (x, y_), fontsize=7, xytext=(3, -10), textcoords="offset points")
        ax.set_xlabel("Predicted probability")
        ax.set_ylabel("Observed pneumonia rate")
        ax.set_title(f"Calibration (Brier {T['brier']:.3f})")
        ax.legend()
        ax.grid(alpha=0.3)
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    with right:
        st.markdown("**Confusion matrix at the plain 0.5 cut-point**")
        cm = confusion_matrix(y_test, (p_test >= 0.5).astype(int))
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(
                    j, i, f"{cm[i, j]}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=16,
                )
        ax.set_xticks([0, 1], ["pred Normal", "pred Pneumonia"])
        ax.set_yticks([0, 1], ["true Normal", "true Pneumonia"])
        ax.set_title("Test confusion matrix")
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    st.subheader("Triage bands on the test split")
    st.caption(
        f"Cut-points fixed on validation: STAT ≥ {BANDS.t_stat:.4f} "
        f"(precision target {BANDS.stat_precision_target:.0%}), "
        f"de-prioritised < {BANDS.t_clear:.4f} "
        f"(sensitivity target {BANDS.clear_sensitivity_target:.0%})."
    )
    br = pd.DataFrame(band_report(p_test, y_test, BANDS))
    br["share_of_worklist"] = (br["share_of_worklist"] * 100).round(1).astype(str) + "%"
    br["pneumonia_rate_in_band"] = (br["pneumonia_rate_in_band"] * 100).round(1).astype(str) + "%"
    br["share_of_all_pneumonia"] = (br["share_of_all_pneumonia"] * 100).round(1).astype(str) + "%"
    st.dataframe(br, width="stretch", hide_index=True)

    sb, cb = metrics["stat_band_test"], metrics["cleared_band_test"]
    c = st.columns(4)
    c[0].metric("Pneumonia caught by STAT lane", f"{sb['recall_of_all_pneumonia']*100:.1f}%")
    c[1].metric(
        "STAT precision, raw test split",
        f"{sb['precision_raw']*100:.1f}%" if sb["precision_raw"] else "—",
        help="Flattered by the test split's 62.5% pneumonia prevalence.",
    )
    c[2].metric(
        f"STAT precision at {BANDS.operating_prevalence:.0%} worklist prevalence",
        f"{sb['precision_at_operating_prevalence']*100:.1f}%",
        help="Same sensitivity/specificity, re-expressed at a realistic prevalence.",
    )
    c[3].metric(
        "Pneumonia buried in de-prioritised lane",
        f"{cb['missed_pneumonia']} study(ies)",
        delta=f"{cb['miss_rate_of_all_pneumonia']*100:.1f}% of all pneumonia",
        delta_color="off",
    )

    st.subheader("⚠️ The finding worth reading: the operating point did not travel")
    g = metrics["generalisation_gap"]
    st.markdown(
        f"""
The STAT cut-point was fitted on validation to hit a **{BANDS.stat_precision_target:.0%}**
precision target at {BANDS.operating_prevalence:.0%} prevalence. On validation it did exactly
that. On the held-out test split it delivered **{g['stat_precision_at_operating_prevalence_test']*100:.1f}%**.

Sensitivity barely moved ({g['stat_sensitivity_val']*100:.1f}% → {g['stat_sensitivity_test']*100:.1f}%).
**Specificity is what collapsed** — {g['stat_specificity_val']*100:.1f}% → {g['stat_specificity_test']*100:.1f}% —
and precision is far more sensitive to the false-positive rate than to the hit rate.
"""
    )
    gap = pd.DataFrame(
        [
            {"Measure": "STAT sensitivity", "Validation": f"{g['stat_sensitivity_val']*100:.1f}%",
             "Test": f"{g['stat_sensitivity_test']*100:.1f}%"},
            {"Measure": "STAT specificity", "Validation": f"{g['stat_specificity_val']*100:.1f}%",
             "Test": f"{g['stat_specificity_test']*100:.1f}%"},
            {"Measure": f"STAT precision @ {BANDS.operating_prevalence:.0%} prevalence",
             "Validation": f"{g['stat_precision_at_operating_prevalence_val']*100:.1f}%",
             "Test": f"{g['stat_precision_at_operating_prevalence_test']*100:.1f}%"},
            {"Measure": "Cut-point needed to hit the target",
             "Validation": f"{g['t_stat_chosen_on_val']:.4f}",
             "Test": f"{g['t_stat_that_test_would_have_needed']:.4f}"},
        ]
    )
    st.dataframe(gap, width="stretch", hide_index=True)
    st.error(
        "MedMNIST's validation split is carved out of the same pool as train; the test split is "
        "a separately collected hold-out. So this is not finite-sample noise — it is what a "
        "**distribution shift** does to a threshold. The last row is the honest version of the "
        "lesson: reaching the target on test would have needed a cut-point of "
        f"{g['t_stat_that_test_would_have_needed']:.4f} rather than "
        f"{g['t_stat_chosen_on_val']:.4f}, and there was no way to know that in advance. "
        "Any deployment of a tool like this needs its operating point re-fitted on site data "
        "and re-audited after go-live."
    )
    st.info(
        f"The safety-critical lane held up much better: the de-prioritised lane was tuned for "
        f"≤{1-BANDS.clear_sensitivity_target:.0%} missed pneumonia and delivered "
        f"{cb['miss_rate_of_all_pneumonia']*100:.1f}% ({cb['missed_pneumonia']} studies) on test. "
        "Sensitivity-based cut-points travelled; the precision-based one did not."
    )

# --------------------------------------------------------------------------
# 3. Worklist simulator
# --------------------------------------------------------------------------
with tabs[2]:
    st.subheader("Reading-queue simulator")
    st.markdown(
        "Accuracy is not the clinical benefit — **time-to-read for the studies that matter** is. "
        "This clears one worklist three ways using the model's real held-out probabilities."
    )

    c = st.columns(4)
    n_studies = c[0].slider("Studies on the worklist", 50, 600, 300, 25)
    prevalence = c[1].slider("Pneumonia prevalence", 0.05, 0.60, 0.25, 0.05)
    mins = c[2].slider("Minutes per read", 1.0, 12.0, 4.0, 0.5)
    readers = c[3].slider("Radiologists reading", 1, 6, 2)
    seed = st.number_input("Random seed (which studies land on the list)", 0, 9999, 7)

    rng = np.random.default_rng(int(seed))
    pos_idx = np.flatnonzero(y_test == 1)
    neg_idx = np.flatnonzero(y_test == 0)
    n_pos = int(round(n_studies * prevalence))
    n_neg = n_studies - n_pos
    replace_pos = n_pos > len(pos_idx)
    replace_neg = n_neg > len(neg_idx)
    sel = np.concatenate(
        [
            rng.choice(pos_idx, n_pos, replace=replace_pos),
            rng.choice(neg_idx, n_neg, replace=replace_neg),
        ]
    )
    if replace_pos or replace_neg:
        st.caption(
            "⚠️ This combination needs more studies of one class than the test split holds, "
            "so those are sampled with replacement."
        )

    sim = simulate_worklist(
        p_test[sel], y_test[sel], BANDS,
        minutes_per_study=mins, n_radiologists=readers, seed=int(seed),
    )
    res = sim["results"]

    st.caption(
        f"One session = {sim['n_studies']} studies at {mins:g} min each across "
        f"{readers} reader(s) → {sim['session_length_min']:.0f} minutes of reading. "
        "Triage only reorders that list; it does not create capacity, so the session "
        "length is identical in all three strategies."
    )

    c = st.columns(3)
    c[0].metric("FIFO — median wait, pneumonia", f"{res['FIFO (no AI)']['median_wait_positive_min']:.0f} min")
    c[1].metric(
        "AI-prioritised — median wait, pneumonia",
        f"{res['AI-prioritised']['median_wait_positive_min']:.0f} min",
        delta=f"-{sim['median_wait_reduction_min']:.0f} min "
              f"({sim['median_wait_reduction_pct']*100:.0f}%)",
        delta_color="inverse",
    )
    c[2].metric("Perfect oracle — median wait", f"{res['Perfect oracle']['median_wait_positive_min']:.0f} min")

    table = pd.DataFrame(
        [
            {
                "Strategy": name,
                "Median wait (min)": round(r["median_wait_positive_min"], 1),
                "Mean wait (min)": round(r["mean_wait_positive_min"], 1),
                "90th pct wait (min)": round(r["p90_wait_positive_min"], 1),
                "Last pneumonia read at (min)": round(r["last_positive_read_min"], 1),
                "Pneumonia read within 60 min": f"{r['positives_read_within_60min']*100:.0f}%",
                "Median wait, normal studies (min)": round(r["median_wait_negative_min"], 1),
            }
            for name, r in res.items()
        ]
    )
    st.dataframe(table, width="stretch", hide_index=True)
    st.caption(
        "The last column is the cost side of the ledger: normal studies wait **longer** under "
        "triage. That trade is the whole point, but it should be stated, not hidden."
    )

    st.markdown("**When each pneumonia study gets read**")
    curve_rows = []
    for name, r in res.items():
        w = np.sort(r["_wait"][y_test[sel] == 1])
        frac = np.arange(1, len(w) + 1) / len(w)
        for t, f in zip(w, frac):
            curve_rows.append({"minutes": float(t), "fraction read": float(f), "strategy": name})
    curve = pd.DataFrame(curve_rows)
    st.line_chart(curve, x="minutes", y="fraction read", color="strategy", height=320)

    st.markdown("**The first 40 studies off the list**")
    st.caption("Each cell is one study in reading order. 🔴 = truly pneumonia, ⚪ = truly normal.")
    for name, r in res.items():
        order = np.argsort(r["_wait"], kind="stable")[:40]
        strip = "".join("🔴" if y_test[sel][i] == 1 else "⚪" for i in order)
        st.markdown(f"`{name:>15}`  {strip}")

# --------------------------------------------------------------------------
# 4. Study explorer
# --------------------------------------------------------------------------
with tabs[3]:
    st.subheader("Single-study explorer")
    st.caption(
        "Pick a held-out radiograph, see the score, the lane it would be routed to, and a "
        "Grad-CAM map of where the network's evidence sat."
    )

    images = load_images()
    model = load_model()

    c = st.columns([1, 1, 1, 2])
    which = c[0].selectbox("Show", ["Any study", "True pneumonia", "True normal", "Model mistakes"])
    pool = {
        "Any study": np.arange(len(y_test)),
        "True pneumonia": np.flatnonzero(y_test == 1),
        "True normal": np.flatnonzero(y_test == 0),
        "Model mistakes": np.flatnonzero((p_test >= 0.5).astype(int) != y_test),
    }[which]
    if len(pool) == 0:
        st.info("No studies match that filter.")
    else:
        pos = c[1].slider("Study #", 0, len(pool) - 1, 0)
        i = int(pool[pos])
        prob = float(p_test[i])
        band = BANDS.assign(np.array([prob]))[0]
        truth = "Pneumonia" if y_test[i] == 1 else "Normal"

        img = images[i]
        cam = gradcam(model, img)

        v = st.columns([1, 1, 2])
        v[0].image(
            (img[0] * 255).astype(np.uint8), caption=f"Study #{i} — radiograph", width=260, clamp=True
        )
        v[1].image(overlay(img, cam), caption="Grad-CAM evidence map", width=260)
        with v[2]:
            st.metric("Pneumonia probability", f"{prob*100:.1f}%")
            if band == STAT:
                st.error(f"**Routed: {band}**")
            elif band == CLEARED:
                st.success(f"**Routed: {band}**")
            else:
                st.warning(f"**Routed: {band}**")
            st.write(f"Ground truth (dataset label): **{truth}**")
            if (prob >= 0.5) != bool(y_test[i]):
                st.write("↳ the model gets this one **wrong** at a 0.5 cut-point.")
            st.caption(
                "The heat map is a coarse 8×8 activation map upsampled to 64×64. It is a "
                "sanity check on *where* the network looked — not a lesion outline."
            )

        st.markdown("**Score distribution, and where this study sits**")
        fig, ax = plt.subplots(figsize=(8, 2.6))
        ax.hist(p_test[y_test == 0], bins=30, alpha=0.6, label="true Normal")
        ax.hist(p_test[y_test == 1], bins=30, alpha=0.6, label="true Pneumonia")
        ax.axvline(BANDS.t_clear, color="green", ls="--", lw=1.5, label="de-prioritise below")
        ax.axvline(BANDS.t_stat, color="red", ls="--", lw=1.5, label="STAT above")
        ax.axvline(prob, color="black", lw=2.5, label="this study")
        ax.set_xlabel("Predicted pneumonia probability")
        ax.set_ylabel("Studies")
        ax.legend(fontsize=8)
        st.pyplot(fig, width="stretch")
        plt.close(fig)

# --------------------------------------------------------------------------
# 5. Method & limits
# --------------------------------------------------------------------------
with tabs[4]:
    st.subheader("How it was built")
    st.markdown(
        f"""
1. **Data** — PneumoniaMNIST 64×64 (MedMNIST v2), the official train / validation /
   test split used verbatim: {metrics['splits'][0]['studies']} / {metrics['splits'][1]['studies']} /
   {metrics['splits'][2]['studies']} studies. Real, public, de-identified, CC BY 4.0.
2. **Model** — a deliberately small 4-block CNN ({metrics['parameters']:,} parameters), trained on
   CPU for {metrics['epochs']} epochs with class-weighted BCE, light flip/shift augmentation, and
   epoch selection by validation ROC-AUC (best {metrics['best_val_roc_auc']}).
3. **Calibration** — temperature scaling fitted on validation (T = {metrics['temperature']}).
   The queue is ordered by these probabilities, so their reliability is part of the product.
4. **Triage cut-points** — chosen on validation against operational targets, never on test.
5. **Evaluation** — the test split is scored once, with everything frozen.
"""
    )

    st.subheader("Honest limits")
    st.markdown(
        f"""
- **This is pediatric data at 64×64.** MedMNIST downsamples aggressively; real chest
  radiographs are ~2000×2000 and adult chests look nothing like these. Nothing here
  transfers to an adult ED worklist.
- **One finding only.** The dataset labels pneumonia vs. normal. A real triage tool must
  reason about pneumothorax, effusion, tubes and lines, masses — the failure mode of a
  single-finding model is that it confidently de-prioritises a *different* emergency.
- **The STAT lane's operating point did not survive the split change** — a
  {BANDS.stat_precision_target:.0%} precision target on validation became
  {metrics['generalisation_gap']['stat_precision_at_operating_prevalence_test']*100:.0f}% on test.
  This is the single most important number in the project, and it is a property of
  thresholds in general, not a bug in this one.
- **{metrics['cleared_band_test']['missed_pneumonia']} true pneumonia study(ies) still landed
  in the de-prioritised lane on test** ({metrics['cleared_band_test']['miss_rate_of_all_pneumonia']*100:.1f}%
  of all pneumonia), inside the ≤{1-BANDS.clear_sensitivity_target:.0%} target — but "inside the
  target" still means real studies pushed to the back of a real list.
- **The dataset is {metrics['splits'][0]['prevalence']*100:.0f}% pneumonia.** That is a curation
  artifact, not epidemiology. Precision measured on it is flattering, which is why every
  precision figure here is also reported re-expressed at
  {BANDS.operating_prevalence:.0%} prevalence.
- **The simulator models a clean queue.** Fixed read time, no interruptions, no priors,
  no clinical context, no STAT requests from the ED. Real reading lists are messier and
  the benefit would be smaller.
- **The comparison baseline is random arrival order.** Real departments already triage
  informally (an ED order gets read before an outpatient one), so a share of this
  simulated gain is already being captured today without any model.
"""
    )
    st.warning(DISCLAIMER)

    with st.expander("Full metrics JSON"):
        st.json(metrics)
