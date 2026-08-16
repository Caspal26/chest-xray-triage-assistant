# 🫁 Chest X-Ray Triage Assistant

**Reading-queue prioritisation for chest radiographs.** Project #8 in the
AI-in-Healthcare daily build series.

> ## ⚠️ Not a medical device
> This is an educational demonstration built on a public, de-identified research
> dataset. It does **not** diagnose pneumonia or anything else, it has not been
> clinically validated, and it must never be used in the care of a patient.
> Every study still requires a full read by a qualified radiologist.

---

## The problem

A radiology reading list is normally worked first-in-first-out. A radiograph with
a dense consolidation can sit behind forty normal films purely because it arrived
later. Triage does not try to replace the read — **it changes the order of the list.**

So the question this project asks is not "how accurate is the model?" but
**"how long does a study that matters wait?"**

## What it does

Every incoming chest radiograph is scored and routed into one of three lanes:

| Lane | Meaning | Tuned for |
|---|---|---|
| **STAT — read first** | High-confidence suspicious; jumps the queue | **Precision** — so the lane stays trustworthy |
| **ROUTINE — normal queue** | Model is not confident either way; human decides | Neither — this is the abstention band |
| **DE-PRIORITISED — read last** | Confidently unremarkable; moves to the back | **Sensitivity** — so a true positive is rarely buried |

Both cut-points are chosen on the **validation** split against those operational
targets, then applied unchanged to the held-out test split.

## Data

**PneumoniaMNIST (MedMNIST v2), 64×64 grayscale** — a repackaging of the pediatric
chest X-ray collection of Kermany et al. (2018), Guangzhou Women and Children's
Medical Center. Public, de-identified, CC BY 4.0. Downloaded automatically on first
run (~21 MB).

The official split is used verbatim, so there is no possibility of split leakage:

| Split | Studies | Normal | Pneumonia | Prevalence |
|---|---|---|---|---|
| train | 4,708 | 1,214 | 3,494 | 74.2% |
| val | 524 | 135 | 389 | 74.2% |
| test | 624 | 234 | 390 | 62.5% |

## Approach

1. **Model** — a deliberately small 4-block CNN (**97,521 parameters**, PyTorch CPU),
   14 epochs, class-weighted BCE, flip/shift augmentation, epoch chosen by validation
   ROC-AUC. The last conv block keeps an 8×8 map so **Grad-CAM** has something to
   localise with.
2. **Calibration** — temperature scaling fitted on validation (T = 1.042). The queue is
   ordered by these probabilities, so their reliability is part of the product, not a
   cosmetic extra.
3. **Prevalence-corrected cut-points** — PneumoniaMNIST is 74% pneumonia; a real reading
   list is not. Precision measured at 74% prevalence is flattering, and a threshold tuned
   against it collapses on a normal worklist. So sensitivity/specificity are held from the
   data and precision is re-expressed at a **20% operating prevalence** before the STAT
   cut-point is picked.
4. **Queue simulation** — one worklist is cleared three ways (FIFO, AI-ordered, perfect
   oracle) at a fixed reader throughput, using the model's **real held-out probabilities**,
   so the model's real errors are already inside the reported benefit.

## Results (honest, held-out test split)

### Classifier

| Metric | Value |
|---|---|
| ROC-AUC | **0.974** |
| PR-AUC | 0.983 |
| Brier | 0.068 |
| Accuracy @0.5 | 90.9% |
| Sensitivity @0.5 | 98.5% |
| Specificity @0.5 | 78.2% |
| Confusion @0.5 | TN 183 · FP 51 · FN 6 · TP 384 |

Best validation ROC-AUC during training was 0.995 — the drop to 0.974 on test is real
and expected; MedMNIST's test split is separately collected, not a slice of train.

### Triage lanes (cut-points from validation, applied to test)

| Lane | Studies | Share | True pneumonia | Rate in lane | Share of all pneumonia |
|---|---|---|---|---|---|
| STAT | 447 | 71.6% | 385 | 86.1% | **98.7%** |
| ROUTINE | 17 | 2.7% | 1 | 5.9% | 0.3% |
| DE-PRIORITISED | 160 | 25.6% | **4** | 2.5% | **1.0%** |

### Worklist simulation — the headline

250 held-out studies resampled to a realistic 20% prevalence, 2 radiologists, 4 min/read:

| Strategy | Median wait, pneumonia | 90th pct | Last pneumonia read | Read within 60 min | Median wait, normal |
|---|---|---|---|---|---|
| FIFO (no AI) | 250 min | 417 min | 476 min | 14% | 254 min |
| **AI-prioritised** | **60 min** | 113 min | 188 min | **52%** | 302 min |
| Perfect oracle | 52 min | 92 min | 100 min | 60% | 302 min |

**Median time-to-read for a pneumonia study falls 250 → 60 minutes (−76%)**, against an
oracle floor of 52 minutes — the model captures most of the benefit that is available at
all. Normal studies pay for it, waiting 254 → 302 min. Triage reorders the list; it does
not create reading capacity, and the session length is identical in all three strategies.

On the raw test split as one 624-study worklist (62.5% prevalence — unrealistically
positive-heavy), the same comparison gives 622 → 398 min, a smaller 36% reduction.

## The finding worth keeping: the operating point did not travel

The STAT cut-point was fitted on validation to hit **90% precision** at 20% prevalence.
It did exactly that on validation. On test it delivered **48.2%**.

| Measure | Validation | Test |
|---|---|---|
| STAT sensitivity | 97.7% | 98.7% |
| STAT specificity | **97.8%** | **73.5%** |
| STAT precision @20% prevalence | 91.7% | **48.2%** |
| Cut-point needed to hit the target | 0.3671 | **0.9971** |

Sensitivity barely moved. **Specificity is what collapsed**, and precision is far more
sensitive to the false-positive rate than to the hit rate. MedMNIST's validation split is
carved out of the same pool as train while the test split is separately collected, so this
is what a *distribution shift* does to a threshold — not finite-sample noise. Reaching the
target on test would have required a cut-point of 0.9971, and there was no way to know
that in advance.

Two practical lessons:

- **Sensitivity-based cut-points travelled; the precision-based one did not.** The
  de-prioritised lane was tuned for ≤2% missed pneumonia and delivered 1.0% on test.
- Any real deployment needs its operating point **re-fitted on site data and re-audited
  after go-live**, because the number that matters is the one measured after the shift.

## Honest limits

- **Pediatric data at 64×64.** Real chest radiographs are ~2000×2000 and adult chests look
  nothing like these. Nothing here transfers to an adult ED worklist.
- **One finding only.** The dataset labels pneumonia vs. normal. The dangerous failure mode
  of a single-finding triage model is confidently de-prioritising a *different* emergency —
  pneumothorax, effusion, a misplaced line.
- **4 true pneumonia studies still landed in the de-prioritised lane**, inside the target
  but still real studies pushed to the back of a real list.
- **The simulator models a clean queue** — fixed read time, no interruptions, no clinical
  context, no STAT requests from the ED.
- **The baseline is random arrival order.** Departments already triage informally, so some
  of this simulated gain is being captured today without any model.

## Running it

Double-click `run.bat`, or:

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m src.train
.venv/Scripts/python.exe -m streamlit run app.py --server.port 8508
```

Then open <http://localhost:8508>. Training downloads the data and takes about 80 seconds
on CPU; trained artifacts are committed, so the app runs without retraining.

Tests:

```bash
.venv/Scripts/python.exe -m pytest tests -q
```

**19 behavioural tests pass** — band-selection targets, the prevalence correction (including
that it reduces to empirical precision at the sample rate), queue-ordering invariants,
parallel-reader arithmetic, simulation determinism, and a negative control asserting that a
no-signal model produces no triage benefit.

## Layout

```
app.py                  Streamlit app (5 tabs)
src/data.py             MedMNIST download + official splits
src/model.py            SmallCXRNet CNN
src/train.py            training, calibration, cut-points, metrics
src/triage.py           band selection, prevalence correction, queue simulator
src/gradcam.py          Grad-CAM + overlay
tests/test_triage.py    19 behavioural tests
docs/index.html         standalone project documentation
artifacts/              trained model, predictions, metrics.json
```

---

*Educational demonstration only. Not a medical device. Not for clinical use.*
