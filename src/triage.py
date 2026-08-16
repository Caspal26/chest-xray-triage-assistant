"""
The triage layer — what actually makes this a *triage assistant* rather than
another image classifier.

Two ideas live here:

1. **Three-band routing with an explicit uncertain band.** A CXR triage tool
   does not answer "pneumonia yes/no". It answers "does this study need to
   jump the reading queue, wait its turn, or can it safely sit at the back?".
   The two cut-points are picked on the VALIDATION split against operational
   targets (STAT band must be precise enough that radiologists trust it;
   the de-prioritised band must be safe enough that we rarely bury a positive)
   and are then applied unchanged to the held-out test split.

2. **A reading-queue simulator.** The clinical benefit of triage is not
   accuracy, it is *time-to-read for the studies that matter*. We simulate a
   worklist being cleared at a fixed radiologist throughput and measure how
   long positive studies wait under first-in-first-out versus AI-ordered
   reading, using the model's REAL held-out probabilities.

Everything here is deterministic given a seed.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

STAT = "STAT — read first"
ROUTINE = "ROUTINE — normal queue"
CLEARED = "DE-PRIORITISED — read last"
BAND_ORDER = [STAT, ROUTINE, CLEARED]


def precision_at_prevalence(sensitivity: float, specificity: float, prevalence: float) -> float:
    """Positive predictive value a test would have at a *different* prevalence.

    This matters more than it looks. PneumoniaMNIST is a curated research set
    that is 74% pneumonia; a real chest-radiograph reading list is nowhere near
    that. Precision measured at 74% prevalence is flattering and a STAT
    cut-point tuned against it collapses the moment it meets a normal worklist,
    because PPV depends on prevalence but sensitivity and specificity do not.
    So we hold Se/Sp from the data and re-express precision at the prevalence
    the tool would actually operate at.
    """
    num = prevalence * sensitivity
    den = num + (1.0 - prevalence) * (1.0 - specificity)
    return float(num / den) if den > 0 else 0.0


@dataclass(frozen=True)
class Bands:
    """Two cut-points defining the three routing bands."""

    t_stat: float
    t_clear: float
    stat_precision_target: float
    clear_sensitivity_target: float
    operating_prevalence: float = 0.20

    def assign(self, probs: np.ndarray) -> np.ndarray:
        p = np.asarray(probs, dtype=float)
        out = np.full(p.shape, ROUTINE, dtype=object)
        out[p >= self.t_stat] = STAT
        out[p < self.t_clear] = CLEARED
        return out

    def to_dict(self) -> dict:
        return asdict(self)


def choose_bands(
    p_val: np.ndarray,
    y_val: np.ndarray,
    stat_precision_target: float = 0.90,
    clear_sensitivity_target: float = 0.98,
    operating_prevalence: float = 0.20,
) -> Bands:
    """Pick both cut-points on validation data only.

    t_stat  = the LOWEST threshold whose precision *at the operating
              prevalence* still meets the target, so the STAT lane is as
              inclusive as it can be while staying trustworthy on a real list.
    t_clear = the HIGHEST threshold that still retains the target sensitivity,
              so the de-prioritised lane is as large as it can be while rarely
              burying a true positive. Sensitivity does not depend on
              prevalence, so this cut-point needs no correction.
    """
    p = np.asarray(p_val, dtype=float)
    y = np.asarray(y_val).astype(int)
    if p.shape != y.shape:
        raise ValueError("p_val and y_val must have the same shape")
    n_pos = max(int(y.sum()), 1)
    n_neg = max(int((y == 0).sum()), 1)
    cands = np.unique(np.concatenate([[0.0], p, [1.0]]))

    t_stat = 1.0
    for t in cands:  # ascending -> first hit is the lowest qualifying threshold
        flagged = p >= t
        if not flagged.any():
            continue
        sens = float((y[flagged] == 1).sum()) / n_pos
        spec = 1.0 - float((y[flagged] == 0).sum()) / n_neg
        if precision_at_prevalence(sens, spec, operating_prevalence) >= stat_precision_target:
            t_stat = float(t)
            break

    t_clear = 0.0
    for t in cands[::-1]:  # descending -> first hit is the highest qualifying
        sens = float((y[p >= t] == 1).sum()) / n_pos
        if sens >= clear_sensitivity_target:
            t_clear = float(t)
            break

    t_clear = min(t_clear, t_stat)
    return Bands(
        t_stat=t_stat,
        t_clear=t_clear,
        stat_precision_target=stat_precision_target,
        clear_sensitivity_target=clear_sensitivity_target,
        operating_prevalence=operating_prevalence,
    )


def band_report(probs: np.ndarray, labels: np.ndarray, bands: Bands) -> list[dict]:
    """Per-band composition: how many studies, how many are truly positive."""
    p = np.asarray(probs, dtype=float)
    y = np.asarray(labels).astype(int)
    assigned = bands.assign(p)
    total_pos = max(int(y.sum()), 1)
    rows = []
    for band in BAND_ORDER:
        m = assigned == band
        n = int(m.sum())
        pos = int(y[m].sum()) if n else 0
        rows.append(
            {
                "band": band,
                "studies": n,
                "share_of_worklist": round(n / len(p), 4) if len(p) else 0.0,
                "true_pneumonia": pos,
                "pneumonia_rate_in_band": round(pos / n, 4) if n else 0.0,
                "share_of_all_pneumonia": round(pos / total_pos, 4),
            }
        )
    return rows


# --------------------------------------------------------------------------
# Reading-queue simulation
# --------------------------------------------------------------------------


def _completion_minutes(n: int, minutes_per_study: float, n_radiologists: int) -> np.ndarray:
    """Minute at which the study in each queue position is finished.

    `n_radiologists` readers work the list in parallel, each taking
    `minutes_per_study`, so position i finishes at (i // k + 1) * m.
    """
    if n_radiologists < 1:
        raise ValueError("n_radiologists must be >= 1")
    pos = np.arange(n)
    return ((pos // n_radiologists) + 1) * float(minutes_per_study)


def order_fifo(n: int, rng: np.random.Generator) -> np.ndarray:
    """Arrival order — independent of the label, so it is a fair baseline."""
    return rng.permutation(n)


def order_ai(probs: np.ndarray, arrival: np.ndarray, bands: Bands) -> np.ndarray:
    """Band-first, then most-suspicious-first, ties broken by arrival order.

    Ordering inside bands rather than a single global sort is what a real
    deployment does: the STAT bucket is worked first, the rest of the list
    keeps its normal shape.
    """
    p = np.asarray(probs, dtype=float)
    assigned = bands.assign(p)
    rank = {band: i for i, band in enumerate(BAND_ORDER)}
    band_rank = np.array([rank[b] for b in assigned])
    arrival_pos = np.empty(len(p), dtype=int)
    arrival_pos[arrival] = np.arange(len(p))
    keys = np.lexsort((arrival_pos, -p, band_rank))
    return keys


def order_oracle(labels: np.ndarray, arrival: np.ndarray) -> np.ndarray:
    """Upper bound: a perfect oracle reads every true positive first."""
    y = np.asarray(labels).astype(int)
    arrival_pos = np.empty(len(y), dtype=int)
    arrival_pos[arrival] = np.arange(len(y))
    return np.lexsort((arrival_pos, -y))


def _metrics(order: np.ndarray, labels: np.ndarray, minutes: np.ndarray) -> dict:
    y = np.asarray(labels).astype(int)
    wait = np.empty(len(y), dtype=float)
    wait[order] = minutes
    pos_wait = wait[y == 1]
    return {
        "median_wait_positive_min": float(np.median(pos_wait)),
        "mean_wait_positive_min": float(pos_wait.mean()),
        "p90_wait_positive_min": float(np.percentile(pos_wait, 90)),
        "last_positive_read_min": float(pos_wait.max()),
        "positives_read_within_60min": float((pos_wait <= 60).mean()),
        "median_wait_negative_min": float(np.median(wait[y == 0])),
        "_wait": wait,
    }


def simulate_worklist(
    probs: np.ndarray,
    labels: np.ndarray,
    bands: Bands,
    minutes_per_study: float = 4.0,
    n_radiologists: int = 2,
    seed: int = 7,
) -> dict:
    """Clear one worklist three ways and compare time-to-read for positives.

    The probabilities passed in are the model's real held-out predictions, so
    the simulated benefit already carries the model's real error rate.
    """
    p = np.asarray(probs, dtype=float)
    y = np.asarray(labels).astype(int)
    n = len(p)
    rng = np.random.default_rng(seed)
    minutes = _completion_minutes(n, minutes_per_study, n_radiologists)

    arrival = order_fifo(n, rng)
    orders = {
        "FIFO (no AI)": arrival,
        "AI-prioritised": order_ai(p, arrival, bands),
        "Perfect oracle": order_oracle(y, arrival),
    }
    results = {name: _metrics(o, y, minutes) for name, o in orders.items()}

    base = results["FIFO (no AI)"]["median_wait_positive_min"]
    ai = results["AI-prioritised"]["median_wait_positive_min"]
    return {
        "n_studies": n,
        "prevalence": float(y.mean()),
        "minutes_per_study": float(minutes_per_study),
        "n_radiologists": int(n_radiologists),
        "session_length_min": float(minutes.max()),
        "results": results,
        "median_wait_reduction_min": float(base - ai),
        "median_wait_reduction_pct": float((base - ai) / base) if base else 0.0,
    }
