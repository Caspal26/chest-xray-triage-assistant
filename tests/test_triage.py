"""
Behavioural tests for the triage layer.

These test the logic that turns a probability into an operational decision —
the part a reviewer would actually want proof of. They do not need the
trained model, so they run in under a second.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.triage import (
    BAND_ORDER,
    CLEARED,
    ROUTINE,
    STAT,
    Bands,
    band_report,
    choose_bands,
    order_ai,
    order_fifo,
    order_oracle,
    precision_at_prevalence,
    simulate_worklist,
    _completion_minutes,
)


@pytest.fixture
def separable():
    """A well-separated toy validation set: 40 negatives low, 60 positives high."""
    rng = np.random.default_rng(0)
    p = np.concatenate([rng.uniform(0.00, 0.20, 40), rng.uniform(0.70, 1.00, 60)])
    y = np.concatenate([np.zeros(40, int), np.ones(60, int)])
    return p, y


# --------------------------------------------------------------------------
# Band selection
# --------------------------------------------------------------------------


def test_cutpoints_are_ordered(separable):
    p, y = separable
    b = choose_bands(p, y)
    assert 0.0 <= b.t_clear <= b.t_stat <= 1.0


def test_stat_band_meets_its_precision_target_on_the_data_it_was_fitted_on(separable):
    p, y = separable
    b = choose_bands(p, y, stat_precision_target=0.90, operating_prevalence=0.20)
    flagged = p >= b.t_stat
    assert flagged.sum() > 0
    sens = (y[flagged] == 1).sum() / y.sum()
    spec = 1 - (y[flagged] == 0).sum() / (y == 0).sum()
    assert precision_at_prevalence(sens, spec, 0.20) >= 0.90


def test_precision_at_prevalence_reduces_to_empirical_precision_at_the_sample_rate(separable):
    """The correction must be a no-op when the operating rate is the sample rate."""
    p, y = separable
    flagged = p >= 0.5
    sens = (y[flagged] == 1).sum() / y.sum()
    spec = 1 - (y[flagged] == 0).sum() / (y == 0).sum()
    empirical = y[flagged].mean()
    assert precision_at_prevalence(sens, spec, y.mean()) == pytest.approx(empirical, abs=1e-9)


def test_lower_operating_prevalence_demands_a_higher_stat_cutpoint(separable):
    """The whole point of the correction: rarer disease -> stricter bar."""
    p, y = separable
    rare = choose_bands(p, y, stat_precision_target=0.90, operating_prevalence=0.05)
    common = choose_bands(p, y, stat_precision_target=0.90, operating_prevalence=0.60)
    assert rare.t_stat >= common.t_stat


def test_precision_at_prevalence_is_monotone_in_prevalence():
    vals = [precision_at_prevalence(0.9, 0.9, pi) for pi in (0.01, 0.1, 0.3, 0.6, 0.9)]
    assert vals == sorted(vals)


def test_cleared_band_meets_its_sensitivity_target(separable):
    p, y = separable
    b = choose_bands(p, y, clear_sensitivity_target=0.98)
    retained = (y[p >= b.t_clear] == 1).sum() / y.sum()
    assert retained >= 0.98


def test_stricter_precision_target_never_lowers_the_stat_cutpoint(separable):
    p, y = separable
    lax = choose_bands(p, y, stat_precision_target=0.60)
    strict = choose_bands(p, y, stat_precision_target=0.99)
    assert strict.t_stat >= lax.t_stat


def test_assign_produces_only_known_bands_and_respects_cutpoints():
    b = Bands(
        t_stat=0.8, t_clear=0.2, stat_precision_target=0.9,
        clear_sensitivity_target=0.98, operating_prevalence=0.20,
    )
    p = np.array([0.05, 0.2, 0.5, 0.79, 0.8, 0.99])
    got = b.assign(p)
    assert set(got).issubset(set(BAND_ORDER))
    assert list(got) == [CLEARED, ROUTINE, ROUTINE, ROUTINE, STAT, STAT]


def test_mismatched_shapes_raise():
    with pytest.raises(ValueError):
        choose_bands(np.zeros(5), np.zeros(4))


def test_band_report_accounts_for_every_study(separable):
    p, y = separable
    b = choose_bands(p, y)
    rows = band_report(p, y, b)
    assert sum(r["studies"] for r in rows) == len(p)
    assert sum(r["true_pneumonia"] for r in rows) == int(y.sum())


# --------------------------------------------------------------------------
# Queue mechanics
# --------------------------------------------------------------------------


def test_completion_minutes_respects_parallel_readers():
    m = _completion_minutes(6, minutes_per_study=5.0, n_radiologists=2)
    assert list(m) == [5.0, 5.0, 10.0, 10.0, 15.0, 15.0]


def test_completion_minutes_rejects_zero_readers():
    with pytest.raises(ValueError):
        _completion_minutes(4, 5.0, 0)


def test_every_order_is_a_permutation(separable):
    p, y = separable
    b = choose_bands(p, y)
    arrival = order_fifo(len(p), np.random.default_rng(1))
    for order in (arrival, order_ai(p, arrival, b), order_oracle(y, arrival)):
        assert sorted(order.tolist()) == list(range(len(p)))


def test_ai_order_puts_stat_band_first(separable):
    p, y = separable
    b = choose_bands(p, y)
    arrival = order_fifo(len(p), np.random.default_rng(2))
    order = order_ai(p, arrival, b)
    bands_in_order = b.assign(p)[order]
    ranks = [BAND_ORDER.index(x) for x in bands_in_order]
    assert ranks == sorted(ranks), "bands must appear in priority order"


def test_ai_order_is_descending_by_probability_within_the_stat_band(separable):
    p, y = separable
    b = choose_bands(p, y)
    arrival = order_fifo(len(p), np.random.default_rng(3))
    order = order_ai(p, arrival, b)
    stat_probs = p[order][b.assign(p)[order] == STAT]
    assert np.all(np.diff(stat_probs) <= 1e-12)


# --------------------------------------------------------------------------
# Simulation
# --------------------------------------------------------------------------


def test_ai_beats_fifo_and_oracle_beats_ai_on_separable_data(separable):
    p, y = separable
    b = choose_bands(p, y)
    sim = simulate_worklist(p, y, b, minutes_per_study=4.0, n_radiologists=2, seed=7)
    r = sim["results"]
    fifo = r["FIFO (no AI)"]["median_wait_positive_min"]
    ai = r["AI-prioritised"]["median_wait_positive_min"]
    oracle = r["Perfect oracle"]["median_wait_positive_min"]
    assert oracle <= ai < fifo


def test_simulation_is_deterministic_for_a_given_seed(separable):
    p, y = separable
    b = choose_bands(p, y)
    a = simulate_worklist(p, y, b, seed=11)
    c = simulate_worklist(p, y, b, seed=11)
    assert a["median_wait_reduction_min"] == c["median_wait_reduction_min"]


def test_session_length_is_unchanged_by_ordering(separable):
    """Triage reorders the list; it does not create reading capacity."""
    p, y = separable
    b = choose_bands(p, y)
    sim = simulate_worklist(p, y, b, minutes_per_study=4.0, n_radiologists=2, seed=5)
    for res in sim["results"].values():
        assert res["_wait"].max() == sim["session_length_min"]


def test_random_probabilities_give_no_real_benefit():
    """A model with no signal must not produce a triage win."""
    rng = np.random.default_rng(4)
    y = (rng.random(400) < 0.3).astype(int)
    p = rng.random(400)  # pure noise, unrelated to y
    b = choose_bands(p, y, stat_precision_target=0.30, clear_sensitivity_target=0.98)
    sim = simulate_worklist(p, y, b, seed=9)
    assert abs(sim["median_wait_reduction_pct"]) < 0.25
