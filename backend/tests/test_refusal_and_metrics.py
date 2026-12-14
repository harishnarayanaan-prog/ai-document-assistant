"""Tests for refusal rule calibration and evaluation metric math."""

from __future__ import annotations

import pytest

from app.eval.evaluate import (
    compute_retrieval_metrics,
    run_final_retrieval_evaluation,
)
from app.services.rag import should_refuse_scores


@pytest.mark.parametrize(
    "scores,sim_thr,margin_thr,expected",
    [
        pytest.param([], 0.04, 0.0, True, id="empty_scores"),
        pytest.param([0.03, 0.01], 0.04, 0.0, True, id="below_sim_threshold"),
        pytest.param([0.05, 0.01], 0.04, 0.0, False, id="above_sim_threshold"),
        pytest.param([0.10, 0.095], 0.04, 0.02, True, id="margin_too_small"),
        pytest.param([0.10, 0.05], 0.04, 0.02, False, id="margin_sufficient"),
    ],
)
def test_should_refuse_scores(
    scores: list[float], sim_thr: float, margin_thr: float, expected: bool
) -> None:
    assert (
        should_refuse_scores(scores, similarity_threshold=sim_thr, margin_threshold=margin_thr)
        is expected
    )


@pytest.mark.parametrize(
    "ranks,ans_ref,unans_ref,exp_h1,exp_h3,exp_h5,exp_mrr,exp_ref,exp_fref",
    [
        pytest.param(
            [1, 2, None, 4],
            [False, False, True, False],
            [True, False],
            0.25,
            0.5,
            0.75,
            0.4375,
            0.5,
            0.25,
            id="mixed_ranks_and_refusals",
        ),
        pytest.param(
            [1, 1],
            [False, False],
            [True, True],
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            0.0,
            id="perfect_metrics",
        ),
    ],
)
def test_compute_retrieval_metrics_math(
    ranks: list[int | None],
    ans_ref: list[bool],
    unans_ref: list[bool],
    exp_h1: float,
    exp_h3: float,
    exp_h5: float,
    exp_mrr: float,
    exp_ref: float,
    exp_fref: float,
) -> None:
    m = compute_retrieval_metrics(
        ranks, answerable_refused=ans_ref, unanswerable_refused=unans_ref
    )
    assert m["hit_at_1"] == exp_h1
    assert m["hit_at_3"] == exp_h3
    assert m["hit_at_5"] == exp_h5
    assert m["mrr"] == exp_mrr
    assert m["refusal_rate"] == exp_ref
    assert m["false_refusal_rate"] == exp_fref
    assert m["mrr_ci"][0] <= m["mrr"] <= m["mrr_ci"][1]


def test_final_eval_set_loads_and_is_deterministic() -> None:
    r1 = run_final_retrieval_evaluation()
    r2 = run_final_retrieval_evaluation()
    assert r1["corpus_documents"] == 10
    assert r1["num_queries"] == 30
    assert r1["hit_at_1"] == r2["hit_at_1"]
    assert r1["false_refusal_rate"] == r2["false_refusal_rate"]
