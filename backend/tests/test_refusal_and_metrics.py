"""Tests for refusal rule calibration and evaluation metric math."""

from __future__ import annotations

import pytest

from app.eval.evaluate import (
    compute_auroc,
    compute_retrieval_metrics,
    load_final_v3_eval_set,
    query_term_coverage,
    run_final_retrieval_evaluation,
    run_refusal_study,
    wilson_ci,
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


@pytest.mark.parametrize(
    "k,n,expected_lo,expected_hi",
    [
        pytest.param(0, 20, 0.0, 0.1611, id="zero_of_twenty"),
        pytest.param(20, 20, 0.8389, 1.0, id="twenty_of_twenty"),
        pytest.param(7, 10, 0.3968, 0.8922, id="seven_of_ten"),
        pytest.param(1, 21, 0.0085, 0.2267, id="one_of_twentyone"),
        pytest.param(3, 15, 0.0705, 0.4519, id="three_of_fifteen"),
    ],
)
def test_wilson_ci_known_values(k: int, n: int, expected_lo: float, expected_hi: float) -> None:
    lo, hi = wilson_ci(k, n)
    assert lo == pytest.approx(expected_lo, abs=1e-4)
    assert hi == pytest.approx(expected_hi, abs=1e-4)


@pytest.mark.parametrize(
    "labels,scores,expected_auc",
    [
        pytest.param([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1], 1.0, id="perfect_separation"),
        pytest.param([1, 1, 0, 0], [0.1, 0.2, 0.8, 0.9], 0.0, id="inverted_separation"),
        pytest.param([1, 0, 1, 0], [0.5, 0.5, 0.5, 0.5], 0.5, id="all_tied"),
    ],
)
def test_compute_auroc(labels: list[int], scores: list[float], expected_auc: float) -> None:
    assert compute_auroc(labels, scores) == expected_auc


@pytest.mark.parametrize(
    "question,chunk,expected",
    [
        pytest.param("How does nitric acid adjust pH?", "Dosing uses diluted nitric acid.", 0.5, id="partial_overlap"),
        pytest.param("What is the ticket fare?", "Trains run every 4 minutes.", 0.0, id="no_overlap"),
    ],
)
def test_query_term_coverage(question: str, chunk: str, expected: float) -> None:
    assert query_term_coverage(question, chunk) == pytest.approx(expected, abs=1e-4)


def test_final_v3_loads_10_docs_and_30_queries() -> None:
    corpus, queries = load_final_v3_eval_set()
    assert len(corpus) == 10
    assert len(queries) == 30
    assert sum(1 for q in queries if not q.is_unanswerable) == 15
    assert sum(1 for q in queries if q.is_unanswerable) == 15


def test_run_refusal_study_deterministic() -> None:
    s1 = run_refusal_study()
    assert s1["dev_counts"] == {"answerable": 38, "unanswerable": 16}
    assert s1["final_v3_counts"] == {"answerable": 15, "unanswerable": 15}
    assert 0.0 <= s1["final_v3_aurocs"]["combined_logreg"] <= 1.0
    assert s1["final_v3_selected_metrics"]["refusal_rate_ci"][0] < s1["final_v3_selected_metrics"]["refusal_rate_ci"][1]
