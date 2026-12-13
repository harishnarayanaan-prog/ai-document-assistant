"""Tests for the hand-written corpus retrieval evaluation (Hit@k and MRR)."""

from app.eval.evaluate import run_hard_retrieval_evaluation, run_retrieval_evaluation


def test_retrieval_evaluation_metrics() -> None:
    report = run_retrieval_evaluation(top_k_max=5)
    assert report["embedding_provider"] == "hashing"
    assert report["llm_mode_label"] == "extractive, no LLM"
    assert report["num_queries"] == 8
    assert report["corpus_documents"] == 4
    assert 0.0 <= report["hit_at_1"] <= report["hit_at_3"] <= report["hit_at_5"] <= 1.0
    assert 0.0 <= report["mrr"] <= 1.0
    assert report["hit_at_3"] >= 0.75


def test_hard_retrieval_evaluation_metrics() -> None:
    report = run_hard_retrieval_evaluation(top_k_max=5)
    assert report["dataset"] == "synthetic"
    assert report["embedding_provider"] == "hashing"
    assert report["llm_mode_label"] == "extractive, no LLM"
    assert report["num_queries"] == 24
    assert report["answerable_queries"] == 18
    assert report["unanswerable_queries"] == 6
    assert 0.0 <= report["hit_at_1"] <= report["hit_at_3"] <= report["hit_at_5"] <= 1.0
    assert 0.0 <= report["mrr"] <= 1.0
    assert 0.0 <= report["refusal_rate"] <= 1.0
