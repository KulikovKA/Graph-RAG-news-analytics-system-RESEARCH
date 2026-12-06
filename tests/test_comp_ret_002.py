import asyncio
import logging
import math
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
COMPARISON = ROOT.parent / "Graph-RAG-RESEARCH-comparison" / "src"


@pytest.fixture(scope="module")
def modules():
    pytest.importorskip("ragas")
    if not COMPARISON.is_dir():
        pytest.skip("Отсутствует локальная инфраструктура COMP-RET-001")
    import cgraph

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv("RAGAS_DO_NOT_TRACK", "true")
        monkeypatch.syspath_prepend(str(SCRIPTS))
        monkeypatch.setattr(cgraph, "__path__", [*cgraph.__path__, str(COMPARISON / "cgraph")])
        import comp_ret_002_metrics
        import comp_ret_002_report
        import run_comp_ret_002

        yield comp_ret_002_metrics, comp_ret_002_report, run_comp_ret_002


def test_document_metrics(modules):
    metrics, _, _ = modules
    gold = dict(document_ids=["a", "b"], qrels={"a": 1, "b": 1})
    result = metrics.document_scores(["x", "a", "b"], gold, 3)
    assert result["precision"] == pytest.approx(2 / 3)
    assert result["recall"] == 1
    assert result["f1"] == pytest.approx(0.8)
    assert result["map"] == pytest.approx((1 / 2 + 2 / 3) / 2)
    assert result["mrr"] == 0.5
    assert result["ndcg"] == pytest.approx((1 / math.log2(3) + 1 / 2) / (1 + 1 / math.log2(3)))
    assert (result["hit_rate"], result["all_required"]) == (1, 1)
    assert metrics.document_scores(["x", "a", "b"], gold, 1)["all_required"] == 0
    assert metrics.document_scores([], gold, 5)["f1"] == 0


def test_memory_recovery_does_not_clear_peak_rss_limit(modules, monkeypatch, tmp_path):
    import psutil

    _, _, runner = modules
    gib = 1024**3
    available = SimpleNamespace(available=int(0.82 * gib))
    process = SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=gib))
    monkeypatch.setattr(psutil, "virtual_memory", lambda: available)
    monkeypatch.setattr(psutil, "Process", lambda: process)

    with runner.watch_memory(12 * gib, tmp_path) as (_, check, _):
        with pytest.raises(MemoryError):
            check()
        available.available = 2 * gib
        check()
        process.memory_info = lambda: SimpleNamespace(rss=13 * gib)
        with pytest.raises(MemoryError):
            check()
        process.memory_info = lambda: SimpleNamespace(rss=gib)
        with pytest.raises(MemoryError):
            check()


def test_resume_accepts_only_the_published_previous_runner(modules):
    _, _, runner = modules
    saved_code = {"run_comp_ret_002.py": runner.PREVIOUS_RUNNER_SHA256,
                  "comp_ret_002_metrics.py": "metrics", "comp_ret_002_report.py": "report"}
    saved = dict(schema="comp-ret-002-v1", code=saved_code, graph_sha256="graph")
    current = dict(saved, code=dict(saved_code, **{"run_comp_ret_002.py": "current"}))
    assert runner.resume_manifest(saved, current) is saved
    assert runner.resume_manifest(current, current) is current
    for changed in (
        dict(saved, graph_sha256="different"),
        dict(saved, code=dict(saved_code, **{"comp_ret_002_metrics.py": "different"})),
        dict(saved, code=dict(saved_code, **{"run_comp_ret_002.py": "unknown"})),
    ):
        with pytest.raises(ValueError, match="Checkpoint"):
            runner.resume_manifest(changed, current)


def test_only_empty_context_warning_is_hidden(modules, caplog):
    metrics, _, runner = modules
    gold = dict(document_ids=["a"], evidence_provenance=[{"quote": "reference"}])
    logger = logging.getLogger("ragas.metrics._context_precision")
    with runner.quiet_empty_context_warning():
        scores, unavailable = asyncio.run(metrics.RagasScorers().score([], gold))
        logger.warning("Other context precision warning")
    assert scores["id_based_context_precision"] is None
    assert "id_based_context_precision" in unavailable
    assert caplog.messages == ["Other context precision warning"]


def test_evidence_unicode_full_containment_and_step_order(modules):
    metrics, _, _ = modules
    source = "🧬ё alpha"
    evidence = [
        dict(document_id="a", start=1, end=3, text_sha256="hash", quote=source[1:3]),
        dict(document_id="b", start=3, end=9, text_sha256="hash", quote=source[3:9]),
    ]
    assert evidence[0]["quote"] == "ё"
    windows = [
        dict(document_id="a", start=0, end=3, text_sha256="hash"),
        dict(document_id="b", start=0, end=8, text_sha256="hash"),
        dict(document_id="b", start=0, end=9, text_sha256="different"),
    ]
    assert metrics.exact_evidence(windows, evidence) == dict(
        evidence_recall=0.5, all_required_evidence=0.0, evidence_step_1=1.0, evidence_step_2=0.0)
    windows[-1]["text_sha256"] = "hash"
    assert metrics.exact_evidence(windows, evidence)["all_required_evidence"] == 1


def test_ragas_public_scorers_and_empty_policy(modules):
    metrics, _, _ = modules
    scorer = metrics.RagasScorers()
    gold = dict(document_ids=["a", "b"], evidence_provenance=[
        {"quote": "identical sentence"}, {"quote": "zero"}])
    windows = [dict(document_id="x", text="QQQQQ"), dict(document_id="a", text="identical sentence")]
    output, unavailable = asyncio.run(scorer.score(windows, gold))
    assert not unavailable
    assert output == pytest.approx({
        "id_based_context_precision": 0.5, "id_based_context_recall": 0.5,
        "non_llm_context_precision_with_reference": 0.5, "non_llm_context_recall": 0.5,
    })
    assert all(type(metric).__module__.startswith("ragas.metrics.") for metric in scorer.metrics)
    output, unavailable = asyncio.run(scorer.score([], gold))
    assert output["id_based_context_precision"] is None
    assert output["non_llm_context_recall"] is None
    assert set(unavailable) == {"id_based_context_precision", "non_llm_context_recall"}
    assert output["id_based_context_recall"] == output["non_llm_context_precision_with_reference"] == 0


def test_paired_bootstrap_matches_ids_and_ignores_undefined(modules):
    _, report, _ = modules
    left = {"b": {"score": 0.7, "missing": 1}, "a": {"score": 0.8, "missing": None}}
    right = {"a": {"score": 0.6, "missing": 1}, "b": {"score": 0.5, "missing": None}}
    missing, score = report.paired_intervals(left, right, 100, 7)
    assert missing == dict(metric="missing", n=0, delta=None, low=None, high=None)
    assert score["n"] == 2
    assert [score["delta"], score["low"], score["high"]] == pytest.approx([0.2] * 3)
    with pytest.raises(ValueError, match="question IDs"):
        list(report.paired_intervals(left, {"c": right["a"]}, 100, 7))


def test_smoke_is_stratified_and_repeatable(modules):
    _, _, runner = modules
    data = [dict(question_id=f"{category}/{number:02}", question_type=category,
                 evidence_provenance=[{}] * (3 if category == "multi_hop_abstract" and number == 0 else 1))
            for category in runner.COUNTS for number in range(10)]
    selected = runner.sample_questions(data, True)
    assert selected == runner.sample_questions(data, True)
    assert len(selected) == 9
    assert {row["question_type"] for row in selected} == runner.COUNTS.keys()
    assert all(sum(row["question_type"] == category for row in selected) == 3 for category in runner.COUNTS)
    assert sum(len(row["evidence_provenance"]) == 3 for row in selected) == 1


def test_network_guard_blocks_dns_and_nonlocal_connections():
    code = """
import socket
from run_comp_ret_002 import block_external_network
blocked = block_external_network()
for operation in (lambda: socket.getaddrinfo('api.openai.com', 443),
                  lambda: socket.getaddrinfo('api.groq.com', 443),
                  lambda: socket.getaddrinfo('openrouter.ai', 443),
                  lambda: socket.create_connection(('192.0.2.1', 443))):
    try:
        operation()
    except OSError as exc:
        assert 'blocks external' in str(exc)
    else:
        raise AssertionError('Network call was not blocked')
assert len(blocked) == 4
assert socket.getaddrinfo('127.0.0.1', 443)
"""
    env = dict(os.environ, PYTHONPATH=str(SCRIPTS))
    subprocess.run([sys.executable, "-c", code], env=env, check=True, timeout=20)
