import asyncio
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from calibration import ofat_evaluate
from calibration.ofat_plan import EXPERIMENTS, baseline, controls, plan_counts, selected_profiles, trials
from calibration.ofat_runner import checkpoint, configuration, question_metadata
from comp_ret_004_grid import ARCHITECTURES


def test_ofat_axes_are_independent_and_counts_exact():
    plan = plan_counts(EXPERIMENTS, ARCHITECTURES)
    assert (plan["logical_configurations"], plan["unique_configurations"],
            plan["question_configurations"]) == (128, 94, 28200)
    assert list(plan["experiments"].values()) == [9, 12, 12, 12, 9, 9, 12, 18, 12, 9, 8, 6]
    for experiment, spec in EXPERIMENTS.items():
        rows = trials(experiment, ARCHITECTURES)
        assert {item.method for item in rows} == set(spec.methods)
        for item in rows:
            control = baseline(item.method)
            assert item.profile.keys() == control.keys()
            assert item.profile[spec.axis] == item.value
            assert all(item.profile[field] == value for field, value in control.items() if field != spec.axis)
        assert {item.key for item in controls(spec.methods)} <= {item.key for item in rows}


def test_published_full_hybrid_anchor_and_profile_validation():
    assert baseline("full_hybrid_graph") == dict(method="full_hybrid_graph", top_k=20, budget=4096,
        cosine=0.8, initial_entities=10, bfs_depth=5, neighbors=50, edges=1000, candidates=200,
        paths=5, bm25_weight=2.0, graph_weight=0.5, dense_weight=1.0, rrf_k=60)
    assert baseline("graph")["initial_entities"] == 20
    example = Path(__file__).resolve().parents[1] / "scripts/calibration/selected_profiles.example.json"
    profiles = selected_profiles(json.loads(example.read_text(encoding="utf-8")))
    assert len(profiles) == 7
    assert sum(item.method == "full_hybrid_graph" for item in profiles) == 2
    assert configuration("final_validation", profiles)["baselines"] == {p.method: p.key for p in controls(ARCHITECTURES)}
    for invalid in ({"neighbors": 150}, {"top_k": True}, {"top_k": [20, 50]}, {"budget": 999}):
        with pytest.raises(ValueError):
            selected_profiles({"profiles": [{"name": "x", "architecture": "bm25", "parameters": invalid}]})
    row = {"name": "x", "architecture": "bm25", "parameters": {}}
    with pytest.raises(ValueError, match="Повтор"):
        selected_profiles({"profiles": [row, row | {"name": "X"}]})


def test_document_dependency_components_and_stage_losses():
    dataset = [
        {"question_id": qid, "document_ids": docs, "question_type": "multi_hop_specific",
         "evidence_provenance": [{"document_id": source}]}
        for qid, docs, source in (("a", ["d1"], "d1"), ("b", ["d2"], "d1"), ("c", ["d2"], "d3"),
                                  ("d", ["d4"], "d4"))
    ]
    meta = question_metadata(dataset)
    assert [meta[q]["component"] for q in "abcd"] == ["a", "a", "a", "d"]
    stages = {"bfs": ["d1", "d2"], "evidence": ["d1"], "ranking": ["d2"], "top_k": ["d2"]}
    assert ofat_evaluate.stage_quality(stages, ["d1", "d2"]) == [
        {"stage": "bfs", "recall": 1.0, "lost": None, "gained": None},
        {"stage": "evidence", "recall": 0.5, "lost": 1, "gained": 0},
        {"stage": "ranking", "recall": 0.5, "lost": 1, "gained": 1},
        {"stage": "top_k", "recall": 0.5, "lost": 0, "gained": 0},
    ]


def test_profile_cache_reuses_rank_and_identical_packed_scores(monkeypatch):
    data = {}
    cache = SimpleNamespace(get=lambda zone, key: data.get((zone, key)),
                            put=lambda zone, key, value: data.__setitem__((zone, key), value))
    calls = {"rank": 0, "pack": 0, "score": 0}
    window = {"document_id": "d", "text_sha256": "sha", "start": 2, "end": 5, "text": "ABC"}

    def rank(*args, **kwargs):
        calls["rank"] += 1
        return [([window], {"retrieval_seconds": 0.1, "reranking_seconds": 0.2, "rrf_seconds": 0.3})]

    class Evaluator:
        def __init__(self, runtime, gold):
            pass

        def rank_keys(self, windows):
            return tuple(row["document_id"] for row in windows)

        def packing(self, windows, keys, top, budget):
            calls["pack"] += 1
            return {"windows": windows, "tokens": 7}, 0.4

        async def score(self, windows, keys, top):
            calls["score"] += 1
            return {"recall": 1, "all_required": 1}, {}

    monkeypatch.setattr(ofat_evaluate, "QuestionEvaluator", Evaluator)
    runtime = SimpleNamespace(cache=cache, cache_identity="version",
                              prepare=lambda *_: SimpleNamespace(rankings=rank),
                              documents={"d": {"text_sha256": "sha", "text": "ё🙂ABC"}})
    gold = {"question": "q", "question_id": "q", "document_ids": ["d"], "qrels": {"d": 1},
            "evidence_provenance": [{"document_id": "d", "start": 2, "end": 5}]}
    first, second = trials("EXP-09", ("bm25",))
    top50 = trials("EXP-08", ("bm25",))[1]

    async def work():
        left = await ofat_evaluate.QuestionRun(runtime, gold, "metrics-v1").evaluate(first)
        right = await ofat_evaluate.QuestionRun(runtime, gold, "metrics-v1").evaluate(second)
        deeper = await ofat_evaluate.QuestionRun(runtime, gold, "metrics-v1").evaluate(top50)
        reused = await ofat_evaluate.QuestionRun(runtime, gold, "metrics-v1").evaluate(first)
        return left, right, deeper, reused

    left, right, deeper, reused = asyncio.run(work())
    assert calls == {"rank": 1, "pack": 2, "score": 2}
    assert not left["measurement"]["ranking_cache_hit"]
    assert right["measurement"]["ranking_cache_hit"] and right["measurement"]["metrics_cache_hit"]
    assert deeper["context_key"] == left["context_key"] and deeper["measurement"]["packing_cache_hit"]
    assert not deeper["measurement"]["metrics_cache_hit"]
    assert reused["measurement"]["profile_cache_hit"] and reused["timing"]["retrieval_wall_seconds"] is None
    assert left["metrics"]["latency_seconds"] == pytest.approx(0.6)
    assert left["metrics"]["retrieval_with_packing_seconds"] == pytest.approx(1.0)
    assert data["ofat_pack", left["context_key"]]["windows"] == [
        {"document_id": "d", "text_sha256": "sha", "start": 2, "end": 5}]


def test_replayed_control_requires_same_offsets_and_tokens():
    ref = {"document_id": "d", "text_sha256": "sha", "start": 0, "end": 2}
    published = {"ranking": [ref], "contexts": {"4096": {"windows": [ref], "tokens": 7}},
                 "views": {"tokens4096": {"metrics": {"recall": 1.0}}}}
    context = {"windows": [ref], "tokens": 7}
    assert ofat_evaluate.check_control(published, [ref], context)["metrics"]["recall"] == 1
    with pytest.raises(ValueError, match="Окна"):
        ofat_evaluate.check_control(published, [ref], context | {"tokens": 6})
    with pytest.raises(ValueError, match="Метрики"):
        ofat_evaluate.check_control(published, [ref], context, {"recall": 0})


def test_full_hybrid_replay_checks_published_ranking_digest():
    published = {"ranking": None, "ranking_sha256": "pinned",
                 "views": {"tokens4096": {"metrics": {"recall": 1.0}, "tokens": 7}}}
    context = {"windows": [], "tokens": 7}
    assert ofat_evaluate.check_control(published, [], context, {"recall": 1}, "pinned")["tokens"] == 7
    with pytest.raises(ValueError, match="Хеш ранжирования"):
        ofat_evaluate.check_control(published, [], context, {"recall": 1}, "different")


def test_question_checkpoint_validates_profile_set_and_identity(monkeypatch, tmp_path):
    row = {"question_id": "q", "signature": "manifest",
           "rows": [{"key": "a", "question_id": "q"}, {"key": "b", "question_id": "q"}]}
    monkeypatch.setitem(sys.modules, "cgraph.comparison.storage", SimpleNamespace(checked=lambda _: row))
    path = tmp_path / "checkpoint.json"
    assert checkpoint(path, "q", "manifest", {"a", "b"}) == row["rows"]
    with pytest.raises(ValueError, match="Несовместимый checkpoint"):
        checkpoint(path, "q", "changed-manifest", {"a", "b"})
    with pytest.raises(ValueError, match="Несовместимый checkpoint"):
        checkpoint(path, "q", "manifest", {"a", "c"})
