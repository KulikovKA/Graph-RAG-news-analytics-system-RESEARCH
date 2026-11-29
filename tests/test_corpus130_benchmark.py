import csv
import json
from collections import Counter
from pathlib import Path
import sys

import pytest

from cgraph.evidence_extraction import extract_evidence
from cgraph.path_reranking import rerank_paths
from test_path_reranking import candidate, retrieval

BENCHMARK = Path(__file__).resolve().parents[1] / "reports/retrieval/benchmark_3a5_2"
sys.path.insert(0, str(BENCHMARK))
import run_corpus130_benchmark as runner
from compare_corpus30_control import fact_comparison, missing_reason


@pytest.fixture(scope="module")
def frozen():
    originals = runner.documents()
    questions, gold = runner.load_references(originals)
    before, identity = runner.load_baseline(questions, gold)
    return originals, questions, gold, before, identity


def test_same_original_questions_gold_and_historical_profile_c(frozen):
    originals, questions, gold, before, identity = frozen
    rows = list(runner.jsonl(BENCHMARK / "questions_draft.jsonl"))
    assert [q.text for q in questions] == [row["question"] for row in rows]
    assert Counter(q.group for q in questions) == {"A": 8, "B": 7, "C": 10, "D": 5}
    assert len(before) == 25 and all(q.group != "D" for q in questions if q.key in before)
    assert all(before[q.key]["question"] == q.text for q in questions if q.key in before)
    assert identity["document_count"] == 30
    assert sum(len(row["evidence"]) for row in gold.values()) == 89
    runner.verify_source_documents(originals, originals, "test")
    key = next(iter(originals))
    with pytest.raises(ValueError, match=key):
        runner.verify_source_documents(originals, originals | {key: {**originals[key], "revision_id": "old"}}, "test")


SECONDS = dict(query_analysis=1., e5_encoding=1., e5_and_cosine=2., entity_linking=3., graph_retrieval=4.,
               evidence_extraction=5., path_reranking=6., document_ranking=7.)


def test_metrics_keep_outside_gold_documents_and_source_exact_evidence():
    p1, doc1 = candidate()
    p2, doc2 = candidate("RNA interacts with ATP.", "r2", "d2")
    physical = retrieval([p1, p2])
    evidence = extract_evidence(physical["paths"], {"d1": doc1, "d2": doc2}, graph_fingerprint="fp")
    nodes = {key: {"document_id": document} for path, document in ((p1, "d1"), (p2, "d2")) for key in path["node_keys"]}
    question = runner.historical.Question("A", "3A52-A01", "What uses RNA?")
    gold = dict(document_contributions={"d1": []}, review_status="HUMAN_REVIEWED", evidence=[{
        "evidence_id": "E01", "document_id": "d1", "revision_id": doc1["revision_id"], "start": 0, "end": 3}])

    def search(text):
        assert text == question.text
        return dict(analysis={"text": text}, retrieval=physical, evidence=evidence, seeds=[],
                    ranking=rerank_paths(text, physical, evidence, policy="C"), seconds=SECONDS,
                    linking=dict(seeds=[], candidates=[], unresolved_mentions=[]))

    row = runner.evaluate(question, gold, nodes, search, "fp")
    assert row["metrics"]["FactualGoldDocRecall@5"] == row["metrics"]["GoldDocCandidateRecall"] == 1.
    assert row["metrics"]["EvidenceWindowOverlap@5"] == 1.
    assert row["outside_gold_docs"] == ["d2"] and row["metrics"]["unique_factual_documents"] == 2
    assert all(fact["windows"][0]["text"] for p in row["top_5"] for fact in p["facts"])
    assert row["standalone_seconds"] == sum(SECONDS.values()) - SECONDS["e5_and_cosine"] - SECONDS["e5_encoding"]


def test_resume_skips_valid_checkpoint_after_interruption(tmp_path, frozen):
    _, questions, _, _, _ = frozen
    questions = questions[:2]
    saved = {}

    def operation(q):
        if q is questions[1]:
            raise KeyboardInterrupt
        return dict(key=q.key, variant=runner.VARIANT, question=q.text, status="COMPLETE")

    with pytest.raises(KeyboardInterrupt):
        runner.run_questions(tmp_path, "fp", questions, saved, operation, progress=False)
    restored = runner.restore(tmp_path, "fp", questions)
    assert restored == saved and list(restored) == [questions[0].key]
    assert runner.restore(tmp_path, "changed-fp", questions) == {}
    calls = []

    def resumed(q):
        calls.append(q.key)
        return dict(key=q.key, variant=runner.VARIANT, question=q.text, status="COMPLETE")

    runner.run_questions(tmp_path, "fp", questions, restored, resumed, progress=False)
    assert calls == [questions[1].key]
    assert runner.restore(tmp_path, "fp", questions) == restored


def test_diagnostic_rows_are_excluded_from_paired_metrics(tmp_path, frozen):
    _, questions, _, before, identity = frozen
    approved, draft = questions[0], questions[-1]
    row = {**before[approved.key], "stage_seconds": SECONDS, "assessment": "human_reviewed"}
    diagnostic = {**row, "dataset_group": "D", "key": draft.key, "assessment": "diagnostic_draft"}
    config = dict(identity=dict(graph=dict(generation="g", document_count=130), baseline=identity))
    runner.publish_reports(tmp_path, config, dict(status="COMPLETE", attempts=[]), [approved, draft],
                           {approved.key: row, draft.key: diagnostic}, before)
    results = json.loads((tmp_path / "results.json").read_text(encoding="utf8"))
    assert results["paired_effects"]["ALL"]["questions"] == [approved.key]
    assert all(value == 0 for value in results["paired_effects"]["ALL"]["delta"].values())
    assert [item["key"] for item in results["diagnostic_questions"]] == [draft.key]
    assert {item["group"] for item in results["summary"]} == {"ALL", "A"}
    with (tmp_path / "per_question.csv").open(encoding="utf-8-sig") as stream:
        assert [r["assessment"] for r in csv.DictReader(stream)] == ["human_reviewed", "diagnostic_draft"]


def test_control_fact_grouping_preserves_source_triples():
    fact = dict(document_id="d1", head_id="a", relation_type="USES", tail_id="b")
    sources = [fact | dict(triple_id=key, evidence=[dict(document_id="d1", window_id=key, start=0, end=1, text="x")])
               for key in ("x", "y")]
    historical = [dict(type="RELEX_REL", properties=fact | dict(source_triple_ids=["x", "y"],
                                                               source_relations_json=json.dumps(sources)))]
    control = [dict(type="RELEX_REL", properties=fact | dict(triple_id=source["triple_id"],
                                                           source_relation_json=json.dumps(source))) for source in sources]
    result = fact_comparison(historical, control)
    assert (result["historical_edges"], result["control_edges"], result["shared_source_triples"]) == (1, 2, 2)
    assert result["multiplicity_changed_signatures"] == 1 and result["source_windows_changed"] == 0


def test_loss_reports_the_observed_rerank_exclusion():
    row = dict(candidate_documents=["target"], candidate_factual_documents=["target"], limits_hit=["max_candidates"],
               candidate_paths=[dict(path_id="p", edges=[dict(type="RELEX_REL", document_id="target")])],
               ranking_excluded=[dict(path_id="p", reason="outside_top_k")], linking=dict(seeds=[]))
    result = missing_reason(row, "target")
    assert result["ranking_exclusions"] == {"outside_top_k": 1}
    assert result["stage"].startswith("Допустимый кандидат") and not result["seeded"]
    assert missing_reason(row, "absent")["stage"].startswith("BFS")
