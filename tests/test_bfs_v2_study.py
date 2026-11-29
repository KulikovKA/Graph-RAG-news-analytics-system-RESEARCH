from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from cgraph.graph_retrieval import GraphRetriever, SharedConceptsGeneration, TraversalLimits
from cgraph.retrieval_types import CORPUS30_SHARED_CONCEPTS_V2_NAMESPACE as NS
from test_graph_retrieval import V2Driver, V2_MARKER, edge, node, seed

BENCHMARK = Path(__file__).resolve().parents[1] / "reports/retrieval/benchmark_3a5_2"
sys.path.insert(0, str(BENCHMARK))
import run_bfs_v2_study as study
from report_bfs_v2_study import matrix


def bridge_fixture():
    a, b, c, d = [node(k, doc, namespace=NS) for k, doc in zip("abcd", ("d1", "d1", "d2", "d2"))]
    x = node("scv2:x", concept=True, namespace=NS)
    flags = dict(generation="current", factual=False, identity=False, fact_inheritance_allowed=False)
    x[0].update(flags)
    rows = [edge(a, b, "RELEX_REL", "r1"), edge(c, d, "RELEX_REL", "r2"),
            edge(b, x, "HAS_SHARED_CONCEPT", "m1", entity_id="b", concept_id="scv2:x", **flags),
            edge(c, x, "HAS_SHARED_CONCEPT", "m2", entity_id="c", concept_id="scv2:x", **flags)]
    return (a, b, c, d, x), rows


def run(mode, start, *, candidates=200, measure=True):
    nodes, rows = bridge_fixture()
    driver = V2Driver(nodes, rows, [[V2_MARKER], [V2_MARKER]])
    graph = GraphRetriever(driver, namespace=NS, generation=SharedConceptsGeneration("current", "catalog"))
    return graph.retrieve([seed(nodes[start])], TraversalLimits(max_candidates=candidates), mode=mode, measure=measure)


def kinds(result):
    return [[e["type"] for e in p["edges"]] for p in result["paths"]]


def test_a_keeps_existing_order_and_paths_when_measured():
    normal, measured = run("A", 0, measure=False), run("A", 0)
    assert measured["paths"] == normal["paths"] and measured["truncated"] == normal["truncated"]
    assert {k: measured["diagnostics"][k] for k in normal["diagnostics"]} == normal["diagnostics"]
    assert measured["diagnostics"]["reached_documents"] == ["d1", "d2"]
    assert measured["diagnostics"]["filtered_navigation_candidates"] == 0


@pytest.mark.parametrize("mode", ["B", "C"])
def test_navigation_only_path_keeps_searching_and_does_not_consume_budget(mode):
    result = run(mode, 1, candidates=2)
    assert kinds(result) == [["RELEX_REL"], ["HAS_SHARED_CONCEPT", "HAS_SHARED_CONCEPT", "RELEX_REL"]]
    assert result["diagnostics"]["filtered_navigation_candidates"] == 1
    assert sorted({d for p in result["paths"] for d in p["document_ids"]}) == ["d1", "d2"]
    assert result["diagnostics"]["states_expanded"] >= 4
    assert "max_candidates" in result["diagnostics"]["budgets_reached"]
    assert len(run("A", 1, candidates=2)["paths"][-1]["edges"]) == 2


def test_c_filters_factual_prefix_ending_in_concept_bridge_but_keeps_provenance():
    b, c = run("B", 0), run("C", 0)
    assert kinds(b)[1] == ["RELEX_REL", "HAS_SHARED_CONCEPT", "HAS_SHARED_CONCEPT"]
    assert c["paths"] == [b["paths"][0], b["paths"][2]]
    assert c["paths"][-1]["document_ids"] == ["d1", "d2"]
    assert c["paths"][-1]["edges"][2]["traversed_reverse"] is True
    assert c["diagnostics"]["filtered_navigation_candidates"] == 1


def test_matrix_reuses_query_analysis_and_one_link_per_corpus_on_resume(tmp_path, monkeypatch):
    question = study.runner.historical.Question("A", "3A52-A01", "Exact original")
    corpora = {"Corpus30": ("small", None), "Corpus130": ("large", None)}
    calls = []

    def analyze(text, analyzer):
        assert text == question.text
        calls.append("NER")
        return {"text": text}, .1

    def prepare(analysis, seconds, policy, linker):
        assert policy == study.runner.POLICY
        calls.append(linker)
        return {"analysis": analysis}

    mock_error = SimpleNamespace(code="Neo.ClientError.Transaction.TransactionTimedOutClientConfiguration",
                                 gql_status="25N14")
    def evaluate(corpus, label, q, *_):
        calls.append(label)
        if label == "B200":
            return study.error_record(corpus, label, q, "graph_retrieval", mock_error, {"graph_retrieval": 10.})
        return dict(corpus=corpus, key=q.key, question=q.text, variant=label, status="COMPLETE")

    monkeypatch.setattr(study, "analyze_question", analyze)
    monkeypatch.setattr(study, "prepare_search", prepare)
    monkeypatch.setattr(study, "evaluate", evaluate)
    labels = ["A200", "B200"]
    records = {}
    study.run_matrix(tmp_path, "fp", [question], labels, {question.key: {}}, corpora, None, records, progress=False)
    assert calls == ["NER", "small", "A200", "B200", "large", "A200", "B200"]
    assert len(records) == 4 and records["Corpus30", "B200", question.key]["error"]["timeout"]
    saved = {(name, label, question.key): study.read_checkpoint(tmp_path, "fp", name, label, question)
             for name in corpora for label in labels}
    calls.clear()
    del saved["Corpus130", "A200", question.key]
    study.run_matrix(tmp_path, "fp", [question], labels, {question.key: {}}, corpora, None, saved, progress=False)
    assert calls == ["A200"] and len(saved) == 4


def test_report_keeps_errors_in_denominator_separate_from_drafts():
    question = study.runner.historical.Question("A", "3A52-A01", "Approved")
    draft = study.runner.historical.Question("D", "3A52-D01", "Draft")
    exc = SimpleNamespace(code="Neo.ClientError.Transaction.TransactionTimedOutClientConfiguration")
    rows = [study.error_record("Corpus30", "A200", q, "graph_retrieval", exc, {"graph_retrieval": 10.1})
            for q in (question, draft)]
    cells, paired, best = matrix(dict(config_ids=["A200"], graphs={"Corpus30": {}}), rows, [question, draft])
    assert [cell["group"] for cell in cells] == ["ALL", "A"]
    assert all(cell["errors"] == cell["expected"] == cell["bfs_timeouts"] == 1 and cell["successful"] == 0
               and "gold_recall_micro" not in cell for cell in cells)
    assert not paired and not best
