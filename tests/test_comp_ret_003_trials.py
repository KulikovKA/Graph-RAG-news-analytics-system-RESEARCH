import asyncio
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
COMPARISON = ROOT.parent / "Graph-RAG-RESEARCH-comparison" / "src"


@pytest.fixture
def trial_modules(monkeypatch):
    pytest.importorskip("ragas")
    if not COMPARISON.is_dir():
        pytest.skip("Отсутствует локальная инфраструктура COMP-RET-001")
    import cgraph

    monkeypatch.setenv("RAGAS_DO_NOT_TRACK", "true")
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    monkeypatch.setattr(cgraph, "__path__", [*cgraph.__path__, str(COMPARISON / "cgraph")])
    import comp_ret_003_trials
    import run_comp_ret_003

    return comp_ret_003_trials, run_comp_ret_003


def window(doc, text="Evidence fragment"):
    return dict(id=doc, document_id=doc, start=0, end=len(text), text=text,
                text_sha256=sha256(text.encode()).hexdigest(), score=1.0)


def test_replay_does_not_invoke_retrieval_and_checks_legacy_scores(trial_modules):
    trials, runner = trial_modules
    from cgraph.comparison.adapters import TextTokenizer

    doc = window("doc")
    gold = dict(question_id="q", question_type="single_hop_specific", qrels={"doc": 1},
                document_ids=["doc"], evidence_provenance=[dict(doc, quote=doc["text"])])
    documents = {"doc": doc}
    tokenizer = TextTokenizer(fixture=True)
    evaluator = trials.Evaluator(gold, tokenizer, documents)
    prefix, packed = asyncio.run(evaluator.configuration([doc], 20, trials.OLD_BUDGETS))
    legacy = dict(ranking=[doc], views={**prefix, **{f"tokens{b}": item[2] for b, item in packed.items()}},
                  contexts={str(b): dict(item[0], packing_seconds=0.1) for b, item in packed.items()})
    source = SimpleNamespace(question=lambda qid: dict.fromkeys(trials.METHODS, legacy))

    def forbidden(query):
        pytest.fail("EXP-01 вызвал retrieval при доступном рейтинге")

    result = runner.evaluate_question(SimpleNamespace(text="question only"), gold, source, ("EXP-01",), False,
                                      tokenizer, documents, forbidden)
    assert len(result["observations"]) == 5
    for row in result["observations"]:
        assert row["parity_checked"] and row["timing"]["retrieval_seconds"] is None
        assert row["views"]["tokens16384"]["documents"] == 1
    legacy["views"]["tokens4096"] = {}
    with pytest.raises(ValueError, match="паритетность"):
        runner.evaluate_question(SimpleNamespace(text="question only"), gold, source, ("EXP-01",), False,
                                 tokenizer, documents, forbidden)


def test_full_fusion_query_only_channels_and_cache(trial_modules, monkeypatch):
    trials, _ = trial_modules
    query = SimpleNamespace(text="question only")
    channel_names = []
    profiles = {method: dict(candidates=200, cosine=0.8, initial_entities=10, bfs_depth=5, neighbors=50,
                             edges=1000, relevance_threshold=None, rrf_k=60, reranker=False)
                for method in ("hybrid", "hybrid_graph")}
    counts = dict(candidates_examined=1, nodes_read=0, edges_read=0)

    def baseline_retrieve(channel, dto, profile):
        assert dto is query and set(vars(dto)) == {"text"}
        channel_names.append(channel)
        return [window(channel)], counts

    def fuse(ranked, *, k, weights):
        assert k == 60 and weights == (2.0, 1.0, 0.5)
        assert ranked == [["bm25"], ["dense"], ["graph"]]
        return [(doc, weight / 61) for [doc], weight in zip(ranked, weights, strict=True)]

    live = trials.LiveRetrieval(SimpleNamespace(encoder=object(), retrieve=baseline_retrieve),
                                SimpleNamespace(fuse_ranked_ids=fuse), None, None, profiles, query)
    graph = SimpleNamespace(candidates=lambda limit: [window("graph")], returned_paths=lambda limit: 1,
                            diagnostics=counts, timing=dict(retrieval_seconds=0.1, reranking_seconds=0.2))
    monkeypatch.setattr(live, "graph_input", lambda method: graph)
    rows, timings = live.run(trials.FULL_METHOD)
    assert [row["document_id"] for row in rows] == ["bm25", "dense", "graph"]
    assert timings["returned_paths"] == 1
    assert live.run(trials.FULL_METHOD) == (rows, timings)
    live.retrieve("dense", query, profiles["hybrid"])
    assert channel_names == ["bm25", "dense"]


def test_top_limits_and_multihop_loss_cohorts(trial_modules):
    trials, _ = trial_modules
    ranking = [window(str(i)) for i in range(60)]
    assert [len(trials.rank_documents(ranking, limit)) for limit in trials.TOP_LIMITS] == [20, 30, 50]
    assert len(trials.rank_documents(ranking[:20], 50)) == 20
    rows = [dict(method=method, question_id=key, required_steps=steps, view="tokens4096",
                 all_required_evidence=quality)
            for key, steps, left, right in [("loss", 2, 1, 0), ("win", 3, 0, 1), ("single", 1, 0, 1)]
            for method, quality in [("hybrid", left), ("hybrid_graph", right)]]
    assert trials.paired_cohorts(rows) == {"loss": "loss", "win": "win", "single": "single_hop"}
