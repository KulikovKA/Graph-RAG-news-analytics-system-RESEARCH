from types import SimpleNamespace
from pathlib import Path

import cgraph

import pytest
from cgraph.evidence_extraction import extract_evidence
from cgraph.path_reranking import rerank_paths
from cgraph.retrieval_types import TARGET_NAMESPACE as NS
from test_evidence_extraction import change_source, document, edge, path
from scripts.comp_ret_003_graph import LIMITS, _extended_ranker, prepare_graph


@pytest.fixture(autouse=True)
def comparison_package_path(monkeypatch):
    comparison = Path(__file__).resolve().parents[2] / 'Graph-RAG-RESEARCH-comparison' / 'src' / 'cgraph'
    monkeypatch.setattr(cgraph, '__path__', [str(comparison), *cgraph.__path__])


def fixture_paths(n):
    paths, docs = [], {}
    for i in range(n):
        doc = document('RNA uses ATP.', f'd{i}')
        e = edge(doc, f'r{i}')
        change_source(e, lambda sources: sources[0]['evidence'][0].update(start=0, end=13, text='RNA uses ATP.'))
        paths.append(path([e]))
        docs[doc['document_id']] = doc
    raw = dict(namespace=NS, graph_fingerprint='fp', paths=paths, truncated=False,
               diagnostics=dict(nodes_examined=12, relationships_examined=8, limits_hit=[]))
    return raw, docs


def test_extended_ranker_matches_pinned_and_reuses_prefixes():
    raw, docs = fixture_paths(12)
    evidence = extract_evidence(raw['paths'], docs, graph_fingerprint='fp')
    extended = _extended_ranker()('What uses ATP?', raw, evidence, [], policy='C', top_k=150)
    pinned = rerank_paths('What uses ATP?', raw, evidence, [], policy='C', top_k=5)
    assert extended['paths'][:5] == pinned['paths']
    assert len(extended['paths']) == 12
    assert len({p['path_id'] for p in extended['paths']}) == 12


def test_invalid_evidence_remains_excluded():
    raw, docs = fixture_paths(1)
    change_source(raw['paths'][0]['edges'][0], lambda sources: sources[0]['evidence'][0].update(text='bad'))
    evidence = extract_evidence(raw['paths'], docs, graph_fingerprint='fp')
    rank = _extended_ranker()('What uses ATP?', raw, evidence, [], policy='C', top_k=150)
    assert not rank['paths']
    assert rank['excluded'][0]['reason'] == 'incomplete_factual_evidence'


def test_replay_stages_limit_and_single_bfs():
    raw, docs = fixture_paths(12)
    class Linker:
        def link(self, analysis, policy):
            return dict(candidates=[], seeds=[], unresolved_mentions=[], abstained=True)
    class Retriever:
        calls = 0
        def _retrieve(self, transaction, seeds, limits, **kwargs):
            self.calls += 1
            return raw
    retriever = Retriever()
    graph = SimpleNamespace(linker=Linker(), retriever=retriever, transaction=None, documents=docs,
                            seal={'namespace': NS})
    config = dict(cosine=0.8, initial_entities=5, relevance_threshold=None, bfs_depth=2,
                  neighbors=20, edges=100, candidates=50)
    prepared = prepare_graph(graph, SimpleNamespace(text='What uses ATP?'), config,
                             dict(text='What uses ATP?', mentions=[]))
    assert retriever.calls == 1
    assert prepared.returned_paths(5) == 5
    assert prepared.returned_paths(150) == 12
    assert len(prepared.candidates(5)) == 5
    assert prepared.candidates(5) == prepared.candidates(10)[:5]
    assert [s['stage'] for s in prepared.stages_for(5)] == [
        'ner', 'entity_linking', 'seeds', 'bfs', 'evidence', 'path_rerank', 'windows', 'document_dedup']
    assert all(prepared.returned_paths(limit) <= limit for limit in LIMITS)
    with pytest.raises(ValueError):
        prepared.candidates(True)
