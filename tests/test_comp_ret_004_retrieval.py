from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from comp_ret_004_retrieval import DiskCache, ResearchLimits, Timings, fuse_batch, research_extractor
from cgraph.evidence_extraction import extract_evidence
from cgraph.retrieval_types import TARGET_NAMESPACE, graph_path_id
from test_evidence_extraction import document, edge


def make_path(length):
    doc = document()
    edges = []
    nodes = [f"{TARGET_NAMESPACE}:n0"]
    for number in range(length):
        item = edge(doc, identity=f"r{number}")
        item["head_key"] = nodes[-1]
        item["tail_key"] = f"{TARGET_NAMESPACE}:n{number + 1}"
        item["properties"]["head_id"] = f"n{number}"
        item["properties"]["tail_id"] = f"n{number + 1}"
        edges.append(item)
        nodes.append(item["tail_key"])
    return doc, dict(path_id=graph_path_id(nodes[0], nodes, edges), seed_key=nodes[0], node_keys=nodes,
                     edges=edges, document_ids=[doc["document_id"]])


def test_extended_navigation_keeps_source_validation():
    doc, path = make_path(6)
    original = extract_evidence([path], {"d1": doc}, graph_fingerprint="fp")[0]
    result = research_extractor()([path], {"d1": doc}, namespace=TARGET_NAMESPACE, graph_fingerprint="fp")[0]
    assert original["navigation_valid"] is False
    assert result["navigation_valid"] is True
    assert result["status"] == "valid"
    doc["text"] = "tampered"
    damaged = research_extractor()([path], {"d1": doc}, namespace=TARGET_NAMESPACE, graph_fingerprint="fp")[0]
    assert damaged["status"] == "invalid"
    assert extract_evidence([path], {"d1": doc}, graph_fingerprint="fp")[0]["navigation_valid"] is False


def test_research_limit_validation():
    assert ResearchLimits(9, 25, 1000, 200, 75).max_hops == 9
    with pytest.raises(ValueError):
        ResearchLimits(10, 25, 1000, 200, 75)
    with pytest.raises(ValueError):
        ResearchLimits(5, 25, 1000, 200, True)


def test_fusion_matches_main_ties_and_first_window():
    streams = [[{"document_id": "b", "id": "b1"}, {"document_id": "a", "id": "a1"},
                {"document_id": "b", "id": "b2"}],
               [{"document_id": "a", "id": "a2"}, {"document_id": "b", "id": "b3"}],
               [{"document_id": "c", "id": "c1"}]]
    result, = fuse_batch(streams, [(10, (1.0, 1.0, 0.1))])
    assert [row["document_id"] for row in result] == ["a", "b", "c"]
    assert [row["id"] for row in result] == ["a1", "b1", "c1"]
    assert result[0]["score"] == 1.0 / 12 + 1.0 / 11


def test_cache_round_trip(tmp_path):
    timings = Timings()
    cache = DiskCache(tmp_path / "cache.sqlite", timings)
    cache.put("x", "key", {"text": "данные", "values": [1, 2]})
    assert cache.get("x", "key") == {"text": "данные", "values": [1, 2]}
    assert cache.get("x", "missing") is None
    assert timings.snapshot()["writing_cache"]["count"] == 1
    cache.db.close()


def test_path_reranking_prefix_matches_independent_limits():
    from comp_ret_003_graph import _extended_ranker
    from test_path_reranking import candidate, retrieval
    paths, docs = [], {}
    for number in range(104):
        path, doc = candidate(f"RNA uses ATP in sample {number}.", f"r{number}", f"d{number}")
        paths.append(path)
        docs[doc["document_id"]] = doc
    raw = retrieval(paths)
    evidence = extract_evidence(paths, docs, graph_fingerprint="fp")
    rank = _extended_ranker()
    complete = rank("What uses ATP?", raw, evidence, policy="C", top_k=100)["paths"]
    assert len(complete) == 100
    for limit in (5, 20, 50, 75, 100):
        assert rank("What uses ATP?", raw, evidence, policy="C", top_k=limit)["paths"] == complete[:limit]


def test_fusion_matches_pinned_main_for_batch():
    import importlib.util
    main_file = Path(__file__).resolve().parents[2] / "Graph-RAG-MAIN-comparison/src/app/services/retrieval_primitives.py"
    if not main_file.is_file():
        pytest.skip("Pinned MAIN checkout is unavailable")
    spec = importlib.util.spec_from_file_location("pinned_retrieval_primitives", main_file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    streams = [[{"document_id": doc, "id": doc + str(channel)} for doc in order]
               for channel, order in enumerate((["z", "a", "x"], ["x", "a"], ["a", "z"]))]
    configs = [(k, (weight, 1.0, graph)) for k in (10, 30, 60, 100)
               for weight in (0.5, 1.0, 1.25, 2.0, 2.5) for graph in (0.1, 0.25, 0.5, 0.7, 1.0, 2.0)]
    output = fuse_batch(streams, configs)
    for (k, weights), actual in zip(configs, output, strict=True):
        expected = module.fuse_ranked_ids([[row["document_id"] for row in stream] for stream in streams],
                                          k=k, weights=weights)
        assert [(row["document_id"], row["score"]) for row in actual] == expected
