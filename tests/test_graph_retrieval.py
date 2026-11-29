import pytest

from cgraph.graph_retrieval import GraphRetriever, SharedConceptsGeneration, TraversalLimits
from cgraph.retrieval_types import SHARED_CONCEPTS_V2_NAMESPACE as V2_NS, SUSPICIOUS_CELL_PAIRS, TARGET_NAMESPACE as NS
from cgraph.retrieval_types import CORPUS30_SHARED_CONCEPTS_V2_NAMESPACE


def node(identity, doc="d1", concept=False, *, namespace=NS):
    p = {"key": namespace + ":" + identity, "namespace": namespace, "fingerprint": "kg-fingerprint"}
    p["concept_id" if concept else "entity_id"] = identity
    if not concept:
        p["document_id"] = doc
    return p, ["RELEXConcept" if concept else "RELEXEntity"]


def edge(a, b, kind, name, **extra):
    h, hl = a
    t, tl = b
    ns = h["namespace"]
    p = {"key": ns + ":" + name, "namespace": ns, "fingerprint": "kg-fingerprint", **extra}
    if kind == "RELEX_REL":
        p.update(head_id=h["entity_id"], tail_id=t["entity_id"], relation_type="CAUSES",
                 document_id=h["document_id"], evidence_json='{"text":"original"}')
    if kind == "HAS_SHARED_CONCEPT":
        p.setdefault("document_id", h["document_id"])
    return {"head": h, "tail": t, "head_labels": hl, "tail_labels": tl, "kind": kind, "properties": p}


class FakeDriver:
    def __init__(self, nodes, edges):
        self.nodes, self.edges, self.calls = nodes, edges, []

    def session(self, **kwargs):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def execute_read(self, callback):
        return callback(self)

    def run(self, query, **params):
        self.calls.append((query, params))
        if "AS fingerprint" in query:
            return [{"fingerprint": "kg-fingerprint"}]
        if "AS node" in query:
            return [{"node": p, "labels": labels} for p, labels in self.nodes if p["key"] == params["key"]]
        rows = [e for e in self.edges if e["kind"] in query and params["key"] in (e["head"]["key"], e["tail"]["key"])]
        return sorted(rows, key=lambda e: e["properties"]["key"])[:params["limit"]]


def seed(n):
    return {"node_key": n[0]["key"], "entity_id": n[0]["entity_id"],
            "document_id": n[0]["document_id"], "mention_id": None, "score": 1.0, "match_method": "exact"}


def test_directions_parallel_facts_concept_semantic_and_cycles():
    a, b, c, x = node("a"), node("b"), node("c", "d2"), node("concept:x", concept=True)
    edges = [edge(a, b, "RELEX_REL", "r1"), edge(a, b, "RELEX_REL", "r2"),
             edge(b, c, "SIMILAR_TO", "s", resolution_decision_2f2="RELATED"),
             edge(a, x, "HAS_SHARED_CONCEPT", "m1"), edge(c, x, "HAS_SHARED_CONCEPT", "m2"),
             edge(a, a, "RELEX_REL", "loop")]
    result = GraphRetriever(FakeDriver([a, b, c, x], edges)).retrieve([seed(b)])
    assert result["graph_fingerprint"] == "kg-fingerprint"
    one = [p for p in result["paths"] if len(p["edges"]) == 1 and p["edges"][0]["type"] == "RELEX_REL"]
    assert len(one) == 2
    assert all(p["edges"][0]["traversed_reverse"] and p["edges"][0]["head_key"] == a[0]["key"] for p in one)
    assert one[0]["edges"][0]["properties"]["evidence_json"] == '{"text":"original"}'
    assert any([e["type"] for e in p["edges"]].count("HAS_SHARED_CONCEPT") == 2 for p in result["paths"])
    for p in result["paths"]:
        types = [e["type"] for e in p["edges"]]
        assert len(p["node_keys"]) == len(set(p["node_keys"]))
        assert types.count("SIMILAR_TO") <= 1 and types.count("HAS_SHARED_CONCEPT") in (0, 2)
        assert len(types) <= 5
        assert all(e["relation_type"] is None for e in p["edges"] if e["type"] != "RELEX_REL")


def test_trust_and_document_policy():
    eid, cid = next(iter(SUSPICIOUS_CELL_PAIRS))
    a, b, c, x = node(eid), node("b", "d2"), node("c"), node(cid, concept=True)
    edges = [edge(a, x, "HAS_SHARED_CONCEPT", "bad"), edge(c, x, "HAS_SHARED_CONCEPT", "ok"),
             edge(a, c, "SIMILAR_TO", "review", resolution_decision_2f2="REVIEW"),
             edge(a, c, "SIMILAR_TO", "reject", resolution_decision_2f2="REJECT"),
             edge(a, b, "RELEX_REL", "cross"), edge(a, x, "HAS_SHARED_CONCEPT", "flag", requires_review=True),
             edge(a, x, "HAS_SHARED_CONCEPT", "status", review_status="SUSPICIOUS")]
    assert GraphRetriever(FakeDriver([a, b, c, x], edges)).retrieve([seed(a)])["paths"] == []


def test_limits_and_validation():
    a, b, c = node("a"), node("b"), node("c")
    driver = FakeDriver([a, b, c], [edge(a, b, "RELEX_REL", "r1"), edge(a, c, "RELEX_REL", "r2")])
    result = GraphRetriever(driver).retrieve([seed(a)], {"max_neighbors": 1, "max_relationships": 1})
    assert result["truncated"] and result["diagnostics"]["relationships_examined"] == 1
    assert all(p["limit"] <= 1 for q, p in driver.calls if "AS kind" in q)
    with pytest.raises(ValueError):
        TraversalLimits(max_hops=6)
    with pytest.raises(ValueError):
        GraphRetriever(driver).retrieve([dict(seed(a), document_id="wrong")])
    b[0]["fingerprint"] = "wrong"
    with pytest.raises(ValueError, match="fingerprint"):
        GraphRetriever(driver).retrieve([seed(a)])


@pytest.mark.parametrize("pair", sorted(SUSPICIOUS_CELL_PAIRS))
def test_each_suspicious_cell_pair_without_flags(pair):
    a, x, b = node(pair[0]), node(pair[1], concept=True), node("b")
    driver = FakeDriver([a, x, b], [edge(a, x, "HAS_SHARED_CONCEPT", "m1"), edge(b, x, "HAS_SHARED_CONCEPT", "m2")])
    assert GraphRetriever(driver).retrieve([seed(a)])["paths"] == []


def test_seed_bound_deduplication_and_timeout():
    a = node("a")
    driver = FakeDriver([a], [])
    original = driver.execute_read
    def checked(callback):
        assert callback.timeout == 2.0
        return original(callback)
    driver.execute_read = checked
    GraphRetriever(driver).retrieve([seed(a), seed(a)], {"timeout_seconds": 2.0})
    assert sum("AS node" in q for q, _ in driver.calls) == 1
    with pytest.raises(ValueError, match="Too many seeds"):
        GraphRetriever(driver).retrieve([seed(a)] * 3, {"max_seeds": 2})


def test_candidate_cap_and_namespace_guard():
    a, b, c = node("a"), node("b"), node("c")
    driver = FakeDriver([a, b, c], [edge(a, b, "RELEX_REL", "r1"), edge(a, c, "RELEX_REL", "r2")])
    result = GraphRetriever(driver).retrieve([seed(a)], {"max_candidates": 1})
    assert len(result["paths"]) == 1 and "max_candidates" in result["diagnostics"]["limits_hit"]
    b[0]["namespace"] = "other"
    with pytest.raises(ValueError, match="namespace"):
        GraphRetriever(driver).retrieve([seed(a)])


def test_depth_limit_marks_unexpanded_frontier():
    a, b = node("a"), node("b")
    result = GraphRetriever(FakeDriver([a, b], [edge(a, b, "RELEX_REL", "r")])).retrieve([seed(a)], {"max_hops": 1})
    assert result["truncated"] and "max_hops" in result["diagnostics"]["limits_hit"]


def test_node_identity_must_match_key():
    a = node("a")
    a[0]["entity_id"] = "wrong"
    with pytest.raises(ValueError, match="identity"):
        GraphRetriever(FakeDriver([a], [])).retrieve([seed(a)])


def test_query_linker_seeds_feed_retrieval_and_preserve_original_provenance():
    import json
    import numpy as np

    from cgraph.entity_linking import EntityCache, EntityLinker
    from cgraph.query_analysis import QueryAnalyzer
    from cgraph.retrieval_types import validate_graph_path, validate_seed

    class NER:
        def predict(self, text, threshold):
            return [dict(start=0, end=3, text="RNA", score=0.8,
                         label="physical, biological or digital object")]

    class Encoder:
        def encode(self, texts):
            assert texts == ["RNA"]
            return np.array([[1, 0]], dtype=np.float32)

    cache = EntityCache(
        [dict(entity_id="b", document_id="d1", text_name="RNA"),
         dict(entity_id="c", document_id="d2", text_name="RNA")],
        np.array([[1, 0], [1, 0]], dtype=np.float32), "synthetic", {},
    )
    analysis = QueryAnalyzer(NER()).analyze("RNA?")
    linked = EntityLinker(cache, Encoder(), min_score=0.5).link(analysis, top_k=2)
    assert {s["document_id"] for s in linked["seeds"]} == {"d1", "d2"}
    for linked_seed in linked["seeds"]:
        validate_seed(linked_seed, NS)

    a, b, c = node("a"), node("b"), node("c", "d2")
    fact = edge(a, b, "RELEX_REL", "fact")
    fact["properties"].update(
        source_triple_ids=["original-triple"],
        source_relations_json=json.dumps([{
            "triple_id": "original-triple", "document_id": "d1",
            "evidence": [{"window_id": "w1", "document_id": "d1",
                          "start": 0, "end": 3, "text": "RNA"}],
        }]),
    )
    result = GraphRetriever(FakeDriver([a, b, c], [fact])).retrieve(linked["seeds"])
    assert len(result["paths"]) == 1
    path = result["paths"][0]
    validate_graph_path(path, NS)
    assert path["seed_key"] == NS + ":b"
    assert path["document_ids"] == ["d1"]
    assert path["edges"][0]["traversed_reverse"] is True
    assert path["edges"][0]["head_key"] == a[0]["key"]
    assert path["edges"][0]["properties"] == fact["properties"]
    assert json.loads(json.dumps(result, allow_nan=False)) == result


@pytest.mark.parametrize("kind", ["SIMILAR_TO", "HAS_SHARED_CONCEPT"])
def test_second_semantic_or_concept_transition_is_not_expanded(kind):
    a, b, c = node("a"), node("b"), node("c")
    nodes = [a, b, c]
    if kind == "SIMILAR_TO":
        edges = [edge(a, b, kind, "s1", resolution_decision_2f2="RELATED"),
                 edge(b, c, kind, "s2", resolution_decision_2f2="RELATED")]
    else:
        x, y = node("concept:x", concept=True), node("concept:y", concept=True)
        nodes += [x, y]
        edges = [edge(a, x, kind, "m1"), edge(b, x, kind, "m2"),
                 edge(b, y, kind, "m3"), edge(c, y, kind, "m4")]
    result = GraphRetriever(FakeDriver(nodes, edges)).retrieve([seed(a)])
    assert any(p["node_keys"][-1] == b[0]["key"] for p in result["paths"])
    assert all(c[0]["key"] not in p["node_keys"] for p in result["paths"])


def test_six_edge_chain_stops_at_five_physical_hops():
    nodes = [node(str(i)) for i in range(7)]
    edges = [edge(nodes[i], nodes[i + 1], "RELEX_REL", f"r{i}") for i in range(6)]
    result = GraphRetriever(FakeDriver(nodes, edges)).retrieve([seed(nodes[0])])
    assert max(len(p["edges"]) for p in result["paths"]) == 5
    assert all(nodes[-1][0]["key"] not in p["node_keys"] for p in result["paths"])
    assert "max_hops" in result["diagnostics"]["limits_hit"]


@pytest.mark.parametrize("flags", [
    {"requires_review": True}, {"review_status": "REVIEW"},
    {"review_status": "REJECT"}, {"review_status": "SUSPICIOUS"},
])
def test_unsafe_membership_flags_block_pairs_outside_cell_denylist(flags):
    a, b, x = node("a"), node("b"), node("concept:x", concept=True)
    edges = [edge(a, x, "HAS_SHARED_CONCEPT", "m1", **flags),
             edge(b, x, "HAS_SHARED_CONCEPT", "m2")]
    retriever = GraphRetriever(FakeDriver([a, b, x], edges))
    assert retriever.retrieve([seed(a)])["paths"] == []
    assert retriever.retrieve([seed(b)])["paths"] == []


@pytest.mark.parametrize("fields", [
    ("document_id", "document_id"), ("document_ids", "document_ids"),
    ("document_ids", "document_id"), ("document_id", "document_ids"),
])
def test_membership_source_document_formats_work_in_both_directions(fields):
    a, b, x = node("a", "d1"), node("b", "d2"), node("concept:x", concept=True)
    rows = [edge(a, x, "HAS_SHARED_CONCEPT", "m1"),
            edge(b, x, "HAS_SHARED_CONCEPT", "m2")]
    for row, field in zip(rows, fields):
        document = row["head"]["document_id"]
        row["properties"].pop("document_id")
        row["properties"][field] = [document] if field == "document_ids" else document
    original = {r["properties"]["key"]: dict(r["properties"]) for r in rows}
    retriever = GraphRetriever(FakeDriver([a, b, x], rows))
    for start, end in ((a, b), (b, a)):
        paths = retriever.retrieve([seed(start)])["paths"]
        assert len(paths) == 1
        assert paths[0]["node_keys"] == [start[0]["key"], x[0]["key"], end[0]["key"]]
        assert paths[0]["document_ids"] == ["d1", "d2"]
        assert all(e["properties"] == original[e["key"]] for e in paths[0]["edges"])


@pytest.mark.parametrize("source_fields", [
    {"document_id": "d2"}, {"document_ids": ["d2"]},
    {"document_id": "d1", "document_ids": ["d2"]},
    {"document_id": "d2", "document_ids": ["d1"]},
    {}, {"document_id": None, "document_ids": ["d1"]},
    {"document_ids": "d1"}, {"document_ids": []}, {"document_ids": ["d1", None]},
])
def test_membership_missing_mismatched_or_conflicting_document_is_not_traversed(source_fields):
    a, b, x = node("a", "d1"), node("b", "d2"), node("concept:x", concept=True)
    invalid = edge(a, x, "HAS_SHARED_CONCEPT", "m1")
    invalid["properties"].pop("document_id")
    invalid["properties"].update(source_fields)
    retriever = GraphRetriever(FakeDriver(
        [a, b, x], [invalid, edge(b, x, "HAS_SHARED_CONCEPT", "m2")],
    ))
    assert retriever.retrieve([seed(a)])["paths"] == []
    assert retriever.retrieve([seed(b)])["paths"] == []


@pytest.mark.parametrize("limit_name", ["max_neighbors", "max_candidates"])
def test_truncation_can_hide_a_valid_longer_path(limit_name):
    a, b, c = node("a"), node("b"), node("c")
    rows = [edge(a, b, "RELEX_REL", "r1"), edge(b, c, "RELEX_REL", "r2")]
    retriever = GraphRetriever(FakeDriver([a, b, c], rows))
    full = retriever.retrieve([seed(a)])
    assert any(p["node_keys"][-1] == c[0]["key"] for p in full["paths"])
    limited = retriever.retrieve([seed(a)], {limit_name: 1})
    assert all(c[0]["key"] not in p["node_keys"] for p in limited["paths"])
    assert limited["truncated"] and limit_name in limited["diagnostics"]["limits_hit"]


def test_seed_fair_shares_candidate_budget_and_is_order_invariant():
    a, b, c, late, other = (node(key) for key in ("a", "b", "c", "late", "other"))
    driver = FakeDriver([a, b, c, late, other], [
        edge(a, b, "RELEX_REL", "r1"), edge(a, c, "RELEX_REL", "r2"),
        edge(late, other, "RELEX_REL", "r3"),
    ])
    retriever = GraphRetriever(driver)
    limits = TraversalLimits(max_candidates=2)
    current = retriever.retrieve([seed(a), seed(late)], limits)
    fair = retriever.retrieve([seed(a), seed(late)], limits, seed_fair=True)
    reversed_fair = retriever.retrieve([seed(late), seed(a)], limits, seed_fair=True)
    assert [p["seed_key"] for p in current["paths"]] == [seed(a)["node_key"]] * 2
    assert [p["seed_key"] for p in fair["paths"]] == [seed(a)["node_key"], seed(late)["node_key"]]
    assert fair == reversed_fair
    assert "max_candidates" in fair["diagnostics"]["limits_hit"]


def test_seed_fair_rotates_past_incomplete_concept_expansion():
    a, x = node("a"), node("x", concept=True)
    late, other = node("late"), node("other")
    driver = FakeDriver([a, x, late, other], [
        edge(a, x, "HAS_SHARED_CONCEPT", "m1"),
        edge(other, x, "HAS_SHARED_CONCEPT", "m2"),
        edge(late, other, "RELEX_REL", "r1"),
    ])
    result = GraphRetriever(driver).retrieve(
        [seed(a), seed(late)], TraversalLimits(max_relationships=2), seed_fair=True)
    assert [p["seed_key"] for p in result["paths"]] == [seed(late)["node_key"]]
    assert result["diagnostics"]["relationships_examined"] == 2


def test_production_candidate_budget_preserves_explicit_baseline():
    assert TraversalLimits().max_candidates == 100
    assert TraversalLimits(max_candidates=200).max_candidates == 200


class V2Driver(FakeDriver):
    def __init__(self, nodes, edges, markers):
        super().__init__(nodes, edges)
        self.markers = iter(markers)

    def run(self, query, **params):
        if "scv2_generation" in query:
            self.calls.append((query, params))
            return next(self.markers)
        return super().run(query, **params)


V2_MARKER = dict(fingerprint="kg-fingerprint", generation="current", catalog_sha256="catalog")


@pytest.mark.parametrize("namespace", (V2_NS, CORPUS30_SHARED_CONCEPTS_V2_NAMESPACE))
def test_v2_only_traverses_facts_and_one_complete_concept_bridge(namespace):
    a, b, c, other = [node(key, doc, namespace=namespace) for key, doc in zip("abcz", ("d1", "d2", "d2", "d3"))]
    x, y = [node(key, concept=True, namespace=namespace) for key in ("scv2:x", "scv2:y")]
    fields = dict(generation="current", factual=False, identity=False, fact_inheritance_allowed=False)
    for concept in (x, y):
        concept[0].update(fields)
    rows = [edge(h, t, "HAS_SHARED_CONCEPT", f"m{i}", entity_id=h[0]["entity_id"],
                 concept_id=t[0]["concept_id"], **fields)
            for i, (h, t) in enumerate(((a, x), (b, x), (b, y), (other, y)))]
    rows.extend((edge(b, c, "RELEX_REL", "fact"), edge(a, other, "SIMILAR_TO", "0-sim"),
                 edge(a, other, "RELEX_MENTIONS", "0-mentions")))
    driver = V2Driver([a, b, c, other, x, y], rows, [[V2_MARKER], [V2_MARKER]])
    retriever = GraphRetriever(driver, namespace=namespace, generation=SharedConceptsGeneration("current", "catalog"))
    result = retriever.retrieve([seed(a)])
    assert [[e["type"] for e in p["edges"]] for p in result["paths"]] == [
        ["HAS_SHARED_CONCEPT", "HAS_SHARED_CONCEPT"], ["HAS_SHARED_CONCEPT", "HAS_SHARED_CONCEPT", "RELEX_REL"]]
    assert [e["traversed_reverse"] for e in result["paths"][0]["edges"]] == [False, True]
    adjacency = [query for query, _ in driver.calls if "AS kind" in query]
    assert adjacency and all("SIMILAR_TO" not in query and "RELEX_MENTIONS" not in query for query in adjacency)


@pytest.mark.parametrize("markers", [
    [[]], [[V2_MARKER, V2_MARKER]], [[{**V2_MARKER, "catalog_sha256": "wrong"}]],
    [[V2_MARKER], [{**V2_MARKER, "generation": "next"}]],
])
def test_v2_rejects_missing_ambiguous_or_changed_publication_even_without_seeds(markers):
    driver = V2Driver([], [], markers)
    retriever = GraphRetriever(driver, namespace=V2_NS, generation=SharedConceptsGeneration("current", "catalog"))
    with pytest.raises(ValueError, match="differs from CURRENT"):
        retriever.retrieve([])
