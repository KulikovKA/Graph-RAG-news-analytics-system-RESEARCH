
from contextlib import nullcontext
from copy import deepcopy
import gc
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter
import sys
import weakref

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import research_corpus_increment as increment
import corpus_graph_v2 as v2
import corpus_graph_v2_neo4j as neo
from corpus_graph_v2_inputs import check_delta_recipe
from shared_concepts_v2_pipeline import load_checked, write_checked
from corpus_graph_v2_inputs import ResourceBudgetExceeded
from test_corpus_graph_v2 import MemoryNeo4j


def work(wid, title, words, doi=None):
    return dict(id=f"https://openalex.org/{wid}", doi=doi, title=title, publication_year=2025,
                language="en", type="article", is_retracted=False,
                primary_topic=dict(id="https://openalex.org/T42", field=dict(id="18", display_name="Engineering")),
                abstract_inverted_index={word: [i] for i, word in enumerate(words.split())})


def documents(*works):
    docs = [increment.select_document(row, ["T42"]) for row in works]
    return {doc["document_id"]: doc for doc in docs}


def test_discovery_checkpoint_deduplicates_and_resumes(tmp_path):
    original = work("W1", "Original paper", "first original test abstract", "https://doi.org/10.0000/paper")
    fresh = work("W4", "Woodwork project", "planks hammers nails benches")
    last = work("W6", "Second document", "screwdrivers pliers rulers adhesives")
    same_id = work("W1", "Different title", "foo bar baz quux")
    same_doi = work("W2", "Unrelated headline", "pointy leaves green veins", "10.0000/PAPER")
    same_text = work("W3", "Novel headline", "first original test abstract")
    bad = dict(fresh, is_retracted=True)
    same_as_fresh = dict(fresh, id="https://openalex.org/W5")
    calls = []

    def page(endpoint, params):
        assert endpoint == "works"
        assert "primary_topic.id:T42" in params["filter"]
        cursor = params["cursor"]
        calls.append(cursor)
        if cursor == "*":
            return {"results": [same_id, same_doi, same_text, bad, fresh], "meta": {"next_cursor": "next"}}
        if len(calls) == 2:
            raise RuntimeError("synthetic OpenAlex failure")
        return {"results": [same_as_fresh, last], "meta": {"next_cursor": None}}

    client = SimpleNamespace(get=page)
    config = increment.settings(2, ["T42"])
    checkpoint = tmp_path / "discovery.json"
    run = lambda: increment.discover(checkpoint, documents(original), config, client, lambda *_: None)
    with pytest.raises(RuntimeError):
        run()
    assert load_checked(checkpoint)["cursor"] == "next"
    result = run()
    assert result["pages"] == 2
    assert result["duplicates"] == 4
    assert result["skipped"] == 1
    assert [d["document_id"] for d in result["documents"]] == ["W4", "W6"]
    assert run() == result
    assert calls == ["*", "next", "next"]


def test_repeat_cursor_rejected_even_when_page_has_valid_document(tmp_path):
    client = SimpleNamespace(get=lambda *_: {
        "results": [work("W2", "Sample", "experimental synthetic text")],
        "meta": {"next_cursor": "*"},
    })
    checkpoint = tmp_path / "discovery.json"
    with pytest.raises(ValueError, match="cursor"):
        increment.discover(checkpoint, {}, increment.settings(1, ["T42"]), client, lambda *_: None)
    assert not checkpoint.exists()


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    store = MemoryNeo4j()
    target = neo.Target(neo.SHARED_URI, neo.SHARED_DATABASE, neo.SHARED_CONTAINER, True)
    graph = tmp_path / "graph"
    graph.mkdir()
    state = dict(request="parent", generation="parent", target=target.record())
    write_checked(graph / "CURRENT.json", state)
    parent = graph / "generations" / state["request"]
    parent.mkdir(parents=True)
    write_checked(parent / "source.json", {"documents": documents(work("W1", "Base", "existing archived work"))})
    monkeypatch.setattr(increment, "CORPUS200_OUTPUT", graph)
    monkeypatch.setattr(increment, "BASELINE_DOCUMENTS", 1)
    monkeypatch.setattr(increment, "check_runtime", lambda *_: None)
    monkeypatch.setattr(neo, "verify", lambda *_: {})
    monkeypatch.setattr(v2, "saved_payload", lambda *_: {
        "expected": {"nodes": {"RELEXDocument": 1}, "relationships": {}},
    })
    return graph, store, target


def test_empty_operation_has_no_model_or_publish_and_replays(pipeline, monkeypatch):
    graph, store, target = pipeline
    calls = []
    def no_documents(*args):
        calls.append(args)
        return {"results": [], "meta": {"next_cursor": None}}
    client = SimpleNamespace(get=no_documents, session=nullcontext())
    def unexpected(*_args, **_kwargs):
        pytest.fail("model or publication after empty discovery")
    monkeypatch.setattr(increment.upstream, "configure", unexpected)
    monkeypatch.setattr(v2, "run_graph", unexpected)
    options = {"threads": 2}
    job = "a" * 64
    config = increment.settings(1, ["T42"])
    with pytest.raises(ValueError, match="identifier"):
        increment.operation("../no", config, options, connect=lambda _: store)
    before = (graph / "CURRENT.json").read_bytes()
    kwargs = dict(connect=lambda _: store, client_factory=lambda: client)
    initial = increment.operation(job, config, options, **kwargs)
    assert initial["metrics"]["documents_new"] == 0
    assert increment.operation(job, config, options, **kwargs) == initial
    assert (graph / "CURRENT.json").read_bytes() == before
    assert len(calls) == 1


def test_staged_empty_replay_and_corrupt_discovery(pipeline, monkeypatch):
    graph, store, _ = pipeline
    expected = {"nodes": {"RELEXDocument": 1}, "relationships": {}}
    monkeypatch.setattr(neo, "verify", lambda *_: {"counts": expected})
    monkeypatch.setattr(v2, "saved_payload", lambda *_, **_kwargs: {"expected": expected})
    calls = []

    def get(*args):
        calls.append(args)
        return {"results": [], "meta": {"next_cursor": None}}

    monkeypatch.setattr(increment, "OpenAlexClient", lambda: SimpleNamespace(get=get, session=nullcontext()))
    monkeypatch.setattr(increment.upstream, "configure", lambda *_: pytest.fail("Inference not expected"))
    monkeypatch.setattr(v2, "run_graph", lambda *_: pytest.fail("Graph write not expected"))
    job = "e" * 64
    config = increment.settings(1, ["T42"])
    before = (graph / "CURRENT.json").read_bytes()

    def invoke(phase):
        increment.staged_operation(job, config, {"threads": 2}, phase, connect=lambda _: store,
                                   e5_model=None, emit=lambda *_: None)

    with pytest.raises(ValueError, match="phases are incomplete"):
        invoke("ner")
    invoke("discovery")
    invoke("discovery")
    discovery = graph / "increments" / job / "discovery.json"
    original = discovery.read_bytes()
    write_checked(discovery, load_checked(discovery) | {"duplicates": 1})
    with pytest.raises(ValueError, match="Discovery checkpoint changed"):
        invoke("ner")
    discovery.write_bytes(original)
    for phase in increment.PHASES[1:]:
        invoke(phase)
    invoke("publish")
    result = load_checked(discovery.with_name("result.json"))
    assert result["generation"] == "parent" and result["metrics"]["documents_new"] == 0
    assert len(calls) == 1
    assert (graph / "CURRENT.json").read_bytes() == before and not store.writes


def test_operation_replays_after_commit_before_completion_record(pipeline, monkeypatch):
    graph, store, target = pipeline
    job = "b" * 64
    config, options = increment.settings(1, ["T42"]), {"threads": 2}
    calls = []
    payload_refs = []
    class ParentPayload(dict):
        pass

    real_saved_payload = v2.saved_payload

    def tracked_payload(*args):
        payload = ParentPayload(real_saved_payload(*args))
        payload_refs.append(weakref.ref(payload))
        return payload

    monkeypatch.setattr(v2, "saved_payload", tracked_payload)

    def get(*_):
        calls.append("api")
        return {"results": [work("W2", "Distinct research", "dogs cats mice reptiles")],
                "meta": {"next_cursor": None}}
    client = SimpleNamespace(get=get, session=nullcontext())
    monkeypatch.setattr(increment.upstream, "configure", lambda _: {"model": "fake"})

    def prepare(folder, parent, docs, *_):
        gc.collect()
        assert payload_refs[-1]() is None
        assert [d["document_id"] for d in docs] == ["W2"]
        assert parent == "parent"
        calls.append("inference")
        delta = folder / "delta"
        delta.mkdir()
        (delta / "manifest.json").touch()
        return delta

    monkeypatch.setattr(increment, "prepare_delta", prepare)
    monkeypatch.setattr(increment, "delta_identity", lambda _: dict(base_generation="parent"))
    request = v2.graph_request(target, dict(base_generation="parent"))
    def publish(_store, received, output, *_args, **_kwargs):
        assert received == target
        path = output / "CURRENT.json"
        if load_checked(path)["generation"] == "parent":
            calls.append("publish")
            write_checked(path, dict(request=request, generation="child", target=target.record()))
            raise InterruptedError("simulated commit acknowledgement loss")
        calls.append("verify")
        return {"counts": {"nodes": {"RELEXDocument": 2, "RELEXConcept": 1}, "relationships": {}}}
    monkeypatch.setattr(v2, "run_graph", publish)
    kwargs = dict(connect=lambda _: store, client_factory=lambda: client)
    with pytest.raises(InterruptedError):
        increment.operation(job, config, options, **kwargs)
    final = increment.operation(job, config, options, **kwargs)
    assert final["attempts"] == 2 and final["errors"] == 1
    assert final["metrics"]["documents_total"] == 2
    assert final["generation"] == "child"
    assert increment.operation(job, config, options, **kwargs) == final
    with pytest.raises(ValueError, match="different configuration"):
        increment.operation(job, config | {"count": 2}, options, **kwargs)
    assert calls == ["api", "inference", "publish", "verify"]


def test_cpu_wheel_compatibility_requires_same_recipe():
    expected = {"versions": {"torch": "2.11.0", "numpy": "2.4.1"}, "window": "S1"}
    actual = deepcopy(expected)
    actual["versions"]["torch"] += "+cpu"
    check_delta_recipe(expected, actual, platform="linux")
    with pytest.raises(ValueError):
        check_delta_recipe(expected, actual, platform="win32")
    with pytest.raises(ValueError):
        check_delta_recipe(expected, actual | {"window": "other"}, platform="linux")


def test_resource_budget_failure_retains_measured_rss_without_traceback_text():
    error = ResourceBudgetExceeded(2**31, 2**31 - 1, 4.12345, 1800)
    failure = increment.safe_failure(error, "embeddings")
    assert failure == {
        "stage": "embeddings",
        "exception_type": "ResourceBudgetExceeded",
        "code": "resource_budget",
        "rss_bytes": 2**31,
        "rss_limit_bytes": 2**31 - 1,
        "elapsed_seconds": 4.123,
        "time_limit_seconds": 1800,
    }
    assert "Shared Concepts V2 resource budget reached" in str(error)


def test_neo4j_lock_memory_rejection_and_rollback(monkeypatch):
    store = MemoryNeo4j()
    ns = v2.NAMESPACE
    key = ns + ":document"
    old = dict(label="RELEXDocument", properties=dict(key=key, namespace=ns, scv2_generation="old",
                                                       text="immutable provenance"))
    new = old | {"properties": old["properties"] | {"scv2_generation": "new"}}
    before = dict(nodes={key: old}, edges={}, anchor=key, generation="old",
                  expected=dict(nodes={"RELEXDocument": 1}, relationships={}))
    after = before | dict(nodes={key: new}, generation="new")
    store.nodes = deepcopy(before["nodes"])
    assert neo.append_properties(before, after)[2][0]["properties"] == {"key": key, "scv2_generation": "new"}
    with monkeypatch.context() as patch:
        patch.setattr(neo, "APPEND_MAX_BYTES", 0)
        with pytest.raises(neo.AppendBudgetExceeded):
            neo.publish_append(store, "neo4j", before, after)
    assert store.writes == 0

    orig = store.run
    seen = []
    def fail_after_mutation(query, **kwargs):
        if "_scv2_append_lock" in query:
            seen.append("lock")
        answer = orig(query, **kwargs)
        if "SET n += row.properties" in query:
            assert seen == ["lock"]
            seen.append("write")
            raise MemoryError("fake Neo4j transaction memory failure")
        return answer
    with monkeypatch.context() as patch:
        patch.setattr(store, "run", fail_after_mutation)
        with pytest.raises(MemoryError):
            neo.publish_append(store, "neo4j", before, after)
    assert seen == ["lock", "write"]
    assert store.nodes == before["nodes"]
    assert neo.publish_append(store, "neo4j", before, after)["mutations"] == 1
    assert neo.publish_append(store, "neo4j", before, after)["mutations"] == 0
    assert store.nodes == after["nodes"]


def test_neo4j_rechecks_generation_after_competing_commit(monkeypatch):
    store = MemoryNeo4j()
    ns = v2.NAMESPACE
    key = ns + ":anchor"

    def payload(generation):
        row = dict(label="RELEXDocument", properties=dict(key=key, namespace=ns, scv2_generation=generation))
        return dict(nodes={key: row}, edges={}, anchor=key, generation=generation,
                    expected=dict(nodes={"RELEXDocument": 1}, relationships={}))

    parent, first, conflicting = map(payload, ("parent", "first", "conflicting"))
    store.nodes = deepcopy(parent["nodes"])
    execute_write = store.execute_write

    def competing_commit(transaction):
        # Другой писатель завершил commit между читающим preflight и блокировкой.
        store.nodes = deepcopy(first["nodes"])
        return execute_write(transaction)

    monkeypatch.setattr(store, "execute_write", competing_commit)
    with pytest.raises(ValueError, match="parent generation"):
        neo.publish_append(store, "neo4j", parent, conflicting)
    assert store.nodes == first["nodes"]
    assert store.writes == 0
