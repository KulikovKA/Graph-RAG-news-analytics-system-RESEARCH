from copy import deepcopy

import pytest

from test_corpus_graph_v2 import MemoryNeo4j, db, sources, v2
import research_corpus_increment as increment
from shared_concepts_v2_pipeline import load_checked, write_checked


def test_corpus200_sequential_checkpoint_smoke(tmp_path, monkeypatch):
    corpus = [{"document_id": f"W{i}", "text_sha256": str(i)} for i in range(200)]
    monkeypatch.setattr(increment, "corpus200_documents", lambda: corpus)
    output = tmp_path / "generation"
    monkeypatch.setattr(increment, "CORPUS200_OUTPUT", output)
    monkeypatch.setattr(increment, "check_models", lambda *_: None)
    monkeypatch.setattr(increment, "check_runtime", lambda *_: None)
    monkeypatch.setattr(increment.upstream, "configure", lambda _: {})
    target = db.CORPUS200_TARGET
    store = MemoryNeo4j()
    extracted = []
    seen = []

    def prepare(folder, parent, docs, *_):
        extracted.extend(doc["document_id"] for doc in docs)
        return folder / "delta"

    def run(_driver, location, folder, *_args, corpus200_order, **_kwargs):
        assert store is _driver and target == location
        assert corpus200_order == [(doc["document_id"], doc["text_sha256"])
                                   for doc in corpus[:len(corpus200_order)]]
        count = len(corpus200_order)
        seen.append(count)
        key = db.NAMESPACE + ":W0"
        nodes = {
            db.NAMESPACE + ":" + doc: {"label": "RELEXDocument", "properties": {
                "key": db.NAMESPACE + ":" + doc, "namespace": db.NAMESPACE,
                "document_id": doc,
            }}
            for doc, _ in corpus200_order
        }
        nodes[key]["properties"]["scv2_generation"] = str(count)
        payload = dict(nodes=nodes, edges={}, anchor=key, generation=str(count),
                       expected=db.count_payload(nodes, {}))
        previous = getattr(run, "payload", None)
        result = db.publish_append(store, target.database, previous, payload)
        run.payload = deepcopy(payload)
        write_checked(folder / "CURRENT.json", dict(documents=count, request=str(count),
                      generation=str(count), target=target.record()))
        return result

    monkeypatch.setattr(increment, "prepare_delta", prepare)
    monkeypatch.setattr(increment.v2, "run_graph", run)
    opts = {"threads": 2}
    with pytest.raises(ValueError, match="in order"):
        increment.corpus200_operation("f" * 64, 2, 2, opts, connect=lambda _: store)
    for batch in range(1, 5):
        job = str(batch) * 64
        result = increment.corpus200_operation(job, batch, 2, opts, connect=lambda _: store)
        assert result["metrics"]["documents_new"] == 50
        assert result["metrics"]["documents_total"] == batch * 50
        assert increment.corpus200_operation(job, batch, 2, opts, connect=lambda _: store) == result
    assert seen == [50, 100, 150, 200]
    assert extracted == [doc["document_id"] for doc in corpus]
    assert load_checked(output / "CURRENT.json")["documents"] == 200


def test_atomic_corpus200_bootstrap_rejects_over_budget_before_write():
    store = MemoryNeo4j()
    key = db.NAMESPACE + ":W1"
    nodes = {key: dict(label="RELEXDocument", properties=dict(key=key, namespace=db.NAMESPACE))}
    payload = dict(nodes=nodes, edges={}, expected=db.count_payload(nodes, {}))
    with pytest.raises(db.AppendBudgetExceeded):
        db.publish_append(store, "neo4j", None, payload, max_bytes=1)
    assert store.writes == 0


@pytest.mark.parametrize("staged", [False, True])
def test_corpus200_bootstrap_resumes_with_existing_catalog(tmp_path, monkeypatch, staged):
    store = MemoryNeo4j()
    target = db.CORPUS200_TARGET
    output = tmp_path / "corpus200"
    delta = tmp_path / "delta"
    options = dict(threads=1, max_seconds=30, max_rss=2**30, checkpoint_every=1)
    config = v2.approved_config()
    batch = sources("ab")
    for doc in batch.source["documents"].values():
        doc["text_sha256"] = doc["document_id"]
    monkeypatch.setattr(v2, "delta_identity", lambda _: dict(base_generation=None, input_sha256={}))

    def batch_inputs(_delta, _plan, previous, *_):
        assert previous.source["documents"] == {}
        return batch

    monkeypatch.setattr(v2, "delta_inputs", batch_inputs)

    def invoke():
        return v2.run_graph(store, target, output, config, options, delta=delta,
                            corpus200_order=[(key, doc["text_sha256"])
                                             for key, doc in batch.source["documents"].items()],
                            phase="publish" if staged else None)

    if staged:
        order = [(key, doc["text_sha256"]) for key, doc in batch.source["documents"].items()]
        with pytest.raises(ValueError, match="pending request"):
            v2.run_graph(None, target, output, config, options, delta=delta, corpus200_order=order,
                         phase="shared_concepts")
        for phase in ("embeddings", "shared_concepts"):
            v2.run_graph(store, target, output, config, options, delta=delta, corpus200_order=order, phase=phase)
        with pytest.raises(FileNotFoundError, match="validation.json"):
            invoke()
        v2.run_graph(None, target, output, config, options, delta=delta, corpus200_order=order,
                     phase="validation")
        assert store.writes == 0
        assert not (output / "CURRENT.json").exists()
    with monkeypatch.context() as patch:
        real_write = v2.write_checked

        def interrupt(path, record):
            if path.name == "CURRENT.json":
                raise InterruptedError("commit completed")
            real_write(path, record)

        patch.setattr(v2, "write_checked", interrupt)
        with pytest.raises(InterruptedError):
            invoke()
    assert (output / "PENDING.json").is_file()
    assert not (output / "CURRENT.json").exists()
    writes = store.writes
    assert invoke()["mutations"] == 0
    assert store.writes == writes
    assert load_checked(output / "CURRENT.json")["documents"] == 2
    assert not (output / "PENDING.json").exists()

    parent = load_checked(output / "CURRENT.json")
    extended = sources("abc")
    for doc in extended.source["documents"].values():
        doc["text_sha256"] = doc["document_id"]
    monkeypatch.setattr(v2, "delta_identity", lambda _: dict(base_generation=parent["generation"], input_sha256={}))
    monkeypatch.setattr(v2, "delta_inputs", lambda *_: extended)
    result = v2.run_graph(store, target, output, config, options, delta=tmp_path / "openalex")
    current = load_checked(output / "CURRENT.json")
    assert current["target"] == parent["target"] == db.CORPUS200_TARGET.record()
    assert result["counts"]["nodes"]["RELEXDocument"] == 3
    previous_catalog = load_checked(output / "generations" / parent["request"] / "catalog/catalog.json")
    catalog = load_checked(output / "generations" / current["request"] / "catalog/catalog.json")
    assert catalog["identity"]["namespace"] == previous_catalog["identity"]["namespace"]
    assert catalog["identity"]["parent"][0] == parent["generation"]


def test_openalex_waits_until_frozen_baseline_is_complete(tmp_path, monkeypatch):
    output = tmp_path / "production"
    output.mkdir()
    monkeypatch.setattr(increment, "CORPUS200_OUTPUT", output)
    current = dict(request="third", generation="third", target=db.CORPUS200_TARGET.record())

    def forbidden(*_):
        pytest.fail("Neo4j or OpenAlex accessed before the frozen baseline was complete")

    def invoke():
        return increment.operation("a" * 64, increment.settings(1, ["T42"]), {},
                                   connect=forbidden, client_factory=forbidden)

    with pytest.raises(ValueError, match="four Corpus200 batches"):
        invoke()
    write_checked(output / "CURRENT.json", current)
    monkeypatch.setattr(increment, "check_runtime", lambda *_: None)
    monkeypatch.setattr(v2, "saved_payload", lambda *_: {"expected": {"nodes": {"RELEXDocument": 150}}})
    with pytest.raises(ValueError, match="four Corpus200 batches"):
        invoke()
