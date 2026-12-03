import asyncio
import json
import signal
import threading
import tomllib
from contextlib import closing

import httpx
import numpy as np
import pytest

from cgraph import corpus200_ragas as pipeline, ragas_evaluation, ragas_testset
from cgraph.corpus200_ragas_api import RunStopped, Store
from cgraph.ragas_batch import (BatchCalls, BatchQuestions, BatchSettings, GENERATE_RULE, synthesize, task_key,
                                text_fields, verdict_shape)
from cgraph.ragas_router import Ledger, Router, RouterConfig
from test_corpus200_ragas import Encoding, FakeE5, SyntheticResponses, documents, llm_response, profile


@pytest.fixture
def routes():
    return RouterConfig.model_validate(tomllib.loads(ragas_testset.DEFAULT_ROUTER.read_text(encoding="utf-8")))


@pytest.fixture
def config():
    return pipeline.Config.model_validate(tomllib.loads(pipeline.DEFAULT_CONFIG.read_text(encoding="utf-8")))


def test_partial_batch_checkpoint_stops_and_resumes_only_missing(tmp_path, routes):
    stop = threading.Event()
    payloads = []
    path = tmp_path / "state.sqlite3"
    tasks = [(f"persistent-{index}", {"focus": f"topic {index}"}) for index in range(4)]
    source = {"sources": ["The full source must occur once per request."]}

    def transport(request):
        body = json.loads(request.content)
        prompt = body["messages"][-1]["content"]
        assert prompt.count(source["sources"][0]) == 1
        data = json.loads(prompt.split("\n", 1)[1])
        payloads.append(data)
        rows = [dict(id=row["id"], query=row["focus"], answer="An answer") for row in data["items"]]
        if len(payloads) == 1:
            stop.set()
            rows = [rows[0], rows[1], rows[1], dict(id="foreign", query="bad", answer="bad")]
        return llm_response({"items": rows})

    with httpx.Client(transport=httpx.MockTransport(transport)) as client:
        for resumed in (False, True):
            with (closing(Store(path)) as store,
                  closing(Ledger(tmp_path / "ledger.sqlite3", "test", "same-run", profile())) as ledger):
                gateway = Router(client, ledger, store, routes, Encoding(), 12, stop)
                calls = BatchCalls(gateway, store, BatchSettings(), stop)
                invoke = lambda: calls.items("generation", GENERATE_RULE, source, tasks,
                                             lambda item: text_fields(item, ("query", "answer")))
                if not resumed:
                    with pytest.raises(RunStopped):
                        invoke()
                    assert store.count("v3_generation") == 1
                    stop.clear()
                else:
                    output = invoke()
                    assert [row["item"]["query"] for row in output.values()] == [f"topic {i}" for i in range(4)]
                    assert invoke() == output
                    assert sum(gateway.stats()["status"].values()) == 2
    assert [len(row["items"]) for row in payloads] == [4, 3]
    assert payloads[1]["items"][0]["focus"] == "topic 1"


@pytest.mark.parametrize("provider_413", [False, True])
def test_batch_shrinks_without_truncating_sources(tmp_path, routes, provider_413):
    seen = []
    if not provider_413:
        routes = routes.model_copy(update={"models": {name: model.model_copy(update={"tpm": 1200})
                                                     for name, model in routes.models.items()}})
    text = "This is the whole text, including the final sentence."

    def transport(request):
        body = json.loads(request.content)
        data = json.loads(body["messages"][-1]["content"].split("\n", 1)[1])
        assert data["sources"] == [text]
        seen.append(len(data["items"]))
        if provider_413 and seen == [4]:
            return httpx.Response(413)
        return llm_response({"items": [dict(id=item["id"], query="Question?", answer="Answer.")
                                        for item in data["items"]]})

    stop = threading.Event()
    with (closing(Store(":memory:")) as store,
          closing(Ledger(tmp_path / "ledger.sqlite3", "test", "run", profile())) as ledger,
          httpx.Client(transport=httpx.MockTransport(transport)) as client):
        gateway = Router(client, ledger, store, routes, Encoding(), 12, stop)
        calls = BatchCalls(gateway, store, BatchSettings(), stop)
        result = calls.items("generation", "Generate", {"sources": [text]},
                             [(str(index), {"focus": str(index)}) for index in range(4)],
                             lambda item: text_fields(item, ("query", "answer")))
        assert all("item" in row for row in result.values())
        assert seen == ([4, 2, 2] if provider_413 else [2, 2])


class FixtureEmbeddings:
    def __init__(self):
        self.vectors = {}

    def embed_documents(self, texts):
        for text in texts:
            if text not in self.vectors:
                self.vectors[text] = np.eye(32)[len(self.vectors)]
        return [self.vectors[text] for text in texts]


class Progress:
    def update(self, n=1):
        pass


def test_duplicates_run_before_batch_verification_and_rejected_peer_does_not_poison(tmp_path, config, routes):
    category, view, _, _ = next(ragas_evaluation.fixture())
    from ragas.dataset_schema import SingleTurnSample

    context = view.nodes[0].properties["page_content"]
    source_id = view.nodes[0].properties["document_metadata"]["document_id"]
    first_quote, second_quote = context.split(". ")[:2]
    requests = []

    def transport(request):
        prompt = json.loads(request.content)["messages"][-1]["content"]
        assert prompt.count(context) == 1
        if prompt.startswith("Check a candidate"):
            item = json.loads(prompt.split("Category and data follow:\n")[-1])
            requests.append([item["answer"]])
            return llm_response(dict(english=True, grounded=item["answer"] != "Wrong", equivalent=True,
                                     needed_document_ids=[source_id],
                                     quotes=[dict(document_id=source_id, quote=first_quote + ".")]))
        data = json.loads(prompt.split("\n", 1)[1])
        requests.append([item["answer"] for item in data["items"]])
        return llm_response({"items": [dict(id=item["id"], english=True, grounded=item["answer"] != "Wrong",
                                            equivalent=True, needed_document_ids=[source_id],
                                            quotes=[dict(document_id=source_id, quote=(first_quote if "cedar" in
                                                                                        item["question"] else second_quote) + ".")])
                                        for item in data["items"]]})

    rows = [("f1", "How much was retained by cedar?", "Wrong"),
            ("f2", "How much was retained by cedar?", "Right"),
            ("f3", "What did the granite retain in the test?", "Different"),
            ("f4", "How much was retained by cedar?", "Another")]
    stop = threading.Event()
    with (closing(Store(":memory:")) as store, closing(Ledger(tmp_path / "ledger.sqlite3", "test", "run", profile())) as ledger,
          httpx.Client(transport=httpx.MockTransport(transport)) as client):
        gateway = Router(client, ledger, store, routes, Encoding(), 12, stop)
        quota = {category: {"original": 4, "paraphrase": 0}}
        questions = BatchQuestions(store, config, quota, FixtureEmbeddings(), None, gateway, 2, stop,
                                   lambda _: None, settings=BatchSettings())
        candidates = [(key, pipeline.question_row(key, category, SingleTurnSample(
            user_input=question, reference=answer, reference_contexts=[context]), view), None)
            for key, question, answer in rows]
        questions.adjudicate(candidates, category, "original", Progress())
        assert requests == [["Wrong", "Different"], ["Right"]]
        assert store.get("candidate", "f1")["reason"] == "grounding"
        assert store.get("candidate", "f4")["reason"] == "lexical_duplicate"
        assert {row["question_id"] for row in store.rows("question")} == {"f2", "f3"}


def test_verdict_shape_and_quality_guards_are_individual():
    item = dict(english=True, grounded=True, equivalent=False, needed_document_ids=["a"],
                quotes=[dict(document_id="a", quote="The red sample retained 15 grams.")])
    assert verdict_shape(item)
    row = dict(document_ids=["a", "b"], contexts=[])
    with pytest.raises(pipeline.InvalidResult, match="source_necessity"):
        pipeline.verify_verdict(item, row)
    with pytest.raises(pipeline.InvalidResult, match="paraphrase_equivalence"):
        pipeline.verify_verdict(item, row, {"question": "Original?"})
    assert not verdict_shape(item | {"english": 1})


def test_local_property_batches_and_resumes_without_reextracting():
    from cgraph.corpus200_ragas_graph import source_node
    from cgraph.ragas_local import graph_property

    rows = [source_node(dict(document_id=str(index), text=f"Source {index}", title="Local",
                             text_sha256=str(index))) for index in range(5)]
    stop = threading.Event()
    calls = []

    async def engine(texts):
        calls.append(texts)
        if len(calls) == 1:
            stop.set()
        return [[text] for text in texts], len(texts)

    with closing(Store(":memory:")) as store:
        args = (rows, "entities", "page_content", store, engine, 3, stop, lambda _: None)
        with pytest.raises(RunStopped):
            asyncio.run(graph_property(*args))
        assert store.count("graph_entities") == 3
        stop.clear()
        asyncio.run(graph_property(*args))
        assert calls == [["Source 0", "Source 1", "Source 2"], ["Source 3", "Source 4"]]
        assert all(node.properties["entities"] == [node.properties["page_content"]] for node in rows)


def test_generation_reuses_raw_v2_slot_in_same_ragas_job(tmp_path, routes):
    from ragas.dataset_schema import SingleTurnSample

    from cgraph.corpus200_ragas_graph import Single

    category, view, scenarios, _ = next(ragas_evaluation.fixture())
    context = view.nodes[0].properties["page_content"]
    hits = []

    def transport(request):
        body = json.loads(request.content)
        data = json.loads(body["messages"][-1]["content"].split("\n", 1)[1])
        hits.append([item["focus"] for item in data["items"]])
        return llm_response({"items": [dict(id=item["id"], query=item["focus"], answer="Fixed answer")
                                        for item in data["items"]]})

    stop = threading.Event()
    with (closing(Store(":memory:")) as store,
          closing(Ledger(tmp_path / "ledger.sqlite3", "test", "run", profile())) as ledger,
          httpx.Client(transport=httpx.MockTransport(transport)) as client):
        gateway = Router(client, ledger, store, routes, Encoding(), 12, stop)
        synth = Single(llm=None)
        calls = BatchCalls(gateway, store, BatchSettings(), stop)
        original = SingleTurnSample(user_input="Preserved question?", reference="Preserved answer.",
                                    reference_contexts=[context])
        store.put("raw_sample", task_key("job", scenarios[1]), original.model_dump(mode="json"))
        first = synthesize(synth, "job", category, scenarios, calls)
        second = synthesize(synth, "job", category, scenarios, calls)
        assert first[1] == original and second == first
        assert hits == [[scenarios[index].term for index in (0, 2, 3)]]


def test_paraphrases_pack_keeps_answer_and_revalidates_equivalence(tmp_path, config, routes):
    from ragas.dataset_schema import SingleTurnSample

    category, view, _, _ = next(ragas_evaluation.fixture())
    context = view.nodes[0].properties["page_content"]
    source_id = view.nodes[0].properties["document_metadata"]["document_id"]
    quote = context.split(". ")[0] + "."
    hits = []

    def transport(request):
        prompt = json.loads(request.content)["messages"][-1]["content"]
        data = json.loads(prompt.split("\n", 1)[1])
        if prompt.startswith("Rewrite each"):
            hits.append(("rewrite", len(data["items"])))
            return llm_response({"items": [{"id": item["id"], "question": text} for item, text in
                                           zip(data["items"], ("Report the cedar reading in grams.",
                                                               "How many grams were recorded for the granite?"),
                                               strict=True)]})
        assert prompt.count(context) == 1
        hits.append(("verify", len(data["items"])))
        return llm_response({"items": [dict(id=item["id"], english=True, grounded=True,
                                            equivalent="cedar" in item["question"], needed_document_ids=[source_id],
                                            quotes=[dict(document_id=source_id, quote=quote)])
                                        for item in data["items"]]})

    stop = threading.Event()
    with (closing(Store(":memory:")) as store,
          closing(Ledger(tmp_path / "ledger.sqlite3", "test", "run", profile())) as ledger,
          httpx.Client(transport=httpx.MockTransport(transport)) as client):
        gateway = Router(client, ledger, store, routes, Encoding(), 12, stop)
        quota = {category: {"original": 2, "paraphrase": 2}}
        config = config.model_copy(update={"paraphrase_attempts": 1})
        questions = BatchQuestions(store, config, quota, FixtureEmbeddings(), None, gateway, 2, stop,
                                   lambda _: None, settings=BatchSettings())
        originals = [pipeline.question_row(f"q-{index}", category, SingleTurnSample(
            user_input=question, reference=expected, reference_contexts=[context]), view)
            for index, (question, expected) in enumerate((
                ("What mass was retained on the cedar beam?", "11 grams."),
                ("What was the test result for the granite slab?", "17 grams."),
            ))]
        questions.rewrite_pack(originals, category, Progress())
        assert hits == [("rewrite", 2), ("verify", 2)]
        accepted = store.rows("question")
        assert len(accepted) == 1
        assert accepted[0]["question_id"] == "p-0" and accepted[0]["reference_answer"] == "11 grams."
        assert store.get("candidate", "paraphrase:q-1:0")["reason"] == "paraphrase_equivalence"


def test_v3_entrypoint_builds_new_graph_with_local_ner_and_finishes(tmp_path, monkeypatch, documents, config, routes):
    from cgraph import corpus200_ragas_graph as graph, ragas_local

    calls = []
    stock = SyntheticResponses(documents)

    class LocalNER:
        def __init__(self, _model, size, _stop):
            self.batch_size = size

        def extract(self, texts):
            calls.append(("ner_local", len(texts)))
            return [["seal", "chamber", "minerals", stock.texts[text]] for text in texts], len(texts)

    class Embedding(FakeE5):
        def __init__(self, path, store, executor, stop):
            super().__init__(path, store, executor, stop)
            self.executor = executor

        def embed_documents(self, texts):
            return [self.embed_query(text) for text in texts]

        async def aembed_documents(self, texts):
            calls.append(("e5_local", len(texts)))
            return self.embed_documents(texts)

    def transport(request):
        prompt = json.loads(request.content)["messages"][-1]["content"]
        assert not prompt.startswith("Extract the named entities")
        if prompt.startswith("Ask a ") or prompt.startswith("Check every item") or prompt.startswith("Rewrite each"):
            batch = json.loads(prompt.split("\n", 1)[1])
            rows = []
            if prompt.startswith("Ask a "):
                contexts = [pipeline.HOP_MARKER.sub("", context) for context in batch["sources"]]
                names = " and ".join(stock.texts[text] for text in contexts)
                stem = ("What mass was measured for" if len(contexts) == 1 else
                        "How do the reports compare for" if "higher-level" in prompt else "What were the results for")
                calls.append(("generation", len(batch["items"])))
                if sum(role == "generation" for role, _ in calls) == 1:
                    signal.raise_signal(signal.SIGINT)
                rows = [dict(id=item["id"], query=f"{stem} flask colors {names}?",
                             answer=" ".join(contexts)) for item in batch["items"]]
            elif prompt.startswith("Check every item"):
                rows = [dict(stock.answer("Check a candidate\nCategory and data follow:\n" +
                                         json.dumps(item | {"documents": batch["documents"]})), id=item["id"])
                        for item in batch["items"]]
            else:
                rows = [dict(id=item["id"], question="Report retained powder measurements for " +
                             item["question"].split("flask colors ")[-1]) for item in batch["items"]]
            return llm_response({"items": rows})
        assert "--------EXAMPLES-----------" not in prompt
        return llm_response(stock.answer(prompt))

    monkeypatch.setenv("RAGAS_DO_NOT_TRACK", "true")
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.setattr(pipeline, "http_client", lambda *_: httpx.Client(transport=httpx.MockTransport(transport)))
    monkeypatch.setattr(pipeline, "secret", lambda: "synthetic")
    monkeypatch.setattr(pipeline, "verified_embedding", lambda *_: None)
    monkeypatch.setattr(pipeline, "tokenizer", Encoding)
    monkeypatch.setattr(graph, "LocalE5", Embedding)
    monkeypatch.setattr(ragas_local, "LocalNER", LocalNER)
    config = config.model_copy(update={"lexical_duplicate_threshold": 0.99})
    routes = routes.model_copy(update={"models": {name: model.model_copy(update={"rpm": 600, "tpm": 250000})
                                                  for name, model in routes.models.items()}})
    output = tmp_path / "run"
    args = ["--output", str(output), "--quota-db", str(tmp_path / "ledger.sqlite3"), "--confirm-free-tier"]
    assert pipeline.run(ragas_testset.parse_args(args + ["--count", "4"]), config, documents, "synthetic",
                        routing=routes, batch=BatchSettings()) == 130
    interrupted = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert interrupted["status"] == "INTERRUPTED"
    with closing(Store(output / "state.sqlite3")) as store:
        assert store.get("stage", "graph") is not None
        assert store.count("v3_generation") >= 3 and store.count("question") == 0
    assert pipeline.run(ragas_testset.parse_args(args + ["--resume"]), config, documents, "synthetic",
                        routing=routes, batch=BatchSettings()) == 0
    result = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert result["schema_version"] == 3 and result["status"] == "PASS"
    assert calls.count(("ner_local", 4)) == calls.count(("e5_local", 4)) == 1
    assert any(role == "generation" and size >= 3 for role, size in calls)
    assert sum(role == "generation" for role, _ in calls) == 3
    progress = list(calls)
    assert pipeline.run(ragas_testset.parse_args(args + ["--resume"]), config, documents, "synthetic",
                        routing=routes, batch=BatchSettings()) == 0
    assert progress == calls
