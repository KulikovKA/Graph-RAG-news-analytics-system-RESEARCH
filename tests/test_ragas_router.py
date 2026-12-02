import json
import threading
import tomllib
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from hashlib import sha256

import httpx
import pytest

from cgraph import ragas_testset
from cgraph.corpus200_ragas_api import ProviderError, RunStopped, Store
from cgraph.ragas_router import Ledger, Router, RouterConfig
from test_corpus200_ragas import Clock, Encoding, llm_response, profile


@pytest.fixture
def routing():
    return RouterConfig.model_validate(tomllib.loads(ragas_testset.DEFAULT_ROUTER.read_text(encoding="utf-8")))


def test_roles_fallback_on_429_persists_across_run_and_cache(tmp_path, routing):
    clock = Clock()
    sent = []

    def transport(request):
        body = json.loads(request.content)
        name = body["model"]
        sent.append((name, clock.time(), body.get("reasoning_effort")))
        if name == "openai/gpt-oss-120b" and len(sent) == 1:
            return httpx.Response(429, headers={"Retry-After": "120"}, text="daily limits (TPD)")
        return llm_response({"model": name})

    path = tmp_path / "global.sqlite3"
    base = profile()
    with httpx.Client(transport=httpx.MockTransport(transport)) as client:
        with closing(Store(tmp_path / "first.sqlite3")) as store, closing(Ledger(path, "org", "first", base,
                                                                                clock=clock.time)) as ledger:
            router = Router(client, ledger, store, routing, Encoding(), 12, threading.Event())
            assert router.object("same prompt", system="JSON", role="validation")["model"] == "qwen/qwen3.8-27b"
            assert router.object("same prompt", system="JSON", role="validation")["model"] == "qwen/qwen3.8-27b"
            assert router.stats()["cache_hits"] == 1
            assert router.stats()["fallback_attempts"] == 1
            assert router.stats()["prompt_tokens"] == 15
            assert "provider_cooldown" in ledger.db.execute("SELECT fallback FROM calls WHERE status='ok'").fetchone()[0]
        with closing(Store(tmp_path / "second.sqlite3")) as store, closing(Ledger(path, "org", "second", base,
                                                                                 clock=clock.time)) as ledger:
            router = Router(client, ledger, store, routing, Encoding(), 12, threading.Event())
            assert router.object("other validation", system="JSON", role="validation")["model"] == "qwen/qwen3.8-27b"
            assert router.object("extract", system="JSON", role="graph")["model"] == "openai/gpt-oss-20b"
            assert router.object("rewrite", system="JSON", role="paraphrase")["model"] == "qwen/qwen3.8-27b"
            assert router.stats()["fallback_attempts"] == 1
            clock.advance(120)
            assert router.object("post reset", system="JSON", role="duplicate")["model"] == "openai/gpt-oss-120b"
    assert len(sent) == 6 and sent[1][2] == "none"


@pytest.mark.parametrize("metric,limit,window", [("rpm", 1, 60), ("tpm", 10, 60),
                                                 ("rpd", 1, 86400), ("tpd", 10, 86400)])
def test_all_quota_windows_are_atomic_across_sqlite_connections(tmp_path, routing, metric, limit, window):
    clock = Clock()
    model = routing.models["oss120"].model_copy(update={metric: limit})
    path = tmp_path / "global.sqlite3"
    base = profile()

    def reserve(run_id):
        with closing(Ledger(path, "org", run_id, base, clock=clock.time)) as ledger:
            return ledger.reserve([(model, 10)], "validation", {})

    with ThreadPoolExecutor(max_workers=2) as executor:
        one, two = executor.map(reserve, ("one", "two"))
    allowed, denied = sorted((one, two), key=lambda row: row[0] is None)
    assert allowed[0] == model and allowed[1] is not None
    assert denied == (None, None, [f"{model.model}:{metric}"], clock.time() + window)
    clock.advance(window)
    assert reserve("three")[0] == model


def test_wait_uses_earliest_model_reset_and_can_interrupt(tmp_path, routing):
    clock = Clock()
    start = clock.time()
    attempts = []
    model_a, model_b = routing.models["oss120"], routing.models["qwen"]
    routing = routing.model_copy(update={"routes": routing.routes | {"validation": ["oss120", "qwen"]}})

    def transport(request):
        model = json.loads(request.content)["model"]
        attempts.append((model, clock.time()))
        if clock.time() == start:
            return httpx.Response(429, headers={"Retry-After": "17" if model == model_a.model else "6"})
        return llm_response({"model": model})

    stop = threading.Event()
    with (closing(Store(":memory:")) as store,
          closing(Ledger(tmp_path / "global.sqlite3", "org", "first", profile(), clock=clock.time)) as ledger,
          httpx.Client(transport=httpx.MockTransport(transport)) as client):
        router = Router(client, ledger, store, routing, Encoding(), 12, stop, sleep=clock.advance)
        assert router.object("first", system="JSON", role="validation")["model"] == model_b.model
        assert attempts == [(model_a.model, start), (model_b.model, start), (model_b.model, start + 6)]
        for model in (model_a, model_b):
            with ledger.transaction() as db:
                ledger._block(db, model.model, "cooldown", None, start + 99, clock.time())
        router.sleep = lambda _seconds: stop.set()
        with pytest.raises(RunStopped):
            router.object("interrupt", system="JSON", role="validation")
        assert len(attempts) == 3


def test_missing_retry_header_daily_and_irrecoverable_budget(tmp_path, routing):
    clock = Clock()
    base = profile(max_requests=1)
    path = tmp_path / "global.sqlite3"
    with (closing(Store(":memory:")) as store,
          closing(Ledger(path, "org", "first", base, clock=clock.time)) as ledger,
          httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(429, text="limit (TPD)"))) as client):
        router = Router(client, ledger, store, routing, Encoding(), 12, threading.Event(), sleep=clock.advance)
        with pytest.raises(ProviderError, match="бюджет запросов"):
            router.object("test", system="JSON", role="validation")
        assert ledger.db.execute("SELECT reset FROM blocks").fetchone()[0] == clock.time() + 86400
    with closing(Ledger(path, "org", "first", base, clock=clock.time)) as reopened:
        with pytest.raises(ProviderError, match="бюджет запросов"):
            reopened.reserve([(routing.models["oss20"], 10)], "graph", {})


def test_mlflow_uses_same_run_and_logs_model_metrics(monkeypatch):
    events = []

    def transport(request):
        data = json.loads(request.content)
        events.append((request.url.path, data))
        if request.url.path.endswith("/search"):
            return httpx.Response(200, json={"runs": [{"info": {"run_id": "existing"}}]})
        return httpx.Response(200, json={})

    client = httpx.Client(transport=httpx.MockTransport(transport))
    monkeypatch.setattr(ragas_testset.httpx, "Client", lambda **_: client)
    stats = dict(prompt_tokens=5, completion_tokens=1, accounted_tokens=6, http_seconds=1.5, cache_hits=0,
                 fallback_attempts=1, status={"ok": 1})
    stats["models"] = {"qwen/qwen3.8-27b": stats.copy() | {"remaining": {"rpm": 4}}}
    manifest = {"run_id": "a", "dataset": "Corpus200", "corpus_sha256": "a" * 64}
    result = ragas_testset.log_mlflow("http://local.invalid", manifest, "PARTIAL",
                                     {("single_hop_specific", "original"): 1}, stats)
    assert result == {"status": "PASS", "run_id": "existing"}
    assert [route.rsplit("/", 1)[-1] for route, _ in events] == ["search", "log-batch"]
    assert {row["key"]: row["value"] for row in events[1][1]["metrics"]}["qwen/qwen3.8-27b.status.ok"] == 1


def test_comparison_scores_same_cases_and_does_not_fallback(tmp_path, routing, monkeypatch):
    from cgraph import corpus200_ragas as pipeline

    calls = []

    def transport(request):
        if request.method == "GET":
            return httpx.Response(200, json={"data": [{"id": model.model} for model in routing.models.values()]})
        body = json.loads(request.content)
        model = body["model"]
        calls.append(model)
        _, _, name, amount, quote = ragas_testset.FIXTURES[(len(calls) - 1) % len(ragas_testset.FIXTURES)]
        labels = {"ceramic": "Ceramic tray", "birch": "station Birch", "south": "south depot"}
        return llm_response({"name": labels[name], "amount": amount,
                             "quote": quote if model == routing.models["oss120"].model else "wrong"})

    monkeypatch.setattr(pipeline, "secret", lambda: "synthetic")
    monkeypatch.setattr(pipeline, "tokenizer", Encoding)
    monkeypatch.setattr(pipeline, "http_client", lambda *_: httpx.Client(transport=httpx.MockTransport(transport)))
    output = tmp_path / "comparison.json"
    args = ragas_testset.parse_args(["--stage", "compare", "--confirm-free-tier",
                                    "--quota-db", str(tmp_path / "shared.sqlite3"), "--diagnostic-report", str(output)])
    config = pipeline.Config.model_validate(tomllib.loads(pipeline.DEFAULT_CONFIG.read_text(encoding="utf-8")))
    assert ragas_testset.diagnose(args, config, routing) == 0
    result = json.loads(output.read_text(encoding="utf-8"))
    assert len(calls) == 9
    for model, row in result["models"].items():
        expected = "PASS" if model == routing.models["oss120"].model else "FAIL"
        assert [case["status"] for case in row["cases"]] == [expected] * 3
    assert result["usage"]["fallback_attempts"] == 0


def test_all_corpus500_adapters_verify_snapshot_and_preserve_sources(tmp_path, monkeypatch):
    from cgraph import corpus200_ragas as pipeline, ragas_corpus
    from cgraph.corpus500 import canonical

    def write(path, raw):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        return sha256(raw).hexdigest()

    def checkpoint(path, payload):
        return write(path, canonical(dict(payload=payload, sha256=sha256(canonical(payload)).hexdigest())))

    def document(identifier, url, text, **provenance):
        text_hash = sha256(text.encode()).hexdigest()
        return dict(document_id=f"doc-{identifier}", openalex_id=f"https://openalex.org/{identifier}", doi=None,
                    text=text, text_sha256=text_hash, title=f"Experiment {identifier}", year=2026, language="en",
                    discipline="test", field={"id": "test"}, source_url=url, contract_version="ner-v2-source-1",
                    source_reference=dict(source_url=url, text_sha256=text_hash, **provenance))

    folder = tmp_path / "prepared"
    docs, order = [], []
    for index in range(1, 501):
        identifier, pdf = f"W{index}", f"https://example.org/{index}.pdf"
        pdf_hash = sha256(pdf.encode()).hexdigest()
        abstract = document(identifier, f"https://openalex.org/{identifier}", f"Abstract of experiment {index}.")
        full = document(identifier, pdf, f"Full text of experiment {index}.", pdf_sha256=pdf_hash,
                        pdf_license="cc-by")
        pages = [dict(page=1, start=0, end=len(full["text"]))]
        source = dict(document_id=identifier, openalex_id=abstract["openalex_id"], doi=None, pdf_sha256=pdf_hash,
                      license="cc-by", final_url=pdf)
        pair = dict(source=source, abstract=abstract, fulltext=full, pages=pages)
        pin = checkpoint(folder / "pairs" / f"{identifier}.json", pair)
        order.append(dict(position=index, document_id=identifier, pdf_sha256=pdf_hash, license="cc-by",
                          checkpoint_sha256=pin, pages=pages, abstract_sha256=abstract["text_sha256"],
                          fulltext_sha256=full["text_sha256"]))
        docs.append(abstract)
    pin = checkpoint(folder / "manifest.json", dict(schema="corpus500-paired-kg-input-1", count=500, smoke=False,
                                                     source_sha256="b" * 64, order=order))
    for dataset in ragas_corpus.DATASETS[3:]:
        args = ragas_testset.parse_args(["--corpus", dataset, "--input-root", str(folder), "--input-sha256", pin])
        rows, _, verified = ragas_corpus.load(args)
        assert verified == pin
        assert [row["document_id"] for row in rows] == [row["document_id"] for row in docs]
        if dataset.endswith("FullText-Paired"):
            assert rows[-1]["license"] == "cc-by" and rows[-1]["text"] == "Full text of experiment 500."
    pair = folder / "pairs/W1.json"
    pair.write_bytes(pair.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA-256 не совпадает"):
        ragas_corpus.load(args)

    pins = {"run": "run"}
    for dataset in ragas_corpus.DATASETS[1:3]:
        path = tmp_path / "run" / dataset
        corpus_sha = write(path / "documents.jsonl", b"".join(canonical(doc) for doc in docs))
        meta = canonical(dict(corpus=dataset, count=500, files_sha256={"documents.jsonl": corpus_sha}))
        pins[dataset.split("-")[-1].lower()] = dict(manifest_sha256=write(path / "manifest.json", meta),
                                                    documents_sha256=corpus_sha)
    write(tmp_path / "config/corpus500_graph_inputs.json", canonical(pins))
    monkeypatch.setattr(pipeline, "ROOT", tmp_path)
    for dataset in ragas_corpus.DATASETS[1:3]:
        args = ragas_testset.parse_args(["--corpus", dataset, "--input-root", str(tmp_path)])
        assert ragas_corpus.load(args)[0] == docs


def test_fulltext_chunks_preserve_unicode_offsets_and_filter_same_document():
    from ragas.testset.graph import Relationship

    from cgraph import corpus200_ragas_graph as graph

    text = "An azuré vessel held 11 grams. " * 120 + "Copper foil retained 7 grams after cooling."
    doc = dict(document_id="paper", text=text, title="Paper", text_sha256=sha256(text.encode()).hexdigest())
    spans = list(graph.source_ranges(text))
    assert len(spans) == 2 and "".join(text[start:end] for start, end in spans) == text
    first, second = [graph.source_node(doc, "Corpus500-FullText-Paired", start, end) for start, end in spans]
    other = graph.source_node(dict(doc, document_id="other"), "Corpus500-FullText-Paired")
    same = Relationship(source=first, target=second, type="summary_similarity",
                        properties={"summary_similarity": 0.99})
    valid = Relationship(source=first, target=other, type="summary_similarity",
                         properties={"summary_similarity": 0.81})
    assert [edge.id for edge in graph.bounded_edges([same, valid], "summary_similarity")] == [valid.id]
    source = dict(second.properties["document_metadata"], text=second.properties["page_content"])
    quote = "Copper foil retained 7 grams after cooling."
    rows = ragas_testset.pipeline.evidence_spans([dict(document_id="paper", quote=quote)], [source])
    assert rows[0]["start"] == text.index(quote) and rows[0]["end"] == len(text)
