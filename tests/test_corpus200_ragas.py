import hashlib
import json
import signal
import threading
import tomllib
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest

from cgraph import corpus200_ragas as cli
from cgraph.corpus200_ragas_api import DailyQuota, Groq, InvalidResult, ProviderError, RateLimiter, RunStopped, Store


class Clock:
    def __init__(self):
        self.now = 1800000000.0

    def time(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class Encoding:
    def encode(self, text, **_kwargs):
        return text.split()


def profile(**changes):
    config = cli.Config.model_validate(tomllib.loads(cli.DEFAULT_CONFIG.read_text(encoding="utf-8")))
    return config.groq.model_copy(update={"reserve": 0.0, **changes})


def llm_response(content):
    return httpx.Response(200, json={
        "choices": [{"message": {"content": json.dumps(content)}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 15, "completion_tokens": 5},
        "system_fingerprint": "synthetic",
    })


def gateway(store, settings, transport, clock=None, **options):
    clock = clock or Clock()
    limiter = RateLimiter(store, settings, threading.Event(), clock=clock.time, sleep=clock.advance, **options)
    client = httpx.Client(transport=httpx.MockTransport(transport))
    return Groq(client, limiter, Encoding(), 12)


def test_targets_and_frozen_corpus(tmp_path):
    distribution = cli.targets(1000)
    assert list(distribution.values()) == [
        {"original": 175, "paraphrase": 75},
        {"original": 280, "paraphrase": 120},
        {"original": 245, "paraphrase": 105},
    ]
    for count in range(1, 150):
        values = list(cli.targets(count).values())
        assert sum(sum(row.values()) for row in values) == count
        assert all(not row["paraphrase"] or row["original"] > 0 for row in values)
        assert sum(row["paraphrase"] for row in values) == (0 if count in (2, 3) else round_half_up(count))
    if not cli.CORPUS.exists():
        pytest.skip("Corpus200 хранится локально")
    docs, checksum = cli.read_corpus()
    assert len(docs) == 200 and len(checksum) == 64
    damaged = tmp_path / "documents.jsonl"
    damaged.write_bytes(cli.CORPUS.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA-256"):
        cli.read_corpus(damaged)


def round_half_up(count):
    return (3 * count + 5) // 10


def test_parallel_reservations_and_usage(tmp_path):
    store = Store(tmp_path / "state.sqlite3")
    clock = Clock()
    synchronized = threading.Barrier(3)
    limiter = RateLimiter(store, profile(rpm=3, tpm=210), threading.Event(), clock=clock.time, sleep=clock.advance)
    start = clock.time()

    def worker():
        reservation = limiter.reserve(70)
        synchronized.wait(timeout=3)
        assert limiter.stats()["remaining"]["tpm"] == 0
        synchronized.wait(timeout=3)
        return reservation

    with ThreadPoolExecutor(max_workers=3) as executor:
        reservations = list(executor.map(lambda _: worker(), range(3)))
    for i, reservation in enumerate(reservations):
        limiter.finish(reservation, "ok", cached=(str(i), llm_response({}).json()))
    assert limiter.stats()["remaining"]["tpm"] == 150
    limiter.reserve(70)
    assert clock.time() >= start + 60
    assert limiter.stats()["completion_tokens"] == 15
    store.close()


def test_http_429_retry_after_and_deduplicated_cache(tmp_path):
    store = Store(tmp_path / "state.sqlite3")
    starts = []
    clock = Clock()

    def transport(_request):
        starts.append(clock.time())
        if len(starts) == 1:
            return httpx.Response(429, headers={"Retry-After": "9"})
        return llm_response({"ok": True})

    first = gateway(store, profile(), transport, clock)
    with ThreadPoolExecutor(max_workers=3) as executor:
        assert all(executor.map(lambda _: first.object("same prompt", system="JSON") == {"ok": True}, range(3)))
    assert len(starts) == 2 and starts[1] >= starts[0] + 9
    assert first.limiter.stats()["status"] == {"429": 1, "ok": 1}
    first.client.close()
    store.close()

    reopened = Store(tmp_path / "state.sqlite3")
    resumed = gateway(reopened, profile(), lambda _: pytest.fail("Повтор успешного запроса"), clock)
    assert resumed.object("same prompt", system="JSON") == {"ok": True}
    assert resumed.limiter.stats()["cache_hits"] == 3
    assert resumed.limiter.stats()["provider_fingerprints"] == {"synthetic": 1}
    resumed.client.close()
    reopened.close()


@pytest.mark.parametrize("confirm_reset", [False, True])
def test_daily_quota_survives_reopen(tmp_path, confirm_reset):
    path = tmp_path / "state.sqlite3"
    clock = Clock()
    store = Store(path)
    headers = {"Retry-After": "600", "x-ratelimit-remaining-requests": "0", "x-ratelimit-limit-requests": "900",
               "x-ratelimit-reset-requests": "10m0s"} if confirm_reset else {}
    first = gateway(store, profile(),
                    lambda _: httpx.Response(429, headers=headers, text="limit exceeded (TPD)"), clock)
    with pytest.raises(DailyQuota):
        first.object("daily", system="JSON")
    snapshots = first.limiter.stats()["provider"]
    assert bool(snapshots["daily"]["reset_utc"]) == confirm_reset
    if confirm_reset:
        assert first.limiter.stats()["provider_headers"]["rpd"]["limit"] == 900
    first.client.close()
    store.close()

    reopened = Store(path)
    second = gateway(reopened, profile(), lambda _: llm_response({"ok": True}), clock)
    with pytest.raises(DailyQuota):
        second.object("daily", system="JSON")
    if not confirm_reset:
        second.limiter.set_daily_reset(clock.time() + 600)
    second.client.close()
    reopened.close()

    clock.advance(601)
    after_reset = Store(path)
    resumed = gateway(after_reset, profile(), lambda _: llm_response({"ok": True}), clock)
    assert resumed.object("daily", system="JSON") == {"ok": True}
    assert resumed.limiter.stats()["status"] == {"429_daily": 1, "ok": 1}
    resumed.client.close()
    after_reset.close()


def test_confirmed_daily_quota_waits_automatically(tmp_path):
    store = Store(tmp_path / "state.sqlite3")
    clock = Clock()
    received = []

    def transport(_request):
        received.append(clock.time())
        if len(received) == 1:
            return httpx.Response(429, headers={"Retry-After": "120"}, text="daily")
        return llm_response({"ok": True})

    client = gateway(store, profile(), transport, clock, wait_daily=True)
    assert client.object("wait", system="JSON") == {"ok": True}
    assert received[1] >= received[0] + 120
    client.client.close()
    store.close()


@pytest.mark.parametrize("status,message", [(401, ""), (402, ""), (429, "insufficient_quota")])
def test_auth_and_balance_have_no_retries(tmp_path, status, message):
    calls = []

    def response(request):
        calls.append(request)
        return httpx.Response(status, text=message)

    store = Store(tmp_path / "state.sqlite3")
    client = gateway(store, profile(), response)
    for prompt in ("first", "second"):
        with pytest.raises(ProviderError):
            client.object(prompt, system="JSON")
    assert len(calls) == 1
    client.client.close()
    store.close()


def test_transaction_and_unfinished_request_after_crash(tmp_path):
    path = tmp_path / "state.sqlite3"
    store = Store(path)
    with pytest.raises(RuntimeError), store.transaction() as connection:
        Store.write(connection, "test", "partial", ["should roll back"])
        raise RuntimeError
    limiter = RateLimiter(store, profile(), threading.Event())
    limiter.reserve(300)
    store.close()
    reopened = Store(path)
    assert reopened.get("test", "partial") is None
    stats = RateLimiter(reopened, profile(), threading.Event()).stats()
    assert stats["status"] == {"interrupted": 1} and stats["accounted_tokens"] == 300
    reopened.close()


@pytest.fixture
def documents():
    rows = []
    for color, value in (("red", 12), ("blue", 22), ("green", 37), ("amber", 45)):
        text = f"The {color} flask retained {value} grams of mineral powder in the sealed chamber after drying."
        rows.append({"document_id": color, "text": text, "title": f"Flask {color}", "doi": None,
                     "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                     "source_url": f"https://example.org/{color}"})
    return rows


class FakeE5:
    def __init__(self, _path, store, _executor, _stop):
        self.store = store

    def embed_query(self, text):
        vector = [1.0, 0.0] if text.startswith("Summary:") else [0.0, 1.0]
        self.store.put("test_embedding", text, vector)
        return vector

    async def embed_text(self, text):
        return self.embed_query(text)


class SyntheticResponses:
    def __init__(self, documents):
        self.texts = {row["text"]: row["document_id"] for row in documents}
        self.done = set()
        self.requests = 0
        self.judged = 0
        self.pause_once = True
        self.truncate_once = True

    def __call__(self, request):
        body = json.loads(request.content)
        prompt = body["messages"][-1]["content"]
        key = json.dumps(body, sort_keys=True)
        assert key not in self.done
        self.requests += 1
        if self.pause_once and self.judged:
            self.pause_once = False
            return httpx.Response(429, text="Daily limit (TPD)")
        answer = self.answer(prompt)
        self.done.add(key)
        if self.truncate_once and prompt.startswith("Summarize"):
            self.truncate_once = False
            result = llm_response(answer).json()
            result["choices"][0]["finish_reason"] = "length"
            return httpx.Response(200, json=result)
        return llm_response(answer)

    def answer(self, prompt):
        if prompt.startswith("Check a candidate"):
            data = json.loads(prompt.split("Category and data follow:\n")[-1])
            self.judged += 1
            return {"english": True, "grounded": True, "equivalent": True,
                    "needed_document_ids": [doc["document_id"] for doc in data["documents"]],
                    "quotes": [{"document_id": doc["document_id"], "quote": doc["text"]} for doc in data["documents"]]}
        if prompt.startswith("Rewrite the question"):
            data = json.loads(prompt.split("\n")[-1])
            return {"question": "Report the respective retained powder masses for the flask colors "
                    + data["question"].split("flask colors ")[-1]}
        if prompt.startswith("Return JSON with boolean duplicate"):
            return {"duplicate": False}

        data = json.loads(prompt.rsplit("\ninput: ", 1)[-1].removesuffix("\nOutput: "))
        if prompt.startswith("Summarize"):
            return {"text": "Summary: sealed chamber mineral powder after drying."}
        if prompt.startswith("Extract the named entities"):
            return {"entities": ["sealed chamber", "mineral powder", self.texts[data["text"]]]}
        if prompt.startswith("Extract the main themes"):
            return {"output": ["drying in " + self.texts[data["text"]] + " glass"]}
        if prompt.startswith("Form combinations"):
            return {"combinations": [[group[0] for group in data["lists_of_concepts"]]]}
        if prompt.startswith("Given a list of themes"):
            return {"mapping": {persona["name"]: data["themes"] for persona in data["personas"]}}
        if prompt.startswith("Generate a single-hop"):
            color = self.texts[data["context"]]
            return {"query": f"Which flask color was used in the test on {color} glass?", "answer": data["context"]}
        if prompt.startswith("Generate a multi-hop"):
            texts = [context.split("\n\n", 1)[1] for context in data["context"]]
            colors = " and ".join(self.texts[text] for text in texts)
            heading = ("How does the retained powder mass compare for" if data["themes"][0].startswith("drying")
                       else "What were the controlled measurements of powder retention for")
            return {"query": f"{heading} flask colors {colors}?", "answer": " ".join(texts)}
        pytest.fail(f"Неожиданный промпт {prompt[:100]}")


def test_all_stock_synthesizers_and_daily_resume(tmp_path, monkeypatch, documents):
    from cgraph import corpus200_ragas_graph as graph

    mock = SyntheticResponses(documents)
    config = cli.Config.model_validate(tomllib.loads(cli.DEFAULT_CONFIG.read_text(encoding="utf-8")))
    config = config.model_copy(update={"batch_size": 1, "lexical_duplicate_threshold": 0.99,
                                       "groq": profile(rpm=120, tpm=25000)})
    monkeypatch.setenv("RAGAS_DO_NOT_TRACK", "true")
    monkeypatch.setattr(cli, "http_client", lambda *_: httpx.Client(transport=httpx.MockTransport(mock)))
    monkeypatch.setattr(cli, "secret", lambda: "synthetic")
    monkeypatch.setattr(cli, "verified_embedding", lambda *_: None)
    monkeypatch.setattr(cli, "tokenizer", Encoding)
    monkeypatch.setattr(graph, "LocalE5", FakeE5)
    common = ["--output", str(tmp_path), "--confirm-free-tier"]
    with pytest.raises(DailyQuota):
        cli.run(cli.parse_args(common + ["--count", "4"]), config, documents, "synthetic")
    paused = Store(tmp_path / "state.sqlite3")
    assert paused.count("raw_sample") >= 1
    assert paused.count("question") == 1
    assert paused.get("stage", "graph") is not None
    paused.close()
    assert cli.run(cli.parse_args(common + ["--resume", "--quota-reset-at", "2000-01-01T00:00:00Z"]),
                   config, documents, "synthetic") == 0
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (tmp_path / "questions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert manifest["status"] == "PASS"
    assert len(rows) == 4 and len({row["ragas_synthesizer"] for row in rows}) == 3
    assert any(row["variant"] == "paraphrase" for row in rows)
    assert (tmp_path / "questions.csv").exists() and (tmp_path / "ragas_graph.json").exists()
    assert any("Output recovery attempt 1" in body for body in mock.done)
    assert mock.requests == len(mock.done) + 1
    before = mock.requests
    assert cli.run(cli.parse_args(["--output", str(tmp_path), "--resume"]),
                   config, documents, "synthetic") == 0
    assert mock.requests == before
    with pytest.raises(ValueError, match="несовместим"):
        cli.run(cli.parse_args(common + ["--resume", "--count", "5"]), config, documents, "synthetic")
    rows[0]["evidence"][0]["quote"] = "invented citation unrelated to any text"
    with pytest.raises(InvalidResult, match="non_verbatim"):
        cli.validate_rows(rows, cli.targets(4), documents)


def test_sigint_prevents_new_http_and_leaves_result_available_after_resume(tmp_path, monkeypatch, documents):
    store_path = tmp_path / "state.sqlite3"
    config = cli.Config.model_validate(tomllib.loads(cli.DEFAULT_CONFIG.read_text(encoding="utf-8")))
    calls = []

    def simulate(_stages, store, _config, _output, _docs, _manifest, _args, limiter, stop):
        def transport(request):
            calls.append(request.url)
            signal.raise_signal(signal.SIGINT)
            return llm_response({"ok": True})

        with httpx.Client(transport=httpx.MockTransport(transport)) as client:
            api = Groq(client, limiter, Encoding(), config.seed)
            assert api.object("completed at interrupt", system="JSON") == {"ok": True}
            assert stop.is_set()
            with pytest.raises(RunStopped):
                api.object("must not start", system="JSON")

    monkeypatch.setattr(cli, "run_stages", simulate)
    argv = ["--output", str(tmp_path), "--count", "4"]
    assert cli.run(cli.parse_args(argv), config, documents, "synthetic") == 130
    assert len(calls) == 1
    resumed = Store(store_path)
    api = gateway(resumed, profile(), lambda _: pytest.fail("Повтор завершённого запроса"))
    api.seed = config.seed
    assert api.object("completed at interrupt", system="JSON") == {"ok": True}
    api.client.close()
    resumed.close()


def test_routed_ragas_finishes_and_resumes_without_repeating_stages(tmp_path, monkeypatch, documents):
    from cgraph import corpus200_ragas_graph as graph, ragas_testset
    from cgraph.ragas_router import RouterConfig

    mock = SyntheticResponses(documents)
    config = cli.Config.model_validate(tomllib.loads(cli.DEFAULT_CONFIG.read_text(encoding="utf-8")))
    config = config.model_copy(update={"batch_size": 2, "lexical_duplicate_threshold": 0.99})
    router = RouterConfig.model_validate(tomllib.loads(ragas_testset.DEFAULT_ROUTER.read_text(encoding="utf-8")))
    router = router.model_copy(update={"models": {name: model.model_copy(update={"rpm": 600, "tpm": 250000})
                                                  for name, model in router.models.items()}})
    monkeypatch.setenv("RAGAS_DO_NOT_TRACK", "true")
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.setattr(cli, "http_client", lambda *_: httpx.Client(transport=httpx.MockTransport(mock)))
    monkeypatch.setattr(cli, "secret", lambda: "synthetic")
    monkeypatch.setattr(cli, "verified_embedding", lambda *_: None)
    monkeypatch.setattr(cli, "tokenizer", Encoding)
    monkeypatch.setattr(graph, "LocalE5", FakeE5)
    output = tmp_path / "output"
    common = ["--output", str(output), "--quota-db", str(tmp_path / "shared.sqlite3")]
    opts = ragas_testset.parse_args(common + ["--count", "4", "--confirm-free-tier"])
    assert cli.run(opts, config, documents, "synthetic", routing=router) == 0
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "PASS"
    stats = json.loads((output / "api_stats.json").read_text(encoding="utf-8"))
    assert len(stats["models"]) == 3 and stats["fallback_attempts"] > 0
    assert all(row["prompt_tokens"] > 0 for row in stats["models"].values())
    before = mock.requests
    assert cli.run(ragas_testset.parse_args(common + ["--resume"]), config, documents, "synthetic", routing=router) == 0
    assert mock.requests == before
    assert json.loads((output / "manifest.json").read_text(encoding="utf-8")) == manifest
