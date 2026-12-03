import json
import threading
import tomllib
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import httpx
import pytest

from cgraph import ragas_evaluation, ragas_testset
from cgraph.corpus200_ragas_api import Store
from cgraph.ragas_batch import BatchCalls, BatchSettings, response_items, schema_for, synthesize, verdict_shape
from cgraph.ragas_openrouter import CANDIDATES, discover, with_models
from cgraph.ragas_router import Ledger, QuotasExhausted, Router, RouterConfig
from test_corpus200_ragas import Clock, Encoding, llm_response, profile


@pytest.fixture
def routes():
    return RouterConfig.model_validate(tomllib.loads(ragas_testset.DEFAULT_ROUTER.read_text(encoding="utf-8")))


def endpoint(**updates):
    return dict(tag="trusted", status=0, pricing={"prompt": "0", "completion": "0"},
                supported_parameters=["temperature", "max_tokens", "response_format", "structured_outputs"]) | updates


def test_discovery_checks_actual_free_endpoints_and_features():
    rows = [endpoint(tag="paid", pricing={"prompt": "0", "completion": "0", "request": "0.001"}),
            endpoint(tag="inactive", status=-1), endpoint(tag="no_schema", supported_parameters=["max_tokens"]),
            endpoint()]
    with httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(
        200, json={"data": {"endpoints": rows}}
    ))) as client:
        found, note = discover(client, CANDIDATES[0])
        assert [model.endpoint for model in found] == ["trusted"]
        assert note == "eligible"
        with pytest.raises(ValueError):
            discover(client, "openai/gpt-oss-120b")


def test_truncated_batch_recovers_only_complete_items():
    body = {"choices": [{"finish_reason": "length",
                        "message": {"content": '{"items": [ {"id": 0, "query": "Q", "answer": "A"}, {"id": "1",'}}]}
    assert response_items(body) == [{"id": "0", "query": "Q", "answer": "A"}]
    body["choices"][0]["finish_reason"] = "content_filter"
    assert response_items(body) == []


def test_live_type_regression_uses_schema_retains_good_row_and_falls_back(tmp_path, routes):
    checked = []
    quote = "The violet tray retained exactly 17 grams of powder."
    valid = dict(id="1", english=True, grounded=True, equivalent=True, needed_document_ids=["s"],
                 quotes=[dict(document_id="s", quote=quote)])
    malformed = valid | dict(id="0", english=quote)
    assert not verdict_shape(malformed)

    def transport(request):
        body = json.loads(request.content)
        schema = body["response_format"]["json_schema"]
        assert schema == schema_for("validation")
        return llm_response({"items": [malformed, valid]})

    def single(key):
        checked.append(key)
        return valid | {"id": "0"}

    stop = threading.Event()
    with (closing(Store(":memory:")) as store,
          closing(Ledger(tmp_path / "ledger.sqlite3", "test", "run", profile())) as ledger,
          httpx.Client(transport=httpx.MockTransport(transport)) as client):
        gateway = Router(client, ledger, store, routes, Encoding(), 12, stop)
        batch = BatchCalls(gateway, store, BatchSettings(), stop)
        result = batch.items("validation", "Validate", {"documents": [quote]}, [("bad", {}), ("good", {})],
                             verdict_shape, single=single)
        assert checked == ["bad"]
        assert result["good"]["item"] == valid
        assert result["bad"]["item"]["english"] is True
        assert result["good"]["requests"][0]["prompt_version"] == "ragas_validation_v3_1"


def test_daily_fallback_across_providers_and_shared_free_account(tmp_path, routes):
    clock = Clock()
    with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(
        200, json={"data": {"endpoints": [endpoint()]}}
    ))) as discovery:
        first = discover(discovery, CANDIDATES[0])[0][0]
        second = discover(discovery, CANDIDATES[1])[0][0]
    config = with_models(routes, {"or1": first, "or2": second}, {"oss120"})
    requests = []

    def remote(request):
        body = json.loads(request.content)
        requests.append(body)
        assert request.url.host == "openrouter.ai"
        assert body["model"].endswith(":free")
        assert body["provider"] == {"only": ["trusted"], "allow_fallbacks": False, "require_parameters": True,
                                    "max_price": {"prompt": 0, "completion": 0, "request": 0}}
        return llm_response({"ok": True})

    with (closing(Store(":memory:")) as store,
          closing(Ledger(tmp_path / "quota.sqlite3", "test", "one", profile(), clock=clock.time)) as ledger,
          httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(
              429, headers={"Retry-After": "86400"}, text="Daily limit (RPD)"))) as groq,
          httpx.Client(transport=httpx.MockTransport(remote)) as openrouter):
        ledger.openrouter_rpd = 1
        gateway = Router(groq, ledger, store, config, Encoding(), 12, threading.Event(),
                         sleep=lambda _: pytest.fail("Полный дневной сброс не ждём"))
        gateway.openrouter = openrouter
        gateway.wait_budget = 65
        assert gateway.object("one", role="generation", system="JSON") == {"ok": True}
        assert gateway.last_route == "openrouter/" + first.upstream
        with pytest.raises(QuotasExhausted, match="account_rpd"):
            gateway.object("two", role="generation", system="JSON")
        assert len(requests) == 1


def test_generation_fallback_initializes_stock_checkpoint_for_control(tmp_path, routes):
    from cgraph.corpus200_ragas_graph import RagasLLM, SYNTHESIZERS

    sent = []
    stock = ragas_evaluation.FixtureTransport(Encoding())

    def transport(request):
        body = json.loads(request.content)
        prompt = body["messages"][-1]["content"]
        sent.append(prompt)
        if "input: " not in prompt:
            return llm_response({"items": []})
        return stock(request)

    category, _, cases, _ = next(ragas_evaluation.fixture())
    with (closing(Store(":memory:")) as store,
          closing(Ledger(tmp_path / "ledger.sqlite3", "test", "run", profile())) as ledger,
          httpx.Client(transport=httpx.MockTransport(transport)) as client,
          ThreadPoolExecutor(max_workers=1) as pool):
        stop = threading.Event()
        gateway = Router(client, ledger, store, routes, Encoding(), 12, stop)
        adapter = SYNTHESIZERS[category](llm=RagasLLM(gateway, pool))
        samples = synthesize(adapter, "test-job", category, cases[:2],
                             BatchCalls(gateway, store, BatchSettings(), stop))
        assert all(row.reference and row.user_input for row in samples)
        assert len(sent) == 3 and store.count("raw_sample") == 2


def test_free_endpoint_without_format_parameter_uses_strict_local_object_parsing(tmp_path, routes):
    seen = []

    def transport(request):
        body = json.loads(request.content)
        seen.append(body)
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop",
                                                        "message": {"content": '```json\n{"english":true}\n```'}}]})

    data = {"data": {"endpoints": [endpoint(supported_parameters=["temperature", "max_tokens"])]}}
    with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=data))) as metadata:
        model = discover(metadata, CANDIDATES[4])[0][0]
    with (closing(Store(":memory:")) as store,
          closing(Ledger(tmp_path / "ledger.sqlite3", "test", "run", profile())) as ledger,
          httpx.Client(transport=httpx.MockTransport(transport)) as client):
        gateway = Router(None, ledger, store, with_models(routes, {"nv": model}, set()), Encoding(), 12,
                         threading.Event())
        gateway.openrouter = client
        assert gateway.object("Return a JSON object", system="Use exact boolean types") == {"english": True}
    assert "response_format" not in seen[0]
    assert seen[0]["provider"]["max_price"]["completion"] == 0
