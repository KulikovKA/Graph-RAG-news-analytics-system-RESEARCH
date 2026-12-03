"""Проверка бесплатных маршрутов OpenRouter перед инференсом RAGAS."""

import os
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, InvalidOperation

import httpx

from cgraph.corpus200_ragas_api import InvalidResult, ProviderError, digest
from cgraph.ragas_batch import schema_for, response_items
from cgraph.ragas_router import FreeEndpoint, OPENROUTER_BASE

CANDIDATES = (
    "openai/gpt-oss-120b:free", "openai/gpt-oss-20b:free", "qwen/qwen3.8-27b:free",
    "meta-llama/llama-3.3-70b-instruct:free", "nvidia/nemotron-3-ultra-550b-a55b:free",
    "nvidia/nemotron-3.5-lightning:free", "baidu/ernie-5.5-flash-preview:free", "google/gemma-4-31b-it:free",
)


def zero_prices(pricing):
    if not isinstance(pricing, dict) or not {"prompt", "completion"} <= pricing.keys():
        return False
    try:
        return all(Decimal(str(value)) == 0 for key, value in pricing.items() if key != "discount")
    except InvalidOperation:
        return False


def discover(client, upstream):
    if upstream not in CANDIDATES:
        raise ValueError("ID OpenRouter вне списка разрешённых вариантов")
    try:
        response = client.get(f"{OPENROUTER_BASE}/models/{upstream}/endpoints")
        if response.status_code != 200:
            return [], f"HTTP {response.status_code}"
        endpoints = response.json()["data"]["endpoints"]
    except (httpx.HTTPError, KeyError, TypeError, ValueError):
        return [], "metadata_unavailable"
    result = []
    for row in endpoints:
        pricing, tag, status = row.get("pricing"), row.get("tag"), row.get("status")
        supported = set(row.get("supported_parameters") or [])
        if status != 0 or not isinstance(tag, str) or not zero_prices(pricing):
            continue
        if not {"max_tokens", "temperature"} <= supported:
            continue
        result.append(FreeEndpoint(model=f"openrouter::{upstream}@{tag}", upstream=upstream, endpoint=tag,
                                   schema_supported={"response_format", "structured_outputs"} <= supported,
                                   json_supported="response_format" in supported,
                                   reasoning_supported="reasoning" in supported, rpm=20, rpd=1000,
                                   tpm=60000, tpd=3000000, token_multiplier=1.30,
                                   context_limit=row.get("context_length"), completion_limit=row.get("max_completion_tokens")))
    result.sort(key=lambda model: (not model.schema_supported, model.endpoint))
    return result, "eligible" if result else "no_active_free_compatible_endpoint"


def with_models(config, models, groq_aliases):
    routes = {}
    for role, aliases in config.routes.items():
        groq = [alias for alias in aliases if alias in groq_aliases]
        extra = list(models)
        if role in ("validation", "duplicate"):
            extra.reverse()
        routes[role] = groq + extra
    return config.model_copy(update={"models": config.models | models, "routes": routes})


QUOTE = "The violet tray retained exactly 17 grams of powder."
PROBE_GEN = (
    "Use this source literally: " + QUOTE + ' Return {"items":[{"id":"0","query":"How many grams were retained?",'
    '"answer":"17 grams"}]}. Preserve the slot id and report the measured mass.'
)
PROBE_QA = (
    f'Source s: {QUOTE} Use one verbatim sentence as the quote. '
    'Verify two claims independently, id "0" says 17 grams and id "1" says 19 grams. '
    'Return an items JSON array with string id, boolean english, grounded, equivalent, '
    'needed_document_ids (array of strings) and quotes (array of objects with document_id and quote). '
    'English and equivalent are true for both; grounded is true only for the supported claim. '
    'Only the supported claim needs s and its quote. Never put sentence text in a boolean field.'
)


def check_quality(gateway, alias, model=None):
    profile = model.model_dump() if model else None
    if profile and profile.get("json_supported"):
        profile.pop("json_supported")
    cache_id = digest(["free-probe-v3.1", alias, profile])
    cached = gateway.store.get("provider_probe", cache_id)
    if cached:
        return True
    try:
        generated = response_items(gateway.complete(PROBE_GEN, role="generation", only=alias,
                                                    max_completion_tokens=640, schema=schema_for("generation")))
        if (len(generated) != 1 or generated[0].get("id") != "0"
                or "17" not in str(generated[0].get("answer", "")).split()
                or not isinstance(generated[0].get("query"), str)):
            return False
        rows = response_items(gateway.complete(PROBE_QA, role="validation", only=alias,
                                               max_completion_tokens=800, schema=schema_for("validation")))
    except (InvalidResult, ProviderError):
        return False
    by_id = {row["id"]: row for row in rows}
    positive = by_id.get("0", {})
    ok = (len(rows) == 2 and set(by_id) == {"0", "1"} and
          positive.get("grounded") is True and positive.get("english") is True and positive.get("equivalent") is True
          and positive.get("needed_document_ids") == ["s"]
          and {"document_id": "s", "quote": QUOTE} in (positive.get("quotes") or [])
          and by_id["1"].get("grounded") is False)
    if ok:
        if isinstance(model, FreeEndpoint) and not model.json_supported:
            try:
                singleton = gateway.object(
                    f'Source s: {QUOTE} Does it state that the tray retained 17 grams? '
                    'Return a JSON object with boolean grounded and an exact quote.',
                    system="Return only a JSON object.", role="validation", only=alias,
                )
                ok = singleton.get("grounded") is True and singleton.get("quote") == QUOTE
            except (InvalidResult, ProviderError):
                ok = False
    if ok:
        gateway.store.put("provider_probe", cache_id, {"model": model.model if model else alias, "quality": "PASS"})
    return ok


def configure(gateway, groq_client, openrouter_client, *, groq_enabled):
    configured = gateway.legacy_config
    gateway.client, gateway.openrouter = groq_client, openrouter_client
    groq = set()
    remote = {}
    note = {}
    if groq_enabled:
        try:
            response = groq_client.get(gateway.BASE + "/models")
            if response.status_code == 200:
                listed = {row["id"] for row in response.json()["data"] if row.get("active", True)}
                allowed = {"openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"}
                groq = {alias for alias, model in configured.models.items() if model.model in listed & allowed}
        except (httpx.HTTPError, KeyError, ValueError, TypeError):
            pass
    if openrouter_client is not None:
        # Наличие модели в каталоге не используется как признак доступности.
        with ThreadPoolExecutor(max_workers=8) as pool:
            for index, (upstream, (choices, status)) in enumerate(
                    zip(CANDIDATES, pool.map(lambda name: discover(openrouter_client, name), CANDIDATES), strict=True)):
                note[upstream] = status
                for position, endpoint in enumerate(choices):
                    remote[f"or{index}_{position}"] = endpoint
        try:
            response = openrouter_client.get(f"{OPENROUTER_BASE}/credits")
            if response.status_code == 200 and float(response.json()["data"]["total_credits"]) >= 10:
                gateway.ledger.openrouter_rpd = 1000
        except (httpx.HTTPError, KeyError, TypeError, ValueError):
            pass
    gateway.config = with_models(configured, remote, groq)
    selected = {}
    for alias in dict.fromkeys(configured.routes["generation"] + list(remote)):
        if gateway.stop.is_set():
            break
        if alias in groq or alias in remote:
            model = gateway.config.models[alias]
            passed = check_quality(gateway, alias, model)
            label = f"{model.upstream}@{model.endpoint}" if isinstance(model, FreeEndpoint) else model.model
            note[label] = f"PASS ({model.endpoint})" if passed and isinstance(model, FreeEndpoint) else (
                "PASS" if passed else "probe_not_passed")
            if passed:
                selected[alias] = model
    gateway.config = with_models(configured, {key: value for key, value in selected.items() if key in remote},
                                 groq & selected.keys())
    return note


def openrouter_key():
    return os.environ.get("OPENROUTER_API_KEY", "").strip()
