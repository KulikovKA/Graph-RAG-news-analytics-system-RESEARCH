"""Адаптация MAIN GroqProvider для изолированных RU→EN запросов."""

import asyncio
from collections import deque
from contextvars import ContextVar
from dataclasses import dataclass
from decimal import Decimal
import json
import math
import os
from pathlib import Path
import re
import sys
from time import monotonic

from calibration.interactions.cache import file_hash
from calibration.ofat_plan import digest
from calibration.ofat_report import save_json, sealed
from calibration.translation_study.core import ROOT
from . import design


EXPECTED_MODEL = "openai/gpt-oss-20b"
PROMPTS = ROOT / "config/comp_ret_008_prompts"
MODES = ("GROQ_TRANSLATION_P1", "GROQ_TRANSLATION_P2", "GROQ_TRANSLATION_P3")
SCHEMA = {"type": "object", "properties": {"translation": {"type": "string"}},
          "required": ["translation"], "additionalProperties": False}
PARAMS = dict(temperature=0, top_p=1, max_completion_tokens=512, n=1, stream=False,
              reasoning_effort="low", include_reasoning=False)
PRICE = dict(input_per_million="0.17", output_per_million="0.36", currency="USD",
             source="https://console.groq.com/docs/model/openai/gpt-oss-20b", version="public-2026-12-14")
ABI = "comp-ret-008-groq-v1"
TRACE = ContextVar("comp_ret_008_trace")
CYRILLIC = re.compile("[А-Яа-яЁё]")


def prompts():
    return {mode: (PROMPTS / f"p{i}.txt").read_text(encoding="utf-8").rstrip("\n")
            for i, mode in enumerate(MODES, 1)}


def env_value(path, key):
    if path.is_file():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            name, sep, value = line.partition("=")
            if sep and name.strip().removeprefix("export ") == key:
                return value.strip().strip("'\"")
    return None


def api_key(main, *, research_only=False):
    name = "GROQ_API_KEY"
    candidate = "" if research_only else (os.getenv(name) or "").strip()
    if candidate:
        return candidate
    paths = (ROOT/".env",) if research_only else (ROOT/".env",main/".env",main/".env.secrets")
    for path in paths:
        candidate = (env_value(path, name) or "").strip()
        if candidate:
            if research_only and not re.fullmatch(r"gsk_[A-Za-z0-9_-]+",candidate):
                raise ValueError("GROQ_API_KEY в RESEARCH .env имеет неверный формат для Groq.")
            return candidate
    raise ValueError("GROQ_API_KEY отсутствует. Добавьте ключ Groq в .env корня RESEARCH.")


def analyst(main, config=None):
    import yaml

    configured = config or os.getenv("GROQ_ANALYST_CONFIG") or os.getenv("MODEL_CONFIG_PATH") or env_value(
        main/".env", "MODEL_CONFIG_PATH") or Path("config/models.yaml")
    path = Path(configured)
    if not path.is_absolute():
        path = main/path
    if not path.is_file():
        return dict(confirmed=False, model_id=None, source_sha256=None, issue="analyst_config_missing")
    data = yaml.safe_load(path.read_text(encoding="utf-8-sig")) or {}
    if "generation" in data:
        row = data["generation"].get("analyst") or {}
        family = row.get("provider")
        enabled = data.get("enabled", True) is True and row.get("enabled", True) is True
    else:
        row = (data.get("roles") or {}).get("analyst") or {}
        family = row.get("provider", "groq")
        enabled = data.get("enabled") is True
    confirmed = enabled and family == "groq" and path.name != "groq.example.yaml" and bool(row.get("model_id"))
    return dict(model_id=row.get("model_id"), revision=row.get("revision"), provider=family, confirmed=confirmed,
                source_sha256=file_hash(path), issue=None if confirmed else "analyst_groq_not_confirmed")


def require_supported(role):
    if not role["confirmed"]:
        raise ValueError("Нужен подтверждённый рабочий Groq-профиль Analyst через --analyst-config")
    if role["model_id"] != EXPECTED_MODEL:
        raise ValueError("Для выбранной модели Analyst не закреплены capabilities и тариф EXP-18")


def adapter_identity(main, role):
    translation = main / "src/app/integrations/translation.py"
    local = json.loads((ROOT/"config/comp_ret_007_translator.json").read_bytes())
    from hashlib import sha256

    policy = sha256(translation.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if policy != local["translation_module_sha256_lf"]:
        raise ValueError("Политика MAIN отличается от COMP-RET-007")
    return dict(adapter=ABI, provider="groq", role=role, generation=PARAMS, output_schema=SCHEMA,
                models={model:design.generation(model) for model in design.MODELS},
                tariffs=design.TARIFFS,
                validation_policy_sha256=policy, prompts={key: digest(value) for key,value in prompts().items()},
                main_provider_sha256=file_hash(main/"src/app/integrations/groq.py"))


def cache_key(text, mode, identity):
    return digest([text, "ru-en", mode, identity])


def request_bound(text, prompt, model=EXPECTED_MODEL):
    # Верхний резерв по UTF-8 плюс запас на шаблон сообщений, а не измеренные токены.
    before_transport = {"model": model, "messages": [
        {"role": "system", "content": prompt}, {"role": "user", "content": text}],
        "max_completion_tokens": 512, "stream": False, "reasoning_effort": "low",
        "response_format": {"type": "json_schema", "json_schema": {
            "name": "domain_result", "strict": True, "schema": SCHEMA}}}
    return len(json.dumps(before_transport, ensure_ascii=False, allow_nan=False).encode()) + 512 + 512


def estimated_usd(input_tokens, output_tokens, model=EXPECTED_MODEL):
    if input_tokens is None or output_tokens is None:
        return None
    price = design.TARIFFS[model]
    return (Decimal(price["input_per_million"])*input_tokens +
            Decimal(price["output_per_million"])*output_tokens) / Decimal(1_000_000)


class RollingLimit:
    def __init__(self, rpm, tpm):
        if min(rpm, tpm) < 1:
            raise ValueError("RPM и TPM должны быть положительными")
        self.rpm, self.tpm = rpm, tpm
        self.window = deque()
        self.lock = asyncio.Lock()

    async def acquire(self, tokens):
        if tokens > self.tpm:
            raise ValueError("Резерв одного запроса больше TPM")
        while True:
            async with self.lock:
                now = monotonic()
                while self.window and now - self.window[0][0] >= 60:
                    self.window.popleft()
                used = sum(n for _, n in self.window)
                if len(self.window) < self.rpm and used + tokens <= self.tpm:
                    self.window.append((now, tokens))
                    return
                wait = 60 - (now-self.window[0][0])
            await asyncio.sleep(max(wait, .01))


@dataclass(frozen=True)
class Limits:
    concurrency: int
    rpm: int
    tpm: int
    requests: int
    tokens: int
    cost: Decimal
    attempts: int
    timeout: float

    def check(self):
        if (min(self.concurrency,self.rpm,self.tpm,self.requests,self.tokens,self.attempts) < 1
                or self.attempts > 10 or not self.cost.is_finite() or self.cost <= 0
                or not math.isfinite(self.timeout) or self.timeout <= 0):
            raise ValueError("Недопустимый лимит Groq")


def main_modules(main):
    sys.path.insert(0,str(main/"src"))
    from app.integrations import groq, groq_runtime, translation
    from app.domain import inference

    for name, module in (("app/integrations/groq.py", groq), ("app/integrations/translation.py", translation)):
        if Path(module.__file__).resolve() != (main/"src"/name).resolve():
            raise ValueError("Импортирован другой checkout MAIN")
    return groq, groq_runtime, translation, inference


def build_provider(client, groq, runtime, *, role, key, limits, ledger, identity, quota=None):
    """Использует transport/retry/budget GroqProvider и дополняет тело запроса."""
    limits.check()
    limiter = RollingLimit(limits.rpm, limits.tpm)

    class PersistentBudget(groq.GroqBudget):
        def persist(self):
            payload = dict(identity=identity, requests=self.requests, reserved_tokens=self.reserved_tokens,
                           reserved_cost=str(self.reserved_cost), known_input_tokens=self.known_input_tokens,
                           known_output_tokens=self.known_output_tokens, unknown_usage_attempts=self.unknown_usage_attempts,
                           known_estimated_cost=str(self.known_estimated_cost), pending=len(self._pending),
                           exhausted=self._exhausted)
            save_json(ledger, dict(payload=payload, sha256=digest(payload)))

        def reserve(self, inp, out, price):
            attempt = super().reserve(inp, out, price)
            self.persist()
            return attempt

        def settle(self, attempt, inp, out, price):
            if attempt in self._pending:
                super().settle(attempt, inp, out, price)
                self.persist()

    class TranslatorProvider(groq.GroqProvider):
        async def _request(self, body, price, input_reserve, output_reserve, aborted):
            actual = dict(body, **design.generation(body["model"]))
            payload, attempts = await super()._request(actual, price, input_reserve+512, output_reserve, aborted)
            trace = TRACE.get()
            usage = payload.get("usage") or {}
            details = usage.get("completion_tokens_details") or {}
            choices = payload.get("choices") or []
            trace.update(input_tokens=usage.get("prompt_tokens"), output_tokens=usage.get("completion_tokens"),
                         reasoning_tokens=details.get("reasoning_tokens"), response_model=payload.get("model"),
                         system_fingerprint=payload.get("system_fingerprint"), attempts=attempts)
            if isinstance(choices, list) and len(choices) == 1 and isinstance(choices[0],dict):
                trace["finish_reason"] = choices[0].get("finish_reason")
                message = choices[0].get("message")
                if isinstance(message,dict):
                    message.pop("reasoning", None)
            return payload,attempts

        async def translate(self, system, question, version, request_id, model=None):
            selected = model or role["model_id"]
            queued = monotonic()
            if quota is None:
                await limiter.acquire(request_bound(question, system,selected))
            TRACE.get()["quota_wait_seconds"] = monotonic()-queued
            return await self._complete_json(system=system, prompt=question,
                model_id=selected, prompt_version=f"{selected}:{version}", request_id=request_id,
                schema=SCHEMA, timeout=limits.timeout, max_output_tokens=512, reasoning_effort="low",
                thinking=None, context_window=None, cancel=None)

    async def rate_guard(request):
        trace = TRACE.get()
        if quota is not None:
            if "attempt" in trace:
                quota.finish(trace.pop("attempt"),trace.pop("response",None))
            body = json.loads(request.content)
            trace["attempt"] = quota.reserve(body["model"],request_bound(body["messages"][1]["content"],
                           body["messages"][0]["content"],body["model"]),trace["job"])
        elif trace["sent"]:
            queued = monotonic()
            await limiter.acquire(len(request.content) + 1024)
            trace["quota_wait_seconds"] += monotonic()-queued
        trace["sent"] += 1

    async def response_note(response):
        trace = TRACE.get()
        trace["statuses"].append(response.status_code)
        if quota is not None:
            trace["response"] = response
            trace.setdefault("rate_limit_headers",[]).append({
                key:value for key,value in response.headers.items()
                if key.startswith("x-ratelimit-") or key == "retry-after"})
            if response.status_code == 429:
                quota.finish(trace.pop("attempt"),response)
                quota.defer(trace["model"])

    client.event_hooks["request"].append(rate_guard)
    client.event_hooks["response"].append(response_note)
    budget = PersistentBudget(limits.requests, limits.tokens, limits.cost)
    if ledger.is_file():
        saved = sealed(ledger)
        if saved["identity"] != identity:
            raise ValueError("Бюджет относится к другому эксперименту")
        for name in ("requests", "reserved_tokens", "known_input_tokens", "known_output_tokens", "unknown_usage_attempts"):
            setattr(budget, name, saved[name])
        budget.unknown_usage_attempts += saved["pending"]
        budget.reserved_cost = Decimal(saved["reserved_cost"])
        budget.known_estimated_cost = Decimal(saved["known_estimated_cost"])
        budget._exhausted = saved["exhausted"]
    models = design.MODELS if quota is not None else (role["model_id"],)
    prices = {model:groq.GroqPrice(Decimal(p["input_per_million"]),Decimal(p["output_per_million"]),
                                  p["currency"],p["source"],p["version"])
              for model in models for p in (design.TARIFFS[model],)}
    roles = {f"{model}:{mode}":groq.GroqRole(model,f"{model}:{mode}","json_schema",limits.timeout,512,
                 revision=role.get("revision") if model == role["model_id"] else None,
                 strict=True,reasoning_efforts=("low",)) for model in models for mode in MODES}
    return TranslatorProvider(client, api_key=key, roles=roles, prices=prices, budget=budget,
                               validator=runtime.JsonSchemaValidator(), local=None, max_backoff=30,
                               max_parallel=limits.concurrency, max_attempts=limits.attempts)


def validate_candidate(question, candidate, translation):
    if (not isinstance(candidate, str) or not candidate.strip() or len(candidate) > 2000
            or "\n" in candidate or not candidate.rstrip().endswith("?")
            or re.match(r"(?i)^\s*(translation\s*:|english translation\s*:|```|<think)", candidate)):
        return "format_error", False, False
    cyrillic = bool(CYRILLIC.search(candidate))
    if translation._valid(question, candidate):
        return "ok", False, cyrillic
    alternative = re.sub(r"\bХОБЛ\b", "COPD", question)
    false_reject = alternative != question and translation._valid(alternative, candidate)
    return "validation_rejected", false_reject, cyrillic


async def one_translation(provider, translation, inference, prompt, question, mode, key, *, model=EXPECTED_MODEL, quota=None):
    trace = dict(sent=0, statuses=[],model=model,job=key)
    token = TRACE.set(trace)
    start = monotonic()
    candidate, accepted, false_reject, cyrillic = None, None, False, False
    temporary = False
    try:
        result = await provider.translate(prompt, question, mode, key, model)
        raw = result.value
        if trace.get("response_model") not in (None, result.metadata.model_id):
            status = "model_mismatch"
        elif set(raw) != {"translation"}:
            status = "format_error"
        else:
            candidate = raw["translation"]
            status, false_reject, cyrillic = validate_candidate(question, candidate, translation)
            if status == "ok":
                accepted = candidate.strip()
    except inference.InferenceProtocolError:
        status = "truncated" if trace.get("finish_reason") == "length" else "format_error"
    except (inference.InferenceUnavailable, inference.InferenceTimeout, inference.InferenceCancelled) as error:
        if str(error) == "inference budget exhausted":
            raise
        configuration_errors = {400, 401, 403, 404, 422} & set(trace["statuses"])
        if configuration_errors:
            raise RuntimeError(f"Groq отклонил конфигурацию запроса (HTTP {min(configuration_errors)})") from None
        status = "api_error"
        temporary = not trace["statuses"] or any(code == 429 or code >= 500 for code in trace["statuses"])
    finally:
        if quota is not None and "attempt" in trace:
            quota.finish(trace["attempt"],trace.get("response"),trace)
        TRACE.reset(token)
    used_input, used_output = trace.get("input_tokens"), trace.get("output_tokens")
    used_input = used_input if type(used_input) is int and used_input >= 0 else None
    used_output = used_output if type(used_output) is int and used_output >= 0 else None
    cost = estimated_usd(used_input, used_output,model)
    reasoning = trace.get("reasoning_tokens")
    return dict(status=status, translated_en=accepted,
                raw_translation=candidate if isinstance(candidate,str) and status != "format_error" else None,
                temporary=temporary, potential_false_rejection=false_reject, remaining_cyrillic=cyrillic,
                api_seconds=monotonic()-start,quota_wait_seconds=trace.get("quota_wait_seconds"),
                rate_limit_headers=trace.get("rate_limit_headers",[]),
                requests=trace["sent"], retries=max(0,trace["sent"]-1),
                rate_limit_errors=trace["statuses"].count(429), input_tokens=used_input, output_tokens=used_output,
                reasoning_tokens=reasoning if type(reasoning) is int and reasoning >= 0 else None,
                estimated_cost_usd=str(cost) if cost is not None else None,
                finish_reason=trace.get("finish_reason"), system_fingerprint=trace.get("system_fingerprint"))
