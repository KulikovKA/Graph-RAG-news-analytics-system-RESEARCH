"""Маршрутизация Groq и общий для запусков журнал квот."""

import math
import json
import os
import re
import sqlite3
import threading
import time
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from decimal import Decimal, InvalidOperation
from typing import Literal

import httpx
from filelock import FileLock
from pydantic import BaseModel, ConfigDict, Field, model_validator
from tqdm import tqdm

from cgraph.corpus200_ragas_api import (
    Groq, InvalidResult, ProviderError, RateLimiter, RunStopped, Store, digest, groq_duration, retry_delay, utc_time,
)

ROLES = ("graph", "generation", "validation", "paraphrase", "duplicate")
WINDOWS = RateLimiter.WINDOWS
OPENROUTER_BASE = "https://openrouter.ai/api/v1"
OR_ACCOUNT = "openrouter::account"
TRACE = ContextVar("ragas_api_trace", default=None)


@contextmanager
def capture_requests():
    rows = []
    token = TRACE.set(rows)
    try:
        yield rows
    finally:
        TRACE.reset(token)


def response_provenance(body, version="v2"):
    usage = body.get("usage") or {}
    return dict(body.get("_ragas") or {"provider": "groq", "model": body.get("model"),
                                     "prompt_version": version},
                prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"),
                reasoning_tokens=(usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                response_id=body.get("id"))


class RequestTooLarge(ProviderError):
    pass


class QuotasExhausted(ProviderError):
    pass


class ModelQuota(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str = Field(pattern=r"^[a-zA-Z0-9._/:@-]+$")
    rpm: int = Field(gt=0)
    tpm: int = Field(gt=0)
    rpd: int = Field(gt=0)
    tpd: int = Field(gt=0)
    reasoning_effort: Literal["low", "medium", "high", "none"] | None = None
    include_reasoning: bool | None = None
    token_multiplier: float = Field(default=1, ge=1)


class FreeEndpoint(ModelQuota):
    upstream: str
    endpoint: str
    schema_supported: bool
    reasoning_supported: bool
    json_supported: bool = True
    context_limit: int | None = None
    completion_limit: int | None = None

    @model_validator(mode="after")
    def enforce_free_model(self):
        if not self.upstream.endswith(":free") or self.model != f"openrouter::{self.upstream}@{self.endpoint}":
            raise ValueError("Разрешены только закреплённые бесплатные ID OpenRouter")
        return self


class RouterConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    models: dict[str, ModelQuota]
    routes: dict[str, list[str]]

    @model_validator(mode="after")
    def valid_routes(self):
        if set(self.routes) != set(ROLES) or len({m.model for m in self.models.values()}) != len(self.models):
            raise ValueError("Нужны все роли роутера и уникальные ID моделей")
        for route in self.routes.values():
            if not route or len(set(route)) != len(route) or set(route) - self.models.keys():
                raise ValueError("Маршрут должен содержать настроенные модели без повторов")
        return self


def default_ledger():
    base = Path(os.environ["LOCALAPPDATA"]) if os.environ.get("LOCALAPPDATA") else Path.home() / ".local/state"
    return base / "cgraph-research" / "groq-ragas-quota.sqlite3"


class Ledger:
    def __init__(self, path, scope, run_id, settings, *, clock=time.time):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.scope, self.run_id = scope, run_id
        self.settings, self.clock = settings, clock
        self.lock = threading.RLock()
        self.openrouter_rpd = 50
        with FileLock(str(path) + ".init.lock", timeout=30):
            self.db = sqlite3.connect(path, timeout=30, check_same_thread=False)
            try:
                self.initialize()
            except BaseException:
                self.db.close()
                raise

    def initialize(self):
        if self.db.execute("PRAGMA journal_mode").fetchone()[0] != "wal":
            self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS calls (
                id INTEGER PRIMARY KEY, scope TEXT NOT NULL, model TEXT NOT NULL, run TEXT NOT NULL,
                at REAL NOT NULL, planned INTEGER NOT NULL, charged INTEGER NOT NULL, status TEXT NOT NULL,
                prompt INTEGER, completion INTEGER, role TEXT NOT NULL, fallback TEXT,
                duration REAL, fingerprint TEXT
            );
            CREATE INDEX IF NOT EXISTS calls_window ON calls(scope, model, at);
            CREATE INDEX IF NOT EXISTS calls_run ON calls(scope, run);
            CREATE TABLE IF NOT EXISTS blocks (
                scope TEXT NOT NULL, model TEXT NOT NULL, metric TEXT NOT NULL, remaining INTEGER,
                reset REAL NOT NULL, PRIMARY KEY(scope, model, metric)
            );
            CREATE TABLE IF NOT EXISTS imports (scope TEXT NOT NULL, run TEXT NOT NULL, PRIMARY KEY(scope, run));
        """)

    @contextmanager
    def transaction(self):
        with self.lock:
            self.db.execute("BEGIN IMMEDIATE")
            try:
                yield self.db
                self.db.commit()
            except BaseException:
                self.db.rollback()
                raise

    def close(self):
        self.db.close()

    def limits(self, model):
        return {key: max(1, math.floor(getattr(model, key) * (1 - self.settings.reserve))) for key in WINDOWS}

    def import_v1(self, store):
        legacy = store.get("run", "legacy_manifest")
        if legacy is None:
            return
        model = legacy["model"]
        with self.transaction() as db:
            marker = db.execute("INSERT OR IGNORE INTO imports VALUES (?,?)", (self.scope, self.run_id))
            if not marker.rowcount:
                return
            query = "SELECT at,planned,charged,status,prompt,completion FROM attempts"
            db.executemany(
                "INSERT INTO calls(scope,model,run,at,planned,charged,status,prompt,completion,role) "
                "VALUES (?,?,?,?,?,?,?,?,?,'legacy')",
                [(self.scope, model, self.run_id, at, planned, charged,
                  "interrupted" if status == "pending" else status, prompt, completion)
                 for at, planned, charged, status, prompt, completion in store.db.execute(query)],
            )
            now = self.clock()
            for name, remaining, reset in store.db.execute("SELECT name,remaining,reset FROM quota"):
                if reset is None and name == "daily":
                    last = db.execute("SELECT MAX(at) FROM calls WHERE scope=? AND run=? AND status='429_daily'",
                                      (self.scope, self.run_id)).fetchone()[0]
                    reset = (last if last is not None else now) + 86400
                if reset is not None and reset > now:
                    self._block(db, model, name, remaining, reset, now)

    def verify_history(self, history):
        for role, expected in history.items():
            saved = self.db.execute(
                "SELECT COUNT(*),COALESCE(SUM(prompt),0),COALESCE(SUM(completion),0),COALESCE(SUM(charged),0) "
                "FROM calls WHERE scope=? AND run=? AND role=? AND id<=?",
                (self.scope, self.run_id, role, expected["last_id"]),
            ).fetchone()
            if saved != tuple(expected[metric] for metric in ("calls", "prompt", "completion", "accounted")):
                raise ValueError(f"В общем реестре не совпадает история v2 для роли {role}")

    def _block(self, db, model, metric, remaining, reset, now):
        prior = db.execute("SELECT remaining,reset FROM blocks WHERE scope=? AND model=? AND metric=?",
                           (self.scope, model, metric)).fetchone()
        if prior and prior[1] > now:
            reset = max(reset, prior[1])
            if remaining is not None and prior[0] is not None:
                remaining = min(remaining, prior[0])
        db.execute("INSERT OR REPLACE INTO blocks VALUES (?,?,?,?,?)",
                   (self.scope, model, metric, remaining, reset))

    def reserve(self, candidates, role, fallback, *, skip_daily=False):
        """Атомарно выбирает первый доступный маршрут или возвращает ближайший сброс."""
        now = self.clock()
        resets = []
        with self.transaction() as db:
            total, tokens = db.execute(
                "SELECT COUNT(*),COALESCE(SUM(charged),0) FROM calls WHERE scope=? AND run=?",
                (self.scope, self.run_id),
            ).fetchone()
            if total >= self.settings.max_requests:
                raise ProviderError("Исчерпан бюджет запросов запуска")
            blocked = []
            for model, planned in candidates:
                if model.model in fallback:
                    blocked.append(f"{model.model}:{fallback[model.model]}")
                    continue
                limits = self.limits(model)
                if planned > min(limits["tpm"], limits["tpd"], self.settings.max_tokens - tokens):
                    blocked.append(f"{model.model}:request_budget")
                    continue
                reset, reasons = self._available(db, model, limits, planned, now)
                if isinstance(model, FreeEndpoint):
                    _, account_reset, account_reasons = self.account(db, now)
                    reset = max(reset, account_reset)
                    reasons += account_reasons
                if reset > now:
                    if not skip_daily or not any(reason.endswith(("rpd", "tpd", "daily")) for reason in reasons):
                        resets.append(reset)
                    blocked.append(f"{model.model}:{'+'.join(reasons)}")
                    continue
                row = db.execute(
                    "INSERT INTO calls(scope,model,run,at,planned,charged,status,role,fallback) "
                    "VALUES (?,?,?,?,?,?,'pending',?,?)",
                    (self.scope, model.model, self.run_id, now, planned, planned, role, ", ".join(blocked)),
                )
                for metric, amount in (("tpm", planned), ("rpd", 1)):
                    db.execute("UPDATE blocks SET remaining=remaining-? WHERE scope=? AND model=? "
                               "AND metric=? AND reset>?", (amount, self.scope, model.model, metric, now))
                return model, row.lastrowid, blocked, None
        return None, None, blocked, min(resets, default=None)

    def account(self, db, now):
        remaining, ready, reasons = {}, now, []
        for metric, window, limit in (("rpm", 60, 20), ("rpd", 86400, self.openrouter_rpd)):
            calls = db.execute("SELECT at FROM calls WHERE model LIKE 'openrouter::%' AND at>? ORDER BY at",
                               (now - window,)).fetchall()
            remaining[metric] = max(0, limit - len(calls))
            if not remaining[metric]:
                ready = max(ready, calls[len(calls) - limit][0] + window)
                reasons.append("account_" + metric)
        for metric, reset in db.execute("SELECT metric,reset FROM blocks WHERE scope=? AND model=? AND reset>?",
                                        (OR_ACCOUNT, OR_ACCOUNT, now)):
            ready = max(ready, reset)
            reasons.append("account_" + metric)
            remaining[metric] = 0
        return remaining, ready, reasons

    def account_block(self, metric, delay):
        with self.transaction() as db:
            db.execute("INSERT INTO blocks VALUES (?,?,?,NULL,?) ON CONFLICT(scope,model,metric) "
                       "DO UPDATE SET reset=MAX(reset,excluded.reset)",
                       (OR_ACCOUNT, OR_ACCOUNT, metric, self.clock() + delay))

    def _available(self, db, model, limits, planned, now):
        if isinstance(model, FreeEndpoint):
            entries = db.execute("SELECT at,charged FROM calls WHERE scope=? AND model LIKE ? AND at>? ORDER BY at",
                                 (self.scope, f"openrouter::{model.upstream}@%", now - 86400)).fetchall()
        else:
            entries = db.execute("SELECT at,charged FROM calls WHERE scope=? AND model=? AND at>? ORDER BY at",
                                 (self.scope, model.model, now - 86400)).fetchall()
        reasons, ready = [], now
        for metric, window in WINDOWS.items():
            charges = [(at, charged if metric.startswith("t") else 1)
                       for at, charged in entries if at > now - window]
            remaining = limits[metric] - sum(charge for _, charge in charges)
            amount = planned if metric.startswith("t") else 1
            if remaining < amount:
                for at, charge in charges:
                    remaining += charge
                    if remaining >= amount:
                        ready = max(ready, at + window)
                        reasons.append(metric)
                        break
        for metric, remaining, reset in db.execute(
            "SELECT metric,remaining,reset FROM blocks WHERE scope=? AND model=? AND reset>?",
            (self.scope, model.model, now),
        ):
            if remaining is None or remaining < (planned if metric == "tpm" else 1):
                ready = max(ready, reset)
                reasons.append("provider_" + metric)
        return ready, reasons

    def finish(self, attempt, model, status, response=None, body=None, *, cooldown=None, daily=False):
        now = self.clock()
        body = body or {}
        usage = body.get("usage")
        usage = usage if isinstance(usage, dict) else {}
        prompt, completion = usage.get("prompt_tokens"), usage.get("completion_tokens")
        total = usage.get("total_tokens")
        # У обоих API reasoning уже входит в completion. Сверяемся с total_tokens.
        if all(type(value) is int for value in (total, prompt, completion)) and total > prompt + completion:
            completion = total - prompt
        known = all(type(x) is int and x >= 0 for x in (prompt, completion))
        fingerprint = body.get("system_fingerprint")
        with self.transaction() as db:
            db.execute("UPDATE calls SET status=?,charged=COALESCE(?,charged),prompt=?,completion=?,"
                       "duration=MAX(0,?-at),fingerprint=? WHERE id=?",
                       (status, prompt + completion if known else None, prompt if known else None,
                        completion if known else None, now, fingerprint if isinstance(fingerprint, str) else None,
                        attempt))
            if response is not None and not model.startswith("openrouter::"):
                pending = db.execute(
                    "SELECT COUNT(*),COALESCE(SUM(planned),0) FROM calls "
                    "WHERE scope=? AND model=? AND status='pending' AND at>?",
                    (self.scope, model, now - max(60, self.settings.timeout_seconds * 2)),
                ).fetchone()
                for metric, header, reserved in zip(("rpd", "tpm"), ("requests", "tokens"), pending):
                    headers = response.headers
                    left = headers.get(f"x-ratelimit-remaining-{header}", "")
                    limit = headers.get(f"x-ratelimit-limit-{header}", "")
                    delay = groq_duration(headers.get(f"x-ratelimit-reset-{header}"))
                    if left.lstrip("-").isdigit() and delay is not None:
                        margin = math.ceil(int(limit) * self.settings.reserve) if limit.isdigit() else 0
                        self._block(db, model, metric, int(left) - margin - reserved, now + delay, now)
            if cooldown is not None:
                self._block(db, model, "daily" if daily else "cooldown", None, now + cooldown, now)

    def stats(self, models):
        now = self.clock()
        result = {}
        by_model = {model.model: model for model in models}
        with self.lock:
            rows = self.db.execute(
                "SELECT DISTINCT model FROM calls WHERE scope=? AND run=?", (self.scope, self.run_id)
            ).fetchall()
            for model in sorted(by_model.keys() | {row[0] for row in rows}):
                params = self.scope, self.run_id, model
                status = dict(self.db.execute("SELECT status,COUNT(*) FROM calls WHERE scope=? AND run=? AND model=? "
                                              "GROUP BY status", params))
                prompt, completion, charged, duration, fallback = self.db.execute(
                    "SELECT COALESCE(SUM(prompt),0),COALESCE(SUM(completion),0),COALESCE(SUM(charged),0),"
                    "COALESCE(SUM(duration),0),SUM(CASE WHEN fallback != '' THEN 1 ELSE 0 END) "
                    "FROM calls WHERE scope=? AND run=? AND model=?", params,
                ).fetchone()
                if model in by_model:
                    remaining = self.limits(by_model[model])
                    for metric, window in WINDOWS.items():
                        reqs, tokens = self.db.execute(
                            "SELECT COUNT(*),COALESCE(SUM(charged),0) FROM calls WHERE scope=? AND model=? AND at>?",
                            (self.scope, model, now - window),
                        ).fetchone()
                        remaining[metric] = max(0, remaining[metric] - (tokens if metric.startswith("t") else reqs))
                    provider = {}
                    for metric, left, reset in self.db.execute(
                        "SELECT metric,remaining,reset FROM blocks WHERE scope=? AND model=? AND reset>?",
                        (self.scope, model, now),
                    ):
                        if left is not None and metric in remaining:
                            remaining[metric] = max(0, min(left, remaining[metric]))
                        provider[metric] = {"remaining": left, "reset_utc": utc_time(reset)}
                else:
                    remaining, provider = {}, {}
                result[model] = dict(status=status, prompt_tokens=prompt, completion_tokens=completion,
                                     accounted_tokens=charged, http_seconds=duration, fallback_attempts=fallback or 0,
                                     remaining=remaining, provider=provider)
        return result


class Router(Groq):
    def __init__(self, client, ledger, store, config, encoding, seed, stop, *, emit=tqdm.write, sleep=None):
        self.client, self.ledger, self.store = client, ledger, store
        self.config, self.encoding, self.seed, self.stop = config, encoding, seed, stop
        self.legacy_config = config
        self.openrouter = None
        self.wait_budget = None
        self.force_single = False
        self.last_route = None
        self.emit, self.sleep = emit, sleep or stop.wait
        self.settings = ledger.settings
        self.locks = [threading.Lock() for _ in range(64)]
        self.disabled = set()
        self.schema_disabled = set()
        self.failure = None
        self.last_wait = None

    def stats(self):
        models = self.ledger.stats(self.config.models.values())
        status = Counter()
        for row in models.values():
            status.update(row["status"])
        with self.ledger.lock:
            account = self.ledger.account(self.ledger.db, self.ledger.clock())[0]
        return dict(models=models, status=dict(status), remaining={m: r["remaining"] for m, r in models.items()},
                    openrouter_account_remaining=account, last_route=self.last_route,
                    cache_hits=self.store.get("api_meta", "cache_hits") or 0,
                    **{metric: sum(row[metric] for row in models.values()) for metric in
                       ("prompt_tokens", "completion_tokens", "accounted_tokens", "fallback_attempts", "http_seconds")})

    def request(self, prompt, system, max_completion_tokens, role, only=None, schema=None, config=None):
        config = config or self.config
        ids = [only] if only else config.routes[role]
        messages = [{"role": "user", "content": prompt}]
        if system:
            messages.insert(0, {"role": "system", "content": system})
        limit = max_completion_tokens or self.settings.max_completion_tokens
        base = dict(messages=messages, temperature=0, seed=self.seed, response_format={"type": "json_object"},
                    max_completion_tokens=limit)
        payloads, keys = {}, {}
        for alias in ids:
            model = config.models[alias]
            body = dict(base, **model.model_dump(include={"model", "reasoning_effort", "include_reasoning"},
                                                exclude_none=True))
            if isinstance(model, FreeEndpoint):
                body = dict(model=model.upstream, messages=messages, temperature=0, max_tokens=limit,
                            response_format={"type": "json_object"},
                            provider={"only": [model.endpoint], "allow_fallbacks": False, "require_parameters": True,
                                      "max_price": {"prompt": 0, "completion": 0, "request": 0}})
                if not model.json_supported:
                    body.pop("response_format")
                if model.reasoning_supported:
                    body["reasoning"] = {"effort": "low", "exclude": True}
            if schema and (model.schema_supported if isinstance(model, FreeEndpoint)
                           else model.model.startswith(("openai/gpt-oss-", "qwen/qwen3.8-"))):
                body["response_format"] = {"type": "json_schema", "json_schema": schema}
            payloads[model.model] = body
            keys[model.model] = digest([OPENROUTER_BASE if isinstance(model, FreeEndpoint) else self.BASE, body])
        key = digest([role, list(keys.values())])
        return ids, messages, limit, payloads, keys, key

    def cached(self, prompt, *, system=None, max_completion_tokens=None, role="generation"):
        _, _, _, _, keys, key = self.request(prompt, system, max_completion_tokens, role)
        body = self.cached_body(keys, key)
        if body is not None:
            return body
        _, _, _, _, keys, key = self.request(prompt, system, max_completion_tokens, role, config=self.legacy_config)
        return self.cached_body(keys, key)

    def cached_body(self, keys, key):
        body = self.store.get("route_http", key)
        if body is not None:
            return body
        for candidate in keys.values():
            # Кэш v1 адресуется полным payload, включая исходную модель.
            body = self.store.get("route_response", candidate) or self.store.get("http", candidate)
            if body is not None:
                return body
        return None

    def complete(self, prompt, *, system=None, max_completion_tokens=None, role="generation", only=None,
                 schema=None):
        ids, messages, limit, payloads, keys, key = self.request(prompt, system, max_completion_tokens, role, only, schema)
        with self.locks[int(key[:4], 16) % len(self.locks)]:
            if self.stop.is_set():
                raise RunStopped("Остановка запрошена")
            cached = (self.cached_body(keys, key) if schema or only else
                      self.cached(prompt, system=system, max_completion_tokens=max_completion_tokens, role=role))
            if cached is not None:
                with self.store.transaction() as db:
                    hits = self.store.get("api_meta", "cache_hits") or 0
                    Store.write(db, "api_meta", "cache_hits", hits + 1)
                body = cached
            else:
                body = self.send_candidates(ids, messages, limit, payloads, keys, key, role, only, schema)
            trace = TRACE.get()
            if trace is not None:
                trace.append(response_provenance(body))
            return body

    def send_candidates(self, ids, messages, limit, payloads, keys, key, role, only, schema):
        if not ids:
            raise QuotasExhausted(f"Нет проверенных бесплатных маршрутов для {role}")
        tokens = sum(len(self.encoding.encode(m["content"], disallowed_special=())) for m in messages)
        candidates = []
        for alias in ids:
            model = self.config.models[alias]
            planned = math.ceil(tokens * model.token_multiplier) + self.settings.prompt_token_overhead + limit
            if isinstance(model, FreeEndpoint) and ((model.context_limit and planned > model.context_limit)
                                                    or (model.completion_limit and limit > model.completion_limit)):
                continue
            candidates.append((model, planned))
        if not any(size <= min(self.ledger.limits(model)["tpm"], self.ledger.limits(model)["tpd"])
                   for model, size in candidates):
            raise RequestTooLarge(f"Запрос {role} не помещается в лимит ни одной модели")
        return self._route(candidates, payloads, keys, key, role, single=only is not None, schema=schema)

    def _route(self, candidates, payloads, keys, key, role, *, single, schema):
        failures = Counter()
        remaining_wait = self.wait_budget
        while not self.stop.is_set():
            if self.failure:
                raise self.failure
            fallback = {m.model: "retry_budget" for m, _ in candidates
                        if failures[m.model] >= self.settings.max_attempts}
            fallback.update({m.model: "unavailable" for m, _ in candidates if m.model in self.disabled})
            if schema:
                fallback.update({m.model: "schema_rejected" for m, _ in candidates if m.model in self.schema_disabled})
            model, attempt, reasons, ready = self.ledger.reserve(candidates, role, fallback,
                                                               skip_daily=remaining_wait is not None)
            if model is None:
                if ready is None and schema and "schema_rejected" in fallback.values():
                    raise InvalidResult("Провайдер отклонил пакетную схему")
                if (ready is None or single or (remaining_wait is not None and
                        ready - self.ledger.clock() > remaining_wait)):
                    raise QuotasExhausted(f"Нет доступного бесплатного маршрута для {role} ({', '.join(reasons)})")
                wait = (round(ready), tuple(reasons))
                if wait != self.last_wait:
                    self.last_wait = wait
                    self.emit(f"Groq {role} ожидает до {utc_time(ready)} ({', '.join(reasons)})")
                wait_seconds = min(30, max(0.01, ready - self.ledger.clock()))
                self.sleep(wait_seconds)
                if remaining_wait is not None:
                    remaining_wait -= wait_seconds
                continue
            name = model.model
            is_or = isinstance(model, FreeEndpoint)
            provider = "openrouter" if is_or else "groq"
            self.last_route = f"{provider}/{model.upstream if is_or else name}"
            if reasons:
                self.emit(f"Groq {role} → {name} ({', '.join(reasons)})")
            if self.stop.is_set() or self.failure:
                self.ledger.finish(attempt, name, "interrupted")
                raise self.failure or RunStopped("Остановка запрошена")
            try:
                client = self.openrouter if is_or else self.client
                base = OPENROUTER_BASE if is_or else self.BASE
                response = client.post(f"{base}/chat/completions", json=payloads[name])
            except httpx.TransportError:
                failures[name] += 1
                self.ledger.finish(attempt, name, "transport_error", cooldown=min(60, 2 ** failures[name]))
                continue
            code = response.status_code
            body = None
            try:
                parsed = response.json()
                if isinstance(parsed, dict):
                    body = parsed
            except ValueError:
                pass
            if 200 <= code < 300 and body is not None and isinstance(body.get("error"), dict):
                error = body["error"].get("code")
                code = error if type(error) is int and 400 <= error < 600 else 502
            if 200 <= code < 300 and body is not None:
                choices = body.get("choices")
                choice = choices[0] if isinstance(choices, list) and choices else None
                status = "ok" if isinstance(choice, dict) and choice.get("finish_reason") == "stop" else "incomplete"
                if is_or and not free_usage(body):
                    self.ledger.finish(attempt, name, "nonzero_cost", response, body)
                    self.failure = ProviderError("OpenRouter сообщил ненулевую стоимость; API остановлен")
                    raise self.failure
                body["_ragas"] = dict(provider=provider, model=model.upstream if is_or else name,
                                      endpoint=model.endpoint if is_or else None,
                                      prompt_version=schema["name"] if schema else "ragas-single-v2",
                                      finish_reason=choice.get("finish_reason") if isinstance(choice, dict) else None)
                try:
                    with self.store.transaction() as db:
                        self.store.write(db, "route_http", key, body)
                        self.store.write(db, "route_response", keys[name], body)
                finally:
                    self.ledger.finish(attempt, name, status, response, body)
                return body
            message = response.text[:4096].casefold()
            billing = code == 429 and any(term in message for term in
                                          ("insufficient_quota", "insufficient balance", "billing", "credit balance"))
            if code == 429 and not billing:
                cooldown = self._quota_cooldown(response, message)
                daily = cooldown > 60 or self.daily_limit(response, message)
                if is_or:
                    cooldown = openrouter_reset(response, body, self.ledger.clock(), cooldown)
                    if "free-models-per-day" in message or "per day" in message or "daily" in message:
                        self.ledger.account_block("rpd", max(61, cooldown))
                    elif "free-models-per-min" in message:
                        self.ledger.account_block("rpm", cooldown)
                self.ledger.finish(attempt, name, "429", response, cooldown=cooldown,
                                   daily=daily and self.wait_budget is not None)
                if single:
                    raise ProviderError("Groq HTTP 429")
            elif code in (408, 500, 502, 503, 504) or 200 <= code < 300:
                failures[name] += 1
                self.ledger.finish(attempt, name, str(code), response, cooldown=min(60, 2 ** failures[name]))
            elif code == 413 or (code == 400 and any(term in message for term in
                                                   ("context_length_exceeded", "maximum context length",
                                                    "request too large", "max_tokens_per_request"))):
                self.ledger.finish(attempt, name, "request_too_large", response)
                raise RequestTooLarge(f"Groq HTTP {code}: превышен размер запроса")
            elif schema and code == 400 and payloads[name].get("response_format", {}).get("type") == "json_schema":
                self.schema_disabled.add(name)
                self.ledger.finish(attempt, name, "schema_rejected", response)
                if single:
                    raise InvalidResult(f"{provider} отклонил структурированный формат")
            elif (code in (401, 402, 403, 404) or billing or
                  (code == 400 and (is_or or "model_decommissioned" in message))):
                self.disabled.add(name)
                self.ledger.finish(attempt, name, str(code), response)
                if single or self.wait_budget is None:
                    raise ProviderError(f"{provider} HTTP {code}")
            else:
                self.ledger.finish(attempt, name, "billing" if billing else str(code), response)
                self.failure = ProviderError(f"Groq HTTP {code}" + (" (billing)" if billing else ""))
                raise self.failure
        raise RunStopped("Остановка запрошена")

    def _quota_cooldown(self, response, message):
        headers = response.headers
        retry = retry_delay(headers.get("retry-after"), self.ledger.clock())
        rpd = headers.get("x-ratelimit-remaining-requests") == "0"
        daily = self.daily_limit(response, message)
        if rpd:
            reset = groq_duration(headers.get("x-ratelimit-reset-requests"))
            retry = max(value for value in (retry, reset, 0) if value is not None) or None
        return max(1, retry if retry is not None else (86400 if daily else 60))

    @staticmethod
    def daily_limit(response, message):
        return response.headers.get("x-ratelimit-remaining-requests") == "0" or any(
            term in message for term in ("requests per day", "tokens per day", "daily", "free-models-per-day",
                                         "(rpd)", "(tpd)", '"rpd"', '"tpd"'))

    def object(self, prompt, *, system, role="generation", only=None):
        body = self.complete(prompt, system=system, role=role, only=only)
        return self.parse_object(body)

    @staticmethod
    def parse_object(body):
        try:
            return Groq.parse_object(body)
        except InvalidResult:
            try:
                choice = body["choices"][0]
                content = choice["message"]["content"]
                fenced = re.fullmatch(r"\s*```(?:json)?\s+(.+?)\s*```\s*", content, re.I | re.S)
                result = json.loads(fenced[1]) if fenced and choice["finish_reason"] == "stop" else None
                if isinstance(result, dict):
                    return result
            except (KeyError, IndexError, TypeError, ValueError):
                pass
            raise


def free_usage(body):
    cost = (body.get("usage") or {}).get("cost")
    try:
        return cost is None or Decimal(str(cost)) == 0
    except InvalidOperation:
        return False


def openrouter_reset(response, body, now, default):
    data = (body or {}).get("error") or {}
    metadata = data.get("metadata") or {}
    headers = metadata.get("headers") or {}
    reset = response.headers.get("x-ratelimit-reset") or headers.get("X-RateLimit-Reset") or headers.get("x-ratelimit-reset")
    if str(reset).isdigit():
        stamp = int(reset)
        stamp = stamp / 1000 if stamp >= 10**12 else stamp
        if now < stamp <= now + 86400:
            return max(1, stamp - now)
    return default
