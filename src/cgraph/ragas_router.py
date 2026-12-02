"""Маршрутизация Groq и общий для запусков журнал квот."""

import math
import os
import sqlite3
import threading
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

import httpx
from filelock import FileLock
from pydantic import BaseModel, ConfigDict, Field, model_validator
from tqdm import tqdm

from cgraph.corpus200_ragas_api import (
    Groq, ProviderError, RateLimiter, RunStopped, Store, digest, groq_duration, retry_delay, utc_time,
)

ROLES = ("graph", "generation", "validation", "paraphrase", "duplicate")
WINDOWS = RateLimiter.WINDOWS


class RequestTooLarge(ProviderError):
    pass


class ModelQuota(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str = Field(pattern=r"^[a-zA-Z0-9._/-]+$")
    rpm: int = Field(gt=0)
    tpm: int = Field(gt=0)
    rpd: int = Field(gt=0)
    tpd: int = Field(gt=0)
    reasoning_effort: Literal["low", "medium", "high", "none"] | None = None
    include_reasoning: bool | None = None
    token_multiplier: float = Field(default=1, ge=1)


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

    def reserve(self, candidates, role, fallback):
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
                if reset > now:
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

    def _available(self, db, model, limits, planned, now):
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

    def finish(self, attempt, model, status, response=None, body=None, *, cooldown=None):
        now = self.clock()
        body = body or {}
        usage = body.get("usage")
        usage = usage if isinstance(usage, dict) else {}
        prompt, completion = usage.get("prompt_tokens"), usage.get("completion_tokens")
        known = all(type(x) is int and x >= 0 for x in (prompt, completion))
        fingerprint = body.get("system_fingerprint")
        with self.transaction() as db:
            db.execute("UPDATE calls SET status=?,charged=COALESCE(?,charged),prompt=?,completion=?,"
                       "duration=MAX(0,?-at),fingerprint=? WHERE id=?",
                       (status, prompt + completion if known else None, prompt if known else None,
                        completion if known else None, now, fingerprint if isinstance(fingerprint, str) else None,
                        attempt))
            if response is not None:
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
                self._block(db, model, "cooldown", None, now + cooldown, now)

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
        self.emit, self.sleep = emit, sleep or stop.wait
        self.settings = ledger.settings
        self.locks = [threading.Lock() for _ in range(64)]
        self.disabled = set()
        self.failure = None
        self.last_wait = None

    def stats(self):
        models = self.ledger.stats(self.config.models.values())
        status = Counter()
        for row in models.values():
            status.update(row["status"])
        return dict(models=models, status=dict(status), remaining={m: r["remaining"] for m, r in models.items()},
                    cache_hits=self.store.get("api_meta", "cache_hits") or 0,
                    **{metric: sum(row[metric] for row in models.values()) for metric in
                       ("prompt_tokens", "completion_tokens", "accounted_tokens", "fallback_attempts", "http_seconds")})

    def request(self, prompt, system, max_completion_tokens, role, only=None):
        ids = [only] if only else self.config.routes[role]
        messages = [{"role": "user", "content": prompt}]
        if system:
            messages.insert(0, {"role": "system", "content": system})
        limit = max_completion_tokens or self.settings.max_completion_tokens
        base = dict(messages=messages, temperature=0, seed=self.seed, response_format={"type": "json_object"},
                    max_completion_tokens=limit)
        payloads = {self.config.models[alias].model: dict(
            base, **self.config.models[alias].model_dump(include={"model", "reasoning_effort", "include_reasoning"},
                                                       exclude_none=True)
        ) for alias in ids}
        keys = {name: digest([self.BASE, payload]) for name, payload in payloads.items()}
        key = digest([role, list(keys.values())])
        return ids, messages, limit, payloads, keys, key

    def cached(self, prompt, *, system=None, max_completion_tokens=None, role="generation"):
        _, _, _, _, keys, key = self.request(prompt, system, max_completion_tokens, role)
        return self.cached_body(keys, key)

    def cached_body(self, keys, key):
        body = self.store.get("route_http", key)
        if body is not None:
            return body
        for candidate in keys.values():
            # Кэш v1 адресуется полным payload, включая исходную модель.
            body = self.store.get("http", candidate)
            if body is not None:
                return body
        return None

    def complete(self, prompt, *, system=None, max_completion_tokens=None, role="generation", only=None):
        ids, messages, limit, payloads, keys, key = self.request(prompt, system, max_completion_tokens, role, only)
        with self.locks[int(key[:4], 16) % len(self.locks)]:
            if self.stop.is_set():
                raise RunStopped("Остановка запрошена")
            cached = self.cached_body(keys, key)
            if cached is not None:
                with self.store.transaction() as db:
                    hits = self.store.get("api_meta", "cache_hits") or 0
                    Store.write(db, "api_meta", "cache_hits", hits + 1)
                return cached
            tokens = sum(len(self.encoding.encode(m["content"], disallowed_special=())) for m in messages)
            candidates = [(self.config.models[alias], math.ceil(tokens * self.config.models[alias].token_multiplier)
                           + self.settings.prompt_token_overhead + limit) for alias in ids]
            if not any(size <= min(self.ledger.limits(model)["tpm"], self.ledger.limits(model)["tpd"])
                       for model, size in candidates):
                raise RequestTooLarge(f"Запрос {role} не помещается в лимит ни одной модели")
            return self._route(candidates, payloads, key, role, single=only is not None)

    def _route(self, candidates, payloads, key, role, *, single):
        failures = Counter()
        while not self.stop.is_set():
            if self.failure:
                raise self.failure
            fallback = {m.model: "retry_budget" for m, _ in candidates
                        if failures[m.model] >= self.settings.max_attempts}
            fallback.update({m.model: "unavailable" for m, _ in candidates if m.model in self.disabled})
            model, attempt, reasons, ready = self.ledger.reserve(candidates, role, fallback)
            if model is None:
                if ready is None or single:
                    raise ProviderError(f"Нет доступного маршрута Groq для {role} ({', '.join(reasons)})")
                wait = (round(ready), tuple(reasons))
                if wait != self.last_wait:
                    self.last_wait = wait
                    self.emit(f"Groq {role} ожидает до {utc_time(ready)} ({', '.join(reasons)})")
                self.sleep(min(30, max(0.01, ready - self.ledger.clock())))
                continue
            name = model.model
            if reasons:
                self.emit(f"Groq {role} → {name} ({', '.join(reasons)})")
            if self.stop.is_set() or self.failure:
                self.ledger.finish(attempt, name, "interrupted")
                raise self.failure or RunStopped("Остановка запрошена")
            try:
                response = self.client.post(f"{self.BASE}/chat/completions", json=payloads[name])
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
            if 200 <= code < 300 and body is not None:
                choices = body.get("choices")
                choice = choices[0] if isinstance(choices, list) and choices else None
                status = "ok" if isinstance(choice, dict) and choice.get("finish_reason") == "stop" else "incomplete"
                try:
                    self.store.put("route_http", key, body)
                finally:
                    self.ledger.finish(attempt, name, status, response, body)
                return body
            message = response.text[:4096].casefold()
            billing = code == 429 and any(term in message for term in
                                          ("insufficient_quota", "insufficient balance", "billing", "credit balance"))
            if code == 429 and not billing:
                cooldown = self._quota_cooldown(response, message)
                self.ledger.finish(attempt, name, "429", response, cooldown=cooldown)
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
            elif code in (403, 404) or (code == 400 and "model_decommissioned" in message):
                self.disabled.add(name)
                self.ledger.finish(attempt, name, str(code), response)
                if single:
                    raise ProviderError(f"Groq HTTP {code}")
            else:
                self.ledger.finish(attempt, name, "billing" if billing else str(code), response)
                self.failure = ProviderError(f"Groq HTTP {code}" + (" (billing)" if billing else ""))
                raise self.failure
        raise RunStopped("Остановка запрошена")

    def _quota_cooldown(self, response, message):
        headers = response.headers
        retry = retry_delay(headers.get("retry-after"), self.ledger.clock())
        rpd = headers.get("x-ratelimit-remaining-requests") == "0"
        daily = rpd or any(term in message for term in
                          ("requests per day", "tokens per day", "daily", "(rpd)", "(tpd)", '"rpd"', '"tpd"'))
        if rpd:
            reset = groq_duration(headers.get("x-ratelimit-reset-requests"))
            retry = max(value for value in (retry, reset, 0) if value is not None) or None
        return max(1, retry if retry is not None else (86400 if daily else 60))

    def object(self, prompt, *, system, role="generation", only=None):
        body = self.complete(prompt, system=system, role=role, only=only)
        return self.parse_object(body)
