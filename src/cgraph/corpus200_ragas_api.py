"""Долговременный бюджет, атомарные записи и транспорт для Corpus200 RAGAS."""

import hashlib
import json
import math
import random
import re
import sqlite3
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field
from tqdm import tqdm


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model: Literal["openai/gpt-oss-120b", "openai/gpt-oss-20b"]
    rpm: int = Field(gt=0)
    tpm: int = Field(gt=0)
    rpd: int = Field(gt=0)
    tpd: int = Field(gt=0)
    reserve: float = Field(ge=0, lt=0.5)
    max_completion_tokens: int = Field(gt=0)
    prompt_token_overhead: int = Field(ge=0)
    max_requests: int = Field(gt=0)
    max_tokens: int = Field(gt=0)
    max_attempts: int = Field(ge=1, le=12)
    timeout_seconds: float = Field(gt=0, le=180)


class RunStopped(RuntimeError):
    pass


class DailyQuota(RunStopped):
    pass


class ProviderError(RuntimeError):
    pass


class InvalidResult(ValueError):
    pass


def json_text(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def digest(value):
    return hashlib.sha256(json_text(value).encode("utf-8")).hexdigest()


def file_sha(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def utc_time(timestamp):
    return datetime.fromtimestamp(timestamp, timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, path, *, legacy=True):
        self.lock = threading.RLock()
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS records (
                kind TEXT NOT NULL, id TEXT NOT NULL, value TEXT NOT NULL,
                PRIMARY KEY (kind, id)
            );
            CREATE TABLE IF NOT EXISTS attempts (
                id INTEGER PRIMARY KEY, at REAL NOT NULL, planned INTEGER NOT NULL,
                charged INTEGER NOT NULL, status TEXT NOT NULL,
                prompt INTEGER, completion INTEGER
            );
            CREATE INDEX IF NOT EXISTS attempts_at ON attempts(at);
            CREATE TABLE IF NOT EXISTS quota (
                name TEXT PRIMARY KEY, remaining INTEGER, reset REAL
            );
        """)
        if legacy:
            with self.db:
                self.db.execute("UPDATE attempts SET status='interrupted' WHERE status='pending'")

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
        with self.lock:
            self.db.close()

    def get(self, kind, key):
        with self.lock:
            row = self.db.execute("SELECT value FROM records WHERE kind=? AND id=?", (kind, key)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, kind, key, value):
        with self.transaction() as db:
            self.write(db, kind, key, value)

    @staticmethod
    def write(db, kind, key, value):
        db.execute("INSERT OR REPLACE INTO records VALUES (?,?,?)", (kind, key, json_text(value)))

    def count(self, kind):
        with self.lock:
            return self.db.execute("SELECT COUNT(*) FROM records WHERE kind=?", (kind,)).fetchone()[0]

    def rows(self, kind):
        with self.lock:
            rows = self.db.execute("SELECT value FROM records WHERE kind=? ORDER BY id", (kind,)).fetchall()
        return [json.loads(row[0]) for row in rows]


def retry_delay(value, now):
    if not value:
        return None
    try:
        delay = float(value)
        return max(0, delay) if math.isfinite(delay) else None
    except ValueError:
        try:
            return max(0, parsedate_to_datetime(value).timestamp() - now)
        except (ValueError, TypeError, OverflowError):
            return None


def groq_duration(value):
    units = {"d": 86400, "h": 3600, "m": 60, "s": 1, "ms": 0.001}
    if not value or not re.fullmatch(r"(?:\d+(?:\.\d+)?(?:ms|[dhms]))+", value):
        return None
    result = sum(float(n) * units[u] for n, u in re.findall(r"(\d+(?:\.\d+)?)(ms|[dhms])", value))
    return result if math.isfinite(result) else None


class RateLimiter:
    WINDOWS = {"rpm": 60, "tpm": 60, "rpd": 86400, "tpd": 86400}

    def __init__(self, store, settings, stop, *, wait_daily=False, clock=time.time, sleep=None, emit=tqdm.write):
        self.store = store
        self.settings = settings
        self.stop = stop
        self.wait_daily = wait_daily
        self.clock = clock
        self.sleep = sleep or stop.wait
        self.emit = emit
        self.limits = {name: max(1, math.floor(getattr(settings, name) * (1 - settings.reserve)))
                       for name in self.WINDOWS}
        self.last_wait = None
        self.failure = None

    def stats(self):
        with self.store.lock:
            db = self.store.db
            now = self.clock()
            status = dict(db.execute("SELECT status, COUNT(*) FROM attempts GROUP BY status"))
            totals = db.execute("SELECT COALESCE(SUM(prompt),0), COALESCE(SUM(completion),0), "
                                "COALESCE(SUM(planned),0), COALESCE(SUM(charged),0) FROM attempts").fetchone()
            rows = list(db.execute("SELECT name,remaining,reset FROM quota WHERE reset>? OR reset IS NULL", (now,)))
            pending = self.store.get("api_meta", "cache_hits") or 0
            fingerprints = self.store.get("api_meta", "fingerprints") or {}
            headers = {metric: self.store.get("quota_header", metric) for metric in ("rpd", "tpm")}
            remaining = {}
            for name, window in self.WINDOWS.items():
                reqs, tokens = db.execute(
                    "SELECT COUNT(*), COALESCE(SUM(charged),0) FROM attempts WHERE at>?", (now - window,)
                ).fetchone()
                remaining[name] = max(0, self.limits[name] - (tokens if name.startswith("t") else reqs))
        for name, amount, _ in rows:
            if name in remaining and amount is not None:
                remaining[name] = min(remaining[name], amount)
        return dict(status=status, prompt_tokens=totals[0], completion_tokens=totals[1],
                    estimated_reserved_tokens=totals[2], accounted_tokens=totals[3], cache_hits=pending,
                    provider_fingerprints=fingerprints, provider_headers=headers,
                    remaining=remaining, provider={name: {"remaining": amount, "reset_utc": utc_time(reset) if reset else None}
                                                   for name, amount, reset in rows})

    def reserve(self, predicted):
        if predicted > min(self.limits["tpm"], self.limits["tpd"], self.settings.max_tokens):
            raise ProviderError(f"Запрос требует {predicted} токенов, превышен локальный лимит на запрос")
        while not self.stop.is_set():
            now = self.clock()
            with self.store.transaction() as db:
                if self.stop.is_set():
                    raise RunStopped("Остановка запрошена")
                if self.failure:
                    raise self.failure
                total, tokens = db.execute("SELECT COUNT(*), COALESCE(SUM(charged),0) FROM attempts").fetchone()
                if total >= self.settings.max_requests or tokens + predicted > self.settings.max_tokens:
                    raise ProviderError("Исчерпан бюджет запуска")
                blocks = self._blocks(db, now, predicted)
                if not blocks:
                    row = db.execute("INSERT INTO attempts(at,planned,charged,status) VALUES (?,?,?,'pending')",
                                     (now, predicted, predicted))
                    db.execute("UPDATE quota SET remaining=remaining-1 WHERE name='rpd' AND reset>?", (now,))
                    db.execute("UPDATE quota SET remaining=remaining-? WHERE name='tpm' AND reset>?",
                               (predicted, now))
                    return row.lastrowid
            self._wait(blocks, now)
        raise RunStopped("Остановка запрошена")

    def _blocks(self, db, now, predicted):
        blocks = []
        for name, window in self.WINDOWS.items():
            token_budget = name.startswith("t")
            amount = predicted if token_budget else 1
            entries = db.execute("SELECT at,charged FROM attempts WHERE at>? ORDER BY at", (now - window,)).fetchall()
            used = sum(charge for _, charge in entries) if token_budget else len(entries)
            if used + amount > self.limits[name]:
                for timestamp, charge in entries:
                    used -= charge if token_budget else 1
                    if used + amount <= self.limits[name]:
                        blocks.append((name.upper() + " (локальное окно)", timestamp + window, window == 86400))
                        break
        for name, remaining, reset in db.execute("SELECT name,remaining,reset FROM quota"):
            if reset is not None and reset <= now:
                continue
            if name in ("daily", "cooldown") or remaining < (predicted if name == "tpm" else 1):
                blocks.append((name, reset, name in ("daily", "rpd")))
        return blocks

    def _wait(self, blocks, now):
        day_stops = [(reason, reset) for reason, reset, daily in blocks
                     if daily and (reset is None or not self.wait_daily)]
        if day_stops:
            reason, reset = max(day_stops, key=lambda row: row[1] if row[1] is not None else math.inf)
            label = utc_time(reset) if reset is not None else "не подтверждено"
            raise DailyQuota(f"{reason}: суточная квота. Возобновление UTC {label}")
        reason, reset, _ = max(blocks, key=lambda row: row[1])
        message = (reason, round(reset), tuple(self.stats()["remaining"].items()))
        if message != self.last_wait:
            self.emit(f"Ожидание {reason} до {utc_time(reset)}. Остатки {dict(message[2])}")
            self.last_wait = message
        self.sleep(min(30, max(0.01, reset - now)))

    def set_daily_reset(self, timestamp):
        if not math.isfinite(timestamp):
            raise ValueError("Некорректное время сброса")
        with self.store.transaction() as db:
            changed = db.execute("UPDATE quota SET reset=? WHERE name='daily' AND reset IS NULL", (timestamp,))
            if changed.rowcount != 1:
                raise ValueError("В checkpoint отсутствует суточная блокировка с неизвестным сбросом")

    def _provider_headers(self, db, response, now):
        for name, metric in (("rpd", "requests"), ("tpm", "tokens")):
            prefix = "x-ratelimit-"
            remain = response.headers.get(f"{prefix}remaining-{metric}", "")
            reset = groq_duration(response.headers.get(f"{prefix}reset-{metric}"))
            if not remain.lstrip("-").isdigit() or reset is None:
                continue
            limit = response.headers.get(f"{prefix}limit-{metric}", "")
            limit_value = int(limit) if limit.isdigit() else None
            Store.write(db, "quota_header", name, {"limit": limit_value, "remaining": int(remain),
                                                  "reset_utc": utc_time(now + reset)})
            margin = math.ceil(limit_value * self.settings.reserve) if limit_value is not None else 0
            inflight, reserved = db.execute("SELECT COUNT(*),COALESCE(SUM(planned),0) FROM attempts "
                                            "WHERE status='pending'").fetchone()
            remaining = int(remain) - margin - (inflight if name == "rpd" else reserved)
            prior = db.execute("SELECT remaining, reset FROM quota WHERE name=?", (name,)).fetchone()
            # Учитываем запоздалые ответы консервативно в пределах текущего окна.
            if prior and prior[1] > now:
                remaining = min(remaining, prior[0])
                reset = max(reset, prior[1] - now)
            db.execute("INSERT OR REPLACE INTO quota VALUES (?,?,?)", (name, remaining, now + reset))

    def finish(self, attempt, status, *, response=None, cached=None, delay=None, daily=False):
        now = self.clock()
        body = cached[1] if cached else {}
        usage = body.get("usage")
        usage = usage if isinstance(usage, dict) else {}
        prompt, completion = usage.get("prompt_tokens"), usage.get("completion_tokens")
        known = all(type(x) is int and x >= 0 for x in (prompt, completion))
        with self.store.transaction() as db:
            db.execute("UPDATE attempts SET status=?, charged=COALESCE(?,charged), prompt=?, completion=? WHERE id=?",
                       (status, prompt + completion if known else None, prompt if known else None,
                        completion if known else None, attempt))
            if cached:
                Store.write(db, "http", *cached)
                fingerprint = body.get("system_fingerprint")
                if isinstance(fingerprint, str) and fingerprint:
                    counts = self.store.get("api_meta", "fingerprints") or {}
                    counts[fingerprint] = counts.get(fingerprint, 0) + 1
                    Store.write(db, "api_meta", "fingerprints", counts)
            if response is not None:
                self._provider_headers(db, response, now)
            if daily:
                current = db.execute("SELECT reset FROM quota WHERE name='daily'").fetchone()
                reset = now + delay if delay is not None else None
                if current is None or (current[0] is not None and (reset is None or reset > current[0])):
                    db.execute("INSERT OR REPLACE INTO quota VALUES ('daily',NULL,?)", (reset,))
            elif delay is not None:
                db.execute("INSERT INTO quota VALUES ('cooldown',NULL,?) "
                           "ON CONFLICT(name) DO UPDATE SET reset=MAX(reset,excluded.reset)", (now + delay,))


class Groq:
    BASE = "https://api.groq.com/openai/v1"

    def __init__(self, client, limiter, encoding, seed):
        self.client = client
        self.limiter = limiter
        self.store = limiter.store
        self.settings = limiter.settings
        self.encoding = encoding
        self.seed = seed
        self.locks = [threading.Lock() for _ in range(64)]

    def error(self, exc):
        with self.store.lock:
            if self.limiter.failure is None:
                self.limiter.failure = exc
        return self.limiter.failure

    def complete(self, prompt, *, system=None, max_completion_tokens=None, role=None):
        messages = [{"role": "user", "content": prompt}]
        if system:
            messages.insert(0, {"role": "system", "content": system})
        payload = dict(model=self.settings.model, messages=messages, temperature=0, seed=self.seed,
                       reasoning_effort="low", include_reasoning=False, response_format={"type": "json_object"},
                       max_completion_tokens=max_completion_tokens or self.settings.max_completion_tokens)
        key = digest([self.BASE, payload])
        with self.locks[int(key[:4], 16) % len(self.locks)]:
            if self.limiter.stop.is_set():
                raise RunStopped("Остановка запрошена")
            cached = self.store.get("http", key)
            if cached is not None:
                with self.store.transaction() as db:
                    hits = self.store.get("api_meta", "cache_hits") or 0
                    Store.write(db, "api_meta", "cache_hits", hits + 1)
                return cached
            planned = (sum(len(self.encoding.encode(m["content"], disallowed_special=())) for m in messages)
                       + self.settings.prompt_token_overhead + payload["max_completion_tokens"])
            try:
                return self._send(key, payload, planned)
            except (DailyQuota, ProviderError) as exc:
                raise self.error(exc) from None

    def _send(self, key, payload, planned):
        for attempt in range(self.settings.max_attempts):
            if self.limiter.failure:
                raise self.limiter.failure
            reservation = self.limiter.reserve(planned)
            if self.limiter.stop.is_set():
                raise RunStopped("Остановка запрошена")
            if self.limiter.failure:
                raise self.limiter.failure
            base_backoff = min(60, 2 ** attempt)
            jitter = random.SystemRandom().uniform(0, 0.75)
            backoff = base_backoff + jitter
            try:
                response = self.client.post(f"{self.BASE}/chat/completions", json=payload)
            except httpx.TransportError:
                self.limiter.finish(reservation, "transport_error", delay=backoff)
                continue
            status = response.status_code
            if 200 <= status < 300:
                try:
                    body = response.json()
                    if not isinstance(body, dict):
                        raise ValueError
                except ValueError:
                    self.limiter.finish(reservation, "invalid_http_json", response=response, delay=backoff)
                    continue
                self.limiter.finish(reservation, "ok", response=response, cached=(key, body))
                return body
            if status == 429:
                message = response.text[:4096].casefold()
                if any(marker in message for marker in ("insufficient_quota", "insufficient balance", "billing", "credit balance")):
                    self.limiter.finish(reservation, "billing", response=response)
                    raise ProviderError("Groq HTTP 429: баланс или ограничение биллинга")
                daily = any(marker in message for marker in
                            ("requests per day", "tokens per day", "daily", "(rpd)", "(tpd)", '"rpd"', '"tpd"'))
                daily = daily or response.headers.get("x-ratelimit-remaining-requests") == "0"
                after = retry_delay(response.headers.get("retry-after"), self.limiter.clock())
                if daily:
                    # Заголовок RPD относится только к числу запросов, поэтому для TPD нужен Retry-After.
                    reset = (groq_duration(response.headers.get("x-ratelimit-reset-requests"))
                             if response.headers.get("x-ratelimit-remaining-requests") == "0" else None)
                    known = [value for value in (after, reset) if value is not None]
                    delay = max(known) + jitter if known else None
                    self.limiter.finish(reservation, "429_daily", response=response, delay=delay, daily=True)
                    if delay is None or not self.limiter.wait_daily:
                        reset_label = utc_time(self.limiter.clock() + delay) if delay is not None else "не подтверждено"
                        raise DailyQuota(f"Groq HTTP 429: суточная квота. Возобновление UTC {reset_label}")
                else:
                    self.limiter.finish(reservation, "429", response=response,
                                        delay=max(after or 0, base_backoff) + jitter)
                continue
            transient = status in (408, 500, 502, 503, 504)
            self.limiter.finish(reservation, str(status), response=response, delay=backoff if transient else None)
            if not transient:
                raise ProviderError(f"Groq HTTP {status}")
        raise ProviderError("Исчерпаны попытки Groq")

    def object(self, prompt, *, system, role=None):
        body = self.complete(prompt, system=system, role=role)
        return self.parse_object(body)

    @staticmethod
    def parse_object(body):
        try:
            choice = body["choices"][0]
            if choice["finish_reason"] != "stop":
                raise ValueError
            result = json.loads(choice["message"]["content"])
            if not isinstance(result, dict):
                raise ValueError
            return result
        except (KeyError, IndexError, TypeError, ValueError):
            raise InvalidResult("Модель не вернула полный JSON-объект") from None
