"""Планирование без блокирования очередей другими моделями."""

import asyncio
from collections import deque
from contextlib import ExitStack, closing
from threading import Event
from time import time
from types import SimpleNamespace

from cgraph.corpus200_ragas_api import DailyQuota, RateLimiter, Store, retry_delay

from .design import MODELS


class Deferred(DailyQuota):
    pass


class Quotas(ExitStack):
    def __init__(self, folder, args, *, clock=time):
        super().__init__()
        self.clock = clock
        self.shared_headers = not args.independent_quotas
        self.limiters = {}
        for index,name in enumerate((*MODELS,"organization")):
            scope = "org_" if name == "organization" else ""
            settings = SimpleNamespace(
                **{field:getattr(args, scope+field) for field in RateLimiter.WINDOWS},
                reserve=0,max_requests=args.max_requests,max_tokens=args.max_api_tokens)
            store = self.enter_context(closing(Store(folder/f"quota_{index}.sqlite")))
            self.limiters[name] = RateLimiter(store,settings,Event(),clock=clock)

    def scopes(self, model):
        return (self.limiters[model],self.limiters["organization"])

    def blocks(self, model, predicted):
        now = self.clock()
        return [block for limiter in self.scopes(model)
                for block in limiter._blocks(limiter.store.db,now,predicted)]

    def reserve(self, model, predicted, job=None):
        if self.blocks(model,predicted):
            self.defer(model)
        attempts = [(limiter,limiter.reserve(predicted)) for limiter in self.scopes(model)]
        if job is not None:
            limiter,attempt = attempts[0]
            old = limiter.store.get("job_attempts",job) or []
            limiter.store.put("job_attempts",job,[*old,attempt])
        return attempts

    def history(self, model, job):
        store = self.limiters[model].store
        ids = store.get("job_attempts",job) or []
        statuses = [store.db.execute("SELECT status FROM attempts WHERE id=?",(attempt,)).fetchone()[0]
                    for attempt in ids]
        headers = [store.get("rate_headers",str(attempt)) for attempt in ids]
        return dict(requests=len(ids),retries=max(0,len(ids)-1),rate_limit_errors=statuses.count("429"),
                    rate_limit_headers=[header for header in headers if header is not None])

    def finish(self, attempts, response, usage=None):
        code = response.status_code if response is not None else None
        rate_limited = code == 429
        delay = None
        if rate_limited:
            reset = retry_delay(response.headers.get("retry-after"),self.clock())
            delay = max(1,reset if reset is not None else 60)
        body = {"usage":{"prompt_tokens":usage.get("input_tokens"),
                         "completion_tokens":usage.get("output_tokens")}} if usage else {}
        for index,(limiter,attempt) in enumerate(attempts):
            own_headers = index == 0 or self.shared_headers
            limiter.finish(attempt,str(code or "interrupted"),response=response if own_headers else None,
                           delay=delay if own_headers else None,daily=bool(own_headers and delay and delay >= 1800))
            if index == 0 and response is not None:
                limiter.store.put("rate_headers",str(attempt),{
                    key:value for key,value in response.headers.items()
                    if key.startswith("x-ratelimit-") or key == "retry-after"})
            if body and all(type(value) is int and value >= 0 for value in body["usage"].values()):
                inp,out = body["usage"].values()
                with limiter.store.transaction() as db:
                    db.execute("UPDATE attempts SET charged=?,prompt=?,completion=? WHERE id=?",
                               (inp+out,inp,out,attempt))

    @staticmethod
    def defer(model):
        raise Deferred(f"Квота временно блокирует {model}")


async def round_robin(queues, blocks, work, *, clock=time, sleep=asyncio.sleep):
    pending = {model:deque(jobs) for model,jobs in queues.items()}
    while any(pending.values()):
        deadlines = []
        progressed = False
        for model,queue in pending.items():
            if not queue:
                continue
            job = queue[0]
            limits = blocks(job)
            if limits:
                if not any(daily or reset is None for _,reset,daily in limits):
                    deadlines.append(max(reset for _,reset,_ in limits))
                continue
            try:
                await work(job)
            except Deferred:
                limits = blocks(job)
                if not limits:
                    raise
                if not any(daily or reset is None for _,reset,daily in limits):
                    deadlines.append(max(reset for _,reset,_ in limits))
            else:
                progressed = True
                queue.popleft()
        if not progressed:
            if not deadlines:
                raise DailyQuota("Оставшиеся переводы ожидают сброса суточной квоты. Повторите команду запуска после сброса.")
            await sleep(min(30,max(.01,min(deadlines)-clock())))
