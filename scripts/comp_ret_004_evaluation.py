"""Оценка выдачи и агрегирование ограниченных блоков COMP-RET-004."""

import asyncio
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby, islice
from pathlib import Path
from threading import Event
from time import perf_counter
import os
import tempfile

import numpy as np

from comp_ret_004_grid import CATEGORIES, GRAPH_FIELDS


QUALITY = (
    "all_required_evidence", "evidence_recall", "all_required", "precision", "recall", "f1",
    "mrr", "map", "ndcg", "hit_rate", "evidence_step_1", "evidence_step_2", "evidence_step_3",
    "unjudged_fraction", "judged_precision",
    "id_based_context_precision", "id_based_context_recall",
    "non_llm_context_precision_with_reference", "non_llm_context_recall",
)
PACKING = QUALITY + ("tokens", "fill_fraction", "documents", "packing_seconds")
TELEMETRY = ("retrieval_seconds", "reranking_seconds", "rrf_seconds",
    "candidates_examined", "nodes_read", "edges_read",
    "returned_paths", "selected_vertices", "selected_edges", "candidate_documents", "rss_gib",
)
PACKED = PACKING + TELEMETRY + ("latency_seconds",)
PREFIX = QUALITY + ("documents",)
GROUPS = ("all", "multi_hop", *CATEGORIES)
LATENCY = PACKED.index("latency_seconds")
TOKENS = PACKED.index("tokens")
FUSION_BATCH = 32
CHECKPOINT_QUESTIONS = 16


def atomic_npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def window_key(row):
    return row["document_id"], row["text_sha256"], row["start"], row["end"]


def window_references(rows):
    return [dict(zip(("document_id", "text_sha256", "start", "end"), window_key(row), strict=True)) for row in rows]


def memo(cache, key, compute, maximum=384):
    if key in cache:
        cache.move_to_end(key)
        return cache[key]
    value = cache[key] = compute()
    if len(cache) > maximum:
        cache.popitem(last=False)
    return value


class QuestionEvaluator:
    def __init__(self, runtime, gold):
        from comp_ret_002_metrics import RagasScorers
        from comp_ret_003_trials import CachedTokenizer

        self.runtime, self.gold = runtime, gold
        self.tokenizer = CachedTokenizer(runtime.tokenizer)
        self.ragas = RagasScorers()
        self.packs, self.metrics, self.validated = OrderedDict(), OrderedDict(), OrderedDict()

    def rank_keys(self, rows):
        from comp_ret_003_trials import verify_ranking

        keys = []
        for row in rows:
            key = window_key(row)
            memo(self.validated, (key, row["text"]), lambda: verify_ranking([row], self.runtime.documents), maximum=1024)
            keys.append(key)
        return tuple(keys)

    async def score(self, windows, keys, top):
        from comp_ret_002_metrics import document_scores, exact_evidence

        key = top, keys
        if key in self.metrics:
            self.metrics.move_to_end(key)
            return self.metrics[key]
        start = perf_counter()
        ragas, unavailable = await self.ragas.score(windows, self.gold)
        scores = {
            **document_scores([row["document_id"] for row in windows], self.gold, top),
            **exact_evidence(windows, self.gold["evidence_provenance"]), **ragas,
        }
        self.runtime.timings.add("metrics", perf_counter() - start)
        return memo(self.metrics, key, lambda: (scores, unavailable), maximum=1024)

    def packing(self, ranked, keys, top, budget):
        from cgraph.comparison.adapters import pack

        def compute():
            start = perf_counter()
            context = pack(ranked[:top], self.tokenizer, budget, top)
            duration = perf_counter() - start
            self.runtime.timings.add("packing", duration)
            if context["tokens"] > budget:
                raise ValueError("Упаковка превысила бюджет")
            return context, duration

        return memo(self.packs, (keys[:top], top, budget), compute, maximum=256)

    async def packed_view(self, ranking, keys, top, budget, telemetry, rss):
        context, seconds = self.packing(ranking, keys, top, budget)
        scores, unavailable = await self.score(context["windows"], tuple(map(window_key, context["windows"])), top)
        value = dict(scores, **telemetry, tokens=context["tokens"], fill_fraction=context["tokens"] / budget,
                     documents=len(context["windows"]), packing_seconds=seconds, rss_gib=rss)
        value["latency_seconds"] = sum(
            value.get(phase, 0) for phase in ("retrieval_seconds", "reranking_seconds", "rrf_seconds", "packing_seconds"))
        return value, unavailable, context

    async def rank_views(self, ranked, keys, outputs, cutoffs):
        prefix = np.full((len(cutoffs), len(PREFIX)), np.nan)
        packed = np.empty((len(outputs), len(PACKING)))
        largest_top = max(top for top, _ in outputs)
        for i, cut in enumerate(cutoffs):
            if cut > largest_top:
                break
            scores, _ = await self.score(ranked[:cut], keys[:cut], cut)
            prefix[i] = [*map(scores.get, QUALITY), min(len(ranked), cut)]
        for i, (top, budget) in enumerate(outputs):
            values, _, _ = await self.packed_view(ranked, keys, top, budget, {}, 0)
            packed[i] = list(map(values.get, PACKING))
        return packed, prefix


def graph_input(state, parameters):
    return state.graph(dict(zip(GRAPH_FIELDS, parameters, strict=True))) if parameters else None


def _chunks(rows, size):
    while batch := tuple(islice(rows, size)):
        yield batch


async def evaluate_question(block, runtime, state, gold, resource_check):
    evaluator = QuestionEvaluator(runtime, gold)
    resource_check()
    graph = graph_input(state, block.graph)
    packed = np.full((block.size, len(PACKED)), np.nan)
    prefix = np.full((block.ranking_count, len(block.cutoffs), len(PREFIX)), np.nan)
    plan = block.rankings[:block.ranking_count]
    equivalent = OrderedDict()
    trial = rank_index = 0
    for (method, limit), heads in groupby(plan, key=lambda row: (row.method, row.paths)):
        for batch in _chunks(heads, FUSION_BATCH):
            rss = resource_check()
            top_limit = max(
                top for index in range(rank_index, rank_index + len(batch)) for top, _ in block.trial_outputs(index))
            rankings = state.rankings(method, graph, limit, tuple(rank.fusion for rank in batch), top_limit=top_limit)
            for ranked, telemetry in rankings:
                outputs = block.trial_outputs(rank_index)
                keys = evaluator.rank_keys(ranked)
                signature = keys, outputs
                if signature not in equivalent:
                    value = await evaluator.rank_views(ranked, keys, outputs, block.cutoffs)
                    memo(equivalent, signature, lambda: value, maximum=384)
                views, prefix[rank_index] = equivalent[signature]
                equivalent.move_to_end(signature)
                next_trial = trial + len(outputs)
                packed[trial:next_trial, :len(PACKING)] = views
                packed[trial:next_trial, len(PACKING):LATENCY] = [
                    rss if key == "rss_gib" else telemetry[key] for key in TELEMETRY]
                packed[trial:next_trial, LATENCY] = views[:, -1] + sum(
                    telemetry[key] for key in ("retrieval_seconds", "reranking_seconds", "rrf_seconds"))
                trial = next_trial
                rank_index += 1
    if trial != block.size or rank_index != block.ranking_count:
        raise ValueError("Неполная оценка блока")
    return packed, prefix


def _partition(gold):
    category = gold["question_type"]
    return (0, GROUPS.index(category)) if len(gold["evidence_provenance"]) == 1 else (0, 1, GROUPS.index(category))


class Accumulator:
    def __init__(self, block, count):
        pack_shape = (len(GROUPS), block.size, len(PACKED))
        prefix_shape = (len(GROUPS), block.ranking_count, len(block.cutoffs), len(PREFIX))
        self.sums = np.zeros(pack_shape)
        self.counts = np.zeros(pack_shape, dtype=np.uint16)
        self.prefix_sums = np.zeros(prefix_shape)
        self.prefix_counts = np.zeros(prefix_shape, dtype=np.uint16)
        self.latency = np.empty((count, block.size), dtype=np.float64)

    def add(self, index, gold, packed, prefix):
        good, prefix_good = np.isfinite(packed), np.isfinite(prefix)
        finite = np.where(good, packed, 0.0)
        prefix_finite = np.where(prefix_good, prefix, 0.0)
        for group in _partition(gold):
            self.sums[group] += finite
            self.counts[group] += good
            self.prefix_sums[group] += prefix_finite
            self.prefix_counts[group] += prefix_good
        self.latency[index] = packed[:, LATENCY]

    def restore(self, chunk, offset):
        for name in ("sums", "counts", "prefix_sums", "prefix_counts"):
            getattr(self, name)[:] += chunk[name]
        latency = chunk["latency"]
        self.latency[offset:offset + len(latency)] = latency

    def result(self):
        p50, p95 = np.quantile(self.latency, (0.50, 0.95), axis=0)
        return dict(sums=self.sums, counts=self.counts, prefix_sums=self.prefix_sums,
                    prefix_counts=self.prefix_counts, p50=p50, p95=p95)


def evaluate_block(block, runtime, states, dataset, workers, directory, resource_check, bar):
    result_path = directory / "aggregate.npz"
    if result_path.exists():
        return
    parts = tuple(directory / f"part-{offset:03}.npz" for offset in range(0, len(dataset), CHECKPOINT_QUESTIONS))
    interrupted = Event()

    def worker_check():
        if interrupted.is_set():
            raise RuntimeError("Вычисление блока остановлено")
        return resource_check()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, path in enumerate(parts):
            offset = index * CHECKPOINT_QUESTIONS
            questions = dataset[offset:offset + CHECKPOINT_QUESTIONS]
            if path.exists():
                bar.update(len(questions) * block.size)
                continue
            partial = Accumulator(block, len(questions))

            def work(gold):
                return asyncio.run(evaluate_question(block, runtime, states[gold["question_id"]], gold, worker_check))

            for start in range(0, len(questions), workers):
                batch = questions[start:start + workers]
                futures = [pool.submit(work, gold) for gold in batch]
                try:
                    for i, (gold, future) in enumerate(zip(batch, futures, strict=True), start):
                        partial.add(i, gold, *future.result())
                        bar.update(block.size)
                except BaseException:
                    interrupted.set()
                    for future in futures:
                        future.cancel()
                    raise
            resource_check()
            start = perf_counter()
            atomic_npz(path, **vars(partial))
            runtime.timings.add("writing_results", perf_counter() - start)
            del partial
    total = Accumulator(block, len(dataset))
    for index, path in enumerate(parts):
        with np.load(path, allow_pickle=False) as partial:
            total.restore(partial, index * CHECKPOINT_QUESTIONS)
    resource_check()
    start = perf_counter()
    atomic_npz(result_path, **total.result())
    runtime.timings.add("writing_results", perf_counter() - start)
    for path in parts:
        path.unlink()


async def profile_detail(runtime, state, gold, profile, resource_check):
    from comp_ret_004_grid import profile_ranking, profile_graph

    rank = profile_ranking(profile)
    rss = resource_check()
    graph = graph_input(state, profile_graph(profile))
    [(ranked, telemetry)] = state.rankings(rank.method, graph, rank.paths, (rank.fusion,), top_limit=profile["top_k"])
    evaluator = QuestionEvaluator(runtime, gold)
    scores, unavailable, context = await evaluator.packed_view(
        ranked, evaluator.rank_keys(ranked), profile["top_k"], profile["budget"], telemetry, rss)
    return dict(metrics=scores, unavailable=unavailable, ranking=window_references(ranked),
                context=window_references(context["windows"]))
