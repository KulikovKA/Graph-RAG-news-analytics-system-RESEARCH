"""Контролируемые профили, повторная упаковка и оценка COMP-RET-003."""

import asyncio
from collections import Counter
from functools import lru_cache
from time import perf_counter
from types import SimpleNamespace

from cgraph.comparison.adapters import pack, retrieve
from cgraph.comparison.storage import checked, digest
from comp_ret_002_metrics import BUDGETS as OLD_BUDGETS, KS, RagasScorers, document_scores, exact_evidence
from comp_ret_003_graph import prepare_graph
from run_comp_ret_002 import METHODS

BUDGETS = (*OLD_BUDGETS, 6144, 8192, 12288, 16384)
PATH_BUDGETS = (2048, 4096, 8192, 16384)
PATH_LIMITS = (5, 10, 20, 50, 75, 100, 125, 150)
TOP_LIMITS = (20, 30, 50)
FULL_METHOD = "full_hybrid_graph"
FULL_WEIGHTS = (2.0, 1.0, 0.5)
EXPERIMENTS = tuple(f"EXP-{i:02}" for i in range(1, 7))


def rank_documents(candidates, top):
    unique = {}
    for candidate in candidates:
        unique.setdefault(candidate["document_id"], candidate)
        if len(unique) == top:
            break
    return list(unique.values())


class CachedTokenizer:
    def __init__(self, tokenizer):
        self.separate_counts = tokenizer.separate_counts
        self.count = lru_cache(maxsize=1024)(tokenizer.count)
        self.cached_offsets = lru_cache(maxsize=256)(tokenizer.offsets)

    def offsets(self, text):
        return list(self.cached_offsets(text))


class PreviousEmbeddingCache:
    def __init__(self, previous, encoder):
        self.previous = previous
        self.fallback = encoder.cache
        self.recipe = {"embedding_recipe": encoder.recipe}

    def get(self, stage, inputs, compute):
        path = self.previous / stage / (digest([self.recipe, stage, inputs]) + ".json")
        if path.is_file():
            return checked(path), True
        return self.fallback.get(stage, inputs, compute)


class LiveRetrieval:
    """Поисковый интерфейс принимает только query DTO, профили и открытые данные."""

    def __init__(self, baseline, primitives, graph, analyzer, profiles, query, expanded=()):
        self.baseline, self.primitives = baseline, primitives
        self.graph, self.analyzer, self.profiles, self.query = graph, analyzer, profiles, query
        self.analysis = None
        self.analysis_seconds = 0.0
        self.channels, self.graphs, self.outputs = {}, {}, {}
        self.channel_keys = set()
        self.encoder = baseline.encoder
        self.expanded = expanded

    def retrieve(self, channel, query, config):
        key = (channel, config["candidates"], config.get("cosine") if channel == "dense" else None)
        self.channel_keys.add(key)
        if key not in self.channels:
            start = perf_counter()
            rows, counts = self.baseline.retrieve(channel, query, config)
            self.channels[key] = (rows, counts, perf_counter() - start)
        rows, counts, _ = self.channels[key]
        return rows, counts

    def graph_input(self, method):
        profile = self.profiles[method]
        graph_settings = {key: profile[key] for key in
                          ("initial_entities", "cosine", "bfs_depth", "neighbors", "edges",
                           "candidates", "relevance_threshold")}
        limit = max(PATH_LIMITS) if method in self.expanded else 5
        key = digest([graph_settings, limit])
        if key not in self.graphs:
            if self.analysis is None:
                start = perf_counter()
                with self.encoder._lock:
                    self.analysis = self.analyzer.analyze(self.query.text)
                self.analysis_seconds = perf_counter() - start
            self.graphs[key] = prepare_graph(self.graph, self.query, profile, self.analysis, max_limit=limit)
        return self.graphs[key]

    def run(self, method, limit=5):
        key = (method, limit)
        if key in self.outputs:
            return self.outputs[key]
        graph_method = "hybrid_graph" if method == FULL_METHOD else method
        profile = self.profiles[graph_method]
        graph = self.graph_input(graph_method) if "graph" in method else None
        self.channel_keys.clear()
        start = perf_counter()
        # Тайминг общего вычисления не приписывается только первой конфигурации.
        previously_cached = set(self.channels)
        if method == FULL_METHOD:
            baseline_profile = self.profiles["hybrid"]
            bm25, lexical = self.retrieve("bm25", self.query, baseline_profile)
            dense, semantic = self.retrieve("dense", self.query, baseline_profile)
            streams = (bm25, dense, graph.candidates(limit))
            windows = {}
            for stream in streams:
                for window in stream:
                    windows.setdefault(window["document_id"], window)
            rankings = [list(dict.fromkeys(row["document_id"] for row in stream)) for stream in streams]
            fusion = self.primitives.fuse_ranked_ids(rankings, k=baseline_profile["rrf_k"], weights=FULL_WEIGHTS)
            rows = [dict(windows[doc], score=score) for doc, score in fusion[:baseline_profile["candidates"]]]
            counts = {name: lexical[name] + semantic[name] + graph.diagnostics[name]
                      for name in ("candidates_examined", "nodes_read", "edges_read")}
        else:
            graph_adapter = None
            if graph is not None:
                graph_adapter = SimpleNamespace(
                    retrieve=lambda query, config, analysis: (graph.candidates(limit), graph.diagnostics))
            rows, counts = retrieve(method, self.query, profile, self, self.primitives,
                                    graph_adapter, self.analysis)
        finish = perf_counter() - start
        new_channels = self.channel_keys - previously_cached
        channel_seconds = sum(self.channels[c][2] for c in self.channel_keys)
        assembly = max(0.0, finish - sum(self.channels[c][2] for c in new_channels))
        retrieval = channel_seconds
        reranking = 0.0
        if graph is not None:
            retrieval += self.analysis_seconds + graph.timing["retrieval_seconds"]
            reranking = graph.timing["reranking_seconds"]
        if profile["reranker"]:
            reranking += assembly
        else:
            retrieval += assembly
        self.outputs[key] = (rows, {
            "measurement": "live_shared",
            "retrieval_seconds": retrieval,
            "reranking_seconds": reranking,
            "nodes_read": counts["nodes_read"],
            "edges_read": counts["edges_read"],
            "candidates_examined": counts["candidates_examined"],
            "returned_paths": graph.returned_paths(limit) if graph else 0,
            "candidate_documents": len({row["document_id"] for row in rows}),
        })
        return self.outputs[key]


def verify_ranking(ranked, documents):
    for window in ranked:
        doc = documents[window["document_id"]]
        left, right = window["start"], window["end"]
        if (window["text_sha256"] != doc["text_sha256"] or not 0 <= left < right <= len(doc["text"])
                or doc["text"][left:right] != window["text"]):
            raise ValueError("Невалидные Unicode offsets найденного окна")


class Evaluator:
    def __init__(self, gold, tokenizer, documents):
        self.gold, self.documents = gold, documents
        self.tokenizer = CachedTokenizer(tokenizer)
        self.ragas = RagasScorers()
        self.metric_cache = {}
        self.pack_cache = {}

    async def view(self, windows, k):
        key = (k, tuple((w["document_id"], w["start"], w["end"], w["text_sha256"]) for w in windows))
        if key not in self.metric_cache:
            scores, unavailable = await self.ragas.score(windows, self.gold)
            self.metric_cache[key] = dict(metrics={
                **document_scores([w["document_id"] for w in windows], self.gold, k),
                **exact_evidence(windows, self.gold["evidence_provenance"]), **scores,
            }, unavailable=unavailable)
        return self.metric_cache[key]

    async def configuration(self, ranked, top, budgets):
        verify_ranking(ranked, self.documents)
        unbudgeted = {f"k{k}": await self.view(ranked[:k], k) for k in (*KS, *(k for k in TOP_LIMITS[1:] if k <= top))}
        packed = {}
        ranking_key = digest(ranked)
        for budget in budgets:
            key = ranking_key, top, budget
            if key not in self.pack_cache:
                start = perf_counter()
                context = pack(ranked, self.tokenizer, budget, top)
                elapsed = perf_counter() - start
                if context["tokens"] > budget:
                    raise ValueError("Бюджет контекста превышен")
                self.pack_cache[key] = (context, elapsed, await self.view(context["windows"], top))
            packed[budget] = self.pack_cache[key]
        return unbudgeted, packed

    def observation(self, experiment, method, path_limit, top, budgets, ranking, timing, checkpoint=None):
        prefix, packed = asyncio.run(self.configuration(ranking, top, budgets))
        if checkpoint is not None:
            self.assert_parity(method, ranking, prefix, packed, checkpoint)
        return dict(experiment=experiment, method=method, path_limit=path_limit, top=top,
                    ranking_sha256=digest(ranking), parity_checked=checkpoint is not None, timing=timing, views={
                        **{label: dict(**value, documents=min(len(ranking), int(label[1:])))
                           for label, value in prefix.items()},
                        **{f"tokens{budget}": dict(
                            **quality, tokens=context["tokens"], fill_fraction=context["tokens"] / budget,
                            documents=len(context["document_ids"]), packing_seconds=elapsed)
                           for budget, (context, elapsed, quality) in packed.items()}
                    })

    def assert_parity(self, method, ranking, prefix, packed, checkpoint):
        if ranking != checkpoint["ranking"] or any(value != checkpoint["views"][view] for view, value in prefix.items()):
            raise ValueError(f"{self.gold['question_id']}/{method}: ranking или метрики Top-20 отличаются от COMP-RET-002")
        for budget in set(packed) & set(OLD_BUDGETS):
            context, _, quality = packed[budget]
            previous = {k: v for k, v in checkpoint["contexts"][str(budget)].items() if k != "packing_seconds"}
            if context != previous or quality != checkpoint["views"][f"tokens{budget}"]:
                raise ValueError(f"{self.gold['question_id']}/{method}/{budget}: нарушена паритетность упаковки/метрик")


def evaluate_stages(stages, gold, ranked_ids, packed_ids, fused_ids=None):
    required = set(gold["document_ids"])
    previous = None
    output = []
    stages = list(stages)
    if fused_ids is not None:
        stages.append(dict(stage="fusion", candidates=len(fused_ids), document_ids=fused_ids))
    stages.extend([dict(stage="top_k", candidates=len(ranked_ids), document_ids=ranked_ids, limits={"top_k": 20}),
                   dict(stage="context_packing", candidates=len(packed_ids), document_ids=packed_ids)])
    for stage in stages:
        ids = stage.get("document_ids")
        hits = required.intersection(ids) if ids is not None else None
        record = dict(stage, unique_documents=None if ids is None else len(set(ids)),
                      recall=None if hits is None else len(hits) / len(required),
                      lost_gold_ids=None if previous is None or hits is None else sorted(previous - hits),
                      gained_gold_ids=None if previous is None or hits is None else sorted(hits - previous))
        output.append(record)
        if hits is not None:
            previous = hits
    return output


def paired_cohorts(rows):
    values = {(row["method"], row["question_id"]): row["all_required_evidence"] for row in rows
              if row["view"] == "tokens4096" and row["required_steps"] > 1
              and row["method"] in {"hybrid", "hybrid_graph"}}
    ids = {qid for _, qid in values}
    cohorts = {row["question_id"]: "single_hop" for row in rows if row["required_steps"] == 1}
    for qid in ids:
        delta = values["hybrid_graph", qid] - values["hybrid", qid]
        cohorts[qid] = {-1: "loss", 0: "tie", 1: "win"}[delta]
    return cohorts
