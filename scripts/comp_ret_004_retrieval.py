"""Изолированный runtime для факторизованного COMP-RET-004."""

from collections import defaultdict, deque
from dataclasses import dataclass
from functools import lru_cache
import csv
import json
import sqlite3
import subprocess
from threading import RLock
from time import perf_counter
from types import FunctionType, SimpleNamespace
import zlib

import numpy as np

from comp_ret_004_grid import DENSE_WEIGHT, GLINER_THRESHOLD, MAX_SEEDS, PATH_LIMITS


@dataclass(frozen=True)
class ResearchLimits:
    max_hops: int
    max_neighbors: int
    max_relationships: int
    max_candidates: int
    max_seeds: int
    timeout_seconds: float = 10.0

    def __post_init__(self):
        for name in ("max_hops", "max_neighbors", "max_relationships", "max_candidates", "max_seeds"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"Invalid traversal limit {name}")
        if self.max_hops > 9:
            raise ValueError("Research traversal exceeds nine hops")


@lru_cache(maxsize=1)
def research_extractor():
    from cgraph import evidence_extraction as module

    navigation_scope = dict(module.__dict__, MAX_PHYSICAL_HOPS=9)
    navigation = FunctionType(module._navigation_reasons.__code__, navigation_scope,
                              module._navigation_reasons.__name__, module._navigation_reasons.__defaults__)
    extraction_scope = dict(module.__dict__, _navigation_reasons=navigation)
    result = FunctionType(module.extract_evidence.__code__, extraction_scope, module.extract_evidence.__name__,
                          module.extract_evidence.__defaults__, module.extract_evidence.__closure__)
    result.__kwdefaults__ = module.extract_evidence.__kwdefaults__
    return result


class Timings:
    def __init__(self):
        self.values = defaultdict(lambda: deque(maxlen=256))
        self.counts = defaultdict(int)
        self.totals = defaultdict(float)
        self.lock = RLock()

    def add(self, phase, seconds):
        with self.lock:
            self.values[phase].append(float(seconds))
            self.counts[phase] += 1
            self.totals[phase] += seconds

    def snapshot(self):
        with self.lock:
            return {key: {"count": self.counts[key], "total_seconds": self.totals[key],
                          "samples_seconds": list(values)}
                    for key, values in self.values.items()}

    def reset(self):
        with self.lock:
            self.values.clear()
            self.counts.clear()
            self.totals.clear()


class DiskCache:
    def __init__(self, path, timings):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=60, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("CREATE TABLE IF NOT EXISTS cache (kind TEXT, key TEXT, payload BLOB, "
                        "PRIMARY KEY (kind, key)) WITHOUT ROWID")
        self.db.commit()
        self.lock, self.timings = RLock(), timings

    def get(self, kind, key):
        with self.lock:
            row = self.db.execute("SELECT payload FROM cache WHERE kind=? AND key=?", (kind, key)).fetchone()
        return json.loads(zlib.decompress(row[0])) if row else None

    def get_many(self, kind, keys):
        output = {}
        for offset in range(0, len(keys), 500):
            batch = keys[offset:offset + 500]
            placeholders = ",".join("?" for _ in batch)
            with self.lock:
                rows = self.db.execute(f"SELECT key, payload FROM cache WHERE kind=? AND key IN ({placeholders})",
                                       (kind, *batch)).fetchall()
            output.update((key, json.loads(zlib.decompress(blob))) for key, blob in rows)
        return output

    def put_many(self, kind, rows):
        started = perf_counter()
        values = [(kind, key, zlib.compress(json.dumps(value, ensure_ascii=False, separators=(",", ":"),
                                                     allow_nan=False).encode("utf-8"))) for key, value in rows]
        if values:
            with self.lock:
                with self.db:
                    self.db.executemany("INSERT OR IGNORE INTO cache VALUES (?, ?, ?)", values)
        self.timings.add("writing_cache", perf_counter() - started)

    def put(self, kind, key, value):
        self.put_many(kind, [(key, value)])


def fuse_batch(streams, fusions, top_limit=100):
    """Векторы повторяют порядок сложения MAIN и сортировку ID при равных оценках."""
    ids = sorted({row["document_id"] for stream in streams for row in stream})
    index = {doc: i for i, doc in enumerate(ids)}
    first = {}
    ranks = []
    for stream in streams:
        unique = {}
        for row in stream:
            first.setdefault(row["document_id"], row)
            if row["document_id"] not in unique:
                unique[row["document_id"]] = len(unique) + 1
        ranks.append(unique)
    output = []
    for offset in range(0, len(fusions), 32):
        batch = fusions[offset:offset + 32]
        scores = np.zeros((len(batch), len(ids)), dtype=np.float64)
        ks = np.asarray([item[0] for item in batch], dtype=np.float64)[:, None]
        for stream_index, ranking in enumerate(ranks):
            positions = np.fromiter((index[item] for item in ranking), dtype=np.int64)
            rank_values = np.fromiter(ranking.values(), dtype=np.float64)[None, :]
            weights = np.asarray([item[1][stream_index] for item in batch], dtype=np.float64)[:, None]
            scores[:, positions] += weights / (ks + rank_values)
        for row in scores:
            order = np.argsort(-row, kind="stable")[:top_limit]
            output.append([dict(first[ids[i]], score=float(row[i])) for i in order])
    return output


def unique_documents(rows, top_limit):
    output, seen = [], set()
    for row in rows:
        doc = row["document_id"]
        if doc not in seen:
            seen.add(doc)
            output.append(row)
            if len(output) >= top_limit:
                break
    return output


def compact_graph_ranking(paths):
    from comp_ret_003_graph import _windows
    result, seen = [], set()
    for index, path in enumerate(paths):
        for row in _windows([path], 10**9):
            if row["id"] not in seen:
                seen.add(row["id"])
                row["score"] = 1 / (len(result) + 1)
                result.append((index, row))
    return result


class GraphResult:
    def __init__(self, windows, selected, raw_diagnostics, cap, timing):
        self.windows, self.selected = windows, selected
        self.diagnostics, self.cap, self.timing = raw_diagnostics, cap, timing

    def candidates(self, limit):
        return [row for index, row in self.windows if index < limit][:self.cap]


class Runtime:
    def __init__(self, args):
        import run_comp_ret_002 as base
        from cgraph.comparison.adapters import GraphReplay
        from cgraph.query_analysis import E3Extractor, QueryAnalyzer
        from run_comp_ret_003 import PublishedSource
        from comp_ret_003_trials import PreviousEmbeddingCache

        preflight_args = SimpleNamespace(**vars(args))
        preflight_args.questions = args.questions_file
        preflight_args.smoke = False
        preflight_args.calibration_dir = args.calibration_dir
        if preflight_args.calibration_dir is None:
            preflight_args.calibration_dir = args.comparison_root / "artifacts/comparison/COMP-RET-001-Corpus200-live-audit"
        (self.provenance, self.dataset, self.documents, corpus, graph_seal, self.tokenizer,
         self.baseline, self.primitives, self.mlflow) = base.preflight(preflight_args)
        ids = [row["question_id"] for row in self.dataset]
        self.source = PublishedSource(args.source_run, ids, self.provenance)
        from cgraph.comparison.storage import checked, digest, file_sha
        self.source_003 = args.source_003
        published_dir = "reports/retrieval/comp-ret-003-corpus200-hop-extension-v1"
        published_commit = "815b9966a9bb721b94a9f83f2a030fda347d715b"
        def published(name):
            return json.loads(subprocess.check_output(
                ["git", "-C", str(base.ROOT), "show", f"{published_commit}:{published_dir}/{name}"]))

        previous = checked(self.source_003 / "manifest.json")
        marker = checked(self.source_003 / "complete.json")
        if (previous != published("manifest.json")["payload"] or marker != published("complete.json")["payload"]
                or marker["manifest_sha256"] != digest(previous) or set(previous["questions"]) != set(ids)
                or previous["source_manifest_sha256"] != self.source.manifest_sha
                or previous["source_checkpoints_sha256"] != self.source.identity):
            raise ValueError("COMP-RET-003 checkpoints do not match the published run")
        self.source_003_identity = digest(previous)
        frozen_modules = ("run_comp_ret_003.py", "comp_ret_003_graph.py", "comp_ret_003_trials.py",
                          "comp_ret_003_stats.py")
        runtime_sources = {name: file_sha(base.ROOT / "scripts" / name) for name in frozen_modules}
        published_csv = base.ROOT / published_dir / "per_question.csv"
        published_sha = published("publication.json")["files_sha256"]["per_question.csv"]
        if file_sha(published_csv) != published_sha:
            raise ValueError("Таблица COMP-RET-003 отличается от опубликованной")
        with published_csv.open(encoding="utf-8-sig", newline="") as stream:
            self.published_control = {row["question_id"]: row for row in csv.DictReader(stream)
                                      if (row["experiment"], row["method"], row["view"]) ==
                                      ("EXP-05", "full_hybrid_graph", "tokens4096")}
        if set(self.published_control) != set(ids):
            raise ValueError("Неполная контрольная таблица COMP-RET-003")
        self.provenance.update(source_manifest_sha256=self.source.manifest_sha,
                               source_checkpoints_sha256=self.source.identity,
                               physical_hops_research_limit=9, source_003_manifest_sha256=self.source_003_identity,
                               source_003_metrics_sha256=published_sha, supporting_sources_sha256=runtime_sources)
        self.baseline.encoder.cache = PreviousEmbeddingCache(args.source_run / "cache", self.baseline.encoder)
        self.graph = self.analyzer = None
        if any("graph" in method for method in args.architectures):
            import torch

            class ThreadConfiguredExtractor(E3Extractor):
                def load(self):
                    if self._model is None:
                        try:
                            super().load()
                        finally:
                            # Штатный загрузчик выставляет четыре потока при первом вызове.
                            torch.set_num_threads(args.torch_threads)

            self.graph = GraphReplay(graph_seal, corpus)
            self.graph.configure_linker(self.baseline.encoder, self.tokenizer)
            self.analyzer = QueryAnalyzer(ThreadConfiguredExtractor(args.gliner), threshold=GLINER_THRESHOLD)
        self.timings = Timings()
        self.cache = DiskCache(args.output / "cache" / "comp_ret_004.sqlite", self.timings)
        self.lock = RLock()

    def control(self, qid):
        from cgraph.comparison.storage import checked, digest
        result = self.source.question(qid)
        row = checked(self.source_003 / "checkpoints" / f"{digest(qid)}.json")
        if row["question_id"] != qid or row["manifest_sha256"] != self.source_003_identity:
            raise ValueError("COMP-RET-003 checkpoint identity mismatch")
        observations = [item for item in row["observations"]
                        if item["experiment"] == "EXP-05" and item["method"] == "full_hybrid_graph"]
        if len(observations) != 1:
            raise ValueError("COMP-RET-003 full hybrid control missing")
        reference = self.published_control[qid]
        control = observations[0]["views"]["tokens4096"]
        if (reference["ranking_sha256"] != observations[0]["ranking_sha256"]
                or int(reference["tokens"]) != control["tokens"]
                or json.loads(reference["unavailable"]) != control["unavailable"]
                or any((float(reference[key]) if reference[key] else None) != value
                       for key, value in control["metrics"].items())):
            raise ValueError(f"{qid}: контроль Full Hybrid отличается от опубликованной строки")
        result["full_hybrid_graph"] = {"views": observations[0]["views"], "ranking": None,
                                       "timing": observations[0]["timing"]}
        return result

    def prepare(self, text, qid):
        return QueryState(self, text, qid)

    def close(self):
        self.cache.db.close()


def open_runtime(args):
    return Runtime(args)


class QueryState:
    def __init__(self, runtime, text, qid):
        from cgraph.comparison.contracts import Query
        from cgraph.comparison.storage import digest
        self.runtime, self.query, self.qid = runtime, Query(text), qid
        self.key = digest([qid, text, runtime.provenance["frozen_sha256"]])
        self.similarities = None
        self.analysis = None
        self.channels = {}
        self.links = {}
        self.mention_ranks = {}
        self.final_channels = {}
        self.preparation_seconds = {"ner": 0.0, "embeddings": 0.0}

    def _channel(self, channel, profile):
        from cgraph.comparison.storage import digest
        key = digest([self.key, channel, profile["candidates"], profile.get("cosine") if channel == "dense" else None])
        if key not in self.channels:
            cache = self.runtime.cache.get("channel", key)
            if cache is None:
                started = perf_counter()
                baseline = self.runtime.baseline
                if channel == "dense":
                    vector = baseline.encoder.encode([self.query.text])[0]
                    self.runtime.timings.add("embeddings", perf_counter() - started)
                    dense_start = perf_counter()
                    scores = baseline.vectors @ vector
                    ordered = sorted(zip(baseline.chunks, map(float, scores), strict=True),
                                     key=lambda pair: (-pair[1], pair[0]["id"]))
                    rows = [dict(chunk, score=score) for chunk, score in ordered
                            if score >= profile["cosine"]][:profile["candidates"]]
                    counts = dict(candidates_examined=len(baseline.chunks), nodes_read=0, edges_read=0)
                    self.runtime.timings.add("dense", perf_counter() - dense_start)
                else:
                    rows, counts = baseline.retrieve(channel, self.query, profile)
                    self.runtime.timings.add("bm25", perf_counter() - started)
                cache = {"rows": rows, "counts": counts, "seconds": perf_counter() - started}
                self.runtime.cache.put("channel", key, cache)
            self.channels[key] = cache
        return self.channels[key]

    def _seeds(self, cosine, count):
        from cgraph.comparison.storage import digest
        from cgraph.entity_linking_v2 import LinkingPolicy, Similarities, rank_mentions, merge_mentions
        key = (cosine, count)
        if key in self.links:
            return self.links[key]
        runtime = self.runtime
        if self.similarities is None:
            cached = runtime.cache.get("analysis", self.key)
            if cached is None:
                with runtime.lock:
                    cached = runtime.cache.get("analysis", self.key)
                    if cached is None:
                        start = perf_counter()
                        with runtime.baseline.encoder._lock:
                            analysis = runtime.analyzer.analyze(self.query.text)
                        ner_seconds = perf_counter() - start
                        runtime.timings.add("ner", ner_seconds)
                        start = perf_counter()
                        detail = {}
                        similarities = runtime.graph.linker.similarities(analysis, timings=detail)
                        embedding_seconds = detail.get("e5_encoding", 0.0)
                        matrix_seconds = max(0.0, perf_counter() - start - embedding_seconds)
                        runtime.timings.add("embeddings", embedding_seconds)
                        runtime.timings.add("linking_matrix", matrix_seconds)
                        cached = {"preparation_seconds": {"ner": ner_seconds, "embeddings": embedding_seconds,
                                                          "linking_matrix": matrix_seconds},
                                  "analysis": analysis, "name": similarities.name.tolist(),
                                  "context": similarities.context.tolist(),
                                  "shape": list(similarities.name.shape)}
                        runtime.cache.put("analysis", self.key, cached)
            self.analysis = cached["analysis"]
            self.preparation_seconds = cached["preparation_seconds"]
            shape = cached["shape"]
            self.similarities = Similarities(np.asarray(cached["name"], dtype=np.float64).reshape(shape),
                                             np.asarray(cached["context"], dtype=np.float64).reshape(shape))
        if cosine not in self.mention_ranks:
            # Внутри упоминания top_k отсекает один и тот же стабильный порядок.
            rank_start = perf_counter()
            ranks = rank_mentions(self.similarities, LinkingPolicy(cosine, 0.5, MAX_SEEDS, None))
            rank_seconds = perf_counter() - rank_start
            runtime.timings.add("linking_order", rank_seconds)
            self.mention_ranks[cosine] = ranks, rank_seconds
        ranks, rank_seconds = self.mention_ranks[cosine]
        start = perf_counter()
        merged = merge_mentions([rank[:count] for rank in ranks])[:count]
        seeds = [runtime.graph.linker._seed(self.analysis, mention, row, score)
                 for row, mention, score in merged]
        elapsed = perf_counter() - start
        runtime.timings.add("linking", elapsed)
        self.links[key] = (seeds, elapsed, rank_seconds)
        return self.links[key]

    def graph(self, profile):
        from cgraph.comparison.storage import digest
        from comp_ret_003_graph import _extended_ranker
        seeds, linking_seconds, mention_seconds = self._seeds(profile["cosine"], profile["initial_entities"])
        limits = ResearchLimits(profile["bfs_depth"], profile["neighbors"], profile["edges"],
                                profile["candidates"], profile["initial_entities"])
        # max_seeds влияет на служебный счётчик насыщения, которого нет в оценке.
        budgets = (limits.max_hops, limits.max_neighbors, limits.max_relationships, limits.max_candidates)
        identity = digest([self.key, seeds, budgets])
        runtime = self.runtime
        cached = runtime.cache.get("graph", identity)
        if cached is None:
            start = perf_counter()
            raw = runtime.graph.retriever._retrieve(runtime.graph.transaction, seeds, limits,
                                                     seed_fair=False, mode="A", measure=True)
            bfs_seconds = perf_counter() - start
            runtime.timings.add("bfs_" + "_".join(map(str, budgets)), bfs_seconds)
            evidence_start = perf_counter()
            evidence = []
            missing = []
            pathkeys = [digest([raw["namespace"], raw["graph_fingerprint"], path]) for path in raw["paths"]]
            cached_evidence = runtime.cache.get_many("evidence", pathkeys)
            for path, pathkey in zip(raw["paths"], pathkeys, strict=True):
                bundle = cached_evidence.get(pathkey)
                if bundle is not None:
                    bundle["documents"] = [runtime.graph.documents[doc_id] for doc_id in bundle["documents"]]
                evidence.append(bundle)
                if bundle is None:
                    missing.append((len(evidence) - 1, pathkey, path))
            evidence_seconds = perf_counter() - evidence_start
            if missing:
                evidence_start = perf_counter()
                extracted = research_extractor()([item[2] for item in missing], runtime.graph.documents,
                    namespace=runtime.graph.seal["namespace"], graph_fingerprint=raw["graph_fingerprint"])
                for (idx, _, _), bundle in zip(missing, extracted, strict=True):
                    evidence[idx] = bundle
                compact = []
                for item, bundle in zip(missing, extracted, strict=True):
                    compact.append((item[1], dict(bundle, documents=[doc["document_id"] for doc in bundle["documents"]])))
                evidence_seconds += perf_counter() - evidence_start
                runtime.cache.put_many("evidence", compact)
            runtime.timings.add("evidence", evidence_seconds)
            start = perf_counter()
            ranking = _extended_ranker()(self.query.text, raw, evidence, seeds, policy="C", top_k=max(PATH_LIMITS))
            rerank_seconds = perf_counter() - start
            runtime.timings.add("rerank", rerank_seconds)
            windows = compact_graph_ranking(ranking["paths"])
            runtime.cache.put_many("window", [(row["id"], {k: v for k, v in row.items() if k != "score"})
                                               for _, row in windows])
            cached = {"windows": [(index, row["id"]) for index, row in windows],
                      "selected": prefix_sizes(ranking["paths"]), "diagnostics": raw["diagnostics"],
                      "path_count": len(raw["paths"]), "timing": {"bfs": bfs_seconds,
                      "evidence": evidence_seconds, "rerank": rerank_seconds}}
            runtime.cache.put("graph", identity, cached)
        diagnostics = dict(cached["diagnostics"], candidates_examined=cached["path_count"])
        windows = []
        cached_windows = runtime.cache.get_many("window", [window_id for _, window_id in cached["windows"]])
        for ordinal, (path_index, window_id) in enumerate(cached["windows"], 1):
            row = cached_windows.get(window_id)
            if row is None:
                raise ValueError("Missing cached graph window")
            windows.append((path_index, dict(row, score=1 / ordinal)))
        return GraphResult(windows, cached["selected"], diagnostics, profile["candidates"],
                           dict(cached["timing"], linking=linking_seconds + mention_seconds,
                                **self.preparation_seconds))

    def rankings(self, method, graph, path_limit, fusions, top_limit=100):
        from cgraph.comparison.adapters import retrieve
        profiles = self.runtime.provenance["selected"]
        diagnostics = {"candidates_examined": 0, "nodes_read": 0, "edges_read": 0}
        graph_rows = graph.candidates(path_limit) if graph else None
        channels = {"bm25": ("bm25",), "dense": ("dense",), "hybrid": ("bm25", "dense"),
                    "graph": ("graph",), "hybrid_graph": ("graph", "dense"),
                    "full_hybrid_graph": ("bm25", "dense", "graph")}[method]
        profile = profiles[method if method != "full_hybrid_graph" else "hybrid"]
        streams, channel_seconds = [], 0.0
        for channel in channels:
            if channel == "graph":
                streams.append(graph_rows)
                diagnostics["candidates_examined"] += graph.diagnostics["candidates_examined"]
                diagnostics["nodes_read"] += graph.diagnostics["nodes_examined"]
                diagnostics["edges_read"] += graph.diagnostics["relationships_examined"]
            else:
                channel_profile = profile
                cached = self._channel(channel, channel_profile)
                streams.append(cached["rows"])
                channel_seconds += cached["seconds"]
                for key in diagnostics:
                    diagnostics[key] += cached["counts"][key]
        final_seconds = fusion_seconds = 0.0
        if len(streams) == 1:
            if method in ("bm25", "dense"):
                # Штатный адаптер сохраняет relevance gate BM25 и BM25-reranker Dense.
                class CachedBaseline:
                    encoder = self.runtime.baseline.encoder
                    def retrieve(inner, channel, query, config):
                        return streams[0], diagnostics
                if method not in self.final_channels:
                    from cgraph.comparison.storage import digest

                    key = digest([self.key, method])
                    record = self.runtime.cache.get("final_channel", key)
                    if record is None:
                        started = perf_counter()
                        rows, _ = retrieve(method, self.query, profile, CachedBaseline(), self.runtime.primitives)
                        record = {"rows": rows, "seconds": perf_counter() - started}
                        self.runtime.timings.add(f"{method}_final", record["seconds"])
                        self.runtime.cache.put("final_channel", key, record)
                    self.final_channels[method] = record
                rows, final_seconds = (self.final_channels[method][key] for key in ("rows", "seconds"))
            else:
                rows = streams[0]
            candidate_documents = len({row["document_id"] for row in rows})
            results = [unique_documents(rows, top_limit) for _ in fusions]
        else:
            weights = []
            for k, bm25_weight, graph_weight in fusions:
                weights.append((k, tuple({"bm25": bm25_weight, "dense": DENSE_WEIGHT, "graph": graph_weight}[c]
                                         for c in channels)))
            started = perf_counter()
            results = fuse_batch(streams, weights, top_limit)
            elapsed = perf_counter() - started
            fusion_seconds = elapsed / len(fusions)
            self.runtime.timings.add("rrf", elapsed)
            candidate_documents = min(profile["candidates"], len({row["document_id"] for stream in streams
                                                                  for row in stream}))
        retrieval = channel_seconds + (final_seconds if method == "bm25" else 0)
        if graph:
            retrieval += sum(graph.timing[key] for key in (
                "bfs", "evidence", "linking", "linking_matrix", "ner", "embeddings"))
        selected = graph.selected[str(path_limit)] if graph else (0, 0, 0)
        timing = {**diagnostics, "retrieval_seconds": retrieval,
                  "rrf_seconds": fusion_seconds,
                  "reranking_seconds": graph.timing["rerank"] if graph else final_seconds if method == "dense" else 0,
                  "returned_paths": selected[0], "selected_vertices": selected[1],
                  "selected_edges": selected[2], "candidate_documents": candidate_documents}
        return [(rows, timing) for rows in results]


def prefix_sizes(paths):
    vertices, edges = set(), set()
    sizes = {}
    seen = 0
    for limit in PATH_LIMITS:
        for row in paths[seen:limit]:
            path = row["path"]
            vertices.update(path["node_keys"])
            edges.update(edge["key"] for edge in path["edges"])
        seen = min(limit, len(paths))
        sizes[str(limit)] = (seen, len(vertices), len(edges))
    return sizes
