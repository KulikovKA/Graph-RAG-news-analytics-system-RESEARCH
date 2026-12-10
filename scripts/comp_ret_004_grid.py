"""Планирование COMP-RET-004 без загрузки поисковых зависимостей."""

from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import product
from random import Random


SEED = 20261203
ARCHITECTURES = ("bm25", "dense", "hybrid", "graph", "hybrid_graph", "full_hybrid_graph")
GRAPH_METHODS = ARCHITECTURES[3:]
STAGES = ("linking", "bfs", "paths", "fusion", "output")
GRAPH_FIELDS = ("cosine", "initial_entities", "bfs_depth", "neighbors", "edges", "candidates")
DENSE_WEIGHT = 1.0
GLINER_THRESHOLD = 0.15
QUOTAS = {
    9: (3, 3, 3),
    90: (18, 36, 36),
    300: (60, 120, 120),
}
CATEGORIES = ("single_hop_specific", "multi_hop_specific", "multi_hop_abstract")


@dataclass(frozen=True)
class Grid:
    linking: tuple
    bfs: tuple
    paths: tuple
    top: tuple
    budget: tuple
    rrf_k: tuple
    bm25_weights: tuple
    graph_weights: tuple

    @property
    def outputs(self):
        return tuple(product(self.top, self.budget))

    @property
    def cutoffs(self):
        # Сохраняем диагностические срезы COMP-RET-003 и добавляем Top-K этой сетки.
        return tuple(sorted({1, 3, 5, 10, 20, *self.top}))

    def axes(self):
        return dict(zip(GRAPH_FIELDS, self.linking + self.bfs, strict=True)) | {
            "paths": self.paths, "top_k": self.top, "context_budget": self.budget, "rrf_k": self.rrf_k,
            "bm25_weight": self.bm25_weights, "graph_weight": self.graph_weights,
            "dense_weight": DENSE_WEIGHT, "gliner_threshold": GLINER_THRESHOLD,
        }


FULL = Grid(
    linking=((0.70, 0.75, 0.80, 0.85, 0.90), (5, 10, 20, 32, 50, 75)),
    bfs=((3, 5, 7, 9), (25, 50, 100, 200), (1000, 2000, 4000, 8000), (200, 400, 800, 1600)),
    paths=(5, 20, 50, 75, 100),
    top=(10, 20, 30, 50, 100),
    budget=(2048, 4096, 8192, 16384),
    rrf_k=(10, 30, 60, 100),
    bm25_weights=tuple(value / 4 for value in range(2, 11)),
    graph_weights=tuple(value / 10 for value in range(1, 21)),
)
REDUCED = Grid(
    linking=((0.75, 0.80, 0.85), (10, 20, 32, 50)),
    bfs=((3, 5, 7, 9), (50, 100, 150, 200), (1000, 4000, 8000), (200, 800, 1600)),
    paths=(5, 50, 75, 100),
    top=(20, 50, 100),
    budget=(4096, 8192),
    rrf_k=(30, 60, 100),
    bm25_weights=(1.0, 2.0, 2.5),
    graph_weights=(0.25, 0.5, 1.0, 2.0),
)
GRIDS = {"full": FULL, "reduced": REDUCED}
PATH_LIMITS = tuple(sorted({limit for spec in GRIDS.values() for limit in spec.paths}))
MAX_SEEDS = max(max(spec.linking[1]) for spec in GRIDS.values())


@lru_cache(maxsize=12)
def fusions(method, spec=FULL):
    if method == "hybrid":
        return tuple(product(spec.rrf_k, spec.bm25_weights, (None,)))
    if method == "hybrid_graph":
        return tuple(product(spec.rrf_k, (None,), spec.graph_weights))
    if method == "full_hybrid_graph":
        return tuple(product(spec.rrf_k, spec.bm25_weights, spec.graph_weights))
    return (None,)


@dataclass(frozen=True)
class Ranking:
    method: str
    paths: int | None
    fusion: tuple | None


@dataclass(frozen=True)
class Block:
    key: str
    graph: tuple | None
    rankings: tuple[Ranking, ...]
    outputs: tuple = FULL.outputs
    cap: int | None = None
    cutoffs: tuple = FULL.cutoffs

    @property
    def size(self):
        return self.cap if self.cap is not None else len(self.rankings) * len(self.outputs)

    @property
    def ranking_count(self):
        return (self.size + len(self.outputs) - 1) // len(self.outputs)

    def profile(self, trial):
        rank_index, output_index = divmod(trial, len(self.outputs))
        rank = self.rankings[rank_index]
        top, budget = self.outputs[output_index]
        profile = {"method": rank.method, "top_k": top, "budget": budget}
        if self.graph:
            profile.update(dict(zip(GRAPH_FIELDS, self.graph, strict=True)), paths=rank.paths,
                           gliner_threshold=GLINER_THRESHOLD)
        if rank.fusion:
            k, bm25, graph = rank.fusion
            profile.update(rrf_k=k, dense_weight=DENSE_WEIGHT)
            if bm25 is not None:
                profile["bm25_weight"] = bm25
            if graph is not None:
                profile["graph_weight"] = graph
        return profile

    def trial_outputs(self, rank_index):
        remaining = self.size - rank_index * len(self.outputs)
        return self.outputs[:remaining] if remaining < len(self.outputs) else self.outputs


def rankings(methods, paths=(None,), representative=False, *, spec=FULL):
    return tuple(Ranking(method, limit, fusion)
                 for limit in paths for method in methods
                 for fusion in (sample_fusions(method, spec) if representative else fusions(method, spec)))


def sample_fusions(method, spec):
    options = fusions(method, spec)
    if len(options) == 1:
        return options
    return tuple(options[i * (len(options) - 1) // 3] for i in range(4))


def full_blocks(methods, spec=FULL):
    outputs, cutoffs = spec.outputs, spec.cutoffs
    plain = rankings(tuple(method for method in methods if method not in GRAPH_METHODS), spec=spec)
    if plain:
        yield Block("plain", None, plain, outputs, cutoffs=cutoffs)
    graph = rankings(tuple(method for method in methods if method in GRAPH_METHODS), spec.paths, spec=spec)
    if graph:
        for index, parameters in enumerate(product(*spec.linking, *spec.bfs)):
            yield Block(f"graph-{index:04}", parameters, graph, outputs, cutoffs=cutoffs)


def representative_blocks(methods, spec=FULL, *, smoke=False):
    outputs = spec.outputs
    if smoke:
        outputs = (outputs[0], outputs[-1])
    plain = rankings(tuple(method for method in methods if method not in GRAPH_METHODS), representative=True, spec=spec)
    if plain:
        yield Block("plain", None, plain, outputs, cutoffs=spec.cutoffs)
    graph = rankings(tuple(method for method in methods if method in GRAPH_METHODS),
                     (spec.paths[0], spec.paths[-1]) if smoke else spec.paths, representative=True, spec=spec)
    if graph:
        cosine, seeds = spec.linking
        for i in ((0, 3) if smoke else range(4)):
            linking = (cosine[i * (len(cosine) - 1) // 3], seeds[round(i * (len(seeds) - 1) / 3)])
            traversal = tuple(axis[round(i * (len(axis) - 1) / 3)] for axis in spec.bfs)
            yield Block(f"sample-{i}", linking + traversal, graph, outputs, cutoffs=spec.cutoffs)


def control_profile(method):
    profile = {"method": method, "top_k": 20, "budget": 4096}
    if method in GRAPH_METHODS:
        profile.update(zip(GRAPH_FIELDS, (0.8, 20 if method == "graph" else 10, 5, 50, 1000, 200), strict=True))
        profile["paths"] = 5
    if method in {"hybrid", "full_hybrid_graph"}:
        profile["bm25_weight"] = 2.0
    if method in {"hybrid_graph", "full_hybrid_graph"}:
        profile["graph_weight"] = 0.5
    if method in {"hybrid", "hybrid_graph", "full_hybrid_graph"}:
        profile.update(rrf_k=60, dense_weight=DENSE_WEIGHT)
    return profile


def profile_ranking(profile):
    fusion = None if "rrf_k" not in profile else (
        profile["rrf_k"], profile.get("bm25_weight"), profile.get("graph_weight"))
    return Ranking(profile["method"], profile.get("paths"), fusion)


def profile_graph(profile):
    return tuple(profile[field] for field in GRAPH_FIELDS) if profile["method"] in GRAPH_METHODS else None


def staged_blocks(method, phase, anchor, spec=FULL):
    key = f"{method}-{phase}"
    graph, ranking = profile_graph(anchor), profile_ranking(anchor)
    output = ((anchor["top_k"], anchor["budget"]),)
    cutoffs = spec.cutoffs
    if phase == "output":
        yield Block(key, graph, (ranking,), spec.outputs, cutoffs=cutoffs)
    elif phase == "fusion" and ranking.fusion is not None:
        yield Block(key, graph, tuple(replace(ranking, fusion=f) for f in fusions(method, spec)), output, cutoffs=cutoffs)
    elif graph and phase in ("linking", "bfs"):
        axes = spec.linking + tuple((v,) for v in graph[2:]) if phase == "linking" else (
            tuple((v,) for v in graph[:2]) + spec.bfs)
        for i, g in enumerate(product(*axes)):
            yield Block(f"{key}-{i:03}", g, (ranking,), output, cutoffs=cutoffs)
    elif graph and phase == "paths":
        yield Block(key, graph, tuple(replace(ranking, paths=p) for p in spec.paths), output, cutoffs=cutoffs)


def cap_blocks(blocks, maximum):
    for block in blocks:
        if maximum is not None:
            if maximum <= 0:
                return
            if maximum < block.size:
                yield replace(block, cap=maximum)
                return
            maximum -= block.size
        yield block


def schedule_counts(blocks, questions):
    operations, configurations = Counter(), Counter()
    link_settings, graph_settings = set(), set()
    templates = {}
    for block in blocks:
        if block.graph:
            link_settings.add(block.graph[:2])
            graph_settings.add(block.graph)
        key = id(block.rankings), block.outputs, block.cutoffs, block.cap
        if key not in templates:
            templates[key] = block, 0
        template, frequency = templates[key]
        templates[key] = template, frequency + 1
    for block, repeats in templates.values():
        for index, head in enumerate(block.rankings[:block.ranking_count]):
            outputs = block.trial_outputs(index)
            configurations[head.method] += len(outputs) * repeats
            operations["ranking_requests"] += repeats
            operations["rrf"] += repeats if head.fusion else 0
            operations["context_packing"] += len(outputs) * repeats
            top = max(x[0] for x in outputs)
            operations["unbudgeted_metric_evaluations"] += repeats * sum(k <= top for k in block.cutoffs)
    graph_count = len(graph_settings)
    bm25_seen = bool(configurations.keys() & {"bm25", "hybrid", "full_hybrid_graph"})
    dense_seen = bool(configurations.keys() & {"dense", "hybrid", "hybrid_graph", "full_hybrid_graph"})
    operations.update(
        bfs_keys=graph_count, evidence_batches=graph_count, path_reranking=graph_count,
        ner=int(bool(graph_count)), query_embedding_consumers=int(bool(graph_count) or dense_seen or "bm25" in configurations),
        entity_linking_matrices=int(bool(graph_count)),
        entity_linking_thresholds=len({config[0] for config in link_settings}),
        entity_linking_seed_profiles=len(link_settings),
        bm25_base_rankings=int(bm25_seen), dense_base_rankings=int(dense_seen),
        bm25_final_rankings=int("bm25" in configurations), dense_final_rankings=int("dense" in configurations),
        packed_metric_evaluations=operations["context_packing"],
        metric_evaluations=operations["context_packing"] + operations["unbudgeted_metric_evaluations"],
    )
    return {
        "configurations": dict(configurations),
        "logical_configurations": sum(configurations.values()),
        "questions": questions,
        "question_configurations": sum(configurations.values()) * questions,
        "scheduled_operations": {key: value * questions for key, value in operations.items()},
    }


def select_questions(dataset, count):
    rng = Random(SEED)
    rows = sorted(dataset, key=lambda row: row["question_id"])
    result = []
    for category, quota in zip(CATEGORIES, QUOTAS[count], strict=True):
        group = [row for row in rows if row["question_type"] == category]
        three = [row for row in group if len(row["evidence_provenance"]) == 3]
        mandatory = [rng.choice(three)] if count < 300 and three else []
        other = [row for row in group if not mandatory or row not in three]
        result.extend(mandatory + rng.sample(other, quota - len(mandatory)))
    return sorted(result, key=lambda row: row["question_id"])
