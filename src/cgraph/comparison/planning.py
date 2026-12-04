"""Фиксация размеров наборов, стратифицированной подвыборки и короткого sweep."""

from collections import Counter, defaultdict
import math
import random

from .contracts import audit_split, split_questions
from .storage import digest

METHODS = ("bm25", "dense", "hybrid", "graph", "hybrid_graph")
COMMON = {"candidates", "top_k", "reranker", "relevance_threshold"}
GRAPH = {"cosine", "initial_entities", "bfs_depth", "neighbors", "edges"}
FUSION = {"rrf_k", "fusion_weight"}


def validate_config(config):
    if config["schema"] != "comp-ret-1" or tuple(config["methods"]) != METHODS:
        raise ValueError("Нужны пять закреплённых методов")
    if config["ks"] != [1, 3, 5, 10, 20] or not 60 <= config["e2e_questions"] <= 100:
        raise ValueError("Недопустимые K/E2E size")
    if config["selection_metric"] not in ("ndcg@10", "recall@20", "mrr@10"):
        raise ValueError("Неизвестный calibration criterion")
    for key in ("context_tokens", "chunk_tokens", "bootstrap_samples", "max_trials", "max_seconds", "max_rss_mb"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"Нужен положительный {key}")
    for profile in [config["base"], *[dict(config["base"], **{key: value})
                     for key, values in config["sweep"].items() for value in values]]:
        for key in ("initial_entities", "bfs_depth", "neighbors", "edges", "candidates", "top_k", "rrf_k"):
            if type(profile[key]) is not int or profile[key] < 1:
                raise ValueError(f"Некорректный {key}")
        if profile["bfs_depth"] > 5 or profile["top_k"] not in config["ks"]:
            raise ValueError("Лимит физической глубины/Top-K")
        if not -1 <= profile["cosine"] <= 1 or not math.isclose(profile["cosine"] * 20, round(profile["cosine"] * 20)):
            raise ValueError("Cosine sweep требует шаг 0.05")
        if (profile["relevance_threshold"] is not None and not -1 <= profile["relevance_threshold"] <= 1
                or not math.isfinite(profile["fusion_weight"]) or profile["fusion_weight"] <= 0
                or type(profile["reranker"]) is not bool):
            raise ValueError("Некорректный threshold/fusion/reranker")
    if set(config["sweep"]) - set(config["base"]):
        raise ValueError("Неизвестный параметр sweep")
    return config


def profiles(config, method):
    allowed = COMMON | (GRAPH if "graph" in method else set())
    if method in ("dense", "hybrid"):
        allowed |= {"cosine"}
    if method in ("hybrid", "hybrid_graph"):
        allowed |= FUSION
    result = {digest(config["base"]): dict(config["base"])}
    for key, values in config["sweep"].items():
        if key not in allowed:
            continue
        for value in values:
            row = dict(config["base"], **{key: value})
            result[digest(row)] = row
    if len(result) > config["max_trials"]:
        raise ValueError("Sweep превысил max_trials")
    return list(result.values())


def stratum(row):
    return row["question_type"], row["variant"], row["answer_scope"]


def stratified(items, size, seed):
    if not 0 < size <= len(items):
        raise ValueError("Подвыборка превышает доступный test")
    rng = random.Random(seed)
    pools = defaultdict(list)
    for row in sorted(items, key=lambda row: row["question_id"]):
        pools[stratum(row)].append(row)
    for pool in pools.values():
        rng.shuffle(pool)
    counts = Counter()
    chosen = []
    for _ in range(size):
        key = max((key for key, pool in pools.items() if pool), key=lambda key:
                  (len([r for r in items if stratum(r) == key]) * size / len(items) - counts[key], key))
        chosen.append(pools[key].pop())
        counts[key] += 1
    return sorted(chosen, key=lambda row: row["question_id"])


def allocate(items, size, seed):
    families = defaultdict(list)
    for row in sorted(items, key=lambda row: row["question_id"]):
        families[row.get("original_question_id") or row["question_id"]].append(row)
    if size > len(items) or size < 2:
        raise ValueError("Недостаточно готовых вопросов для указанного размера")
    pools = list(families.values())
    random.Random(seed).shuffle(pools)
    # Subset-sum сохраняет целые original-family, включая все их перефразирования.
    paths = {0: []}
    for i, family in enumerate(pools):
        for count in sorted(list(paths), reverse=True):
            target = count + len(family)
            if target <= size and target not in paths:
                paths[target] = paths[count] + [i]
    if size not in paths:
        raise ValueError("Размер нельзя набрать без разрыва original-family")
    return sorted([row for i in paths[size] for row in pools[i]], key=lambda row: row["question_id"])


def plan(items, corpus_name, config):
    selected = allocate(items, config["dataset_sizes"][corpus_name], config["seed"])
    split = split_questions(selected, config["seed"], config["test_fraction"],
                            exact=corpus_name == "Corpus200" and len(selected) == 300)
    test = [row for row in selected if split["assignments"][row["question_id"]] == "test"]
    e2e = stratified(test, config["e2e_questions"], config["seed"] + 1)
    return dict(schema="comp-plan-1", questions=selected, split=split,
                e2e_ids=[row["question_id"] for row in e2e], e2e_size=config["e2e_questions"],
                config_sha256=digest(config), audit=audit_split(selected, split),
                strata={str(key): value for key, value in Counter(stratum(row) for row in e2e).items()})
