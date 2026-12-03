"""Документные метрики и парный cluster-bootstrap по семействам вопросов."""

from collections import defaultdict
from math import log2
import random
from statistics import mean

KS = (1, 3, 5, 10, 20)


def retrieval_metrics(ranked, qrels, required, multi_hop, complete=False, ks=KS):
    if not qrels or not any(grade > 0 for grade in qrels.values()):
        raise ValueError("Нет положительной разметки")
    if len(ranked) != len(set(ranked)) or not set(required) <= {d for d, g in qrels.items() if g > 0}:
        raise ValueError("Дубликаты выдачи или некорректные необходимые источники")
    positives = {doc for doc, grade in qrels.items() if grade > 0}
    ideal = sorted(qrels.values(), reverse=True)
    result = {}
    for k in ks:
        top = ranked[:k]
        hits = [i for i, doc in enumerate(top, 1) if doc in positives]
        gain = sum((2 ** qrels.get(doc, 0) - 1) / log2(i + 1) for i, doc in enumerate(top, 1))
        idcg = sum((2 ** grade - 1) / log2(i + 1) for i, grade in enumerate(ideal[:k], 1))
        judged = len(top) if complete else sum(doc in qrels for doc in top)
        values = {"precision": len(hits) / k, "recall": len(hits) / len(positives),
                  "hit_rate": float(bool(hits)), "mrr": 1 / hits[0] if hits else 0.0,
                  "ndcg": gain / idcg,
                  "unjudged_fraction": (len(top) - judged) / len(top) if top else 0.0,
                  "judged_precision": len(hits) / judged if judged else None,
                  "all_required": float(set(required) <= set(top)) if multi_hop else None}
        result.update({f"{name}@{k}": value for name, value in values.items()})
    return result


def percentile(values, fraction):
    ordered = sorted(values)
    pos = (len(ordered) - 1) * fraction
    lo = int(pos)
    return ordered[lo] + (ordered[min(lo + 1, len(ordered) - 1)] - ordered[lo]) * (pos - lo)


def bootstrap(rows, metric, samples=2000, seed=20261203):
    groups = defaultdict(list)
    for row in rows:
        value = row["metrics"].get(metric)
        if value is not None:
            groups[row["family_id"]].append(value)
    if not groups:
        return {"mean": None, "low": None, "high": None, "n": 0, "clusters": 0}
    groups = [groups[key] for key in sorted(groups)]
    rng = random.Random(seed)
    estimates = []
    for _ in range(samples):
        resampled = [value for _ in groups for value in rng.choice(groups)]
        estimates.append(mean(resampled))
    return {"mean": mean(value for group in groups for value in group),
            "low": percentile(estimates, 0.025), "high": percentile(estimates, 0.975),
            "n": sum(map(len, groups)), "clusters": len(groups)}


def paired(left, right, metric, samples=2000, seed=20261203, *, cross_corpus=False):
    a, b = {r["question_id"]: r for r in left}, {r["question_id"]: r for r in right}
    if len(a) != len(left) or len(b) != len(right) or not a or a.keys() != b.keys():
        raise ValueError("Парное сравнение требует одинаковые уникальные question IDs")
    differences = []
    for key in sorted(a):
        one, two = a[key], b[key]
        for field in ("question_sha256", "qrels_sha256", "family_id", "split", "context_budget", "split_sha256"):
            if one[field] != two[field]:
                raise ValueError(f"Несопоставимая пара: {field}")
        if not cross_corpus and one["corpus_sha256"] != two["corpus_sha256"]:
            raise ValueError("Разные корпуса: paired test запрещён")
        x, y = one["metrics"].get(metric), two["metrics"].get(metric)
        if (x is None) != (y is None):
            raise ValueError("Несопоставимые пропуски метрик")
        differences.append({"family_id": one["family_id"], "metrics": {metric: x-y if x is not None else None}})
    return bootstrap(differences, metric, samples, seed)
