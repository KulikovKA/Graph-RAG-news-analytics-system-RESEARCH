"""Оценка выдачи COMP-RET-002 по документам, цитатам и метрикам RAGAS."""

from collections import defaultdict
from math import isfinite

from cgraph.comparison.metrics import retrieval_metrics
from ragas.dataset_schema import SingleTurnSample
from ragas.metrics import (
    IDBasedContextPrecision,
    IDBasedContextRecall,
    NonLLMContextPrecisionWithReference,
    NonLLMContextRecall,
)

KS = (1, 3, 5, 10, 20)
BUDGETS = (512, 1024, 2048, 4096)


def document_scores(ranked, gold, k):
    qrels, required = gold["qrels"], gold["document_ids"]
    scores = {
        key.split("@")[0]: value
        for key, value in retrieval_metrics(ranked, qrels, required, True, ks=(k,)).items()
    }
    precision, recall = scores["precision"], scores["recall"]
    scores["f1"] = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    hits = 0
    precisions = []
    for rank, identifier in enumerate(ranked[:k], 1):
        if qrels.get(identifier, 0) > 0:
            hits += 1
            precisions.append(hits / rank)
    scores["map"] = sum(precisions) / min(k, sum(grade > 0 for grade in qrels.values()))
    return scores


def exact_evidence(windows, evidence):
    by_document = defaultdict(list)
    for window in windows:
        by_document[window["document_id"]].append(window)
    found = [any(window["text_sha256"] == span["text_sha256"]
                 and window["start"] <= span["start"] < span["end"] <= window["end"]
                 for window in by_document[span["document_id"]]) for span in evidence]
    return {
        "evidence_recall": sum(found) / len(found),
        "all_required_evidence": float(all(found)),
        **{f"evidence_step_{step}": float(hit) for step, hit in enumerate(found, 1)},
    }


class RagasScorers:
    def __init__(self):
        self.metrics = (IDBasedContextPrecision(), IDBasedContextRecall(),
                        NonLLMContextPrecisionWithReference(), NonLLMContextRecall())

    async def score(self, windows, gold):
        sample = SingleTurnSample(
            retrieved_context_ids=[window["document_id"] for window in windows],
            retrieved_contexts=[window["text"] for window in windows],
            reference_context_ids=gold["document_ids"],
            reference_contexts=[span["quote"] for span in gold["evidence_provenance"]],
        )
        scores, unavailable = {}, {}
        for metric in self.metrics:
            # В RAGAS 0.4.4 max([]) внутри NonLLMContextRecall вызывает ValueError.
            if not windows and isinstance(metric, NonLLMContextRecall):
                scores[metric.name] = None
                unavailable[metric.name] = "empty_retrieved_contexts: undefined in RAGAS 0.4.4"
                continue
            result = float(await metric.single_turn_ascore(sample))
            if not isfinite(result):
                unavailable[metric.name] = "non-finite score returned by RAGAS"
            scores[metric.name] = result if isfinite(result) else None
        return scores, unavailable


async def evaluate_views(ranked, packed, gold):
    ragas = RagasScorers()
    views = {}
    for label, (windows, k) in {
        **{f"k{k}": (ranked[:k], k) for k in KS},
        **{f"tokens{budget}": (packed[str(budget)]["windows"], max(KS)) for budget in BUDGETS},
    }.items():
        ids = [window["document_id"] for window in windows]
        scores, unavailable = await ragas.score(windows, gold)
        views[label] = dict(metrics={
            **document_scores(ids, gold, k),
            **exact_evidence(windows, gold["evidence_provenance"]),
            **scores,
        }, unavailable=unavailable)
    return views
