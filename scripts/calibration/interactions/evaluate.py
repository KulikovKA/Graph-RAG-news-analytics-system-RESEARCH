"""Дополнительные измерения после вычисления метрик OFAT."""

from time import perf_counter

from calibration.ofat_evaluate import QuestionRun
from calibration.ofat_plan import Trial


def evidence_ids(windows, spans):
    by_document = {}
    for window in windows:
        by_document.setdefault(window["document_id"], []).append(window)
    return {i for i, span in enumerate(spans) if any(
        window["text_sha256"] == span["text_sha256"]
        and window["start"] <= span["start"] < span["end"] <= window["end"]
        for window in by_document.get(span["document_id"], ())
    )}


def text_diagnostics(text, rank, packed, control_rank, control_packed, spans):
    available = evidence_ids(text, spans)
    ranked = evidence_ids(rank, spans) & available
    in_context = evidence_ids(packed, spans) & available
    old_rank = evidence_ids(control_rank, spans) & available
    old_context = evidence_ids(control_packed, spans) & available
    return dict(text_evidence_in_rank=len(ranked), text_evidence_in_context=len(in_context),
                text_evidence_rank_lost=len(old_rank - ranked),
                text_evidence_packed_lost=len(old_context - in_context),
                text_evidence_packed_gained=len(in_context - old_context))


class InteractionQuestion(QuestionRun):
    def __init__(self, runtime, gold, version):
        super().__init__(runtime, gold, version)
        self.computed = {}
        self.text = {}

    async def evaluate(self, trial, published=None):
        if trial.key not in self.computed:
            self.computed[trial.key] = await super().evaluate(trial, published)
        return self.computed[trial.key]

    def text_windows(self, method):
        if method not in self.text:
            if self.state is None:
                self.state = self.runtime.prepare(self.gold["question"], self.gold["question_id"])
            channels = ("dense",) if method == "hybrid_graph" else ("bm25", "dense")
            setting = "hybrid_graph" if method == "hybrid_graph" else "hybrid"
            profile = self.runtime.provenance["selected"][setting]
            self.text[method] = [row for channel in channels for row in self.state._channel(channel, profile)["rows"]]
            self.state.cache_hits.clear()
        return self.text[method]

    def windows(self, trial, row):
        ranking, _, _ = self.get_ranking(trial.profile)
        packing = self.runtime.cache.get("ofat_pack", row["context_key"])
        if packing is None:
            raise ValueError(f"Отсутствует контекст для совпавшего профиля {trial.name}")
        return ranking["ranking"][:trial.profile["top_k"]], packing["windows"]

    async def diagnostics(self, experiment, trial, row):
        profile = trial.profile
        diagnostics = dict(row["diagnostics"], requested_initial_entities=profile["initial_entities"],
                           requested_paths=profile["paths"], requested_bfs_candidates=profile["candidates"])
        hits = set(diagnostics["limits_hit"] or ()) | set(diagnostics["budgets_reached"] or ())
        for name, internal in (("max_candidates", "max_candidates"), ("max_edges", "max_relationships"),
                               ("max_neighbors", "max_neighbors")):
            diagnostics[name + "_reached"] = internal in hits
        row = dict(row, diagnostics=diagnostics)
        if experiment != "EXP-13" or trial.method == "graph":
            return row
        start = perf_counter()
        if profile["paths"] == 5:
            reference = trial
            previous = row
        else:
            reference = Trial(trial.name + "-paths5", profile | {"paths": 5})
            previous = await self.evaluate(reference)
        ranked, packed = self.windows(trial, row)
        if reference is trial:
            old_rank, old_packed = ranked, packed
        else:
            old_rank, old_packed = self.windows(reference, previous)
        spans = self.gold["evidence_provenance"]
        metrics = text_diagnostics(self.text_windows(trial.method), ranked, packed, old_rank, old_packed, spans)
        return dict(row, metrics=dict(row["metrics"], **metrics),
                    timing=dict(row["timing"], interaction_diagnostics_seconds=perf_counter() - start))
