"""Выравнивание ReLEx на точных границах NER для Corpus500."""

from bisect import bisect_right
from pathlib import Path

import build_relex_graphs as relex
from corpus_graph_inference import cpu, entities_for
from relex_experiment import mapped_relations


class SpanBoundaries:
    def __init__(self, model, members, start):
        self._wrapped = model
        self.starts = {entity["start"] - start for entity in members}
        self.ends = {entity["end"] - start for entity in members}
        self.boundaries = sorted(self.starts | self.ends)

    def __getattr__(self, name):
        return getattr(self._wrapped, name)

    def prepare_inputs(self, texts):
        tokens, starts, ends = self._wrapped.prepare_inputs(texts)
        if self.starts.issubset(starts[0]) and self.ends.issubset(ends[0]):
            return tokens, starts, ends
        text, = texts
        spans = []
        for start, end in zip(starts[0], ends[0], strict=True):
            left = bisect_right(self.boundaries, start)
            right = bisect_right(self.boundaries, end - 1)
            cuts = [start, *self.boundaries[left:right], end]
            spans.extend(zip(cuts, cuts[1:]))
        return ([[text[start:end] for start, end in spans]],
                [[start for start, _ in spans]], [[end for _, end in spans]])


def re_worker_corpus500(config, paths):
    recipe = config["re"]
    cpu(config["threads"], config["seed"])
    from gliner import GLiNER

    plan_paths = {name: Path(paths[name]) for name in ("re", "re_common")}
    model = GLiNER.from_pretrained(paths["re"], local_files_only=True).to("cpu").eval()

    def infer(doc, ner):
        entities = entities_for(doc, ner["mentions"])
        windows, labels, budget = relex.plan_windows(
            [doc], entities, plan_paths, recipe["ontology"], recipe["token_limit"], recipe["overlap"])
        raw = []
        for window in windows:
            ids = set(window["entity_ids"])
            supplied = [entity for entity in entities if entity["entity_id"] in ids]
            aligned = SpanBoundaries(model, supplied, window["start"])
            predictions, audit = relex.predict_window(aligned, window, supplied, labels, recipe["threshold"], budget)
            raw.append(dict(window=window, predictions=predictions, audit=audit))
        return dict(entities=entities, raw_windows=raw, relations=mapped_relations(raw, entities),
                    raw_relation_count=sum(len(item["predictions"]) for item in raw))

    return infer
