"""Локальная обработка новых графов RAGAS v3."""

import json
import re
import time
from pathlib import Path

from tqdm import tqdm

from cgraph.corpus200_ragas_api import RunStopped, digest, file_sha
from cgraph.ner import windows
from cgraph.ner_v2.research import SHORT

ROOT = Path(__file__).resolve().parents[2]
LOCK = ROOT / "contracts/ner_v2/gliner25_research_lock.json"
DEFAULT_NER = ROOT / "artifacts/ner_v2/models/gliner25"
NER_PARAMS = dict(threshold=0.15, window_words=110, overlap_words=25,
                  max_tokens=512, overlap_policy="allow", device="cpu", threads=2)


def ner_identity():
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    return dict(model=lock["repo_id"], revision=lock["revision"], file_lock_sha256=file_sha(LOCK),
                labels=SHORT, settings=NER_PARAMS)


def local_description(node):
    text = node.properties["page_content"]
    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", text) if part.strip()]
    # Сохраняем вводную фразу и предложения с явно сформулированными результатами.
    result = re.compile(r"\b(result\w*|show\w*|increas\w*|decreas\w*|conclud\w*|observ\w*)\b", re.I)
    chosen = {0} if sentences else set()
    chosen.update(index for index, sentence in enumerate(sentences) if result.search(sentence))
    selected = sorted(sorted(chosen)[:3] if len(chosen) >= 3 else chosen | set(range(min(2, len(sentences)))))
    summary = " ".join(sentences[index] for index in selected)
    entities = node.properties["entities"]
    themes = sorted(entities, key=lambda term: (
        term.casefold() not in summary.casefold(),
        -text.casefold().count(term.casefold()), entities.index(term),
    ))[:8]
    return summary, themes


class LocalNER:
    def __init__(self, path, batch_size, stop):
        self.path, self.batch_size, self.stop = path, batch_size, stop
        self.model = None

    def load(self):
        import torch
        from gliner2 import AutoExtractor

        lock = json.loads(LOCK.read_text(encoding="utf-8"))
        for name, metadata in lock["files"].items():
            path = self.path / name
            if not path.is_file() or path.stat().st_size != metadata["bytes"] or file_sha(path) != metadata["sha256"]:
                raise ValueError(f"Локальный GLiNER2.5 не совпадает с закреплёнными файлами: {path}")
        torch.set_num_threads(NER_PARAMS["threads"])
        self.model = AutoExtractor.from_pretrained(str(self.path), map_location="cpu", local_files_only=True,
                                                  attention_backend="standard").to("cpu").float().eval()
        self.schema = self.model.create_schema().entities(SHORT)
        encoders = [module for module in self.model.modules() if type(module).__name__ == "DebertaV2Model"]
        if len(encoders) != 1:
            raise ValueError("Неизвестная структура энкодера GLiNER2.5")
        encoders[0].register_forward_pre_hook(self.check_encoded_budget, with_kwargs=True)

    @staticmethod
    def check_encoded_budget(_module, args, kwargs):
        ids = kwargs.get("input_ids", args[0] if args else None)
        if ids is not None and ids.shape[-1] > NER_PARAMS["max_tokens"]:
            raise ValueError("Превышен бюджет GLiNER2.5")

    def ranges(self, text, start, end):
        window = text[start:end]
        if self.stop.is_set():
            raise RunStopped("Остановка запрошена")
        record = self.model.processor.transform_record(window, self.schema, max_len=None)
        if len(record.input_ids) <= NER_PARAMS["max_tokens"]:
            yield start, end
            return
        words = list(re.finditer(r"\S+", window))
        if len(words) >= 2:
            pivot = len(words) // 2
            overlap = min(NER_PARAMS["overlap_words"] // 2, len(words) // 6)
            left = words[pivot + overlap - 1].end()
            right = words[pivot - overlap].start()
        elif len(window) > 1:
            left = right = len(window) // 2
        else:
            raise ValueError("Не удалось уложить окно GLiNER2.5 в бюджет")
        yield from self.ranges(text, start, start + left)
        yield from self.ranges(text, start + right, end)

    def extract(self, texts):
        if not texts:
            return [], 0
        if self.model is None:
            self.load()
        work = [(index, start, end) for index, text in enumerate(texts)
                for a, b in windows(text, NER_PARAMS["window_words"], NER_PARAMS["overlap_words"])
                for start, end in self.ranges(text, a, b)]
        spans = [{} for _ in texts]
        for begin in range(0, len(work), self.batch_size):
            if self.stop.is_set():
                raise RunStopped("Остановка запрошена")
            batch = work[begin:begin + self.batch_size]
            source = [texts[index][start:end] for index, start, end in batch]
            outputs = self.model.batch_extract_entities(
                source, SHORT, batch_size=self.batch_size, threshold=NER_PARAMS["threshold"], include_spans=True,
                include_confidence=True, overlap_policy=NER_PARAMS["overlap_policy"], max_len=None,
            )
            for (index, offset, _), segment, output in zip(batch, source, outputs, strict=True):
                for mentions in output["entities"].values():
                    for entity in mentions:
                        start, end, value = entity["start"], entity["end"], entity["text"]
                        if not 0 <= start < end <= len(segment) or segment[start:end] != value:
                            raise ValueError("Смещения GLiNER2.5 не совпадают с источником")
                        if value.strip():
                            score = float(entity["confidence"])
                            if not 0 <= score <= 1:
                                raise ValueError("Некорректная уверенность GLiNER2.5")
                            rank = (-score, offset + start, offset + end)
                            spans[index][value] = min(rank, spans[index].get(value, rank))
        return [sorted(mentions, key=mentions.__getitem__) for mentions in spans], len(work)


async def graph_property(nodes, name, input_name, store, process, batch_size, stop, refresh):
    kind = f"graph_{name}"
    missing = []
    for node in nodes:
        stored = store.get(kind, str(node.id))
        if stored is None:
            missing.append(node)
        else:
            node.properties[name] = stored["value"]
    with tqdm(total=len(nodes), initial=len(nodes) - len(missing), unit="node", desc=name) as progress:
        for begin in range(0, len(missing), batch_size):
            if stop.is_set():
                raise RunStopped("Остановка запрошена")
            group = missing[begin:begin + batch_size]
            texts = [node.properties[input_name] for node in group]
            start = time.perf_counter()
            values, windows_count = await process(texts)
            keys = [str(node.id) for node in group]
            with store.transaction() as db:
                for node, key, value in zip(group, keys, values, strict=True):
                    node.properties[name] = value
                    store.write(db, kind, key, {"value": value})
                store.write(db, "local_metric", digest([name, keys]),
                            dict(stage=name, seconds=time.perf_counter() - start, nodes=len(group), windows=windows_count))
            refresh(progress)
            progress.update(len(group))
