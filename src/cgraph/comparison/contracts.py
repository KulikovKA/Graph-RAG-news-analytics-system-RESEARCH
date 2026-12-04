"""Закреплённые документы, безопасный DTO вопроса и разделение по источникам."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import random
from types import SimpleNamespace

from .storage import checked, digest, file_sha, read, save

ROOT = Path(__file__).resolve().parents[3]
REGISTRY = ROOT / "config/comparison/corpora.json"


@dataclass(frozen=True)
class Query:
    text: str


def rows(path):
    path = Path(path)
    if path.suffix == ".jsonl":
        return [__import__("json").loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()
                if line.strip()]
    value = read(path)
    if not isinstance(value, list):
        raise ValueError("Нужен экспорт списка вопросов JSON либо JSONL")
    return value


def validate_documents(documents):
    seen = set()
    for doc in documents:
        identifier, text = doc.get("document_id"), doc.get("text")
        if (not isinstance(identifier, str) or not identifier or identifier in seen
                or not isinstance(text, str) or not text.strip()
                or sha256(text.encode("utf-8")).hexdigest() != doc.get("text_sha256")):
            raise ValueError("Повреждён документ/ID/SHA")
        seen.add(identifier)
    if not seen:
        raise ValueError("Пустой корпус")
    return {doc["document_id"]: doc for doc in documents}


def questions(path, documents):
    result = rows(path)
    by_id, originals = {}, {}
    for row in result:
        key, text = row.get("question_id"), row.get("question")
        if not isinstance(key, str) or not key or key in by_id or not isinstance(text, str) or not text.strip():
            raise ValueError("Недопустимый/повторный вопрос")
        if row.get("question_type") not in ("single_hop_specific", "multi_hop_specific", "multi_hop_abstract"):
            raise ValueError("Неизвестный тип вопроса")
        if not isinstance(row.get("reference_answer"), str) or not row["reference_answer"].strip():
            raise ValueError("Отсутствует reference_answer в экспорте вопросов")
        ids = row.get("document_ids")
        if (not isinstance(ids, list) or not ids or len(ids) != len(set(ids))
                or any(doc not in documents for doc in ids)):
            raise ValueError("Недопустимые источники вопроса")
        if row["question_type"].startswith("multi") and len(ids) < 2:
            raise ValueError("Multi-hop требует несколько источников")
        if row.get("answer_scope", "shared") not in ("shared", "fulltext_only"):
            raise ValueError("Неизвестный answer_scope")
        qrels = row.get("qrels", {doc: 1 for doc in ids})
        if (not isinstance(qrels, dict) or not set(ids) <= qrels.keys() or
                any(doc not in documents or type(grade) is not int or grade < 0 or grade > 4
                    for doc, grade in qrels.items()) or any(qrels[doc] < 1 for doc in ids)):
            raise ValueError("Некорректная разметка релевантности")
        if type(row.get("qrels_complete", False)) is not bool:
            raise ValueError("Некорректный qrels_complete")
        contexts = row.get("contexts", [])
        if not isinstance(contexts, list):
            raise ValueError("Некорректные contexts")
        for ctx in contexts:
            if ctx.get("document_id") not in ids:
                raise ValueError("Контекст вне источников вопроса")
            doc = documents[ctx["document_id"]]
            start, end = ctx.get("start"), ctx.get("end")
            if (type(start) is not int or type(end) is not int or not 0 <= start < end <= len(doc["text"])
                    or doc["text"][start:end] != ctx.get("text")
                    or ctx.get("text_sha256") != doc["text_sha256"]):
                raise ValueError("Gold evidence offsets/hash отличаются от снимка")
        if "evidence" in row:
            evidence = row["evidence"]
            if not isinstance(evidence, list) or not evidence:
                raise ValueError("Пустые цитаты в Gold evidence")
            context_by_id = {ctx["document_id"]: ctx for ctx in contexts}
            covered = set()
            for item in evidence:
                if not isinstance(item, dict) or item.get("document_id") not in context_by_id:
                    raise ValueError("Цитата вне Gold contexts")
                source = item["document_id"]
                context = context_by_id[source]
                start, end = item.get("start"), item.get("end")
                if (type(start) is not int or type(end) is not int or not context["start"] <= start < end <= context["end"]
                        or documents[source]["text"][start:end] != item.get("quote")):
                    raise ValueError("Gold quote offsets отличаются от снимка")
                covered.add(source)
            if covered != set(ids):
                raise ValueError("Цитаты не покрывают источники вопроса")
        if row.get("variant") not in ("original", "paraphrase"):
            raise ValueError("Неизвестный variant")
        parent = row.get("original_question_id")
        if (row["variant"] == "original") != (parent is None):
            raise ValueError("Недопустимая связь original/paraphrase")
        row = dict(row, qrels=qrels, qrels_complete=row.get("qrels_complete", False),
                   answer_scope=row.get("answer_scope", "shared"))
        by_id[key] = row
        if parent is None:
            originals[key] = row
    if not by_id:
        raise ValueError("Пустой набор вопросов")
    for row in by_id.values():
        parent = row.get("original_question_id")
        if parent is not None and (parent not in originals or
                any(row[field] != originals[parent][field] for field in
                    ("document_ids", "qrels", "question_type", "reference_answer", "answer_scope"))):
            raise ValueError("Отсутствует оригинал или изменены эталоны перефразирования")
    return list(by_id.values())


def split_questions(items, seed, test_fraction=0.3, *, exact=False):
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction должен быть между 0 и 1")
    parent = {row["question_id"]: row["question_id"] for row in items}

    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def union(a, b):
        parent[find(a)] = find(b)

    sources = {}
    for row in items:
        key = row["question_id"]
        if row.get("original_question_id"):
            union(key, row["original_question_id"])
        for doc in row["qrels"]:
            if doc in sources:
                union(key, sources[doc])
            sources[doc] = key
    groups = {}
    for key in parent:
        groups.setdefault(find(key), []).append(key)
    components = sorted((sorted(group) for group in groups.values()), key=lambda group: group[0])
    if len(components) < 2:
        raise ValueError("Все вопросы связаны источниками: source-disjoint split невозможен")
    random.Random(seed).shuffle(components)
    target, selected = max(1, round(len(items) * test_fraction)), set()
    for group in components[:-1]:
        if len(selected) < target:
            selected.update(group)
    if exact and len(selected) != target:
        paths = {0: ()}
        for i, group in enumerate(components):
            for size, path in list(paths.items()):
                total = size + len(group)
                if total <= target:
                    paths.setdefault(total, (*path, i))
        if target not in paths:
            raise ValueError(f"Source-disjoint split не допускает ровно {target} test-вопросов")
        selected = {key for i in paths[target] for key in components[i]}
    assignments = {key: "test" if key in selected else "calibration" for key in parent}
    result = {"schema": "comp-split-1", "seed": seed, "assignments": assignments,
              "questions_sha256": digest(items), "components": components}
    audit_split(items, result)
    return result


def audit_split(items, split):
    if split.get("questions_sha256") != digest(items):
        raise ValueError("Набор вопросов изменился после split")
    assignment = split["assignments"]
    if set(assignment) != {row["question_id"] for row in items} or set(assignment.values()) != {"calibration", "test"}:
        raise ValueError("Пустой или неполный split")
    sources = {part: set() for part in ("calibration", "test")}
    for row in items:
        part = assignment[row["question_id"]]
        sources[part].update(row["qrels"])
        if row.get("original_question_id") and assignment[row["original_question_id"]] != part:
            raise ValueError("Перефразирование пересекло split")
    overlap = sources["calibration"] & sources["test"]
    if overlap:
        raise ValueError(f"Утечка источников между split: {sorted(overlap)}")
    return {"source_overlap": [], "questions": {part: list(assignment.values()).count(part) for part in sources}}


def seal_corpus(name, input_root, pin, output):
    from cgraph import ragas_corpus
    from cgraph.corpus200_ragas import read_corpus

    registry = read(REGISTRY)[name]
    folder = Path(input_root).resolve()
    if Path(output).resolve().is_relative_to(folder):
        raise ValueError("Выход должен быть вне исходного corpus checkpoint")
    if registry["loader"] == "corpus200":
        docs, checksum = read_corpus(folder / "documents.jsonl", ROOT / "config/corpus200_manifest.json")
        manifest_sha = file_sha(ROOT / "config/corpus200_manifest.json")
    else:
        args = SimpleNamespace(corpus=name, input_root=folder, input_sha256=pin)
        docs, checksum, manifest_sha = ragas_corpus.load(args)
    validate_documents(docs)
    if len(docs) != registry["count"] or registry.get("documents_sha256", checksum) != checksum:
        raise ValueError("Снимок расходится с registry")
    value = dict(schema="comp-corpus-1", corpus=name, namespace=registry["namespace"],
                 documents=docs, source_checksum=checksum, source_manifest_sha256=manifest_sha,
                 source_root=str(folder), fixture=False)
    if Path(output).exists():
        raise ValueError("Нужен новый seal вне исходного checkpoint")
    save(output, value)


def load_corpus(path):
    corpus = checked(path)
    validate_documents(corpus["documents"])
    if corpus.get("schema") != "comp-corpus-1":
        raise ValueError("Неизвестная схема корпуса")
    if not corpus.get("fixture"):
        expected = read(REGISTRY)[corpus["corpus"]]
        if (corpus["namespace"] != expected["namespace"] or len(corpus["documents"]) != expected["count"]
                or expected.get("documents_sha256", corpus["source_checksum"]) != corpus["source_checksum"]):
            raise ValueError("Seal отличается от registry")
    return corpus
