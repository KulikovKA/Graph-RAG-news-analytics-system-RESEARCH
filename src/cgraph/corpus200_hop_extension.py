"""Расширение Corpus200 из исходных текстов с раздельной разметкой и проверкой Codex."""

import argparse
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import tomllib

from filelock import FileLock
from rapidfuzz.fuzz import ratio
from tqdm import tqdm

from .corpus200_ragas import atomic_text, evidence_spans, read_corpus
from .corpus200_ragas_api import Store, digest, file_sha, json_text


ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT / "reports/ragas/corpus200_codex_300.jsonl"
BASELINE_SHA = "39edd75b34df754fa50bbb0b483d30eef2c99189e5abb17e149f5aadf53f2289"
CONFIG = ROOT / "config/corpus200_ragas.toml"
QUOTAS = {"single_hop_specific": 60, "multi_hop_specific": 120, "multi_hop_abstract": 120}
AUDIT_LABELS = {"dependent", "parallel", "insufficient", "uncertain"}
# Первый релиз сохранял совместимые записи для документов с заполненной лицензией.
PREVIOUS_TOOL_SHA = "abdf15569473cee84989e4dc646657edf2ef01f443242120d3a1cc3f82bf2821"


def rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_rows(path, records):
    atomic_text(path, "".join(json_text(row) + "\n" for row in records))


def normalized(text):
    return " ".join(re.findall(r"[^\W_]+", text.casefold(), re.UNICODE))


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def load_inputs(path):
    if file_sha(BASELINE) != BASELINE_SHA:
        raise ValueError("Изменился исходный публичный индекс вопросов")
    baseline = rows(BASELINE)
    docs, checksum = read_corpus(path, ROOT / "config/corpus200_manifest.json")
    documents = {row["document_id"]: row for row in docs}
    if (len(baseline) != 300 or len({row["question_id"] for row in baseline}) != 300
            or any(not set(row["document_ids"]) <= documents.keys() for row in baseline)):
        raise ValueError("Исходный индекс не соответствует снимку Corpus200")
    return baseline, documents, checksum


def draft_row(draft, documents):
    qid, kind, question, answer = (draft.get(key) for key in ("question_id", "question_type", "question", "reference_answer"))
    if (not nonempty(qid) or not re.fullmatch(r"x-c200-[a-z0-9-]+", qid)
            or kind not in QUOTAS or not nonempty(question) or not nonempty(answer) or not question.strip().endswith("?")):
        raise ValueError("Некорректный ID, категория, вопрос или ответ")
    steps = draft.get("steps")
    multi = kind != "single_hop_specific"
    if not isinstance(steps, list) or not steps or (len(steps) < 2 if multi else len(steps) != 1):
        raise ValueError("Не хватает шагов")
    ids = list(dict.fromkeys(step["document_id"] for step in steps))
    if (multi and len(ids) < 2) or not set(ids) <= documents.keys():
        raise ValueError("Нужны разные источники из снимка")

    previous = None
    for i, step in enumerate(steps):
        if not all(nonempty(step.get(key)) for key in ("claim", "output", "quote")):
            raise ValueError("Шаг должен содержать утверждение, результат и цитату")
        if i and normalized(step.get("input") or "") != normalized(previous):
            raise ValueError("Результат предыдущего шага должен быть входом следующего")
        if i < len(steps) - 1:
            key = normalized(step["output"])
            if not key or f" {key} " in f" {normalized(question)} ":
                raise ValueError("Промежуточный ключ раскрыт в вопросе")
        previous = step["output"]

    contexts = []
    for source in ids:
        doc = documents[source]
        context = {key: doc[key] for key in ("document_id", "text_sha256", "title", "source_url", "doi")}
        context["license"] = doc.get("license")
        contexts.append(dict(context, start=0, end=len(doc["text"]), text=doc["text"]))
    quotes = [{"document_id": step["document_id"], "quote": step["quote"]} for step in steps]
    evidence = evidence_spans(quotes, contexts)
    by_quote = {(item["document_id"], item["quote"]): item for item in evidence}
    chain = [dict(by_quote[step["document_id"], step["quote"]], input=step.get("input"),
                  output=step["output"], claim=step["claim"]) for step in steps]
    # В совместимом экспорте контекстом служит минимальный непрерывный фрагмент.
    for context in contexts:
        selected = [item for item in evidence if item["document_id"] == context["document_id"]]
        start, end = min(item["start"] for item in selected), max(item["end"] for item in selected)
        context.update(start=start, end=end, text=context["text"][start:end])
    return dict(question_id=qid, question_type=kind, question=question.strip(), reference_answer=answer.strip(),
                variant="original", original_question_id=None, document_ids=ids, contexts=contexts,
                reference_contexts=[ctx["text"] for ctx in contexts], evidence=evidence, evidence_chain=chain)


def encode(texts, model_path, pins, store):
    import numpy as np
    import torch

    from .entity_linking import E5Encoder

    keys = list(dict.fromkeys(map(normalized, texts)))
    recipe = dict(root=str(model_path), tokenizer=str(model_path / "tokenizer.json"),
                  files=[dict(path=str(model_path / name), sha256=pin) for name, pin in pins.items()])
    encoder = E5Encoder(recipe)
    torch.set_num_threads(2)
    cache = {text: store.get("e5", digest(text)) for text in keys}
    missing = [text for text in keys if cache[text] is None]
    with tqdm(total=len(missing), desc="E5 · проверка сходства вопросов", unit="вопрос") as bar:
        for i in range(0, len(missing), 16):
            batch = missing[i:i+16]
            vectors = encoder.encode(batch).tolist()
            with store.transaction() as db:
                for text, vector in zip(batch, vectors, strict=True):
                    Store.write(db, "e5", digest(text), vector)
                    cache[text] = vector
            bar.update(len(batch))
    return np.asarray([cache[normalized(text)] for text in texts])


def candidate_neighbors(candidate, other, similarities, config):
    name = normalized(candidate["question"])
    scored = sorted(zip(similarities.tolist(), other, strict=True),
                    key=lambda pair: (-pair[0], pair[1]["question_id"]))
    lexical_limit = config["lexical_duplicate_threshold"] * 100
    if any(name == normalized(row["question"]) or ratio(name, normalized(row["question"])) >= lexical_limit
           for _, row in scored):
        raise ValueError(f"Лексический дубль: {candidate['question_id']}")
    threshold = config["semantic_candidate_threshold"]
    return [dict(question_id=row["question_id"], question=row["question"], cosine=round(score, 6))
            for index, (score, row) in enumerate(scored) if index < 3 or score >= threshold]


def stage(path, output, store, baseline, documents, config, model_path):
    drafts = [draft_row(item, documents) for item in rows(path)]
    ids = {row["question_id"] for row in drafts}
    if not drafts or len(ids) != len(drafts):
        raise ValueError("Нужен непустой пакет уникальных ID")
    pending = store.rows("pending")
    # Пакет закрывается полной проверкой, прежде чем готовится следующий.
    if pending and {digest(item["row"]) for item in pending} != {digest(row) for row in drafts}:
        raise ValueError("Завершите активный пакет командой review")
    if not pending:
        prior = baseline + store.rows("question")
        if ids & {row["question_id"] for row in prior} or any(store.get("review", key) for key in ids):
            raise ValueError("ID вопроса уже записан в этот run")
        all_rows = prior + drafts
        vectors = encode([row["question"] for row in all_rows], model_path, config["embedding_files"], store)
        pending = []
        for index, row in enumerate(tqdm(drafts, desc="Кандидаты", unit="вопрос"), len(prior)):
            other = all_rows[:index] + all_rows[index+1:]
            other_vectors = vectors[list(range(index)) + list(range(index+1, len(all_rows)))]
            neighbors = candidate_neighbors(row, other, other_vectors @ vectors[index], config)
            pending.append(dict(row=row, neighbors=neighbors))
        with store.transaction() as db:
            for item in pending:
                Store.write(db, "pending", item["row"]["question_id"], item)
    packet = [dict(question_id=item["row"]["question_id"], question=item["row"]["question"],
                   sources=[{field: documents[key][field] for field in ("document_id", "title", "text")}
                            for key in item["row"]["document_ids"]], neighbors=item["neighbors"]) for item in pending]
    write_rows(output / "review-input.jsonl", packet)


def validate_review(review, row, neighbors):
    if nonempty(review.get("reject")):
        return False
    if (not nonempty(review.get("answer_from_sources")) or review.get("answer_matches") is not True
            or review.get("unambiguous") is not True or review.get("no_paraphrase") is not True):
        raise ValueError("Не завершена смысловая проверка ответа и новизны")
    missing = review.get("missing_without_source", {})
    if set(missing) != set(row["document_ids"]) or not all(map(nonempty, missing.values())):
        raise ValueError("Проверьте необходимость каждого источника")
    novelty = review.get("novelty", {})
    if set(novelty) != {item["question_id"] for item in neighbors} or not all(map(nonempty, novelty.values())):
        raise ValueError("Нужно решение о новизне по каждому кандидату на дублирование")
    if row["question_type"] != "single_hop_specific" and (
            review.get("independently_addressable") is not False or not nonempty(review.get("dependency"))):
        raise ValueError("Для multi-hop требуется подтверждённая зависимость поиска")
    return True


def record_reviews(path, store):
    pending = {item["row"]["question_id"]: item for item in store.rows("pending")}
    decisions = rows(path)
    keys = [item["question_id"] for item in decisions]
    if not pending and decisions and all(store.get("review", item["question_id"]) == item for item in decisions):
        return
    if not pending or len(keys) != len(set(keys)) or set(keys) != pending.keys():
        raise ValueError("Требуется полное решение по текущему пакету")
    accepted = {key: item["row"] for key, item in pending.items()}
    counts = Counter(row["question_type"] for row in store.rows("question"))
    for item in tqdm(decisions, desc="Решения Codex", unit="вопрос"):
        key = item["question_id"]
        row = accepted[key]
        if not validate_review(item, row, pending[key]["neighbors"]):
            del accepted[key]
            continue
        counts[row["question_type"]] += 1
        if counts[row["question_type"]] > QUOTAS[row["question_type"]]:
            raise ValueError("Превышена квота")
    with store.transaction() as db:
        for item in decisions:
            key = item["question_id"]
            Store.write(db, "review", key, item)
            Store.write(db, "candidate", key, pending[key])
            if key in accepted:
                Store.write(db, "question", key, accepted[key])
            db.execute("DELETE FROM records WHERE kind='pending' AND id=?", (key,))


def audit_pack(output, baseline, documents):
    packet = [dict(row, sources=[{field: documents[doc][field] for field in ("document_id", "title", "text")}
                                 for doc in row["document_ids"]]) for row in baseline
              if row["question_type"] != "single_hop_specific"]
    write_rows(output / "audit-input.jsonl", packet)


def record_audit(path, store, baseline):
    index = {row["question_id"]: row for row in baseline if row["question_type"] != "single_hop_specific"}
    seen = set()
    with store.transaction() as db:
        for row in tqdm(rows(path), desc="Аудит исходных вопросов", unit="вопрос"):
            key = row.get("question_id")
            original = index.get(key)
            ablation = row.get("missing_without_source", {})
            if (not original or key in seen or row.get("label") not in AUDIT_LABELS or not nonempty(row.get("reason"))
                    or set(ablation) != set(original["document_ids"]) or not all(map(nonempty, ablation.values()))):
                raise ValueError(f"Неполная разметка аудита: {key}")
            seen.add(key)
            previous = store.get("audit", key)
            if previous is not None and previous != row:
                raise ValueError(f"Решение аудита уже зафиксировано: {key}")
            Store.write(db, "audit", key, row)


def public_row(row):
    public = {key: row[key] for key in ("question_id", "question_type", "variant", "original_question_id",
                                       "question", "reference_answer", "document_ids")}
    public["evidence_provenance"] = [dict(document_id=step["document_id"], start=step["start"], end=step["end"],
        quote_sha256=sha256(step["quote"].encode()).hexdigest(), input=step["input"], output=step["output"],
        claim=step["claim"]) for step in row["evidence_chain"]]
    return public


def export(output, store, baseline, documents, manifest):
    accepted, audit = store.rows("question"), store.rows("audit")
    expected_audit = {row["question_id"] for row in baseline if row["question_type"] != "single_hop_specific"}
    if (Counter(row["question_type"] for row in accepted) != QUOTAS
            or {row["question_id"] for row in audit} != expected_audit or store.rows("pending")):
        raise ValueError("Экспорт требует 300 принятых вопросов и полного аудита baseline")
    for row in tqdm(accepted, desc="Финальная проверка смещений", unit="вопрос"):
        draft = dict(row, steps=row["evidence_chain"])
        if draft_row(draft, documents) != row:
            raise ValueError(f"Изменились offsets или форма записи: {row['question_id']}")
    write_rows(output / "questions.jsonl", accepted)
    write_rows(output / "public-questions.jsonl", map(public_row, accepted))
    write_rows(output / "source-audit.jsonl", audit)
    baseline_by_id = {row["question_id"]: row for row in baseline}
    audit_counts = Counter((baseline_by_id[row["question_id"]]["question_type"],
                            baseline_by_id[row["question_id"]]["variant"], row["label"]) for row in audit)
    lines = ["# Corpus200 · расширение многошаговых вопросов", "", "## Аудит исходного набора", "",
             "| Категория | Вариант | Вердикт | Вопросов |", "|---|---|---|---:|"]
    lines.extend(f"| {kind} | {variant} | {label} | {count} |"
                 for (kind, variant, label), count in sorted(audit_counts.items()))
    hops = Counter(len(row["evidence_chain"]) for row in accepted)
    sources = Counter(len(row["document_ids"]) for row in accepted)
    lines.extend(["", "## Новый набор", "", *(f"- `{kind}` — {count}." for kind, count in QUOTAS.items()),
                  f"- Решений Codex по кандидатам — {store.count('review')}, принятых — {len(accepted)}.",
                  f"- Распределение по длине цепочки — {dict(sorted(hops.items()))}.",
                  f"- Распределение по числу источников — {dict(sorted(sources.items()))}.",
                  f"- Независимых источников в наборе — {len({doc for row in accepted for doc in row['document_ids']})}.",
                  f"- SHA-256 публичного JSONL — `{file_sha(output / 'public-questions.jsonl')}`.",
                  f"- SHA-256 корпуса — `{manifest['corpus_sha256']}`.",
                  "- Retrieval и GraphRAG-бенчмарк — NOT RUN.", ""])
    atomic_text(output / "REPORT.md", "\n".join(lines))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, epilog="stage: question_id, question_type, question, "
        "reference_answer, steps[{document_id, input, output, claim, quote}]. review: question_id, "
        "answer_from_sources, answer_matches, unambiguous, no_paraphrase, missing_without_source, novelty, "
        "independently_addressable, dependency или question_id + reject. audit: question_id, label, reason, missing_without_source.")
    parser.add_argument("action", choices=("status", "audit-pack", "audit", "stage", "review", "export"))
    parser.add_argument("--documents", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--file", type=Path)
    parser.add_argument("--e5-model", type=Path, default=ROOT.parent / "embedding-models/intfloat__e5-small-v2")
    args = parser.parse_args(argv)
    if args.action in ("audit", "stage", "review") and args.file is None:
        parser.error("--file обязателен для выбранной команды")
    baseline, documents, checksum = load_inputs(args.documents)
    config = tomllib.loads(CONFIG.read_text(encoding="utf-8"))
    manifest = dict(schema="corpus200-hop-extension-1", corpus_sha256=checksum, baseline_sha256=BASELINE_SHA,
                    script_sha256=file_sha(__file__), config_sha256=file_sha(CONFIG), quotas=QUOTAS,
                    code_commit=subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
                    embedding_revision=config["embedding_revision"], author="Codex", external_llm_requests=0)
    args.output.mkdir(parents=True, exist_ok=True)
    marker = args.output / "EXTENSION.json"
    with FileLock(args.output / ".extension.lock", timeout=0):
        if not marker.exists():
            if any(path.name != ".extension.lock" for path in args.output.iterdir()):
                raise ValueError("Нужен отдельный каталог для нового run")
            atomic_text(marker, json_text(manifest))
        pinned = json.loads(marker.read_text(encoding="utf-8"))
        versions = {manifest["script_sha256"], PREVIOUS_TOOL_SHA}
        identity_fields = {"code_commit", "script_sha256"}
        if (pinned["script_sha256"] not in versions
                or {k: v for k, v in pinned.items() if k not in identity_fields} !=
                {k: v for k, v in manifest.items() if k not in identity_fields}):
            raise ValueError("Изменились инструментарий или замороженные входы")
        with closing(Store(args.output / "extension.sqlite3", legacy=False)) as store:
            store.put("tooling", manifest["script_sha256"], manifest)
            if args.action == "audit-pack":
                audit_pack(args.output, baseline, documents)
            elif args.action == "audit":
                record_audit(args.file, store, baseline)
            elif args.action == "stage":
                print("ПРЕДУПРЕЖДЕНИЕ: ЛОКАЛЬНАЯ CPU E5 ПРОВЕРЯЕТ СХОДСТВО ВОПРОСОВ.", flush=True)
                from .corpus200_ragas import Config, verified_embedding
                verified_embedding(args.e5_model, Config.model_validate(config))
                stage(args.file, args.output, store, baseline, documents, config, args.e5_model.resolve())
            elif args.action == "review":
                record_reviews(args.file, store)
            elif args.action == "export":
                export(args.output, store, baseline, documents, pinned)
            print(json_text(dict(accepted=Counter(row["question_type"] for row in store.rows("question")),
                                 target=QUOTAS, pending=store.count("pending"), audited=store.count("audit"))))


if __name__ == "__main__":
    main()
