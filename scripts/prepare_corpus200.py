"""Фиксация Corpus100 + Corpus30 + 70 статей OpenAlex."""

from argparse import ArgumentParser
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import runpy
from types import SimpleNamespace

from tqdm import tqdm

from append_corpus30 import SOURCE, checked_documents
from build_corpus_graph import CORPUS, FROZEN, ROOT, sha
from cgraph.ner_v2.io import read_documents, write_jsonl
from cgraph.ner_v2.openalex import OpenAlexClient, SELECT
from research_corpus_increment import select_document, work_ids
from shared_concepts_v2_pipeline import load_checked, write_checked


DATA = ROOT / "data/corpus200"
MANIFEST = ROOT / "config/corpus200_manifest.json"


def topic(doc):
    return (doc.get("primary_topic") or {}).get("id", "").rsplit("/", 1)[-1]


def check_unique(documents, rules, *, strict_near=False):
    prior = []
    seen_ids = set()
    for doc in documents:
        ids = work_ids(doc)
        key = rules["pair_keys"](doc)
        if not ids or ids & seen_ids:
            raise ValueError("Отсутствует или повторяется OpenAlex ID")
        for old in prior:
            reason = rules["overlap"](key, old)
            if reason in {"doi", "id", "pmcid", "title", "text_hash"} or strict_near and reason:
                raise ValueError(f"Повтор корпуса: {reason} {doc['document_id']}")
        seen_ids.update(ids)
        prior.append(key)
    return prior, seen_ids


def acquire(client, historical, rules):
    prior, ids = check_unique(historical, rules)
    topics = [key for key, _ in Counter(map(topic, historical)).most_common(7)
              if re.fullmatch(r"T[0-9]+", key)]
    if len(topics) != 7:
        raise ValueError("Требуется семь исходных тематик")
    chosen, candidates = [], []
    with tqdm(total=70, desc="Corpus200 OpenAlex", unit="doc") as bar:
        for selected_topic in topics:
            accepted = 0
            cursor = "*"
            seen_cursors = set()
            while cursor and cursor not in seen_cursors and accepted < 10:
                seen_cursors.add(cursor)
                page = client.get("works", {
                    "filter": "has_abstract:true,language:en,type:article,is_retracted:false,"
                              f"primary_topic.id:{selected_topic}",
                    "sort": "publication_date:desc", "cursor": cursor,
                    "per_page": 50, "select": SELECT + ",is_retracted",
                })
                for work in page["results"]:
                    candidates.append(work)
                    try:
                        doc = select_document(work, [selected_topic])
                        key = rules["pair_keys"](doc)
                    except (ValueError, KeyError, TypeError, AttributeError):
                        continue
                    new_ids = work_ids(doc)
                    if new_ids & ids or not new_ids or any(rules["overlap"](key, old) for old in prior):
                        continue
                    ids.update(new_ids)
                    prior.append(key)
                    chosen.append(doc)
                    bar.update(1)
                    accepted += 1
                    if accepted == 10:
                        break
                cursor = page["meta"]["next_cursor"]
            if accepted != 10:
                raise ValueError(f"Недостаточно уникальных статей для {selected_topic}")
    return chosen, candidates, topics


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DATA)
    parser.add_argument("--replay", type=Path, help="Воспроизвести из запечатанного ответа OpenAlex")
    args = parser.parse_args()
    out = args.output
    if (out / "manifest.json").exists():
        raise ValueError("Снимок уже зафиксирован. Укажите другой каталог.")
    newer, original = checked_documents()
    historical = original + newer
    rules = runpy.run_path(str(FROZEN / "prepare.py"))
    if args.replay:
        manifest = load_checked(MANIFEST)
        if sha(args.replay) != manifest["candidates_sha256"] or sha(FROZEN / "prepare.py") != manifest["selection"]["rules_sha256"]:
            raise ValueError("Архив ответов или правила отличаются от manifest")
        archived = [json.loads(line) for line in args.replay.read_text(encoding="utf-8").splitlines()]

        def replay_page(_endpoint, params):
            selected_topic = params["filter"].rsplit(":", 1)[-1]
            return dict(results=[row for row in archived if topic(row) == selected_topic],
                        meta={"next_cursor": None})

        added, candidates, topics = acquire(SimpleNamespace(get=replay_page), historical, rules)
    else:
        print("ПРЕДУПРЕЖДЕНИЕ: ЗАГРУЖАЕТСЯ МЕТАДАТА И АННОТАЦИИ ИЗ OPENALEX.", flush=True)
        with OpenAlexClient().session as session:
            added, candidates, topics = acquire(OpenAlexClient(session), historical, rules)
    documents = historical + added
    check_unique(documents, rules)
    assert len(documents) == 200
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "documents.jsonl", documents)
    write_jsonl(out / "openalex_candidates.jsonl", candidates)
    assert read_documents(out / "documents.jsonl") == documents
    if args.replay:
        if sha(out / "documents.jsonl") != manifest["documents_sha256"]:
            raise ValueError("Воспроизведённый набор отличается от manifest")
        write_jsonl(out / "openalex_candidates.jsonl", archived)
        write_checked(out / "manifest.json", manifest)
        return
    write_checked(out / "manifest.json", dict(
        dataset="Corpus200", version=1, created_at=datetime.now(timezone.utc).isoformat(),
        source_hashes={"Corpus100": sha(CORPUS), "Corpus30": sha(SOURCE)},
        source_counts={"Corpus100": 100, "Corpus30": 30, "OpenAlex": 70},
        documents_sha256=sha(out / "documents.jsonl"),
        candidates_sha256=sha(out / "openalex_candidates.jsonl"),
        topics=dict(Counter(map(topic, documents))), added_topics=dict(Counter(map(topic, added))),
        selection=dict(topics=topics, per_topic=10, sort="publication_date:desc",
                       rules_sha256=sha(FROZEN / "prepare.py")),
        order=[dict(position=i, document_id=d["document_id"], openalex_id=d.get("openalex_id"),
                    doi=d.get("doi"), topic=topic(d), text_sha256=d["text_sha256"],
                    year=d.get("year")) for i, d in enumerate(documents, 1)],
    ))


if __name__ == "__main__":
    main()
