"""Подготовка воспроизводимых месячных корпусов OpenAlex."""

import argparse
import gzip
import json
import re
import sys
import unicodedata
from calendar import monthrange
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from random import Random

from filelock import FileLock
from tqdm import tqdm

from cgraph.common import file_sha256, read_json, sha256
from cgraph.ner_v2 import io, openalex


DOMAINS = {"1": "Life Sciences", "2": "Social Sciences", "3": "Physical Sciences", "4": "Health Sciences"}
CORPORA = ("Corpus500-Random", "Corpus500-Balanced")
STAGES = ("discovery", "filtering_and_deduplication", "random_sampling", "balanced_sampling",
          "validation", "artifact_export")
DEFAULTS = {"month": None, "seed": 5002026, "max_pages": 5000}
PAGE_SIZE = 100
SCHEMA = "corpus500-1"
WORK_ID = re.compile(r"(?:https://openalex\.org/(?:works/)?)?(W[0-9]+)", re.I)


def configuration(conf, as_of):
    if not isinstance(conf, dict) or conf.keys() - DEFAULTS.keys():
        raise ValueError("Разрешены только month, seed, max_pages")
    conf = DEFAULTS | conf
    previous = as_of.replace(day=1) - timedelta(days=1)
    month = conf["month"] if conf["month"] is not None else previous.strftime("%Y-%m")
    if not isinstance(month, str) or not re.fullmatch(r"[0-9]{4}-[0-9]{2}", month):
        raise ValueError("Ожидается month в формате YYYY-MM")
    first = date.fromisoformat(month + "-01")
    if first > previous:
        raise ValueError("Месяц должен быть завершён")
    seed, pages = conf["seed"], conf["max_pages"]
    if type(seed) is not int or not 0 <= seed < 2**64 or type(pages) is not int or not 1 <= pages <= 10000:
        raise ValueError("Требуются seed 0..2^64-1 и max_pages 1..10000")
    return conf | {"month": month, "start": first.isoformat(),
                   "end": first.replace(day=monthrange(first.year, first.month)[1]).isoformat()}


def canonical(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode()


def atomic(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_bytes(content)
    temporary.replace(path)


def save(path, value):
    atomic(path, canonical(value))


def query(config):
    return {
        "filter": (
            f"from_publication_date:{config['start']},to_publication_date:{config['end']},"
            "has_abstract:true,language:en,type:article,is_retracted:false"
        ),
        "per_page": PAGE_SIZE,
        "select": openalex.SELECT + ",publication_date,is_retracted",
    }


def pages(folder, config, client=None):
    cursor, seen, summaries = "*", set(), []
    with tqdm(desc="OpenAlex discovery", unit="page", disable=client is None) as progress:
        for number in range(1, config["max_pages"] + 1):
            name = f"openalex/{number:05d}.json.gz"
            path = folder / name
            if path.exists():
                saved = json.loads(gzip.decompress(path.read_bytes()))
                page = saved["page"]
                capture = {key: saved[key] for key in ("cursor", "captured_at", "page")}
                if saved["cursor"] != cursor or saved["sha256"] != sha256(canonical(capture)):
                    raise ValueError(f"Повреждён checkpoint страницы {number}")
            else:
                if client is None:
                    raise ValueError(f"Отсутствует страница {number}")
                page = client.get("works", query(config) | {"cursor": cursor})
            rows, count, following = page["results"], page["meta"]["count"], page["meta"]["next_cursor"]
            if not isinstance(rows, list) or len(rows) > PAGE_SIZE or type(count) is not int or count < 0:
                raise ValueError("Некорректная страница OpenAlex")
            seen.add(cursor)
            if following is not None and (not isinstance(following, str) or not following or following in seen):
                raise ValueError("Некорректный или повторный курсор OpenAlex")
            if not path.exists():
                capture = {"cursor": cursor, "page": page, "captured_at": datetime.now(timezone.utc).isoformat()}
                envelope = capture | {"sha256": sha256(canonical(capture))}
                atomic(path, gzip.compress(canonical(envelope), mtime=0))
            if progress.total is None:
                progress.total = max(number, (count + PAGE_SIZE - 1) // PAGE_SIZE)
            progress.update()
            summaries.append({"path": name, "sha256": file_sha256(path), "rows": len(rows), "api_count": count,
                              "captured_at": capture["captured_at"]})
            yield rows
            if not rows and following is not None:
                raise ValueError("Пустая страница до конца курсора OpenAlex")
            if following is None:
                manifest = {"schema": SCHEMA, "query": query(config), "pages": summaries}
                snapshot = folder / "snapshot.json"
                if client is None:
                    if read_json(snapshot) != manifest:
                        raise ValueError("Нарушена целостность снимка OpenAlex")
                else:
                    save(snapshot, manifest)
                return
            cursor = following
    raise ValueError("max_pages исчерпан до конца курсора OpenAlex. Выборка из префикса запрещена.")


def words(value):
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", value).casefold()))


def keys(doc):
    title = words(doc["title"])
    text = words(doc["text"])
    doi = re.sub(r"^(https?://(dx\.)?doi\.org/|doi:\s*)", "", (doc.get("doi") or "").strip().lower())
    values = {("title", title), ("doi", doi), ("text", doc["text_sha256"]),
              ("normalized_text", sha256(text.encode()))}
    for identifier in (doc["document_id"], doc.get("openalex_id"), doc.get("source_url")):
        if identifier:
            match = WORK_ID.fullmatch(identifier.strip())
            values.add(("id", match[1].upper() if match else identifier.strip().casefold()))
    return {(kind, value) for kind, value in values if value}


def domain(doc):
    return doc["primary_topic"]["domain"]["id"].rsplit("/", 1)[-1]


def candidate(work, config):
    if (work["language"] != "en" or work["type"] != "article" or work["is_retracted"] is not False
            or not WORK_ID.fullmatch(work["id"]) or not words(work["title"])):
        raise ValueError("Неподходящая статья")
    published = date.fromisoformat(work["publication_date"]).isoformat()
    topic = work["primary_topic"]
    source = (work.get("primary_location") or {}).get("source") or {}
    if (not config["start"] <= published <= config["end"] or domain(work) not in DOMAINS
            or not re.fullmatch(r"(?:https://openalex\.org/)?T[0-9]+", topic["id"])
            or source.get("type") not in {"journal", "conference"}
            or (work.get("doi") is not None and not isinstance(work["doi"], str))):
        raise ValueError("Неподходящая дата, источник или метаданные")
    field = topic["field"]
    doc = openalex.source_record(work, {"discipline": field["display_name"], "field": field})
    if not 80 <= len(doc["text"].split()) <= 600:
        raise ValueError("Неподходящая длина аннотации")
    return doc | {"publication_date": published}


def load_baseline(documents, manifest):
    bound = read_json(manifest)
    if bound["dataset"] != "Corpus200" or file_sha256(documents) != bound["documents_sha256"]:
        raise ValueError("Corpus200 не соответствует замороженному манифесту")
    docs = io.read_documents(documents)
    expected = [(item["document_id"], item["text_sha256"]) for item in bound["order"]]
    if len(docs) != 200 or expected != [(doc["document_id"], doc["text_sha256"]) for doc in docs]:
        raise ValueError("Порядок или размер Corpus200 не соответствует манифесту")
    return docs


def distribution(docs):
    counts = Counter(domain(doc) for doc in docs)
    return {key: counts[key] for key in DOMAINS}


def filter_snapshot(folder, config, baseline):
    excluded = set().union(*(keys(doc) for doc in baseline))
    eligible, rejected, duplicates = [], 0, 0
    summary = read_json(folder / "snapshot.json")
    with tqdm(total=sum(page["rows"] for page in summary["pages"]), desc="Filtering", unit="doc") as progress:
        for number, rows in enumerate(pages(folder, config)):
            for position, work in enumerate(rows):
                try:
                    doc = candidate(work, config)
                    eligible.append((doc["document_id"], sha256(canonical(doc)), doc, (number, position)))
                except (ValueError, KeyError, TypeError, AttributeError):
                    rejected += 1
            progress.update(len(rows))
    pool, origins = [], {}
    eligible.sort(key=lambda item: item[:2])
    for _, _, doc, origin in eligible:
        identity = keys(doc)
        if identity & excluded:
            duplicates += 1
            continue
        excluded.update(identity)
        pool.append(doc)
        origins[doc["document_id"]] = origin
    path = folder / "candidates.jsonl"
    temporary = path.with_suffix(".partial")
    with temporary.open("wb") as stream:
        for doc in pool:
            stream.write(canonical(doc))
    temporary.replace(path)
    save(folder / "population.json", {
        "file_sha256": file_sha256(folder / "candidates.jsonl"),
        "snapshot_sha256": file_sha256(folder / "snapshot.json"),
        "rejected": rejected, "duplicates": duplicates, "eligible": len(pool),
        "domains": distribution(pool), "origins": origins,
    })


def read_pool(folder):
    population = read_json(folder / "population.json")
    if (population["file_sha256"] != file_sha256(folder / "candidates.jsonl")
            or population["snapshot_sha256"] != file_sha256(folder / "snapshot.json")):
        raise ValueError("Нарушена целостность сохранённой совокупности")
    if population["eligible"] == 0:
        return []
    return io.read_documents(folder / "candidates.jsonl")


def random_sample(pool, seed, size):
    if len(pool) < 2 * size:
        raise ValueError(f"После фильтрации доступно {len(pool)} из {2 * size} необходимых документов")
    return Random(seed).sample(pool, size)


def balanced_sample(pool, random_docs, seed, size):
    used = {doc["document_id"] for doc in random_docs}
    groups = {key: [] for key in DOMAINS}
    for doc in pool:
        if doc["document_id"] not in used:
            groups[domain(doc)].append(doc)
    available = {key: len(rows) for key, rows in groups.items()}
    if sum(available.values()) < size:
        raise ValueError(f"Недостаточно документов для Balanced: {available}")
    counts = dict.fromkeys(DOMAINS, 0)
    for _ in range(size):
        key = min((key for key in DOMAINS if counts[key] < available[key]), key=lambda key: (counts[key], key))
        counts[key] += 1
    rng = Random(f"corpus500-balanced:{seed}")
    docs = [doc for key, rows in groups.items() for doc in rng.sample(rows, counts[key])]
    return docs, available


def validate(pool, random_docs, balanced_docs, baseline, seed, size):
    expected_random = random_sample(pool, seed, size)
    expected_balanced, available = balanced_sample(pool, expected_random, seed, size)
    if random_docs != expected_random or balanced_docs != expected_balanced:
        raise ValueError("Выборки не воспроизводятся из сохранённой совокупности")
    seen = set().union(*(keys(doc) for doc in baseline))
    for doc in random_docs + balanced_docs:
        identity = keys(io.validate_document(doc))
        if identity & seen:
            raise ValueError(f"Обнаружено пересечение по идентичности: {doc['document_id']}")
        seen.update(identity)
    return {"remaining_domains": available, "domains": dict(zip(CORPORA, map(distribution, (random_docs, balanced_docs))))}


def export(folder, identity, samples, report, size):
    population = read_json(folder / "population.json")
    snapshot = read_json(folder / "snapshot.json")
    common = identity | {key: population[key] for key in ("snapshot_sha256", "file_sha256")}
    files = {"run.json", "population.json", "snapshot.json", "candidates.jsonl", "validation.json"}
    for corpus, docs in zip(CORPORA, samples):
        out = folder / corpus
        selected_pages = {}
        raw = []
        for doc in docs:
            page_number, position = population["origins"][doc["document_id"]]
            if page_number not in selected_pages:
                page = snapshot["pages"][page_number]
                path = folder / page["path"]
                if file_sha256(path) != page["sha256"]:
                    raise ValueError("Нарушена целостность страницы исходных метаданных")
                selected_pages[page_number] = json.loads(gzip.decompress(path.read_bytes()))["page"]["results"]
            work = selected_pages[page_number][position]
            if candidate(work, identity["config"]) != doc:
                raise ValueError("Исходные метаданные не соответствуют документу")
            raw.append(work)
        io.write_jsonl(out / "documents.jsonl", docs)
        io.write_jsonl(out / "openalex_metadata.jsonl", raw)
        checksums = {name: file_sha256(out / name) for name in ("documents.jsonl", "openalex_metadata.jsonl")}
        counts = report["domains"][corpus]
        save(out / "manifest.json", common | {
            "corpus": corpus, "count": size, "classification": "primary_topic.domain", "categories": DOMAINS,
            "domains": counts, "domain_shares": {key: value / size for key, value in counts.items()},
            "squared_deviation": sum((count - size / len(DOMAINS)) ** 2 for count in counts.values()),
            "files_sha256": checksums,
        })
        files.update(f"{corpus}/{name}" for name in (*checksums, "manifest.json"))
    save(folder / "manifest.json", common | {
        "corpora": list(CORPORA), "candidate_count": population["eligible"], **report,
        "files_sha256": {name: file_sha256(folder / name) for name in sorted(files)},
    })


def run(stage, folder, config, documents, manifest, *, size=500, client=None):
    folder.mkdir(parents=True, exist_ok=True)
    with FileLock(str(folder / ".lock"), timeout=0):
        identity = {
            "schema": SCHEMA, "config": config, "size": size,
            "python": sys.version.split()[0],
            "corpus200_documents_sha256": file_sha256(documents),
            "corpus200_manifest_sha256": file_sha256(manifest),
            "code_sha256": {Path(path).name: file_sha256(path) for path in (__file__, io.__file__, openalex.__file__)},
        }
        run_path = folder / "run.json"
        if stage == "discovery" and not run_path.exists():
            load_baseline(documents, manifest)
            save(run_path, identity)
        if read_json(run_path) != identity:
            raise ValueError("Checkpoint принадлежит другому запуску, входам или версии кода")
        if stage == "discovery":
            if not (folder / "snapshot.json").exists():
                print("ВНИМАНИЕ: ПОЛНЫЙ ОБХОД МЕСЯЧНОГО КУРСОРА OPENALEX МОЖЕТ ЗАНЯТЬ НЕСКОЛЬКО ЧАСОВ", flush=True)
                transport = client or openalex.OpenAlexClient()
                if client is None and not transport.api_key:
                    raise ValueError("Для обхода курсора нужен OPENALEX_API_KEY")
                for _ in pages(folder, config, transport):
                    pass
            return
        if stage == "filtering_and_deduplication":
            filter_snapshot(folder, config, load_baseline(documents, manifest))
            return
        pool, seed = read_pool(folder), config["seed"]
        random_path, balanced_path = folder / "random.jsonl", folder / "balanced.jsonl"
        if stage == "random_sampling":
            io.write_jsonl(random_path, random_sample(pool, seed, size))
            return
        random_docs = io.read_documents(random_path)
        if stage == "balanced_sampling":
            docs, _ = balanced_sample(pool, random_docs, seed, size)
            io.write_jsonl(balanced_path, docs)
            return
        balanced_docs = io.read_documents(balanced_path)
        report = validate(pool, random_docs, balanced_docs, load_baseline(documents, manifest), seed, size)
        report_path = folder / "validation.json"
        if stage == "validation":
            save(report_path, report)
        elif stage == "artifact_export":
            if read_json(report_path) != report:
                raise ValueError("Артефакты не прошли validation")
            export(folder, identity, (random_docs, balanced_docs), report, size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("folder", type=Path)
    parser.add_argument("corpus200_documents", type=Path)
    parser.add_argument("corpus200_manifest", type=Path)
    parser.add_argument("--conf", required=True, type=json.loads)
    parser.add_argument("--as-of", required=True, type=date.fromisoformat)
    args = parser.parse_args()
    if args.as_of > datetime.now(timezone.utc).date():
        parser.error("--as-of не может быть будущей датой")
    run(args.stage, args.folder, configuration(args.conf, args.as_of),
        args.corpus200_documents, args.corpus200_manifest)


if __name__ == "__main__":
    main()
