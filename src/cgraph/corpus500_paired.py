"""Изолированное получение парных аннотаций и открытых PDF Corpus500."""

import argparse
import json
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from random import Random
from urllib.parse import urlsplit

import requests
from filelock import FileLock
from pypdf import PdfReader
from tqdm import tqdm

from cgraph import common, corpus500
from cgraph.common import file_sha256, read_json, sha256
from cgraph.corpus500 import CORPORA, DOMAINS, atomic, canonical, domain, save
from cgraph.ner_v2 import io, openalex

SCHEMA = "corpus500-paired-1"
SOURCE_RUN = "6c9c88c39fee9e81d86ec4200fc08b9e0e5e0c647aa58003b6b6b0c94bdbf27c"
STAGES = ("prepare_sources", "refresh_links", "shuffle_candidates", "download_pdfs",
          "export_pairs", "verify_pairs")
ABSTRACT = "Corpus500-Abstract-Paired"
FULLTEXT = "Corpus500-FullText-Paired"
SELECT = "id,doi,updated_date,is_retracted,open_access,best_oa_location,primary_location,locations"
BATCH_SIZE = 50
MAX_BYTES = 50 * 1024 * 1024
MAX_SECONDS = 120
MAX_LOCATIONS = 5
ID = re.compile(r"(?:https://openalex.org/)?(W[0-9]+)")


def now():
    return datetime.now(timezone.utc).isoformat()


def configuration(conf):
    if not isinstance(conf, dict) or conf.keys() - {"smoke", "seed", "workers"}:
        raise ValueError("Разрешены только smoke, seed, workers")
    conf = {"smoke": False, "seed": 5002026, "workers": 2} | conf
    if (type(conf["smoke"]) is not bool or type(conf["seed"]) is not int
            or not 0 <= conf["seed"] < 2**64 or type(conf["workers"]) is not int
            or not 1 <= conf["workers"] <= 4):
        raise ValueError("Неверные smoke/seed/workers")
    return conf | {"target": 5 if conf["smoke"] else 500}


def checkpoint(path, payload):
    save(path, {"payload": payload, "sha256": sha256(canonical(payload))})


def checked(path):
    envelope = read_json(path)
    payload = envelope["payload"]
    if envelope["sha256"] != sha256(canonical(payload)):
        raise ValueError(f"Повреждён checkpoint: {path.name}")
    return payload


def work_id(value):
    match = ID.fullmatch(value or "")
    if not match:
        raise ValueError("Неверный OpenAlex ID")
    return match[1]


def doi(value):
    return re.sub(r"^https?://(?:dx\.)?doi.org/", "", (value or "").strip().lower())


def source_inputs(source, pins):
    root = read_json(source / "manifest.json")
    documents, bindings, seen, dois = [], {}, set(), set()
    for corpus, label in zip(CORPORA, ("random", "balanced")):
        folder = source / corpus
        manifest_path = folder / "manifest.json"
        manifest_hash = file_sha256(manifest_path)
        manifest = read_json(manifest_path)
        files = {name: file_sha256(folder / name)
                 for name in ("documents.jsonl", "openalex_metadata.jsonl")}
        if (root.get("schema") != "corpus500-1" or manifest.get("schema") != "corpus500-1"
                or manifest.get("corpus") != corpus or manifest.get("count") != 500
                or manifest.get("size") != 500 or manifest["files_sha256"] != files
                or pins[label]["manifest_sha256"] != manifest_hash
                or pins[label]["documents_sha256"] != files["documents.jsonl"]
                or root["files_sha256"][f"{corpus}/manifest.json"] != manifest_hash
                or any(root["files_sha256"][f"{corpus}/{name}"] != digest
                       for name, digest in files.items())
                or any(root[key] != manifest[key] for key in
                       ("snapshot_sha256", "config", "corpus200_documents_sha256"))):
            raise ValueError("Источники не соответствуют замороженному экспорту")
        rows = io.read_documents(folder / "documents.jsonl")
        metadata = [json.loads(line) for line in (folder / "openalex_metadata.jsonl")
                    .read_text(encoding="utf-8").splitlines()]
        if len(rows) != 500 or len(metadata) != 500:
            raise ValueError("Каждый исходный корпус должен содержать 500 документов")
        for doc, work in zip(rows, metadata):
            identifier = work_id(doc["document_id"])
            if (identifier != work_id(doc["openalex_id"]) or identifier != work_id(work["id"])
                    or doi(doc.get("doi")) != doi(work.get("doi"))
                    or identifier in seen or (doi(doc.get("doi")) and doi(doc["doi"]) in dois)
                    or domain(doc) not in DOMAINS):
                raise ValueError("Неверная идентичность или пересечение источников")
            seen.add(identifier)
            if doi(doc.get("doi")):
                dois.add(doi(doc["doi"]))
            documents.append({"document": doc, "source_corpus": corpus})
        bindings[corpus] = {"manifest_sha256": manifest_hash, "files_sha256": files}
    return documents, {"root_manifest_sha256": file_sha256(source / "manifest.json"),
                       "snapshot_sha256": root["snapshot_sha256"], "corpora": bindings}


def open_url(value):
    if not isinstance(value, str):
        return False
    try:
        parsed = urlsplit(value)
    except ValueError:
        return False
    return (parsed.scheme in {"http", "https"} and bool(parsed.hostname)
            and not parsed.username and not parsed.password)


def locations(work):
    found, seen = [], set()
    for location in [work.get("best_oa_location"), work.get("primary_location"),
                     *(work.get("locations") or [])]:
        if not isinstance(location, dict):
            continue
        url = location.get("pdf_url")
        if location.get("is_oa") is not True or not open_url(url) or url in seen:
            continue
        seen.add(url)
        found.append({key: location.get(key) for key in
                      ("pdf_url", "landing_page_url", "license", "version", "is_oa", "source")})
    return found


def refresh(folder, sources, client, *, allow_missing=False):
    identifiers = sorted(work_id(row["document"]["document_id"]) for row in sources)
    captures = []
    for start in tqdm(range(0, len(identifiers), BATCH_SIZE), desc="OpenAlex PDF links",
                      unit="batch", file=sys.stdout, mininterval=1):
        batch = identifiers[start:start + BATCH_SIZE]
        path = folder / "openalex" / f"{start // BATCH_SIZE:04d}.json"
        params = {"filter": "openalex_id:" + "|".join(batch),
                  "per_page": BATCH_SIZE, "select": SELECT}
        if path.exists():
            capture = checked(path)
            if capture["ids"] != batch or capture["params"] != params:
                raise ValueError("Изменился пакет OpenAlex")
        else:
            page = client.get("works", params)
            capture = {"ids": batch, "params": params, "captured_at": now(), "response": page}
        rows = capture["response"]["results"]
        returned = [work_id(work["id"]) for work in rows]
        # Неполный ответ нельзя превращать в отрицательное свидетельство о доступности PDF.
        if (len(returned) != len(set(returned)) or not set(returned) <= set(batch)
                or not allow_missing and len(returned) != len(batch)):
            raise ValueError("OpenAlex вернул неполный или повторный пакет ID")
        if not path.exists():
            checkpoint(path, capture)
        record = {"path": path.relative_to(folder).as_posix(), "sha256": file_sha256(path),
                  "captured_at": capture["captured_at"]}
        if allow_missing:
            record["unavailable"] = sorted(set(batch) - set(returned))
        captures.append(record)
    checkpoint(folder / "refresh.json", {"captures": captures, "count": len(identifiers)})


def candidates(folder, sources, config):
    refresh_report = checked(folder / "refresh.json")
    by_id = {work_id(row["document"]["document_id"]): row for row in sources}
    pool, rejected = [], Counter()
    for capture in refresh_report["captures"]:
        path = folder / capture["path"]
        if file_sha256(path) != capture["sha256"]:
            raise ValueError("Изменился capture OpenAlex")
        for work in checked(path)["response"]["results"]:
            identifier = work_id(work["id"])
            source = by_id[identifier]
            if doi(source["document"].get("doi")) != doi(work.get("doi")):
                raise ValueError("DOI OpenAlex изменился относительно источника")
            available = locations(work)
            if work.get("is_retracted") is not False or not available:
                rejected["retracted" if work.get("is_retracted") is not False else "no_oa_pdf"] += 1
                continue
            pool.append(source | {"id": identifier, "locations": available,
                                  "capture": capture, "updated_date": work.get("updated_date")})
    pool.sort(key=lambda row: row["id"])
    if len({row["id"] for row in pool}) != len(pool):
        raise ValueError("Повтор ID в кандидатах")
    Random(config["seed"]).shuffle(pool)
    checkpoint(folder / "candidates.json", {"order": pool, "rejected": dict(rejected),
               "domains": distribution(pool), "refresh_sha256": file_sha256(folder / "refresh.json")})


def distribution(rows):
    counts = Counter(domain(row["document"]) for row in rows)
    return {key: counts[key] for key in DOMAINS}


def validate_pdf(path):
    size = path.stat().st_size
    if not 1 <= size <= MAX_BYTES:
        raise ValueError("pdf_size")
    with path.open("rb") as stream:
        if not stream.read(8).startswith(b"%PDF-"):
            raise ValueError("pdf_header")
        stream.seek(max(0, size - 2048))
        if b"%%EOF" not in stream.read():
            raise ValueError("pdf_eof")
        stream.seek(0)
        reader = PdfReader(stream, strict=True)
        if reader.is_encrypted or not 1 <= len(reader.pages) <= 2000:
            raise ValueError("pdf_encrypted_or_pages")
        for page in reader.pages:
            if page.mediabox.width <= 0 or page.mediabox.height <= 0:
                raise ValueError("pdf_page_size")
        return {"bytes": size, "pages": len(reader.pages), "sha256": file_sha256(path)}


def fetch_pdf(url, path, *, get=requests.get, sleep=time.sleep):
    events = []
    temporary = path.with_suffix(".partial")
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        started = time.monotonic()
        event = {"attempt": attempt + 1, "at": now(), "bytes": 0}
        retry = False
        wait_seconds = 2 ** (attempt + 1)
        try:
            with get(url, stream=True, timeout=(10, 30), headers={
                "User-Agent": "Corpus500-Paired-Research/1.0", "Accept": "application/pdf",
            }) as response:
                event["http_status"] = response.status_code
                event["redirects"] = len(response.history)
                if response.status_code == 429 or response.status_code >= 500:
                    retry = True
                    try:
                        wait_seconds = max(wait_seconds, min(30, float(response.headers.get("Retry-After", "0"))))
                    except ValueError:
                        pass
                    raise ValueError("http_transient")
                if response.status_code != 200:
                    raise ValueError("http_unavailable")
                if not open_url(response.url):
                    raise ValueError("redirect_url")
                if "text/html" in response.headers.get("Content-Type", "").lower():
                    raise ValueError("html_response")
                length = response.headers.get("Content-Length")
                if length and int(length) > MAX_BYTES:
                    raise ValueError("pdf_size")
                with temporary.open("wb") as stream:
                    for chunk in response.iter_content(chunk_size=65536):
                        event["bytes"] += len(chunk)
                        if event["bytes"] > MAX_BYTES:
                            raise ValueError("pdf_size")
                        if time.monotonic() - started > MAX_SECONDS:
                            raise requests.Timeout()
                        stream.write(chunk)
                result = validate_pdf(temporary)
                temporary.replace(path)
                event["result"] = "valid"
                event["seconds"] = time.monotonic() - started
                events.append(event)
                return {"status": "success", "url": url, "final_url": response.url,
                        **result, "events": events}
        except requests.RequestException:
            event["result"], retry = "network_error", True
        except Exception as error:
            # Тексты сетевых исключений и ответы серверов не попадают в логи/манифест.
            event["result"] = str(error) if type(error) is ValueError and str(error) in {
                "http_transient", "http_unavailable", "redirect_url", "html_response", "pdf_size",
                "pdf_header", "pdf_eof", "pdf_encrypted_or_pages", "pdf_page_size",
            } else "invalid_pdf"
        finally:
            temporary.unlink(missing_ok=True)
        event["seconds"] = time.monotonic() - started
        events.append(event)
        if not retry or attempt == 2:
            break
        sleep(wait_seconds)
    return {"status": "failed", "url": url, "events": events}


def download_one(folder, row, fetch=fetch_pdf):
    identifier = row["id"]
    binding = sha256(canonical(row))
    path = folder / FULLTEXT / "pdf" / f"{identifier}.pdf"
    result_path = folder / "downloads" / f"{identifier}.json"
    if result_path.exists():
        result = checked(result_path)
        if result["candidate_sha256"] != binding:
            raise ValueError("Изменился кандидат checkpoint")
        if result["status"] == "success":
            actual = validate_pdf(path)
            if any(actual[key] != result[key] for key in actual):
                raise ValueError("Повреждён сохранённый PDF")
        return result
    attempts = []
    for index, location in enumerate(row["locations"][:MAX_LOCATIONS]):
        attempt_path = folder / "downloads" / identifier / f"{index}.json"
        if attempt_path.exists():
            attempt = checked(attempt_path)
            if attempt["url"] != location["pdf_url"]:
                raise ValueError("Изменился URL checkpoint")
            if attempt["status"] == "success" and validate_pdf(path) != {
                    key: attempt[key] for key in ("bytes", "pages", "sha256")}:
                raise ValueError("Повреждён PDF после URL checkpoint")
        else:
            attempt = fetch(location["pdf_url"], path)
            checkpoint(attempt_path, attempt)
        attempts.append(attempt)
        if attempt["status"] == "success":
            break
    result = {"id": identifier, "candidate_sha256": binding, "status": attempt["status"],
              "attempts": attempts}
    if attempt["status"] == "success":
        result.update({key: attempt[key] for key in ("url", "final_url", "bytes", "pages", "sha256")})
        result.update(location=location, path=path.relative_to(folder).as_posix())
    checkpoint(result_path, result)
    return result


def download(folder, config, fetch=fetch_pdf):
    pool = checked(folder / "candidates.json")["order"]
    accepted, attempted, hashes = [], [], set()
    with ThreadPoolExecutor(max_workers=config["workers"]) as executor, tqdm(
        total=config["target"], desc="Paired valid PDFs", unit="pdf", file=sys.stdout,
        mininterval=1,
    ) as progress:
        cursor = 0
        while cursor < len(pool) and len(accepted) < config["target"]:
            count = min(config["workers"], config["target"] - len(accepted))
            batch = pool[cursor:cursor + count]
            futures = [executor.submit(download_one, folder, row, fetch) for row in batch]
            # Порядок приёма зависит только от перестановки, а не времени HTTP-ответов.
            for row, future in zip(batch, futures):
                result = future.result()
                status = result["status"]
                if status == "success":
                    if result["sha256"] in hashes:
                        status = "duplicate_pdf"
                    else:
                        hashes.add(result["sha256"])
                        accepted.append(row | {"pdf": result})
                        progress.update()
                attempted.append({"id": row["id"], "status": status,
                                  "checkpoint_sha256": file_sha256(folder / "downloads" / f"{row['id']}.json")})
                checkpoint(folder / "selection.json", {"accepted": accepted, "attempted": attempted,
                           "candidates_sha256": file_sha256(folder / "candidates.json")})
                progress.set_postfix(attempted=len(attempted), failed=len(attempted) - len(accepted))
            cursor += len(batch)
    if len(accepted) != config["target"]:
        raise ValueError(f"PDF-кандидаты исчерпаны: принято {len(accepted)} из {config['target']}")


def selected(folder, config):
    selection = checked(folder / "selection.json")
    if selection["candidates_sha256"] != file_sha256(folder / "candidates.json"):
        raise ValueError("Изменился порядок кандидатов")
    pool = checked(folder / "candidates.json")["order"]
    accepted, hashes = [], set()
    for row, observed in zip(pool, selection["attempted"]):
        path = folder / "downloads" / f"{row['id']}.json"
        result = checked(path)
        if observed["id"] != row["id"] or observed["checkpoint_sha256"] != file_sha256(path):
            raise ValueError("Нарушен префикс перестановки")
        status = result["status"]
        if status == "success":
            if result["sha256"] in hashes:
                status = "duplicate_pdf"
            else:
                hashes.add(result["sha256"])
                if validate_pdf(folder / result["path"]) != {
                        key: result[key] for key in ("bytes", "pages", "sha256")}:
                    raise ValueError("Изменился выбранный PDF")
                accepted.append(row | {"pdf": result})
        if status != observed["status"]:
            raise ValueError("Неверный статус отбора")
    if (len(selection["attempted"]) > len(pool) or len(accepted) != config["target"]
            or accepted != selection["accepted"] or len({row["id"] for row in accepted}) != len(accepted)):
        raise ValueError("Неверная парная выборка")
    return selection


def export(folder, identity):
    config = identity["config"]
    selection = selected(folder, config)
    rows = selection["accepted"]
    abstracts, fulltexts, order = [], [], []
    for position, row in enumerate(rows, 1):
        doc, pdf = row["document"], row["pdf"]
        abstracts.append(doc)
        entry = {"position": position, "document_id": row["id"], "openalex_id": doc["openalex_id"],
                 "doi": doc.get("doi"), "source_corpus": row["source_corpus"],
                 "domain": domain(doc), "abstract_sha256": doc["text_sha256"],
                 "url": pdf["url"], "final_url": pdf["final_url"], "license": pdf["location"]["license"],
                 "oa_location": pdf["location"], "pdf_path": pdf["path"], "pdf_sha256": pdf["sha256"],
                 "pdf_bytes": pdf["bytes"], "pdf_pages": pdf["pages"], "capture": row["capture"]}
        order.append(entry)
        fulltexts.append(entry)
    files = {}
    for corpus, docs in ((ABSTRACT, abstracts), (FULLTEXT, fulltexts)):
        path = folder / corpus / "documents.jsonl"
        io.write_jsonl(path, docs)
        files[path.relative_to(folder).as_posix()] = file_sha256(path)
        manifest = {"schema": SCHEMA, "corpus": corpus, "count": len(rows),
                    "seed": config["seed"], "smoke": config["smoke"], "order": order,
                    "domains": distribution(rows), "documents_sha256": file_sha256(path)}
        save(folder / corpus / "manifest.json", manifest)
        files[f"{corpus}/manifest.json"] = file_sha256(folder / corpus / "manifest.json")
    attempts = [checked(folder / "downloads" / f"{r['id']}.json") for r in selection["attempted"]]
    events = [event for result in attempts for attempt in result["attempts"] for event in attempt["events"]]
    pool = checked(folder / "candidates.json")["order"]
    stats = {"source_count": 1000, "candidates": len(pool), "attempted": len(attempts),
             "succeeded": len(rows), "failed": len(attempts) - len(rows),
             "http_attempts": len(events), "retries": sum(event["attempt"] > 1 for event in events),
             "bytes_received": sum(event["bytes"] for event in events),
             "pdf_bytes": sum(row["pdf"]["bytes"] for row in rows),
             "success_rate": len(rows) / len(attempts),
             "failure_reasons": dict(Counter(event["result"] for event in events if event["result"] != "valid")),
             "licenses": dict(Counter(row["pdf"]["location"]["license"] or "unknown" for row in rows))}
    if "recovery" in identity:
        plan = folder / "extension_plan.json"
        screened = checked(plan)["screened"] if plan.exists() else 0
        stats.update(source_count=1000 + screened, extension_screened=screened,
                     preserved_prefix=len(identity["preserved_prefix"]))
    files.update({row["pdf"]["path"]: row["pdf"]["sha256"] for row in rows})
    for path in sorted(folder.glob("**/openalex/*.json")) + sorted(folder.glob("downloads/**/*.json")):
        files[path.relative_to(folder).as_posix()] = file_sha256(path)
    for name in ("run.json", "refresh.json", "candidates.json", "selection.json"):
        if name != "refresh.json" or "recovery" not in identity:
            files[name] = file_sha256(folder / name)
    for name in ("original/refresh.json", "extension/refresh.json", "extension_plan.json",
                 "recovery_progress.json"):
        if (folder / name).is_file():
            files[name] = file_sha256(folder / name)
    durations = checked(folder / "timings.json")
    save(folder / "manifest.json", {"schema": SCHEMA, "status": "complete", "identity": identity,
         "count": len(rows), "corpora": [ABSTRACT, FULLTEXT], "order": order,
         "statistics": stats, "domains": distribution(rows), "candidate_domains": distribution(pool),
         "domain_shares": {key: value / len(rows) for key, value in distribution(rows).items()},
         "stage_seconds": durations, "files_sha256": files,
         "selection_bias": ("Fixed original prefix then recovered and extension OA works; no downstream quality claim"
                            if "recovery" in identity else
                            "OA availability and source Random+Balanced union; no downstream quality claim")})


def verify(folder, identity):
    manifest = read_json(folder / "manifest.json")
    if (manifest["identity"] != identity or manifest["count"] != identity["config"]["target"]
            or manifest["status"] != "complete"):
        raise ValueError("Манифест принадлежит другому запуску")
    for name, digest in manifest["files_sha256"].items():
        if file_sha256(folder / name) != digest:
            raise ValueError(f"Неверная контрольная сумма: {name}")
    rows = selected(folder, identity["config"])["accepted"]
    prefix = identity.get("preserved_prefix", [])
    if [row["id"] for row in rows[:len(prefix)]] != prefix:
        raise ValueError("Исходный префикс PDF изменился")
    abstracts = io.read_documents(folder / ABSTRACT / "documents.jsonl")
    fulltexts = [json.loads(line) for line in (folder / FULLTEXT / "documents.jsonl")
                 .read_text(encoding="utf-8").splitlines()]
    if ([row["document"] for row in rows] != abstracts or manifest["order"] != fulltexts
            or [doc["document_id"] for doc in abstracts] != [doc["document_id"] for doc in fulltexts]
            or [row["position"] for row in fulltexts] != list(range(1, len(rows) + 1))):
        raise ValueError("Нарушена парность ID/порядка/исходного текста")
    return manifest


def run(stage, folder, source_root, pins_path, conf, *, client=None, fetch=fetch_pdf):
    config = configuration(conf)
    pins = read_json(pins_path)
    if pins["run"] != SOURCE_RUN:
        raise ValueError("Разрешён только существующий исходный run")
    source = source_root / SOURCE_RUN
    folder = folder.resolve()
    if (folder == source_root.resolve() or (source_root.resolve() in folder.parents
            and (source_root.resolve() / "paired") not in folder.parents)):
        raise ValueError("Выход должен быть изолирован от исходного корпуса")
    folder.mkdir(parents=True, exist_ok=True)
    with FileLock(str(folder / ".lock"), timeout=0):
        started = time.monotonic()
        sources, bindings = source_inputs(source, pins)
        identity = {"schema": SCHEMA, "source_run": SOURCE_RUN, "sources": bindings, "config": config,
                    "python": sys.version.split()[0], "dependencies": {key: version(key) for key in
                        ("pypdf", "requests", "filelock", "tqdm")},
                    "code_sha256": {Path(path).name: file_sha256(path) for path in
                        (__file__, io.__file__, openalex.__file__, corpus500.__file__, common.__file__)},
                    "limits": {"max_pdf_bytes": MAX_BYTES, "attempt_seconds": MAX_SECONDS,
                               "max_locations": MAX_LOCATIONS, "http_retries": 2, "batch_size": BATCH_SIZE}}
        if stage == "prepare_sources" and not (folder / "run.json").exists():
            checkpoint(folder / "run.json", identity)
        saved = checked(folder / "run.json")
        legacy = identity | {"code_sha256": identity["code_sha256"] | {
            "corpus500_paired.py": "e52caf89d479634cf944e7889f2d28af50cc6e4c8600b27ae48455c82306f374"}}
        if saved == legacy and (folder / "manifest.json").exists():
            identity = legacy
        if saved != identity:
            raise ValueError("Изменились версия кода, конфигурация или исходные файлы")
        if (folder / "manifest.json").exists():
            verify(folder, identity)
            print(f"PASS immutable replay stage={stage} count={config['target']}", flush=True)
            return
        print(f"ПРЕДУПРЕЖДЕНИЕ: {stage.upper()} TARGET={config['target']} WORKERS={config['workers']}", flush=True)
        if stage == "prepare_sources":
            pass
        elif stage == "refresh_links":
            refresh(folder, sources, client or openalex.OpenAlexClient())
        elif stage == "shuffle_candidates":
            candidates(folder, sources, config)
        elif stage == "download_pdfs":
            download(folder, config, fetch)
        elif stage == "export_pairs":
            export(folder, identity)
            verify(folder, identity)
            return
        elif stage == "verify_pairs":
            raise ValueError("Нет завершённого manifest.json")
        else:
            raise ValueError("Неизвестный этап")
        timings_path = folder / "timings.json"
        timings = checked(timings_path) if timings_path.exists() else {}
        timings[stage] = timings.get(stage, 0) + time.monotonic() - started
        checkpoint(timings_path, timings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("folder", type=Path)
    parser.add_argument("source_root", type=Path)
    parser.add_argument("pins", type=Path)
    parser.add_argument("--conf", required=True, type=json.loads)
    args = parser.parse_args()
    run(args.stage, args.folder, args.source_root, args.pins, args.conf)


if __name__ == "__main__":
    main()
