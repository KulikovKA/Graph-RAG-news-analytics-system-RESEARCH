"""Продолжение неполного Paired на сохранённом снимке OpenAlex."""

import argparse
from collections import Counter
from hashlib import sha256
from heapq import nsmallest
from importlib.metadata import version
import json
import os
from pathlib import Path
from random import Random
from shutil import copyfile
import sys
import time

from filelock import FileLock

from cgraph import corpus500 as monthly
from cgraph import corpus500_paired as paired
from cgraph.common import file_sha256, read_json, sha256 as hex_sha256
from cgraph.ner_v2 import io, openalex


VERSION = "paired-recovery-v2"
LEGACY_CODE = "e52caf89d479634cf944e7889f2d28af50cc6e4c8600b27ae48455c82306f374"
EXTENSION_LIMIT = 1024
TRANSIENT = {"network_error", "http_transient"}


def original_checkpoints(folder, identity, sources):
    saved = paired.checked(folder / "run.json")
    current = identity["sources"]
    if (saved["schema"] != paired.SCHEMA or saved["source_run"] != paired.SOURCE_RUN
            or saved["sources"] != current or saved["config"] != identity["config"]
            or saved["code_sha256"] != (identity["legacy_components"] | {"corpus500_paired.py": LEGACY_CODE})
            or saved["python"] != identity["python"] or saved["dependencies"] != identity["dependencies"]):
        raise ValueError("Исходный запуск несовместим с протоколом восстановления")
    candidate_path = folder / "candidates.json"
    candidates = paired.checked(candidate_path)
    if candidates["refresh_sha256"] != file_sha256(folder / "refresh.json"):
        raise ValueError("Исходный набор ссылок изменился")
    captures = paired.checked(folder / "refresh.json")["captures"]
    for capture in captures:
        if file_sha256(folder / capture["path"]) != capture["sha256"]:
            raise ValueError("Исходный capture изменился")
        paired.checked(folder / capture["path"])
    pool = candidates["order"]
    selection = paired.checked(folder / "selection.json")
    if (selection["candidates_sha256"] != file_sha256(candidate_path)
            or [row["id"] for row in pool] != [row["id"] for row in selection["attempted"]]):
        raise ValueError("Для восстановления нужен проверенный исчерпанный пул")
    accepted, attempted, hashes = [], {}, set()
    by_id = {row["document"]["document_id"]: row for row in sources}
    for row, observed in zip(pool, selection["attempted"], strict=True):
        identifier = row["id"]
        path = folder / "downloads" / f"{identifier}.json"
        result = paired.checked(path)
        if (identifier in attempted or result["id"] != identifier or by_id[identifier]["document"] != row["document"]
                or row["capture"] not in captures
                or result["candidate_sha256"] != hex_sha256(paired.canonical(row))
                or observed["checkpoint_sha256"] != file_sha256(path)):
            raise ValueError("Несовместимый checkpoint загрузки")
        status = result["status"]
        if status == "success":
            expected_path = f"{paired.FULLTEXT}/pdf/{identifier}.pdf"
            if result["path"] != expected_path or paired.validate_pdf(folder / expected_path) != {
                key: result[key] for key in ("bytes", "pages", "sha256")
            }:
                raise ValueError("Нарушена целостность исходного PDF")
            if result["sha256"] in hashes:
                status = "duplicate_pdf"
            else:
                hashes.add(result["sha256"])
                accepted.append(row | {"pdf": result})
        if observed["status"] != status:
            raise ValueError("Расхождение состояния загрузки")
        attempted[identifier] = result
    if accepted != selection["accepted"] or not 0 < len(accepted) < identity["config"]["target"]:
        raise ValueError("Исходный частичный отбор не подтверждён")
    return accepted, attempted


def verified_copy(source, dest, checksum):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        tmp = dest.with_suffix(".copying")
        copyfile(source, tmp)
        if file_sha256(tmp) != checksum:
            raise ValueError("Контрольная сумма копии не совпадает")
        os.replace(tmp, dest)
    if file_sha256(dest) != checksum:
        raise ValueError("Сохранённая копия повреждена")


def import_pdfs(original, folder, accepted):
    pool = []
    copied = set()
    for item in accepted:
        pdf = item["pdf"]
        row = {key: value for key, value in item.items() if key != "pdf"}
        verified_copy(original / pdf["path"], folder / pdf["path"], pdf["sha256"])
        capture = item["capture"]
        if capture["path"] not in copied:
            verified_copy(original / capture["path"], folder / capture["path"], capture["sha256"])
            copied.add(capture["path"])
        path = folder / "downloads" / f"{row['id']}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and paired.checked(path) != pdf:
            raise ValueError("Checkpoint переноса PDF изменился")
        if not path.exists():
            paired.checkpoint(path, pdf)
        pool.append(row)
    return pool


def alternatives(folder, sources, attempted, client):
    if not sources:
        return []
    paired.refresh(folder, sources, client, allow_missing=True)
    by_id = {row["document"]["document_id"]: row for row in sources}
    rows = []
    for capture in paired.checked(folder / "refresh.json")["captures"]:
        path = folder / capture["path"]
        if file_sha256(path) != capture["sha256"]:
            raise ValueError("Изменился capture OpenAlex")
        for work in paired.checked(path)["response"]["results"]:
            identifier = paired.work_id(work["id"])
            source = by_id[identifier]
            if paired.doi(source["document"].get("doi")) != paired.doi(work.get("doi")):
                print(f"PAIRED_SOURCE_REJECTED id={identifier} code=doi_changed", flush=True)
                continue
            historical = attempted.get(identifier, {}).get("attempts", ())
            permanent = {item["url"] for item in historical if not item["events"]
                         or item["events"][-1]["result"] not in TRANSIENT}
            found = [loc for loc in paired.locations(work) if loc["pdf_url"] not in permanent]
            if found and work.get("is_retracted") is False:
                rows.append(source | {"id": identifier, "locations": found,
                                     "capture": capture | {"path": path.relative_to(folder.parent).as_posix()},
                                     "updated_date": work.get("updated_date")})
    return rows


def extension(source, excluded, seed):
    manifest = read_json(source / "manifest.json")
    snapshot, pool = source / "snapshot.json", source / "candidates.jsonl"
    population = source / "population.json"
    for path in (snapshot, pool, population):
        if file_sha256(path) != manifest["files_sha256"][path.name]:
            raise ValueError(f"Файл месячного снимка изменился: {path.name}")
    if (manifest["snapshot_sha256"] != file_sha256(snapshot)
            or manifest["file_sha256"] != file_sha256(pool)):
        raise ValueError("Нарушена привязка замороженного пула")
    with pool.open(encoding="utf-8") as stream:
        eligible = (doc for line in stream if not monthly.keys(doc := json.loads(line)) & excluded)
        ordered = nsmallest(EXTENSION_LIMIT, eligible, key=lambda doc: (
            sha256(f"{seed}\0{doc['document_id']}".encode()).digest(), doc["document_id"]))
    result = []
    for doc in ordered:
        keys = monthly.keys(doc)
        if keys & excluded:
            continue
        excluded.update(keys)
        io.validate_document(doc)
        result.append({"document": doc, "source_corpus": "OpenAlex-November-2026-extension"})
    return result


def selection_progress(folder, selection, candidates):
    failures = Counter()
    for item in selection["attempted"]:
        if item["status"] == "duplicate_pdf":
            failures["duplicate_pdf"] += 1
        elif item["status"] == "failed":
            result = paired.checked(folder / "downloads" / f"{item['id']}.json")
            failures.update({event["result"] for attempt in result["attempts"] for event in attempt["events"]})
    values = {"succeeded": len(selection["accepted"]), "attempted": len(selection["attempted"]),
              "candidates": candidates, "failed": len(selection["attempted"]) - len(selection["accepted"])}
    paired.checkpoint(folder / "recovery_progress.json", values | {
        "failure_reasons": dict(failures), "error_code": "source_unavailable"})
    print(f"PAIRED_PROGRESS {values} failures={dict(failures)}", flush=True)
    return values


def download(folder, pool, config, fetch):
    candidates = folder / "candidates.json"
    paired.checkpoint(candidates, {"order": pool, "domains": paired.distribution(pool)})
    before = time.monotonic()
    values = None
    try:
        paired.download(folder, config, fetch)
    except ValueError as exc:
        if not str(exc).startswith("PDF-кандидаты исчерпаны:"):
            raise
    finally:
        path = folder / "timings.json"
        timings = paired.checked(path) if path.exists() else {}
        timings["download_pdfs"] = timings.get("download_pdfs", 0) + time.monotonic() - before
        paired.checkpoint(path, timings)
        path = folder / "selection.json"
        if path.exists():
            selection = paired.checked(path)
            if selection["candidates_sha256"] == file_sha256(candidates):
                values = selection_progress(folder, selection, len(pool))
    if values is None:
        raise ValueError("Нет проверенного checkpoint частичного отбора")
    return values["succeeded"] == config["target"]


def run(stage, original, source, pins, conf, baseline_documents, baseline_manifest, *, client=None,
        fetch=paired.fetch_pdf):
    config = paired.configuration(conf)
    folder = original / VERSION
    source = source / paired.SOURCE_RUN
    if source.resolve() == original.resolve() or source.resolve() in original.resolve().parents:
        raise ValueError("Каталог восстановления вне источника обязателен")
    source_rows, bindings = paired.source_inputs(source, read_json(pins))
    baseline = monthly.load_baseline(baseline_documents, baseline_manifest)
    baseline_keys = set().union(*(monthly.keys(doc) for doc in baseline))
    source_keys = set().union(*(monthly.keys(row["document"]) for row in source_rows))
    if baseline_keys & source_keys:
        raise ValueError("Исходные корпуса пересекаются с Corpus200")
    root = read_json(source / "manifest.json")
    if root["corpus200_documents_sha256"] != file_sha256(baseline_documents):
        raise ValueError("Corpus200 отличается от использованного при месячном отборе")
    identity = {"schema": paired.SCHEMA, "recovery": VERSION, "config": config, "sources": bindings,
                "legacy_components": {Path(path).name: file_sha256(path) for path in
                                      (io.__file__, openalex.__file__, monthly.__file__, paired.common.__file__)},
                "python": sys.version.split()[0],
                "dependencies": {key: version(key) for key in ("pypdf", "requests", "filelock", "tqdm")},
                "code_sha256": {Path(path).name: file_sha256(path) for path in (__file__, paired.__file__)},
                "baseline_sha256": file_sha256(baseline_documents), "extension_limit": EXTENSION_LIMIT,
                "original": {name: file_sha256(original / name) for name in
                             ("run.json", "refresh.json", "candidates.json", "selection.json")},
                "preserved_prefix": [row["id"] for row in paired.checked(original / "selection.json")["accepted"]]}
    folder.mkdir(parents=True, exist_ok=True)
    with FileLock(str(original / ".lock"), timeout=0):
        run_path = folder / "run.json"
        if run_path.exists() and paired.checked(run_path) != identity:
            raise ValueError("Версия протокола восстановления или исходные файлы изменились")
        if (folder / "manifest.json").exists():
            return paired.verify(folder, identity)
        if stage == "export_pairs":
            paired.export(folder, identity)
            return paired.verify(folder, identity)
        if stage != "download_pdfs":
            raise ValueError("Нет проверенного манифеста восстановления")
        accepted, attempted = original_checkpoints(original, identity, source_rows)
        if not run_path.exists():
            paired.checkpoint(run_path, identity)
        pool = import_pdfs(original, folder, accepted)
        progress = folder / "recovery_progress.json"
        if not progress.exists():
            paired.checkpoint(progress, dict(succeeded=len(pool), attempted=len(attempted),
                                             candidates=len(attempted), failed=len(attempted)-len(pool),
                                             failure_reasons={}, error_code="source_unavailable"))
        client = client or openalex.OpenAlexClient()
        completed = {row["id"] for row in pool}
        recover = [row for row in source_rows if row["document"]["document_id"] not in completed]
        retry = alternatives(folder / "original", recover, attempted, client)
        retry.sort(key=lambda row: row["id"])
        Random(config["seed"]).shuffle(retry)
        pool.extend(retry)
        expanded = folder / "extension_plan.json"
        if not expanded.exists() and download(folder, pool, config, fetch):
            return
        if expanded.exists():
            pool.extend(paired.checked(expanded)["order"])
        else:
            extend = extension(source, baseline_keys | source_keys, config["seed"])
            eligible = alternatives(folder / "extension", extend, {}, client)
            by_id = {row["id"]: row for row in eligible}
            ordered = [by_id[doc["document"]["document_id"]] for doc in extend
                       if doc["document"]["document_id"] in by_id]
            paired.checkpoint(expanded, {"order": ordered, "screened": len(extend),
                                         "snapshot_sha256": root["snapshot_sha256"]})
            pool.extend(ordered)
        if not download(folder, pool, config, fetch):
            paired.checkpoint(progress, paired.checked(progress) | {"error_code": "paired_pdf_shortfall"})
            raise ValueError("paired_pdf_shortfall")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("download_pdfs", "export_pairs", "verify_pairs"))
    for name in ("folder", "source", "pins", "baseline_documents", "baseline_manifest"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--conf", type=json.loads, required=True)
    args = parser.parse_args()
    run(args.stage, args.folder, args.source, args.pins, args.conf, args.baseline_documents, args.baseline_manifest)


if __name__ == "__main__":
    main()
