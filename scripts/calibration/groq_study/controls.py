"""Подтверждённое повторное использование трёх контролей COMP-RET-007."""

import csv
import json

from calibration.interactions.cache import file_hash
from calibration.ofat_report import sealed
from calibration.retrieval_profiles import REGISTRY
from calibration.translation_study.core import DATA, EN, LOCK, MT, ROOT, jsonl
from comp_ret_004_evaluation import QUALITY


SOURCE_COMMIT = "5dd5d96a956cda686c31bfd7e79a714e2e8cfbdb"
SOURCE = ROOT / "reports/retrieval/comp-ret-007-translation-corpus200-hop-extension-v1"
PUBLICATION_HASH = "d3114517c26fe973f26274ba2a1edc9c5d6963dfd1e78da2e11679f94cf3f00a"
MARIAN_2 = "MARIAN_BEAMS_2"
MARIAN_4 = "MARIAN_BEAMS_4"
BASELINES = (EN, MARIAN_2, MARIAN_4)
METRICS = (*QUALITY, "document_recall", "all_required_documents", "candidate_recall", "tokens", "documents",
           "latency_seconds", "retrieval_with_packing_seconds")
DIAGNOSTICS = ("mentions","seeds","returned_paths","linked_entities","nodes_read","edges_read",
               "applied_seeds","candidates_examined","candidate_documents","linking_candidates","merged_seeds",
               "selected_vertices","selected_edges","evidence_cache_hits","evidence_cache_misses")


def load(pairs, profiles, source=SOURCE):
    if file_hash(source/"publication.json") != PUBLICATION_HASH:
        raise ValueError("Манифест публикации COMP-RET-007 отличается от закреплённого")
    publication = json.loads((source / "publication.json").read_bytes())
    expected_qids = {p["question_id"] for p in pairs}
    expected = {p.method: p.key for p in profiles}
    registry = json.loads(REGISTRY.read_bytes())
    manifests, metrics, translations = {}, [], {}
    for experiment, name, modes in (
        ("EXP-16", "exp_16_language_impact", {EN: EN}),
        ("EXP-17", "exp_17_translator_beams", {"RU_TRANSLATED_BEAMS_2": MARIAN_2, MT: MARIAN_4}),
    ):
        folder = source/name
        files = ("manifest.json", "complete.json", "per_question_metrics.csv", "translations.jsonl", "diagnostics.csv", "timings.json")
        for fn in files:
            if publication["files_sha256"].get(f"{name}/{fn}") != file_hash(folder/fn):
                raise ValueError(f"{experiment}: опубликованный файл отличается: {fn}")
        manifest, marker = (sealed(folder/fn) for fn in files[:2])
        provenance = manifest["retrieval_reference"]
        if (manifest["experiment"] != experiment or manifest["estimate"] or manifest["independent_holdout"]
                or manifest["profile_registry_sha256"] != file_hash(REGISTRY)
                or manifest["source_manifest_sha256"] != marker["signature"]
                or {item["method"]:item["key"] for item in manifest["profiles"]} != expected
                or set(manifest["questions"]) != expected_qids
                or manifest["dataset"] != json.loads((DATA/"manifest.json").read_bytes())
                or manifest["translator"] != json.loads(LOCK.read_bytes())
                or provenance["versions"] != registry["versions"] or provenance["provenance"] != registry["provenance"]):
            raise ValueError(f"{experiment}: контроль несовместим с EXP-18")
        seen = set()
        group = []
        with (folder/"per_question_metrics.csv").open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["mode"] not in modes:
                    continue
                mode, qid, method = modes[row["mode"]], row["question_id"], row["method"]
                key = (qid, method, mode)
                if key in seen or qid not in expected_qids or expected.get(method) != row["key"]:
                    raise ValueError("Повтор или расхождение ID контрольного наблюдения")
                seen.add(key)
                numeric = {m: float(row[m]) for m in METRICS if row.get(m)}
                group.append(dict(question_id=qid, method=method, mode=mode, key=row["key"], metrics=numeric,
                                  status=row["status"], error_code=row["error_code"] or None,
                                  diagnostics={}, stages=[], timing={}, evidence_steps=None,
                                  measurement={"published_control": True}))
        if len(seen) != len(expected_qids)*len(expected)*len(modes):
            raise ValueError(f"Неполная матрица {experiment}")
        by_key = {(row["question_id"],row["method"],row["mode"]): row for row in group}
        with (folder/"diagnostics.csv").open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                mode = modes.get(row["mode"])
                if mode is None:
                    continue
                target = by_key[row["question_id"],row["method"],mode]
                for key in DIAGNOSTICS:
                    if row.get(key):
                        target["diagnostics"][key] = int(row[key])
                for key in ("limits_hit","budgets_reached"):
                    if row.get(key):
                        target["diagnostics"][key] = json.loads(row[key])
                if row.get("stage"):
                    target["stages"].append({key: int(row[key]) if row.get(key) else None for key in ("lost","gained")}
                                            | {"stage":row["stage"]})
        metrics.extend(group)
        manifests[experiment] = dict(manifest_sha256=file_hash(folder/"manifest.json"),
                                     metrics_sha256=file_hash(folder/"per_question_metrics.csv"),
                                     diagnostics_sha256=file_hash(folder/"diagnostics.csv"),
                                     timings=json.loads((folder/"timings.json").read_bytes()))
        if experiment == "EXP-17":
            for row in jsonl(folder/"translations.jsonl"):
                if row["num_beams"] in (2,4):
                    mode = MARIAN_2 if row["num_beams"] == 2 else MARIAN_4
                    translations[row["question_id"],mode] = row
            if set(translations) != {(qid,mode) for qid in expected_qids for mode in (MARIAN_2,MARIAN_4)}:
                raise ValueError("Неполные переводы Marian для контролей")
            source_queries = {q["question_id"]:(q["question_ru"],q["question_en"]) for q in pairs}
            if any((row["reference_ru"],row["original_en"]) != source_queries[qid]
                   for (qid,_), row in translations.items()):
                raise ValueError("Опубликованные формулировки Marian отличаются")
    return metrics, translations, dict(commit=SOURCE_COMMIT, publication_sha256=PUBLICATION_HASH, manifests=manifests)
