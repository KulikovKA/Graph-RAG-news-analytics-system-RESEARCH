"""Проверка происхождения и индексы архивных результатов."""

from dataclasses import dataclass, field
import json

from calibration import comp_ret_010 as old
from calibration import comp_ret_010_protocol as p
from calibration import comp_ret_010_retrieval as ret
from calibration.comp_ret_010_translation import Terminology, request_key, retry_prompt
from calibration.comp_ret_010b_policy import POLICIES, admission, choose, correction
from calibration.interactions.publication import source_file
from calibration.ofat_report import sealed


ROOT = p.ROOT
SOURCE = p.OUTPUT
OUTPUT = ROOT / "artifacts/comparison/COMP-RET-010B-VALIDATION-POLICY"
RELEASE = ROOT / "reports/retrieval/comp-ret-010-translation-quality/completed-v1"
PUBLICATION_HASH = "5cefd07db66be9f9c15689b581692443a967006bc72ad292540fdde1b1a14a37"
MODES = tuple(POLICIES)


@dataclass
class Archive:
    pairs: list
    meta: dict
    profiles: tuple
    manifest: dict
    provenance: dict
    translations: dict
    retry: dict
    search: dict
    baseline: dict
    terms: Terminology
    historical_controls: list = field(default_factory=list)


def pin_files(root, files, names):
    for name in names:
        if p.file_hash(source_file(root, name)) != files.get(name):
            raise ValueError(f"Контрольная сумма архива расходится: {name}")


def key_for(qid, text, profile):
    return qid, text, profile.key


def index_saved_search(profiles, translations, observations):
    by_method = {profile.method: profile for profile in profiles}
    out, baseline = {}, {}
    for row in observations:
        qid, mode, method = (row[k] for k in ("question_id", "mode", "method"))
        profile = by_method[method]
        text = translations[qid, mode]["translated_en"]
        allowed = text is not None
        if (row["accepted"] != allowed or row["profile_key"] != profile.key
                or row["retrieval_input_sha256"] != (p.digest(text) if allowed else None)
                or any(not 0 <= row[k] <= 1 for k in ret.QUALITY)
                or (not allowed and any(row[k] for k in ret.QUALITY))
                or row["status"] != ("ok" if allowed else "translation_failed")):
            raise ValueError(f"Несовместимое архивное наблюдение: {qid}, {mode}, {method}")
        if mode in ("A0", "A1"):
            baseline[qid, mode, method] = row
        if allowed:
            key = key_for(qid, text, profile)
            existing = out.setdefault(key, row)
            if any(row[k] != existing[k] for k in ret.QUALITY):
                raise ValueError(f"Разные архивные метрики одного запроса: {qid}, {method}")
    return out, baseline


def load(args):
    if p.file_hash(RELEASE / "publication.json") != PUBLICATION_HASH:
        raise ValueError("Изменился закреплённый реестр публикации COMP-RET-010")
    release = json.loads((RELEASE / "publication.json").read_bytes())
    pin_files(RELEASE, release["files_sha256"],
              ("manifest.json", "complete.json", "per_question_metrics.csv", "retrieval_metrics.csv"))
    source = args.archive_010
    manifest = sealed(source_file(source, "manifest.json"))
    complete = sealed(source_file(source, "complete.json"))
    signature = p.digest(manifest)
    if (signature != release["source_manifest_sha256"] or signature != complete["signature"]
            or p.digest(complete) != release["source_complete_sha256"] or manifest["schema"] != "comp-ret-010-v1"):
        raise ValueError("Локальный прогон COMP-RET-010 расходится с опубликованным")
    report_file = source_file(source, "report_manifest.json")
    report = json.loads(report_file.read_bytes())
    if (p.file_hash(report_file) != complete["report_manifest_sha256"]
            or p.file_hash(report_file) != release["source_report_manifest_sha256"]
            or release["actual"] != report["actual"] or report["expected"] != manifest["expected"]):
        raise ValueError("Повреждён манифест отчёта COMP-RET-010")
    pin_files(source, report["files_sha256"], ("translations.jsonl", "per_question_metrics.csv"))
    pairs, dataset = p.core.dataset(args.questions_file)
    profiles = tuple(old.load_frozen_profiles())
    old_manifest, meta, files = p.read_public(pairs, profiles)
    archive009 = p.archived_translations(args.archive, pairs, old_manifest)
    if (manifest["profiles"] != [item.record() for item in profiles]
            or manifest["questions_sha256"] != p.file_hash(args.questions_file)
            or manifest["dataset"] != dataset or manifest["split_sha256"] != p.file_hash(p.SPLIT)
            or manifest["artifacts"] != files or manifest["archive_signature"] != old_manifest["source_manifest_sha256"]
            or manifest["models"] != p.model_settings(old_manifest)
            or any(value != old_manifest["configuration"][name] for name, value in manifest["transport"].items())):
        raise ValueError("Снимок входов, профиль, модель или протокол COMP-RET-010 расходятся с FROZEN")
    for name, checksum in manifest["code"].items():
        if p.file_hash(ROOT / "scripts/calibration" / name) != checksum:
            raise ValueError(f"Исторический код COMP-RET-010 изменён: {name}")
    terms = Terminology(manifest["config"]["terminology"], manifest["config"]["validator"]["abbreviations"])
    translations = {}
    for row in p.core.jsonl(source / "translations.jsonl"):
        key = (row["question_id"], row["mode"])
        if key in translations or row["configuration_id"] != manifest["configurations"][key[1]]["id"]:
            raise ValueError(f"Повтор или несовместимый перевод: {key}")
        translations[key] = row
    if set(translations) != {(q, m) for q in meta for m in p.MODES} or len(translations) != report["actual"]["translation_records"]:
        raise ValueError("Неполная матрица архивных переводов")
    store = p.Checkpoints(source / "checkpoints", signature)
    retry = {}
    for qid, question in ((x["question_id"], x["question_ru"]) for x in pairs):
        frozen = old.from_archive(archive009[qid, p.SMALL])
        initial = translations[qid, "A1"]["attempts"][0]
        for mode in ("A0", "A1", "A3", "A4"):
            row = translations[qid, mode]
            if (row["question_ru"] != question or {k: v for k, v in row.items() if k != "en_reference_e5_cosine"}
                    != store.get("translation", (qid, mode))):
                raise ValueError(f"Экспорт перевода расходится с checkpoint: {qid}, {mode}")
        if any(initial[k] != value or translations[qid, "A0"]["attempts"][0][k] != value for k, value in frozen.items()):
            raise ValueError(f"Первый ответ отличается от COMP-RET-009: {qid}")
        for mode in ("A3", "A4"):
            row = translations[qid, mode]
            attempts = row["attempts"]
            if len(attempts) != 1 + row["retry_count"] or len(attempts) > 2:
                raise ValueError(f"Некорректное число архивных попыток: {qid}, {mode}")
            if not row["initial_hints"] and attempts[0] != initial:
                raise ValueError(f"Первый ответ retry отличается при том же prompt: {qid}, {mode}")
            if len(attempts) == 1:
                continue
            repaired = retry_prompt(question, attempts[0]["validation"], row["initial_hints"], terms)
            if repaired is None:
                raise ValueError(f"Отсутствует архивный prompt повторной попытки: {qid}, {mode}")
            expected = request_key(manifest["models"][p.SMALL], manifest["transport"], repaired[0])
            actual = attempts[1]
            raw = store.get("generation", (expected,))
            if (expected != actual["request_id"] or raw != {k: v for k, v in actual.items() if k != "validation"}
                    or retry.setdefault(expected, actual) != actual):
                raise ValueError(f"Checkpoint повторного ответа не соответствует prompt: {qid}, {mode}")
    observations = []
    published_rows = p.read_csv(RELEASE / "per_question_metrics.csv")
    for public in published_rows:
        key = tuple(public[k] for k in ("question_id", "mode", "method"))
        row = store.get("retrieval", key)
        if (row is None or key != tuple(row[k] for k in ("question_id", "mode", "method"))
                or any(float(public[k]) != row[k] for k in ret.QUALITY)):
            raise ValueError(f"Архив retrieval расходится с опубликованным: {key}")
        observations.append(row)
    expected_cells = {(q, m, item.method) for q in meta for m in p.MODES for item in profiles}
    keys = {(r["question_id"], r["mode"], r["method"]) for r in observations}
    if (keys != expected_cells or len(observations) != len(expected_cells)
            or len(observations) != report["actual"]["retrieval_observations"]):
        raise ValueError("Неполная матрица архивного retrieval")
    search, baseline = index_saved_search(profiles, translations, observations)
    previous_search = ret.published(pairs, profiles)
    for (qid, mode), row in archive009.items():
        text = row["translated_en"]
        if text is not None:
            for item in profiles:
                value = previous_search[qid, mode, item.method]
                if value["status"] != "ok":
                    raise ValueError(f"Архив COMP-RET-009 расходится с текстом: {qid}, {mode}")
                search.setdefault(key_for(qid, text, item), dict(value, retrieval_input_sha256=p.digest(text)))
    frozen = json.loads(p.REGISTRY.read_bytes())
    provenance = dict(source_010_signature=signature, source_010_report_sha256=p.file_hash(report_file),
                      publication_sha256=PUBLICATION_HASH, source_009_signature=manifest["archive_signature"],
                      profile_registry_sha256=old_manifest["registry_sha256"], questions_sha256=manifest["questions_sha256"],
                      split_sha256=manifest["split_sha256"], retrieval_version=frozen["versions"]["retrieval"],
                      evaluator_version=frozen["versions"]["evaluator"], frozen_corpus=frozen["provenance"])
    control_rows = [r for r in p.read_csv(RELEASE / "retrieval_metrics.csv")
                    if r["mode"] in (p.LARGE_V1, p.core.EN)]
    return Archive(pairs, meta, profiles, manifest, provenance, translations, retry, search, baseline, terms,
                   control_rows)


def initial_for(archive, qid, mode, diagnostic=None):
    a0 = archive.translations[qid, "A0"]
    a1 = archive.translations[qid, "A1"]
    first = a0["attempts"][0] if mode == "P0" else a1["attempts"][0]
    return first if diagnostic is None else dict(first, validation=diagnostic)


def planned(archive, qid, mode, question, diagnostic=None):
    first = initial_for(archive, qid, mode, diagnostic)
    v1 = archive.translations[qid, "A0"]["status"]
    content = correction(question, first, archive.terms) if POLICIES[mode][2] else None
    decision = admission(mode, first["validation"], v1=v1, correction=content)
    if decision["action"] != "RETRY":
        return first, v1, decision, None, None
    key = request_key(archive.manifest["models"][p.SMALL], archive.manifest["transport"], content)
    return first, v1, decision, (key, content), archive.retry.get(key)


def dry_plan(archive):
    reused, missing, blocked, requests, excluded = 0, set(), 0, set(), set()
    retry_keys = set()
    unknown_cells = 0
    missing_cells = 0
    for pair in archive.pairs:
        qid, question = (pair[key] for key in ("question_id", "question_ru"))
        for mode in MODES:
            first, v1, decision, work, retry = planned(archive, qid, mode, question)
            if work and retry is None:
                requests.add(work[0])
                unknown_cells += len(archive.profiles)
                continue
            if work:
                retry_keys.add(work[0])
                decision = admission(mode, choose(first, retry)["validation"], v1=v1, attempted=True)
            text = choose(first, retry)["raw_translation"].strip() if decision["action"] != "BLOCK" else None
            if mode in ("P0", "P1", "P4", "P6"):
                base = "A1" if mode == "P1" else "A0"
                if text != archive.translations[qid, base]["translated_en"]:
                    raise ValueError(f"План изменил допуск или текст контрольного режима: {qid}, {mode}")
            if decision["action"] == "BLOCK":
                blocked += len(archive.profiles)
                continue
            was_searched = False
            for profile in archive.profiles:
                key = key_for(qid, text, profile)
                if key in archive.search:
                    was_searched = True
                    reused += 1
                else:
                    missing.add(key)
                    missing_cells += 1
            if not was_searched:
                excluded.add((qid, text))
    return dict(questions=len(archive.pairs), policies=list(MODES), archive_initial_translations=len(archive.pairs),
                archive_retry_candidates=len(archive.retry), reused_retry_requests=len(retry_keys),
                maximum_new_generations=len(requests), reused_retrieval_observations=reused,
                previously_excluded_query_texts=len(excluded), blocked_observations=blocked,
                known_new_retrieval_evaluations=len(missing), new_search_policy_observations=missing_cells,
                evaluations_conditional_on_new_retry=unknown_cells,
                retrieval_observations=len(archive.pairs) * len(MODES) * len(archive.profiles))
