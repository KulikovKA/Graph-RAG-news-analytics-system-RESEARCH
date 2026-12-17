"""Подготовка абляции допуска на сохранённых переводах."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import json
import math
from pathlib import Path
import re
import sys
from threading import Event
from time import perf_counter

import _entry  # noqa: F401
from filelock import FileLock
from tqdm import tqdm

from calibration import comp_ret_010_protocol as p
from calibration import comp_ret_010_retrieval as ret
from calibration import comp_ret_010b as previous
from calibration import comp_ret_010b_archive as history
from calibration import comp_ret_010c_report as report_c
from calibration.exp_19_hymt3_translation import seal, write_once
from calibration.hymt3_local import SPECIAL
from calibration.ofat_evaluate import QuestionRun
from calibration.ofat_report import save_json, sealed
from calibration import ofat_runner
from calibration.translation_study.runner import evidence_steps, failed_row


OUTPUT = p.ROOT / "artifacts/comparison/COMP-RET-010C-VALIDATOR-ABLATION"
MODES = ("C0", "C1", "C2")
SCHEMA = "comp-ret-010c-v1"
PUBLIC_010B = p.ROOT / "reports/retrieval/comp-ret-010b-validation-policy/completed-v1"
PUBLICATION_HASH = "cdfbb8f769bcbacef221f9ca3c94af7760bf3830ea202a774967580a9d33369c"


def technical(attempt):
    text = attempt.get("raw_translation")
    if not isinstance(text, str) or not text.strip():
        return "EMPTY_OR_INVALID"
    if attempt.get("finish_reason") not in (None, "stop"):
        return "INCOMPLETE"
    if SPECIAL.search(text):
        return "SPECIAL_TOKENS"
    if re.match(r"(?i)\s*(?:```|(?:english )?translation\s*:)", text) or re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", text):
        return "INVALID_STRUCTURE"
    # Отдельные символы в формулах и идентификаторах не определяют язык ответа.
    words = re.findall(r"[^\W\d_]{2,}", text)
    if len(words) >= 3 and sum(bool(re.fullmatch(r"[А-Яа-яЁё]+", word)) for word in words) / len(words) > 0.6:
        return "OFF_TARGET"
    return None


def decision(mode, original):
    attempts = original.get("attempts") or []
    candidate = attempts[0] if attempts and isinstance(attempts[0], dict) else {}
    text = candidate.get("raw_translation")
    valid = isinstance(text, str) and bool(text.strip())
    if mode == "C0":
        text = original["translated_en"]
        valid = original["status"] == "PASS"
        if valid != (isinstance(text, str) and bool(text.strip())) or (valid and not candidate.get("raw_translation")):
            raise ValueError("Архивное решение V1 расходится с переводом")
        reason = "V1_" + original["status"]
    elif mode == "C1":
        reason = "PRESENT" if valid else "EMPTY_OR_INVALID"
    elif mode == "C2":
        reason = technical(candidate)
        valid = reason is None
        reason = reason or "TECHNICAL_PASS"
    else:
        raise ValueError(f"Неизвестный режим: {mode}")
    return dict(accepted=valid, reason=reason, text=text if valid else None)


def load_010b(archive):
    folder = history.OUTPUT
    complete = sealed(folder / "complete.json")
    manifest = sealed(folder / "manifest.json")
    if complete["signature"] != p.digest(manifest):
        raise ValueError("Манифест COMP-RET-010B повреждён")
    if p.file_hash(PUBLIC_010B / "publication.json") != PUBLICATION_HASH:
        raise ValueError("Изменился реестр публикации COMP-RET-010B")
    release = json.loads((PUBLIC_010B / "publication.json").read_bytes())
    history.pin_files(folder, release["files_sha256"], ("complete.json", "report_manifest.json", "policies.jsonl"))
    history.pin_files(PUBLIC_010B, release["files_sha256"], ("per_question_metrics.csv",))
    if (p.file_hash(folder / "report_manifest.json") != complete["report_manifest_sha256"]
            or manifest["provenance"] != archive.provenance
            or manifest["profiles"] != [v.record() for v in archive.profiles]):
        raise ValueError("Протокол COMP-RET-010B отличается")
    store = p.Checkpoints(folder / "checkpoints", complete["signature"])
    policies = {(r["question_id"], r["mode"]): r for r in p.core.jsonl(folder / "policies.jsonl")}
    published = {(r["question_id"], r["mode"], r["method"]): r
                 for r in p.read_csv(PUBLIC_010B / "per_question_metrics.csv")}
    for qid in archive.meta:
        for mode in history.MODES:
            policy = store.get("policy", (qid, mode))
            if policy != policies[qid, mode]:
                raise ValueError(f"Решение расходится с опубликованным COMP-RET-010B: {qid}, {mode}")
            text = policy["translated_en"]
            if mode == "P0" and text != archive.translations[qid, "A0"]["translated_en"]:
                raise ValueError(f"P0 отличается от A0: {qid}")
            for profile in archive.profiles:
                key = qid, mode, profile.method
                row = store.get("retrieval", key)
                if (row is None or tuple(row[k] for k in ("question_id", "mode", "method")) != key
                        or row["accepted"] != (text is not None) or row["profile_key"] != profile.key
                        or row["status"] != ("ok" if text is not None else "translation_failed")
                        or row["retrieval_input_sha256"] != (p.digest(text) if text is not None else None)
                        or any(row[k] != float(published[key][k]) for k in ret.QUALITY)):
                    raise ValueError(f"Некорректный архивный поиск: {qid}, {mode}")
                if mode == "P0" and any(row[k] != archive.baseline[qid, "A0", profile.method][k] for k in ret.QUALITY):
                    raise ValueError(f"Метрики P0 отличаются от A0: {key}")
                if text is not None:
                    lookup = history.key_for(qid, text, profile)
                    existing = archive.search.setdefault(lookup, dict(row, archive_source="COMP-RET-010B"))
                    if any(row[k] != existing[k] for k in ret.QUALITY):
                        raise ValueError(f"Разные архивные метрики одного запроса: {key}")
    return complete["signature"]


def cells(archive):
    for qid, original in ((q, archive.translations[q, "A0"]) for q in archive.meta):
        for mode in MODES:
            text = decision(mode, original)["text"]
            for profile in archive.profiles:
                yield (qid, mode, profile.method), history.key_for(qid, text, profile) if text is not None else None


def plan(archive):
    missing, reused, blocked = set(), 0, 0
    for _, lookup in cells(archive):
        if lookup is None:
            blocked += 1
        elif lookup in archive.search:
            reused += 1
        else:
            missing.add(lookup)
    return dict(questions=len(archive.meta), original_translations=len(archive.meta),
                v1_rejected=sum(archive.translations[q, "A0"]["status"] != "PASS" for q in archive.meta),
                logical_observations=len(archive.meta) * len(MODES) * len(archive.profiles),
                archived_observations=reused, blocked_observations=blocked,
                unique_missing_profile_keys=len(missing), generations=0)


async def one_question(qid, archive, store, gold, runtime, version, guard, bar):
    original = archive.translations[qid, "A0"]
    engines = {}
    for mode in MODES:
        start = perf_counter()
        selected = decision(mode, original)
        elapsed = None if mode == "C0" else perf_counter() - start
        text = selected["text"]
        for profile in archive.profiles:
            guard()
            key = qid, mode, profile.method
            if store.get("retrieval", key) is not None:
                bar.update()
                continue
            if text is None:
                row = ret.compact(failed_row({"question_id": qid}, profile, selected["reason"],
                                             "translation_failed"), None)
                origin = "blocked"
            else:
                lookup = history.key_for(qid, text, profile)
                row = archive.search.get(lookup)
                if row is not None:
                    origin = "archive"
                elif (row := store.get("search", lookup)) is not None:
                    owner = tuple(row["evaluation_owner"])
                    origin = "evaluated" if key == owner else "checkpoint"
                else:
                    if text not in engines:
                        engines[text] = QuestionRun(runtime, dict(gold, question=text), version)
                    start_search = perf_counter()
                    result = await engines[text].evaluate(profile)
                    wall = perf_counter() - start_search
                    steps = evidence_steps(runtime, result.get("context_key"), gold)
                    row = dict(ret.compact(dict(result, status="ok", error_code=None, evidence_steps=steps), wall),
                               evaluation_owner=list(key))
                    store.put("search", lookup, row)
                    origin = "evaluated"
            if mode == "C0":
                baseline = archive.baseline[qid, "A0", profile.method]
                if any(row[k] != baseline[k] for k in ret.QUALITY) or baseline["accepted"] != selected["accepted"]:
                    raise ValueError(f"C0 отличается от A0: {qid}, {profile.method}")
                row = dict(baseline, archive_source="COMP-RET-010")
            latency = row.get("retrieval_with_packing_seconds")
            generation = original["attempts"][0].get("api_seconds") if original.get("attempts") else None
            total = None if None in (latency, generation) else latency + generation + (elapsed or 0)
            source = row.get("archive_source")
            if origin == "archive" and source is None:
                source = "COMP-RET-010" if "profile_key" in row else "COMP-RET-009"
            # Архивное и повторно использованное время вызова принадлежит первой оценке.
            current_wall = row.get("retrieval_current_eval_wall_seconds") if origin == "evaluated" else None
            store.put("retrieval", key, dict(row, question_id=qid, mode=mode, method=profile.method,
                      profile_key=profile.key, accepted=selected["accepted"], origin=origin,
                      archive_source=source, validation_source="archived_v1_decision" if mode == "C0" else "measured",
                      retrieval_current_eval_wall_seconds=current_wall,
                      retrieval_input_sha256=p.digest(text) if text is not None else None,
                      admission_reason=selected["reason"], validation_seconds=elapsed,
                      stage_sum_includes_measured_validation=elapsed is not None and total is not None,
                      archived_translation_seconds=generation, end_to_end_stage_sum_seconds=total))
            bar.update()


def execute(args):
    args.output = args.output.resolve()
    if args.output == history.OUTPUT.resolve() or args.output == p.OUTPUT.resolve():
        raise ValueError("Требуется отдельный каталог")
    if args.estimate or args.architecture not in (None, ["all"]) or args.torch_threads != 1:
        raise ValueError("Требуются шесть профилей и один поток Torch")
    if not 0 < args.max_rss_gib <= 24 or not math.isfinite(args.min_free_gib) or args.min_free_gib < 4:
        raise ValueError("Ресурсные ограничения нарушены")
    ofat_runner.paths(args)
    for target in (args.output, args.cache_dir):
        for source in (args.archive, args.archive_010, p.ARCHIVE, p.OUTPUT, history.OUTPUT):
            source = source.resolve()
            if target.is_relative_to(source) or source.is_relative_to(target):
                raise ValueError("Каталоги результата и кеша должны быть изолированы от архивов")
    if args.output.exists() and any(f.name != ".comp-ret-010c.lock" for f in args.output.iterdir()):
        marker = args.output / "manifest.json"
        if not marker.is_file() or sealed(marker).get("schema") != SCHEMA:
            raise ValueError("Укажите отдельный каталог COMP-RET-010C")
    previous.frozen_preflight(args)
    archive = history.load(args)
    signature = load_010b(archive)
    counts = plan(archive)
    if args.dry_run:
        print(json.dumps(dict(status="NOT RUN", expected=counts, source_010b=signature), ensure_ascii=False, indent=2))
        return
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output / ".comp-ret-010c.lock"), timeout=0):
        manifest = write_once(args.output / "manifest.json", dict(
            schema=SCHEMA, provenance=archive.provenance, source_010b=signature, expected=counts,
            code_sha256={Path(f).name: p.file_hash(Path(f)) for f in (__file__, report_c.__file__)},
            profiles=[profile.record() for profile in archive.profiles], models=archive.manifest["models"],
            transport=archive.manifest["transport"], statistics=archive.manifest["config"]["statistics"],
            independent_external_holdout=False, workers=args.workers))
        store = p.Checkpoints(args.output / "checkpoints", p.digest(manifest))
        complete_path = args.output / "complete.json"
        if complete_path.exists():
            complete = sealed(complete_path)
            report_path = args.output / "report_manifest.json"
            if complete["signature"] != store.signature or complete["report_manifest_sha256"] != p.file_hash(report_path):
                raise ValueError("Повреждён финальный манифест отчёта")
            published = json.loads(report_path.read_bytes())
            history.pin_files(args.output, published["files_sha256"], published["files_sha256"])
            return
        todo, pending = set(), False
        for key, lookup in cells(archive):
            if store.get("retrieval", key) is None:
                todo.add(key[0])
                if lookup is not None and lookup not in archive.search and store.get("search", lookup) is None:
                    pending = True
        memory_path = args.output / "memory_session.json"
        prior_memory = json.loads(memory_path.read_bytes()) if memory_path.exists() else {}
        context = ret.runtime_context(args, archive.profiles, archive.meta) if pending else nullcontext(
            (None, None, lambda: None, lambda: prior_memory))
        if pending:
            print("ПРЕДУПРЕЖДЕНИЕ: RETRIEVAL МОЖЕТ ЗАНЯТЬ НЕСКОЛЬКО ЧАСОВ.", flush=True)
        stop = Event()
        work_items = [r for r in archive.pairs if r["question_id"] in todo]
        initial = counts["logical_observations"] - len(todo) * len(MODES) * len(archive.profiles)
        with context as (runtime, version, check, memory), tqdm(
            total=counts["logical_observations"], initial=initial, desc="Retrieval",
        ) as bar:
            gold = {row["question_id"]: row for row in runtime.dataset} if runtime else {}

            def guard():
                if stop.is_set():
                    raise InterruptedError("Остановлено")
                check()

            def work(pair):
                qid = pair["question_id"]
                asyncio.run(one_question(qid, archive, store, gold.get(qid), runtime, version, guard, bar))
            try:
                with ThreadPoolExecutor(max_workers=args.workers) as pool:
                    try:
                        ofat_runner.run_questions(pool, work_items, args.workers, work, lambda *_: None, guard)
                    finally:
                        stop.set()
            finally:
                measured = memory()
                peaks = {k: max(prior_memory.get(k, 0), measured.get(k, 0)) for k in prior_memory.keys() | measured.keys()}
                save_json(memory_path, peaks)
        report_c.build_report(args.output, archive, store, manifest, peaks)
        seal(complete_path, dict(signature=store.signature,
             report_manifest_sha256=p.file_hash(args.output / "report_manifest.json")))


def parser():
    cli = ofat_runner.parser("COMP-RET-010C")
    cli.set_defaults(output=OUTPUT, cache_dir=previous.DEFAULT_CACHE, workers=4)
    cli.add_argument("--archive", type=Path, default=p.ARCHIVE)
    cli.add_argument("--archive-010", type=Path, default=history.SOURCE)
    return cli


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        execute(args)
        return 0
    except KeyboardInterrupt:
        print("Прервано. Повторите команду для продолжения.", file=sys.stderr)
        return 130
    except Exception as error:
        print(f"COMP-RET-010C: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
