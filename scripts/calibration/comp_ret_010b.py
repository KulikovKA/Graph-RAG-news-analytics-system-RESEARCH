"""Entrypoint COMP-RET-010B с переиспользованием сохранённых решений."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import json
import logging
import math
from pathlib import Path
import sys
from threading import Event
from time import perf_counter

import _entry  # noqa: F401
from filelock import FileLock
from tqdm import tqdm

from calibration import comp_ret_010 as old, ofat_runner as ofat
from calibration import comp_ret_010_protocol as p
from calibration import comp_ret_010_retrieval as ret
from calibration import comp_ret_010b_archive as history
from calibration.comp_ret_010b_audit import packets, write_audit
from calibration.comp_ret_010b_policy import POLICIES, VERSION, ValidatorV21, admission, choose
from calibration.exp_19_hymt3_translation import preflight_retrieval, seal, write_once
from calibration.interactions.cache import evaluator_version
from calibration.interactions.plan import DEFAULT_CACHE
from calibration.ofat_evaluate import QuestionRun
from calibration.ofat_report import save_json, sealed
from calibration.translation_study.runner import evidence_steps, failed_row


LOG = logging.getLogger("comp-ret-010b")
PHASES = ("audit", "validation", "generation", "retrieval", "report")


def parser():
    cli = ofat.parser("COMP-RET-010B")
    cli.set_defaults(output=history.OUTPUT, cache_dir=DEFAULT_CACHE, workers=4)
    cli.add_argument("--phase", choices=("all", *PHASES), default="all")
    cli.add_argument("--archive", type=Path, default=p.ARCHIVE)
    cli.add_argument("--archive-010", type=Path, default=history.SOURCE)
    cli.add_argument("--models-dir", type=Path, default=Path.home() / "models")
    cli.add_argument("--llama-server", type=Path)
    cli.add_argument("--review-csv", type=Path, action="append", default=[])
    return cli


def paths(args):
    if (args.estimate or args.architecture not in (None, ["all"]) or args.torch_threads != 1
            or not math.isfinite(args.max_rss_gib) or not 0 < args.max_rss_gib <= 24
            or not math.isfinite(args.min_free_gib) or args.min_free_gib < 4):
        raise ValueError("Требуются шесть FROZEN-профилей, до 24 GiB RSS, резерв 4 GiB и один поток Torch")
    ofat.paths(args)
    sources = (args.archive, args.archive_010, p.ARCHIVE, history.SOURCE)
    for path in (args.output, args.cache_dir):
        if any(path.is_relative_to(src.resolve()) or src.resolve().is_relative_to(path) for src in sources):
            raise ValueError("Каталоги результата и кеша не должны пересекаться с архивом")
    if args.output.exists() and any(item.name not in ("audit", ".comp-ret-010b.lock") for item in args.output.iterdir()):
        marker = args.output / "manifest.json"
        if not marker.is_file() or sealed(marker)["schema"] != VERSION:
            raise ValueError("Укажите отдельный выходной каталог COMP-RET-010B")


def frozen_preflight(args):
    preflight_retrieval(args)
    frozen = json.loads(p.REGISTRY.read_bytes())
    fingerprints = frozen["provenance"]
    if (p.file_hash(args.corpus) != fingerprints["corpus_source_sha256"]
            or evaluator_version() != frozen["versions"]["evaluator"]):
        raise ValueError("Корпус или evaluator расходятся с FROZEN")
    for name in ("corpus", "graph"):
        if p.digest(sealed(args.calibration_dir / f"{name}.json")) != fingerprints[f"{name}_sha256"]:
            raise ValueError(f"Повреждён снимок FROZEN: {name}")
    index = sealed(args.calibration_dir / "baseline-index.json")
    if p.digest(index) != fingerprints["index_sha256"] or json.loads(
        (args.calibration_dir / "embedding.json").read_bytes()
    ) != index["recipe"]:
        raise ValueError("Индекс или рецепт эмбеддингов расходятся с FROZEN")


def finish_policy(qid, mode, first, v1, initial, retry, *, elapsed, validation_seconds):
    selected = choose(first, retry)
    check = selected["validation"]
    start = perf_counter()
    final = admission(mode, check, v1=v1, attempted=retry is not None)
    policy_seconds = elapsed + perf_counter() - start
    attempts = [first] + ([retry] if retry is not None else [])
    replay = [a["api_seconds"] for a in attempts]
    allowed = final["action"] in ("ALLOW", "ALLOW_WITH_WARNINGS")
    return dict(question_id=qid, mode=mode, v1_status=v1, validation=check, initial_validation=first["validation"],
                initial_admission=initial, admission=final, attempts=attempts, selected_attempt=int(selected is retry),
                translated_en=selected["raw_translation"].strip() if allowed else None,
                api_seconds=sum(replay) if all(t is not None for t in replay) else None,
                validation_seconds=validation_seconds, admission_seconds=policy_seconds,
                retry_overhead_seconds=retry["api_seconds"] if retry is not None else 0.0,
                retry_request_source=retry["source"] if retry is not None else None,
                translation_measurement_sources=sorted({a["source"] for a in attempts}))


def validate_phase(archive, store, validator, total):
    with tqdm(total=len(archive.pairs), desc="Validation", unit="вопрос") as bar:
        for pair in archive.pairs:
            qid, question = pair["question_id"], pair["question_ru"]
            if store.get("validation", (qid,)) is None:
                first = history.initial_for(archive, qid, "P6")
                start = perf_counter()
                diagnostic = validator.validate(question, first["raw_translation"], finish=first["finish_reason"])
                store.put("validation", (qid,), dict(result=diagnostic, seconds=perf_counter() - start))
            bar.update()
            total.update()


def generation_phase(archive, store, args, total):
    validator = old.Validator(archive.manifest["config"]["validator"])
    with (old.Generator(args, archive.manifest["transport"], archive.manifest["models"], store) as generator,
          tqdm(total=len(archive.pairs) * len(history.MODES), desc="Admission / retry", unit="решение") as bar):
        for pair in archive.pairs:
            qid, question = pair["question_id"], pair["question_ru"]
            diagnostic = store.get("validation", (qid,))
            if diagnostic is None:
                raise ValueError(f"Сначала завершите validation: {qid}")
            for mode in history.MODES:
                key = (qid, mode)
                if store.get("policy", key) is None:
                    start = perf_counter()
                    first, v1, initial, work, retry = history.planned(
                        archive, qid, mode, question, diagnostic["result"] if mode == "P6" else None)
                    elapsed = perf_counter() - start
                    seconds = diagnostic["seconds"] if mode == "P6" else None
                    if work is not None and retry is None:
                        raw = generator.raw(p.SMALL, {"question_ru": question}, work[1])
                        start = perf_counter()
                        checked = validator.validate(question, raw["raw_translation"], finish=raw["finish_reason"])
                        seconds = perf_counter() - start
                        retry = dict(raw, validation=checked, source="comp-ret-010b")
                    store.put("policy", key, finish_policy(qid, mode, first, v1, initial, retry,
                                                          elapsed=elapsed, validation_seconds=seconds))
                bar.update()
                total.update()


def decisions(archive, store):
    result = {}
    for qid in archive.meta:
        for mode in history.MODES:
            row = store.get("policy", (qid, mode))
            if row is None:
                raise ValueError(f"Сначала завершите generation: {qid}, {mode}")
            result[qid, mode] = row
    return result


def needs_runtime(archive, store, policies):
    return any(
        (key := history.key_for(qid, row["translated_en"], profile)) not in archive.search
        and store.get("search", key) is None and store.get("retrieval", (qid, mode, profile.method)) is None
        for (qid, mode), row in policies.items() if row["translated_en"] is not None for profile in archive.profiles
    )


async def evaluate_question(qid, archive, store, policies, gold, runtime, version, guard, advance):
    engines = {}
    for mode in history.MODES:
        translated = policies[qid, mode]
        text = translated["translated_en"]
        for profile in archive.profiles:
            guard()
            key = (qid, mode, profile.method)
            if store.get("retrieval", key) is not None:
                advance()
                continue
            if text is None:
                row = ret.compact(failed_row({"question_id": qid}, profile, translated["admission"]["reason"],
                                             "translation_failed"), None)
                origin = "blocked"
            else:
                lookup = history.key_for(qid, text, profile)
                if lookup in archive.search:
                    row, origin = archive.search[lookup], "archive_exact_text"
                else:
                    row = store.get("search", lookup)
                    if row is not None:
                        origin = "checkpoint_exact_text"
                    else:
                        if text not in engines:
                            engines[text] = QuestionRun(runtime, dict(gold, question=text), version)
                        start = perf_counter()
                        computed = await engines[text].evaluate(profile)
                        wall = perf_counter() - start
                        steps = evidence_steps(runtime, computed.get("context_key"), gold)
                        row = ret.compact(dict(computed, status="ok", error_code=None, evidence_steps=steps), wall)
                        store.put("search", lookup, row)
                        origin = "evaluated"
            if mode in ("P0", "P1", "P4", "P6"):
                check = archive.baseline[qid, "A1" if mode == "P1" else "A0", profile.method]
                if any(row[k] != check[k] for k in ret.QUALITY) or check["accepted"] != (text is not None):
                    raise ValueError(f"Разошёлся архивный контроль {qid} {mode} {profile.method}")
                # Для контроля сохраняется его собственная историческая атрибуция времени.
                row = check
            retrieval_seconds = row.get("retrieval_with_packing_seconds")
            stages = (retrieval_seconds, translated["api_seconds"], translated["admission_seconds"])
            stage_sum = None if any(v is None for v in stages) else sum(stages) + (translated["validation_seconds"] or 0)
            store.put("retrieval", key, dict(
                row, question_id=qid, mode=mode, method=profile.method, profile_key=profile.key,
                accepted=text is not None, retrieval_input_sha256=p.digest(text) if text is not None else None,
                origin=origin, end_to_end_stage_sum_seconds=stage_sum,
                stage_sum_includes_measured_validation=translated["validation_seconds"] is not None,
            ))
            advance()


def retrieve(archive, store, policies, args, total):
    pending = needs_runtime(archive, store, policies)
    context = ret.runtime_context(args, archive.profiles, archive.meta) if pending else nullcontext(
        (None, None, lambda: None, lambda: {}))
    count = len(archive.pairs) * len(history.MODES) * len(archive.profiles)
    stop = Event()
    with context as (runtime, version, guard, memory), tqdm(total=count, desc="Retrieval", unit="набл.") as bar:
        gold = {row["question_id"]: row for row in runtime.dataset} if runtime is not None else {}

        def guarded():
            if stop.is_set():
                raise InterruptedError("Фаза retrieval остановлена")
            guard()

        def advance():
            with tqdm.get_lock():
                bar.update()
                total.update()

        def work(pair):
            qid = pair["question_id"]
            try:
                asyncio.run(evaluate_question(qid, archive, store, policies, gold.get(qid),
                                              runtime, version, guarded, advance))
            except Exception as error:
                raise RuntimeError(f"Сбой retrieval для {qid}: {error}") from error

        pool = ThreadPoolExecutor(max_workers=args.workers)
        try:
            ofat.run_questions(pool, archive.pairs, args.workers, work, lambda *_: None, guard)
        finally:
            stop.set()
            pool.shutdown(wait=True, cancel_futures=True)
        return memory()


def manifest_for(archive, args, plan):
    return dict(schema=VERSION, provenance=archive.provenance, expected=plan, policies=POLICIES,
                model=archive.manifest["models"][p.SMALL], generation=archive.manifest["transport"],
                validator=archive.manifest["config"]["validator"],
                validator_v21_sha256=ValidatorV21(archive.manifest["config"]["validator"]).identity,
                terminology=archive.manifest["config"]["terminology"], statistics=archive.manifest["config"]["statistics"],
                profiles=[item.record() for item in archive.profiles], independent_external_holdout=False,
                workers=args.workers, rss_gib=args.max_rss_gib, min_free_gib=args.min_free_gib,
                code={f.name: p.file_hash(f) for f in sorted(Path(__file__).parent.glob("comp_ret_010b*.py"))})


def execute(args):
    paths(args)
    archive = history.load(args)
    plan = history.dry_plan(archive)
    plan["expert_review"] = packets(archive)[1]
    if args.dry_run or args.phase in ("all", "retrieval"):
        frozen_preflight(args)
    if args.dry_run:
        print(json.dumps(dict(experiment_status="NOT RUN", expected=plan, provenance=archive.provenance),
                         ensure_ascii=False, indent=2))
        return 0
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output / ".comp-ret-010b.lock"), timeout=0):
        if args.phase == "audit":
            print(json.dumps(write_audit(args.output / "audit", archive), ensure_ascii=False))
            return 0
        manifest = write_once(args.output / "manifest.json", manifest_for(archive, args, plan))
        store = p.Checkpoints(args.output / "checkpoints", p.digest(manifest))
        phases = PHASES if args.phase == "all" else (args.phase,)
        run_phases(args, archive, store, phases, manifest)
    return 0


def run_phases(args, archive, store, phases, manifest):
    from calibration.comp_ret_010b_report import build_report

    sizes = dict(audit=1, validation=len(archive.pairs), generation=len(archive.pairs) * len(history.MODES),
                 retrieval=manifest["expected"]["retrieval_observations"], report=1)
    current = None

    def progress(status):
        counts = {kind: len(list((store.path / kind).glob("*.json")))
                  for kind in ("validation", "policy", "generation", "search", "retrieval")}
        save_json(args.output / "progress.json", dict(status=status, phase=current, actual=counts))

    with tqdm(total=sum(sizes[phase] for phase in phases), desc="COMP-RET-010B", unit="запись") as total:
        try:
            for current in phases:
                if current == "audit":
                    write_audit(args.output / "audit", archive)
                    total.update()
                elif current == "validation":
                    LOG.warning("ПРЕДУПРЕЖДЕНИЕ: ФАЗА VALIDATION ПОВТОРНО ПРОВЕРЯЕТ АРХИВ ДЛЯ P6.")
                    validate_phase(archive, store, ValidatorV21(manifest["validator"]), total)
                elif current == "generation":
                    if manifest["expected"]["maximum_new_generations"]:
                        LOG.warning("ПРЕДУПРЕЖДЕНИЕ: ФАЗА GENERATION МОЖЕТ ЗАПУСТИТЬ CPU-ИНФЕРЕНС.")
                    generation_phase(archive, store, args, total)
                elif current == "retrieval":
                    LOG.warning("ПРЕДУПРЕЖДЕНИЕ: ФАЗА RETRIEVAL МОЖЕТ ЗАНЯТЬ ПРОДОЛЖИТЕЛЬНОЕ ВРЕМЯ.")
                    retrieve(archive, store, decisions(archive, store), args, total)
                else:
                    build_report(args.output, archive, store, decisions(archive, store), manifest, args.review_csv)
                    total.update()
                progress("PHASE COMPLETE")
        except KeyboardInterrupt:
            progress("INTERRUPTED")
            raise
        except Exception:
            progress("FAILED")
            raise
    if current == "report":
        seal(args.output / "complete.json", dict(signature=store.signature,
             report_manifest_sha256=p.file_hash(args.output / "report_manifest.json")))
        progress("COMPLETE")


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        return execute(parser().parse_args(argv))
    except KeyboardInterrupt:
        LOG.warning("Прервано. Возобновите той же командой и с тем же каталогом.")
        return 130
    except Exception:
        LOG.exception("COMP-RET-010B остановлен")
        return 1


if __name__ == "__main__":
    sys.exit(main())
