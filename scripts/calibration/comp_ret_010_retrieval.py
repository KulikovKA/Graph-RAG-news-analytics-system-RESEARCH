"""Адаптер закреплённых профилей и evaluator COMP-RET-009."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager
import json
import os
import shutil
import sys
from threading import Event
from time import perf_counter

from filelock import FileLock
import psutil
from tqdm import tqdm

from calibration import hymt3_local as local, ofat_runner as ofat
from calibration.comp_ret_006 import check_runtime
from calibration.comp_ret_010_protocol import ARCHIVED_MODES, MODES, PUBLIC, read_csv
from calibration.exp_19_hymt3_translation import preflight_retrieval
from calibration.groq_study.overlap import embedding_distances
from calibration.interactions.cache import evaluator_version
from calibration.ofat_evaluate import QuestionRun
from calibration.ofat_plan import digest
from calibration.retrieval_profiles import REGISTRY
from calibration.translation_study.runner import evidence_steps, failed_row
from comp_ret_004_retrieval import open_runtime
from run_comp_ret_004 import GIB, ResourceGuard


QUALITY = ("all_required_evidence", "recall", "evidence_recall", "mrr", "ndcg")
TIMING = ("retrieval_wall_seconds", "retrieval_with_packing_seconds", "latency_seconds")


def published(pairs, profiles):
    qids = {p["question_id"] for p in pairs}
    methods = {p.method: p.key for p in profiles}
    modes = set(ARCHIVED_MODES.values())
    rows = {}
    for row in read_csv(PUBLIC / "per_question_metrics.csv"):
        qid, mode, method = (row[k] for k in ("question_id", "mode", "method"))
        if mode not in modes:
            continue
        key = (qid, mode, method)
        if key in rows or qid not in qids or method not in methods or row["status"] not in ("ok", "translation_failed"):
            raise ValueError(f"Некорректная строка архива COMP-RET-009: {key}")
        values = {k: float(row[k]) for k in (*QUALITY, *TIMING) if row.get(k)}
        if not set(QUALITY).issubset(values) or any(not 0 <= values[k] <= 1 for k in QUALITY):
            raise ValueError(f"Некорректные архивные метрики: {key}")
        rows[key] = dict(values, status=row["status"], error_code=row["error_code"] or None,
                         evidence_steps=json.loads(row["evidence_steps"]) if row.get("evidence_steps") else None)
    if set(rows) != {(q, m, method) for q in qids for m in modes for method in methods}:
        raise ValueError("Неполная опубликованная матрица COMP-RET-009")
    return rows


def published_similarity():
    return {(r["question_id"], r["mode"]): float(r["cosine"]) for r in read_csv(PUBLIC / "embedding_overlap.csv")
            if r.get("cosine")}


def landmark_rows(qid, translations, profiles, archived):
    lookup = {}
    for mode, old_mode in ARCHIVED_MODES.items():
        text = translations[qid, mode]["translated_en"]
        for profile in profiles:
            row = archived[qid, old_mode, profile.method]
            if (text is None) != (row["status"] != "ok"):
                raise ValueError(f"Статус архивного retrieval расходится с переводом: {qid} {mode}")
            if text is not None:
                lookup.setdefault((text, profile.method), row)
    return lookup


def pending_runtime(qids, translations, profiles, archived, checkpoints):
    for qid in qids:
        lookup = landmark_rows(qid, translations, profiles, archived)
        for mode in MODES:
            text = translations[qid, mode]["translated_en"]
            if mode not in ARCHIVED_MODES and text and any(
                (text, p.method) not in lookup and checkpoints.get("retrieval", (qid, mode, p.method)) is None
                for p in profiles
            ):
                return True
    return False


def compact(row, wall):
    metric = row["metrics"]
    return dict({name: metric[name] for name in QUALITY}, status=row["status"], error_code=row["error_code"],
                retrieval_wall_seconds=row["timing"].get("retrieval_wall_seconds"),
                retrieval_current_eval_wall_seconds=wall,
                retrieval_with_packing_seconds=metric.get("retrieval_with_packing_seconds"),
                retrieval_measurement=row.get("measurement"), evidence_steps=row["evidence_steps"])


async def evaluate_question(qid, pair, gold, translations, profiles, archived, cosine, checkpoints, runtime,
                            version, guard, progress):
    lookup = landmark_rows(qid, translations, profiles, archived)
    previously_evaluated = dict(lookup)
    original = pair["question_en"]
    engines, observed_cosine = {}, {original: 1.0}
    for mode, old_mode in ARCHIVED_MODES.items():
        candidate = translations[qid, mode]["translated_en"]
        if candidate and (qid, old_mode) in cosine:
            observed_cosine[candidate] = cosine[qid, old_mode]
    # Восстанавливаем результаты одинаковых английских запросов до обхода матрицы.
    for mode in MODES:
        text = translations[qid, mode]["translated_en"]
        if not text:
            continue
        for p in profiles:
            saved = checkpoints.get("retrieval", (qid, mode, p.method))
            if saved is not None:
                previously_evaluated.setdefault((text, p.method), saved)
                if saved["semantic_similarity"] is not None:
                    observed_cosine.setdefault(text, saved["semantic_similarity"])

    for mode in MODES:
        translation = translations[qid, mode]
        text = translation["translated_en"]
        for p in profiles:
            guard()
            key = (qid, mode, p.method)
            if checkpoints.get("retrieval", key) is not None:
                progress()
                continue
            reference = (text, p.method)
            old_mode = ARCHIVED_MODES.get(mode)
            if old_mode is not None:
                row, origin = archived[qid, old_mode, p.method], "published"
            elif text is None:
                row = compact(failed_row(gold, p, translation["status"], "translation_failed"), None)
                origin = "skipped"
            elif reference in previously_evaluated:
                row = previously_evaluated[reference]
                origin = "published_exact_text" if reference in lookup else "same_question_exact_text"
            else:
                if text not in engines:
                    engines[text] = QuestionRun(runtime, dict(gold, question=text), version)
                start = perf_counter()
                # Сбой evaluator останавливает прогон. Нулевая оценка предназначена для отказа перевода.
                result = await engines[text].evaluate(p)
                wall = perf_counter() - start
                steps = evidence_steps(runtime, result.get("context_key"), gold)
                row = compact(dict(result, status="ok", error_code=None, evidence_steps=steps), wall)
                previously_evaluated[reference] = row
                origin = "evaluated"
            if text is not None and text not in observed_cosine and runtime is not None:
                vectors = runtime.baseline.encoder.encode([original, text])
                observed_cosine[text] = embedding_distances(*vectors)["cosine"]
            translation_seconds = translation["api_seconds"]
            measured = row.get("retrieval_with_packing_seconds")
            stage_sum = None if translation_seconds is None or measured is None else translation_seconds + measured
            checkpoints.put("retrieval", key, dict(
                row, question_id=qid, mode=mode, method=p.method, profile_key=p.key, origin=origin,
                accepted=text is not None, retrieval_input_sha256=digest(text) if text is not None else None,
                semantic_similarity=observed_cosine.get(text), end_to_end_stage_sum_seconds=stage_sum,
            ))
            progress()


@contextmanager
def runtime_context(args, profiles, meta):
    preflight_retrieval(args)
    sys.path.insert(0, str(args.comparison_root.resolve() / "src"))
    sys.path.append(str(args.mlflow_deps.resolve()))
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", RAGAS_DO_NOT_TRACK="true",
                      HF_HUB_DISABLE_TELEMETRY="1", MLFLOW_DISABLE_TELEMETRY="true",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                      TOKENIZERS_PARALLELISM="false")
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.ofat = True
    args.architectures = tuple(p.method for p in profiles)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    blocked = ofat.base.block_external_network()
    with ExitStack() as stack:
        stack.enter_context(FileLock(str(args.cache_dir / ".ofat-cache.lock"), timeout=0))
        stack.enter_context(ofat.base.quiet_empty_context_warning())
        phase, check, memory = stack.enter_context(ofat.base.watch_memory(args.max_rss_gib * GIB, args.output))
        rss_guard = ResourceGuard(args, check)

        def guard():
            rss_guard()
            local.memory_check(local.process_tree_rss(), psutil.virtual_memory().available, args.max_rss_gib * GIB)
            if shutil.disk_usage(args.cache_dir).free < args.min_free_gib * GIB:
                raise OSError("Свободное место в общем кеше ниже лимита")

        phase[0] = "retrieval_setup"
        guard()
        runtime = stack.enter_context(closing(open_runtime(args)))
        version = evaluator_version()
        check_runtime(json.loads(REGISTRY.read_bytes()), dict(retrieval_version=runtime.cache_identity,
                      metric_version=version, provenance=runtime.provenance))
        if ofat.question_metadata(runtime.dataset) != {q: {k: r[k] for k in ("category", "component")}
                                                       for q, r in meta.items()}:
            raise ValueError("Ground truth retrieval расходится с опубликованными компонентами")
        phase[0] = "retrieval"
        yield runtime, version, guard, memory
        if blocked:
            raise RuntimeError(f"Заблокированы внешние обращения: {blocked}")


def retrieve(pairs, profiles, translations, archived, checkpoints, runtime, version, guard, workers, total):
    gold = {row["question_id"]: row for row in runtime.dataset} if runtime is not None else {}
    cosine = published_similarity()
    count = len(pairs) * len(MODES) * len(profiles)
    stop = Event()
    with tqdm(total=count, desc="Retrieval", unit="набл.") as bar:
        def advance():
            with tqdm.get_lock():
                bar.update()
                total.update()

        def work(pair):
            qid = pair["question_id"]
            try:
                asyncio.run(evaluate_question(qid, pair, gold.get(qid, pair), translations, profiles,
                                              archived, cosine, checkpoints, runtime, version, guarded, advance))
            except Exception as error:
                raise RuntimeError(f"Ошибка retrieval для {qid}: {error}") from error

        def guarded():
            if stop.is_set():
                raise InterruptedError("Фаза retrieval остановлена")
            guard()

        pool = ThreadPoolExecutor(max_workers=workers)
        try:
            ofat.run_questions(pool, pairs, workers, work, lambda *_: None, guard)
        finally:
            stop.set()
            pool.shutdown(wait=True, cancel_futures=True)
