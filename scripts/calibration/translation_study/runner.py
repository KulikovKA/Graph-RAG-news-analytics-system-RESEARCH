"""Возобновляемые EXP-16/17 поверх закреплённого retrieval OFAT."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
from threading import local
from time import perf_counter, process_time

from calibration import ofat_runner as ofat
from calibration.ofat_evaluate import QuestionRun
from calibration.ofat_plan import digest
from calibration.ofat_report import atomic_bytes, sealed
from calibration.interactions.cache import cache_bytes, dry_cache_plan, evaluator_version, file_hash, inventory
from calibration.interactions.plan import DEFAULT_CACHE, OFAT_OUTPUT
from calibration.retrieval_profiles import REGISTRY, load_frozen_profiles
from comp_ret_004_evaluation import QUALITY
from comp_ret_004_retrieval import DiskCache, Timings
from run_comp_ret_004 import GIB, ResourceGuard
from . import core


DIRECTORIES = {"EXP-16": "exp_16_language_impact", "EXP-17": "exp_17_translator_beams"}
SCHEMA = "comp-ret-007-v1"


def options(experiment):
    parser = ofat.parser("COMP-RET-007")
    parser.description = f"COMP-RET-007 · {experiment}"
    parser.set_defaults(output=core.OUTPUT, cache_dir=DEFAULT_CACHE)
    parser.add_argument("--phase", choices=("all", "translate", "retrieval"), default="all")
    parser.add_argument("--translator-main", type=Path, default=core.MAIN)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--fresh-latency", action="store_true", help="Отдельный прогон без кеша запросов")
    parser.add_argument("--semantic-similarity", action="store_true", help="Прокси косинуса закреплённого E5 для EN-пар")
    return parser


def validate_resources(args):
    if args.architecture and args.architecture != ["all"]:
        raise ValueError("COMP-RET-007 использует все шесть закреплённых архитектур")
    if any(not math.isfinite(x) or x <= 0 for x in (args.max_rss_gib, args.min_free_gib, args.torch_threads)):
        raise ValueError("Ресурсные бюджеты должны быть положительными и конечными")


def select_sample(rows):
    rng = random.Random(20261203)
    return sorted((row for category in core.COUNTS
                  for row in rng.sample([p for p in rows if p["question_type"] == category], 3)),
                  key=lambda p: p["question_id"])


def identity(experiment, dataset_manifest, lock, profiles, args, qids):
    files = ("core.py", "runner.py", "reporting.py")
    path = Path(__file__).parent
    registry = json.loads(REGISTRY.read_bytes())
    return dict(schema=SCHEMA, experiment=experiment, dataset=dataset_manifest, translator=lock,
                profile_registry_sha256=file_hash(REGISTRY), profiles=[item.record() for item in profiles],
                retrieval_reference=dict(versions=registry["versions"], provenance=registry["provenance"]),
                questions=qids, estimate=args.estimate, fresh_latency=args.fresh_latency,
                semantic_similarity=args.semantic_similarity, independent_holdout=False,
                code={name: file_hash(path / name) for name in files},
                resources=dict(workers=args.workers, torch_threads=args.torch_threads, blas_threads=1))


def jsonl_bytes(rows):
    return b"".join(json.dumps(row, ensure_ascii=False, allow_nan=False, sort_keys=True).encode()+b"\n" for row in rows)


def checkpoint(path, signature, key):
    if path.is_file():
        existing = sealed(path)
        if existing["signature"] != signature or existing["key"] != key:
            raise ValueError(f"Checkpoint относится к другой конфигурации: {path.name}")
        return existing["rows"]
    return None


def translate(folder, pairs, beams, lock, model, module, disk, guard, signature, *, fresh, skip):
    from cgraph.comparison.storage import save
    from tqdm import tqdm

    translator = None
    model_id = digest(lock)
    translations = {}
    with tqdm(total=len(pairs) * len(beams), desc="MarianMT", unit="перевод") as bar:
        for pair in pairs:
            qid = pair["question_id"]
            for beam in beams:
                guard()
                key = core.translation_key(pair["question_ru"], beam, model_id)
                cp_key = [qid, beam, key]
                path = folder / "translation_checkpoints" / f"{digest(cp_key)}.json"
                row = checkpoint(path, signature, cp_key)
                if row is None:
                    if skip:
                        raise ValueError(f"Нет перевода {qid}, beams={beam}. Выполните --phase translate")
                    start = perf_counter()
                    stored = None if fresh else disk.get("translation", key)
                    reading = perf_counter() - start
                    if stored is None:
                        if translator is None:
                            translator = core.TranslationStudy(module, model, model_id)
                        stored = asyncio.run(translator.prepare(pair["question_ru"], beam))
                        if not fresh:
                            disk.put("translation", key, stored)
                        row = dict(stored, translation_cache_hit=False, translation_cache_read_seconds=None)
                    else:
                        row = dict(stored, translation_cache_hit=True, translation_cache_read_seconds=reading)
                    row.update(question_id=qid, question_type=pair["question_type"], num_beams=beam,
                               original_en=pair["question_en"], reference_ru=pair["question_ru"],
                               semantic_review_status="unreviewed", semantic_errors=None)
                    save(path, dict(signature=signature, key=cp_key, rows=row))
                translations[qid, beam] = row
                bar.update()
    loading = translator.loading_seconds if translator else None
    if translator:
        translator.close()
    return translations, loading


class FreshCache:
    """Сохраняет последнее окно только для диагностики, каждый поиск — промах."""

    def __init__(self, disk):
        self.db = disk.db
        self.state = local()

    def get(self, _kind, _key):
        return None

    def get_many(self, _kind, _keys):
        return {}

    def put(self, kind, key, value):
        if kind == "ofat_pack":
            self.state.context = (key, value, perf_counter())

    def put_many(self, _kind, _entries):
        return None

    def context(self, key):
        stored = getattr(self.state, "context", (None, None, None))
        return stored[1] if stored[0] == key else None

    def packed_at(self, key):
        stored = getattr(self.state, "context", (None, None, None))
        return stored[2] if stored[0] == key else None


class FreshEncoder:
    def get(self, _stage, _inputs, compute):
        return compute(), False


def warm_retrieval(runtime):
    start = perf_counter()
    runtime.analyzer.analyze("How does the method affect pulmonary function?")
    ner = perf_counter() - start
    start = perf_counter()
    runtime.baseline.encoder.encode(["How does the method affect pulmonary function?"])
    return {"ner_load_and_warmup_seconds": ner, "embeddings_load_and_warmup_seconds": perf_counter() - start}


def prepared_text(pair, mode, translations):
    if mode == core.EN:
        return pair["question_en"], None
    if mode == core.RU:
        return pair["question_ru"], None
    beam = core.CONTROL if mode == core.MT else int(mode.rsplit("_", 1)[1])
    record = translations[pair["question_id"], beam]
    return record["translated_en"], record


def failed_row(gold, trial, code, status):
    # Ошибка запроса остаётся в знаменателе качества, а времена остаются неизвестными.
    metrics = dict.fromkeys((*QUALITY, "document_recall", "all_required_documents", "candidate_recall"), 0.0)
    for step in range(len(gold.get("evidence_provenance", ())) + 1, 4):
        metrics[f"evidence_step_{step}"] = None
    return dict(key=trial.key, question_id=gold["question_id"], metrics=dict(metrics, tokens=0, documents=0), timing={},
                diagnostics={}, stages=[], error_code=code, status=status, evidence_steps=[])


def evidence_steps(runtime, key, gold):
    if key is None:
        return []
    cache = runtime.cache
    record = cache.context(key) if isinstance(cache, FreshCache) else cache.get("ofat_pack", key)
    if record is None:
        return None
    return [index for index, span in enumerate(gold["evidence_provenance"]) if any(
        window["document_id"] == span["document_id"] and window["text_sha256"] == span["text_sha256"]
        and window["start"] <= span["start"] < span["end"] <= window["end"]
        for window in record["windows"])]


async def evaluate_question(runtime, gold, pair, modes, profiles, translations, version, fresh, guard):
    rows = []
    engines, observed = {}, {}
    for mode in modes:
        query, translation = prepared_text(pair, mode, translations)
        for trial in profiles:
            guard()
            timing = {}
            if query is None:
                row = failed_row(gold, trial, translation["error_code"], "translation_failed")
            elif not fresh and (query, trial.key) in observed:
                row = observed[query, trial.key]
                timing["identical_query_reused"] = True
            else:
                engine = engines.get(query) if not fresh else None
                if engine is None:
                    engine = QuestionRun(runtime, dict(gold, question=query), version)
                    if not fresh:
                        engines[query] = engine
                try:
                    request_start = perf_counter()
                    result = await engine.evaluate(trial)
                    steps = evidence_steps(runtime, result.get("context_key"), gold)
                    row = dict(result, error_code=None, status="ok", evidence_steps=steps)
                    if fresh:
                        packed_at = runtime.cache.packed_at(result["context_key"])
                        if packed_at is not None:
                            timing["fresh_retrieval_to_context_wall_seconds"] = packed_at - request_start
                except (ValueError, RuntimeError, NotImplementedError) as error:
                    if mode == core.EN or "out of memory" in str(error).lower():
                        raise
                    row = failed_row(gold, trial, type(error).__name__, "retrieval_failed")
                    row["error_detail"] = str(error)[:350]
                if not fresh:
                    observed[query, trial.key] = row
            measure = dict(row["timing"], **timing)
            if translation is not None:
                measure.update(translation_latency=translation["translation_latency"],
                               language_detection_latency=translation["language_detection_latency"],
                               validation_latency=translation["validation_latency"],
                               protected_retry_latency=translation["protected_retry_latency"],
                               translation_cache_hit=translation["translation_cache_hit"])
            if row["status"] == "ok":
                tr = translation["translation_latency"] if translation else 0
                pack = measure.get("packing_seconds")
                attributed = row["metrics"].get("latency_seconds")
                wall = measure.get("fresh_retrieval_to_context_wall_seconds")
                if pack is not None and attributed is not None:
                    measure["end_to_end_attributed_stage_sum_seconds"] = tr + attributed + pack
                if fresh and wall is not None:
                    measure["end_to_end_fresh_stage_sum_seconds"] = tr + wall
            rows.append(dict(row, mode=mode, method=trial.method, timing=measure,
                             query_sha256=digest(query) if query else None))
    return rows


def retrieve(folder, runtime, pairs, spec, profiles, translations, version, signature, args, guard):
    from cgraph.comparison.storage import save
    from tqdm import tqdm

    count = len(spec["modes"]) * len(profiles)
    expected = {(mode, trial.key) for mode in spec["modes"] for trial in profiles}
    gold = {row["question_id"]: row for row in runtime.dataset}
    rows = []
    pending = []
    for pair in pairs:
        qid = pair["question_id"]
        path = folder / "checkpoints" / f"{digest(qid)}.json"
        previous = checkpoint(path, signature, qid)
        if previous is None:
            pending.append((pair, path))
        else:
            if (len(previous) != count or {(row["mode"], row["key"]) for row in previous} != expected
                    or any(row["question_id"] != qid for row in previous)):
                raise ValueError(f"Неполный checkpoint {qid}")
            rows.extend(previous)
    with ThreadPoolExecutor(max_workers=args.workers) as pool, tqdm(
            total=len(pairs)*count, initial=len(rows), desc="Retrieval", unit="наблюдение") as bar:
        def work(entry):
            pair = entry[0]
            return asyncio.run(evaluate_question(runtime, gold[pair["question_id"]], pair, spec["modes"],
                                                 profiles, translations, version, args.fresh_latency, guard))

        def collect(entry, result):
            qid = entry[0]["question_id"]
            save(entry[1], dict(signature=signature, key=qid, rows=result))
            rows.extend(result)
            bar.update(len(result))

        ofat.run_questions(pool, pending, args.workers, work, collect, guard)
    return rows


def semantic_proxy(runtime, translations, guard):
    import numpy as np

    for row in translations.values():
        if row["translated_en"] is not None:
            guard()
            first, second = runtime.baseline.encoder.encode([row["original_en"], row["translated_en"]])
            row["semantic_similarity"] = float(np.clip(np.dot(first, second), -1, 1))


def execute(experiment, args, pairs, data_manifest, lock, source, model, profiles, blocked):
    import torch
    from cgraph.comparison.storage import save
    from comp_ret_004_retrieval import open_runtime
    from filelock import FileLock
    from .reporting import export

    torch.set_num_threads(args.torch_threads)
    torch.set_num_interop_threads(1)
    spec = core.experiment_spec(experiment)
    folder = args.output / ("estimates" if args.estimate else "runs") / DIRECTORIES[experiment]
    manifest_path = folder / "manifest.json"
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    folder.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        stack.enter_context(FileLock(str(args.output/".lock"), timeout=0))
        stack.enter_context(FileLock(str(args.cache_dir/".ofat-cache.lock"), timeout=0))
        phase, check, memory = stack.enter_context(ofat.base.watch_memory(int(args.max_rss_gib*GIB), folder))
        base_guard = ResourceGuard(args, check)

        def guard():
            base_guard()
            if shutil.disk_usage(args.cache_dir).free < args.min_free_gib*GIB:
                raise OSError("Общий кеш достиг резерва диска")
            if blocked:
                raise RuntimeError(f"Внешние сетевые вызовы заблокированы: {blocked}")

        manifest = ofat.write_once(manifest_path, identity(experiment, data_manifest, lock, profiles, args,
                                                           [pair["question_id"] for pair in pairs]))
        signature = digest(manifest)
        complete = folder / "complete.json"
        if complete.is_file():
            marker = sealed(complete)
            if marker["signature"] != signature or any(file_hash(folder / name) != checksum
                    for name, checksum in marker["files_sha256"].items()):
                raise ValueError("Хеш завершённого отчёта отличается")
            print(f"{experiment}: прогон уже завершён")
            return 0
        if not args.resume and ((folder/"checkpoints").exists() or
                (args.phase != "retrieval" and (folder/"translation_checkpoints").exists())):
            raise ValueError("Используйте --resume для продолжения")
        guard()
        disk = DiskCache(args.output/"cache"/"translations.sqlite", Timings(), namespace="comp-ret-007:")
        stack.callback(disk.db.close)
        phase[0] = "translation"
        start = perf_counter()
        cpu_start = process_time()
        module = core.load_main(source)
        translations, load_seconds = translate(folder, pairs, spec["beams"], lock, model, module, disk, guard,
                                               signature, fresh=args.fresh_latency, skip=args.phase == "retrieval")
        translation_seconds = perf_counter() - start
        translation_cpu = process_time() - cpu_start
        atomic_bytes(folder/"translations.jsonl", jsonl_bytes(translations.values()))
        translation_timing = folder / "translation_execution.json"
        if args.phase == "retrieval":
            prior_translation = sealed(translation_timing) if translation_timing.is_file() else {}
            translation_seconds = prior_translation.get("wall_seconds")
            translation_cpu = prior_translation.get("cpu_seconds")
            load_seconds = prior_translation.get("load_seconds")
        else:
            save(translation_timing, dict(wall_seconds=translation_seconds, cpu_seconds=translation_cpu,
                                          load_seconds=load_seconds))
        if args.phase == "translate":
            ofat.write_once(folder/"translation_complete.json", dict(signature=signature, rows=len(translations),
                                                                      sha256=file_hash(folder/"translations.jsonl")))
            if args.estimate:
                # Прогрев не экстраполируется на каждый запрос.
                warmup = load_seconds or 0
                estimate = dict(questions=len(pairs), translations=len(translations), translator_load_seconds=load_seconds,
                                sample_wall_seconds=translation_seconds,
                                estimated_full_translation_seconds=warmup+max(0, translation_seconds-warmup)*300/len(pairs))
                save(folder/"estimate.json", estimate)
                print(json.dumps(estimate, ensure_ascii=False))
            print(f"{experiment}: сохранено переводов {len(translations)}")
            return 0
        phase[0] = "retrieval_setup"
        guard()
        runtime = stack.enter_context(closing(open_runtime(args)))
        version = evaluator_version()
        registry = json.loads(REGISTRY.read_bytes())
        from calibration.comp_ret_006 import check_runtime
        check_runtime(registry, dict(retrieval_version=runtime.cache_identity, metric_version=version, provenance=runtime.provenance))
        qids = {pair["question_id"] for pair in pairs}
        prior = None if args.fresh_latency else inventory(
            runtime, [row for row in runtime.dataset if row["question_id"] in qids], profiles, version)
        setup = {}
        if args.fresh_latency:
            runtime.cache = FreshCache(runtime.cache)
            runtime.baseline.encoder.cache = FreshEncoder()
            setup = warm_retrieval(runtime)
        phase[0] = "retrieval"
        start = perf_counter()
        cpu_start = process_time()
        rows = retrieve(folder, runtime, pairs, spec, profiles, translations, version, signature, args, guard)
        retrieval_seconds = perf_counter()-start
        retrieval_cpu = process_time()-cpu_start
        if args.semantic_similarity:
            phase[0] = "semantic_proxy"
            semantic_proxy(runtime, translations, guard)
            atomic_bytes(folder/"translations.jsonl", jsonl_bytes(translations.values()))
        phase[0] = "reporting"
        guard()
        meta = ofat.question_metadata(runtime.dataset)
        meta = {pair["question_id"]: meta[pair["question_id"]] for pair in pairs}
        save(folder/"question_meta.json", meta)
        timings = dict(translation_wall_seconds=translation_seconds, retrieval_wall_seconds=retrieval_seconds,
                       translation_cpu_seconds=translation_cpu, retrieval_cpu_seconds=retrieval_cpu,
                       translator_load_seconds=load_seconds, warmup=setup, memory_bytes=memory(),
                       resources=manifest["resources"], cache_bytes=cache_bytes(args.cache_dir), english_cache_before_run=prior,
                       estimate=args.estimate, fresh_latency=args.fresh_latency,
                       end_to_end_note="Сумма задержек этапов, включая сохранённые значения в attributed",
                       **({"estimated_full_seconds": ((translation_seconds or 0) + retrieval_seconds)*300/len(pairs)}
                          if args.estimate else {}))
        if args.estimate:
            save(folder/"estimate.json", dict(signature=signature, questions=len(pairs), **timings))
            print(json.dumps(timings, ensure_ascii=False, indent=2))
            return 0
        cfg = ofat.write_once(folder/"configuration.json", dict(experiment=experiment, spec=json.loads(json.dumps(spec)),
                                       profiles=[item.record() for item in profiles], independent_holdout=False))
        export(folder, cfg, rows, translations.values(), module, meta, timings)
        guard()
        # Монитор ресурсов обновляет memory.json при выходе из контекста.
        hashes = {path.relative_to(folder).as_posix(): file_hash(path)
                  for path in folder.glob("*") if path.is_file() and path.name != "memory.json"
                  and path.suffix in {".json", ".jsonl", ".csv", ".md"}}
        hashes.update({path.relative_to(folder).as_posix(): file_hash(path) for path in (folder / "plots").iterdir()
                       if path.is_file()})
        save(complete, dict(signature=signature, observations=len(rows), translations=len(translations),
                            summary_sha256=file_hash(folder/"summary.json"),
                            translations_sha256=file_hash(folder/"translations.jsonl"),
                            configuration_sha256=file_hash(folder/"configuration.json"),
                            question_meta_sha256=file_hash(folder/"question_meta.json"), files_sha256=hashes))
    return 0


def main(experiment, argv=None):
    args = options(experiment).parse_args(argv)
    try:
        validate_resources(args)
        pairs, data_manifest = core.dataset(args.questions_file)
        profiles = load_frozen_profiles()
        spec = core.experiment_spec(experiment)
        if args.dry_run:
            model = json.loads(core.LOCK.read_bytes())
            cache = dry_cache_plan(args.cache_dir.resolve(), args, 1800)
            print(json.dumps(dict(experiment=experiment, **spec, questions=len(pairs), profiles=len(profiles),
                                  potentially_reusable_english=1800, beams4_shared=True,
                                  translator=dict(model=model["model"], revision=model["revision"]),
                                  retrieval_cache=cache,
                                  independent_holdout=False, english_sha256=core.ENGLISH_SHA),
                             ensure_ascii=False, indent=2))
            return 0
        ofat.paths(args)
        if any(args.output.is_relative_to(path.resolve()) for path in
               (OFAT_OUTPUT, core.ROOT/"artifacts/comparison/COMP-RET-005-INTERACTIONS",
                core.ROOT/"artifacts/comparison/COMP-RET-006-FINAL-VALIDATION")):
            raise ValueError("Укажите отдельный выходной каталог COMP-RET-007")
        main_path = args.translator_main.resolve()
        model = core.model_path(main_path, args.model)
        lock, source = core.model_lock(main_path, model)
        sys.path.insert(0, str(args.comparison_root.resolve()/"src"))
        sys.path.append(str(args.mlflow_deps.resolve()))
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", RAGAS_DO_NOT_TRACK="true",
                          HF_HUB_DISABLE_TELEMETRY="1", MLFLOW_DISABLE_TELEMETRY="true",
                          OMP_NUM_THREADS=str(args.torch_threads), MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                          TOKENIZERS_PARALLELISM="false")
        args.architectures = tuple(item.method for item in profiles)
        args.ofat = True
        blocked = ofat.base.block_external_network()
        print("ПРЕДУПРЕЖДЕНИЕ: ЛОКАЛЬНЫЙ ПЕРЕВОД И RETRIEVAL МОГУТ ЗАНЯТЬ ВРЕМЯ, RAM И МЕСТО НА ДИСКЕ.",
              file=sys.stderr, flush=True)
        with ofat.base.quiet_empty_context_warning():
            return execute(experiment, args, select_sample(pairs) if args.estimate else pairs,
                           data_manifest, lock, source, model, profiles, blocked)
    except KeyboardInterrupt:
        print("Прервано. Для продолжения укажите --resume с тем же каталогом.", file=sys.stderr)
        return 130
    except (OSError, ValueError, ImportError, RuntimeError, MemoryError) as error:
        print(f"COMP-RET-007: {error}", file=sys.stderr)
        return 1
