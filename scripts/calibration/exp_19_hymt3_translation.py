"""Запуск локального EXP-19, восстановление и оценивание FROZEN."""

import asyncio
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from hashlib import sha256
import json
from pathlib import Path
import os
import re
import shutil
import sys
from time import perf_counter

import _entry  # noqa: F401
from filelock import FileLock
import psutil
from tqdm import tqdm

from calibration import hymt3_local as local, ofat_runner as ofat
from calibration.comp_ret_006 import check_runtime
from calibration.groq_study import controls, overlap, runner as exp18
from calibration.interactions.cache import evaluator_version, file_hash
from calibration.interactions.plan import DEFAULT_CACHE
from calibration.ofat_evaluate import QuestionRun
from calibration.ofat_plan import digest
from calibration.ofat_report import atomic_bytes, save_json, sealed
from calibration.retrieval_profiles import REGISTRY, load_frozen_profiles
from calibration.translation_study import core, runner as reuse
from comp_ret_004_retrieval import DiskCache, Timings, open_runtime
from run_comp_ret_004 import GIB, ResourceGuard


ROOT = core.ROOT
OUTPUT = ROOT / "artifacts/comparison/COMP-RET-009-HYMT3"
SMOKE = OUTPUT.with_name(OUTPUT.name + "-SMOKE") / "protocol-v1"
MODES = (*controls.BASELINES, *local.MODELS)
SCHEMA = "comp-ret-009-hymt3-v1"
FIELDS = ("rows", "embedding_overlap", "entity_overlap", "path_overlap")
CODE = (Path(__file__), Path(local.__file__), Path(overlap.__file__), Path(exp18.__file__),
        Path(reuse.__file__), Path(controls.__file__), ROOT / "scripts/calibration/groq_study/provider.py")


def settings(args):
    names = ("threads", "threads_batch", "context_size", "batch_size", "gpu_offload", "parallel")
    values = {name: getattr(args, name) for name in names}
    if (any(values[name] < 1 for name in names if name != "gpu_offload")
            or not 0 <= args.gpu_offload or not 768 <= args.context_size // args.parallel <= 8192):
        raise ValueError("Недопустимые параметры llama.cpp или размер контекста на слот")
    return values


def policy_source(main):
    return main / "src/app/integrations/translation.py"


def policy_identity(path):
    checksum = sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if checksum != json.loads(core.LOCK.read_bytes())["translation_module_sha256_lf"]:
        raise ValueError("Политика MAIN отличается от закреплённой в COMP-RET-007/008")
    return checksum


def cache_key(model, config, question):
    return digest([SCHEMA, model["model_id"], model["gguf_sha256"], model["quantization"],
                   model["metadata"]["tokenizer.chat_template"], config, question])


def smoke_pairs(pairs):
    return [next((p for p in pairs if p["question_type"] == kind and "ХОБЛ" in p["question_ru"]),
                 next(p for p in pairs if p["question_type"] == kind)) for kind in core.COUNTS]


def seal(path, payload):
    save_json(path, dict(payload=payload, sha256=digest(payload)))


def read_translations(folder, pairs, signature):
    path = folder / "translations.jsonl"
    marker = sealed(folder / "translation_complete.json")
    rows = core.jsonl(path)
    expected = {(q["question_id"], mode): q["question_ru"] for q in pairs for mode in local.MODELS}
    actual = {(r["question_id"], r["mode"]): r["question_ru"] for r in rows if not r["temporary"]}
    if (marker != dict(signature=signature, records=len(expected), sha256=file_hash(path))
            or expected != actual or len(rows) != len(expected)):
        raise ValueError("Переводы EXP-19 неполны или повреждены")
    return rows


def translate(folder, pairs, models, binary, config, signature, args):
    if (folder / "translation_complete.json").is_file():
        return read_translations(folder, pairs, signature)
    policy = core.load_main(policy_source(core.MAIN))
    rows = []
    disk = DiskCache(folder / "translation_cache.sqlite", Timings(), namespace=SCHEMA + ":")
    with closing(disk.db):
        with tqdm(total=len(pairs) * len(models), desc="Hy-MT3", unit="вопрос") as bar:
            for mode, model in models.items():
                pending = {}
                for pair in pairs:
                    qid, question = pair["question_id"], pair["question_ru"]
                    address = cache_key(model, config, question)
                    key = [qid, mode, address]
                    path = folder / "translation_checkpoints" / f"{digest(key)}.json"
                    previous = reuse.checkpoint(path, signature, key)
                    if previous is not None:
                        rows.append(previous)
                        bar.update()
                        continue
                    pending.setdefault(address, []).append((pair, key, path))

                def persist(address, observation, from_cache):
                    for index, (pair, key, path) in enumerate(pending[address]):
                        row = dict(observation, question_id=pair["question_id"], question_type=pair["question_type"],
                                   question_ru=pair["question_ru"], mode=mode, model_id=model["model_id"],
                                   prompt_id="tencent-general-en", cache_key=address, cache_hit=from_cache or index > 0)
                        seal(path, dict(signature=signature, key=key, rows=row))
                        rows.append(row)
                        bar.update()

                work = []
                for address in pending:
                    cached = disk.get("translation", address)
                    if cached is None:
                        work.append(address)
                    else:
                        persist(address, cached, True)
                if not work:
                    continue
                logs = folder / "server_logs"
                logs.mkdir(exist_ok=True)
                session = f"{mode}-{len(list(logs.glob(mode + '-*.log'))):04d}"
                with local.serve(binary, model, config["server"], args, logs / f"{session}.log") as (client, stats, guard):
                    try:
                        rendered = client.post("/apply-template", json=dict(messages=local.messages(local.WARMUP)))
                        rendered.raise_for_status()
                        stats["rendered_warmup_prompt"] = rendered.json()["prompt"]
                        if local.PROMPT + local.WARMUP not in stats["rendered_warmup_prompt"]:
                            raise ValueError("Шаблон llama.cpp изменил текст сообщения user")
                        stats["warmup"] = local.translate(client, local.WARMUP, policy)
                        if stats["warmup"]["special_tokens"] or stats["warmup"]["finish_reason"] != "stop":
                            raise ValueError("Некорректный warm-up Hy-MT3")
                        start = perf_counter()
                        stats["new_translations"] = 0

                        def run(address):
                            question = pending[address][0][0]["question_ru"]
                            return local.translate(client, question, policy)

                        def collect(address, observation):
                            stats["new_translations"] += 1
                            disk.put("translation", address, observation)
                            persist(address, observation, False)

                        pool = ThreadPoolExecutor(max_workers=args.parallel)
                        try:
                            ofat.run_questions(pool, work, args.parallel, run, collect, guard)
                        finally:
                            pool.shutdown(wait=False, cancel_futures=True)
                            stats["translation_wall_seconds"] = perf_counter() - start
                    finally:
                        save_json(logs / f"{session}.json", dict(stats, mode=mode))
    rows.sort(key=lambda row: (row["mode"], row["question_id"]))
    path = folder / "translations.jsonl"
    atomic_bytes(path, reuse.jsonl_bytes(rows))
    seal(folder / "translation_complete.json", dict(signature=signature, records=len(rows), sha256=file_hash(path)))
    return read_translations(folder, pairs, signature)


async def evaluate(runtime, gold, pair, profiles, translations, archived, marian, version, guard):
    qid = pair["question_id"]
    result = {field: [] for field in FIELDS}
    result["rows"].extend(archived[qid, profile.method, mode] for profile in profiles for mode in controls.BASELINES)
    packets = {}
    for mode in local.MODELS:
        row = translations[qid, mode]
        text = row["translated_en"]
        if text is not None and text in packets:
            packet = packets[text]
            for field in FIELDS:
                for prior in packet[field]:
                    fresh = dict(prior, mode=mode, model_id=row["model_id"])
                    if field == "rows":
                        fresh["timing"] = dict(prior["timing"], identical_query_reused=True,
                                               translation_latency=row["api_seconds"])
                    result[field].append(fresh)
            continue
        packet = await exp18.evaluate_question(runtime, gold, pair, profiles, translations, {},
                                               {}, version, False, guard, only_mode=mode)
        if text is not None:
            packets[text] = packet
        for field in FIELDS:
            result[field].extend(packet[field])
    original = pair["question_en"]
    reference = QuestionRun(runtime, dict(gold, question=original), version)
    for mode in (controls.MARIAN_2, controls.MARIAN_4):
        text = marian[qid, mode]["translated_en"]
        if text is not None:
            guard()
            engine = QuestionRun(runtime, dict(gold, question=text), version)
            embedding, entities, paths = overlap.diagnose(runtime, dict(gold, question=original),
                                                          text, engine, reference, profiles)
            result["embedding_overlap"].append(dict(embedding, question_id=qid, mode=mode))
            result["entity_overlap"].extend(dict(r, question_id=qid, mode=mode) for r in entities)
            result["path_overlap"].extend(dict(r, question_id=qid, mode=mode) for r in paths)
    return result


def retrieval(args, pairs, profiles, rows, archived, marian, signature):
    folder = args.output
    ofat.paths(args)
    archived = {(r["question_id"], r["method"], r["mode"]): r for r in archived}
    comparison = args.comparison_root.resolve() / "src"
    if not (comparison / "cgraph/comparison/storage.py").is_file():
        raise ValueError(f"Отсутствует checkout evaluator: {comparison}")
    sys.path.insert(0, str(comparison))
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
    start = perf_counter()
    with ExitStack() as stack:
        stack.enter_context(FileLock(str(args.cache_dir / ".ofat-cache.lock"), timeout=0))
        stack.enter_context(ofat.base.quiet_empty_context_warning())
        phase, check, memory = stack.enter_context(ofat.base.watch_memory(args.max_rss_gib * GIB, folder))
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
        check_runtime(json.loads(REGISTRY.read_bytes()), dict(retrieval_version=runtime.cache_identity, metric_version=version,
                                            provenance=runtime.provenance))
        gold = {row["question_id"]: row for row in runtime.dataset}
        meta = ofat.question_metadata(runtime.dataset)
        save_json(folder / "question_meta.json", meta)
        translations = {(r["question_id"], r["mode"]): r for r in rows}
        expected = {(mode, trial.key) for mode in MODES for trial in profiles}
        phase[0] = "retrieval"

        def work(pair):
            return asyncio.run(evaluate(runtime, gold[pair["question_id"]], pair, profiles, translations,
                                        archived, marian, version, guard))

        with ThreadPoolExecutor(max_workers=args.workers) as pool, tqdm(total=len(pairs) * len(expected),
                                                                       desc="Retrieval") as bar:
            def collect(pair, packet):
                qid = pair["question_id"]
                validate_packet(packet, qid, expected)
                seal(checkpoint_path(folder, qid), dict(signature=signature, key=qid, rows=packet))
                bar.update(len(expected))

            pending = []
            for pair in pairs:
                qid = pair["question_id"]
                packet = reuse.checkpoint(checkpoint_path(folder, qid), signature, qid)
                if packet is None:
                    pending.append(pair)
                else:
                    validate_packet(packet, qid, expected)
                    bar.update(len(expected))
            ofat.run_questions(pool, pending, args.workers, work, collect, guard)
        if blocked:
            raise RuntimeError(f"Заблокированы сетевые обращения: {blocked}")
        seal(folder / "retrieval_complete.json",
                  dict(signature=signature, observations=len(pairs) * len(expected),
                       elapsed_this_execution=perf_counter() - start, retrieval_peak_rss_bytes=memory()))


def checkpoint_path(folder, qid):
    return folder / "checkpoints" / f"{digest(qid)}.json"


def validate_packet(packet, qid, expected):
    rows = packet["rows"]
    if (len(rows) != len(expected) or {(r["mode"], r["key"]) for r in rows} != expected
            or any(r["question_id"] != qid for r in rows)):
        raise ValueError(f"Неполный checkpoint retrieval: {qid}")


def write_once(path, record):
    record = json.loads(json.dumps(record))
    if path.exists() and sealed(path) != record:
        raise ValueError(f"Несовместимый манифест: {path}")
    if not path.exists():
        seal(path, record)
    return record


def preflight_retrieval(args):
    ofat.paths(args)
    paths = (args.comparison_root / "src/cgraph/comparison/storage.py", args.main_root,
             args.mlflow_deps, args.gliner, args.corpus, args.calibration_dir,
             args.source_run / "manifest.json", args.source_003 / "manifest.json")
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError("Не найдены зависимости FROZEN retrieval: " + ", ".join(missing))


def main():
    cli = ofat.parser("EXP-19")
    cli.set_defaults(cache_dir=DEFAULT_CACHE)
    cli.add_argument("--smoke-test", action="store_true")
    cli.add_argument("--llama-server", type=Path)
    cli.add_argument("--models-dir", type=Path, default=Path.home() / "models")
    for name, default in (("threads", 8), ("threads_batch", 8), ("context_size", 2048),
                          ("batch_size", 512), ("gpu_offload", 0), ("parallel", 1)):
        cli.add_argument("--" + name.replace("_", "-"), default=default, type=int)
    args = cli.parse_args()
    reuse.validate_resources(args)
    if args.max_rss_gib > 24 or args.min_free_gib < 4 or args.torch_threads != 1:
        raise ValueError("EXP-19: лимит 24 GiB RSS, резерв 4 GiB и один поток Torch")
    args.output = SMOKE if args.smoke_test else OUTPUT
    server = settings(args)
    pairs, dataset = core.dataset(args.questions_file)
    profiles = load_frozen_profiles()
    archived, marian, control_identity = controls.load(pairs, profiles)
    if args.smoke_test:
        pairs = smoke_pairs(pairs)
    else:
        preflight_retrieval(args)
    binary = local.server_binary(args.llama_server)
    version = local.probe(binary, "--version")
    devices = local.probe(binary, "--list-devices")
    if args.gpu_offload and not re.search(r"(?m)^\s+\S+:", devices):
        raise ValueError("llama.cpp не обнаружил устройство GPU offload")
    host = dict(cpu=os.environ.get("PROCESSOR_IDENTIFIER"), logical_cpus=psutil.cpu_count(),
                physical_cpus=psutil.cpu_count(logical=False), total_ram=psutil.virtual_memory().total,
                llama_devices=devices, backend="CPU" if not args.gpu_offload else "GPU offload")
    policy = policy_source(core.MAIN)
    config = dict(experiment="EXP-19", modes=list(MODES), prompt=local.PROMPT, prompt_hash=digest(local.PROMPT),
                  validation=dict(name="COMP-RET-008", main_sha256=policy_identity(policy),
                                  policy_sha256=file_hash(CODE[-1])), generation=local.GENERATION,
                  llama_cpp=version, llama_binary_sha256=file_hash(binary), server=server,
                  adapter=digest([file_hash(Path(local.__file__)), file_hash(Path(__file__))]))
    print("ПРЕДУПРЕЖДЕНИЕ: ПРОВЕРКА ЧИТАЕТ ВСЕ ЧЕТЫРЕ GGUF. МОДЕЛИ ЗАГРУЖАЮТСЯ ПО ОЧЕРЕДИ.", flush=True)
    inventory = local.inventory(args.models_dir.resolve())
    counts = dict(questions=len(pairs), translations=len(pairs) * 4,
                  retrieval=0 if args.smoke_test else 7200, controls=0 if args.smoke_test else 5400,
                  total=0 if args.smoke_test else 12600, external_requests=0)
    print(dict(counts, host=host, llama_cpp=version), flush=True)
    if args.dry_run or args.estimate:
        if args.estimate:
            from calibration.build_hymt3_translation_report import estimate

            print(estimate(SMOKE), flush=True)
        return
    manifest = dict(schema=SCHEMA, configuration=config, dataset=dataset, controls=control_identity,
                    models=inventory, profiles=[p.record() for p in profiles], counts=counts,
                    qids=[q["question_id"] for q in pairs], category_counts=dict(Counter(q["question_type"] for q in pairs)),
                    registry_sha256=file_hash(REGISTRY), independent_holdout=False, smoke=args.smoke_test,
                    code={p.name: file_hash(p) for p in CODE},
                    resources=dict(workers=args.workers, torch_threads=1, blas_threads=1,
                                   max_rss_gib=args.max_rss_gib, min_free_gib=args.min_free_gib))
    folder = args.output
    folder.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUTPUT.parent / ".comp-ret-009.lock"), timeout=0):
        if args.smoke_test and (folder / "translation_complete.json").is_file():
            previous = sealed(folder / "manifest.json")
            current_contract = {k: v for k, v in config.items() if k != "adapter"}
            previous_contract = {k: v for k, v in previous["configuration"].items() if k != "adapter"}
            if (previous_contract != current_contract or previous["models"] != inventory
                    or previous["dataset"] != dataset or previous["qids"] != manifest["qids"]
                    or previous["code"][Path(local.__file__).name] != file_hash(Path(local.__file__))):
                raise ValueError("Завершённый smoke относится к другой конфигурации")
            manifest = previous
            config = previous["configuration"]
        manifest = write_once(folder / "manifest.json", manifest)
        write_once(folder / "configuration.json", config)
        inventory_path = folder / "model_inventory.json"
        if inventory_path.exists():
            previous = sealed(inventory_path)
            if previous["models"] != inventory or previous["llama_cpp"] != version:
                raise ValueError("Инвентаризация GGUF отличается от предыдущей")
        else:
            write_once(inventory_path, dict(models=inventory, host=host, llama_cpp=version))
        signature = digest(manifest)
        rows = translate(folder, pairs, inventory, binary, config, signature, args)
        if args.smoke_test:
            from calibration.build_hymt3_translation_report import performance

            timings, memory = performance(folder, rows)
            save_json(folder / "timings.json", timings)
            save_json(folder / "memory.json", memory)
            print(timings, flush=True)
        elif not (folder / "retrieval_complete.json").exists():
            print("ПРЕДУПРЕЖДЕНИЕ: ПОЛНЫЙ RETRIEVAL EXP-19 МОЖЕТ ЗАНЯТЬ НЕСКОЛЬКО ЧАСОВ.", flush=True)
            retrieval(args, pairs, profiles, rows, archived, marian, signature)


if __name__ == "__main__":
    main()
