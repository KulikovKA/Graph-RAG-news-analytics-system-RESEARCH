"""Исполнение OFAT на общем локальном runtime COMP-RET-004."""

import argparse
import asyncio
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter

from comp_ret_004_grid import ARCHITECTURES, SEED, select_questions
import run_comp_ret_002 as base
from run_comp_ret_004 import GIB, ResourceGuard
from .ofat_plan import EXPERIMENTS, controls, digest, plan_counts, selected_profiles, trials


ROOT = base.ROOT
DEFAULT_OUTPUT = ROOT / "artifacts/comparison/COMP-RET-004-OFAT"
SOURCE_REVISION = "71508da6bb5618b213f0a28cc324b652aa8191b6"
SCHEMA = "comp-ret-004-ofat-v1"
OFAT_RUNNER_V1_HASHES = {
    "610032a4515b16ebfe56c0fdfa776f1fac2f0787d2ae348772dbb01add9eb515",
    "ed2b17a3ea89df45ffc7b7ad26cb24a2bedf54215e7d012bcd6d610f9e1d1ff8",
}


def ofat_code(scripts, previous=None):
    from cgraph.comparison.storage import file_sha

    names = {"__init__.py", "_entry.py", "build_report.py", "ofat_evaluate.py", "ofat_plan.py",
             "ofat_report.py", "ofat_runner.py", "run_all.py", "validate_profiles.py"}
    names.update(f"{experiment.directory}.py" for experiment in EXPERIMENTS.values())
    code = {name: file_sha(scripts / "calibration" / name) for name in sorted(names)}
    if previous:
        old_runner = previous.get("ofat_runner.py")
        # Совместимая версия содержит тот же OFAT-код и прежнюю схему checkpoint.
        if old_runner in OFAT_RUNNER_V1_HASHES and previous == dict(code, **{"ofat_runner.py": old_runner}):
            return previous
    return code


def parser(command):
    cli = argparse.ArgumentParser(description=f"COMP-RET-004 OFAT — {command}")
    cli.add_argument("--questions", choices=(300,), type=int, default=300)
    cli.add_argument("--workers", choices=(1, 2, 4, 8), type=int, default=8)
    cli.add_argument("--max-rss-gib", type=float, default=24)
    cli.add_argument("--torch-threads", type=int, default=1)
    cli.add_argument("--min-free-gib", type=float, default=4)
    cli.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    cli.add_argument("--cache-dir", type=Path)
    cli.add_argument("--architecture", choices=("all", *ARCHITECTURES), action="append")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--estimate", action="store_true")
    mode.add_argument("--resume", action="store_true")
    if command == "all":
        cli.add_argument("--experiment", action="append", choices=tuple(EXPERIMENTS))
    if command == "final_validation":
        cli.add_argument("--profiles", type=Path, required=True)
    inputs = base.parser().parse_args([])
    for name in ("comparison_root", "main_root", "calibration_dir", "corpus", "gliner", "mlflow_deps"):
        cli.add_argument("--" + name.replace("_", "-"), default=getattr(inputs, name), type=Path)
    cli.add_argument("--questions-file", default=inputs.questions, type=Path)
    cli.add_argument("--source-run", type=Path, default=ROOT / "artifacts/comparison/COMP-RET-002")
    cli.add_argument("--source-003", type=Path, default=ROOT / "artifacts/comparison/COMP-RET-003")
    return cli


def paths(args):
    args.output = args.output.resolve()
    args.cache_dir = (args.cache_dir or args.output / "cache").resolve()
    if args.cache_dir == args.output:
        raise ValueError("--cache-dir должен указывать на отдельный каталог")
    args.calibration_dir = (args.calibration_dir or args.comparison_root /
        "artifacts/comparison/COMP-RET-001-Corpus200-live-audit").resolve()
    protected = (args.calibration_dir, args.comparison_root, args.main_root, args.source_run, args.source_003,
                 args.questions_file.parent, args.corpus.parent, args.gliner, args.mlflow_deps,
                 ROOT / "reports", ROOT / "data", ROOT / "contracts", ROOT / "model", ROOT / "scripts")
    for target in (args.output, args.cache_dir):
        if any(target.is_relative_to(path.resolve()) or path.resolve().is_relative_to(target)
               for path in protected):
            raise ValueError(f"Используйте отдельный каталог OFAT: {target}")
        if any(parent.name.upper().startswith("COMP-RET-004")
               and not parent.name.upper().startswith("COMP-RET-004-OFAT")
               and (parent / "manifest.json").is_file()
               for parent in target.parents):
            raise ValueError(f"Каталог принадлежит другому запуску COMP-RET-004: {target}")


def question_metadata(dataset):
    sources = {}
    source_questions = defaultdict(set)
    for question in dataset:
        qid = question["question_id"]
        if qid in sources:
            raise ValueError(f"Повтор идентификатора вопроса: {qid}")
        keys = set(question["document_ids"])
        keys.update(span["document_id"] for span in question["evidence_provenance"])
        if not keys:
            raise ValueError(f"У вопроса нет исходных документов: {qid}")
        sources[qid] = keys
        for key in keys:
            source_questions[key].add(qid)
    components, visited_sources = {}, set()
    for qid in sorted(sources):
        queue = deque([qid])
        while queue:
            current = queue.popleft()
            if current in components:
                continue
            components[current] = qid
            for key in sources[current] - visited_sources:
                visited_sources.add(key)
                queue.extend(source_questions[key])
    return {row["question_id"]: dict(category=row["question_type"], component=components[row["question_id"]])
            for row in dataset}


def configuration(name, items):
    methods = tuple(method for method in ARCHITECTURES if any(item.method == method for item in items))
    return dict(experiment=name, axis=EXPERIMENTS[name].axis if name in EXPERIMENTS else None,
                profiles=[item.record() for item in items],
                baselines={item.method: item.key for item in controls(methods)},
                calibration_questions=300, independent_holdout=False,
                source_revision=SOURCE_REVISION)


def scan_plan(command, args):
    methods = args.architecture or ["all"]
    allowed = tuple(method for method in ARCHITECTURES if "all" in methods or method in methods)
    if command == "final_validation":
        items = selected_profiles(json.loads(args.profiles.read_text(encoding="utf-8-sig")), allowed)
        params = configuration(command, items)
        seen = {item.key for item in items} | set(params["baselines"].values())
        counts = dict(logical_configurations=len(items), unique_configurations=len(seen), questions=300,
                      question_configurations=len(seen) * 300)
        return {command: items}, counts
    requested = set(args.experiment or EXPERIMENTS) if command == "all" else {command}
    jobs = {name: trials(name, allowed) for name in EXPERIMENTS if name in requested}
    jobs = {name: items for name, items in jobs.items() if items}
    if not jobs:
        raise ValueError("Нет экспериментальных профилей для выбранных архитектур")
    counts = plan_counts(jobs, allowed)
    return jobs, counts


def write_once(path, payload):
    from cgraph.comparison.storage import checked, save

    canonical = json.loads(json.dumps(payload))
    if path.exists():
        if checked(path) != canonical:
            raise ValueError(f"Несовместимый манифест или план: {path}")
    else:
        save(path, canonical)
    return canonical


def checkpoint(path, qid, signature, keys):
    from cgraph.comparison.storage import checked

    row = checked(path)
    if (row["question_id"] != qid or row["signature"] != signature
            or {item["key"] for item in row["rows"]} != keys
            or len(row["rows"]) != len(keys)
            or any(item["question_id"] != qid for item in row["rows"])):
        raise ValueError(f"Несовместимый checkpoint: {path}")
    return row["rows"]


def job_folder(output, name):
    return output / (EXPERIMENTS[name].directory if name in EXPERIMENTS else name)


def run_questions(pool, pending, workers, work, collect, guard):
    for offset in range(0, len(pending), workers):
        guard()
        batch = pending[offset:offset + workers]
        futures = [pool.submit(work, row) for row in batch]
        for source, future in zip(batch, futures, strict=True):
            collect(source, future.result())


def ensure_baselines(args, runtime, dataset, pool, meta, shared, guard):
    from cgraph.comparison.storage import save
    from tqdm import tqdm
    from .ofat_evaluate import QuestionRun

    expected, out, pending = {}, {}, []
    for item in controls(args.architectures):
        folder = args.output / "baseline" / item.method
        identity = write_once(folder / "manifest.json", dict(shared, control=item.record(), question_meta=meta))
        expected[item.method] = (item, folder, digest(identity))
    for gold in dataset:
        qid = gold["question_id"]
        todo = []
        for method, (item, folder, signature) in expected.items():
            path = folder / "checkpoints" / f"{digest(qid)}.json"
            if path.is_file():
                [out[method, qid]] = checkpoint(path, qid, signature, {item.key})
            else:
                todo.append((method, item, path, signature))
        if todo:
            pending.append((gold, todo))

    async def work_async(gold, todo):
        try:
            engine = QuestionRun(runtime, gold, shared["metric_version"])
            historical = runtime.control(gold["question_id"])
            return [await engine.evaluate(item, historical[method]) for method, item, _, _ in todo]
        except ValueError as error:
            raise ValueError(f"{gold['question_id']}: {error}") from error

    with tqdm(total=len(dataset) * len(expected), initial=len(out), desc="Контрольные профили", unit="вопрос×профиль") as bar:
        def collect(entry, result):
            gold, todo = entry
            qid = gold["question_id"]
            for (method, _, path, signature), row in zip(todo, result, strict=True):
                save(path, dict(question_id=qid, signature=signature, rows=[row]))
                out[method, qid] = row
            bar.update(len(result))

        run_questions(pool, pending, args.workers, lambda entry: asyncio.run(work_async(*entry)), collect, guard)
    for method, (_, folder, signature) in expected.items():
        write_once(folder / "complete.json", dict(signature=signature, questions=len(dataset), method=method))
    return out


def run_job(args, runtime, dataset, pool, meta, shared, guard, memory, controls_by_id, name, items, *, extension=None):
    from cgraph.comparison.storage import checked, file_sha, save
    from tqdm import tqdm
    from .ofat_evaluate import QuestionRun
    from .ofat_report import export_report

    folder = job_folder(args.output, name) if extension is None else extension.folder(args.output, name)
    config = configuration(name, items) if extension is None else extension.configuration(name, items)
    if name == "final_validation":
        config["profiles"].extend(item.record() for item in controls(tuple(config["baselines"])))
    distinct = {item.key: item for item in items}
    for control in controls(tuple(config["baselines"])):
        distinct.setdefault(control.key, control)
    manifest = write_once(folder / "manifest.json", dict(shared, configuration=config, question_meta=meta))
    config = write_once(folder / "configuration.json", config)
    signature = digest(manifest)
    marker = dict(signature=signature, question_configurations=len(dataset) * len(distinct))
    summary = folder / "summary.json"
    if (folder / "complete.json").is_file():
        if not summary.is_file() or checked(folder / "complete.json") != dict(marker, summary_sha256=file_sha(summary)):
            raise ValueError(f"Несовместимый или неполный отчёт: {folder}")
        tqdm.write(f"{name}: checkpoint завершён")
        if extension is not None:
            extension.advance(marker["question_configurations"])
        return

    rows, pending = [], []
    for gold in dataset:
        qid = gold["question_id"]
        path = folder / "checkpoints" / f"{digest(qid)}.json"
        if path.is_file():
            rows.extend(checkpoint(path, qid, signature, set(distinct)))
        else:
            pending.append((gold, path))

    async def work(gold):
        engine_type = QuestionRun if extension is None else extension.engine
        engine = engine_type(runtime, gold, shared["metric_version"])
        output = []
        for key, item in distinct.items():
            guard()
            if key == config["baselines"][item.method]:
                row = controls_by_id[item.method, gold["question_id"]]
            else:
                row = await engine.evaluate(item)
            if extension is not None:
                row = await engine.diagnostics(name, item, row)
            output.append(row)
        return output

    runtime.timings.reset()
    begin = perf_counter()
    with tqdm(total=marker["question_configurations"], initial=len(rows), desc=name, unit="вопрос×профиль") as bar:
        if extension is not None:
            extension.advance(len(rows))

        def collect(entry, result):
            gold, path = entry
            save(path, dict(question_id=gold["question_id"], signature=signature, rows=result))
            rows.extend(result)
            bar.update(len(result))
            if extension is not None:
                extension.advance(len(result))
                done = len(rows) // len(distinct)
                bar.set_postfix(questions_done=done, questions_left=len(dataset) - done,
                                profiles_left=len(distinct) if done < len(dataset) else 0,
                                pairs_left=marker["question_configurations"] - len(rows), refresh=False)

        run_questions(pool, pending, args.workers, lambda entry: asyncio.run(work(entry[0])), collect, guard)
    if len(rows) != marker["question_configurations"]:
        raise ValueError(f"Неполный набор checkpoint: {name}")
    elapsed = perf_counter() - begin
    peaks = memory()
    timings = dict(pipeline_wall_seconds=elapsed, computed_questions=len(pending),
                   peak_rss_bytes=peaks.get(name, peaks["run"]), process_peak_rss_bytes=peaks["run"],
                   phases=runtime.timings.snapshot(), workers=args.workers)
    if extension is None:
        export_report(folder, config, rows, meta, timings)
    else:
        extension.report(folder, config, rows, meta, timings)
    guard()
    save(folder / "complete.json", dict(marker, summary_sha256=file_sha(summary)))


def estimate(args, jobs, counts, runtime, pool, shared, guard, memory, setup):
    from tqdm import tqdm
    from .ofat_evaluate import QuestionRun

    items = {item.key: item for block in jobs.values() for item in block}
    for item in controls(args.architectures):
        items.setdefault(item.key, item)
    sample = select_questions(runtime.dataset, 9)

    async def work(gold):
        engine = QuestionRun(runtime, gold, shared["metric_version"])
        historical = runtime.control(gold["question_id"])
        for item in items.values():
            guard()
            reference = historical[item.method] if item.record()["control"] else None
            await engine.evaluate(item, reference)
        return len(items)

    before = sum(path.stat().st_size for path in args.cache_dir.glob("*.sqlite*") if path.is_file())
    started = perf_counter()
    with tqdm(total=len(sample) * len(items), desc="Оценка OFAT", unit="вопрос×профиль") as bar:
        run_questions(pool, sample, args.workers, lambda gold: asyncio.run(work(gold)),
                      lambda gold, count: bar.update(count), guard)
    wall = perf_counter() - started
    after = sum(path.stat().st_size for path in args.cache_dir.glob("*.sqlite*") if path.is_file())
    ratio = counts["questions"] / len(sample)
    result = dict(plan=counts, sample_questions=len(sample), sample_wall_seconds=wall,
                  setup_seconds=setup, estimated_wall_seconds=setup + wall * ratio,
                  estimated_additional_cache_bytes=int(max(after - before, 0) * ratio),
                  sample_peak_rss_bytes=memory()["run"], free_disk_bytes=shutil.disk_usage(args.cache_dir).free,
                  phases=runtime.timings.snapshot(), workers=args.workers,
                  estimate_basis="Текущая заполненность кеша, 9 вопросов. Время подготовки графиков отдельно.")
    from .ofat_report import save_json

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    save_json(args.output / "estimates" / f"{stamp}-{digest(sorted(items))[:12]}.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def execute(args, command, jobs, counts, blocked, *, extension=None):
    import torch
    from cgraph.comparison.storage import checked, file_sha
    from comp_ret_004_retrieval import open_runtime
    from filelock import FileLock

    torch.set_num_threads(args.torch_threads)
    torch.set_num_interop_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        stack.enter_context(FileLock(str(args.output / ".lock"), timeout=0))
        stack.enter_context(FileLock(str(args.cache_dir / ".ofat-cache.lock"), timeout=0))
        manifest_path = args.output / "manifest.json"
        if args.resume and not manifest_path.is_file():
            raise ValueError("--resume требует существующий манифест OFAT")
        if not manifest_path.is_file() and any(
                not args.cache_dir.is_relative_to(child) and child != args.output / ".lock"
                for child in args.output.iterdir()):
            raise ValueError("Используйте новый output для OFAT")
        if not (args.resume or args.estimate):
            folder_for = job_folder if extension is None else extension.folder
            pending = [name for name in jobs if (folder_for(args.output, name) / "manifest.json").is_file()
                       and not (folder_for(args.output, name) / "complete.json").is_file()]
            if pending:
                raise ValueError(f"Для продолжения экспериментов {', '.join(pending)} укажите --resume")
        phase, check, memory = stack.enter_context(base.watch_memory(int(args.max_rss_gib * GIB), args.output))
        output_guard = ResourceGuard(args, check)

        def guard():
            rss = output_guard()
            if shutil.disk_usage(args.cache_dir).free < args.min_free_gib * GIB:
                raise OSError("Свободное место в каталоге кеша ниже --min-free-gib")
            return rss

        guard()
        started = perf_counter()
        runtime = stack.enter_context(closing(open_runtime(args)))
        setup = perf_counter() - started
        dataset = select_questions(runtime.dataset, 300)
        if len(dataset) != 300:
            raise ValueError("Для OFAT нужны все 300 вопросов")
        meta = question_metadata(dataset)
        scripts = ROOT / "scripts"
        metric_version = digest({name: file_sha(scripts / name) for name in (
            "calibration/ofat_evaluate.py", "comp_ret_004_evaluation.py", "comp_ret_002_metrics.py",
            "comp_ret_003_trials.py",
        )})
        shared = dict(schema=SCHEMA, source_revision=SOURCE_REVISION, provenance=runtime.provenance,
                      retrieval_version=runtime.cache_identity, metric_version=metric_version,
                      seed=SEED, questions=300, independent_holdout=False, cache=str(args.cache_dir),
                      resources=dict(torch_threads=args.torch_threads, blas_threads=1, workers=args.workers))
        if extension is None:
            previous = checked(manifest_path).get("calibration_code") if manifest_path.is_file() else None
            shared["calibration_code"] = ofat_code(scripts, previous)
        else:
            shared = extension.manifest(shared)
        write_once(manifest_path, shared)
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=args.workers))
        if extension is not None:
            extension.prepare(stack, runtime, dataset, shared)
        if args.estimate:
            phase[0] = "estimate"
            estimate(args, jobs, counts, runtime, pool, shared, guard, memory, setup)
        else:
            phase[0] = "baseline"
            controls_by_id = ensure_baselines(args, runtime, dataset, pool, meta, shared, guard)
            for name, items in jobs.items():
                phase[0] = name
                run_job(args, runtime, dataset, pool, meta, shared, guard, memory, controls_by_id, name, items,
                        extension=extension)
            if extension is not None:
                extension.finish(args.output)
            elif command == "all":
                from .ofat_report import build_summary
                build_summary(args.output)
        if blocked:
            raise RuntimeError(f"Заблокированы внешние сетевые вызовы: {blocked}")


def main(command, argv=None):
    cli = parser(command)
    args = cli.parse_args(argv)
    try:
        if any(not math.isfinite(value) or value <= 0
               for value in (args.max_rss_gib, args.min_free_gib, args.torch_threads)):
            raise ValueError("Ресурсные лимиты должны быть конечными и положительными")
        jobs, counts = scan_plan(command, args)
        args.architectures = tuple(method for method in ARCHITECTURES
                                   if any(item.method == method for block in jobs.values() for item in block))
        if args.dry_run:
            print(json.dumps(dict(counts, profiles={name: [item.record() for item in items]
                                                   for name, items in jobs.items()}), ensure_ascii=False, indent=2))
            return 0
        paths(args)
        comparison = args.comparison_root.resolve() / "src"
        if not (comparison / "cgraph/comparison/adapters.py").is_file():
            raise FileNotFoundError(f"Отсутствует локальная инфраструктура COMP-RET-001: {comparison}")
        sys.path.insert(0, str(comparison))
        sys.path.append(str(args.mlflow_deps.resolve()))
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", RAGAS_DO_NOT_TRACK="true",
                          HF_HUB_DISABLE_TELEMETRY="1", MLFLOW_DISABLE_TELEMETRY="true",
                          OMP_NUM_THREADS=str(args.torch_threads), MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                          TOKENIZERS_PARALLELISM="false")
        args.ofat = True
        print("ПРЕДУПРЕЖДЕНИЕ: ЛОКАЛЬНАЯ КАЛИБРОВКА OFAT ИСПОЛЬЗУЕТ CPU, RAM И МЕСТО НА ДИСКЕ.",
              file=sys.stderr, flush=True)
        blocked = base.block_external_network()
        with base.quiet_empty_context_warning():
            execute(args, command, jobs, counts, blocked)
        return 0
    except KeyboardInterrupt:
        print("Прервано. Для продолжения основного прогона используйте --resume с тем же каталогом.", file=sys.stderr)
        return 130
    except (OSError, ValueError, ImportError, RuntimeError, MemoryError) as error:
        print(f"COMP-RET-004 OFAT: {error}", file=sys.stderr)
        return 1
