"""Локальная полная и последовательная калибровка COMP-RET-004."""

import argparse
import asyncio
from contextlib import ExitStack, closing
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import json
import math
import os
import shutil
import subprocess
import sys

import comp_ret_004_grid as grid
import run_comp_ret_002 as base


PUBLISHED = "815b9966a9bb721b94a9f83f2a030fda347d715b"
LEGACY_FULL = "1c6bc0c8058a4bdc310cf4ae9e9b093d1d721289"
GIB = 1024**3


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mode", choices=("full", "staged"), default="full")
    cli.add_argument("--grid", choices=tuple(grid.GRIDS), default="full",
                     help="Набор значений параметров (по умолчанию full)")
    special = cli.add_mutually_exclusive_group()
    special.add_argument("--dry-run", action="store_true", help="Посчитать план без моделей и создания output")
    special.add_argument("--estimate", action="store_true", help="Измерить скорость на 9 вопросах и оценить полный план")
    special.add_argument("--smoke", action="store_true", help="Ограниченный прогон на 9 вопросах")
    cli.add_argument("--confirm-full", action="store_true", help="Разрешить полный перебор выбранной сетки")
    cli.add_argument("--questions", choices=(9, 90, 300), type=int,
                     help="Число вопросов. По умолчанию 300 для full и 90 для staged")
    cli.add_argument("--architecture", choices=("all", *grid.ARCHITECTURES), action="append",
                     help="Повторяемый фильтр методов")
    cli.add_argument("--stage", choices=("all", *grid.STAGES), default="all",
                     help="Последняя фаза staged. Предыдущие фазы выполняются последовательно")
    cli.add_argument("--workers", choices=(1, 2, 4, 8), default=4, type=int)
    cli.add_argument("--torch-threads", type=int, help="Число внутренних потоков PyTorch, по умолчанию 8/workers")
    cli.add_argument("--max-rss-gib", type=float, default=24)
    cli.add_argument("--min-free-gib", type=float, default=4)
    cli.add_argument("--max-trials", type=int, help="Ограничить число логических конфигураций на весь прогон")
    cli.add_argument("--stop-after", type=int, help="Остановиться после N новых завершённых блоков (код 75)")
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--output", type=Path)
    inputs = base.parser().parse_args([])
    for name in ("comparison_root", "main_root", "calibration_dir", "corpus", "gliner", "mlflow_deps"):
        cli.add_argument("--" + name.replace("_", "-"), default=getattr(inputs, name), type=Path)
    cli.add_argument("--questions-file", default=inputs.questions, type=Path)
    cli.add_argument("--source-run", type=Path, default=base.ROOT / "artifacts/comparison/COMP-RET-002")
    cli.add_argument("--source-003", type=Path, default=base.ROOT / "artifacts/comparison/COMP-RET-003")
    return cli


def options(argv):
    cli = parser()
    args = cli.parse_args(argv)
    if args.stage != "all" and (args.mode != "staged" or args.smoke or args.estimate):
        cli.error("--stage доступен в режиме staged")
    if args.mode == "full" and not any((args.dry_run, args.estimate, args.smoke, args.confirm_full)):
        cli.error("--mode full требует --confirm-full")
    if args.estimate and (args.mode != "full" or args.resume or args.stop_after):
        cli.error("--estimate использует отдельный output и прогнозирует полный перебор выбранной сетки")
    if args.smoke and args.questions not in (None, 9):
        cli.error("--smoke требует --questions 9")
    args.questions = args.questions or (9 if args.smoke else 300 if args.mode == "full" else 90)
    args.torch_threads = args.torch_threads if args.torch_threads is not None else max(1, 8 // args.workers)
    limits = (args.max_rss_gib, args.min_free_gib, args.torch_threads, args.max_trials, args.stop_after)
    if any(value is not None and (not math.isfinite(value) or value <= 0) for value in limits):
        cli.error("Лимиты должны быть конечными и положительными")
    methods = args.architecture or ["all"]
    args.architectures = tuple(method for method in grid.ARCHITECTURES if "all" in methods or method in methods)
    name = "smoke" if args.smoke else "estimate" if args.estimate else args.mode
    if args.grid != "full":
        name = f"{args.grid}-{name}"
    args.output = (args.output or base.ROOT / "artifacts/comparison" / f"COMP-RET-004-{name}").resolve()
    args.calibration_dir = (args.calibration_dir or args.comparison_root /
        "artifacts/comparison/COMP-RET-001-Corpus200-live-audit").resolve()
    if not args.dry_run:
        protected = (args.calibration_dir, args.source_run, args.source_003, args.comparison_root,
                     args.main_root, base.ROOT / "reports", base.ROOT / "data", base.ROOT / "contracts",
                     args.gliner, args.mlflow_deps, args.questions_file.parent, args.corpus.parent)
        if any(args.output.is_relative_to(path.resolve()) for path in protected):
            cli.error("--output должен быть отдельным каталогом COMP-RET-004")
    return args


def stage_names(args):
    return grid.STAGES if args.stage == "all" else grid.STAGES[:grid.STAGES.index(args.stage) + 1]


def planned_blocks(args, representative=False):
    spec = grid.GRIDS[args.grid]
    if representative:
        blocks = grid.representative_blocks(args.architectures, spec, smoke=args.smoke)
    elif args.mode == "full":
        blocks = grid.full_blocks(args.architectures, spec)
    else:
        blocks = (block for method in args.architectures for phase in stage_names(args)
                  for block in grid.staged_blocks(method, phase, grid.control_profile(method), spec))
    return grid.cap_blocks(blocks, args.max_trials)


def describe(args, *, representative=False):
    questions = 9 if representative else args.questions
    result = grid.schedule_counts(planned_blocks(args, representative), questions)
    result["question_category_quotas"] = dict(zip(grid.CATEGORIES, grid.QUOTAS[questions], strict=True))
    spec = grid.GRIDS[args.grid]
    result["grid"] = args.grid
    result["grid_axes"] = spec.axes()
    result["unbudgeted_cutoffs"] = spec.cutoffs
    result["count_semantics"] = (
        "Ключи расписания до проверки совпадений выдачи. Число различных наборов seeds, "
        "путей, окон и вызовов официальных метрик после дедупликации зависит от данных. "
        "Оценка включает один набор метрик на вид выдачи."
    )
    if args.mode == "staged" and not representative:
        result["count_semantics"] += (
            " Для staged ключи между адаптивными фазами показаны на начальных профилях. "
            "Число логических профилей точно, переиспользование по фазам зависит от победителей."
        )
    result["corpus_is_independent_holdout"] = False
    result["control_source_commit"] = PUBLISHED
    return result


class ResourceGuard:
    def __init__(self, args, check_memory):
        import psutil

        self.output, self.reserve = args.output, args.min_free_gib * GIB
        self.process, self.check_memory = psutil.Process(), check_memory

    def __call__(self):
        self.check_memory()
        if shutil.disk_usage(self.output).free < self.reserve:
            raise OSError("Свободное место на диске ниже --min-free-gib")
        return self.process.memory_info().rss / GIB


def selection(block, directory):
    import numpy as np
    from comp_ret_004_evaluation import TOKENS

    with np.load(directory / "aggregate.npz", allow_pickle=False) as data:
        counts = data["counts"]
        sums = data["sums"]
        primary = sums[1, :, 0] / counts[1, :, 0]
        tokens = sums[0, :, TOKENS] / counts[0, :, TOKENS]
        latency = data["p95"]
    methods = np.repeat([head.method for head in block.rankings[:block.ranking_count]], len(block.outputs))[:block.size]
    order = np.lexsort((np.arange(block.size), tokens, latency, -primary))

    def entry(index):
        trial = int(index)
        return {"configuration": block.profile(trial), "block": block.key, "index": trial,
                "multi_hop_all_required_evidence": float(primary[trial]), "p95_latency_seconds": float(latency[trial]),
                "mean_tokens": float(tokens[trial])}

    best = {method: entry(order[positions[0]]) for method in grid.ARCHITECTURES
            if (positions := np.flatnonzero(methods[order] == method)).size}
    scores, positions = np.unique(primary[order], return_index=True)
    return best, {float(score): entry(order[pos]) for score, pos in zip(scores, positions, strict=True)}


def best_key(row):
    return (-row["multi_hop_all_required_evidence"], row["p95_latency_seconds"], row["mean_tokens"],
            row["block"], row["index"])


def assess(args, runtime, states, dataset, guard, plan, *, legacy_templates=False):
    from cgraph.comparison.storage import checked, digest, save
    from comp_ret_004_evaluation import evaluate_block
    from tqdm import tqdm

    best, candidates = {}, {}
    done = trials = 0
    stopped = False
    total = plan["question_configurations"]
    spec = grid.GRIDS[args.grid]

    @lru_cache(maxsize=32)
    def shared_plan(rankings, outputs, cutoffs):
        payload = dict(rankings=[(r.method, r.paths, r.fusion) for r in rankings], outputs=outputs)
        if not legacy_templates:
            payload["cutoffs"] = cutoffs
        payload = json.loads(json.dumps(payload))
        key = digest(payload)
        path = args.output / "plans" / f"{key}.json"
        if path.exists():
            if checked(path) != payload:
                raise ValueError(f"Повреждён общий план: {key}")
        else:
            save(path, payload)
        return key

    with tqdm(total=total, desc="COMP-RET-004", unit="вопрос×профиль", unit_scale=True) as bar:
        def finish(block):
            nonlocal done, trials
            directory = args.output / "blocks" / block.key
            descriptor = directory / "plan.json"
            profile = dict(key=block.key, graph=list(block.graph) if block.graph else None,
                           template=shared_plan(block.rankings, block.outputs, block.cutoffs), size=block.size)
            if descriptor.exists() and checked(descriptor) != profile:
                raise ValueError(f"План checkpoint изменился: {block.key}")
            if not descriptor.exists():
                save(descriptor, profile)
            fresh = not (directory / "aggregate.npz").exists()
            if fresh:
                bar.set_postfix_str(block.key, refresh=False)
                evaluate_block(block, runtime, states, dataset, args.workers, directory, guard, bar)
                done += 1
            else:
                bar.update(len(dataset) * block.size)
            if args.estimate:
                winners, frontier = {}, {}
            else:
                winners, frontier = selection(block, directory)
            for score, result in frontier.items():
                if score not in candidates or best_key(result) < best_key(candidates[score]):
                    candidates[score] = result
            trials += block.size
            return winners

        if args.mode == "full" or args.smoke:
            for block in planned_blocks(args, args.smoke or args.estimate):
                for method, row in finish(block).items():
                    if method not in best or best_key(row) < best_key(best[method]):
                        best[method] = row
                if args.stop_after is not None and done >= args.stop_after and trials < plan["logical_configurations"]:
                    stopped = True
                    break
        else:
            for method in args.architectures:
                anchor = grid.control_profile(method)
                for phase in stage_names(args):
                    left = args.max_trials - trials if args.max_trials else None
                    winner = None
                    for block in grid.cap_blocks(grid.staged_blocks(method, phase, anchor, spec), left):
                        row = finish(block)[method]
                        if winner is None or best_key(row) < best_key(winner):
                            winner = row
                        if args.stop_after is not None and done >= args.stop_after and trials < plan["logical_configurations"]:
                            stopped = True
                            break
                    if winner:
                        anchor = winner["configuration"]
                        best[method] = winner
                    if stopped:
                        break
                if stopped:
                    break
    pareto, fastest = [], math.inf
    for row in sorted(candidates.values(), key=best_key):
        if row["p95_latency_seconds"] < fastest:
            pareto.append(row)
            fastest = row["p95_latency_seconds"]
    return best, pareto, trials, stopped


def estimate_result(args, runtime, plan, measured, setup, elapsed, warmup, memory):
    from statistics import mean, median

    timing = runtime.timings.snapshot()
    phases = {}
    counts = measured["scheduled_operations"]
    full = plan["scheduled_operations"]
    scales = {
        "ner": "ner", "embeddings": "query_embedding_consumers", "dense": "dense_base_rankings",
        "bm25": "bm25_base_rankings", "linking": "entity_linking_seed_profiles",
        "linking_matrix": "entity_linking_matrices", "linking_order": "entity_linking_thresholds",
        "bm25_final": "bm25_final_rankings", "dense_final": "dense_final_rankings",
        "evidence": "evidence_batches", "rerank": "path_reranking", "rrf": "rrf",
        "packing": "context_packing", "metrics": "metric_evaluations",
        "writing_cache": "bfs_keys", "writing": "bfs_keys", "writing_results": "context_packing",
    }
    bfs_values = []
    for name, result in timing.items():
        samples, number = result["samples_seconds"], result["count"]
        factor = full.get(scales.get(name), 0) / max(1, counts.get(scales.get(name), 0))
        p50, p95 = median(samples), sorted(samples)[math.ceil(len(samples) * 0.95) - 1]
        phases[name] = dict(sample_count=number, p50_seconds=p50, p95_seconds=p95,
                            sample_mean_seconds=result["total_seconds"] / number,
                            estimated_worker_seconds=result["total_seconds"] * factor,
                            estimated_p95_worker_seconds=p95 * number * factor)
        if name.startswith("bfs_"):
            bfs_values.extend(samples)
    if bfs_values:
        phases["bfs"] = dict(sample_count=len(bfs_values), p50_seconds=median(bfs_values),
                             p95_seconds=sorted(bfs_values)[math.ceil(len(bfs_values) * 0.95) - 1],
                             estimated_worker_seconds=mean(bfs_values) * full.get("bfs_keys", 0),
                             estimated_p95_worker_seconds=max(bfs_values) * full.get("bfs_keys", 0))
    capacity = max(1.0, sum(phase["sample_mean_seconds"] * phase["sample_count"] for phase in phases.values()
                             if "sample_mean_seconds" in phase) / max(elapsed, 1e-9))
    capacity = min(args.workers, capacity)
    sum_phases = [row for key, row in phases.items() if not key.startswith("bfs_")]
    average_seconds = sum(row["estimated_worker_seconds"] for row in sum_phases)
    upper_seconds = sum(row["estimated_p95_worker_seconds"] for row in sum_phases)
    sample_worker_seconds = sum(row["total_seconds"] for row in timing.values())
    overhead = max(0.0, elapsed - sample_worker_seconds / capacity)
    extrapolated_overhead = overhead * plan["question_configurations"] / max(1, measured["question_configurations"])
    output_bytes = sum(path.stat().st_size for path in (args.output / "blocks").rglob("*") if path.is_file())
    cache_bytes = sum(path.stat().st_size for path in (args.output / "cache").rglob("*") if path.is_file())
    ratio = plan["logical_configurations"] / max(1, measured["logical_configurations"])
    cache_ratio = full.get("bfs_keys", 0) / max(1, counts.get("bfs_keys", 0)) if full.get("bfs_keys") else (
        args.questions / 9)
    from comp_ret_004_evaluation import GROUPS, PACKED, PREFIX

    graph_block_bytes = max((
        (block.size * len(PACKED) + block.ranking_count * len(block.cutoffs) * len(PREFIX))
        * (20 * len(GROUPS) + 8 * args.workers) + 16 * args.questions * block.size
        for block in planned_blocks(args)
    ), default=0)
    return dict(plan=plan, sample=measured, phases=phases, workers=args.workers, setup_seconds=setup,
                warmup_seconds=warmup, sample_elapsed_seconds=elapsed, measured_worker_capacity=capacity,
                extrapolated_overhead_seconds=extrapolated_overhead,
                wall_time_seconds=setup + warmup + average_seconds / capacity + extrapolated_overhead,
                p95_scenario_wall_time_seconds=setup + warmup + upper_seconds / capacity + extrapolated_overhead,
                sample_peak_rss_bytes=memory["run"], estimated_peak_rss_bytes=memory["run"] + graph_block_bytes,
                estimated_results_bytes=int(output_bytes * ratio), estimated_cache_bytes=int(cache_bytes * cache_ratio),
                estimated_peak_checkpoint_bytes=graph_block_bytes, free_bytes=shutil.disk_usage(args.output).free,
                caveat="Экстраполяция по 9 вопросам и четырём сочетаниям BFS. Эквивалентность, "
                       "загрузка воркеров, остаточный overhead и сжатие зависят от профилей и корпуса.")


def final_report(args, runtime, states, dataset, best, pareto, trials, guard, manifest, memory):
    import numpy as np
    from cgraph.comparison.storage import checked, digest, save
    from comp_ret_003_stats import compare_architectures
    from comp_ret_004_evaluation import GROUPS, PACKED, PREFIX, profile_detail, window_references
    from tqdm import tqdm

    def control_row(name, data):
        view = data["views"]["tokens4096"]
        context = data.get("contexts", {}).get("4096", {})
        windows = context.get("windows", ())
        ranking = data.get("ranking")
        metrics = dict(view["metrics"], **data.get("diagnostics", {}), **data.get("timing", {}))
        for field in ("tokens", "documents", "fill_fraction", "packing_seconds"):
            if field in view:
                metrics[field] = view[field]
            elif field in context:
                metrics[field] = context[field]
        if ranking is not None:
            metrics["documents"] = len(windows)
            metrics["fill_fraction"] = context["tokens"] / 4096
            metrics["latency_seconds"] = data["latency_seconds"]
        return dict(metrics=metrics, unavailable=view.get("unavailable", {}),
                    ranking=window_references(ranking) if ranking is not None else None,
                    context=window_references(windows) if ranking is not None else None,
                    control=f"{name}:COMP-RET-003" if ranking is None else f"{name}:COMP-RET-002")

    comparisons = []
    for gold in tqdm(dataset, desc="Финалисты и контроли", unit="вопрос"):
        qid = gold["question_id"]
        path = args.output / "final" / f"{digest(qid)}.json"
        if path.is_file():
            rows = checked(path)
        else:
            rows = {f"{name}:control": control_row(name, row)
                    for name, row in runtime.control(qid).items() if name in args.architectures}
            for name, result in best.items():
                rows[name] = asyncio.run(profile_detail(runtime, states[qid], gold, result["configuration"], guard))
            save(path, rows)
        for method, row in rows.items():
            comparisons.append(dict(row["metrics"], question_id=qid, method=method, view="tokens0"))
    paired = {}
    multi_hop = {row["question_id"] for row in dataset if len(row["evidence_provenance"]) > 1}
    for label, rows in (("all", comparisons),
                        ("multi_hop", [row for row in comparisons if row["question_id"] in multi_hop])):
        statistics, sources = compare_architectures(rows, dataset, samples=10000, seed=grid.SEED)
        paired[label] = dict(rows=statistics, source_dependence=sources)
    save(args.output / "statistics.json", dict(cohorts=paired,
        comparison="Реальные бюджеты финалистов указаны в summary; контрольные профили используют 4096 токенов. "
                   "Сравнения исследовательские, с отбором на тех же вопросах."))
    for row in best.values():
        path = args.output / "blocks" / row["block"] / "aggregate.npz"
        with np.load(path, allow_pickle=False) as data:
            trial = row["index"]
            values, counts = data["sums"][:, trial], data["counts"][:, trial]
            row["metrics_by_group"] = {
                group: {field: {"mean": float(values[i, j] / counts[i, j]) if counts[i, j] else None,
                                "n": int(counts[i, j])}
                        for j, field in enumerate(PACKED)}
                for i, group in enumerate(GROUPS)
            }
            row["p50_latency_seconds"] = float(data["p50"][trial])
    save(args.output / "summary.json", dict(grid=args.grid, best=best, pareto=pareto, logical_configurations=trials,
        questions=len(dataset), memory_bytes=memory(), packed_fields=PACKED, unbudgeted_fields=PREFIX,
        unbudgeted_cutoffs=grid.GRIDS[args.grid].cutoffs, groups=GROUPS, timings=runtime.timings.snapshot(),
        aggregates="blocks/<block>/aggregate.npz; sums/counts, prefix_sums/prefix_counts, p50, p95. "
                   "Порядок: ranking-major, output-minor, общий шаблон plans/<template>.json из plan.json.",
        latency="Атрибуция общего времени NER, Linking, BFS, доказательств, rerank, RRF и упаковки. "
                "Время rerank отнесено к общему запуску на 100 путях, RRF — среднее по пакету. "
                "Эти значения описывают используемый pipeline калибровки.",
        resource_note="RSS измеряется для всего процесса с общими моделями и очередью воркеров.",
        independent_holdout=False, manifest_sha256=digest(manifest)))


def legacy_code_matches(pins, expected_files):
    if pins.keys() != expected_files.keys():
        return False
    for name, checksum in pins.items():
        # Рабочая копия Windows могла сохранить CRLF до нормализации при commit.
        try:
            original = subprocess.check_output(
                ["git", "-C", str(base.ROOT), "show", f"{LEGACY_FULL}:scripts/{name}"],
                stderr=subprocess.DEVNULL)
        except subprocess.CalledProcessError:
            return False
        variants = (original, original.replace(b"\n", b"\r\n"))
        if not any(sha256(data).hexdigest() == checksum for data in variants):
            return False
    return True


def validate_resume_identity(previous, current):
    if previous.get("grid", "full") != current["grid"]:
        raise ValueError("Checkpoint относится к другой сетке (--grid)")
    if previous == current:
        return current
    if "grid" not in previous and previous.get("schema") == "comp-ret-004-v1":
        old_fields = {key: value for key, value in current.items() if key != "grid"}
        old_plan = {key: value for key, value in current["plan"].items()
                    if key not in {"grid", "unbudgeted_cutoffs"}}
        old_code = previous.get("code", {})
        old_fields.update(schema="comp-ret-004-v1", plan=old_plan, code=old_code)
        if previous == old_fields and legacy_code_matches(old_code, current["code"]):
            return previous
    raise ValueError("Checkpoint относится к другому плану, настройкам или версии кода")


def run(args, plan, blocked):
    import torch
    from cgraph.comparison.storage import checked, digest, file_sha, save
    from comp_ret_004_retrieval import open_runtime
    from filelock import FileLock

    torch.set_num_threads(args.torch_threads)
    torch.set_num_interop_threads(1)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / ".lock"), timeout=0), ExitStack() as stack:
        manifest_path = output / "manifest.json"
        intent_path = output / "intent.json"
        if args.resume and not (manifest_path.is_file() or intent_path.is_file()):
            raise ValueError("--resume требует существующий манифест или intent.json")
        if not args.resume and any(file.name != ".lock" for file in output.iterdir()):
            raise ValueError("Используйте новый output или --resume")
        kind = "estimate" if args.estimate else "smoke" if args.smoke else args.mode
        threads = {"blas": 1, "torch_threads": args.torch_threads, "workers": args.workers}
        identity = dict(schema="comp-ret-004-v2", stage="COMP-RET-004", seed=grid.SEED, control_commit=PUBLISHED,
                        grid=args.grid,
                        run_kind=kind, plan=plan, stages=stage_names(args), methods=args.architectures,
                        requested_questions=args.questions, max_trials=args.max_trials, thread_policy=threads,
                        code={path.name: file_sha(path) for path in sorted(Path(__file__).parent.glob("*comp_ret_004*.py"))})
        identity = json.loads(json.dumps(identity))
        if args.resume:
            previous = checked(manifest_path)["identity"] if manifest_path.exists() else checked(intent_path)
            identity = validate_resume_identity(previous, identity)
        else:
            save(intent_path, identity)
        if args.resume and (output / "complete.json").is_file():
            completed = checked(output / "complete.json")
            if (completed["manifest_sha256"] != digest(checked(manifest_path))
                    or completed["configurations"] != plan["logical_configurations"]
                    or not (output / "summary.json").is_file() or not (output / "statistics.json").is_file()):
                raise ValueError("Несовместимый маркер завершения")
            print(f"COMP-RET-004 уже завершён: {output}")
            return 0
        phase, check, memory = stack.enter_context(base.watch_memory(int(args.max_rss_gib * GIB), output))
        guard = ResourceGuard(args, check)
        guard()
        started = perf_counter()
        runtime = stack.enter_context(closing(open_runtime(args)))
        setup = perf_counter() - started
        dataset = grid.select_questions(runtime.dataset, 9 if args.estimate else args.questions)
        manifest = json.loads(json.dumps(dict(identity=identity, provenance=runtime.provenance,
                       questions=[row["question_id"] for row in dataset], independent_holdout=False)))
        if manifest_path.exists():
            saved = checked(manifest_path)
            if saved != manifest:
                raise ValueError("Входы или происхождение данных отличаются от checkpoint")
            manifest = saved
        else:
            save(manifest_path, manifest)
        states = {row["question_id"]: runtime.prepare(row["question"], row["question_id"]) for row in dataset}
        warmup = 0.0
        if args.estimate:
            phase[0] = "warmup"
            start = perf_counter()
            from comp_ret_004_evaluation import graph_input

            first = next(row for row in runtime.dataset if row["question_id"] not in states)
            warm = runtime.prepare(first["question"], first["question_id"])
            warmed = set()
            for block in planned_blocks(args, representative=True):
                pending = [row for row in block.rankings[:block.ranking_count] if row.method not in warmed]
                if not pending:
                    break
                graph = graph_input(warm, block.graph)
                for head in pending:
                    if head.method not in warmed:
                        warm.rankings(head.method, graph, head.paths, (head.fusion,), top_limit=10)
                        warmed.add(head.method)
            warmup = perf_counter() - start
            runtime.timings.reset()
        phase[0] = "calibration"
        start = perf_counter()
        measured = describe(args, representative=True) if args.estimate or args.smoke else plan
        best, pareto, trials, stopped = assess(
            args, runtime, states, dataset, guard, measured, legacy_templates=identity["schema"] == "comp-ret-004-v1")
        elapsed = perf_counter() - start
        if blocked:
            raise RuntimeError(f"Заблокированы внешние сетевые вызовы: {blocked}")
        if stopped:
            return 75
        if trials != measured["logical_configurations"]:
            raise ValueError("Число оценённых профилей отличается от плана")
        phase[0] = "reporting"
        if args.estimate:
            result = estimate_result(args, runtime, plan, measured, setup, elapsed, warmup, memory())
            save(output / "estimate.json", result)
            print(json.dumps(result, indent=2, ensure_ascii=False))
        else:
            final_report(args, runtime, states, dataset, best, pareto, trials, guard, manifest, memory)
        if blocked:
            raise RuntimeError(f"Заблокированы внешние сетевые вызовы: {blocked}")
        save(output / "complete.json", dict(manifest_sha256=digest(manifest), configurations=trials,
                                          external_network_attempts=0))
    return 0


def main(argv=None):
    args = options(argv)
    plan = describe(args, representative=args.smoke)
    if args.dry_run:
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return 0
    print("ПРЕДУПРЕЖДЕНИЕ: ЛОКАЛЬНАЯ КАЛИБРОВКА МОЖЕТ ПОТРЕБОВАТЬ ЗНАЧИТЕЛЬНОЕ ВРЕМЯ, RAM И МЕСТО НА ДИСКЕ.",
          file=sys.stderr, flush=True)
    comparison_src = args.comparison_root.resolve() / "src"
    if not (comparison_src / "cgraph/comparison/adapters.py").is_file():
        print(f"Отсутствует локальная инфраструктура COMP-RET-001: {comparison_src}", file=sys.stderr)
        return 1
    sys.path.insert(0, str(comparison_src))
    sys.path.append(str(args.mlflow_deps.resolve()))
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", RAGAS_DO_NOT_TRACK="true",
                      HF_HUB_DISABLE_TELEMETRY="1", MLFLOW_DISABLE_TELEMETRY="true",
                      OMP_NUM_THREADS=str(args.torch_threads), MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                      TOKENIZERS_PARALLELISM="false")
    blocked = base.block_external_network()
    try:
        with base.quiet_empty_context_warning():
            return run(args, plan, blocked)
    except KeyboardInterrupt:
        print("Прервано. Для продолжения используйте --resume с тем же планом и --output.", file=sys.stderr)
        return 130
    except (OSError, ValueError, MemoryError, ImportError) as error:
        print(f"COMP-RET-004: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
