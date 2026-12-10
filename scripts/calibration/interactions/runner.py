"""Подключение двухфакторных планов к исполнению OFAT."""

import json
import math
import os
from pathlib import Path
import sys

from calibration import ofat_runner as ofat
from calibration.ofat_plan import digest
from calibration.ofat_report import sealed
from comp_ret_004_grid import GRAPH_METHODS
from .cache import CacheMonitor, cache_bytes, dry_cache_plan, file_hash, inventory
from .plan import (DEFAULT_CACHE, DEFAULT_OUTPUT, EXPERIMENTS, OFAT_OUTPUT, ROOT, SCHEMA, SOURCE,
                   configuration, plan_counts, select_jobs)


ENTRYPOINTS = ("run_interactions.py", "build_interactions_report.py", "publish_interactions.py",
               *(spec.directory + ".py" for spec in EXPERIMENTS.values()))


def parser(command):
    cli = ofat.parser("interactions")
    cli.description = f"COMP-RET-005 — {command}"
    cli.set_defaults(output=DEFAULT_OUTPUT, cache_dir=DEFAULT_CACHE)
    if command == "all":
        cli.add_argument("--experiment", action="append", choices=tuple(EXPERIMENTS))
    return cli


def jobs_from_args(command, args):
    modes = args.architecture or ["all"]
    allowed = GRAPH_METHODS if "all" in modes else tuple(method for method in GRAPH_METHODS if method in modes)
    requested = (getattr(args, "experiment", None) or tuple(EXPERIMENTS)) if command == "all" else (command,)
    jobs = select_jobs(requested, allowed)
    if not jobs:
        raise ValueError("Нет профилей для выбранных экспериментов и архитектур")
    args.architectures = tuple(method for method in GRAPH_METHODS
                               if any(item.method == method for items in jobs.values() for item in items))
    return jobs


def complete_jobs(output):
    return [name for name, spec in EXPERIMENTS.items()
            if (output / spec.directory / "complete.json").is_file()]


class Workflow:
    configuration = staticmethod(configuration)

    def __init__(self, args, jobs, counts, blocked):
        from .evaluate import InteractionQuestion

        self.args, self.jobs, self.counts, self.blocked = args, jobs, counts, blocked
        self.engine = InteractionQuestion
        self.bar = None

    @staticmethod
    def folder(output, name):
        return output / EXPERIMENTS[name].directory

    def manifest(self, shared):
        calibration = ROOT / "scripts/calibration"
        files = [*sorted((calibration / "interactions").glob("*.py")),
                 *(calibration / name for name in ENTRYPOINTS), calibration / "ofat_runner.py",
                 calibration / "ofat_plan.py", calibration / "ofat_report.py", calibration / "_entry.py"]
        return dict(shared, schema=SCHEMA, source_revision=SOURCE,
                    calibration_code={path.relative_to(calibration).as_posix(): file_hash(path) for path in files})

    def prepare(self, stack, runtime, dataset, shared):
        from tqdm import tqdm

        self.monitor = CacheMonitor(runtime.cache)
        runtime.cache = self.monitor
        runtime.baseline.encoder.cache.disk = self.monitor
        self.initial = inventory(runtime, dataset, [item for items in self.jobs.values() for item in items],
                                 shared["metric_version"])
        self.seen = {}
        for name, items in self.jobs.items():
            profiles = {item.key for item in items}
            found = {key: self.initial["by_profile"][key] for key in profiles}
            total = len(dataset) * len(profiles)
            self.seen[name] = dict(question_profiles=total, fully_reusable_pairs=sum(found.values()),
                                   new_evaluations=total - sum(found.values()), by_profile=found)
        self.last = self.monitor.snapshot()
        self.start_bytes = cache_bytes(self.args.cache_dir)
        print(json.dumps({"plan": self.counts, "inventory": self.initial, "cache_size_bytes": self.start_bytes},
                         ensure_ascii=False), flush=True)
        if not self.args.estimate:
            self.bar = stack.enter_context(tqdm(total=self.counts["logical_configurations"] * len(dataset),
                                                desc="COMP-RET-005", unit="вопрос×профиль", position=0))

    def advance(self, count):
        if self.bar is not None:
            self.bar.update(count)
            self.bar.set_postfix(remaining=self.bar.total - self.bar.n, refresh=False)

    def report(self, folder, config, rows, meta, timings):
        from .report import export_report

        if self.blocked:
            raise RuntimeError(f"Внешние сетевые вызовы заблокированы: {self.blocked}")
        current = self.monitor.snapshot()
        stage_counts = {kind: {action: count - self.last.get(kind, {}).get(action, 0)
                               for action, count in counters.items()} for kind, counters in current.items()}
        self.last = current
        timing = dict(timings, inventory=self.seen[config["experiment"]], cache=stage_counts,
                      cache_size_bytes=cache_bytes(self.args.cache_dir))
        return export_report(folder, config, rows, meta, timing)

    def finish(self, output):
        from .report import build_summary, load_completed

        if (output / "complete.json").is_file():
            saved = sealed(output / "complete.json")
            if (saved["manifest_sha256"] != file_hash(output / "manifest.json")
                    or saved["summary_sha256"] != file_hash(output / "summary/summary.json")):
                raise ValueError("Хеш завершённого COMP-RET-005 не совпадает")
            return
        names = complete_jobs(output)
        if not names or self.blocked:
            return
        # Отдельный запуск готовит свой отчёт, итоговый охватывает все завершённые эксперименты.
        if self.args.command == "all" or len(names) == len(EXPERIMENTS):
            build_summary(output)
        expected = select_jobs()
        signatures = {}
        for name in names:
            folder = self.folder(output, name)
            load_completed(folder, name)
            if sealed(folder / "configuration.json") == configuration(name, expected[name]):
                signatures[name] = sealed(folder / "complete.json")
        if set(signatures) == set(EXPERIMENTS):
            ofat.write_once(output / "complete.json",
                            dict(schema=SCHEMA, plan=plan_counts(expected), experiments=signatures,
                                 manifest_sha256=file_hash(output / "manifest.json"),
                                 summary_sha256=file_hash(output / "summary/summary.json")))


def main(command, argv=None):
    args = parser(command).parse_args(argv)
    try:
        if any(not math.isfinite(value) or value <= 0
               for value in (args.max_rss_gib, args.min_free_gib, args.torch_threads)):
            raise ValueError("Ресурсные лимиты должны быть конечными и положительными")
        jobs = jobs_from_args(command, args)
        counts = plan_counts(jobs, args.questions)
        if args.dry_run:
            result = dict(counts, cache=dry_cache_plan(args.cache_dir.resolve(), args,
                                                       counts["potentially_reusable_ofat_question_profiles"]),
                          configurations={name: configuration(name, items) for name, items in jobs.items()})
            print(json.dumps(result, indent=2, ensure_ascii=False))
            return 0
        ofat.paths(args)
        if (args.output.is_relative_to(OFAT_OUTPUT.resolve())
                or (args.cache_dir.is_relative_to(OFAT_OUTPUT.resolve()) and args.cache_dir != DEFAULT_CACHE.resolve())):
            raise ValueError("Используйте отдельный output COMP-RET-005 и общий подкаталог cache для OFAT")
        comparison = args.comparison_root.resolve() / "src"
        if not (comparison / "cgraph/comparison/adapters.py").is_file():
            raise FileNotFoundError(f"Нет закреплённой инфраструктуры COMP-RET-001: {comparison}")
        sys.path.insert(0, str(comparison))
        sys.path.append(str(args.mlflow_deps.resolve()))
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", RAGAS_DO_NOT_TRACK="true",
                          HF_HUB_DISABLE_TELEMETRY="1", MLFLOW_DISABLE_TELEMETRY="true",
                          OMP_NUM_THREADS=str(args.torch_threads), MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                          TOKENIZERS_PARALLELISM="false")
        args.ofat = True
        args.command = command
        print("ПРЕДУПРЕЖДЕНИЕ: COMP-RET-005 ИСПОЛЬЗУЕТ CPU, RAM И МЕСТО НА ДИСКЕ.",
              file=sys.stderr, flush=True)
        blocked = ofat.base.block_external_network()
        with ofat.base.quiet_empty_context_warning():
            ofat.execute(args, command, jobs, counts, blocked, extension=Workflow(args, jobs, counts, blocked))
        return 0
    except KeyboardInterrupt:
        print("Прервано. Для продолжения укажите --resume с тем же каталогом и настройками.", file=sys.stderr)
        return 130
    except (OSError, ValueError, ImportError, RuntimeError, MemoryError) as error:
        print(f"COMP-RET-005: {error}", file=sys.stderr)
        return 1


def report_main(argv=None):
    import argparse
    from .report import build_summary

    cli = argparse.ArgumentParser(description="Собрать отчёт по завершённым EXP-13–EXP-15")
    cli.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = cli.parse_args(argv)
    try:
        output = args.output.resolve()
        if not complete_jobs(output):
            raise ValueError("В каталоге отсутствуют завершённые эксперименты COMP-RET-005")
        if sealed(output / "manifest.json")["schema"] != SCHEMA:
            raise ValueError("Каталог относится к другому эксперименту")
        marker = output / "complete.json"
        if marker.is_file():
            # Маркер завершения фиксирует созданную сводку этого прогона.
            if sealed(marker)["summary_sha256"] != file_hash(output / "summary/summary.json"):
                raise ValueError("Проверка хеша готового отчёта завершилась ошибкой")
            print(output / "summary/README.md")
        else:
            build_summary(output)
        return 0
    except (OSError, ValueError) as error:
        print(f"COMP-RET-005: {error}", file=sys.stderr)
        return 1
