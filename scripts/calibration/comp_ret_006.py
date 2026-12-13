"""Совместная проверка закреплённых профилей через runner OFAT."""

import argparse
from itertools import combinations
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

if not __package__:
    import _entry  # noqa: F401

import numpy as np

from calibration import ofat_plan as plan, ofat_report as report, ofat_runner as ofat
from calibration.interactions import publication
from calibration.interactions.cache import CacheMonitor, dry_cache_plan, file_hash, inventory
from calibration.interactions.plan import DEFAULT_CACHE, OFAT_OUTPUT, ROOT, select_jobs
from calibration.interactions.report import pareto, plot_pareto
from calibration.ofat_evaluate import QuestionRun
from comp_ret_004_evaluation import QUALITY
from comp_ret_004_grid import ARCHITECTURES


LOCK = ROOT / "config/comp_ret_006_selected_profiles.json"
OUTPUT = ROOT / "artifacts/comparison/COMP-RET-006-FINAL-VALIDATION"
RELEASE = ROOT / "reports/retrieval/comp-ret-006-final-validation-corpus200-hop-extension-v1"
RUN_SCHEMA = "comp-ret-006-final-validation-v1"
JOB = "final_validation"
DRIVER = "calibration/comp_ret_006.py"
ORIGINAL_DRIVER_SHA256 = "c4c99db776e7de38bac9c575f9addedb5d8b31611845c93ac31349bf68379d6c"
REPORT_FILES = ("README.md", "summary.json", "summary.csv", "timings.json", "per_question_metrics.csv",
                "diagnostics.csv", "limit_frequencies.csv", "comparison_multi_hop.csv", "paired_statistics.csv",
                "pairwise_architectures.csv", "pareto.csv", "pareto_latency_seconds.csv", "pareto_tokens.csv")


def load_selection(path=LOCK):
    data = json.loads(path.read_bytes())
    if (data["schema"], data["stage"], data["status"], data["questions"], data["independent_holdout"]) != (
            "comp-ret-006-selected-profiles-v1", "COMP-RET-006", "SELECTED_PENDING_VALIDATION", 300, False):
        raise ValueError("Неверная идентичность закреплённых профилей COMP-RET-006")
    rows = data["profiles"]
    if [row["architecture"] for row in rows] != list(ARCHITECTURES):
        raise ValueError("Ожидаются шесть закреплённых архитектур по одному профилю")
    normalized = []
    for row in rows:
        params = dict(row["parameters"])
        if "dense_weight" in params:
            if type(params["dense_weight"]) is not float or params.pop("dense_weight") != 1.0:
                raise ValueError("Вес Dense закреплён равным 1.0")
        normalized.append(dict(row, parameters=params))
    items = plan.selected_profiles({"profiles": normalized})
    for row, item in zip(rows, items, strict=True):
        if item.key != plan.digest(dict(row["parameters"], method=row["architecture"])):
            raise ValueError(f"{item.name}: профиль должен явно задавать все применимые параметры")
        if item.profile == plan.baseline(item.method) or not data["selection_rationale"].get(item.method):
            raise ValueError(f"{item.name}: нет выбранной конфигурации или обоснования")
    return data, items


def verify_evidence(selection, root=ROOT):
    references = selection["evidence"]
    if set(references) != {"COMP-RET-004", "COMP-RET-005"}:
        raise ValueError("Нужны опубликованные результаты COMP-RET-004 и COMP-RET-005")
    for stage, source in references.items():
        for name, checksum in source["files_sha256"].items():
            path = publication.source_file(root, name)
            if file_hash(path) != checksum:
                raise ValueError(f"Хеш артефакта {stage} не совпадает: {name}")
        manifest_path = (root / source["report"]).parent.parent / "manifest.json"
        manifest = report.sealed(manifest_path)
        if (manifest["retrieval_version"] != selection["versions"]["retrieval"]
                or manifest["metric_version"] != selection["versions"]["evaluator"]
                or any(manifest["provenance"].get(key) != value
                       for key, value in selection["provenance"].items())):
            raise ValueError(f"Опубликованный манифест {stage} не совпадает с выбранными версиями")


def configuration(selection, items):
    config = ofat.configuration(JOB, items)
    config.update(stage="COMP-RET-006", selection_status=selection["status"],
                  selection_sha256=plan.digest(selection),
                  source_revision=selection["evidence"]["COMP-RET-005"]["commit"])
    return config


def plan_counts(items):
    selected_keys = {item.key for item in items}
    old_keys = {item.key for exp in plan.EXPERIMENTS for item in plan.trials(exp, ARCHITECTURES)}
    old_keys.update(item.key for jobs in select_jobs().values() for item in jobs)
    return dict(questions=300, selected_profiles=len(items), control_profiles=len(ARCHITECTURES),
                selected_question_pairs=len(items) * 300, control_question_pairs=len(ARCHITECTURES) * 300,
                selected_profiles_matching_previous_runs=len(selected_keys & old_keys),
                potentially_reusable_selected_pairs=len(selected_keys & old_keys) * 300,
                independent_holdout=False)


def check_runtime(selection, shared):
    versions, provenance = selection["versions"], shared["provenance"]
    ner = selection["models"]["ner"]
    if (shared["retrieval_version"] != versions["retrieval"] or shared["metric_version"] != versions["evaluator"]
            or provenance["packages"] != versions["packages"] or ner["files_sha256"] != provenance["gliner"]
            or ner["threshold"] != provenance["gliner_threshold"]
            or any(provenance.get(key) != value for key, value in selection["provenance"].items())):
        raise ValueError("Версия или источник вычислений отличаются от COMP-RET-006")


def pairwise(selected, observed, question_meta):
    measures = (*QUALITY, "tokens", "candidate_recall", "latency_seconds")
    draws = report.build_draws(question_meta)
    measured = {key: report.values(value) for key, value in observed.items()}
    for left, right in combinations(selected, 2):
        for group, (ids, indices, weights, components) in draws.items():
            for metric in measures:
                a = np.asarray([measured[left, qid].get(metric, np.nan) for qid in ids], dtype=float)
                b = np.asarray([measured[right, qid].get(metric, np.nan) for qid in ids], dtype=float)
                mask = np.isfinite(a) & np.isfinite(b)
                delta = b - a
                low, high = report.interval(weights, indices, delta, mask)
                yield dict(left=left, right=right, group=group, metric=metric, n=int(mask.sum()),
                           components=components, delta_right_minus_left=float(delta[mask].mean()) if mask.any() else None,
                           ci_low=low, ci_high=high)


def export_report(folder, config, rows, meta, timings):
    rows = tuple(rows)
    summary = report.export_report(folder, config, rows, meta, timings)
    selected = {row["key"]: row["method"] for row in config["profiles"] if not row["control"]}
    observed = report.collect(config, rows, meta)
    pairs = [dict(row, left_architecture=selected[row["left"]], right_architecture=selected[row["right"]])
             for row in pairwise(tuple(selected), observed, meta)]
    report.write_csv(folder / "pairwise_architectures.csv", pairs)
    aggregates = [row for row in summary["aggregates"] if row["key"] in selected]
    fronts = {cost: pareto(aggregates, cost) for cost in ("latency_seconds", "tokens")}
    files = []
    for cost, rows in fronts.items():
        filename = f"pareto_{cost}.csv"
        report.write_csv(folder / filename, rows, ["method", "key", "name", "quality", "cost", "cost_metric", "pareto"])
        plots = plot_pareto(folder, rows, cost)
        files.append(f"- [{filename}]({filename})")
        files.extend(f"- [{path}]({path})" for path in plots if path.endswith(".png"))
    summary.update(stage="COMP-RET-006", evaluation="joint_validation_on_calibration_set",
                   selection_sha256=config["selection_sha256"], comparisons_between_selected=pairs,
                   selected_pareto=fronts)
    report.save_json(folder / "summary.json", summary)
    original = (folder / "README.md").read_text(encoding="utf-8")
    header = "# COMP-RET-006 · Совместная проверка на калибровочном наборе"
    links = ["", "## Сравнение выбранных конфигураций", "",
             "- [Парные сравнения шести архитектур и интервалы](pairwise_architectures.csv)", *files]
    report.atomic_bytes(folder / "README.md", (header + original[original.index("\n"):] + "\n".join(links) + "\n").encode())
    return summary


class ValidationQuestion(QuestionRun):
    async def diagnostics(self, _experiment, _trial, row):
        # Диагностика OFAT уже включена в строку результата.
        return row


class FinalValidation:
    engine = ValidationQuestion

    def __init__(self, selection, items, args, blocked):
        self.selection, self.items, self.args, self.blocked = selection, items, args, blocked

    @staticmethod
    def folder(output, name):
        return output / name

    def configuration(self, name, items):
        return configuration(self.selection, items)

    def manifest(self, shared):
        check_runtime(self.selection, shared)
        scripts = ROOT / "scripts"
        sources = (DRIVER, "calibration/ofat_runner.py", "calibration/ofat_plan.py",
                   "calibration/ofat_report.py", "calibration/interactions/cache.py",
                   "calibration/interactions/report.py", "calibration/interactions/publication.py")
        code = {name: file_hash(scripts / name) for name in sources}
        manifest = dict(shared, schema=RUN_SCHEMA, plan=plan_counts(self.items), selection_sha256=plan.digest(self.selection),
                        source_revision=self.selection["evidence"]["COMP-RET-005"]["commit"], calibration_code=code)
        path = self.args.output / "manifest.json"
        if self.args.resume and path.is_file():
            saved = report.sealed(path)
            # Исправление вызова диагностики сохраняет схему результатов и ключи OFAT.
            if saved == dict(manifest, calibration_code=code | {DRIVER: ORIGINAL_DRIVER_SHA256}):
                return saved
        return manifest

    def prepare(self, stack, runtime, dataset, shared):
        self.monitor = CacheMonitor(runtime.cache)
        runtime.cache = self.monitor
        runtime.baseline.encoder.cache.disk = self.monitor
        version = shared["metric_version"]
        self.cache_plan = {"selected": inventory(runtime, dataset, self.items, version),
                           "controls": inventory(runtime, dataset, plan.controls(ARCHITECTURES), version)}
        print(json.dumps({"profile_cache_before_run": self.cache_plan}, ensure_ascii=False), flush=True)

    def advance(self, count):
        return None

    def report(self, folder, config, rows, meta, timings):
        if self.blocked:
            raise RuntimeError(f"Внешние сетевые вызовы заблокированы: {self.blocked}")
        return export_report(folder, config, rows, meta,
                             dict(timings, inventory=self.cache_plan, cache=self.monitor.snapshot(),
                                  validation_driver_sha256=file_hash(ROOT / "scripts" / DRIVER)))

    def finish(self, output):
        marker = report.sealed(output / JOB / "complete.json")
        ofat.write_once(output / "complete.json", dict(schema=RUN_SCHEMA, selection_sha256=plan.digest(self.selection),
                        manifest_sha256=file_hash(output / "manifest.json"), final_validation=marker))


def run(argv):
    cli = ofat.parser("COMP-RET-006")
    cli.description = "COMP-RET-006 — совместная проверка шести закреплённых профилей"
    cli.set_defaults(output=OUTPUT, cache_dir=DEFAULT_CACHE)
    args = cli.parse_args(argv)
    if args.estimate or (args.architecture and args.architecture != ["all"]):
        raise ValueError("Используйте весь план из шести профилей и --dry-run для проверки")
    if any(not math.isfinite(value) or value <= 0 for value in (args.max_rss_gib, args.min_free_gib, args.torch_threads)):
        raise ValueError("Ресурсные лимиты должны быть конечными и положительными")
    selection, items = load_selection()
    verify_evidence(selection)
    counts = plan_counts(items)
    calibration = args.calibration_dir or args.comparison_root / "artifacts/comparison/COMP-RET-001-Corpus200-live-audit"
    recipe_path = calibration / "embedding.json"
    recipe_matches = recipe_path.is_file() and file_hash(recipe_path) == selection["models"]["embeddings"]["recipe_sha256"]
    if args.dry_run:
        cache = dry_cache_plan(args.cache_dir.resolve(), args, counts["potentially_reusable_selected_pairs"])
        cache["embedding_recipe_hash_match"] = recipe_matches
        print(json.dumps(dict(plan=counts, cache=cache, status=selection["status"],
                              profiles=[item.profile for item in items]), indent=2, ensure_ascii=False))
        return 0
    ofat.paths(args)
    protected = (OFAT_OUTPUT, ROOT / "artifacts/comparison/COMP-RET-005-INTERACTIONS")
    if any(args.output.is_relative_to(path.resolve()) for path in protected):
        raise ValueError("Выходной каталог должен принадлежать COMP-RET-006")
    if any(args.cache_dir.is_relative_to(path.resolve()) for path in protected) and args.cache_dir != DEFAULT_CACHE.resolve():
        raise ValueError("Для закреплённых прогонов доступен только общий кеш OFAT")
    if not recipe_matches:
        raise ValueError("Рецепт локальной модели E5 отличается от закреплённого")
    comparison = args.comparison_root.resolve() / "src"
    if not (comparison / "cgraph/comparison/adapters.py").is_file():
        raise FileNotFoundError(f"Нет закреплённой инфраструктуры COMP-RET-001: {comparison}")
    sys.path.insert(0, str(comparison))
    sys.path.append(str(args.mlflow_deps.resolve()))
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", RAGAS_DO_NOT_TRACK="true",
                      HF_HUB_DISABLE_TELEMETRY="1", MLFLOW_DISABLE_TELEMETRY="true",
                      OMP_NUM_THREADS=str(args.torch_threads), MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                      TOKENIZERS_PARALLELISM="false")
    args.architectures, args.ofat = ARCHITECTURES, True
    blocked = ofat.base.block_external_network()
    print("ПРЕДУПРЕЖДЕНИЕ: СОВМЕСТНАЯ ПРОВЕРКА ИСПОЛЬЗУЕТ CPU, RAM И МЕСТО НА ДИСКЕ.",
          file=sys.stderr, flush=True)
    with ofat.base.quiet_empty_context_warning():
        workflow = FinalValidation(selection, items, args, blocked)
        ofat.execute(args, JOB, {JOB: items}, counts, blocked, extension=workflow)
    return 0


def completed(output, selection, items):
    root_path = output / "manifest.json"
    root = report.sealed(root_path)
    if (root["schema"] != RUN_SCHEMA or root["selection_sha256"] != plan.digest(selection)
            or root["plan"] != plan_counts(items) or root["questions"] != 300 or root["independent_holdout"]):
        raise ValueError("Манифест не соответствует закреплённому плану COMP-RET-006")
    check_runtime(selection, root)
    folder = output / JOB
    expected = configuration(selection, items)
    expected["profiles"].extend(item.record() for item in plan.controls(ARCHITECTURES))
    config = report.sealed(folder / "configuration.json")
    job = report.sealed(folder / "manifest.json")
    if config != expected or job["configuration"] != config or any(job.get(key) != value for key, value in root.items()):
        raise ValueError("Контрольные или выбранные профили не совпадают с манифестом")
    meta = job["question_meta"]
    reference = selection["evidence"]["COMP-RET-004"]
    reference_manifest = (ROOT / reference["report"]).parent.parent / "manifest.json"
    if len(meta) != 300 or set(meta) != set(report.sealed(reference_manifest)["provenance"]["questions"]):
        raise ValueError("Множество вопросов отличается от замороженного корпуса")
    keys = {row["key"] for row in config["profiles"]}
    marker = report.sealed(folder / "complete.json")
    root_marker = report.sealed(output / "complete.json")
    if (marker != dict(signature=plan.digest(job), question_configurations=len(meta) * len(keys),
                       summary_sha256=file_hash(folder / "summary.json"))
            or root_marker != dict(schema=RUN_SCHEMA, selection_sha256=plan.digest(selection),
                                   manifest_sha256=file_hash(root_path), final_validation=marker)):
        raise ValueError("Маркеры завершения или хеш отчёта не совпадают")
    summary = json.loads((folder / "summary.json").read_bytes())
    if (summary["stage"] != "COMP-RET-006" or summary["selection_sha256"] != plan.digest(selection)
            or summary["independent_holdout"]):
        raise ValueError("Отчёт относится к другому плану проверки")
    for name in REPORT_FILES:
        publication.source_file(output, Path(JOB) / name)
    return config, job, marker, keys


def read_rows(folder, meta, marker, keys):
    for qid in sorted(meta):
        packet = report.sealed(folder / "checkpoints" / f"{plan.digest(qid)}.json")
        rows = packet["rows"]
        if (packet["question_id"] != qid or packet["signature"] != marker["signature"]
                or {row["key"] for row in rows} != keys or len(rows) != len(keys)
                or any(row["question_id"] != qid for row in rows)):
            raise ValueError(f"Несовместимый checkpoint: {qid}")
        yield from rows


def build_report(output, selection, items):
    config, manifest, marker, keys = completed(output, selection, items)
    folder = output / JOB
    target = output / "report"
    if target.exists():
        if report.sealed(target / "source.json") != dict(source=marker, summary_sha256=file_hash(target / "summary.json")):
            raise ValueError("Производный отчёт принадлежит другому прогону")
        return target / "README.md"
    print("ПРЕДУПРЕЖДЕНИЕ: ПОСТРОЕНИЕ ОТЧЁТА ИЗ CHECKPOINT МОЖЕТ ЗАНЯТЬ ВРЕМЯ.", file=sys.stderr, flush=True)
    with TemporaryDirectory(prefix="comp-ret-006-report-", dir=output) as temp:
        staging = Path(temp) / "report"
        meta = manifest["question_meta"]
        export_report(staging, config, read_rows(folder, meta, marker, keys), meta,
                      json.loads((folder / "timings.json").read_bytes()))
        identity = dict(source=marker, summary_sha256=file_hash(staging / "summary.json"))
        report.save_json(staging / "source.json", dict(payload=identity, sha256=plan.digest(identity)))
        staging.rename(target)
    return target / "README.md"


def verify_package(destination, source_signature):
    metadata = json.loads((destination / "publication.json").read_bytes())
    manifest = destination / "publication.json"
    files = {}
    for path in destination.rglob("*"):
        if path.is_symlink() or not path.resolve().is_relative_to(destination.resolve()):
            raise ValueError("В публикации обнаружен внешний артефакт")
        if path.is_file() and path != manifest:
            files[path.relative_to(destination).as_posix()] = file_hash(path)
    if (metadata["source_complete_sha256"] != source_signature or metadata["files_sha256"] != files
            or metadata["schema"] != "comp-ret-006-publication-v1"):
        raise ValueError("Состав или хеши подготовленной публикации изменились")
    return files | {"publication.json": file_hash(destination / "publication.json")}


def prepare_publication(output, destination, selection, items):
    _, manifest, marker, keys = completed(output, selection, items)
    signature = file_hash(output / "complete.json")
    if destination.exists():
        return verify_package(destination, signature)
    folder = output / JOB
    publication.validate_observations(folder / "per_question_metrics.csv", keys, set(manifest["question_meta"]),
                                      manifest=manifest, marker=marker)
    stems = {ext: {p.stem for p in (folder / "plots").iterdir() if p.suffix == ext}
             for ext in publication.PLOT_SUFFIXES}
    if not stems[".png"] or stems[".png"] != stems[".svg"] or stems[".png"] != stems[".pdf"]:
        raise ValueError("Для публикации нужен полный комплект PNG, SVG и PDF")
    relative = [Path(name) for name in ("manifest.json", "complete.json", "memory.json")]
    relative.extend(Path(JOB) / name for name in (*REPORT_FILES, "configuration.json", "manifest.json", "complete.json"))
    relative.extend(Path(JOB) / "plots" / (stem + ext) for ext, names in stems.items() for stem in names)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="comp-ret-006-publish-", dir=destination.parent) as temp:
        staging = Path(temp) / "release"
        for path in relative:
            publication.publication_copy(publication.source_file(output, path), staging / path)
        readme = (
            "# COMP-RET-006 · Совместная проверка\n\n"
            "Шесть выбранных профилей и шесть исходных контролей на 300 вопросах калибровки Corpus200. "
            "Показатели относятся к исследовательской проверке на уже использованных вопросах.\n\n"
            "- [Отчёт](final_validation/README.md)\n"
            "- [Сравнение архитектур](final_validation/pairwise_architectures.csv)\n"
            "- [Хеши файлов](publication.json)\n"
        )
        report.atomic_bytes(staging / "README.md", readme.encode("utf-8"))
        hashes = {p.relative_to(staging).as_posix(): file_hash(p)
                  for p in sorted(staging.rglob("*")) if p.is_file()}
        report.save_json(staging / "publication.json", dict(schema="comp-ret-006-publication-v1",
                         source_complete_sha256=signature, files_sha256=hashes, plan=plan_counts(items),
                         independent_holdout=False))
        verify_package(staging, signature)
        staging.rename(destination)
    return verify_package(destination, signature)


def publish(output, selection, items):
    relative = RELEASE.relative_to(ROOT).as_posix()
    git = publication.git
    if git("branch", "--show-current") != publication.BRANCH:
        raise ValueError(f"Для публикации требуется ветка {publication.BRANCH}")
    staged = git("diff", "--cached", "--name-only").splitlines()
    if any(not path.startswith(relative + "/") for path in staged):
        raise ValueError("В индексе Git есть посторонние изменения")
    ahead, behind = map(int, git("rev-list", "--left-right", "--count", "HEAD...@{upstream}").split())
    if behind or ahead > 1:
        raise ValueError("Синхронизируйте текущую ветку перед публикацией")
    hashes = prepare_publication(output, RELEASE, selection, items)
    tracked = git("ls-files", "--", relative)
    unchanged = tracked and not git("diff", "HEAD", "--name-only", "--", relative)
    if ahead and (not unchanged or any(not path.startswith(relative + "/")
                 for path in git("diff-tree", "--no-commit-id", "--name-only", "-r", "HEAD").splitlines())):
        raise ValueError("Есть посторонний коммит, ожидающий push")
    if not unchanged:
        if tracked and not staged:
            raise ValueError("В ветке уже есть другое содержимое публикации")
        git("add", "--", relative)
        git("diff", "--cached", "--check")
        publication.check_staged(RELEASE, hashes)
        git("commit", "--quiet", "-m", "research: publish complete COMP-RET-006 final validation")
    subprocess.run(["git", "-C", str(ROOT), "push", "origin", f"HEAD:refs/heads/{publication.BRANCH}"], check=True)
    return git("rev-parse", "HEAD")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    commands = ("run", "report", "publish")
    cli.add_argument("command", choices=commands)
    arguments = list(sys.argv[1:] if argv is None else argv)
    if not arguments or arguments[0] not in commands:
        cli.parse_args(arguments)
        return 0
    command, *rest = arguments
    try:
        if command == "run":
            return run(rest)
        sub = argparse.ArgumentParser(prog=f"{cli.prog} {command}")
        sub.add_argument("--output", type=Path, default=OUTPUT)
        out = sub.parse_args(rest).output.resolve()
        selection, items = load_selection()
        verify_evidence(selection)
        if command == "report":
            print(build_report(out, selection, items))
        else:
            print("ПРЕДУПРЕЖДЕНИЕ: ПРОВЕРКА И ПУБЛИКАЦИЯ ОТЧЁТОВ МОГУТ ЗАНЯТЬ ВРЕМЯ.",
                  file=sys.stderr, flush=True)
            print(publish(out, selection, items))
        return 0
    except KeyboardInterrupt:
        print("Прервано. Для продолжения прогона укажите run --resume.", file=sys.stderr)
        return 130
    except (OSError, ValueError, ImportError, RuntimeError, MemoryError, subprocess.CalledProcessError) as error:
        print(f"COMP-RET-006: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
