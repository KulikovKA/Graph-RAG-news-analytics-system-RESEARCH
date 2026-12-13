"""Перестроение и публикация только завершённых отчётов COMP-RET-007."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from calibration.interactions import publication
from calibration.interactions.cache import file_hash
from calibration.ofat_plan import digest
from calibration.ofat_report import atomic_bytes, save_json, sealed
from . import core, reporting
from .runner import DIRECTORIES, SCHEMA


DESTINATION = core.ROOT / "reports/retrieval/comp-ret-007-translation-corpus200-hop-extension-v1"
FILES = ("configuration.json", "manifest.json", "complete.json", "per_question_metrics.csv",
         "translations.jsonl", "translation_metrics.csv", "translation_aggregate.csv", "translation_errors.csv",
         "summary.csv", "summary.json", "pairwise_statistics.csv", "diagnostics.csv", "limit_frequencies.csv", "timings.json",
         "pareto.csv", "README.md")


def verified(output, experiment):
    folder = output / "runs" / DIRECTORIES[experiment]
    manifest = sealed(folder/"manifest.json")
    marker = sealed(folder/"complete.json")
    cfg = sealed(folder/"configuration.json")
    spec = core.experiment_spec(experiment)
    if (manifest["schema"] != SCHEMA or manifest["experiment"] != experiment or manifest["estimate"]
            or manifest["independent_holdout"] or len(set(manifest["questions"])) != 300
            or cfg["experiment"] != experiment or marker["translations"] != spec["translation_requests"]
            or marker["observations"] != spec["observations"]+spec["reference_rows"]
            or marker["signature"] != digest(manifest)
            or marker["summary_sha256"] != file_hash(folder/"summary.json")
            or marker["translations_sha256"] != file_hash(folder/"translations.jsonl")
            or marker["configuration_sha256"] != file_hash(folder/"configuration.json")
            or marker["question_meta_sha256"] != file_hash(folder/"question_meta.json")):
        raise ValueError(f"{experiment}: манифест или маркер завершения нарушен")
    for path in release_files(folder):
        source = publication.source_file(folder, path)
        if marker["files_sha256"].get(path.as_posix()) != file_hash(source) and path.name != "complete.json":
            raise ValueError(f"{experiment}: изменён файл {path}")
    return folder, manifest, marker, cfg


def rows_from_checkpoints(folder, manifest, marker, cfg):
    expected = {(mode, trial["key"]) for mode in cfg["spec"]["modes"] for trial in cfg["profiles"]}
    rows = []
    for qid in manifest["questions"]:
        checkpoint = sealed(folder/"checkpoints"/f"{digest(qid)}.json")
        observed = checkpoint["rows"]
        if (checkpoint["signature"] != marker["signature"] or checkpoint["key"] != qid
                or len(observed) != len(expected) or {(row["mode"], row["key"]) for row in observed} != expected
                or any(row["question_id"] != qid for row in observed)):
            raise ValueError(f"Испорчен checkpoint {qid}")
        rows.extend(observed)
    return rows


def build(output, experiment, main, semantic_review):
    folder, manifest, marker, cfg = verified(output, experiment)
    active_lock = json.loads(core.LOCK.read_bytes())
    source = main / active_lock["translation_module"]
    if active_lock != manifest["translator"] or publication.digest_bytes(source.read_bytes().replace(
            b"\r\n", b"\n")) != active_lock["translation_module_sha256_lf"]:
        raise ValueError("Исходный модуль MAIN отличается от закреплённого")
    target = output / "reports" / DIRECTORIES[experiment]
    if target.exists():
        raise ValueError(f"Производный отчёт уже существует: {target}")
    rows = rows_from_checkpoints(folder, manifest, marker, cfg)
    translations = core.jsonl(folder/"translations.jsonl")
    meta = sealed(folder/"question_meta.json")
    if set(meta) != set(manifest["questions"]):
        raise ValueError("Несовместимая разбивка по источникам")
    reviewed = reporting.read_semantic_review(semantic_review)
    if set(reviewed) - {(row["question_id"], row["num_beams"]) for row in translations}:
        raise ValueError("Семантическая разметка содержит неизвестный вопрос или beams")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent, prefix="comp-ret-007-report-") as temp:
        stage = Path(temp)/"report"
        atomic_bytes(stage/"translations.jsonl", (folder/"translations.jsonl").read_bytes())
        reporting.export(stage, cfg, rows, translations, core.load_main(source), meta,
                         json.loads((folder/"timings.json").read_bytes()), reviewed)
        stage.rename(target)
    return target / "README.md"


def release_files(folder):
    chosen = [Path(name) for name in FILES]
    plots = folder / "plots"
    formats = {ext: {p.stem for p in plots.iterdir() if p.suffix == ext} for ext in publication.PLOT_SUFFIXES}
    if not formats[".png"] or formats[".png"] != formats[".svg"] or formats[".png"] != formats[".pdf"]:
        raise ValueError("Неполный комплект графиков")
    chosen.extend(Path("plots")/(stem+ext) for ext, stems in formats.items() for stem in stems)
    return chosen


def package(output, destination):
    runs = {name: verified(output, name) for name in DIRECTORIES}
    completed = {name: file_hash(folder/"complete.json") for name, (folder, *_rest) in runs.items()}
    if destination.exists():
        meta = json.loads((destination/"publication.json").read_bytes())
        if meta["source_complete_sha256"] != completed:
            raise ValueError("Каталог публикации принадлежит другим прогонам")
        actual = {p.relative_to(destination).as_posix(): file_hash(p) for p in destination.rglob("*")
                  if p.is_file() and p.name != "publication.json"}
        if meta["files_sha256"] != actual:
            raise ValueError("Изменены файлы подготовленной публикации")
        return actual | {"publication.json": file_hash(destination/"publication.json")}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix="comp-ret-007-publish-") as temp:
        staging = Path(temp)/"release"
        for experiment, (folder, manifest, marker, cfg) in runs.items():
            rows_from_checkpoints(folder, manifest, marker, cfg)
            for path in release_files(folder):
                publication.publication_copy(publication.source_file(folder, path), staging / DIRECTORIES[experiment] / path)
        lines = ["# COMP-RET-007 · Кросс-языковой retrieval", "",
                 "Общий набор из 300 вопросов использован для калибровки.",
                 "", *[f"- [{name}]({path}/README.md)" for name, path in DIRECTORIES.items()], ""]
        atomic_bytes(staging/"README.md", "\n".join(lines).encode())
        hashes = {p.relative_to(staging).as_posix(): file_hash(p) for p in staging.rglob("*") if p.is_file()}
        save_json(staging/"publication.json", dict(schema="comp-ret-007-publication-v1", files_sha256=hashes,
                                                   source_complete_sha256=completed, independent_holdout=False))
        staging.rename(destination)
    return package(output, destination)


def publish(output):
    git = publication.git
    relative = DESTINATION.relative_to(core.ROOT).as_posix()
    if git("branch", "--show-current") != publication.BRANCH:
        raise ValueError(f"Для публикации требуется ветка {publication.BRANCH}")
    if any(not item.startswith(relative+"/") for item in git("diff","--cached","--name-only").splitlines()):
        raise ValueError("В индексе есть посторонние файлы")
    ahead, behind = map(int,git("rev-list","--left-right","--count","HEAD...@{upstream}").split())
    if behind or ahead > 1:
        raise ValueError("Синхронизируйте ветку до публикации")
    hashes = package(output, DESTINATION)
    tracked = git("ls-files","--",relative)
    unchanged = tracked and not git("diff","HEAD","--name-only","--",relative)
    if ahead and (not unchanged or any(not item.startswith(relative+"/")
                 for item in git("diff-tree","--no-commit-id","--name-only","-r","HEAD").splitlines())):
        raise ValueError("Есть посторонний коммит, ожидающий push")
    if not unchanged:
        git("add", "--", relative)
        git("diff", "--cached", "--check")
        publication.check_staged(DESTINATION, hashes)
        git("commit", "--quiet", "-m", "research: publish complete COMP-RET-007 translation results")
    subprocess.run(["git","-C",str(core.ROOT),"push","origin",f"HEAD:refs/heads/{publication.BRANCH}"], check=True)
    return git("rev-parse","HEAD")


def main(command, argv=None):
    cli = argparse.ArgumentParser(description=f"COMP-RET-007 · {command}")
    cli.add_argument("--output", type=Path, default=core.OUTPUT)
    if command == "report":
        cli.add_argument("--experiment", required=True, choices=tuple(DIRECTORIES))
        cli.add_argument("--translator-main", type=Path, default=core.MAIN)
        cli.add_argument("--semantic-review", type=Path)
    args = cli.parse_args(argv)
    try:
        print("ПРЕДУПРЕЖДЕНИЕ: ПРОВЕРКА И ФОРМИРОВАНИЕ ОТЧЁТОВ МОГУТ ЗАНЯТЬ ВРЕМЯ.", file=sys.stderr, flush=True)
        output = args.output.resolve()
        if command == "report":
            print(build(output, args.experiment, args.translator_main, args.semantic_review))
        else:
            print(publish(output))
        return 0
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"COMP-RET-007: {error}", file=sys.stderr)
        return 1
