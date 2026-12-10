"""Подготовка и публикация проверенного комплекта COMP-RET-005."""

import argparse
import csv
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

from calibration.ofat_plan import digest
from calibration.ofat_report import atomic_bytes, save_json, sealed
from .cache import file_hash
from .plan import DEFAULT_OUTPUT, EXPERIMENTS, PUBLICATION, PUBLISHED_OFAT, ROOT, SCHEMA, configuration, plan_counts, select_jobs
from .report import load_completed


BRANCH = "research/ragas-testset-v3"
REPORT_FILES = ("README.md", "configuration.json", "manifest.json", "complete.json", "summary.csv", "summary.json",
                "per_question_metrics.csv", "diagnostics.csv", "limit_frequencies.csv", "pareto.csv",
                "pareto_latency_seconds.csv", "pareto_tokens.csv", "timings.json", "interactions.csv", "interactions.json")
SUMMARY_FILES = ("README.md", "summary.csv", "summary.json", "interactions.csv", "maxima.csv",
                 "pareto.csv", "pareto_latency_seconds.csv", "pareto_tokens.csv")
PLOT_SUFFIXES = {".png", ".svg", ".pdf"}
PRIVATE_PATTERN = re.compile(rb"[A-Za-z]:(?:\\+|/)Users(?:\\+|/)|\b(?:api_key|access_token|password|credentials)\s*[:=]", re.I)


def source_file(root, relative):
    path = root / relative
    if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Недоступный или внешний артефакт: {relative}")
    return path


def verified_release(output):
    complete = sealed(source_file(output, "complete.json"))
    manifest_path = source_file(output, "manifest.json")
    manifest = sealed(manifest_path)
    if (complete.get("schema") != SCHEMA or manifest.get("schema") != SCHEMA
            or manifest.get("questions") != 300 or manifest.get("independent_holdout") is not False
            or complete.get("manifest_sha256") != file_hash(manifest_path)):
        raise ValueError("Для публикации нужен закреплённый прогон COMP-RET-005 на 300 вопросах")
    jobs = select_jobs()
    if complete.get("plan") != plan_counts(jobs) or set(complete.get("experiments", {})) != set(jobs):
        raise ValueError("Требуются все 57 конфигураций EXP-13–EXP-15")
    previous = sealed(PUBLISHED_OFAT / "manifest.json")
    expected_ids = set(previous["provenance"]["questions"])
    if (len(expected_ids) != 300 or manifest["provenance"] != previous["provenance"]
            or manifest["retrieval_version"] != previous["retrieval_version"]
            or manifest["metric_version"] != previous["metric_version"]):
        raise ValueError("Происхождение данных или вычислений отличается от COMP-RET-004")
    allowed = [Path(name) for name in ("manifest.json", "complete.json", "memory.json")]
    for experiment, items in jobs.items():
        folder = Path(EXPERIMENTS[experiment].directory)
        load_completed(output / folder, experiment)
        if (sealed(source_file(output, folder / "configuration.json")) != configuration(experiment, items)
                or sealed(source_file(output, folder / "complete.json")) != complete["experiments"][experiment]):
            raise ValueError(f"Профили или marker {experiment} отличаются от замороженного плана")
        study = sealed(source_file(output, folder / "manifest.json"))
        if (set(study["question_meta"]) != expected_ids
                or any(study.get(key) != value for key, value in manifest.items())):
            raise ValueError(f"Несовместимый манифест {experiment}")
        allowed.extend(folder / name for name in REPORT_FILES)
    summary = source_file(output, "summary/summary.json")
    if (file_hash(summary) != complete["summary_sha256"]
            or {row["experiment"] for row in json.loads(summary.read_bytes())["experiments"]} != set(jobs)):
        raise ValueError("Сводка отличается от завершённого прогона")
    allowed.extend(Path("summary") / name for name in SUMMARY_FILES)
    for directory in ("summary", *(spec.directory for spec in EXPERIMENTS.values())):
        plots = output / directory / "plots"
        stems = {ext: {p.stem for p in plots.iterdir() if p.suffix == ext} for ext in PLOT_SUFFIXES}
        if not stems[".png"] or stems[".png"] != stems[".svg"] or stems[".png"] != stems[".pdf"]:
            raise ValueError(f"Неполный комплект графиков: {directory}")
        allowed.extend(Path(directory) / "plots" / (stem + ext)
                       for ext, names in stems.items() for stem in names)
    for relative in allowed:
        source_file(output, relative)
    return sorted(allowed), complete, expected_ids


def validate_observations(path, expected_keys, expected_ids, *, manifest=None, marker=None):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        required = {"key", "question_id", "all_required_evidence", "evidence_recall", "measurement"}
        if not required <= set(fields) or len(set(fields)) != len(fields):
            raise ValueError("Нет ожидаемых колонок метрик")
        observed = {}
        metadata = {"key", "question_id", "measurement", "category", "component", "context_key"}
        for row in reader:
            pair = row["key"], row["question_id"]
            if pair[0] not in expected_keys or pair[1] not in expected_ids or pair in observed or None in row:
                raise ValueError("Неизвестный или повторный профиль/вопрос")
            for name in ("all_required_evidence", "evidence_recall"):
                if not 0 <= float(row[name]) <= 1:
                    raise ValueError(f"Неверная метрика: {name}")
            if any(not math.isfinite(float(value)) for key, value in row.items() if key not in metadata and value):
                raise ValueError("Ожидаются конечные числовые метрики")
            if manifest is not None:
                item = manifest["question_meta"][pair[1]]
                if (row["category"], row["component"]) != (item["category"], item["component"]):
                    raise ValueError("Группа вопроса отличается от манифеста")
            observed[pair] = row
        if len(observed) != len(expected_keys) * len(expected_ids):
            raise ValueError("Неполные метрики по вопросам")
    if marker is not None:
        for qid in expected_ids:
            cp = sealed(path.parent / "checkpoints" / f"{digest(qid)}.json")
            if (cp["signature"] != marker["signature"] or cp["question_id"] != qid
                    or len(cp["rows"]) != len(expected_keys) or {row["key"] for row in cp["rows"]} != expected_keys):
                raise ValueError("Маркеры и checkpoint по вопросам не совпадают")
            for record in cp["rows"]:
                row = observed[record["key"], qid]
                for metric, value in record["metrics"].items():
                    if (None if not row.get(metric) else float(row[metric])) != value:
                        raise ValueError(f"CSV и сохранённая метрика расходятся: {metric}")


def publication_copy(source, destination):
    content = source.read_bytes()
    if source.name == "manifest.json":
        payload = sealed(source)
        clean = {key: value for key, value in payload.items() if key != "cache"}
        clean["source_manifest_sha256"] = digest(payload)
        if PRIVATE_PATTERN.search(json.dumps(clean, ensure_ascii=False).encode("utf-8")):
            raise ValueError("Локальный путь или секрет в публикуемом манифесте")
        save_json(destination, dict(payload=clean, sha256=digest(clean)))
        return
    if source.name == "per_question_metrics.csv":
        import io

        with source.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            buffer = io.StringIO(newline="")
            writer = csv.DictWriter(buffer, [key for key in reader.fieldnames if key != "context_key"],
                                    extrasaction="ignore", lineterminator="\n")
            writer.writeheader()
            writer.writerows(reader)
        content = buffer.getvalue().encode("utf-8-sig")
    elif source.suffix in {".csv", ".svg", ".md"}:
        content = content.replace(b"\r\n", b"\n")
        if source.suffix == ".svg":
            content = re.sub(rb"[ \t]+(?=\n)", b"", content)
    if source.suffix in {".csv", ".json", ".svg", ".md"} and PRIVATE_PATTERN.search(content):
        raise ValueError(f"Локальный путь или секрет в публикуемом файле: {source.name}")
    atomic_bytes(destination, content)


def prepare_publication(output, destination):
    files, complete, expected_ids = verified_release(output)
    fingerprint = digest(complete)
    if destination.exists():
        published = json.loads((destination / "publication.json").read_bytes())
        if published["source_complete_sha256"] != fingerprint:
            raise ValueError("Опубликованный каталог принадлежит другому законченному прогону")
        return verify_package(destination)
    for experiment, items in select_jobs().items():
        folder = output / EXPERIMENTS[experiment].directory
        validate_observations(folder / "per_question_metrics.csv", {item.key for item in items}, expected_ids,
                              manifest=sealed(folder / "manifest.json"), marker=complete["experiments"][experiment])
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="comp-ret-005-publish-", dir=destination.parent) as temp:
        staging = Path(temp) / "release"
        for relative in files:
            publication_copy(source_file(output, relative), staging / relative)
        root_readme = (
            "# COMP-RET-005 · Взаимодействия параметров retrieval\n\n"
            "EXP-13–EXP-15 завершены на 300 вопросах калибровки Corpus200 Hop Extension v1. "
            "Опубликованные интервалы относятся к повторной исследовательской оценке.\n\n"
            "- [Сводка](summary/README.md)\n"
            "- [Манифест и версии](manifest.json)\n"
            "- [Контрольные суммы публикации](publication.json)\n\n"
            "Локальные пути и ссылки на контексты опущены из публикации. "
            "Поле source_manifest_sha256 сохраняет идентичность исходных манифестов.\n"
        )
        atomic_bytes(staging / "README.md", root_readme.encode("utf-8"))
        hashes = {path.relative_to(staging).as_posix(): file_hash(path)
                  for path in sorted(staging.rglob("*")) if path.is_file()}
        save_json(staging / "publication.json", dict(schema="comp-ret-005-publication-v1",
                  source_complete_sha256=fingerprint, plan=complete["plan"], independent_holdout=False,
                  files_sha256=hashes))
        verify_package(staging)
        staging.rename(destination)
    return verify_package(destination)


def verify_package(destination):
    manifest_path = destination / "publication.json"
    published = json.loads(manifest_path.read_bytes())
    hashes = published["files_sha256"]
    actual = {}
    for path in destination.rglob("*"):
        if path.is_symlink() or not path.resolve().is_relative_to(destination.resolve()):
            raise ValueError("В публикации обнаружен внешний артефакт")
        if path.is_file() and path != manifest_path:
            actual[path.relative_to(destination).as_posix()] = file_hash(path)
    if published.get("schema") != "comp-ret-005-publication-v1" or actual != hashes:
        raise ValueError("Файлы отличаются от контрольных сумм публикации")
    return hashes | {"publication.json": file_hash(manifest_path)}


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True, encoding="utf-8").strip()


def check_staged(destination, hashes):
    rel = destination.relative_to(ROOT).as_posix()
    staged = set(filter(None, git("diff", "--cached", "--name-only", "-z").split("\0")))
    expected = {f"{rel}/{path}": checksum for path, checksum in hashes.items()}
    if staged != expected.keys():
        raise ValueError("Подготовленный Git diff содержит неожиданные файлы")
    with subprocess.Popen(["git", "-C", str(ROOT), "cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as pipe:
        try:
            for path, checksum in expected.items():
                pipe.stdin.write(f":{path}\n".encode("utf-8"))
                pipe.stdin.flush()
                _, kind, length = pipe.stdout.readline().split()
                data = pipe.stdout.read(int(length))
                if kind != b"blob" or pipe.stdout.read(1) != b"\n" or digest_bytes(data) != checksum:
                    raise ValueError(f"Хеш подготовленного файла не совпал: {path}")
        finally:
            pipe.stdin.close()
        if pipe.wait():
            raise ValueError("Git не проверил подготовленные объекты")


def digest_bytes(data):
    from hashlib import sha256

    return sha256(data).hexdigest()


def publish(output):
    destination = PUBLICATION
    relative = destination.relative_to(ROOT).as_posix()
    if git("branch", "--show-current") != BRANCH:
        raise ValueError(f"Для публикации требуется ветка {BRANCH}")
    staged = git("diff", "--cached", "--name-only")
    if any(not path.startswith(relative + "/") for path in staged.splitlines()):
        raise ValueError("Уберите из staged посторонние файлы перед публикацией")
    ahead, behind = map(int, git("rev-list", "--left-right", "--count", "HEAD...@{upstream}").split())
    if behind or ahead > 1:
        raise ValueError("Синхронизируйте текущую ветку перед публикацией")
    hashes = prepare_publication(output, destination)
    tracked = git("ls-files", "--", relative)
    already_committed = tracked and not git("diff", "HEAD", "--name-only", "--", relative)
    if ahead and (not already_committed or any(not path.startswith(relative + "/")
                 for path in git("diff-tree", "--no-commit-id", "--name-only", "-r", "HEAD").splitlines())):
        raise ValueError("Локальная ветка содержит посторонний коммит, ожидающий push")
    if not already_committed:
        if tracked and not staged:
            raise ValueError("Каталог публикации уже отслеживается Git с другим содержимым")
        git("add", "--", relative)
        git("diff", "--cached", "--check")
        check_staged(destination, hashes)
        git("commit", "--quiet", "-m", "research: publish complete COMP-RET-005 interaction results")
    subprocess.run(["git", "-C", str(ROOT), "push", "origin", f"HEAD:refs/heads/{BRANCH}"], check=True)
    return git("rev-parse", "HEAD")


def main(argv=None):
    cli = argparse.ArgumentParser(description="Публикация проверенного полного прогона COMP-RET-005")
    cli.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    cli.add_argument("--dry-run", action="store_true", help="Проверить маркеры и состав, не писать файлы")
    args = cli.parse_args(argv)
    try:
        output = args.output.resolve()
        if args.dry_run:
            files, marker, _ = verified_release(output)
            print(json.dumps(dict(plan=marker["plan"], files=len(files)), ensure_ascii=False))
            return 0
        print("ПРЕДУПРЕЖДЕНИЕ: ПРОВЕРКА И ПУБЛИКАЦИЯ ТАБЛИЦ И ГРАФИКОВ МОГУТ ЗАНЯТЬ ВРЕМЯ.",
              file=sys.stderr, flush=True)
        print(publish(output))
        return 0
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"COMP-RET-005: {error}", file=sys.stderr)
        return 1
