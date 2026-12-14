"""Публикация завершённого отчёта COMP-RET-009."""

import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from build_hymt3_translation_report import finished
import exp_19_hymt3_translation as run
from calibration.interactions import publication
from calibration.interactions.cache import file_hash
from calibration.ofat_plan import digest
from calibration.ofat_report import save_json


DESTINATION = run.ROOT / "reports/retrieval/comp-ret-009-hymt3-translation-corpus200-hop-extension-v1"


def hashes(folder):
    return {p.relative_to(folder).as_posix(): file_hash(p) for p in folder.rglob("*")
            if p.is_file() and p.name != "publication.json"}


def prepare(output, destination):
    marker = finished(output)
    source = digest(marker)
    if not destination.exists():
        with TemporaryDirectory(dir=destination.parent, prefix="comp-ret-009-") as temp:
            stage = Path(temp) / "report"
            for name in sorted(marker["files_sha256"]):
                src = publication.source_file(output, name)
                if name in ("manifest.json", "model_inventory.json"):
                    record = publication.sealed(src)
                    if name == "manifest.json":
                        record["source_manifest_sha256"] = digest(record)
                    for model in record["models"].values():
                        model.pop("path")
                    run.seal(stage / name, record)
                elif name == "translations.jsonl":
                    rows = run.core.jsonl(src)
                    for row in rows:
                        for field in ("question_ru", "translated_en", "raw_translation"):
                            row.pop(field, None)
                    run.atomic_bytes(stage / name, run.reuse.jsonl_bytes(rows))
                else:
                    publication.publication_copy(src, stage / name)
            run.seal(stage / "complete.json", dict(observations=marker["observations"],
                    source_complete_sha256=source, files_sha256=hashes(stage)))
            save_json(stage / "publication.json", dict(source_complete_sha256=source, files_sha256=hashes(stage)))
            stage.rename(destination)
    identity = json.loads((destination / "publication.json").read_bytes())
    actual = hashes(destination)
    if identity != dict(source_complete_sha256=source, files_sha256=actual):
        raise ValueError("Отчёт или источник публикации изменились")
    return actual | {"publication.json": file_hash(destination / "publication.json")}


def main():
    from filelock import FileLock

    git = publication.git
    branch = publication.BRANCH
    relative = DESTINATION.relative_to(run.ROOT).as_posix()
    if git("branch", "--show-current") != branch or git("diff", "--cached", "--name-only"):
        raise ValueError("Требуются исследовательская ветка и пустой индекс Git")
    ahead, behind = map(int, git("rev-list", "--left-right", "--count", "HEAD...@{upstream}").split())
    if behind or ahead > 1:
        raise ValueError("Состояние локальной ветки отличается от upstream")
    if ahead and any(not name.startswith(relative + "/") for name in
                     git("diff-tree", "--no-commit-id", "--name-only", "-r", "HEAD").splitlines()):
        raise ValueError("Ожидает push посторонний коммит")
    with FileLock(str(run.OUTPUT.parent / ".comp-ret-009.lock"), timeout=0):
        expected = prepare(run.OUTPUT, DESTINATION)
        git("add", "--", relative)
        if git("diff", "--cached", "--name-only"):
            publication.check_staged(DESTINATION, expected)
            git("diff", "--cached", "--check")
            git("commit", "-m", "research: publish complete COMP-RET-009 Hy-MT3 results")
    subprocess.run(["git", "-C", str(run.ROOT), "push", "origin", f"HEAD:refs/heads/{branch}"], check=True)
    print(git("rev-parse", "HEAD"))


if __name__ == "__main__":
    main()
