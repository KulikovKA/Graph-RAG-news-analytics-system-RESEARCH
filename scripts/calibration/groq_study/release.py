"""Перестроение и публикация проверенного полного EXP-18."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from calibration import ofat_runner as ofat
from calibration.interactions import publication
from calibration.interactions.cache import file_hash
from calibration.ofat_plan import digest
from calibration.ofat_report import atomic_bytes, save_json, sealed
from calibration.translation_study.core import MAIN, jsonl
from calibration.retrieval_profiles import load_frozen_profiles
from . import controls, reporting, runner


DESTINATION = runner.ROOT / "reports/retrieval/comp-ret-008-groq-latin-corpus200-hop-extension-v1"
FILES = ("configuration.json", "manifest.json", "complete.json", "translations.jsonl", "translation_metrics.csv",
         "translation_errors.csv", "per_question_metrics.csv", "embedding_overlap.csv", "entity_overlap.csv",
         "path_overlap.csv", "summary.csv", "summary.json", "pairwise_statistics.csv", "diagnostics.csv",
         "timings.json", "api_usage.json", "costs.json", "limit_frequencies.csv", "pareto.csv", "README.md",
         "assignments.json","quota_usage.json","model_summary.csv","model_pairwise.csv","model_prompt_cells.csv",
         "model_prompt_translation.csv")


def verified(output):
    manifest = sealed(output/"manifest.json")
    marker = sealed(output/"complete.json")
    if (manifest["schema"] != runner.SCHEMA or manifest["independent_holdout"] or
            len(set(manifest["questions"])) != 300 or len(manifest["profiles"]) != 6
            or not manifest["translation"]["role"]["confirmed"]
            or marker["signature"] != digest(manifest) or marker["observations"] != 10800):
        raise ValueError("Для публикации нужен полный проверенный прогон EXP-18")
    required = set(FILES)-{"complete.json"}
    if digest(sealed(output/"assignments.json")) != manifest["assignment_sha256"]:
        raise ValueError("Манифест назначений повреждён")
    for location in ("plots","by_model/plots"):
        formats = {ext:{p.stem for p in (output/location).iterdir() if p.suffix==ext}
                   for ext in publication.PLOT_SUFFIXES}
        if not formats[".png"] or formats[".png"] != formats[".svg"] or formats[".png"] != formats[".pdf"]:
            raise ValueError("Неполный комплект графиков")
        required.update(f"{location}/{stem}{ext}" for ext,stems in formats.items() for stem in stems)
    if not required <= marker["files_sha256"].keys():
        raise ValueError("Файлы отсутствуют в маркере")
    for fn in required:
        if file_hash(publication.source_file(output,fn)) != marker["files_sha256"][fn]:
            raise ValueError(f"Изменён файл {fn}")
    return manifest,marker,sorted(required | {"complete.json"})


def rebuild(output, source, main):
    manifest,_,_ = verified(output)
    from calibration.translation_study.core import dataset

    pairs,_ = dataset(source)
    _,marian,_ = controls.load(pairs,load_frozen_profiles())
    rows = jsonl(output/"translations.jsonl")
    result = {key:[] for key in ("rows","embedding_overlap","entity_overlap","path_overlap")}
    expected = {(mode,profile["key"]) for mode in runner.MODES for profile in manifest["profiles"]}
    signature = digest(manifest)
    for qid in manifest["questions"]:
        packet = sealed(output/"checkpoints"/f"{digest(qid)}.json")
        observed = packet["rows"]["rows"]
        if (packet["key"] != qid or packet["signature"] != signature or len(observed) != len(expected)
                or {(row["mode"],row["key"]) for row in observed} != expected):
            raise ValueError(f"Отчёт не соответствует checkpoint {qid}")
        for key in result:
            result[key].extend(packet["rows"][key])
    target=output/"report"
    if target.exists():
        raise ValueError("Производный отчёт уже существует")
    with TemporaryDirectory(dir=output,prefix="exp18-report-") as temp:
        stage=Path(temp)/"report"
        atomic_bytes(stage/"api_usage.json",(output/"api_usage.json").read_bytes())
        reporting.export(stage,manifest,result,rows,sealed(output/"question_meta.json"),
                         json.loads((output/"timings.json").read_bytes()),pairs,main,marian)
        stage.rename(target)
    return target/"README.md"


def prepare(output, destination):
    _,marker,files = verified(output)
    source_sha = digest(marker)
    if destination.exists():
        metadata=json.loads((destination/"publication.json").read_bytes())
        actual={p.relative_to(destination).as_posix():file_hash(p) for p in destination.rglob("*")
                if p.is_file() and p.name!="publication.json"}
        if metadata["source_complete_sha256"]!=source_sha or metadata["files_sha256"]!=actual:
            raise ValueError("Состав или источник публикации изменился")
        return actual | {"publication.json":file_hash(destination/"publication.json")}
    destination.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=destination.parent,prefix="comp-ret-008-publish-") as temp:
        stage=Path(temp)/"release"
        for name in files:
            src=publication.source_file(output,name)
            if name=="translations.jsonl":
                # Публикуются только статусы и измерения, исходный ответ API остаётся локально.
                allowed = {"question_id","question_type","mode","status","cache_hit","potential_false_rejection",
                           "remaining_cyrillic","api_seconds","requests","retries","rate_limit_errors","input_tokens",
                           "output_tokens","reasoning_tokens","estimated_cost_usd","finish_reason","system_fingerprint",
                           "quota_wait_seconds","model_id","prompt_id","generation","rate_limit_headers"}
                atomic_bytes(stage/name,runner.reuse.jsonl_bytes({k:v for k,v in row.items() if k in allowed}
                                                                  for row in jsonl(src)))
            else:
                publication.publication_copy(src,stage/name)
        hashes={p.relative_to(stage).as_posix():file_hash(p) for p in stage.rglob("*") if p.is_file()}
        save_json(stage/"publication.json",dict(schema="comp-ret-008-publication-v1",files_sha256=hashes,
                                               source_complete_sha256=source_sha,independent_holdout=False))
        stage.rename(destination)
    return prepare(output,destination)


def push(output):
    git=publication.git
    rel=DESTINATION.relative_to(runner.ROOT).as_posix()
    if git("branch","--show-current") != publication.BRANCH:
        raise ValueError("Требуется исследовательская ветка")
    if any(not p.startswith(rel+"/") for p in git("diff","--cached","--name-only").splitlines()):
        raise ValueError("Есть посторонние staged файлы")
    ahead,behind=map(int,git("rev-list","--left-right","--count","HEAD...@{upstream}").split())
    if behind or ahead>1:
        raise ValueError("Синхронизируйте ветку до публикации")
    hashes=prepare(output,DESTINATION)
    committed=git("ls-files","--",rel) and not git("diff","HEAD","--name-only","--",rel)
    if ahead and (not committed or any(not p.startswith(rel+"/") for p in
                  git("diff-tree","--no-commit-id","--name-only","-r","HEAD").splitlines())):
        raise ValueError("Ожидает push посторонний коммит")
    if not committed:
        git("add","--",rel)
        git("diff","--cached","--check")
        publication.check_staged(DESTINATION,hashes)
        git("commit","--quiet","-m","research: publish complete COMP-RET-008 Groq translation results")
    subprocess.run(["git","-C",str(runner.ROOT),"push","origin",f"HEAD:refs/heads/{publication.BRANCH}"],check=True)
    return git("rev-parse","HEAD")


def main(command, argv=None):
    parser = argparse.ArgumentParser(description=f"COMP-RET-008 · {command}")
    parser.add_argument("--output",type=Path,default=runner.OUTPUT)
    if command == "report":
        parser.add_argument("--questions-file",type=Path,default=ofat.base.parser().parse_args([]).questions)
        parser.add_argument("--translator-main",type=Path,default=MAIN)
    args = parser.parse_args(argv)
    try:
        print("ПРЕДУПРЕЖДЕНИЕ: ПРОВЕРКА И ФОРМИРОВАНИЕ ОТЧЁТА МОГУТ ЗАНЯТЬ ВРЕМЯ.",file=sys.stderr,flush=True)
        directory=args.output.resolve()
        print(rebuild(directory,args.questions_file,args.translator_main.resolve()) if command=="report" else push(directory))
        return 0
    except (OSError,ValueError,RuntimeError,subprocess.CalledProcessError) as error:
        print(f"COMP-RET-008: {error}",file=sys.stderr)
        return 1
