"""Entrypoint COMP-RET-010. Dry-run проверяет только сохранённые артефакты."""

from collections import Counter
from contextlib import ExitStack, nullcontext
import json
import logging
import math
from pathlib import Path
import sys

import _entry  # noqa: F401
from filelock import FileLock
from tqdm import tqdm

from calibration import hymt3_local as local, ofat_runner as ofat
from calibration import comp_ret_010_protocol as protocol
from calibration import comp_ret_010_retrieval as retrieval
from calibration.comp_ret_010_translation import (
    TEMPLATE_SHA256, Terminology, decision_key, prompt, raw_request, request_key, run_translation,
)
from calibration.comp_ret_010_validator import Validator
from calibration.exp_19_hymt3_translation import preflight_retrieval, seal, write_once
from calibration.groq_study import controls
from calibration.interactions.cache import file_hash
from calibration.interactions.plan import DEFAULT_CACHE
from calibration.ofat_plan import digest
from calibration.ofat_report import save_json, sealed
from calibration.retrieval_profiles import load_frozen_profiles
from calibration.translation_study import core


LOG = logging.getLogger("comp-ret-010")
BASE = ("A0", "A1", "B0")
GENERATE = ("A2", "A3", "A4")
PHASES = ("validation", "generation", "retrieval", "report")


def parser():
    cli = ofat.parser("COMP-RET-010")
    cli.set_defaults(output=protocol.OUTPUT, cache_dir=DEFAULT_CACHE, workers=4)
    cli.add_argument("--phase", choices=("all", *PHASES), default="all")
    cli.add_argument("--config", type=Path, default=protocol.CONFIG)
    cli.add_argument("--archive", type=Path, default=protocol.ARCHIVE)
    cli.add_argument("--models-dir", type=Path, default=Path.home() / "models")
    cli.add_argument("--llama-server", type=Path)
    cli.add_argument("--review-csv", type=Path)
    return cli


def configuration(path):
    config = json.loads(path.read_bytes())
    if set(config) != {"schema", "validator", "terminology", "retry", "statistics"} or config["schema"] != "comp-ret-010-v1":
        raise ValueError("Неизвестный контракт COMP-RET-010")
    limit = config["retry"]["max_additional_attempts"]
    stats = config["statistics"]
    if (type(limit) is not int or not 0 <= limit <= 3 or type(stats["seed"]) is not int
            or type(stats["draws"]) is not int or not 100 <= stats["draws"] <= 100000):
        raise ValueError("Недопустимый лимит повторов или параметр статистики")
    return config


def plan(pairs, profiles, archive, meta, terminology, retries):
    hints = {p["question_id"]: terminology.select(p["question_ru"]) for p in pairs}
    new = {prompt(p["question_ru"], hints[p["question_id"]]) for p in pairs if hints[p["question_id"]]}
    counts = dict(Counter(r["split"] for r in meta.values()))
    groups = {split: dict(Counter(r["category"] for r in meta.values() if r["split"] == split)) for split in counts}
    retry_upper = (len({p["question_ru"] for p in pairs}) + len(new)) * retries
    cells = len(profiles) * len(protocol.MODES)
    return dict(questions=len(pairs), questions_by_split=counts, hop_strata_by_split=groups,
                unique_archived_q4_translations=len(archive),
                archived_q4_pass=sum(r["status"] == "ok" for r in archive.values()),
                archived_q4_rejected=sum(r["status"] != "ok" for r in archive.values()),
                marian_control_translation_records=2 * len(pairs),
                translation_cells=len(protocol.MATRIX) * len(pairs), archive_only_translation_cells=len(BASE) * len(pairs),
                generation_phase_cells=len(GENERATE) * len(pairs), new_initial_generations=len(new),
                retry_generation_upper_bound=retry_upper,
                new_generations_upper_bound=len(new) + retry_upper,
                retrieval_observations=cells * len(pairs),
                retrieval_observations_by_split={name: size * cells for name, size in counts.items()},
                archived_retrieval_observations=len(protocol.ARCHIVED_MODES) * len(pairs) * len(profiles),
                retrieval_other_cells=len(GENERATE + ("A1", "B0")) * len(pairs) * len(profiles),
                planned_external_requests=0)


def from_archive(row):
    return {k: row[k] for k in ("raw_translation", "finish_reason", "api_seconds", "input_tokens",
                                 "output_tokens", "generation_tokens_per_second")} | dict(
                                     source="comp-ret-009", request_id=row["cache_key"],
                                     peak_rss_bytes=row.get("peak_rss_bytes"))


def replay_v1(row, validator, validator_hash):
    status = "PASS" if row["status"] == "ok" else "FAIL"
    measure = validator.validate(row["question_ru"], row["raw_translation"], finish=row["finish_reason"])
    issues = [] if status == "PASS" else [dict(rule="V1_" + row["status"].upper(), severity="critical",
                                                source=list(row["protected_missing"]), target=list(row["protected_added"]))]
    result = dict(status=status, issues=issues, checks=measure["checks"], semantic_similarity=None,
                  reason=row["status"], validator_version="V1", validator_config_sha256=validator_hash)
    return dict(validator="V1", status=status, attempts=[dict(from_archive(row), validation=result)],
                translated_en=row["translated_en"], retry_count=0, retry_reasons=[], initial_hints=[],
                terminology_context_chars=0, api_seconds=row["api_seconds"], input_tokens=row["input_tokens"],
                output_tokens=row["output_tokens"], extra_input_tokens=0, extra_output_tokens=0,
                generation_sources={"comp-ret-009": 1})


class Generator:
    def __init__(self, args, settings, models, checkpoints):
        self.args = args
        self.settings = settings
        self.models = models
        self.checkpoints = checkpoints
        self.stack = ExitStack()
        self.client = None

    def __enter__(self):
        self.stack.__enter__()
        return self

    def __exit__(self, *exc):
        return self.stack.__exit__(*exc)

    def start(self):
        args, settings = self.args, self.settings
        if settings["server"]["gpu_offload"] != 0:
            raise ValueError("COMP-RET-010 использует только CPU")
        binary = local.server_binary(args.llama_server)
        if file_hash(binary) != settings["llama_binary_sha256"] or local.probe(binary, "--version") != settings["llama_cpp"]:
            raise ValueError("Версия или SHA-256 llama-server отличается от COMP-RET-009")
        model = self.models[protocol.SMALL]
        filename = model["model_id"].rsplit("/", 1)[-1]
        path = args.models_dir.resolve() / "Hy-MT3-1.8B" / filename
        if path.stat().st_size != model["weight_bytes"] or file_hash(path) != model["gguf_sha256"]:
            raise ValueError("Локальная Hy-MT3 1.8B Q4 отличается от COMP-RET-009")
        logs = args.output / "server_logs"
        logs.mkdir(exist_ok=True)
        log = logs / f"1.8b-{len(list(logs.glob('*.log'))):04d}.log"
        self.client, self.stats, self.guard = self.stack.enter_context(
            local.serve(binary, dict(model, path=str(path)), settings["server"], args, log))

    def raw(self, model, archived, content):
        if content == protocol.plain(archived["question_ru"]):
            return from_archive(archived)
        if model != protocol.SMALL:
            raise ValueError("Стратегия подсказок и повторов разрешена только для 1.8B")
        key = request_key(self.models[model], self.settings, content)
        old = self.checkpoints.get("generation", (key,))
        if old is not None:
            return old
        if self.client is None:
            self.start()
        self.guard()
        result = dict(raw_request(self.client, content), request_id=key, source="comp-ret-010",
                      peak_rss_bytes=self.stats["peak_tree_rss_bytes"])
        self.checkpoints.put("generation", (key,), result)
        self.guard()
        return result


def translation_phase(modes, pairs, archive, checkpoint, validator, terminology, config, manifest, generator, total):
    retries = config["retry"]["max_additional_attempts"]
    with tqdm(total=len(pairs) * len(modes), desc="Валидация" if modes == BASE else "Стратегии", unit="вопрос") as bar:
        for pair in pairs:
            qid, question = pair["question_id"], pair["question_ru"]
            hints = terminology.select(question) if modes == GENERATE else []
            for mode in modes:
                model, version, guided, retry = protocol.MATRIX[mode]
                key = (qid, mode)
                try:
                    if checkpoint.get("translation", key) is None:
                        row = archive[qid, model]
                        vhash = manifest["validator_v1_config_sha256"] if version == "V1" else validator.identity
                        cell_hints = hints if guided else []
                        limit = retries if retry else 0
                        identity = decision_key(request_key(manifest["models"][model], manifest["transport"],
                                                           prompt(question, cell_hints)),
                                                manifest["configurations"][mode]["id"], vhash, limit)

                        def get_raw(content):
                            return generator.raw(model, row, content)

                        result = (replay_v1(row, validator, vhash) if version == "V1"
                                  else run_translation(question, cell_hints, validator, terminology, limit, get_raw))
                        checkpoint.put("translation", key, dict(result, question_id=qid, mode=mode,
                                       model=model, configuration_id=manifest["configurations"][mode]["id"],
                                       decision_id=identity, question_ru=question, validator_config_sha256=vhash))
                except Exception as error:
                    raise RuntimeError(f"Ошибка перевода или проверки {qid} {mode}: {error}") from error
                bar.update()
                total.update()


def control_translation(pair, mode, marian, archive, validator, manifest):
    qid = pair["question_id"]
    identity = manifest["configurations"][mode]["id"]
    info = dict(question_id=qid, mode=mode, question_ru=pair["question_ru"], configuration_id=identity)
    if mode == protocol.LARGE_V1:
        return dict(replay_v1(archive[qid, protocol.LARGE], validator, manifest["validator_v1_config_sha256"]),
                    model=protocol.LARGE, **info)
    if mode == core.EN:
        return dict(info, translated_en=pair["question_en"], status="PASS", api_seconds=0.0, attempts=[],
                    retry_count=0, extra_input_tokens=0, extra_output_tokens=0, terminology_context_chars=0)
    row = marian[qid, mode]
    return dict(info, translated_en=row["translated_en"], status="PASS" if row["translated_en"] else "FAIL",
                api_seconds=row["translation_latency"], input_tokens=row["input_tokens"], output_tokens=row["output_tokens"],
                attempts=[], retry_count=row["retry_count"], extra_input_tokens=None, extra_output_tokens=None,
                terminology_context_chars=0)


def all_translations(pairs, checkpoints, marian, archive, validator, manifest):
    translations = {}
    for pair in pairs:
        qid = pair["question_id"]
        for mode in protocol.MODES:
            row = (checkpoints.get("translation", (qid, mode)) if mode in protocol.MATRIX else
                   control_translation(pair, mode, marian, archive, validator, manifest))
            if row is None:
                raise ValueError(f"Сначала завершите validation и generation. Отсутствует {qid} {mode}")
            translations[qid, mode] = row
    return translations


def check_paths(args):
    ofat.paths(args)
    for path in (protocol.ARCHIVE, args.archive):
        if any(target.is_relative_to(path.resolve()) or path.resolve().is_relative_to(target)
               for target in (args.output, args.cache_dir)):
            raise ValueError("Каталоги результата и общего retrieval-кеша должны быть отделены от архива")
    if args.output.exists() and any(p.name != ".comp-ret-010.lock" for p in args.output.iterdir()) and not (
        args.output / "manifest.json"
    ).is_file():
        raise ValueError("Используйте пустой каталог для новой матрицы COMP-RET-010")
    if (args.output / "manifest.json").is_file() and sealed(args.output / "manifest.json").get("schema") != "comp-ret-010-v1":
        raise ValueError("Каталог содержит манифест другого эксперимента")


def execute(args):
    if (args.architecture and args.architecture != ["all"]) or args.estimate:
        raise ValueError("Используйте все шесть архитектур и --dry-run для плана")
    if (not math.isfinite(args.max_rss_gib) or not math.isfinite(args.min_free_gib)
            or not 0 < args.max_rss_gib <= 24 or args.min_free_gib < 4 or args.torch_threads != 1):
        raise ValueError("Лимит максимум 24 GiB RSS, резерв минимум 4 GiB, один поток Torch")
    check_paths(args)
    config = configuration(args.config)
    validator = Validator(config["validator"])
    terminology = Terminology(config["terminology"], config["validator"]["abbreviations"])
    pairs, dataset = core.dataset(args.questions_file)
    profiles = load_frozen_profiles()
    historical, meta, public_files = protocol.read_public(pairs, profiles)
    archived = protocol.archived_translations(args.archive, pairs, historical)
    retrieval_archive = retrieval.published(pairs, profiles)
    _, marian, marian_identity = controls.load(pairs, profiles)
    expected = plan(pairs, profiles, archived, meta, terminology, config["retry"]["max_additional_attempts"])
    settings = {k: historical["configuration"][k] for k in
                ("generation", "server", "llama_cpp", "llama_binary_sha256", "prompt", "prompt_hash")}
    if settings["generation"] != local.GENERATION or settings["prompt"] != local.PROMPT:
        raise ValueError("Адаптер Hy-MT3 расходится с закреплёнными параметрами")
    v1_hash = digest(historical["configuration"]["validation"])
    models = protocol.model_settings(historical)
    configurations = {}
    for mode in protocol.MODES:
        if mode in protocol.MATRIX:
            model, version, terms, retry = protocol.MATRIX[mode]
            row = dict(model=model, model_sha256=models[model]["gguf_sha256"], validator=version,
                       validator_hash=validator.identity if version == "V2" else v1_hash,
                       terminology=terms, retry=retry, transport=digest(settings))
            if terms or retry:
                row["terminology_template_sha256"] = TEMPLATE_SHA256
        else:
            row = dict(archived=protocol.ARCHIVED_MODES[mode], validator="V1" if mode == protocol.LARGE_V1 else None)
        row["id"] = digest([mode, row, config["terminology"] if row.get("terminology") or row.get("retry") else None,
                            config["retry"] if row.get("retry") else None])
        configurations[mode] = row
    manifest = dict(schema=config["schema"], config=config, artifacts=public_files,
                    questions_sha256=file_hash(args.questions_file), dataset=dataset,
                    split_sha256=file_hash(protocol.SPLIT), profiles=[p.record() for p in profiles],
                    archive_signature=historical["source_manifest_sha256"], controls=marian_identity, expected=expected,
                    validator_v1_config_sha256=v1_hash, transport=settings, models=models, configurations=configurations,
                    resources=dict(retrieval_workers=args.workers, max_rss_gib=args.max_rss_gib, min_free_gib=args.min_free_gib),
                    code={p.name: file_hash(p) for p in sorted(Path(__file__).parent.glob("comp_ret_010*.py"))},
                    independent_external_holdout=False, validation_similarity="not_configured",
                    evaluation_similarity="en_reference_e5_cosine")
    if args.dry_run:
        missing = None
        try:
            preflight_retrieval(args)
        except (OSError, ValueError) as error:
            missing = str(error)
        print(json.dumps(dict(experiment_status="NOT RUN", phase=args.phase, expected=expected,
                              configuration_ids={k: v["id"] for k, v in configurations.items()},
                              retrieval_preflight_error=missing), ensure_ascii=False, indent=2))
        return 0

    phases = PHASES if args.phase == "all" else (args.phase,)
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output / ".comp-ret-010.lock"), timeout=0):
        manifest = write_once(args.output / "manifest.json", manifest)
        checkpoints = protocol.Checkpoints(args.output / "checkpoints", digest(manifest))
        run_phases(args, phases, manifest, checkpoints, pairs, profiles, meta, archived, retrieval_archive, marian,
                   validator, terminology)
    return 0


def run_phases(args, phases, manifest, checkpoints, pairs, profiles, meta, archive, published, marian, validator, terms):
    from calibration.comp_ret_010_report import build_report

    sizes = dict(zip(PHASES, (len(BASE) * len(pairs), len(GENERATE) * len(pairs),
                             manifest["expected"]["retrieval_observations"], 1), strict=True))
    translations = None
    current = None
    details = {}

    def progress(status):
        counts = {kind: len(list((checkpoints.path / kind).glob("*.json")))
                  for kind in ("translation", "generation", "retrieval")}
        save_json(args.output / "progress.json", dict(status=status, phase=current, actual=counts, **details))

    with tqdm(total=sum(sizes[p] for p in phases), desc="COMP-RET-010", unit="запись", position=0) as total:
        try:
            for current in phases:
                if current in ("validation", "generation"):
                    if current == "generation":
                        LOG.warning("ПРЕДУПРЕЖДЕНИЕ: ФАЗА GENERATION МОЖЕТ ЗАПУСТИТЬ ДЛИТЕЛЬНЫЙ CPU-ИНФЕРЕНС.")
                    modes = BASE if current == "validation" else GENERATE
                    with Generator(args, manifest["transport"], manifest["models"], checkpoints) as generator:
                        translation_phase(modes, pairs, archive, checkpoints, validator, terms, manifest["config"],
                                          manifest, generator, total)
                else:
                    translations = translations or all_translations(pairs, checkpoints, marian, archive, validator, manifest)
                    if current == "retrieval":
                        needs_runtime = retrieval.pending_runtime(list(meta), translations, profiles, published, checkpoints)
                        if needs_runtime:
                            LOG.warning("ПРЕДУПРЕЖДЕНИЕ: ФАЗА RETRIEVAL МОЖЕТ ЗАНЯТЬ НЕСКОЛЬКО ЧАСОВ.")
                        manager = retrieval.runtime_context(args, profiles, meta) if needs_runtime else nullcontext(
                            (None, None, lambda: None, lambda: {}))
                        with manager as (runtime, version, guard, memory):
                            retrieval.retrieve(pairs, profiles, translations, published, checkpoints, runtime,
                                               version, guard, args.workers, total)
                            details["retrieval_session_peak_rss_bytes"] = memory()
                    else:
                        build_report(args.output, translations, profiles, meta, checkpoints, manifest, args.review_csv)
                        total.update()
                progress("PHASE COMPLETE")
        except KeyboardInterrupt:
            progress("INTERRUPTED")
            raise
        except Exception:
            progress("FAILED")
            raise
    if current == "report":
        seal(args.output / "complete.json", dict(signature=checkpoints.signature, expected=manifest["expected"],
                                               report_manifest_sha256=file_hash(args.output / "report_manifest.json")))
    progress("COMPLETE" if current == "report" else "PHASE COMPLETE")


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        return execute(parser().parse_args(argv))
    except KeyboardInterrupt:
        LOG.warning("Прервано. Возобновите той же командой и с тем же каталогом.")
        return 130
    except Exception:
        LOG.exception("COMP-RET-010 остановлен")
        return 1


if __name__ == "__main__":
    sys.exit(main())
