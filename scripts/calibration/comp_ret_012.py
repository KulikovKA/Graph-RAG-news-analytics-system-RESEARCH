"""EXP-22: повторное использование H4 и недостающие warm измерения."""

from contextlib import ExitStack
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from time import perf_counter

import _entry  # noqa: F401
from filelock import FileLock
from tqdm import tqdm

from calibration import comp_ret_010_protocol as p
from calibration import comp_ret_011 as prior
from calibration import comp_ret_011_backends as hw
from calibration import comp_ret_011_retrieval as ret
from calibration import comp_ret_012_report as report
from calibration.comp_ret_010b import frozen_preflight
from calibration.comp_ret_011_study import Resources, Study
from calibration.exp_19_hymt3_translation import write_once
from calibration.ofat_report import save_json
from calibration.ofat_runner import parser as frozen_parser
from run_comp_ret_002 import block_external_network


CONFIG = p.ROOT / "config/comp_ret_012.json"
PUBLIC = p.ROOT / "reports/retrieval/comp-ret-011-hardware/completed-v1"
SOURCE = prior.OUTPUT / "recovery-v2"
OUTPUT = p.ROOT / "artifacts/comparison/COMP-RET-012-FINAL"
TIMED = "hybrid_graph"
H4 = hw.HardwareProfile("H4", "A2", "B1", "C0")


def archive(source, config, meta, profiles, pilot):
    publication_path = PUBLIC / "publication.json"
    if p.file_hash(publication_path) != config["publication_sha256"]:
        raise ValueError("Изменился реестр публикации COMP-RET-011")
    release = json.loads(publication_path.read_bytes())
    manifest = p.sealed(source / "manifest.json")
    stage_path = source / "EXP-21D.json"
    if (p.digest(manifest) != release["source_manifest_sha256"]
            or p.file_hash(stage_path) != release["source_stage_files_sha256"][stage_path.name]
            or p.digest(json.loads((source / "complete.json").read_bytes())) != release["source_complete_sha256"]):
        raise ValueError("Исходный COMP-RET-011 не соответствует публикации")
    stage = p.sealed(stage_path)
    result = stage["result"]
    details = result["details"]
    if (stage["signature"] != p.digest(manifest) or stage["stage"] != "D"
            or details["selected"] != "H4" or not details["holdout_gate"]
            or details["timed_method"] != TIMED
            or details["backends"]["H4"]["status"] != "COMPLETE"
            or details["backends"]["H4"]["profile"] != config["hardware"]
            or manifest["profiles"] != [item.record() for item in profiles]
            or manifest["pilot"] != pilot):
        raise ValueError("Несовместимый профиль или выборка COMP-RET-011")
    quality = [dict(row, source="COMP-RET-011/D/full/H4") for row in result["quality"]
               if row["comparison"] == "D/full/H4" and row["role"] == "candidate"]
    report.validate_matrix(quality, meta, [item.method for item in profiles])
    measured = [dict(row, question_id=row["sample"], method=TIMED, source="COMP-RET-011/D/pilot/H4")
                for row in result["measurements"] if row["mode"] == "H4" and row["phase"] == "warm"]
    report.validate_matrix(measured, pilot, [TIMED], quality=False)
    for row in measured:
        report.validate_timing(row)
    # Используем именно тот ONNX, которым измерялся H4.
    onnx_hashes = {row["e5"]["e5-dynamic"]["sha256"] for row in measured}
    candidates = [path for path in (source / "onnx/embedding").glob("*.onnx")
                  if p.file_hash(path) in onnx_hashes]
    if len(onnx_hashes) != 1 or len(candidates) != 1:
        raise ValueError("Не найден утверждённый ONNX H4")
    model, = candidates
    marker = json.loads(model.with_suffix(".json").read_bytes())
    versions = manifest["hardware"]["packages"]
    export_key = p.digest([p.digest(manifest["embedding"]), "e5-dynamic", versions["torch"],
                           versions["transformers"], versions["onnx"], "opset17-e5-v1"])
    if marker["identity"] != model.stem or model.stem != export_key or marker["sha256"] not in onnx_hashes:
        raise ValueError("Несовместимый ONNX sidecar")
    return manifest, quality, measured, model


def parse_arguments(argv=None):
    cli = frozen_parser("EXP-22")
    cli.set_defaults(output=OUTPUT, workers=1, torch_threads=8)
    cli.add_argument("--hardware-run", type=Path, default=SOURCE)
    cli.add_argument("--models-dir", type=Path, default=Path.home() / "models")
    cli.add_argument("--llama-server", type=Path)
    args = cli.parse_args(argv)
    if (args.workers != 1 or args.torch_threads != 8 or args.architecture or args.estimate
            or not 1 <= args.max_rss_gib <= 24 or args.min_free_gib < 4):
        cli.error("EXP-22 требует все FROZEN профили, 8 потоков и один worker")
    return args


def preflight(args, config):
    frozen_preflight(args)
    source = args.hardware_run.resolve()
    protected = (source, prior.OUTPUT, p.ARCHIVE, args.models_dir.resolve(),
                 p.OUTPUT, p.ROOT / "config", prior.OUTPUT.parent / "COMP-RET-010B-VALIDATION-POLICY",
                 prior.OUTPUT.parent / "COMP-RET-010C-VALIDATOR-ABLATION")
    for target in (args.output, args.cache_dir):
        if any(target.is_relative_to(path) or path.is_relative_to(target) for path in protected):
            raise ValueError(f"Выход пересекается с архивом: {target}")
    if not args.cache_dir.is_relative_to(args.output):
        raise ValueError("Кеш должен находиться внутри output")
    pairs, profiles, public009, meta, dataset = ret.load_inputs(args)
    pilot = prior.pilot_questions(pairs, meta)
    manifest, quality, timing, model = archive(source, config, meta, profiles,
                                               [row["question_id"] for row in pilot])
    expected = manifest["inputs"]
    actual = dict(registry=p.file_hash(p.REGISTRY), split=p.file_hash(p.SPLIT),
                  questions=p.file_hash(args.questions_file), corpus=p.file_hash(args.corpus),
                  index=p.file_hash(args.calibration_dir / "baseline-index.json"),
                  graph=p.file_hash(args.calibration_dir / "graph.json"),
                  archive=public009["source_manifest_sha256"], publication_c=ret.PUBLIC_C_SHA)
    if actual != expected or dataset != manifest["dataset"]:
        raise ValueError("Входы отличаются от COMP-RET-011")
    for name, checksum in manifest["code"].items():
        if p.file_hash(Path(__file__).with_name(name)) != checksum:
            raise ValueError(f"Изменён код COMP-RET-011: {name}")
    pinned = manifest["translation"]
    translation = prior.model_info(args, {"models": {p.SMALL: dict(pinned, metadata={
        k: v for k, v in pinned["metadata"].items() if not k.endswith(".block_count")})}})
    embedding = prior.embedding_info(args.calibration_dir)
    if embedding != manifest["embedding"] or translation != manifest["translation"]:
        raise ValueError("Модели H4 отличаются от исходного прогона")
    python = Path(sys.executable)
    inventory = hw.ort_probe(python)
    ort = {hw.CPU: hw.OrtSettings(python, hw.CPU, {}, False, inventory)}
    ort[hw.CPU].check()
    hardware = prior.hardware_inventory(args, ort)
    for name in ("cpu", "gpu", "python", "os", "packages", "llama_sha256", "cpu_logical",
                 "shared_system_ram_bytes"):
        if hardware[name] != manifest["hardware"][name]:
            raise ValueError(f"Несопоставимое окружение latency: {name}")
    if (not hw.gpu_devices(hardware["llama_devices"])
            or hw.gpu_devices(hardware["llama_devices"]) != hw.gpu_devices(manifest["hardware"]["llama_devices"])
            or inventory["version"] != manifest["hardware"]["ort"][hw.CPU]["version"]):
        raise ValueError("Несовместимые Vulkan/ORT устройства")
    identity = dict(schema="comp-ret-012-v1", source_manifest=p.digest(manifest),
                    source_stage=p.file_hash(source / "EXP-21D.json"), config=p.file_hash(CONFIG),
                    onnx_sha256=p.file_hash(model), inputs=actual, profiles=manifest["profiles"],
                    pilot=manifest["pilot"], hardware={k: hardware[k] for k in
                    ("cpu", "gpu", "python", "os", "packages", "llama_sha256")},
                    threads=args.torch_threads, max_rss_gib=args.max_rss_gib, min_free_gib=args.min_free_gib,
                    code={path.name: p.file_hash(path) for path in Path(__file__).parent.glob("comp_ret_012*.py")})
    return identity, manifest, pairs, profiles, meta, pilot, quality, timing, model, hardware, ort


def observe(retrieval, trial, translator, question, encoder):
    start = perf_counter()
    mt = translator.translate(question["question_ru"])
    timing = {}
    context = None
    if mt["text"] is not None:
        state = retrieval.prepare(question["question_id"], mt["text"])
        context, timing = retrieval.context(state, trial)
    elapsed = perf_counter() - start
    return dict(timing, latency_seconds=elapsed if context is not None else None,
                attempt_seconds=elapsed, translation_seconds=mt["latency_seconds"],
                technical_seconds=mt["technical_seconds"], accepted=mt["accepted"],
                context_ready=context is not None, text=mt["text"], e5=encoder.sessions.copy(),
                placement=translator.evidence,
                context_sha256=p.digest(ret.window_references(context["windows"])) if context is not None else None)


def run_missing(args, identity, manifest, pairs, profiles, meta, pilot, measured, model, hardware, ort):
    target = args.output / "onnx/embedding"
    target.mkdir(parents=True, exist_ok=True)
    for path in (model, model.with_suffix(".json")):
        destination = target / path.name
        if not destination.exists():
            with tempfile.TemporaryDirectory(dir=target) as temporary:
                staged = Path(temporary) / path.name
                shutil.copyfile(path, staged)
                if p.file_hash(staged) != p.file_hash(path):
                    raise ValueError(f"Повреждён ONNX при копировании: {path}")
                staged.replace(destination)
        if p.file_hash(destination) != p.file_hash(path):
            raise ValueError(f"Несовместимый локальный ONNX: {destination}")
    store = p.Checkpoints(args.output / "checkpoints", p.digest(identity))
    missing = [trial for trial in profiles if trial.method != TIMED]
    reference = {row["question_id"]: row for row in measured}
    for row in measured:
        row["translation_matches_pilot"] = True
    for trial in missing:
        keys = [(trial.method, question["question_id"]) for question in pilot]
        if all(store.get("latency", key) is not None for key in keys):
            for key in tqdm(keys, desc=f"{trial.method} cached", unit="question"):
                measured.append(store.get("latency", key))
            continue
        with Resources(args, ort[hw.CPU].inventory.get("dxgi", ())) as resources, ExitStack() as stack:
            study = Study(args, manifest, pairs, profiles, meta, pilot, None, hardware, ort, resources)
            retrieval = study.retrieval(stack)
            encoder, _, translator, _ = study.open_profile(stack, retrieval, H4, mt=True)
            warm = observe(retrieval, trial, translator, pilot[0], encoder)
            if not warm["context_ready"]:
                raise ValueError("C2 отклонил прогрев; warm latency не измерена")
            for question, key in tqdm(zip(pilot, keys, strict=True), total=len(pilot), desc=trial.method, unit="question"):
                row = store.get("latency", key)
                if row is None:
                    resources.guard()
                    resources.reset()
                    row = observe(retrieval, trial, translator, question, encoder)
                    row.update(resources.metrics(), method=trial.method, question_id=key[1],
                               source="COMP-RET-012", translation_matches_pilot=row["text"] == reference[key[1]]["text"])
                    report.validate_timing(row)
                    if any(item["sha256"] != identity["onnx_sha256"] or item["provider"] != hw.CPU
                           for item in encoder.sessions.values()):
                        raise ValueError("Новый ONNX отличается от H4")
                    store.put("latency", key, row)
                measured.append(row)
    return measured


def main(argv=None):
    args = parse_arguments(argv)
    config = json.loads(CONFIG.read_bytes())
    print("ПРЕДУПРЕЖДЕНИЕ: ПРОВЕРКА ХЕШЕЙ ЗАКРЕПЛЁННЫХ ВХОДОВ, БЕЗ ИНФЕРЕНСА.", flush=True)
    identity, manifest, pairs, profiles, meta, pilot, quality, timing, model, hardware, ort = preflight(args, config)
    print(f"Reuse: {len(quality)} quality, {len(timing)} latency; pending: 150 warm latency", flush=True)
    if args.dry_run:
        return 0
    prior.check_other_run()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                      RAGAS_DO_NOT_TRACK="true", MLFLOW_DISABLE_TELEMETRY="true")
    blocked = block_external_network()
    import torch

    torch.set_num_interop_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(prior.OUTPUT.parent / ".comp-ret-012.lock"), timeout=0):
        path = args.output / "manifest.json"
        if args.resume != path.exists() or (not args.resume and any(args.output.iterdir())):
            raise ValueError("Используйте пустой output или --resume")
        write_once(path, identity)
        complete = args.output / "complete.json"
        if complete.exists():
            record = json.loads(complete.read_bytes())
            if (record["signature"] != p.file_hash(path) or record["status"] != "COMPLETE"
                    or any(p.file_hash(args.output / name) != checksum for name, checksum in record["files_sha256"].items())):
                raise ValueError("Повреждён завершённый отчёт EXP-22")
            print("EXP-22 уже завершён; отчёт проверен.", flush=True)
            return 0
        print("ПРЕДУПРЕЖДЕНИЕ: EXP-22 ЗАПУСКАЕТ НЕДОСТАЮЩИЕ РЕАЛЬНЫЕ ИЗМЕРЕНИЯ H4.", flush=True)
        timing = run_missing(args, identity, manifest, pairs, profiles, meta, pilot, timing, model, hardware, ort)
        if blocked:
            raise RuntimeError(f"Заблокированы внешние обращения: {blocked}")
        contexts = {(row["question_id"], row["method"]): row.get("context_sha256") for row in quality}
        for row in timing:
            if row["source"] == "COMP-RET-012":
                expected = contexts[row["question_id"], row["method"]]
                row["context_matches_quality"] = row["context_sha256"] == expected if expected else None
        print("ПРЕДУПРЕЖДЕНИЕ: РАСЧЁТ ПАРНОЙ СТАТИСТИКИ И ПОСТРОЕНИЕ ГРАФИКОВ.", flush=True)
        report.build(args.output, quality, timing, meta, profiles, identity, config)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Прервано. Повторите команду с -Resume.", file=sys.stderr)
        raise SystemExit(130) from None
