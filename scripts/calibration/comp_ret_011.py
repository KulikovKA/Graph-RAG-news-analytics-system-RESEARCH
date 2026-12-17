"""Вход COMP-RET-011 и проверка закреплённых входов."""

from collections import Counter
from argparse import Namespace
from contextlib import ExitStack
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys

import _entry  # noqa: F401
from filelock import FileLock
import numpy as np
import psutil

from calibration import comp_ret_010_protocol as p
from calibration import comp_ret_011_backends as hw
from calibration import comp_ret_011_report as reporting
from calibration import comp_ret_011_retrieval as ret
from calibration import hymt3_local as local
from calibration.comp_ret_010b import frozen_preflight
from calibration.comp_ret_011_study import Resources, Study
from calibration.exp_19_hymt3_translation import write_once
from calibration.ofat_report import save_json, sealed
from calibration.ofat_runner import parser as frozen_parser
from run_comp_ret_002 import block_external_network


SCHEMA = "comp-ret-011-hardware-v1"
OUTPUT = p.ROOT / "artifacts/comparison/COMP-RET-011-HARDWARE"
STAGES = ("A", "B", "C", "D")
LEGACY_CODE_SHA256 = "d42297c077f95637844b0620e9dd81238a6d74ca4877429b9b0c81f2c4638edc"
HOST_QUERY = """
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$cpu = @(Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors)
$gpu = @(Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion,AdapterRAM)
$npu = @(Get-CimInstance Win32_PnPSignedDriver | Where-Object DeviceName -Match 'NPU Compute|XDNA|Ryzen AI' |
    Select-Object DeviceName,DriverVersion,DeviceID)
[ordered]@{cpu=$cpu; gpu=$gpu; npu=$npu} | ConvertTo-Json -Compress -Depth 4
"""


def pilot_questions(pairs, meta):
    selected = []
    for category in p.core.COUNTS:
        group = sorted((row for row in pairs if row["question_type"] == category
                        and meta[row["question_id"]]["split"] == "CALIBRATION"),
                       key=lambda row: (len(row["question_ru"]), row["question_id"]))
        for segment in np.array_split(group, 5):
            ordered = sorted(segment, key=lambda row: p.digest([reporting.SEED, row["question_id"]]))
            if len(ordered) < 2:
                raise ValueError(f"Недостаточно вопросов для страты {category}")
            selected.extend(ordered[:2])
    return sorted(selected, key=lambda row: p.digest(["order", reporting.SEED, row["question_id"]]))


def hardware_inventory(args, ort):
    try:
        binary = local.server_binary(args.llama_server)
        llama = dict(llama_path=str(binary), llama_version=local.probe(binary, "--version"),
                     llama_devices=local.probe(binary, "--list-devices"), llama_sha256=p.file_hash(binary))
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        llama = dict(llama_path=None, llama_devices="", llama_error=str(exc))
    system = {}
    if sys.platform == "win32":
        try:
            raw = subprocess.check_output(["powershell", "-NoProfile", "-NonInteractive", "-Command", HOST_QUERY],
                                          timeout=25, encoding="utf-8")
            system = json.loads(raw)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            system["inventory_error"] = str(exc)
    packages = {}
    for name in ("torch", "transformers", "tokenizers", "numpy", "onnx", "onnxruntime", "threadpoolctl"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return dict(system, **llama, python=sys.version.split()[0], os=platform.platform(), packages=packages,
                cpu_logical=psutil.cpu_count(), cpu_physical=psutil.cpu_count(logical=False),
                shared_system_ram_bytes=psutil.virtual_memory().total,
                ort={key: dict(item.inventory, executable=str(item.python)) for key, item in ort.items()},
                device_utilization=hw.NOT_AVAILABLE, device_memory_usage=hw.NOT_AVAILABLE)


def model_info(args, source):
    size, quant, length, checksum = local.MODELS[p.SMALL]
    stem = f"Hy-MT3-{size}"
    path = args.models_dir.resolve() / stem / f"{stem}-{quant}.gguf"
    pinned = source["models"][p.SMALL]
    if path.stat().st_size != length or pinned["gguf_sha256"] != checksum or p.file_hash(path) != checksum:
        raise ValueError("GGUF отличается от закреплённых весов")
    metadata = local.gguf_metadata(path, include_blocks=True)
    if {k: v for k, v in metadata.items() if not k.endswith(".block_count")} != pinned["metadata"]:
        raise ValueError("GGUF metadata отличается от исходного эксперимента")
    blocks = metadata[f"{metadata['general.architecture']}.block_count"]
    if not isinstance(blocks, int) or blocks < 2:
        raise ValueError("Недопустимое число блоков GGUF")
    return dict(path=str(path), blocks=blocks, model_id=pinned["model_id"], revision=pinned["revision"],
                gguf_sha256=checksum, quantization=quant, metadata=metadata)


def embedding_info(calibration_dir):
    recipe = json.loads((calibration_dir / "embedding.json").read_bytes())
    description = recipe["model"]
    by_name = {Path(item["path"]).name: item["sha256"] for item in description["files"]}
    root = Path(description["root"])
    names = {"config.json", "model.safetensors", "special_tokens_map.json", "tokenizer.json",
             "tokenizer_config.json", "vocab.txt"}
    if (recipe["revision"] != "ffb93f3bd4047442299a41ebb6fa998a38507c52" or set(by_name) != names
            or any(by_name[name] != p.file_hash(root / name) for name in names)):
        raise ValueError("Требуются закреплённые веса E5-small-v2")
    return recipe


def parse_arguments(argv=None):
    cli = frozen_parser("EXP-21")
    cli.set_defaults(output=OUTPUT, workers=1, torch_threads=8)
    cli.add_argument("--probe", action="store_true")
    cli.add_argument("--export-onnx", action="store_true")
    cli.add_argument("--stage", choices=("all", *STAGES), default="all")
    cli.add_argument("--profile", choices=("H0", "H1", "H2", "H3", "H4"))
    cli.add_argument("--models-dir", type=Path, default=Path.home() / "models")
    cli.add_argument("--llama-server", type=Path)
    cli.add_argument("--dml-python", type=Path, default=p.ROOT / "artifacts/.venv-comp-ret-011-dml/Scripts/python.exe")
    cli.add_argument("--npu-python", type=Path, default=p.ROOT / "artifacts/.venv-comp-ret-011-npu/Scripts/python.exe")
    cli.add_argument("--dml-device-id", type=int)
    cli.add_argument("--npu-config", type=Path)
    cli.add_argument("--allow-mixed", action="store_true")
    cli.add_argument("--archive", type=Path, default=p.ARCHIVE)
    args = cli.parse_args(argv)
    logical = psutil.cpu_count() or 1
    if not 1 <= args.torch_threads <= logical or not 1 <= args.max_rss_gib <= 24 or args.min_free_gib < 4:
        cli.error("Недопустимый лимит потоков, RAM или диска")
    if args.workers != 1 or args.architecture or args.estimate:
        cli.error("Требуется один последовательный worker и все FROZEN профили")
    if sum((args.probe, args.export_onnx, args.dry_run, args.resume)) > 1:
        cli.error("Выберите один режим проверки, экспорта или resume")
    return args


def npu_configuration(path):
    defaults = {"target": "X1", "xlnx_enable_py3_round": "0"}
    if path is None:
        return defaults, {}, {}
    config = json.loads(path.read_bytes())
    configured = config.get("provider_options", {})
    if set(configured) - {"config_file", "xclbin"}:
        raise ValueError("NPU config понимает параметры config_file и xclbin")
    options = dict(defaults, **configured)
    hashes = {}
    for key in ("config_file", "xclbin"):
        if key in options:
            source = (path.parent / options[key]).resolve(strict=True)
            hashes[key] = p.file_hash(source)
            options[key] = str(source)
    artifacts = config.get("artifacts", {})
    allowed = {"embedding": {"e5-1", "e5-16"}, "vector": {"dense", "entity-name", "entity-context"}}
    for section, entries in artifacts.items():
        for name, item in entries.items():
            source = (path.parent / item["path"]).resolve(strict=True)
            if (name not in allowed.get(section, ()) or item["precision"] not in ("INT8", "BF16")
                    or p.file_hash(source) != item["sha256"] or not re.fullmatch("[a-f0-9]{64}", item["source_sha256"])):
                raise ValueError(f"Несовместимый NPU артефакт: {source}")
            item["path"] = str(source)
    return options, artifacts, hashes


def preflight(args, hardware, options, artifacts, hashes):
    frozen_preflight(args)
    for source in (args.archive, p.ARCHIVE, p.OUTPUT, OUTPUT.parent / "COMP-RET-010B-VALIDATION-POLICY",
                   OUTPUT.parent / "COMP-RET-010C-VALIDATOR-ABLATION", args.models_dir, p.ROOT / "config"):
        for target in (args.output, args.cache_dir):
            if target.is_relative_to(source.resolve()) or source.resolve().is_relative_to(target):
                raise ValueError(f"Вывод пересекается с исходными данными: {target}")
    if not args.cache_dir.is_relative_to(args.output):
        raise ValueError("Кеш должен находиться внутри каталога результата")
    pairs, profiles, source, meta, dataset = ret.load_inputs(args)
    archive = ret.archived_c2(args, pairs, source, profiles, meta)
    pilot = pilot_questions(pairs, meta)
    transport = source["configuration"]
    registry = json.loads(p.REGISTRY.read_bytes())
    if transport["prompt"] != local.PROMPT or transport["generation"] != local.GENERATION:
        raise ValueError("Изменились prompt или generation")
    identity = dict(schema=SCHEMA, translation=model_info(args, source), server=transport["server"],
                    embedding=embedding_info(args.calibration_dir), dataset=dataset,
                    frozen_versions=registry["versions"], frozen_provenance=registry["provenance"],
                    profiles=[profile.record() for profile in profiles], seed=reporting.SEED, draws=reporting.DRAWS,
                    pilot=[row["question_id"] for row in pilot], inputs=dict(
                        registry=p.file_hash(p.REGISTRY), split=p.file_hash(p.SPLIT), questions=p.file_hash(args.questions_file),
                        archive=p.digest(sealed(args.archive / "manifest.json")), publication_c=ret.PUBLIC_C_SHA,
                        corpus=p.file_hash(args.corpus), index=p.file_hash(args.calibration_dir / "baseline-index.json"),
                        graph=p.file_hash(args.calibration_dir / "graph.json")),
                    threads=args.torch_threads, max_rss_gib=args.max_rss_gib, min_free_gib=args.min_free_gib,
                    allow_mixed=args.allow_mixed, dml_device_id=options[hw.DML].options["device_id"],
                    npu_artifacts=artifacts, npu_options=options[hw.VITIS].options, npu_option_hashes=hashes,
                    prompt=local.PROMPT, generation=local.GENERATION, independent_external_holdout=False,
                    hardware=dict(hardware, llama_devices=re.sub(r", \d+ MiB free", "", hardware["llama_devices"])),
                    code={path.name: p.file_hash(path) for path in
                          (*Path(__file__).parent.glob("comp_ret_011*.py"), Path(local.__file__),
                           Path(ret.decision.__code__.co_filename))})
    return identity, pairs, profiles, meta, pilot, archive


def check_other_run():
    current = psutil.Process()
    launcher_tree = {current.pid, *(parent.pid for parent in current.parents())}
    for process in psutil.process_iter(("pid", "name", "cmdline")):
        try:
            command = process.info["cmdline"] or []
            if process.pid in launcher_tree or not command:
                continue
            name = (process.info["name"] or "").lower()
            if "llama-server" in name:
                raise ValueError(f"Остановите работающий llama-server PID {process.pid}")
            if "python" in name and benchmark_entry(command[1:]) and not set(command) & {"--probe", "--dry-run"}:
                raise ValueError(f"Обнаружен конкурирующий benchmark PID {process.pid}")
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue


def benchmark_entry(arguments):
    args = iter(arguments)
    for arg in args:
        if arg == "-c":
            return False
        if arg in ("-m", "-X", "-W"):
            operand = next(args, "")
            if arg != "-m":
                continue
            name = operand.rsplit(".", 1)[-1]
        elif arg.startswith("-"):
            continue
        else:
            name = Path(arg).stem
        return bool(re.match(r"^(?:(?:run_|exp_\d+_)?comp_ret_|(?:run_)?benchmark|exp_19)", name, re.I))
    return False


def recover_a0(folder, previous, identity, pairs, pilot):
    if p.digest(previous["code"]) != LEGACY_CODE_SHA256:
        raise ValueError("Неподдерживаемая версия прежнего прогона COMP-RET-011")
    changed = sorted(key for key in previous.keys() | identity.keys()
                     if key != "code" and previous.get(key) != identity.get(key))
    if changed:
        raise ValueError("Для переноса A0 должны совпадать входы и окружение. Отличия: " + ", ".join(changed))

    signature = p.digest(previous)
    path = folder / "EXP-21A.json"
    stored = sealed(path)
    if stored["signature"] != signature or stored["stage"] != "A":
        raise ValueError("Отчёт EXP-21A принадлежит другому прогону")
    result = stored["result"]
    if result["details"]["backends"]["A0"]["status"] != "COMPLETE":
        raise ValueError("Для восстановления требуется завершённый CPU baseline A0")
    measured = [row for row in result["measurements"] if row["mode"] == "A0"]
    by_key = {(row["cohort"], row["phase"], row["sample"]): row for row in measured}
    store = p.Checkpoints(folder / "checkpoints", signature)
    recovered = {}
    for cohort, inputs in (("pilot", pilot), ("full", pairs)):
        keys = [("cold", "first"), *(("warm", row["question_id"]) for row in inputs)]
        recovered[cohort] = []
        for phase, sample in keys:
            row = by_key.get((cohort, phase, sample))
            checkpoint = store.get("measurements", ("A", cohort, "A0", phase, sample))
            if (row is None or checkpoint != {k: v for k, v in row.items()
                                              if k not in ("equal_cpu_text", "equal_cpu_raw")}
                    or row["stage"] != "A"):
                raise ValueError(f"Контрольная точка A0 не соответствует отчёту: {cohort}/{phase}/{sample}")
            recovered[cohort].append(checkpoint)
    if sum(map(len, recovered.values())) != len(by_key) or len(by_key) != len(measured):
        raise ValueError("Матрица A0 содержит лишние или повторяющиеся наблюдения")
    return recovered, dict(directory=str(folder), manifest_sha256=signature, report_sha256=p.file_hash(path))


def resume_output(args, identity, pairs, pilot):
    manifest_path = args.output / "manifest.json"
    if not args.resume or not manifest_path.is_file():
        return identity, {}
    previous = sealed(manifest_path)
    if previous == identity:
        return identity, {}
    if (previous.get("schema") != SCHEMA or "recovered_a0" in previous
            or any((args.output / f"EXP-21{stage}.json").exists() for stage in STAGES[1:])):
        raise ValueError("Несовместимый манифест resume. Укажите новый --output")
    recovered, source = recover_a0(args.output, previous, identity, pairs, pilot)
    cache_relative = args.cache_dir.relative_to(args.output)
    target = args.output / "recovery-v2"
    if target.resolve() != target:
        raise ValueError("Каталог recovery-v2 должен находиться внутри исходного прогона")
    args.output = target
    args.cache_dir = target / cache_relative
    return dict(identity, recovered_a0=source), recovered


def export_models(args, identity, profiles, meta):
    assets = args.output / "onnx"
    encoder = hw.E5Embedding(identity["embedding"]["model"], directory=assets / "embedding",
                             export_identity=p.digest(identity["embedding"]))
    examples = (("e5-dynamic", 1, None), ("e5-1", 1, 512), ("e5-16", 16, 512))
    exported = {"embedding": {}, "vector": {}}
    for key, batch, width in examples:
        inputs = hw.export_inputs(encoder.tokenizer, batch, width)
        path, seconds = hw.export_e5(encoder, key, inputs, dynamic=width is None)
        exported["embedding"][key] = dict(path=str(path), sha256=p.file_hash(path), export_seconds=seconds)
    frozen_args = Namespace(**dict(vars(args), cache_dir=assets / "snapshot-cache"))
    with ret.frozen_runtime(frozen_args, profiles, meta) as retrieval:
        matrices = {"dense": retrieval.dense}
        for key, matrix in zip(("entity-name", "entity-context"), retrieval.linker.vectors, strict=True):
            unit = matrix.astype(np.float64)
            unit /= np.linalg.norm(unit, axis=1, keepdims=True)
            matrices[key] = unit
        for key, matrix in matrices.items():
            path = hw.vector_model(matrix, assets / "vector")
            exported["vector"][key] = dict(path=str(path), sha256=p.file_hash(path))
    save_json(args.output / "exports.json", dict(status="EXPORT ONLY", models=exported))


def main(argv=None):
    args = parse_arguments(argv)
    options, artifacts, hashes = npu_configuration(args.npu_config)
    ort = hw.availability(Path(sys.executable), args.dml_python.resolve(), args.npu_python.resolve(),
                          args.dml_device_id, options, args.allow_mixed)
    hardware = hardware_inventory(args, ort)
    if args.probe:
        print(json.dumps(hardware, ensure_ascii=False, indent=2))
        return 0
    print("ПРЕДУПРЕЖДЕНИЕ: ПРОВЕРКА ЧИТАЕТ ЗАКРЕПЛЁННЫЕ МОДЕЛИ И СНИМКИ; ИНФЕРЕНС ОТКЛЮЧЁН.", flush=True)
    identity, pairs, profiles, meta, pilot, archive = preflight(args, hardware, ort, artifacts, hashes)
    if args.dry_run:
        print(json.dumps(dict(status="NOT RUN", stage=args.stage, questions=len(pairs), pilot=len(pilot),
                              pilot_strata=Counter(row["question_type"] for row in pilot),
                              split=Counter(row["split"] for row in meta.values()), blocks=identity["translation"]["blocks"],
                              pilot_ids=identity["pilot"], backend_inventory=hardware, output=str(args.output)),
                         ensure_ascii=False, indent=2))
        return 0
    check_other_run()
    sys.path.insert(0, str(args.comparison_root.resolve() / "src"))
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      TOKENIZERS_PARALLELISM="false", RAGAS_DO_NOT_TRACK="true", MLFLOW_DISABLE_TELEMETRY="true")
    blocked = block_external_network()
    import torch

    torch.set_num_interop_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUTPUT.parent / ".comp-ret-011.lock"), timeout=0):
        identity, recovered = resume_output(args, identity, pairs, pilot)
        manifest_path = args.output / "manifest.json"
        if args.export_onnx:
            if manifest_path.exists():
                raise ValueError("Для экспорта укажите отдельный каталог или выполните его до benchmark")
            print("ПРЕДУПРЕЖДЕНИЕ: ЭКСПОРТ ONNX ИЗ ЛОКАЛЬНЫХ ВЕСОВ НА СИНТЕТИЧЕСКИХ ВХОДАХ.", flush=True)
            with Resources(args) as resources:
                export_models(args, identity, profiles, meta)
                resources.guard()
            return 0
        if args.resume and not recovered and not manifest_path.is_file():
            raise ValueError("Resume требует существующий manifest.json")
        if recovered:
            args.output.mkdir(exist_ok=True)
            print(f"Восстановлены {len(recovered['pilot']) - 1} pilot и {len(recovered['full']) - 1} full "
                  f"измерений A0. Вывод: {args.output}", flush=True)
        if not manifest_path.exists() and any(path.name not in ("onnx", "exports.json") for path in args.output.iterdir()):
            raise ValueError("Для нового эксперимента нужен пустой каталог")
        identity = write_once(manifest_path, identity)
        save_json(args.output / "provenance.json", dict(inputs=identity["inputs"], hardware=hardware,
                                                       manifest_sha256=p.digest(identity),
                                                       recovered_a0=identity.get("recovered_a0")))
        results = {}
        for stage in STAGES:
            path = args.output / f"EXP-21{stage}.json"
            if path.exists():
                stored = sealed(path)
                if stored["signature"] != p.digest(identity) or stored["stage"] != stage:
                    raise ValueError(f"Несовместимый отчёт {path}")
                if stage == "D" and args.stage in ("D", "all") and stored["profile_filter"] != args.profile:
                    raise ValueError("Изменился профиль EXP-21D. Укажите новый каталог результата.")
                results[stage] = stored["result"]
        selected = STAGES if args.stage == "all" else (args.stage,)
        for stage in selected:
            if stage in results:
                continue
            write_once(args.output / f"plan-{stage}.json", dict(signature=p.digest(identity),
                       profile_filter=args.profile if stage == "D" else None,
                       prerequisite_stages=sorted(results) if stage == "D" else []))
            print(f"ПРЕДУПРЕЖДЕНИЕ: EXP-21{stage} ЗАПУСКАЕТ РЕАЛЬНОЕ ИЗМЕРЕНИЕ.", flush=True)
            with Resources(args, ort[hw.CPU].inventory.get("dxgi", ())) as resources, ExitStack() as stack:
                study = Study(args, identity, pairs, profiles, meta, pilot, archive, hardware, ort, resources,
                              recovered_translation=recovered)
                results[stage] = study.d(stack, results) if stage == "D" else getattr(study, stage.lower())(stack)
                resources.guard()
                results[stage]["details"]["gpu_telemetry"] = dict(resources.gpu.stage_peak,
                    observations=resources.gpu.sample_count, source="Windows GPU performance counters")
            if blocked:
                raise RuntimeError(f"Заблокированы внешние обращения: {blocked}")
            write_once(args.output / f"EXP-21{stage}.json", dict(signature=p.digest(identity), stage=stage,
                       profile_filter=args.profile if stage == "D" else None, result=results[stage]))
            reporting.report(args.output, results, meta)
        reporting.report(args.output, results, meta)
        save_json(args.output / "complete.json", dict(signature=p.digest(identity),
                  stages={stage: value["status"] for stage, value in results.items()},
                  report_sha256=p.file_hash(args.output / "report_manifest.json")))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Прервано. Для продолжения повторите команду с -Resume.", file=sys.stderr)
        raise SystemExit(130) from None
