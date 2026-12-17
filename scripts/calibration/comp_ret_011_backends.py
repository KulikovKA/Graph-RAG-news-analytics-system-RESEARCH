"""Адаптеры COMP-RET-011. Замороженный runtime сохраняет прежний default."""

from concurrent.futures import ThreadPoolExecutor, TimeoutError
from contextlib import contextmanager
from dataclasses import dataclass
from importlib.metadata import version
import json
from pathlib import Path
import pickle
import re
import subprocess
import tempfile
from threading import RLock
from time import perf_counter
from typing import Protocol
from uuid import uuid4

import numpy as np

from calibration import hymt3_local as local
from calibration.comp_ret_010c import decision
from calibration.comp_ret_011_ort import CPU, DML, VITIS, pack_array, unpack_array
from calibration.interactions.cache import file_hash
from calibration.ofat_plan import digest
from calibration.ofat_report import save_json


class Unsupported(RuntimeError):
    """Требуемое устройство или допустимое выполнение не подтверждено."""


class TranslationBackend(Protocol):
    def translate(self, question: str) -> dict: ...


class EmbeddingBackend(Protocol):
    def measure(self, texts: list[str]) -> tuple[np.ndarray, dict]: ...
    def encode(self, texts: list[str]) -> np.ndarray: ...


class VectorSearchBackend(Protocol):
    def scores(self, matrix: np.ndarray, vector: np.ndarray, name: str) -> tuple[np.ndarray, dict]: ...


@dataclass(frozen=True)
class HardwareProfile:
    name: str
    translation: str | None
    embedding: str
    vector: str


@dataclass(frozen=True)
class OrtSettings:
    python: Path
    provider: str
    options: dict
    allow_mixed: bool
    inventory: dict

    def check(self):
        if self.provider not in self.inventory.get("providers", []):
            details = self.inventory.get("reason", self.inventory.get("providers", []))
            raise Unsupported(f"{self.provider} отсутствует в {self.python}: {details}")
        if self.provider == VITIS and not self.options.get("xclbin"):
            raise Unsupported("AMD XDNA X1: требуется phoenix/4x4.xclbin в --npu-config")


ORT_SCRIPT = Path(__file__).with_name("comp_ret_011_ort.py")
NPU_TIMEOUT = 120
NOT_AVAILABLE = "NOT AVAILABLE"


def ort_probe(python):
    try:
        result = subprocess.run([str(python), str(ORT_SCRIPT), "probe"], capture_output=True, check=True, timeout=30)
        return json.loads(result.stdout.splitlines()[-1])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError) as exc:
        return dict(providers=[], reason=str(exc))


def availability(python, dml_python, npu_python, device_id, npu_options, mixed):
    cpu = ort_probe(python)
    dml = ort_probe(dml_python) if dml_python != python else cpu
    npu = ort_probe(npu_python) if npu_python != python else cpu
    adapters = dml.get("dxgi", cpu.get("dxgi", []))
    amd = [item["index"] for item in adapters
           if item["vendor"] == 0x1002 and "780m" in item["name"].lower()]
    selected = device_id if device_id is not None else (amd[0] if len(amd) == 1 else None)
    if DML in dml.get("providers", []) and selected not in amd:
        dml = dict(dml, providers=[ep for ep in dml.get("providers", []) if ep != DML],
                   reason="DXGI device_id Radeon 780M не подтверждён")
    dml = dict(dml, dxgi=adapters, matching_device_ids=amd, selected_device_id=selected)
    return {
        CPU: OrtSettings(python, CPU, {}, False, cpu),
        DML: OrtSettings(dml_python, DML, {"device_id": selected}, mixed, dml),
        VITIS: OrtSettings(npu_python, VITIS, npu_options, mixed, npu),
    }


class OrtWorker:
    def __init__(self, settings, threads, output, guard=None):
        self.settings, self.threads, self.output = settings, threads, output
        self.guard = guard
        self.process = None

    def __enter__(self):
        self.settings.check()
        self.output.mkdir(parents=True, exist_ok=True)
        self.log = (self.output / "worker.log").open("ab")
        try:
            self.process = subprocess.Popen([str(self.settings.python), str(ORT_SCRIPT), "serve"],
                                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log)
        except BaseException:
            self.log.close()
            raise
        self.io = ThreadPoolExecutor(max_workers=1)
        return self

    def __exit__(self, *_):
        try:
            if self.process.poll() is None:
                self.process.kill()
            self.process.wait()
        finally:
            self.io.shutdown(wait=True, cancel_futures=True)
            self.process.stdin.close()
            self.process.stdout.close()
            self.log.close()

    def call(self, key, action, **data):
        def exchange():
            pickle.dump(dict(key=key, action=action, **data), self.process.stdin, protocol=5)
            self.process.stdin.flush()
            return pickle.load(self.process.stdout)

        future = self.io.submit(exchange)
        deadline = perf_counter() + (NPU_TIMEOUT if self.settings.provider == VITIS else 180)
        try:
            while True:
                try:
                    packet = future.result(timeout=0.25)
                    break
                except TimeoutError:
                    if self.guard is not None:
                        self.guard()
                    if perf_counter() >= deadline:
                        raise
        except MemoryError:
            raise
        except (TimeoutError, EOFError, OSError) as exc:
            raise Unsupported(f"{self.settings.provider}: сбой/таймаут {action}, лог {self.log.name}") from exc
        if "error" in packet:
            raise Unsupported(f"{self.settings.provider}: {packet['error']}")
        return packet["result"]

    def open(self, model, key, example):
        directory = self.output / key
        directory.mkdir(exist_ok=True)
        attempt = directory / uuid4().hex
        attempt.mkdir()
        opts = dict(self.settings.options)
        if self.settings.provider == VITIS:
            opts.update(cacheDir=str(attempt), cacheKey="model", enable_cache_file_io_in_mem="0")
        result = self.call(key, "open", model=str(model), threads=self.threads, options=opts,
                           provider=self.settings.provider, allow_mixed=self.settings.allow_mixed,
                           profile=str(attempt / "assignment"))
        warm = self.run(key, example)
        result["cold_inference_seconds"] = warm["inference_seconds"]
        if self.settings.provider != CPU:
            result.update(self.call(key, "prove"))
        else:
            result.update(provider=CPU, execution="cpu")
        return result

    def run(self, key, inputs):
        started = perf_counter()
        result = self.call(key, "run", inputs={name: pack_array(value) for name, value in inputs.items()})
        result["values"] = unpack_array(result["values"])
        result["worker_roundtrip_seconds"] = perf_counter() - started
        return result


def gpu_devices(info):
    return re.findall(r"(?mi)^\s*(Vulkan\d+):[ \t]+.*\bAMD Radeon.*\b780M\b", info)


def verified_offload(log, requested, device):
    observed = re.findall(r"(?im)offloaded\s+(\d+)\s*/\s*(\d+)\s+layers\s+to GPU", log)
    if not requested:
        if any(int(gpu) for gpu, _ in observed) or re.search(r"(?im)using device Vulkan\d+", log):
            raise Unsupported("A0: обнаружен GPU offload")
        return dict(offloaded_layers=0, layer_slots=int(observed[-1][1]) if observed else None)
    buffer_sizes = re.findall(rf"(?im)\b{re.escape(device)}\s+model buffer size\s*=\s*(\d+(?:\.\d+)?)\s+MiB",
                              log)
    if not observed or not any(float(size) > 0 for size in buffer_sizes):
        raise Unsupported(f"{device}: llama.cpp не подтвердил GPU и фактическую выгрузку слоёв")
    used, total = map(int, observed[-1])
    if not 0 < used <= total or used != min(requested, total):
        raise Unsupported(f"{device}: запрошено {requested}, выгружено {used}/{total}")
    return dict(offloaded_layers=used, layer_slots=total, device=device,
                gpu_model_buffer_mib=sum(map(float, buffer_sizes)),
                execution="mixed" if used < total else "gpu_layers")


class LlamaTranslation:
    def __init__(self, client, evidence, log_path):
        self.client, self.evidence, self.log_path = client, evidence, log_path

    def translate(self, question):
        started = perf_counter()
        response = self.client.post("/v1/chat/completions", json=dict(messages=local.messages(question), **local.GENERATION))
        response.raise_for_status()
        payload = response.json()
        latency = perf_counter() - started
        choice, = payload["choices"]
        raw, finish = choice["message"]["content"], choice["finish_reason"]
        if not isinstance(raw, str) or finish not in ("stop", "length"):
            raise ValueError(f"Некорректный ответ llama-server: {self.log_path}")
        check = perf_counter()
        selected = decision("C2", {"attempts": [{"raw_translation": raw, "finish_reason": finish}]})
        technical = perf_counter() - check
        timing = payload.get("timings", {})
        usage = payload.get("usage", {})
        return dict(selected, raw=raw, finish_reason=finish, latency_seconds=latency,
                    technical_seconds=technical, prompt_tokens=usage.get("prompt_tokens"),
                    generation_tokens=usage.get("completion_tokens"), prompt_tps=timing.get("prompt_per_second"),
                    generation_tps=timing.get("predicted_per_second"))


@contextmanager
def translation_session(args, mode, hardware, model, server, log_path):
    device = None
    if mode != "A0":
        devices = gpu_devices(hardware["llama_devices"])
        if len(devices) != 1:
            raise Unsupported("Требуется одно подтверждённое Vulkan-устройство Radeon 780M")
        device, = devices
    layers = model["blocks"]
    requested = {"A0": 0, "A1": max(1, layers // 2), "A2": layers + 1}[mode]
    settings = dict(server, gpu_offload=requested, device=device)
    if device:
        # В llama.cpp строки о размещении тензоров проходят на уровне trace.
        settings["log_verbosity"] = 4
    log_path.parent.mkdir(parents=True, exist_ok=True)
    ready = False
    try:
        with local.serve(Path(hardware["llama_path"]), model, settings, args, log_path) as (client, stats, guard):
            ready = True
            try:
                evidence = verified_offload(log_path.read_text(encoding="utf-8", errors="replace"), requested, device)
            except Unsupported as exc:
                raise Unsupported(f"{exc}. Лог: {log_path}") from exc
            evidence.update(requested_layers=requested, gguf_blocks=layers, log=str(log_path),
                            log_verbosity=settings.get("log_verbosity"))
            yield LlamaTranslation(client, evidence, log_path), stats, guard
    except RuntimeError as exc:
        if ready or mode == "A0":
            raise
        raise Unsupported(str(exc)) from exc


def tokenize(tokenizer, texts, width=None):
    rows = tokenizer.encode_batch(["query: " + text for text in texts])
    length = max(len(row.ids) for row in rows)
    if width is not None and length > width:
        raise ValueError("Статическая форма не покрывает закреплённый truncation")
    inputs = {key: np.zeros((len(rows), width or length), dtype=np.int64)
              for key in ("input_ids", "attention_mask", "token_type_ids")}
    for index, row in enumerate(rows):
        for key, values in zip(inputs, (row.ids, row.attention_mask, row.type_ids), strict=True):
            inputs[key][index, :len(values)] = values
    return inputs


def export_inputs(tokenizer, batch, width):
    return tokenize(tokenizer, ["What is the reference value?"] * batch, width)


class E5Embedding:
    def __init__(self, description, worker=None, directory=None, export_identity=None, artifacts=None):
        from tokenizers import Tokenizer

        self.description, self.worker, self.directory = description, worker, directory
        started = perf_counter()
        self.tokenizer = Tokenizer.from_file(description["tokenizer"])
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(max_length=512)
        if self.tokenizer.token_to_id("[PAD]") != 0:
            raise ValueError("Нарушена совместимость E5 padding")
        self.setup_seconds = perf_counter() - started
        self.model = None
        self.hits = 0
        self._lock = RLock()
        self.sessions = {}
        self.export_identity = export_identity
        self.artifacts = artifacts or {}

    def prepare_torch(self):
        from cgraph.entity_linking import E5Encoder

        if self.model is None:
            start = perf_counter()
            encoder = E5Encoder(self.description)
            encoder.load()
            self.model = encoder._model
            self.setup_seconds += perf_counter() - start
        return self.model

    def measure(self, texts):
        from cgraph.semantic_concepts import pool_e5

        mode = self.worker.settings.provider if self.worker else None
        start = perf_counter()
        inputs = tokenize(self.tokenizer, texts, 512 if mode == VITIS else None)
        token_seconds = perf_counter() - start
        extra = {}
        if mode:
            shape = str(len(texts)) if mode == VITIS else "dynamic"
            key = "e5-" + shape
            if key not in self.sessions:
                example = export_inputs(self.tokenizer, len(texts) if mode == VITIS else 1,
                                        512 if mode == VITIS else None)
                base, export_seconds = export_e5(self, key, example, dynamic=mode != VITIS)
                model, precision = hardware_artifact(base, self.artifacts.get(key))
                details = self.worker.open(model, key, inputs)
                self.sessions[key] = dict(details, artifact=str(model), sha256=file_hash(model),
                                          export_seconds=export_seconds, precision=precision)
            output = self.worker.run(key, inputs)
            hidden = output.pop("values")
            extra.update(output)
        else:
            import torch

            model = self.prepare_torch()
            infer_start = perf_counter()
            with torch.inference_mode():
                hidden = model(**{name: torch.from_numpy(value) for name, value in inputs.items()}).last_hidden_state.numpy()
            extra["inference_seconds"] = perf_counter() - infer_start
        norm_start = perf_counter()
        pooled = pool_e5(hidden, inputs["attention_mask"]).astype(np.float64)
        pooled /= np.linalg.norm(pooled, axis=1, keepdims=True)
        if pooled.shape != (len(texts), 384) or not np.isfinite(pooled).all():
            raise ValueError("Невалидный output E5")
        return pooled, dict(extra, latency_seconds=perf_counter() - start, tokenization_seconds=token_seconds,
                            pooling_seconds=perf_counter() - norm_start, sequence_width=inputs["input_ids"].shape[1],
                            transfer_seconds=None)

    def encode(self, texts):
        # В FROZEN retrieval encoder обрабатывает тексты по одному.
        with self._lock:
            rows = [self.measure([text])[0] for text in texts]
            return np.concatenate(rows) if rows else np.empty((0, 384), dtype=np.float64)


def export_e5(encoder, key, example, *, dynamic):
    import onnx
    import torch

    identity = digest([encoder.export_identity, key, version("torch"), version("transformers"),
                       version("onnx"), "opset17-e5-v1"])
    path = encoder.directory / f"{identity}.onnx"
    marker = path.with_suffix(".json")
    if marker.is_file():
        record = json.loads(marker.read_bytes())
        if record["sha256"] != file_hash(path):
            raise ValueError(f"Нарушена целостность ONNX {path}")
        return path, None

    class HiddenState(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, input_ids, attention_mask, token_type_ids):
            return self.model(input_ids=input_ids, attention_mask=attention_mask,
                              token_type_ids=token_type_ids).last_hidden_state

    encoder.directory.mkdir(parents=True, exist_ok=True)
    names = list(example)
    axes = {name: {0: "batch", 1: "sequence"} for name in (*names, "hidden")} if dynamic else None
    started = perf_counter()
    model = encoder.prepare_torch()
    with tempfile.TemporaryDirectory(dir=encoder.directory) as directory:
        temporary = Path(directory) / "export.onnx"
        torch.onnx.export(HiddenState(model), tuple(map(torch.from_numpy, example.values())), str(temporary),
                          input_names=names, output_names=["hidden"], dynamic_axes=axes,
                          opset_version=17, dynamo=False, external_data=False)
        onnx.checker.check_model(str(temporary))
        temporary.replace(path)
    elapsed = perf_counter() - started
    save_json(marker, dict(identity=identity, sha256=file_hash(path), export_seconds=elapsed))
    encoder.model = None
    return path, elapsed


class ExactVectorSearch:
    def __init__(self, worker=None, directory=None, artifacts=None):
        self.worker, self.directory = worker, directory
        self.sessions = {}
        self.artifacts = artifacts or {}

    def scores(self, matrix, vector, name):
        if self.worker is None:
            start = perf_counter()
            values = matrix @ vector
            return values, dict(compute_seconds=perf_counter() - start, transfer_seconds=0.0)
        if name not in self.sessions:
            started = perf_counter()
            base = vector_model(matrix, self.directory)
            model, precision = hardware_artifact(base, self.artifacts.get(name))
            example = {"query": np.asarray(vector, dtype=np.float32).reshape(-1, 1)}
            evidence = self.worker.open(model, name, example)
            self.sessions[name] = dict(evidence, artifact=str(model), sha256=file_hash(model), precision=precision,
                                       matrix_prepare_load_seconds=perf_counter() - started)
        start = perf_counter()
        inputs = {"query": np.asarray(vector, dtype=np.float32).reshape(-1, 1)}
        output = self.worker.run(name, inputs)
        values = output["values"].reshape(-1)
        if values.shape != (len(matrix),) or not np.isfinite(values).all():
            raise ValueError("Невалидные similarity scores")
        return values, dict(compute_seconds=None, transfer_seconds=None,
                            synchronized_run_seconds=output["inference_seconds"],
                            worker_roundtrip_seconds=output["worker_roundtrip_seconds"],
                            scoring_seconds=perf_counter() - start)

    def cosine(self, left, right, name):
        if self.worker is None:
            from cgraph.semantic_concepts import cosine_matrix

            return cosine_matrix(left, right)
        if name not in self.sessions:
            unit_right = right.astype(np.float64)
            unit_right /= np.linalg.norm(unit_right, axis=1, keepdims=True)
        else:
            unit_right = right
        unit_left = left.astype(np.float64)
        unit_left /= np.linalg.norm(unit_left, axis=1, keepdims=True)
        scores = np.asarray([self.scores(unit_right, row, name)[0] for row in unit_left], dtype=np.float64)
        result = np.clip(scores, -1, 1)
        # Тождественные исходные строки по протоколу имеют cosine ровно 1.
        for i, vector in enumerate(left):
            result[i, np.all(right == vector, axis=1)] = 1.0
        return result


def vector_model(matrix, directory):
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    values = np.ascontiguousarray(matrix, dtype=np.float32)
    from hashlib import sha256

    identity = digest([list(values.shape), sha256(values.data).hexdigest(), "MatMul-fp32-v1"])
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{identity}.onnx"
    marker = path.with_suffix(".json")
    if not marker.is_file():
        rows, dims = values.shape
        graph = helper.make_graph([helper.make_node("MatMul", ["matrix", "query"], ["scores"])], "exact-similarity",
                                  [helper.make_tensor_value_info("query", TensorProto.FLOAT, [dims, 1])],
                                  [helper.make_tensor_value_info("scores", TensorProto.FLOAT, [rows, 1])],
                                  initializer=[numpy_helper.from_array(values, "matrix")])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
        onnx.checker.check_model(model)
        from calibration.ofat_report import atomic_bytes

        atomic_bytes(path, model.SerializeToString())
        save_json(marker, dict(identity=identity, sha256=file_hash(path)))
    elif json.loads(marker.read_bytes())["sha256"] != file_hash(path):
        raise ValueError(f"Нарушена целостность матрицы ONNX {path}")
    return path


def hardware_artifact(base, artifact):
    if artifact is None:
        return base, "FP32"
    import onnx

    model = Path(artifact["path"])
    if file_hash(base) != artifact["source_sha256"] or file_hash(model) != artifact["sha256"]:
        raise ValueError(f"NPU артефакт не связан с исходным ONNX: {model}")

    def interface(path):
        graph = onnx.load(str(path), load_external_data=False).graph
        if any(tensor.data_location == onnx.TensorProto.EXTERNAL for tensor in graph.initializer):
            raise ValueError(f"NPU артефакт должен содержать веса в одном файле: {path}")
        return [(item.name, item.type.SerializeToString()) for item in (*graph.input, *graph.output)]

    if interface(base) != interface(model):
        raise ValueError(f"NPU артефакт меняет входы или выходы: {model}")
    return model, artifact["precision"]
