"""Изолированное окружение ONNX Runtime для COMP-RET-011."""

import argparse
from collections import Counter
import ctypes
import json
import os
from pathlib import Path
import pickle
import sys
from time import perf_counter
from uuid import UUID


CPU = "CPUExecutionProvider"
DML = "DmlExecutionProvider"
VITIS = "VitisAIExecutionProvider"


def dxgi_adapters():
    if sys.platform != "win32":
        return []

    class AdapterDesc(ctypes.Structure):
        _fields_ = [("name", ctypes.c_wchar * 128), ("vendor", ctypes.c_uint),
                    ("device", ctypes.c_uint), ("subsystem", ctypes.c_uint),
                    ("revision", ctypes.c_uint), ("dedicated", ctypes.c_size_t),
                    ("dedicated_system", ctypes.c_size_t), ("shared", ctypes.c_size_t),
                    ("luid", ctypes.c_int64)]

    def method(pointer, index, result, *args):
        table = ctypes.cast(pointer, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))[0]
        return ctypes.WINFUNCTYPE(result, ctypes.c_void_p, *args)(table[index])

    factory = ctypes.c_void_p()
    iid = (ctypes.c_byte * 16).from_buffer_copy(UUID("7b7166ec-21c7-44ae-b21a-c9ae321ae369").bytes_le)
    create = ctypes.WinDLL("dxgi").CreateDXGIFactory
    create.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    create.restype = ctypes.c_long
    if create(ctypes.byref(iid), ctypes.byref(factory)) != 0:
        return []
    adapters = []
    try:
        enum = method(factory, 7, ctypes.c_long, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p))
        for index in range(32):
            adapter = ctypes.c_void_p()
            if enum(factory, index, ctypes.byref(adapter)) != 0:
                break
            try:
                desc = AdapterDesc()
                if method(adapter, 8, ctypes.c_long, ctypes.POINTER(AdapterDesc))(adapter, ctypes.byref(desc)) == 0:
                    luid = f"0x{desc.luid >> 32 & 0xffffffff:08x}_0x{desc.luid & 0xffffffff:08x}"
                    adapters.append(dict(index=index, name=desc.name, vendor=desc.vendor, device=desc.device,
                                         dedicated_bytes=desc.dedicated, shared_limit_bytes=desc.shared, luid=luid))
            finally:
                method(adapter, 2, ctypes.c_ulong)(adapter)
    finally:
        method(factory, 2, ctypes.c_ulong)(factory)
    return adapters


def probe():
    try:
        import onnxruntime as ort

        return dict(version=ort.__version__, providers=ort.get_available_providers(),
                    dxgi=dxgi_adapters(), python=sys.version.split()[0])
    except (ImportError, OSError) as exc:
        return dict(providers=[], reason=str(exc), dxgi=dxgi_adapters())


def pack_array(array):
    return array.dtype.str, array.shape, array.tobytes()


def unpack_array(packet):
    import numpy as np

    dtype, shape, payload = packet
    return np.frombuffer(payload, dtype=dtype).reshape(shape)


def execution_evidence(provider, events, allow_mixed, assignment=None):
    counts = Counter(event["args"]["provider"] for event in events
                     if event.get("cat") == "Node" and event.get("args", {}).get("provider")
                     and event.get("name", "").endswith("_kernel_time"))
    if not counts[provider]:
        raise ValueError(f"{provider}: отсутствуют выполненные ядра в ORT profile ({dict(counts)})")
    mixed = any(count for ep, count in counts.items() if ep != provider)
    if provider == VITIS:
        devices = {row["name"].upper(): row["nodeNum"] for row in (assignment or {}).get("deviceStat", [])}
        if not devices.get("NPU", 0):
            raise ValueError("Vitis AI: отчёт назначения не подтверждает NPU")
        mixed = mixed or bool(devices.get("CPU"))
    if mixed and not allow_mixed:
        raise ValueError(f"{provider}: обнаружена CPU-часть; для mixed нужен --allow-mixed")
    return dict(provider=provider, nodes=dict(counts), execution="mixed" if mixed else "device",
                npu_assignment=assignment)


def open_session(ort, request):
    provider = request["provider"]
    if provider not in ort.get_available_providers():
        raise ValueError(f"{provider} отсутствует в {ort.get_available_providers()}")
    options = ort.SessionOptions()
    options.intra_op_num_threads = request["threads"]
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.enable_mem_pattern = provider != DML
    options.enable_profiling = provider != CPU
    if options.enable_profiling:
        options.profile_file_prefix = request["profile"]
    if provider != CPU and not request["allow_mixed"]:
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    providers = [(provider, request["options"])]
    if provider != CPU and request["allow_mixed"]:
        providers.append(CPU)
    if provider == VITIS:
        os.environ["XLNX_ONNX_EP_REPORT_FILE"] = "vitisai_ep_report.json"
    started = perf_counter()
    session = ort.InferenceSession(request["model"], sess_options=options, providers=providers)
    session.disable_fallback()
    if provider not in session.get_providers():
        raise ValueError(f"{provider}: ORT заменил EP на {session.get_providers()}")
    return session, perf_counter() - started


def serve():
    import onnxruntime as ort

    # Библиотеки EP могут писать в stdout на уровне C/C++.
    with os.fdopen(os.dup(sys.stdout.fileno()), "wb") as channel:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        sessions = {}
        while True:
            try:
                request = pickle.load(sys.stdin.buffer)
            except EOFError:
                return
            try:
                key = request["key"]
                action = request["action"]
                if action == "open":
                    session, seconds = open_session(ort, request)
                    sessions[key] = session, request
                    response = dict(setup_seconds=seconds)
                else:
                    session, settings = sessions[key]
                    if action == "drop":
                        del sessions[key]
                        response = {}
                    elif action == "prove":
                        provider = settings["provider"]
                        path = Path(session.end_profiling())
                        events = json.loads(path.read_bytes())
                        assignment = None
                        if provider == VITIS:
                            reports = list(Path(settings["options"]["cacheDir"]).rglob("vitisai_ep_report.json"))
                            if len(reports) == 1:
                                assignment = json.loads(reports[0].read_bytes())
                        response = execution_evidence(provider, events, settings["allow_mixed"], assignment)
                        response["profile"] = str(path)
                    elif action == "run":
                        inputs = {name: unpack_array(value) for name, value in request["inputs"].items()}
                        started = perf_counter()
                        values, = session.run(None, inputs)
                        elapsed = perf_counter() - started
                        response = dict(values=pack_array(values), inference_seconds=elapsed)
                    else:
                        raise ValueError(f"Неподдерживаемая операция: {action}")
                packet = {"result": response}
            except Exception as exc:
                packet = {"error": f"{type(exc).__name__}: {exc}"}
            pickle.dump(packet, channel, protocol=5)
            channel.flush()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("command", choices=("probe", "serve"))
    args = cli.parse_args()
    if args.command == "probe":
        print(json.dumps(probe(), ensure_ascii=True))
    else:
        serve()
