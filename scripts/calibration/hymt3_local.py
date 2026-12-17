"""Локальный транспорт и проверка весов EXP-19."""

from collections import Counter
from contextlib import contextmanager
import csv
import os
from pathlib import Path
import re
import secrets
import shutil
import socket
import struct
import subprocess
from threading import Event, Thread
from time import perf_counter

import httpx
import psutil

from calibration.groq_study.provider import validate_candidate
from calibration.interactions.cache import file_hash
from run_comp_ret_004 import GIB, ResourceGuard


MODELS = {
    "HY_MT3_1_8B_Q4": ("1.8B", "Q4_K_M", 1348432160,
                        "bae6e591103654ff43ef0de7d1492f6e6df1f955505f6bb2cc52e86fc399a942"),
    "HY_MT3_1_8B_Q8": ("1.8B", "Q8_0", 1908528448,
                        "03e246991a57d31fe01ac203331e032eabd327ffd0098e570411b811f6119af8"),
    "HY_MT3_7B_Q4": ("7B", "Q4_K_M", 5145531232,
                      "e08a5098918c6615e1a84fbe714637237bfdc832e17761bdde4bb65878eb17c9"),
    "HY_MT3_7B_Q8": ("7B", "Q8_0", 8725748608,
                      "f116ef733c802630375183ba5f6c8f92506f2d354ed708f5b2b9efb7cf621849"),
}
REVISIONS = {"1.8B": "02969629feae5b30a9c084179517a5de188f8862",
             "7B": "4447cb3fa166b0a9b7219fe942a7fa979ac46423"}
PROMPT = "Translate the following segment into English, without additional explanation:\n\n"
GENERATION = dict(temperature=0, seed=20261203, max_tokens=512, repeat_penalty=1.05,
                  top_p=0.6, top_k=20, n=1, cache_prompt=False)
WARMUP = "Какова температура воды?"
SPECIAL = re.compile(r"<[|｜][^<>\n]+[|｜]>|</?think>|\[/?INST\]|</?s>")


def gguf_metadata(path, *, include_blocks=False):
    with path.open("rb") as stream:
        def read(size):
            data = stream.read(size)
            if len(data) != size:
                raise ValueError(f"Усечённый GGUF: {path.name}")
            return data

        def unpack(fmt):
            return struct.unpack("<" + fmt, read(struct.calcsize("<" + fmt)))[0]

        def string(keep):
            size = unpack("Q")
            if size > 16 * 1024**2:
                raise ValueError("Недопустимый размер строки GGUF")
            if keep:
                return read(size).decode("utf-8")
            stream.seek(size, os.SEEK_CUR)
            return None

        scalars = dict(enumerate(("B", "b", "H", "h", "I", "i", "f", "?", None, None, "Q", "q", "d")))

        def value(kind, keep):
            if kind == 8:
                return string(keep)
            if kind in scalars and scalars[kind]:
                return unpack(scalars[kind])
            raise ValueError(f"Неизвестный тип GGUF: {kind}")

        if read(4) != b"GGUF" or (version := unpack("I")) != 3:
            raise ValueError(f"Ожидается GGUF v3: {path.name}")
        tensors, count = unpack("Q"), unpack("Q")
        if not tensors or not 0 < count <= 10000:
            raise ValueError("Недопустимый заголовок GGUF")
        result = dict(gguf_version=version, tensors=tensors)
        for _ in range(count):
            key, kind = string(True), unpack("I")
            keep = key.startswith("general.") or key == "tokenizer.chat_template" or key.endswith(".context_length")
            keep = keep or (include_blocks and key.endswith(".block_count"))
            if kind == 9:
                member, length = unpack("I"), unpack("Q")
                if length > 10_000_000:
                    raise ValueError("Недопустимая длина массива GGUF")
                if scalars.get(member):
                    stream.seek(length * struct.calcsize("<" + scalars[member]), os.SEEK_CUR)
                else:
                    for _ in range(length):
                        value(member, False)
            else:
                item = value(kind, keep)
                if keep:
                    result[key] = item
        if stream.tell() >= path.stat().st_size or not result.get("tokenizer.chat_template"):
            raise ValueError(f"GGUF без данных модели или chat template: {path.name}")
        return result


def inventory(directory):
    with (directory / "hy-mt3-sha256.csv").open(encoding="utf-8-sig", newline="") as stream:
        recorded = {Path(row["Path"]).name: row["Hash"].lower() for row in csv.DictReader(stream)
                    if row["Algorithm"].upper() == "SHA256"}
    result = {}
    from tqdm import tqdm

    for mode, (size, quant, length, sha) in tqdm(MODELS.items(), desc="Проверка GGUF", unit="модель"):
        stem = f"Hy-MT3-{size}"
        path = directory / stem / f"{stem}-{quant}.gguf"
        if path.stat().st_size != length or recorded.get(path.name) != sha or file_hash(path) != sha:
            raise ValueError(f"Размер или SHA-256 отличается от закреплённого: {path.name}")
        metadata = gguf_metadata(path)
        if metadata.get("general.file_type") != {"Q4_K_M": 15, "Q8_0": 7}[quant]:
            raise ValueError(f"Квантизация GGUF отличается: {path.name}")
        result[mode] = dict(path=str(path), model_id=f"tencent/{stem}-GGUF/{path.name}",
                            revision=REVISIONS[size], gguf_sha256=sha, quantization=quant,
                            weight_bytes=length, metadata=metadata)
    return result


def server_binary(override):
    if override is not None:
        return override.resolve(strict=True)
    found = shutil.which("llama-server")
    if found:
        return Path(found).resolve(strict=True)
    packages = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "Microsoft/WinGet/Packages"
    candidates = sorted(packages.glob("ggml.llamacpp_*/**/llama-server.exe"))
    if len(candidates) != 1:
        raise ValueError("Ожидается один llama-server в PATH или WinGet, либо --llama-server")
    return candidates[0]


def probe(binary, option):
    return subprocess.run([str(binary), option], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          encoding="utf-8", errors="replace", timeout=30, check=True).stdout.strip()


def memory_check(rss, available, limit):
    if rss > limit or available < GIB:
        raise MemoryError(f"Предел RAM: дерево процессов {rss / GIB:.2f} GiB, доступно {available / GIB:.2f} GiB")


def process_tree_rss():
    root = psutil.Process()
    rss = root.memory_info().rss
    for child in root.children(recursive=True):
        try:
            rss += child.memory_info().rss
        except psutil.NoSuchProcess:
            continue
    return rss


@contextmanager
def serve(binary, model, settings, args, log_path):
    with socket.socket() as reserve:
        reserve.bind(("127.0.0.1", 0))
        port = reserve.getsockname()[1]
    key = secrets.token_urlsafe(32)
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("LLAMA_")}
    env["LLAMA_API_KEY"] = key
    command = [str(binary), "--model", model["path"], "--host", "127.0.0.1", "--port", str(port),
               "--jinja", "--no-webui", "--no-warmup", "--fit", "off", "--reasoning", "off"]
    for flag, name in (("--threads", "threads"), ("--threads-batch", "threads_batch"),
                       ("--ctx-size", "context_size"), ("--batch-size", "batch_size"),
                       ("--n-gpu-layers", "gpu_offload"), ("--parallel", "parallel")):
        command.extend((flag, str(settings[name])))
    if not settings["gpu_offload"]:
        command.extend(("--device", "none"))
    elif settings.get("device"):
        command.extend(("--device", settings["device"]))
    if "log_verbosity" in settings:
        command.extend(("--log-verbosity", str(settings["log_verbosity"])))

    stop = Event()
    failures = []
    stats = dict(peak_tree_rss_bytes=0)

    def check():
        rss = process_tree_rss()
        stats["peak_tree_rss_bytes"] = max(stats["peak_tree_rss_bytes"], rss)
        memory_check(rss, psutil.virtual_memory().available, args.max_rss_gib * GIB)

    guard = ResourceGuard(args, check)

    def monitor():
        while not stop.wait(0.05):
            try:
                check()
            except (OSError, MemoryError) as error:
                failures.append(error)
                process.terminate()
                return

    with log_path.open("wb") as log:
        guard()
        started = perf_counter()
        process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        worker = Thread(target=monitor, daemon=True)
        try:
            worker.start()
            with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False,
                              headers={"Authorization": f"Bearer {key}"}, timeout=120) as client:
                while True:
                    guard()
                    if process.poll() is not None or perf_counter() - started > 300:
                        raise RuntimeError(f"llama-server не загрузил модель. Журнал: {log_path}")
                    try:
                        ready = client.get("/health", timeout=1).status_code == 200
                    except httpx.TransportError:
                        ready = False
                    if ready:
                        break
                    stop.wait(0.2)
                stats["cold_load_seconds"] = perf_counter() - started
                yield client, stats, guard
                guard()
        finally:
            stop.set()
            if process.poll() is None:
                process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            if worker.ident is not None:
                worker.join()
            if failures:
                raise failures[0]


def messages(question):
    return [{"role": "user", "content": PROMPT + question}]


def translate(client, question, policy):
    start = perf_counter()
    response = client.post("/v1/chat/completions", json=dict(messages=messages(question), **GENERATION))
    response.raise_for_status()
    latency = perf_counter() - start
    payload = response.json()
    try:
        choice, = payload["choices"]
        candidate, finish = choice["message"]["content"], choice["finish_reason"]
        if finish not in ("stop", "length") or not isinstance(candidate, str):
            raise ValueError("Неизвестный формат ответа")
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Некорректный протокол ответа llama-server") from error
    status, false_reject, _ = validate_candidate(question, candidate, policy)
    if finish == "length":
        status = "truncated"
    elif SPECIAL.search(candidate):
        status = "format_error"

    def fragments(text):
        return Counter(re.sub(r"\s+", "", item).replace("°С", "°C") for item in policy._PROTECTED.findall(text))

    before, after = fragments(question), fragments(candidate)
    timings, usage = payload.get("timings", {}), payload.get("usage", {})
    return dict(status=status, error_code=None if status == "ok" else status, temporary=False,
                translated_en=candidate.strip() if status == "ok" else None, raw_translation=candidate,
                potential_false_rejection=false_reject, remaining_cyrillic=bool(re.search("[А-Яа-яЁё]", candidate)),
                protected_missing=dict(before - after), protected_added=dict(after - before),
                finish_reason=finish, special_tokens=bool(SPECIAL.search(candidate)), api_seconds=latency,
                input_tokens=usage.get("prompt_tokens"), output_tokens=usage.get("completion_tokens"),
                prompt_tokens_per_second=timings.get("prompt_per_second"),
                generation_tokens_per_second=timings.get("predicted_per_second"),
                ttft_seconds=None, estimated_cost_usd=None, reasoning_tokens=None)
