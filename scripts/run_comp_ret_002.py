"""Локальный запуск COMP-RET-002 для замороженного Corpus200 Hop Extension v1."""

import argparse
import asyncio
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from hashlib import sha256
from importlib.metadata import version
import ipaddress
import json
import logging
import os
from pathlib import Path
import random
import subprocess
import sys
from threading import Event, Lock
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
CALIBRATION = "84b3c155c4be5738d8d01cc7860a0f0504c8cb85"
FROZEN = "reports/retrieval/comparison_infra/corpus200-calibration-v1/frozen-profiles.json"
QUESTIONS_SHA = "a53716856b7560818501a0b913ea204e6aed6068651c8bd7f7335246cbe3f6d0"
METHODS = ("bm25", "dense", "hybrid", "graph", "hybrid_graph")
COUNTS = {"single_hop_specific": 60, "multi_hop_specific": 120, "multi_hop_abstract": 120}
SEED = 20261203
# SHA раннера из опубликованного коммита 4a37a62.
PREVIOUS_RUNNER_SHA256 = "e2bdefcea9e2292ce9fbe3538aeb0f9a7caac02ff3b15cdf23e8c62a7a73d8de"


def resume_manifest(saved, current):
    previous = dict(current, code={**current["code"], "run_comp_ret_002.py": PREVIOUS_RUNNER_SHA256})
    if saved != current and saved != previous:
        raise ValueError("Checkpoint относится к другим данным, настройкам, коду или режиму")
    return saved


@contextmanager
def quiet_empty_context_warning():
    logger = logging.getLogger("ragas.metrics._context_precision")

    def keep(record):
        return record.getMessage() != "No retrieved context IDs provided, cannot calculate precision."

    logger.addFilter(keep)
    try:
        yield
    finally:
        logger.removeFilter(keep)


def block_external_network():
    blocked = []

    def audit(event, args):
        if event in {"socket.connect", "socket.sendto", "socket.sendmsg"}:
            address = args[-1]
            host = address[0] if isinstance(address, tuple) and address else None
        elif event in {"socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyaddr",
                       "socket.getnameinfo"}:
            host = args[0][0] if isinstance(args[0], tuple) else args[0]
        else:
            return
        try:
            # Windows asyncio использует loopback для внутреннего socketpair.
            if ipaddress.ip_address(host).is_loopback:
                return
        except ValueError:
            pass
        blocked.append(event)
        raise OSError("COMP-RET-002 blocks external network access")

    sys.addaudithook(audit)
    return blocked


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, choices=(1, 2, 4, 8), default=4)
    cli.add_argument("--smoke", action="store_true", help="9 вопросов, по 3 из каждой категории")
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--output", type=Path)
    cli.add_argument("--max-rss-gib", type=float, default=12)
    cli.add_argument("--stop-after", type=int, help="Остановиться после N новых checkpoint (код 75)")
    cli.add_argument("--comparison-root", type=Path, default=ROOT.parent / "Graph-RAG-RESEARCH-comparison")
    cli.add_argument("--main-root", type=Path, default=ROOT.parent / "Graph-RAG-MAIN-comparison")
    cli.add_argument("--calibration-dir", type=Path)
    cli.add_argument("--questions", type=Path, default=ROOT.parent /
        "Graph-RAG-RESEARCH-corpus200-extension/reports/ragas/corpus200-hop-extension-v1/questions.jsonl")
    cli.add_argument("--corpus", type=Path, default=ROOT / "data/corpus200/documents.jsonl")
    cli.add_argument("--gliner", type=Path, default=ROOT / "artifacts/ner_v2/models/gliner25")
    cli.add_argument("--mlflow-deps", type=Path, default=ROOT / "artifacts/comp-ret-002-deps")
    return cli


def evidence_dataset(path, documents):
    from cgraph.comparison.contracts import questions

    dataset = questions(path, documents)
    steps = Counter()
    for row in dataset:
        spans = row["evidence_provenance"]
        if len(spans) != len(row["document_ids"]) or {s["document_id"] for s in spans} != set(row["document_ids"]):
            raise ValueError(f"{row['question_id']}: источники цепочки не совпадают с разметкой")
        for span in spans:
            doc = documents[span["document_id"]]
            start, end = span["start"], span["end"]
            if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(doc["text"]):
                raise ValueError(f"{row['question_id']}: неверные Unicode offsets")
            quote = doc["text"][start:end]
            if sha256(quote.encode("utf-8")).hexdigest() != span["quote_sha256"]:
                raise ValueError(f"{row['question_id']}: изменился текст цитаты")
            span.update(quote=quote, text_sha256=doc["text_sha256"])
        if row["qrels"] != dict.fromkeys(row["document_ids"], 1):
            raise ValueError(f"{row['question_id']}: ожидается бинарная разметка нужных документов")
        steps[len(spans)] += 1
    if Counter(row["question_type"] for row in dataset) != COUNTS or steps != {1: 60, 2: 237, 3: 3}:
        raise ValueError("Неверные квоты Corpus200 Hop Extension v1")
    return sorted(dataset, key=lambda row: row["question_id"])


def sample_questions(dataset, smoke):
    if not smoke:
        return dataset
    rng = random.Random(SEED)
    selected = []
    for category in COUNTS:
        group = [row for row in dataset if row["question_type"] == category]
        three_hop = [row for row in group if len(row["evidence_provenance"]) == 3]
        if three_hop:
            selected.append(rng.choice(three_hop))
        selected.extend(rng.sample([row for row in group if len(row["evidence_provenance"]) < 3],
                                   2 if three_hop else 3))
    return sorted(selected, key=lambda row: row["question_id"])


def preflight(args):
    from cgraph.comparison.adapters import Baseline, Encoder, TextTokenizer, main_primitives
    from cgraph.comparison.contracts import load_corpus, validate_documents
    from cgraph.comparison.storage import checked, digest, file_sha, implementation, read, revision
    from cgraph.query_analysis import E3_HASHES

    calibration = args.calibration_dir
    for path in [args.questions, args.corpus, *(calibration / name for name in
            ("corpus.json", "graph.json", "baseline-index.json", "embedding.json"))]:
        if not path.is_file():
            raise FileNotFoundError(f"Отсутствует обязательный локальный вход: {path}")

    publication = json.loads(subprocess.check_output(
        ["git", "-C", str(args.comparison_root), "show", f"{CALIBRATION}:{FROZEN}"]))
    frozen = publication["payload"]
    pin = frozen["identity"]
    if digest(frozen) != publication["sha256"] or frozen["schema"] != "comp-frozen-1":
        raise ValueError("Неверная опубликованная фиксация COMP-RET-001")
    if revision(args.comparison_root) not in (pin["commit"], CALIBRATION) or (
            implementation(args.comparison_root) != pin["code"]):
        raise ValueError("Нужен checkout с закреплённой реализацией COMP-RET-001")
    primitives, main_id = main_primitives(args.main_root)
    if {key: value for key, value in main_id.items() if key != "root"} != pin["main"]:
        raise ValueError("MAIN retrieval primitives отличаются от COMP-RET-001")
    packages = {name: version(name) for name in (
        *pin["packages"], "gliner2", "ragas", "rapidfuzz", "matplotlib", "mlflow-skinny", "neo4j")}
    if (packages["ragas"] != "0.4.4" or packages["mlflow-skinny"] != "3.5.1"
            or any(packages[name] != v for name, v in pin["packages"].items())):
        raise ValueError(f"Версии окружения отличаются от закреплённых: {packages}")
    import mlflow
    import neo4j

    if neo4j.__version__ != "6.1.0":
        raise ValueError("Для импорта графовых типов требуется neo4j 6.1.0")

    corpus = load_corpus(calibration / "corpus.json")
    graph = checked(calibration / "graph.json")
    index = checked(calibration / "baseline-index.json")
    recipe = read(calibration / "embedding.json")
    for key, value in {"corpus": corpus, "graph": graph, "index": index}.items():
        if digest(value) != pin[f"{key}_sha256"]:
            raise ValueError(f"{key} отличается от снимка COMP-RET-001")
    if file_sha(args.corpus) != corpus["source_checksum"] or file_sha(args.questions) != QUESTIONS_SHA:
        raise ValueError("Корпус или вопросы отличаются от опубликованного снимка")
    if recipe != index["recipe"] or corpus["corpus"] != "Corpus200" or corpus.get("fixture"):
        raise ValueError("Требуются реальный Corpus200 и recipe существующего индекса")
    if {name: file_sha(args.gliner / name) for name in E3_HASHES} != E3_HASHES:
        raise ValueError("GLiNER отличается от закреплённой модели E3")
    if frozen["selected"].keys() != set(METHODS) or pin["reranker"] != {"kind": "bm25"}:
        raise ValueError("Нет пяти ожидаемых замороженных профилей")

    class RunCache:
        def __init__(self):
            self.old = calibration / "cache"
            self.new = args.output / "cache"

        def get(self, stage, inputs, compute):
            from cgraph.comparison.storage import save

            name = digest([{"embedding_recipe": recipe}, stage, inputs]) + ".json"
            for root in (self.old, self.new):
                path = root / stage / name
                if path.is_file():
                    return checked(path), True
            result = compute()
            save(self.new / stage / name, result)
            return result, False

    tokenizer = TextTokenizer(recipe["tokenizer"], recipe["tokenizer_sha256"])
    encoder = Encoder(recipe, RunCache(), allow_models=True)
    # Векторы чанков в готовом индексе уже нормализованы.
    baseline = Baseline(index, corpus, tokenizer, encoder, primitives)
    documents = validate_documents(corpus["documents"])
    dataset = sample_questions(evidence_dataset(args.questions, documents), args.smoke)
    manifest = dict(schema="comp-ret-002-v1", stage="COMP-RET-002", mode="smoke" if args.smoke else "evaluation",
                    questions_sha256=QUESTIONS_SHA, corpus_sha256=pin["corpus_sha256"],
                    corpus_source_sha256=corpus["source_checksum"], graph_sha256=pin["graph_sha256"],
                    index_sha256=pin["index_sha256"], questions=[row["question_id"] for row in dataset],
                    seed=SEED, bootstrap_samples=2000, jobs=len(dataset) * len(METHODS),
                    frozen_sha256=publication["sha256"], calibration_commit=CALIBRATION,
                    selected=frozen["selected"], main=pin["main"], gliner=E3_HASHES, gliner_threshold=0.15,
                    packages=packages, code={name: file_sha(ROOT / "scripts" / name) for name in
                        ("run_comp_ret_002.py", "comp_ret_002_metrics.py", "comp_ret_002_report.py")},
                    torch_threads=4, blas_threads=1)
    return manifest, dataset, documents, corpus, graph, tokenizer, baseline, primitives, mlflow


@contextmanager
def watch_memory(limit, output):
    import psutil
    from threading import Thread
    from cgraph.comparison.storage import checked, save

    process = psutil.Process()
    stop = Event()
    sample_lock = Lock()
    peaks = {"run": 0}
    phase = ["preflight"]
    path = output / "memory.json"

    def sample():
        with sample_lock:
            info = process.memory_info()
            peak = getattr(info, "peak_wset", info.rss)
            peaks["run"] = max(peaks["run"], peak)
            key = phase[0]
            peaks[key] = max(peaks.get(key, 0), info.rss)
            return peaks["run"]

    def monitor():
        while not stop.wait(0.05):
            sample()

    def check():
        peak = sample()
        available = psutil.virtual_memory().available
        if peak > limit or available < 1024**3:
            raise MemoryError(f"Предел памяти: пиковый RSS {peak / 1024**3:.2f} ГиБ "
                              f"при лимите {limit / 1024**3:.2f}, доступно сейчас "
                              f"{available / 1024**3:.2f} ГиБ при пороге 1 ГиБ")

    worker = Thread(target=monitor, daemon=True)
    sample()
    worker.start()
    def snapshot():
        sample()
        old = checked(path) if path.is_file() else {}
        with sample_lock:
            combined = {key: max(peaks.get(key, 0), old.get(key, 0)) for key in peaks.keys() | old.keys()}
        save(path, combined)
        return combined

    try:
        yield phase, check, snapshot
    finally:
        stop.set()
        worker.join()
        if (output / "manifest.json").is_file():
            snapshot()


def run(args, blocked):
    import torch
    from filelock import FileLock
    from tqdm import tqdm
    from transformers.utils.logging import disable_progress_bar
    from cgraph.comparison.adapters import CHANNELS, GraphReplay, pack, retrieve
    from cgraph.comparison.contracts import Query
    from cgraph.comparison.storage import checked, digest, save
    from cgraph.query_analysis import E3Extractor, QueryAnalyzer
    from comp_ret_002_metrics import BUDGETS, KS, evaluate_views
    from comp_ret_002_report import export

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    disable_progress_bar()
    output = args.output
    path = output / "manifest.json"
    if args.resume and not path.is_file():
        raise ValueError("--resume требует существующий manifest.json")
    if not args.resume and output.exists() and any(entry.name != ".lock" for entry in output.iterdir()):
        raise ValueError("Для существующего output нужен --resume или новый каталог")
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / ".lock"), timeout=0), watch_memory(int(args.max_rss_gib * 1024**3), output) as memory:
        phase, check_memory, snapshot_memory = memory
        check_memory()
        (manifest, dataset, documents, corpus, graph_seal, tokenizer,
         baseline, primitives, mlflow) = preflight(args)
        runner_sha256 = manifest["code"]["run_comp_ret_002.py"]
        if args.resume:
            manifest = resume_manifest(checked(path), manifest)
        else:
            if path.exists():
                raise ValueError("Запуск уже существует")
            save(path, manifest)
        manifest_sha = digest(manifest)
        graph = None
        analyzer = QueryAnalyzer(E3Extractor(args.gliner), threshold=0.15)
        analyses = {}

        def measure(method, gold):
            profile = manifest["selected"][method]
            query = Query(gold["question"])
            start = perf_counter()
            analysis = None
            if "graph" in CHANNELS[method]:
                with baseline.encoder._lock:
                    if query.text not in analyses:
                        analyses[query.text] = analyzer.analyze(query.text)
                    analysis = analyses[query.text]
            candidates, diagnostics = retrieve(method, query, profile, baseline, primitives, graph, analysis)
            by_document = {}
            for candidate in candidates:
                by_document.setdefault(candidate["document_id"], candidate)
            ranked = list(by_document.values())[:max(KS)]
            packed = {}
            for budget in BUDGETS:
                started = perf_counter()
                context = pack(ranked, tokenizer, budget, profile["top_k"])
                if context["tokens"] > budget:
                    raise ValueError("Упаковка превысила токен-бюджет")
                packed[str(budget)] = context
                context["packing_seconds"] = perf_counter() - started
            elapsed = perf_counter() - start

            for window in ranked:
                doc = documents[window["document_id"]]
                left, right = window["start"], window["end"]
                if (window["text_sha256"] != doc["text_sha256"] or not 0 <= left < right <= len(doc["text"])
                        or doc["text"][left:right] != window["text"]):
                    raise ValueError("Невалидные offsets найденного окна")
            scores = asyncio.run(evaluate_views(ranked, packed, gold))
            return dict(method=method, question_id=gold["question_id"], manifest_sha256=manifest_sha,
                        diagnostics=diagnostics, ranking=ranked, contexts=packed, views=scores,
                        latency_seconds=elapsed, workers=args.workers, execution_runner_sha256=runner_sha256)

        completed, new = {}, 0
        pending_by_method = {method: [] for method in METHODS}
        for method in METHODS:
            for row in dataset:
                key = (method, row["question_id"])
                checkpoint = output / "checkpoints" / (digest(key) + ".json")
                if checkpoint.is_file():
                    result = checked(checkpoint)
                    if (result["method"], result["question_id"], result["manifest_sha256"]) != (*key, manifest_sha):
                        raise ValueError(f"Чужой checkpoint: {checkpoint}")
                    completed[key] = checkpoint
                else:
                    pending_by_method[method].append((key, checkpoint, row))
        with tqdm(total=manifest["jobs"], initial=len(completed), desc="COMP-RET-002", unit="вопрос") as bar, \
                ThreadPoolExecutor(max_workers=args.workers) as pool:
            for method, pending in pending_by_method.items():
                phase[0] = method
                bar.set_postfix_str(method)
                if pending and "graph" in CHANNELS[method] and graph is None:
                    phase[0] = "graph_setup"
                    check_memory()
                    graph = GraphReplay(graph_seal, corpus)
                    check_memory()
                    graph.configure_linker(baseline.encoder, tokenizer)
                    phase[0] = method
                if args.stop_after:
                    pending = pending[:args.stop_after - new]
                for offset in range(0, len(pending), args.workers):
                    check_memory()
                    jobs = {pool.submit(measure, method, row): (key, checkpoint)
                            for key, checkpoint, row in pending[offset:offset + args.workers]}
                    for future in as_completed(jobs):
                        key, checkpoint = jobs[future]
                        result = future.result()
                        if blocked:
                            raise RuntimeError(f"Заблокированы сетевые вызовы: {blocked}")
                        save(checkpoint, result)
                        completed[key] = checkpoint
                        new += 1
                        bar.update()
                    check_memory()
                if args.stop_after and new == args.stop_after:
                    return 75

        phase[0] = "reporting"
        del graph, baseline, analyzer
        import gc
        gc.collect()
        if len(completed) != manifest["jobs"]:
            raise RuntimeError("Неполный прогон")
        export(output, manifest, completed, dataset, mlflow, check_memory, snapshot_memory)
        if blocked:
            raise RuntimeError(f"Заблокированы сетевые вызовы: {blocked}")
        save(output / "complete.json", dict(manifest_sha256=manifest_sha, rows=len(completed),
                                            external_network_attempts=len(blocked)))
    return 0


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    if not 0 < args.max_rss_gib < float("inf") or (args.stop_after is not None and args.stop_after < 1):
        cli.error("--max-rss-gib и --stop-after должны быть положительными")
    args.output = (args.output or ROOT / "artifacts/comparison" /
                   ("COMP-RET-002-smoke" if args.smoke else "COMP-RET-002")).resolve()
    args.calibration_dir = (args.calibration_dir or args.comparison_root /
        "artifacts/comparison/COMP-RET-001-Corpus200-live-audit").resolve()
    comparison_src = args.comparison_root.resolve() / "src"
    if not (comparison_src / "cgraph/comparison/adapters.py").is_file():
        cli.error(f"Отсутствует локальная инфраструктура COMP-RET-001: {comparison_src}")
    sys.path.insert(0, str(comparison_src))
    sys.path.append(str(args.mlflow_deps.resolve()))
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", RAGAS_DO_NOT_TRACK="true",
                      HF_HUB_DISABLE_TELEMETRY="1", MLFLOW_DISABLE_TELEMETRY="true",
                      OMP_NUM_THREADS="4", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                      TOKENIZERS_PARALLELISM="false", MPLCONFIGDIR=str(args.output / "mpl"))
    blocked = block_external_network()
    print("ПРЕДУПРЕЖДЕНИЕ: ЛОКАЛЬНЫЙ ПРОГОН ЗАГРУЖАЕТ ГРАФ CORPUS200 И МОДЕЛИ В ПАМЯТЬ.",
          file=sys.stderr, flush=True)
    try:
        with quiet_empty_context_warning():
            return run(args, blocked)
    except KeyboardInterrupt:
        print("Прервано. Для продолжения укажите --resume с тем же --output.", file=sys.stderr)
        return 130
    except (OSError, ValueError, MemoryError, ImportError) as error:
        print(f"COMP-RET-002: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
