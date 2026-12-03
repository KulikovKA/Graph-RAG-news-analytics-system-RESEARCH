"""Последовательная калибровка GraphRAG на замороженных вопросах Corpus200."""
import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from importlib.metadata import version
import os
from pathlib import Path
import random
import re
import subprocess
import sys
from threading import Event, Thread
from time import perf_counter

from corpus200_calibration_data import CATEGORIES, SEED, digest, load_snapshot, seal, unseal
from corpus200_calibration_report import aggregate, log_mlflow, metrics, report, score


ROOT = Path(__file__).resolve().parents[1]
HISTORY = ROOT / "reports/retrieval/benchmark_3a5_2"


@dataclass(frozen=True)
class Config:
    threshold_name: float
    threshold_score: float | None
    alpha: float
    link_k: int
    max_seeds: int
    max_hops: int
    max_candidates: int
    max_neighbors: int
    max_relationships: int
    k: int
    reranker: str

    @property
    def id(self):
        return digest(asdict(self))[:16]


def variations(base, choices):
    return list(dict.fromkeys([base, *(replace(base, **{key: v}) for key, vals in choices.items() for v in vals)]))


def linking_stage(base):
    return variations(base, dict(threshold_name=(.75, .80, .85, .90, .95),
                                 threshold_score=(None, .70, .75, .80, .85, .90), alpha=(.25, .75), link_k=(5, 15)))


BFS = dict(max_seeds=(8, 16, 32), max_hops=(2, 3, 5), max_candidates=(100, 200, 400),
           max_neighbors=(25, 50, 100), max_relationships=(500, 1000, 2000))
RANK = dict(k=(1, 3, 5), reranker=("A", "C", "C2"))


def combine(base, traversal, ranking):
    return replace(base, **{key: getattr(traversal, key) for key in BFS},
                   **{key: getattr(ranking, key) for key in RANK})


def sweep(mode, baseline, evaluate, finalists=()):
    if mode != "preliminary":
        return evaluate(list(dict.fromkeys([baseline, *finalists])), mode)
    leaders = evaluate(linking_stage(baseline), "EL")[:2]
    for seed in leaders:
        traversal = evaluate(variations(seed, BFS), f"BFS {seed.id}")[:3]
        ranking = evaluate(variations(seed, RANK), f"Ranking {seed.id}")[:3]
        combined = list(dict.fromkeys(combine(seed, t, r) for t in traversal for r in ranking))
        evaluate(combined, f"Interactions {seed.id}")


def question_ids(rows):
    ids = [row["question_id"] for row in rows]
    if len(set(ids)) != len(ids) or any(not re.fullmatch(r"[A-Za-z0-9_-]+", qid) for qid in ids):
        raise ValueError("Invalid question IDs")
    return ids


def evaluate_phase(directory, configurations, rows, measure, label):
    from tqdm import tqdm

    saved = {config: [] for config in configurations}
    initial = sum((directory / config.id / f"{qid}.json").is_file()
                  for config in configurations for qid in question_ids(rows))
    with tqdm(total=len(rows) * len(configurations), initial=initial, desc=label, unit="eval") as progress:
        for index, row in enumerate(rows):
            qid = row["question_id"]
            offset = index % len(configurations)
            for config in configurations[offset:] + configurations[:offset]:
                path = directory / config.id / f"{qid}.json"
                if path.exists():
                    result = unseal(path)
                    if (result["config_id"], result["question_id"], result["category"]) != (
                            config.id, qid, row["question_type"]):
                        raise ValueError(f"Checkpoint identity mismatch: {path}")
                else:
                    output = measure(row["question"], config)
                    result = dict(output, **metrics(output["documents"], row["document_ids"], config.k),
                                  config_id=config.id, question_id=qid, category=row["question_type"])
                    seal(path, result)
                    progress.update()
                saved[config].append(result)
    return sorted(configurations, key=lambda config: (-score(aggregate(saved[config])), config.id))


class RssBudget:
    def __init__(self, mib):
        import psutil

        self.process = psutil.Process()
        self.limit = mib * 1024**2
        self.peak = 0
        self.stop = Event()

    def sample(self):
        rss = self.process.memory_info().rss
        if rss > self.limit:
            print(f"RSS LIMIT EXCEEDED ({rss / 1024**2:.0f} MiB). CHECKPOINTS ARE AVAILABLE FOR RESUME.",
                  file=sys.stderr, flush=True)
            os._exit(75)
        self.peak = max(self.peak, rss)

    def monitor(self):
        while not self.stop.wait(.02):
            self.sample()

    def __enter__(self):
        self.sample()
        self.thread = Thread(target=self.monitor, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()


def verify_sources(rows, documents):
    for row in rows:
        contexts = row["contexts"]
        ids = row["document_ids"]
        expected = 1 if row["question_type"] == CATEGORIES[0] else 2
        if len(set(ids)) != expected or ids != [ctx["document_id"] for ctx in contexts]:
            raise ValueError(f"Invalid source IDs: {row['question_id']}")
        evidence = row["evidence"]
        if set(ids) != {item["document_id"] for item in evidence}:
            raise ValueError(f"Missing gold evidence: {row['question_id']}")
        for ctx in contexts:
            doc = documents[ctx["document_id"]]
            start, end = ctx["start"], ctx["end"]
            if (not 0 <= start < end <= len(doc["text"]) or ctx["text_sha256"] != doc["text_sha256"]
                    or doc["text"][start:end] != ctx["text"]):
                raise ValueError(f"Graph source snapshot mismatch: {row['question_id']}")
        for item in evidence:
            source = next(ctx for ctx in contexts if ctx["document_id"] == item["document_id"])
            doc = documents[item["document_id"]]["text"]
            if (not source["start"] <= item["start"] < item["end"] <= source["end"]
                    or doc[item["start"]:item["end"]] != item["quote"]):
                raise ValueError(f"Gold offsets mismatch: {row['question_id']}")


def baseline_config(profile):
    policy, limits = profile.linking, profile.limits
    return Config(policy.threshold_name, policy.threshold_score, policy.alpha, policy.top_k,
                  limits.max_seeds, limits.max_hops, limits.max_candidates, limits.max_neighbors,
                  limits.max_relationships, profile.rerank_top_k, profile.reranker)


class CachedQueryEncoder:
    def __init__(self, encoder, directory):
        self.encoder = encoder
        self.directory = directory
        self.key = None
        self.value = None

    def encode(self, texts):
        key = digest(texts)
        if self.key == key:
            return self.value
        path = self.directory / f"{key}.json"
        if not path.exists():
            seal(path, self.encoder.encode(texts).tolist())
        self.value = unseal(path)
        self.key = key
        return self.value


def factual_documents(ranking, k):
    return list(dict.fromkeys(window["document_id"] for path in ranking["paths"]
                              for edge in path["evidence"]["edges"] for source in edge["source_relations"]
                              for window in source["windows"] if window["status"] == "valid"))[:k]


@contextmanager
def backend(args, snapshot, rows, memory):
    import json
    import numpy as np
    import torch
    from neo4j import GraphDatabase, READ_ACCESS
    from threadpoolctl import threadpool_limits
    from search_shared_concepts_v2 import (GraphRetriever, EvidenceExtractor, SharedConceptsGeneration,
                                           load_generation, build_linker, read_credentials, rerank_paths)
    from cgraph.entity_linking_v2 import LinkingPolicy
    from cgraph.query_analysis import E3Extractor, MODEL_ID, QueryAnalyzer
    from cgraph.retrieval_types import SHARED_CONCEPTS_V2_NAMESPACE
    from cgraph.search_profile import SEARCH_PROFILE as profile

    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    inputs, graph = load_generation(args.graph_root, include_publication=True)
    if graph["document_count"] != 200 or graph["namespace"] != SHARED_CONCEPTS_V2_NAMESPACE:
        raise ValueError("Expected the published production Corpus200 generation")
    corpus = json.loads((ROOT / "config/corpus200_manifest.json").read_bytes())
    documents = inputs.source["documents"]
    if (corpus["documents_sha256"] != snapshot["corpus_sha256"]
            or {row["document_id"]: row["text_sha256"] for row in corpus["order"]}
            != {key: doc["text_sha256"] for key, doc in documents.items()}):
        raise ValueError("Published graph documents differ from the frozen Corpus200 manifest")
    verify_sources(rows, documents)
    linker = build_linker(inputs, args.e5_model)
    del inputs
    analyzer = QueryAnalyzer(E3Extractor(args.ner_model), threshold=profile.gliner_threshold)
    analyzer.extractor.load()
    linker.encoder.load()
    linker.encoder = CachedQueryEncoder(linker.encoder, args.output / "cache" / "embeddings")
    target = graph["target"]
    credentials = read_credentials(args.neo4j_env)
    scope = dict(database=target["database"], namespace=graph["namespace"])
    with threadpool_limits(limits=4), GraphDatabase.driver(target["uri"], auth=credentials,
            connection_timeout=10, max_transaction_retry_time=0, max_connection_pool_size=1) as driver:
        generation = SharedConceptsGeneration(graph["generation"], graph["catalog_sha256"])
        retriever = GraphRetriever(driver, generation=generation, **scope)
        extractor = EvidenceExtractor(driver, **scope)
        with driver.session(database=target["database"], default_access_mode=READ_ACCESS) as session:
            graph["remote_fingerprint"] = session.execute_read(retriever._fingerprint)

        def measure(question, config):
            path = args.output / "cache" / "ner" / f"{digest(question)}.json"
            if not path.exists():
                seal(path, analyzer.analyze(question))
            analysis = unseal(path)
            policy = LinkingPolicy(config.threshold_name, config.alpha, config.link_k, config.threshold_score)
            limits = replace(profile.limits, **{key: getattr(config, key) for key in BFS})
            # Заполняем кэш до замера, чтобы первый проход EL был сопоставим с последующими.
            names = [mention["surface_text"] for mention in analysis["mentions"]]
            if names:
                linker.encoder.encode(list(dict.fromkeys(names + linker.context_inputs(analysis))))
            memory.peak = 0
            memory.sample()
            started = perf_counter()
            seeds = linker.link_seeds(analysis, policy)[:config.max_seeds]
            result = retriever.retrieve(seeds, limits, mode=profile.mode, seed_fair=profile.seed_fair, measure=True)
            if result["graph_fingerprint"] != graph["remote_fingerprint"]:
                raise ValueError("Corpus200 graph fingerprint changed during the benchmark")
            ranking = rerank_paths(question, result, extractor.extract(result), seeds, top_k=config.k,
                                   policy=config.reranker)
            documents = factual_documents(ranking, config.k)
            elapsed = perf_counter() - started
            memory.sample()
            return dict(documents=documents, latency_seconds=elapsed, peak_rss=memory.peak,
                        nodes=result["diagnostics"]["nodes_examined"], edges=result["diagnostics"]["relationships_examined"],
                        candidates=len(result["paths"]), limits_hit=result["diagnostics"]["limits_hit"])

        yield baseline_config(profile), graph, measure, profile.sha256, MODEL_ID


def execute(args):
    sys.path.insert(0, str(HISTORY))
    from run_integrated_benchmark import run_lock

    mode = args.mode
    snapshot = load_snapshot(args.snapshot, "final" if mode == "final" else "preliminary")
    rows = list(snapshot["rows"])
    random.Random(SEED).shuffle(rows)
    if mode == "smoke":
        rows = [next(row for row in rows if row["question_type"] == category) for category in CATEGORIES]
    finalists, previous_sha = [], None
    if mode == "final":
        if args.preliminary_run is None:
            raise ValueError("--preliminary-run is required for final calibration")
        previous = unseal(args.preliminary_run / "manifest.json")
        complete = unseal(args.preliminary_run / "complete.json")
        if (previous["mode"] != "preliminary" or digest(previous) != complete["manifest_sha256"]
                or previous["snapshot_sha256"] != snapshot["preliminary_sha256"]
                or set(previous["families"]) & set(snapshot["excluded_families"])):
            raise ValueError("Final calibration requires the matching completed preliminary run and disjoint families")
        previous_sha = digest(complete)
        finalists = [Config(**complete["configurations"][key]) for key in complete["ranking"][:3]]

    print("ПРЕДУПРЕЖДЕНИЕ: ЛОКАЛЬНЫЕ CPU-МОДЕЛИ И ПОСЛЕДОВАТЕЛЬНЫЕ ЧТЕНИЯ NEO4J.", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "manifest.json"
    with run_lock(args.output):
        if manifest_path.exists() != args.resume:
            raise ValueError("Use --resume with the same run directory, or choose a new directory")
        if not args.resume and list(args.output.iterdir()) != [args.output / ".lock"]:
            raise ValueError("Choose an empty run directory")
        with RssBudget(args.rss_mib) as memory, backend(args, snapshot, rows, memory) as runtime:
            baseline, graph, measure, profile_sha, ner_model = runtime
            if mode == "final" and (previous["graph"] != graph or previous["profile_sha256"] != profile_sha):
                raise ValueError("Final calibration requires the graph and profile used for preliminary calibration")
            manifest = dict(mode=mode, seed=SEED, rss_mib=args.rss_mib, profile_sha256=profile_sha,
                            graph=graph, ner_model=ner_model, baseline=baseline.id, snapshot_sha256=digest(snapshot),
                            families=snapshot["excluded_families"], previous_sha256=previous_sha,
                            questions=question_ids(rows),
                            revision=subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
                            python=sys.version, versions={name: version(name) for name in
                            ("numpy", "torch", "neo4j", "gliner2", "transformers", "mlflow", "matplotlib", "psutil")})
            if args.resume and unseal(manifest_path) != manifest:
                raise ValueError("Snapshot, graph, code, dependencies or run settings changed")
            if not args.resume:
                seal(manifest_path, manifest)
            configurations = {}

            def evaluate(configs, label):
                configs = list(configs)
                configurations.update({config.id: config for config in configs})
                return evaluate_phase(args.output / "checkpoints", configs, rows, measure, label)

            sweep(mode, baseline, evaluate, finalists)
            ranking = evaluate(configurations.values(), "Completed evaluations")
            complete = dict(manifest_sha256=digest(manifest), configurations={key: asdict(val)
                            for key, val in configurations.items()}, ranking=[config.id for config in ranking])
            completion_path = args.output / "complete.json"
            if not completion_path.exists():
                seal(completion_path, complete)
            elif unseal(completion_path) != complete:
                raise ValueError("Completed run conflicts with the checkpoints")
        log_mlflow(args.output, report(args.output))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "preliminary", "final", "report"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--preliminary-run", type=Path)
    parser.add_argument("--graph-root", type=Path, default=Path("artifacts/corpus200_production_shared_concepts_v2"))
    parser.add_argument("--neo4j-env", type=Path)
    parser.add_argument("--e5-model", type=Path, default=Path("../embedding-models/intfloat__e5-small-v2"))
    parser.add_argument("--ner-model", type=Path, default=Path("artifacts/ner_v2/models/gliner25"))
    parser.add_argument("--rss-mib", type=int, default=4096)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.mode == "report":
        sys.path.insert(0, str(HISTORY))
        from run_integrated_benchmark import run_lock

        with run_lock(args.output):
            log_mlflow(args.output, report(args.output))
    else:
        if args.snapshot is None or args.rss_mib < 1:
            parser.error("--snapshot and a positive --rss-mib are required")
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                          OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
        execute(args)


if __name__ == "__main__":
    main()
