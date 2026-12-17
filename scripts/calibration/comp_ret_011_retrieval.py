"""Адаптация FROZEN retrieval и снимков для аппаратного исследования."""

from collections import Counter
from contextlib import contextmanager, closing
import json
import sys
from time import perf_counter
from types import FunctionType, MethodType

import numpy as np

from calibration import comp_ret_010_protocol as p
from calibration.comp_ret_006 import check_runtime
from calibration.comp_ret_010_retrieval import QUALITY
from calibration.comp_ret_010c import decision
from calibration.exp_19_hymt3_translation import preflight_retrieval
from calibration.interactions.cache import evaluator_version
from calibration.ofat_evaluate import resolve_windows, window_references
from calibration.ofat_runner import question_metadata
from calibration.ofat_report import sealed
from calibration.retrieval_profiles import load_frozen_profiles
from comp_ret_004_evaluation import QuestionEvaluator, graph_input
from comp_ret_004_grid import profile_graph, profile_ranking
from comp_ret_004_retrieval import open_runtime


PUBLIC_C = p.ROOT / "reports/retrieval/comp-ret-010c-validator-ablation/completed-v1"
PUBLIC_C_SHA = "de9bc13f346b330b7be74cb7487b0ac42b394ae7aec114f4e5780d6c7b19f8ec"


def load_inputs(args):
    pairs, dataset = p.core.dataset(args.questions_file)
    profiles = load_frozen_profiles()
    manifest, meta, _ = p.read_public(pairs, profiles)
    counts = Counter(row["split"] for row in meta.values())
    multi = Counter(row["split"] for row in meta.values() if row["category"] != "single_hop_specific")
    if counts != {"CALIBRATION": 185, "HOLDOUT": 115} or multi != {"CALIBRATION": 149, "HOLDOUT": 91}:
        raise ValueError("Разбиение COMP-RET-011 отличается от протокола")
    return pairs, profiles, manifest, meta, dataset


def archived_c2(args, pairs, manifest, profiles, meta):
    if p.file_hash(PUBLIC_C / "publication.json") != PUBLIC_C_SHA:
        raise ValueError("Повреждён реестр COMP-RET-010C")
    release = json.loads((PUBLIC_C / "publication.json").read_bytes())
    for name in ("manifest.json", "per_question_metrics.csv"):
        if p.file_hash(PUBLIC_C / name) != release["files_sha256"][name]:
            raise ValueError(f"Контрольный файл COMP-RET-010C изменился: {name}")
    registry = json.loads(p.REGISTRY.read_bytes())
    provenance = release["provenance"]
    stored = sealed(PUBLIC_C / "manifest.json")
    if (p.digest(stored) != release["source_manifest_sha256"]
            or stored["profiles"] != [item.record() for item in profiles]
            or provenance["retrieval_version"] != registry["versions"]["retrieval"]
            or provenance["evaluator_version"] != registry["versions"]["evaluator"]
            or provenance["frozen_corpus"] != registry["provenance"]
            or provenance["source_009_signature"] != manifest["source_manifest_sha256"]):
        raise ValueError("Несовместимый архив COMP-RET-010C")
    rows = p.archived_translations(args.archive, pairs, manifest)
    text = {qid: dict(decision("C2", {"attempts": [item]}), raw=item["raw_translation"])
            for (qid, mode), item in rows.items() if mode == p.SMALL}
    checks = {profile.method: profile.key for profile in profiles}
    metrics = {}
    for row in p.read_csv(PUBLIC_C / "per_question_metrics.csv"):
        if row["mode"] != "C2":
            continue
        qid, method = row["question_id"], row["method"]
        key = (qid, method)
        selected = text[qid]
        if (key in metrics or row["profile_key"] != checks[method]
                or row["split"] != meta[qid]["split"] or row["component"] != meta[qid]["component"]
                or row["accepted"] != str(selected["accepted"])
                or (row["retrieval_input_sha256"] or None) !=
                (p.digest(selected["text"]) if selected["accepted"] else None)):
            raise ValueError(f"Метрики C2 расходятся с исходным текстом: {key}")
        quality = {name: float(row[name]) for name in QUALITY}
        if any(not 0 <= val <= 1 or (not selected["accepted"] and val) for val in quality.values()):
            raise ValueError(f"Некорректные архивные метрики: {key}")
        metrics[key] = quality
    if len(metrics) != len(pairs) * len(profiles):
        raise ValueError("Матрица COMP-RET-010C неполна")
    return text, metrics


class QueryCache:
    """Временные промежуточные окна только в рамках текущего запроса."""

    def __init__(self):
        self.items = {}

    def reset(self):
        self.items.clear()

    def get(self, kind, key):
        return self.items.get((kind, key))

    def put(self, kind, key, value):
        self.items[kind, key] = value

    def get_many(self, kind, keys):
        return {key: self.items[kind, key] for key in keys if (kind, key) in self.items}

    def put_many(self, kind, rows):
        for key, row in rows:
            self.put(kind, key, row)


class Matrix:
    def __init__(self, vector, matrix):
        self.vector, self.matrix = vector, matrix

    def __matmul__(self, query):
        return self.vector.scores(self.matrix, query, "dense")[0]


class FrozenRetrieval:
    def __init__(self, runtime):
        self.runtime = runtime
        self.original_cache = runtime.cache
        self.embedding = runtime.baseline.encoder
        self.dense = runtime.baseline.vectors
        self.linker = runtime.graph.linker
        self.similarities = self.linker.similarities
        self.gold = {row["question_id"]: row for row in runtime.dataset}

    def __enter__(self):
        self.runtime.cache = QueryCache()
        return self

    def __exit__(self, *_):
        self.runtime.cache = self.original_cache
        self.configure(self.embedding, None)

    def configure(self, encoder, vector):
        self.runtime.baseline.encoder = self.linker.encoder = encoder
        if isinstance(self.runtime.cache, QueryCache):
            self.runtime.cache.reset()
        self.runtime.baseline.vectors = self.dense if vector is None else Matrix(vector, self.dense)
        self.linker.similarities = self.similarities
        if vector is not None:
            method = self.similarities.__func__
            def similarities(linker, query, *, timings=None):
                names = iter(("entity-name", "entity-context"))

                def score(left, right):
                    return vector.cosine(left, right, next(names))

                implementation = FunctionType(method.__code__, dict(method.__globals__, cosine_matrix=score),
                                              method.__name__)
                return implementation(linker, query, timings=timings)

            self.linker.similarities = MethodType(similarities, self.linker)

    def prepare(self, qid, text):
        self.runtime.cache.reset()
        self.runtime.timings.reset()
        return self.runtime.prepare(text, qid)

    def context(self, state, trial):
        from cgraph.comparison.adapters import pack
        from comp_ret_003_trials import CachedTokenizer

        profile = trial.profile
        top, budget = profile["top_k"], profile["budget"]
        rank = profile_ranking(profile)
        start = perf_counter()
        graph = graph_input(state, profile_graph(profile))
        [(rows, _)] = state.rankings(rank.method, graph, rank.paths, (rank.fusion,),
                                     top_limit=len(self.runtime.documents))
        ranked = perf_counter()
        context = pack(rows[:top], CachedTokenizer(self.runtime.tokenizer), budget, top)
        return context, dict(retrieval_seconds=ranked - start, packing_seconds=perf_counter() - ranked)

    async def score(self, qid, profile, context):
        evaluator = QuestionEvaluator(self.runtime, self.gold[qid])
        windows = context["windows"]
        scores, _ = await evaluator.score(windows, evaluator.rank_keys(windows), profile.profile["top_k"])
        return dict({name: scores[name] for name in QUALITY},
                    context_sha256=p.digest(window_references(windows)))

    def restore_context(self, references):
        return dict(windows=resolve_windows(self.runtime.documents, references))


@contextmanager
def frozen_runtime(args, profiles, meta):
    preflight_retrieval(args)
    sys.path.insert(0, str(args.comparison_root.resolve() / "src"))
    sys.path.append(str(args.mlflow_deps.resolve()))
    args.ofat = True
    args.architectures = tuple(item.method for item in profiles)
    with closing(open_runtime(args)) as runtime:
        version = evaluator_version()
        check_runtime(json.loads(p.REGISTRY.read_bytes()), dict(retrieval_version=runtime.cache_identity,
                                                               metric_version=version, provenance=runtime.provenance))
        expected = {qid: {name: item[name] for name in ("category", "component")} for qid, item in meta.items()}
        if question_metadata(runtime.dataset) != expected:
            raise ValueError("Ground truth отличается от опубликованного снимка")
        with FrozenRetrieval(runtime) as retrieval:
            yield retrieval


def ordered_top(scores, ids, top_k, threshold):
    ordered = sorted(zip(ids, map(float, scores), strict=True), key=lambda pair: (-pair[1], pair[0]))
    return [key for key, value in ordered if value >= threshold][:top_k]


def search_observation(vector, matrix, query, ids, top, floor):
    start = perf_counter()
    scores, stages = vector.scores(matrix, query, "dense")
    selected = perf_counter()
    ranking = ordered_top(scores, ids, top, floor)
    return scores, ranking, dict(stages, selection_seconds=perf_counter() - selected,
                                 latency_seconds=perf_counter() - start)


def overlap(left, right):
    size = max(len(left), len(right))
    return len(set(left) & set(right)) / size if size else 1.0


def score_distance(left, right):
    errors = np.abs(left - right)
    return dict(max_score_error=float(errors.max()), mean_score_error=float(errors.mean()))
