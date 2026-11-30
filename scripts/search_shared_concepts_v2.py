"""Поиск доказательств по англоязычному вопросу в опубликованном графе Shared Concepts V2."""
from argparse import ArgumentParser
from dataclasses import asdict
import json
from pathlib import Path
import sys
from time import perf_counter

from neo4j import GraphDatabase

from corpus_graph_v2_neo4j import read_credentials
from link_corpus100 import DEFAULT_MODEL, GRAPH_ROOT, add_linking_arguments, build_linker, load_generation
from cgraph.entity_linking_v2 import NAMESPACE, LinkingPolicy
from cgraph.evidence_extraction import EvidenceExtractor
from cgraph.graph_retrieval import GraphRetriever, SharedConceptsGeneration
from cgraph.path_reranking import rerank_paths
from cgraph.query_analysis import QueryAnalyzer
from cgraph.search_profile import SEARCH_PROFILE

LIMITS = SEARCH_PROFILE.limits
RERANK_TOP_K = SEARCH_PROFILE.rerank_top_k


def describe_path(path):
    return {**path, "edges": [{k: v for k, v in edge.items() if k != "properties"} for edge in path["edges"]]}


def describe_evidence(bundle):
    return [dict(path_edge_key=item["edge"]["key"], source_triple_id=source["source_triple_id"],
                 source_head_id=source["source"]["head_id"], source_tail_id=source["source"]["tail_id"],
                 **{k: window[k] for k in ("document_id", "revision_id", "text_sha256", "source_url", "title",
                                          "window_id", "start", "end", "text")})
            for item in bundle["edges"] for source in item["source_relations"] for window in source["windows"]
            if window["status"] == "valid"]


def analyze_question(question, analyzer):
    started = perf_counter()
    return analyzer.analyze(question), perf_counter() - started


def prepare_search(analysis, analysis_seconds, policy, linker):
    timings = {"document_ranking": 0.0, "e5_encoding": 0.0}
    timings["query_analysis"] = analysis_seconds
    started = perf_counter()
    linking = linker.link(analysis, policy, timings=timings)
    seeds = linking["seeds"][:LIMITS.max_seeds]
    timings["entity_linking"] = perf_counter() - started
    return dict(analysis=analysis, linking=linking, seeds=seeds, seconds=timings)


def search_prepared(prepared, retriever, extractor, *, limits=LIMITS, mode=SEARCH_PROFILE.mode, measure=False, observed=None):
    timings = {} if observed is None else observed
    timings.update(prepared["seconds"])
    seeds = prepared["seeds"]

    def timed(stage, action):
        started = perf_counter()
        try:
            return action()
        finally:
            timings[stage] = perf_counter() - started

    retrieval = timed("graph_retrieval", lambda: retriever.retrieve(
        seeds, limits, seed_fair=SEARCH_PROFILE.seed_fair, mode=mode, measure=measure))
    evidence = timed("evidence_extraction", lambda: extractor.extract(retrieval))
    ranking = timed("path_reranking", lambda: rerank_paths(
        prepared["analysis"]["text"], retrieval, evidence, seeds, policy=SEARCH_PROFILE.reranker,
        top_k=RERANK_TOP_K, timings=timings))
    timings["path_reranking"] -= timings["document_ranking"]
    return {**prepared, "retrieval": retrieval, "evidence": evidence, "ranking": ranking, "seconds": timings}


def search_stages(question, policy, analyzer, linker, retriever, extractor):
    analysis, seconds = analyze_question(question, analyzer)
    return search_prepared(prepare_search(analysis, seconds, policy, linker), retriever, extractor)


def search(question, policy, analyzer, linker, retriever, extractor):
    stages = search_stages(question, policy, analyzer, linker, retriever, extractor)
    analysis, linking, seeds, retrieval, ranking, timings = (
        stages[key] for key in ("analysis", "linking", "seeds", "retrieval", "ranking", "seconds"))

    by_mention = {(row["node_key"], row["mention_id"]): row for row in linking["candidates"]}
    entity_names = {entity.entity_id: entity.name for entity in linker.entities}
    reported_seeds = [dict(by_mention[seed["node_key"], seed["mention_id"]], name=entity_names[seed["entity_id"]])
                      for seed in seeds]
    top_paths = [dict({k: v for k, v in item.items() if k not in ("path", "evidence")},
                      path=describe_path(item["path"]), evidence=describe_evidence(item["evidence"]))
                 for item in ranking["paths"]]
    return dict(query_analysis=analysis, entity_linking=dict(policy=asdict(policy), variant=linking["variant"],
                unresolved_mentions=linking["unresolved_mentions"], seeds=reported_seeds,
                omitted_by_max_seeds=len(linking["seeds"]) - len(seeds)),
                graph_retrieval={**retrieval, "paths": [describe_path(path) for path in retrieval["paths"]]},
                reranking={k: v for k, v in ranking.items() if k != "paths"} | {"policy": SEARCH_PROFILE.reranker},
                top_5=top_paths, seconds=timings)


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--graph-root", type=Path, default=GRAPH_ROOT)
    parser.add_argument("--e5-model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--neo4j-env", type=Path)
    add_linking_arguments(parser)
    args = parser.parse_args(argv)
    try:
        policy = LinkingPolicy(args.threshold_name, args.alpha, args.top_k, args.threshold_score)
    except ValueError as exc:
        parser.error(str(exc))
    if not args.question.strip():
        parser.error("Требуется непустой вопрос")

    print("ПРЕДУПРЕЖДЕНИЕ: ПЕРВАЯ ЗАГРУЗКА АРТЕФАКТОВ И ЛОКАЛЬНЫХ МОДЕЛЕЙ МОЖЕТ ЗАНЯТЬ ВРЕМЯ.",
          file=sys.stderr, flush=True)
    started = perf_counter()
    credentials = read_credentials(args.neo4j_env)
    inputs, snapshot = load_generation(args.graph_root, include_publication=True)
    generation = SharedConceptsGeneration(snapshot["generation"], snapshot["catalog_sha256"])
    linker = build_linker(inputs, args.e5_model)
    del inputs
    target = snapshot["target"]
    setup_seconds = perf_counter() - started
    with GraphDatabase.driver(target["uri"], auth=credentials, connection_timeout=10,
                              max_transaction_retry_time=0) as driver:
        graph = dict(database=target["database"], namespace=snapshot["namespace"])
        result = search(args.question, policy, QueryAnalyzer(threshold=SEARCH_PROFILE.gliner_threshold), linker,
                        GraphRetriever(driver, generation=generation, **graph), EvidenceExtractor(driver, **graph))
    result["graph"] = snapshot
    result["profile"] = dict(limits=asdict(LIMITS), mode=SEARCH_PROFILE.mode, order=SEARCH_PROFILE.order,
                             seed_fair=SEARCH_PROFILE.seed_fair, gliner_threshold=SEARCH_PROFILE.gliner_threshold,
                             rerank_top_k=RERANK_TOP_K, sha256=SEARCH_PROFILE.sha256)
    result["seconds"]["setup"] = setup_seconds
    result["seconds"]["total"] = perf_counter() - started
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
