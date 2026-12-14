"""Диагностика различий фактических текстов, без изменений KG и evaluator."""

import re
import unicodedata

import numpy as np

from calibration.ofat_plan import digest
from comp_ret_004_grid import profile_graph
from comp_ret_004_retrieval import ResearchLimits


def set_overlap(a, b):
    a, b = set(a), set(b)
    shared = len(a & b)
    return {"shared": shared, "reference_n": len(a), "candidate_n": len(b),
            "retained": shared/len(a) if a else None,
            "jaccard": shared/len(a | b) if a or b else None}


def ranking_overlap(a, b):
    left = {doc: i for i, doc in enumerate(a, 1)}
    right = {doc: i for i, doc in enumerate(b, 1)}
    shifts = [right[doc] - left[doc] for doc in left if doc in right]
    return dict(set_overlap(a, b), mean_absolute_rank_shift=float(np.mean(np.abs(shifts))) if shifts else None)


def embedding_distances(a, b):
    a, b = np.asarray(a), np.asarray(b)
    norm_a, norm_b = np.linalg.norm(a), np.linalg.norm(b)
    if not norm_a or not norm_b:
        return {"cosine": None, "normalized_euclidean": None}
    a, b = a/norm_a, b/norm_b
    return {"cosine": float(np.clip(np.dot(a,b), -1, 1)), "normalized_euclidean": float(np.linalg.norm(a-b))}


def graph_trace(runtime, qid, text, profile):
    state = runtime.prepare(text,qid)
    seeds, _, _, details = state._seeds(profile["cosine"],profile["initial_entities"])
    limits = ResearchLimits(profile["bfs_depth"], profile["neighbors"], profile["edges"], profile["candidates"],
                            max(32,profile["initial_entities"]))
    key = digest([state.key,seeds,vars(limits),"comp-ret-008-bfs-path-ids-v1"])
    record = runtime.cache.get("groq_study_path_ids", key)
    if record is None:
        # Исторический кеш хранит документы путей, а не идентификаторы самих путей.
        raw = runtime.graph.retriever._retrieve(runtime.graph.transaction, seeds, limits,
                                               seed_fair=False,mode="A",measure=True)
        record = [row["path_id"] for row in raw["paths"]]
        runtime.cache.put("groq_study_path_ids",key,record)
    mentions = set()
    for row in state.analysis["mentions"]:
        surface = row["surface_text"]
        normalized = re.sub(r"\s+"," ",unicodedata.normalize("NFC",surface).casefold()).strip()
        mentions.add(digest([normalized,row.get("label")]))
    return dict(mentions=mentions, linked={item["node_key"] for item in details["linking_candidates"]},
                seeds={item["node_key"] for item in details["applied_seeds"]}, paths=record)


def evidence_keys(engine, profile):
    ranking, _, _ = engine.get_ranking(profile)
    prefix = ranking["ranking"][:profile["top_k"]]
    key = digest([engine.query_key,prefix,profile["budget"]])
    cached = engine.runtime.cache.get("ofat_pack",key)
    if cached is None:
        from calibration.ofat_evaluate import resolve_windows, window_references

        evaluator = engine.get_evaluator()
        materialized = resolve_windows(engine.runtime.documents,prefix)
        packed, elapsed = evaluator.packing(materialized,evaluator.rank_keys(materialized),profile["top_k"],profile["budget"])
        cached = dict(windows=window_references(packed["windows"]),tokens=packed["tokens"],seconds=elapsed)
        engine.runtime.cache.put("ofat_pack",key,cached)
    return {digest([row[field] for field in ("document_id","text_sha256","start","end")]) for row in cached["windows"]}


def diagnose(runtime, gold, query, engine, reference, profiles, traces=None):
    qid = gold["question_id"]
    text = gold["question"]
    vectors = runtime.baseline.encoder.encode([text,query])
    dense = next(item.profile for item in profiles if item.method == "dense")
    a, b = (source.get_ranking(dense)[0]["ranking"][:20] for source in (reference,engine))
    result = dict(embedding_distances(*vectors), **{f"top20_{k}":v for k,v in ranking_overlap(
        [x["document_id"] for x in a], [x["document_id"] for x in b]).items()})
    entities, paths = [], []
    traces = {} if traces is None else traces
    for trial in profiles:
        profile = trial.profile
        entries = set_overlap(evidence_keys(reference,profile),evidence_keys(engine,profile))
        paths.append(dict(method=trial.method, stage="packed_evidence", **entries))
        if profile_graph(profile) is None:
            continue
        values = []
        for value in (text,query):
            key = value,profile_graph(profile)
            if key not in traces:
                traces[key] = graph_trace(runtime,qid,value,profile)
            values.append(traces[key])
        left,right = values
        for kind in ("mentions","linked","seeds"):
            entities.append(dict(method=trial.method, stage=kind, **set_overlap(left[kind],right[kind])))
        paths.append(dict(method=trial.method, stage="bfs_candidate_paths", **set_overlap(left["paths"],right["paths"])))
    return result,entities,paths
