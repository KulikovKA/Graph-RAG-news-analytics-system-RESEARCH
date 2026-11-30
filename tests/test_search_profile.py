from argparse import ArgumentParser
from dataclasses import asdict
import json
from pathlib import Path
import sys

import pytest

from cgraph.search_profile import PROFILE_PATH, SEARCH_PROFILE, load_search_profile

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "reports/retrieval/benchmark_3a5_2"
sys.path[:0] = [str(ROOT / "scripts"), str(BENCHMARK)]

import run_bfs_v2_study as study
import search_shared_concepts_v2 as search


def test_approved_profile_and_experimental_matrix_match_published_evidence():
    archived = json.loads((BENCHMARK / "bfs_v2_study/run-20261129-231236/config.json").read_bytes())
    assert SEARCH_PROFILE.mode == "A"
    assert SEARCH_PROFILE.order == "FIFO" and SEARCH_PROFILE.seed_fair is False
    assert asdict(SEARCH_PROFILE.limits) == archived["configs"]["A200"]["limits"]
    assert asdict(SEARCH_PROFILE.linking) == archived["linking"]
    assert SEARCH_PROFILE.gliner_threshold == archived["gliner_threshold"]
    assert (SEARCH_PROFILE.reranker, SEARCH_PROFILE.rerank_top_k) == (archived["reranker"], archived["rerank_top_k"])
    assert {label: dict(mode=mode, limits=asdict(limits)) for label, (mode, limits) in study.CONFIGS.items()} == archived["configs"]


@pytest.mark.parametrize("invalid", ["seed_fair", "missing_limit", "baseline_status"])
def test_invalid_profile_cannot_fall_back_to_other_defaults(tmp_path, invalid):
    raw = json.loads(PROFILE_PATH.read_bytes())
    if invalid == "seed_fair":
        raw["bfs"]["seed_fair"] = True
    elif invalid == "missing_limit":
        del raw["bfs"]["limits"]["max_candidates"]
    else:
        raw["baseline"]["status"] = "approved"
    path = tmp_path / "search.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError):
        load_search_profile(path)


def test_cli_linking_uses_baseline_unless_overridden():
    parser = ArgumentParser()
    search.add_linking_arguments(parser)
    assert vars(parser.parse_args([])) == asdict(SEARCH_PROFILE.linking)
    args = parser.parse_args(["--alpha", "0.6", "--threshold-score", "0.8"])
    assert vars(args) == asdict(SEARCH_PROFILE.linking) | {"alpha": 0.6, "threshold_score": 0.8}


def test_search_applies_profile_to_retrieval_and_ranking(monkeypatch):
    reached = {}

    class Retriever:
        def retrieve(self, seeds, limits, **options):
            reached["bfs"] = (seeds, limits, options)
            return {}

    class Extractor:
        def extract(self, retrieval):
            return []

    def rank(*args, policy, top_k, timings):
        reached["reranker"] = (policy, top_k)
        return {}

    monkeypatch.setattr(search, "rerank_paths", rank)
    prepared = {"analysis": {"text": "Question?"}, "seeds": [], "seconds": {"document_ranking": 0.0}}
    search.search_prepared(prepared, Retriever(), Extractor())
    assert reached["bfs"] == ([], SEARCH_PROFILE.limits,
                              {"seed_fair": SEARCH_PROFILE.seed_fair, "mode": SEARCH_PROFILE.mode, "measure": False})
    assert reached["reranker"] == (SEARCH_PROFILE.reranker, SEARCH_PROFILE.rerank_top_k)
