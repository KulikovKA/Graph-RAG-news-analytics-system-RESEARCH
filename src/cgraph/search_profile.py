"""Параметры штатного поиска Shared Concepts V2 в RESEARCH."""
from dataclasses import dataclass, fields
from hashlib import sha256
import json
from pathlib import Path

from cgraph.entity_linking_v2 import LinkingPolicy
from cgraph.graph_retrieval import CandidateMode, TraversalLimits
from cgraph.path_reranking import RerankingPolicy

PROFILE_PATH = Path(__file__).resolve().parents[2] / "config/shared_concepts_v2_search.json"


@dataclass(frozen=True)
class SearchProfile:
    limits: TraversalLimits
    mode: CandidateMode
    order: str
    seed_fair: bool
    linking: LinkingPolicy
    gliner_threshold: float
    reranker: RerankingPolicy
    rerank_top_k: int
    sha256: str


def load_search_profile(path: Path = PROFILE_PATH) -> SearchProfile:
    content = path.read_bytes()
    raw = json.loads(content)
    if raw["schema_version"] != 1:
        raise ValueError("Unsupported RESEARCH search profile version")
    bfs, baseline = raw["bfs"], raw["baseline"]
    if bfs["status"] != "approved" or baseline["status"] != "baseline":
        raise ValueError("Expected approved BFS and baseline search stages")
    if bfs["mode"] not in ("A", "B", "C") or bfs["order"] != "FIFO" or bfs["seed_fair"] is not False:
        raise ValueError("Expected a supported BFS mode and a shared FIFO queue")
    if bfs["limits"].keys() != {f.name for f in fields(TraversalLimits)}:
        raise ValueError("Expected all BFS limits in the search profile")
    threshold = baseline["gliner_threshold"]
    if type(threshold) not in (float, int) or not 0 <= threshold <= 1:
        raise ValueError("Invalid GLiNER threshold")
    reranker, top_k = baseline["reranker"]["policy"], baseline["reranker"]["top_k"]
    if reranker not in ("A", "C", "C2") or type(top_k) is not int or not 1 <= top_k <= 5:
        raise ValueError("Invalid path reranker or Top-K")
    return SearchProfile(limits=TraversalLimits(**bfs["limits"]), mode=bfs["mode"], order=bfs["order"],
                         seed_fair=bfs["seed_fair"], linking=LinkingPolicy(**baseline["entity_linking"]),
                         gliner_threshold=float(threshold), reranker=reranker, rerank_top_k=top_k,
                         sha256=sha256(content).hexdigest())


SEARCH_PROFILE = load_search_profile()
