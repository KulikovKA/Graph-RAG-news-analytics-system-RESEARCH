from itertools import islice
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import comp_ret_004_grid as grid
from comp_ret_004_evaluation import Accumulator, CUTS, LATENCY, PACKED, PREFIX, atomic_npz, window_key


def test_full_grid_cardinality_and_conditional_parameters():
    plan = grid.schedule_counts(grid.full_blocks(grid.ARCHITECTURES), 300)
    assert plan["configurations"] == dict(
        bm25=20, dense=20, hybrid=720, graph=768000, hybrid_graph=61440000, full_hybrid_graph=552960000)
    assert plan["logical_configurations"] == 615168760
    assert plan["question_configurations"] == 184550628000
    assert plan["scheduled_operations"]["bfs_keys"] == 2304000
    plain, graph = islice(grid.full_blocks(grid.ARCHITECTURES), 2)
    assert plain.profile(0) == {"method": "bm25", "top_k": 10, "budget": 2048}
    assert "graph_weight" not in plain.profile(plain.size - 1)
    assert "rrf_k" not in graph.profile(0)
    assert graph.profile(graph.size - 1)["graph_weight"] == 2
    assert graph.profile(graph.size - 1)["bm25_weight"] == 2.5


def test_cap_addresses_partial_ranking_and_graph_only_stages():
    blocks = list(grid.cap_blocks(grid.full_blocks(("hybrid", "graph")), 721))
    assert [block.size for block in blocks] == [720, 1]
    assert blocks[-1].trial_outputs(0) == ((10, 2048),)
    assert grid.schedule_counts(blocks, 9)["logical_configurations"] == 721
    assert not list(grid.staged_blocks("dense", "bfs", grid.control_profile("dense")))
    anchor = grid.control_profile("graph") | {"cosine": 0.9, "initial_entities": 75}
    assert sum(block.size for block in grid.staged_blocks("graph", "bfs", anchor)) == 256
    assert next(grid.staged_blocks("graph", "bfs", anchor)).graph[:2] == (0.9, 75)


def test_stratified_selection_is_reproducible():
    dataset = [
        {"question_id": f"{category}-{i:03}", "question_type": category,
         "evidence_provenance": [None] * (1 if category == grid.CATEGORIES[0] else 3 if i == 0 else 2)}
        for category, count in zip(grid.CATEGORIES, (60, 120, 120), strict=True)
        for i in range(count)
    ]
    for size, quotas in grid.QUOTAS.items():
        selected = grid.select_questions(dataset, size)
        assert selected == grid.select_questions(list(reversed(dataset)), size)
        assert len({q["question_id"] for q in selected}) == size
        assert tuple(sum(q["question_type"] == label for q in selected) for label in grid.CATEGORIES) == quotas
        assert any(len(q["evidence_provenance"]) == 3 for q in selected)


def test_atomic_checkpoint_and_undefined_metric(tmp_path):
    block = grid.Block("one", None, (grid.Ranking("bm25", None, None),), ((10, 2048),))
    accumulator = Accumulator(block, 2)
    prefix = np.full((1, len(CUTS), len(PREFIX)), np.nan)
    for i, duration in enumerate((0.2, 0.8)):
        packed = np.full((1, len(PACKED)), np.nan)
        packed[0, 0] = i
        packed[0, LATENCY] = duration
        question = {"question_type": grid.CATEGORIES[1], "evidence_provenance": [None, None]}
        accumulator.add(i, question, packed, prefix)
    path = tmp_path / "blocks" / "part.npz"
    atomic_npz(path, **vars(accumulator))
    resumed = Accumulator(block, 2)
    with np.load(path, allow_pickle=False) as stored:
        resumed.restore(stored, 0)
    result = resumed.result()
    assert result["sums"][1, 0, 0] == 1
    assert result["counts"][1, 0, 0] == 2
    assert result["counts"][1, 0, 1] == 0
    assert np.allclose(result["p50"], [0.5])
    assert np.allclose(result["p95"], [0.77])
    assert list(path.parent.iterdir()) == [path]


def test_window_identity_tracks_hash_and_exact_offsets():
    first = {"document_id": "d", "text_sha256": "hash", "start": 2, "end": 5, "score": 1.0}
    assert window_key(first) == window_key(first | {"score": 0.123})
    assert window_key(first) != window_key(first | {"end": 4})
    assert window_key(first) != window_key(first | {"text_sha256": "new-hash"})
