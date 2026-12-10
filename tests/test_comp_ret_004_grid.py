from hashlib import sha256
from itertools import islice, product
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import comp_ret_004_grid as grid
from comp_ret_004_evaluation import Accumulator, LATENCY, PACKED, PREFIX, atomic_npz, window_key
from comp_ret_004_retrieval import ResearchLimits, prefix_sizes
from run_comp_ret_004 import assess, planned_blocks, validate_resume_identity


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


def test_reduced_grid_cardinality_and_exact_axes():
    blocks = list(grid.full_blocks(grid.ARCHITECTURES, grid.REDUCED))
    plan = grid.schedule_counts(iter(blocks), 300)
    assert plan["configurations"] == dict(
        bm25=6, dense=6, hybrid=54, graph=41472, hybrid_graph=497664, full_hybrid_graph=1492992)
    assert plan["logical_configurations"] == 2032194
    assert plan["question_configurations"] == 609658200
    assert plan["scheduled_operations"]["bfs_keys"] == 518400

    plain, *graphs = blocks
    expected_traversal = set(product((0.75, 0.80, 0.85), (10, 20, 32, 50), (3, 5, 7, 9),
                                     (50, 100, 150, 200), (1000, 4000, 8000), (200, 800, 1600)))
    assert len(graphs) == len(expected_traversal)
    assert {block.graph for block in graphs} == expected_traversal
    assert all(block.outputs == tuple(product((20, 50, 100), (4096, 8192))) for block in blocks)
    assert all(block.cutoffs == (1, 3, 5, 10, 20, 50, 100) for block in blocks)
    assert {rank.fusion for rank in plain.rankings if rank.method == "hybrid"} == set(
        product((30, 60, 100), (1.0, 2.0, 2.5), (None,)))
    graph_rankings = graphs[0].rankings
    assert {rank.paths for rank in graph_rankings} == {5, 50, 75, 100}
    rrf_k, bm25_weights, graph_weights = (30, 60, 100), (1.0, 2.0, 2.5), (0.25, 0.5, 1.0, 2.0)
    graph_fusions = {
        "graph": (None,),
        "hybrid_graph": product(rrf_k, (None,), graph_weights),
        "full_hybrid_graph": product(rrf_k, bm25_weights, graph_weights),
    }
    for method, weights in graph_fusions.items():
        assert {(rank.paths, rank.fusion) for rank in graph_rankings if rank.method == method} == set(
            product((5, 50, 75, 100), weights))


@pytest.mark.parametrize("name", ("full", "reduced"))
def test_selected_grid_for_staged_and_representative_plans(name):
    spec = grid.GRIDS[name]
    method = "full_hybrid_graph"
    args = SimpleNamespace(architectures=(method,), mode="staged", grid=name,
                           stage="all", max_trials=None, smoke=False)
    blocks = list(planned_blocks(args))
    assert sum(block.size for block in blocks) == (1031 if name == "full" else 202)
    estimated = list(planned_blocks(args, representative=True))
    assert len(estimated) == 4
    assert all(block.outputs == spec.outputs for block in estimated)
    for i, axis in enumerate(spec.bfs, start=2):
        assert {block.graph[i] for block in estimated} == set(axis)

    for block in blocks + estimated:
        for value, axis in zip(block.graph, spec.linking + spec.bfs, strict=True):
            assert value in axis
        assert set(block.outputs) <= set(spec.outputs)
        assert all(rank.fusion in grid.fusions(method, spec) and rank.paths in spec.paths for rank in block.rankings)

    args.smoke = True
    sample = list(planned_blocks(args, representative=True))
    assert len(sample) == 2
    assert all(block.outputs == (spec.outputs[0], spec.outputs[-1]) for block in sample)


def test_reduced_values_reach_research_limits_and_path_prefixes():
    limits = ResearchLimits(9, 150, 8000, 1600, 50)
    assert (limits.max_hops, limits.max_neighbors, limits.max_relationships, limits.max_candidates,
            limits.max_seeds) == (9, 150, 8000, 1600, 50)
    rows = [{"path": {"node_keys": ("root", f"node-{i}"), "edges": ({"key": f"edge-{i}"},)}}
            for i in range(100)]
    sizes = prefix_sizes(rows)
    assert all(sizes[str(limit)] == (limit, limit + 1, limit) for limit in grid.REDUCED.paths)


def test_resume_identity_uses_grid_and_version():
    full = {"grid": "full", "schema": "comp-ret-004-v2"}
    reduced = full | {"grid": "reduced"}
    validate_resume_identity(dict(full), full)
    validate_resume_identity(dict(reduced), reduced)
    with pytest.raises(ValueError, match="--grid"):
        validate_resume_identity(full, reduced)
    with pytest.raises(ValueError, match="версии кода"):
        validate_resume_identity(full | {"schema": "comp-ret-004-v1"}, full)


def test_full_legacy_checkpoint_keeps_verified_identity(monkeypatch):
    name = "comp_ret_004_grid.py"
    original = b"# frozen source\n"
    monkeypatch.setattr("run_comp_ret_004.subprocess.check_output", lambda *args, **kwargs: original)
    plan = {"grid_axes": {"paths": [5, 20, 50, 75, 100]}, "logical_configurations": 615168760}
    old_code = {name: sha256(original.replace(b"\n", b"\r\n")).hexdigest()}
    previous = {"schema": "comp-ret-004-v1", "plan": plan, "code": old_code}
    current = {
        "schema": "comp-ret-004-v2", "grid": "full", "code": {name: "new-code"},
        "plan": plan | {"grid": "full", "unbudgeted_cutoffs": [1, 3, 5, 10, 20, 30, 50, 100]},
    }
    assert validate_resume_identity(previous, current) is previous
    with pytest.raises(ValueError, match="версии кода"):
        validate_resume_identity(previous | {"code": {name: "unknown"}}, current)
    with pytest.raises(ValueError, match="--grid"):
        validate_resume_identity(previous, current | {"grid": "reduced"})


def test_assess_writes_content_addressed_shared_plan(tmp_path, monkeypatch):
    def digest(payload):
        return sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    def save(path, payload):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload), encoding="utf-8")

    def checked(path):
        return json.loads(path.read_text(encoding="utf-8"))

    monkeypatch.setitem(sys.modules, "cgraph.comparison.storage",
                        SimpleNamespace(digest=digest, save=save, checked=checked))
    block = grid.Block("synthetic", None, (grid.Ranking("hybrid", None, (30, 1.0, None)),),
                       ((20, 4096),), cutoffs=grid.REDUCED.cutoffs)
    monkeypatch.setattr("run_comp_ret_004.planned_blocks", lambda args, representative: (block,))
    evaluate_block = Mock()
    monkeypatch.setattr("comp_ret_004_evaluation.evaluate_block", evaluate_block)
    args = SimpleNamespace(output=tmp_path, grid="reduced", mode="full", estimate=True,
                           smoke=False, workers=1, stop_after=None)

    assert assess(args, None, {}, (), None, {"question_configurations": 0}) == ({}, [], 1, False)
    payload = {"rankings": [["hybrid", None, [30, 1.0, None]]], "outputs": [[20, 4096]],
               "cutoffs": [1, 3, 5, 10, 20, 50, 100]}
    key = digest(payload)
    assert checked(tmp_path / "plans" / f"{key}.json") == payload
    assert checked(tmp_path / "blocks" / "synthetic" / "plan.json")["template"] == key
    evaluate_block.assert_called_once()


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
    prefix = np.full((1, len(block.cutoffs), len(PREFIX)), np.nan)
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
