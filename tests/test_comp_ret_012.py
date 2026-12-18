import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "scripts/calibration")]

from calibration import comp_ret_012_report as report  # noqa: E402
from calibration import comp_ret_012 as runner  # noqa: E402


def quality(qid, method, value):
    return dict(question_id=qid, method=method, source="synthetic", **{k: value for k in report.QUALITY})


def latency(qid, method, seconds=3.0, ready=True):
    return dict(question_id=qid, method=method, source="COMP-RET-012", accepted=ready, context_ready=ready,
                attempt_seconds=seconds, latency_seconds=seconds if ready else None,
                translation_seconds=1.0, technical_seconds=0.01, retrieval_seconds=0.5 if ready else None,
                packing_seconds=0.1 if ready else None, tree_rss_gib=3.0, process_rss_gib=2.0)


def test_matrix_and_timing_reject_invalid_values():
    rows = [quality("q", "one", 0.3)]
    report.validate_matrix(rows, ["q"], ["one"])
    with pytest.raises(ValueError, match="матрица"):
        report.validate_matrix(rows * 2, ["q"], ["one"])
    with pytest.raises(ValueError, match="quality"):
        report.validate_matrix([quality("q", "one", float("nan"))], ["q"], ["one"])
    with pytest.raises(ValueError, match="wall-clock"):
        report.validate_timing(latency("q", "one", seconds=1.0))
    report.validate_timing(latency("q", "one", ready=False))


def test_cluster_pairs_holm_and_pareto():
    meta = {f"q{i}": dict(split="HOLDOUT", category="multi_hop_specific", component=str(i // 2)) for i in range(6)}
    methods = ["one", "two", "three"]
    rows = [quality(q, method, value) for q in meta for method, value in zip(methods, (0.25, 0.75, 0.5))]
    summary, effects = report.quality_analysis(rows, meta, methods, dict(seed=1, draws=20))
    primary = [r for r in effects if r["primary"]]
    assert len(primary) == 15
    effect = next(r for r in primary if r["left"] == "one" and r["right"] == "two")
    assert effect["effect_pp"] == 50 and effect["components"] == 3 and effect["p_value"] == 0.25
    assert all(r["p_holm"] >= r["p_value"] for r in primary)
    speed = [dict(split="CALIBRATION", hop="all", method=m, metric="latency_seconds", p95=s, ready=n, attempts=30)
             for m, s, n in zip(methods, (1, 2, 3), (30, 30, 30))]
    points = report.frontier(summary, speed)
    assert {r["method"] for r in points if r["pareto"]} == {"one", "two"}
    speed[1]["ready"] = 29
    assert {r["method"] for r in report.frontier(summary, speed) if r["pareto"]} == {"one", "three"}


def test_report_outputs_and_missing_gpu(tmp_path):
    categories = ("single_hop_specific", "multi_hop_specific", "multi_hop_abstract")
    meta = {f"{split}-{category}": dict(split=split, category=category, component=category)
            for split in ("CALIBRATION", "HOLDOUT") for category in categories}
    methods = ["one", "two"]
    pilot = [qid for qid in meta if meta[qid]["split"] == "CALIBRATION"]
    rows = [quality(qid, m, 0.5) for qid in meta for m in methods]
    samples = [latency(qid, m, 2 if m == "one" else 3) for qid in pilot for m in methods]
    summary = report.performance(samples, meta, methods)
    assert all(r["n"] == 0 and r["p95"] is None for r in summary if r["metric"] == "gpu_shared_gib")
    paired = report.paired_latency(samples, meta, methods, dict(seed=1, draws=20))
    effect = next(r for r in paired if r["split"] == "CALIBRATION" and r["hop"] == "all" and r["metric"] == "latency_seconds")
    assert effect["effect_seconds"] == 1 and effect["n"] == 3
    profiles = [SimpleNamespace(method=m, profile={"top_k": 5}) for m in methods]
    (tmp_path / "manifest.json").write_text("{}", encoding="utf-8")
    report.build(tmp_path, rows, samples, meta, profiles, dict(pilot=pilot), dict(seed=1, draws=20))
    complete = json.loads((tmp_path / "complete.json").read_bytes())
    assert complete["recommendation"]["method"] == "one"
    assert complete["quality_rows"] == 12 and complete["latency_rows"] == 6
    assert all(runner.p.file_hash(tmp_path / name) == digest for name, digest in complete["files_sha256"].items())


def test_checkpoint_resume_signature(tmp_path):
    checkpoints = runner.p.Checkpoints(tmp_path, "one")
    checkpoints.put("latency", ("method", "qid"), {"measurement": 1})
    assert checkpoints.get("latency", ("method", "qid")) == {"measurement": 1}
    with pytest.raises(ValueError, match="checkpoint"):
        runner.p.Checkpoints(tmp_path, "two").get("latency", ("method", "qid"))


def test_observe_real_call_boundary_and_c2_block():
    retrieval, translator = Mock(), Mock()
    translator.evidence = {"device": "Vulkan0"}
    translator.translate.return_value = dict(text="English", accepted=True, latency_seconds=0.1, technical_seconds=0.01)
    retrieval.context.return_value = ({"windows": []}, dict(retrieval_seconds=0.2, packing_seconds=0.01))
    trial = object()
    row = runner.observe(retrieval, trial, translator, dict(question_id="q", question_ru="Вопрос"),
                         SimpleNamespace(sessions={}))
    translator.translate.assert_called_once_with("Вопрос")
    retrieval.prepare.assert_called_once_with("q", "English")
    retrieval.context.assert_called_once_with(retrieval.prepare.return_value, trial)
    assert row["context_ready"] and row["context_sha256"] == runner.p.digest([])
    retrieval.reset_mock()
    translator.translate.return_value.update(text=None, accepted=False)
    row = runner.observe(retrieval, trial, translator, dict(question_id="q", question_ru="Вопрос"),
                         SimpleNamespace(sessions={}))
    assert row["latency_seconds"] is None and not row["context_ready"]
    retrieval.prepare.assert_not_called()
