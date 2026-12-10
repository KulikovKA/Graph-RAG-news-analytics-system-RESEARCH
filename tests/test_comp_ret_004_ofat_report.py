"""Изолированные проверки сводок OFAT на синтетических наблюдениях."""

import json
from hashlib import sha256
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from calibration import ofat_report as report


def fixture():
    profiles = [dict(name="control", key="a", method="graph", value=5, control=True, profile={}),
                dict(name="trial", key="b", method="graph", value=10, control=False, profile={}),
                dict(name="alias", key="b", method="graph", value=10, control=False, profile={})]
    configuration = {"experiment": "final_validation", "axis": "paths", "profiles": profiles,
                     "baselines": {"graph": "a"}}
    meta = {"q1": {"category": "multi_hop_specific", "component": "A"},
            "q2": {"category": "multi_hop_specific", "component": "A"},
            "q3": {"category": "multi_hop_abstract", "component": "B"},
            "q4": {"category": "single_hop_specific", "component": "C"}}
    rows = []
    for key in ("a", "b"):
        for index, qid in enumerate(meta):
            result = float(index == 0 or (key == "b" and index == 2))
            rows.append(dict(key=key, question_id=qid, metrics={"all_required_evidence": result,
                "evidence_recall": result, "latency_seconds": 1.0, "tokens": 512}, diagnostics={"seeds": 5},
                timing={"retrieval_wall_seconds": 0.1}, measurement={},
                stages=[{"stage": "bfs", "recall": result, "lost": 2, "gained": 0}]))
    return configuration, meta, rows


def test_component_bootstrap_pair_and_alias_holm():
    configuration, meta, rows = fixture()
    observed = report.collect(configuration, rows, meta)
    aggregates = report.aggregate(configuration, observed, meta, samples=400)
    score = next(row for row in aggregates if row["name"] == "trial" and row["group"] == "multi_hop"
                 and row["metric"] == "all_required_evidence")
    assert score["mean"] == pytest.approx(2 / 3)
    assert score["delta"] == pytest.approx(1 / 3)
    assert score["components"] == 2 and score["paired_n"] == 3
    assert score["delta_low"] <= score["delta"] <= score["delta_high"]
    comparisons = [row for row in report.final_statistics(configuration, observed, meta)
                   if row["group"] == "multi_hop"]
    assert len(comparisons) == 2
    assert comparisons[0]["holm_family_size"] == 1
    assert comparisons[0]["p_holm"] == comparisons[1]["p_holm"]
    assert comparisons[0]["right_only"] == 1


def test_export_checks_complete_and_summary_uses_markers(tmp_path, monkeypatch):
    configuration, meta, rows = fixture()
    folder = tmp_path / "exp_01_cosine"
    monkeypatch.setattr(report, "plot_metric", lambda *args, **kwargs: [])
    monkeypatch.setattr(report, "plot_categories", lambda *args: [])
    monkeypatch.setattr(report, "plot_stages", lambda *args: [])
    monkeypatch.setattr(report, "plot_pareto", lambda *args: [])
    data = report.export_report(folder, configuration, rows, meta, {"peak_rss_bytes": 100})
    assert data["independent_holdout"] is False
    assert len(json.loads((folder / "summary.json").read_text(encoding="utf-8"))["comparisons"]) == 10
    assert (folder / "comparison_multi_hop.csv").is_file()
    assert (folder / "paired_statistics.csv").is_file()
    assert report.build_summary(tmp_path)["experiments"] == []
    experiment = configuration | {"experiment": "EXP-01", "axis": "cosine"}
    report.export_report(folder, experiment, rows, meta, {})
    summary = folder / "summary.json"
    manifest = {"configuration": experiment, "question_meta": meta}
    marker = {"signature": report.digest(manifest), "question_configurations": 8,
              "summary_sha256": sha256(summary.read_bytes()).hexdigest()}
    for name, value in (("configuration", experiment), ("manifest", manifest), ("complete", marker)):
        report.save_json(folder / (name + ".json"), {"payload": value, "sha256": report.digest(value)})
    assert report.build_summary(tmp_path)["experiments"][0]["experiment"] == "EXP-01"
    assert (folder / "per_question_metrics.csv").is_file()
    assert (tmp_path / "summary/summary.csv").is_file()
    assert "../exp_01_cosine/README.md" in (tmp_path / "summary/README.md").read_text(encoding="utf-8")
    report.save_json(folder / "complete.json", {})
    with pytest.raises(ValueError, match="Контрольная сумма"):
        report.build_summary(tmp_path)
    with pytest.raises(ValueError):
        report.collect(configuration, rows[:-1], meta)


def test_plot_formats_and_dpi(tmp_path):
    pytest.importorskip("matplotlib")
    from PIL import Image
    data = [dict(metric="all_required_evidence", group="multi_hop", mean=0.5, p50=0.5, p95=0.5,
                 method="graph", value=5, name="control")]
    paths = report.plot_metric(tmp_path, data, "all_required_evidence", "Качество", "paths")
    assert len(paths) == 3
    with Image.open(tmp_path / paths[0]) as image:
        assert image.info["dpi"][0] == pytest.approx(300, abs=1)
    assert (tmp_path / paths[1]).read_text(encoding="utf-8").startswith("<?xml")
    assert (tmp_path / paths[2]).read_bytes().startswith(b"%PDF")


def test_integer_stage_loss_pareto_and_limits():
    configuration, meta, rows = fixture()
    rows[0]["diagnostics"].update(limits_hit=["max_hops"], budgets_reached=[], truncated=True)
    rows[1]["diagnostics"].update(limits_hit=[], budgets_reached=None, truncated=False)
    assert report.values(rows[0])["stage_loss_bfs"] == 2
    assert report.values(rows[0])["stage_loss"] == 2
    observed = report.collect(configuration, rows, meta)
    limits = report.limit_frequencies(configuration, observed, meta)
    hops = next(row for row in limits if row["key"] == "a" and row["group"] == "all"
                and row["limit"] == "max_hops")
    assert (hops["hit"], hops["observed"], hops["unavailable"]) == (1, 2, 2)
    aggregates = report.aggregate(configuration, observed, meta, samples=100)
    frontier = report.pareto(aggregates)
    assert len(frontier) == 3
    assert all(row["pareto"] for row in frontier if row["key"] == "b")
    assert not next(row for row in frontier if row["key"] == "a")["pareto"]


def test_extra_plot_filenames_and_formats(tmp_path):
    pytest.importorskip("matplotlib")
    configuration, meta, rows = fixture()
    aggregates = report.aggregate(configuration, report.collect(configuration, rows, meta), meta, samples=100)
    paths = []
    paths.extend(report.plot_metric(tmp_path, aggregates, "all_required_evidence", "delta", "paths", delta=True))
    paths.extend(report.plot_metric(tmp_path, aggregates, "all_required_evidence", "quality", "paths"))
    paths.extend(report.plot_metric(tmp_path, aggregates, "tokens", "tokens", "paths"))
    paths.extend(report.plot_categories(tmp_path, aggregates))
    paths.extend(report.plot_stages(tmp_path, aggregates))
    paths.extend(report.plot_pareto(tmp_path, report.pareto(aggregates)))
    for stem in ("all_required_evidence_delta", "all_required_evidence", "tokens", "quality_categories", "stage_losses",
                 "quality_latency_pareto"):
        for extension in ("png", "svg", "pdf"):
            path = f"plots/{stem}.{extension}"
            assert path in paths and (tmp_path / path).stat().st_size > 0
