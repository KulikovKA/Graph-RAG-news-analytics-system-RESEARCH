"""Изолированные проверки парных взаимодействий COMP-RET-005."""

from hashlib import sha256
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from calibration import ofat_report as base
from calibration.interactions import report
from calibration.interactions.plan import SOURCE
from calibration.interactions.publication import REPORT_FILES, SUMMARY_FILES
from calibration.ofat_plan import digest


def fixture():
    profiles = []
    rows = []
    meta = {"q1": {"category": "multi_hop_specific", "component": "A"},
            "q2": {"category": "multi_hop_specific", "component": "A"},
            "q3": {"category": "multi_hop_abstract", "component": "B"}}
    for a in (5, 50):
        for b in (4096, 8192):
            key = f"{a}-{b}"
            profiles.append(dict(name=key, key=key, method="graph", value=None, control=(a, b) == (5, 4096),
                                 profile={}, coordinates={"paths": a, "budget": b}))
            for i, qid in enumerate(meta):
                quality = 0.1 * (a == 50) + 0.2 * (b == 8192) + 0.3 * (a == 50 and b == 8192)
                metrics = {"all_required_evidence": quality, "tokens": b / 10, "latency_seconds": 1 + a / 100}
                if (a, b, qid) == (5, 8192, "q3"):
                    metrics["all_required_evidence"] = None
                rows.append(dict(key=key, question_id=qid, metrics=metrics, timing={},
                                 diagnostics={"limits_hit": ["max_hops"]},
                                 measurement={"profile_cache_hit": False if i == 0 else True if i == 1 else None},
                                 stages=[{"stage": "bfs", "lost": i, "gained": 0, "recall": 0.5}]))
    config = dict(source_revision=SOURCE, experiment="EXP-13", directory="exp_13_paths_budget", axis="paths × budget",
                  axes=[dict(field="paths", values=[5, 50], control=5),
                        dict(field="budget", values=[4096, 8192], control=4096)],
                  profiles=profiles, baselines={"graph": "5-4096"})
    return config, rows, meta


def test_contrast_pairwise_missing_anchor_and_determinism():
    config, rows, meta = fixture()
    observed = base.collect(config, rows, meta)
    first = report.interaction_statistics(config, observed, meta, samples=400)
    assert first == report.interaction_statistics(config, observed, meta, samples=400)
    contrast = next(row for row in first if (row["a"], row["b"], row["group"], row["metric"]) ==
                    (50, 8192, "multi_hop", "all_required_evidence"))
    assert contrast["n"] == 2 and contrast["mean"] == pytest.approx(0.3)
    assert contrast["ci_low"] == pytest.approx(0.3) and contrast["classification"] == "positive"
    anchor = next(row for row in first if (row["a"], row["b"], row["group"], row["metric"]) ==
                  (5, 8192, "multi_hop", "all_required_evidence"))
    assert anchor["classification"] == "anchor_zero" and anchor["mean"] == pytest.approx(0)
    absent = next(row for row in first if (row["a"], row["b"], row["group"], row["metric"]) ==
                  (50, 8192, "multi_hop", "mrr"))
    assert absent["mean"] is None and absent["classification"] == "unavailable"
    config["profiles"] = config["profiles"][:-1]
    result = report.interaction_statistics(config, observed, meta, samples=10)
    assert next(row for row in result if row["a"] == 50 and row["b"] == 8192)["classification"] == "missing_cell"


def seal(path, payload):
    base.save_json(path, {"payload": payload, "sha256": digest(payload)})


def test_export_and_verified_summary(tmp_path, monkeypatch):
    config, rows, meta = fixture()
    from types import SimpleNamespace
    monkeypatch.setattr(report, "EXPERIMENTS", {"EXP-13": SimpleNamespace(directory=config["directory"],
                        axes=tuple((axis["field"], tuple(axis["values"]), axis["control"]) for axis in config["axes"]))})
    folder = tmp_path / config["directory"]
    monkeypatch.setattr(report, "plot_grid", lambda *a, **k: [])
    monkeypatch.setattr(report, "plot_curves", lambda *a, **k: [])
    monkeypatch.setattr(report, "plot_pareto", lambda *a, **k: [])
    monkeypatch.setattr(report, "plot_limits", lambda *a, **k: [])
    monkeypatch.setattr(report, "plot_latency", lambda *a, **k: [])
    monkeypatch.setattr(report, "plot_comparison", lambda *a, **k: [])
    monkeypatch.setattr(base, "plot_categories", lambda *a, **k: [])
    data = report.export_report(folder, config, rows, meta, {"peak_rss_bytes": 100})
    assert data["axes"] == config["axes"]
    assert (folder / "interactions.json").is_file() and (folder / "pareto_tokens.csv").is_file()
    manifest = dict(configuration=config, question_meta=meta)
    seal(folder / "manifest.json", manifest)
    seal(folder / "configuration.json", config)
    seal(folder / "complete.json", {"signature": digest(manifest), "question_configurations": 12,
                                    "summary_sha256": sha256((folder / "summary.json").read_bytes()).hexdigest()})
    assert set(REPORT_FILES) <= {path.name for path in folder.iterdir()}
    assert report.load_completed(folder, "EXP-13")["experiment"] == "EXP-13"
    summary = report.build_summary(tmp_path)
    assert len(summary["experiments"]) == 1
    assert summary["planned"]["logical_configurations"] == 57
    assert summary["planned"]["unique_configurations"] == 50
    assert summary["planned"]["ofat_matching_configurations"] == 18
    assert summary["observed_cache"] == {"unique_question_profiles": 12, "new_question_profiles": 4,
                                          "cached_question_profiles": 4, "unknown_question_profiles": 4}
    assert len(summary["maxima"]) == 1
    assert (tmp_path / "summary/pareto.csv").is_file()
    assert set(SUMMARY_FILES) <= {path.name for path in (tmp_path / "summary").iterdir()}
    assert "../exp_13_paths_budget/README.md" in (tmp_path / "summary/README.md").read_text(encoding="utf-8")
    with (folder / "summary.json").open("a", encoding="utf-8") as stream:
        stream.write(" ")
    with pytest.raises(ValueError):
        report.build_summary(tmp_path)


def test_heatmaps_curves_pareto_formats(tmp_path):
    pytest.importorskip("matplotlib")
    config, rows, meta = fixture()
    observed = base.collect(config, rows, meta)
    aggregates = base.aggregate(config, observed, meta, samples=100)
    profiles = {(p["method"], p["name"], p["key"]): p for p in config["profiles"]}
    for row in aggregates:
        row["coordinates"] = profiles[row["method"], row["name"], row["key"]]["coordinates"]
    interaction = report.interaction_statistics(config, observed, meta, samples=100)
    paths = []
    paths += report.plot_grid(tmp_path, config, "graph", aggregates, "all_required_evidence")
    paths += report.plot_grid(tmp_path, config, "graph", interaction, "all_required_evidence", interaction=True)
    paths += report.plot_curves(tmp_path, config, "graph", aggregates, "all_required_evidence", delta=True)
    paths += report.plot_pareto(tmp_path, report.pareto(aggregates, "tokens"), "tokens")
    paths += report.plot_latency(tmp_path, config, "graph", aggregates)
    paths += report.plot_limits(tmp_path, base.limit_frequencies(config, observed, meta))
    named = [dict(row, experiment="EXP-13") for row in aggregates]
    paths += report.plot_comparison(tmp_path, report.observed_maxima(named))
    for stem in ("heatmap_graph_all_required_evidence_mean", "heatmap_graph_all_required_evidence_mean_interaction",
                 "curve_graph_all_required_evidence_delta", "pareto_tokens", "latency_p50_p95_graph",
                 "limit_frequencies", "experiment_comparison"):
        for extension in ("png", "svg", "pdf"):
            path = f"plots/{stem}.{extension}"
            assert path in paths and (tmp_path / path).stat().st_size > 0


def test_cache_count_deduplicates_cross_experiment_pairs():
    states = {("p", "q1"): [True, False, True], ("p", "q2"): [True, True],
              ("p2", "q1"): [None, True]}
    assert report.summarize_cache(states) == {"unique_question_profiles": 3, "new_question_profiles": 1,
                                               "cached_question_profiles": 1, "unknown_question_profiles": 1}
