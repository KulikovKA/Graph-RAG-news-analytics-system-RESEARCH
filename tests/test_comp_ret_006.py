from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from calibration import comp_ret_006 as final
from calibration import ofat_plan as plan, ofat_report as report
from calibration.interactions.cache import evaluator_version, retrieval_version
from comp_ret_004_grid import ARCHITECTURES
from comp_ret_004_retrieval import Timings


def test_frozen_profiles_and_cache_versions():
    selection, items = final.load_selection()
    common = {"top_k": 20, "budget": 8192}
    graph = dict(common, cosine=0.8, initial_entities=10, bfs_depth=5, neighbors=50,
                 edges=1000, candidates=200, paths=75)
    expected = {
        "bm25": common,
        "dense": common,
        "hybrid": dict(common, rrf_k=30, bm25_weight=1.0, dense_weight=1.0),
        "graph": graph,
        "hybrid_graph": dict(graph, paths=50, rrf_k=30, dense_weight=1.0, graph_weight=0.25),
        "full_hybrid_graph": dict(graph, initial_entities=32, paths=50, rrf_k=30,
                                  bm25_weight=2.0, dense_weight=1.0, graph_weight=0.25),
    }
    assert {item.method: item.profile for item in items} == {method: dict(params, method=method)
                                                            for method, params in expected.items()}
    assert selection["status"] == "SELECTED_PENDING_VALIDATION"
    assert set(final.configuration(selection, items)["baselines"].values()).isdisjoint(item.key for item in items)
    counts = final.plan_counts(items)
    assert (counts["selected_question_pairs"], counts["control_question_pairs"],
            counts["potentially_reusable_selected_pairs"]) == (1800, 1800, 600)
    final.verify_evidence(selection)
    source = selection["evidence"]["COMP-RET-004"]["report"]
    manifest = report.sealed((final.ROOT / source).parent.parent / "manifest.json")
    assert evaluator_version() == selection["versions"]["evaluator"]
    assert retrieval_version(manifest["provenance"]) == selection["versions"]["retrieval"]
    final.check_runtime(selection, manifest)
    with pytest.raises(ValueError, match="Версия"):
        final.check_runtime(selection, manifest | {"metric_version": "other"})


def test_missing_parameter_and_unverified_evidence_fail(tmp_path):
    selection, _ = final.load_selection()
    path = tmp_path / "lock.json"
    original = selection["profiles"][0]["parameters"].pop("top_k")
    report.save_json(path, selection)
    with pytest.raises(ValueError, match="явно задавать"):
        final.load_selection(path)
    selection["profiles"][0]["parameters"]["top_k"] = original
    files = selection["evidence"]["COMP-RET-004"]["files_sha256"]
    files[next(iter(files))] = "different"
    with pytest.raises(ValueError, match="Хеш артефакта"):
        final.verify_evidence(selection)


def synthetic():
    selection, items = final.load_selection()
    config = final.configuration(selection, items)
    config["profiles"].extend(item.record() for item in plan.controls(ARCHITECTURES))
    meta = {"q1": {"category": "multi_hop_specific", "component": "q1"},
            "q2": {"category": "multi_hop_specific", "component": "q1"},
            "q3": {"category": "multi_hop_abstract", "component": "q3"}}
    rows = []
    for i, record in enumerate(config["profiles"]):
        for j, qid in enumerate(meta):
            quality = float(j < i % 3)
            rows.append(dict(question_id=qid, key=record["key"],
                             metrics=dict(all_required_evidence=quality, evidence_recall=quality,
                                          latency_seconds=0.5 + i, tokens=700 - i * 10),
                             diagnostics={"limits_hit": ["max_hops"]}, timing={},
                             stages=[{"stage": "bfs", "recall": quality, "lost": 1, "gained": 0}]))
    return config, rows, meta


def test_paired_architectures_align_questions_and_preserve_missingness():
    config, rows, meta = synthetic()
    selected = tuple(row["key"] for row in config["profiles"] if not row["control"])
    observed = report.collect(config, rows, meta)
    observed[selected[1], "q3"]["metrics"]["evidence_recall"] = None
    results = list(final.pairwise(selected, observed, meta))
    assert results == list(final.pairwise(selected, observed, meta))
    core = [row for row in results if row["group"] == "multi_hop" and row["metric"] == "evidence_recall"]
    assert len(core) == 15
    first = core[0]
    assert first["n"] == 2 and first["components"] == 2
    assert first["delta_right_minus_left"] == pytest.approx(0.5)
    assert first["ci_low"] == first["ci_high"] == pytest.approx(0.5)


def test_report_from_iterator_and_pareto_smoke(tmp_path, monkeypatch):
    config, rows, meta = synthetic()
    for name in ("plot_metric", "plot_categories", "plot_stages", "plot_pareto"):
        monkeypatch.setattr(report, name, lambda *_args, **_kwargs: [])
    output = final.export_report(tmp_path, config, iter(rows), meta, {"synthetic": True})
    assert len(output["comparisons_between_selected"]) > 15
    assert {name: len(front) for name, front in output["selected_pareto"].items()} == {
        "latency_seconds": 6, "tokens": 6}
    assert all((tmp_path / name).is_file() for name in final.REPORT_FILES)
    for cost in ("latency_seconds", "tokens"):
        marks = {extension: tmp_path / "plots" / f"pareto_{cost}.{extension}"
                 for extension in ("png", "svg", "pdf")}
        assert marks["png"].read_bytes().startswith(b"\x89PNG")
        assert b"<svg" in marks["svg"].read_bytes()
        assert marks["pdf"].read_bytes().startswith(b"%PDF")


def test_checkpoint_and_publication_refuse_changed_data(tmp_path):
    qid = "q1"
    packet = dict(question_id=qid, signature="signed", rows=[dict(key="p", question_id=qid)])
    target = tmp_path / "checkpoints" / f"{plan.digest(qid)}.json"
    report.save_json(target, dict(payload=packet, sha256=plan.digest(packet)))
    assert list(final.read_rows(tmp_path, {qid: {}}, {"signature": "signed"}, {"p"})) == packet["rows"]
    with pytest.raises(ValueError, match="Несовместимый checkpoint"):
        list(final.read_rows(tmp_path, {qid: {}}, {"signature": "signed"}, {"different"}))
    (tmp_path / "summary.csv").write_text("metric,value\nrecall,1\n", encoding="utf-8")
    files = {path.relative_to(tmp_path).as_posix(): final.file_hash(path)
             for path in (target, tmp_path / "summary.csv")}
    report.save_json(tmp_path / "publication.json", {"schema": "comp-ret-006-publication-v1",
                     "source_complete_sha256": "signed", "files_sha256": files})
    assert "publication.json" in final.verify_package(tmp_path, "signed")
    with pytest.raises(ValueError, match="хеши"):
        final.verify_package(tmp_path, "different")
    meta = json.loads((tmp_path / "publication.json").read_bytes())
    assert meta["files_sha256"] == files


def test_synthetic_publication_excludes_local_contexts(tmp_path, monkeypatch):
    selection, items = final.load_selection()
    source, target = tmp_path / "source", tmp_path / "published"
    job = source / final.JOB
    job.mkdir(parents=True)

    def seal(path, payload):
        report.save_json(path, dict(payload=payload, sha256=plan.digest(payload)))

    marker = {"signature": "synthetic"}
    for path in (source / "manifest.json", job / "manifest.json", source / "complete.json",
                 job / "complete.json", job / "configuration.json"):
        seal(path, marker)
    report.save_json(source / "memory.json", {})
    for name in final.REPORT_FILES:
        (job / name).write_text("{}\n", encoding="utf-8")
    (job / "per_question_metrics.csv").write_text(
        'key,question_id,all_required_evidence,evidence_recall,measurement,category,component,context_key\n'
        'p,q,1,1,{},multi_hop_specific,q,local-context\n', encoding="utf-8")
    meta = {"q": {"category": "multi_hop_specific", "component": "q"}}
    seal(job / "checkpoints" / f"{plan.digest('q')}.json",
         dict(marker, question_id="q", rows=[
             {"key": "p", "metrics": {"all_required_evidence": 1, "evidence_recall": 1}}]))
    (job / "plots").mkdir()
    for extension in ("png", "svg", "pdf"):
        (job / "plots" / f"quality.{extension}").write_bytes(b"synthetic-format")
    (job / "private.env").write_text("private", encoding="utf-8")
    monkeypatch.setattr(final, "completed", lambda *_: ({}, {"question_meta": meta}, marker, {"p"}))
    result = final.prepare_publication(source, target, selection, items)
    assert final.prepare_publication(source, target, selection, items) == result
    assert not any("checkpoint" in path or path.endswith(".env") for path in result)
    assert "context_key" not in (target / final.JOB / "per_question_metrics.csv").read_text(encoding="utf-8-sig")


def test_ofat_runner_keeps_selected_and_control_diagnostics(tmp_path, monkeypatch):
    selection, items = final.load_selection()
    trial = items[0]
    control, = plan.controls((trial.method,))
    gold = dict(question_id="q", question="synthetic", qrels={}, document_ids=[], evidence_provenance=[])
    args = SimpleNamespace(output=tmp_path, workers=1, resume=False)
    workflow = final.FinalValidation(selection, (trial,), args, [])
    controls = {(trial.method, "q"): dict(key=control.key, question_id="q", diagnostics={"nodes_read": 0})}
    runtime = SimpleNamespace(cache_identity="synthetic", timings=Timings())

    def save(path, payload):
        report.save_json(path, dict(payload=payload, sha256=plan.digest(payload)))

    async def evaluate(_self, item):
        return dict(key=item.key, question_id="q", diagnostics={"nodes_read": 1})

    def export(folder, _config, rows, *_args):
        report.save_json(folder / "summary.json", rows)

    monkeypatch.setitem(sys.modules, "cgraph.comparison.storage",
                        SimpleNamespace(checked=report.sealed, file_sha=final.file_hash, save=save))
    monkeypatch.setattr(final.QuestionRun, "evaluate", evaluate)
    monkeypatch.setattr(workflow, "report", export)
    with ThreadPoolExecutor(max_workers=1) as pool:
        final.ofat.run_job(args, runtime, [gold], pool, {"q": {}}, {"metric_version": "synthetic"},
                           lambda: None, lambda: {"run": 1}, controls, final.JOB, (trial,), extension=workflow)
    folder = tmp_path / final.JOB
    result = json.loads((folder / "summary.json").read_bytes())
    assert {row["key"]: row["diagnostics"]["nodes_read"] for row in result} == {trial.key: 1, control.key: 0}
    assert report.sealed(folder / "complete.json")["question_configurations"] == 2


def test_resume_preserves_original_seals_only_for_identical_plan(tmp_path):
    selection, items = final.load_selection()
    source = selection["evidence"]["COMP-RET-004"]["report"]
    published = report.sealed((final.ROOT / source).parent.parent / "manifest.json")
    shared = {key: published[key] for key in ("provenance", "retrieval_version", "metric_version", "resources")}
    args = SimpleNamespace(output=tmp_path, resume=True)
    workflow = final.FinalValidation(selection, items, args, [])
    fresh = workflow.manifest(shared)
    previous = dict(fresh, calibration_code=fresh["calibration_code"] | {final.DRIVER: final.ORIGINAL_DRIVER_SHA256})
    path = tmp_path / "manifest.json"
    report.save_json(path, dict(payload=previous, sha256=plan.digest(previous)))
    assert workflow.manifest(shared) == previous
    settings = dict(shared, resources=dict(shared["resources"], workers=4))
    assert workflow.manifest(settings)["calibration_code"] == fresh["calibration_code"]
    foreign = dict(previous, calibration_code=previous["calibration_code"] | {final.DRIVER: "unknown"})
    report.save_json(path, dict(payload=foreign, sha256=plan.digest(foreign)))
    assert workflow.manifest(shared) == fresh
