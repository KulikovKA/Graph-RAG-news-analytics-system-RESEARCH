from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from calibration import ofat_runner as ofat
from calibration.interactions import publication, runner
from calibration.interactions.cache import CacheMonitor, evaluator_version, inventory, profile_entry_key, retrieval_version
from calibration.interactions.evaluate import text_diagnostics
from calibration.interactions.plan import EXPERIMENTS, PUBLISHED_OFAT, baseline, configuration, plan_counts, select_jobs
from calibration.ofat_evaluate import QuestionRun
from calibration.ofat_plan import digest
from calibration.ofat_report import save_json, sealed
from comp_ret_004_retrieval import DiskCache, Timings
from run_comp_ret_004 import ResourceGuard


def test_complete_plan_and_frozen_controls():
    jobs = select_jobs()
    counts = plan_counts(jobs)
    assert counts["experiments"] == {"EXP-13": 36, "EXP-14": 12, "EXP-15": 9}
    assert (counts["logical_configurations"], counts["unique_configurations"],
            counts["ofat_matching_configurations"], counts["unique_question_profiles"]) == (57, 50, 18, 15000)
    assert counts["potentially_reusable_ofat_question_profiles"] == 5400
    for experiment, items in jobs.items():
        spec = EXPERIMENTS[experiment]
        fields = {field for field, _, _ in spec.axes}
        assert len({item.key for item in items}) == len(items)
        assert {item.method for item in items if item.record()["control"]} == set(spec.methods)
        for item in items:
            assert {key: value for key, value in item.profile.items() if key not in fields} == {
                key: value for key, value in baseline(item.method).items() if key not in fields}
        assert all({item.profile[field] for item in items} == set(values) for field, values, _ in spec.axes)


def storage(monkeypatch):
    def save(path, payload):
        save_json(path, {"payload": payload, "sha256": digest(payload)})

    def file_sha(path):
        return publication.digest_bytes(Path(path).read_bytes())

    monkeypatch.setitem(sys.modules, "cgraph.comparison.storage",
                        SimpleNamespace(checked=sealed, save=save, file_sha=file_sha))
    return save


def test_ofat_legacy_runner_hash_and_metric_cache_unchanged(monkeypatch):
    storage(monkeypatch)
    published = sealed(PUBLISHED_OFAT / "manifest.json")
    scripts = PUBLISHED_OFAT.parents[2] / "scripts"
    assert ofat.ofat_code(scripts, published["calibration_code"]) == published["calibration_code"]
    assert evaluator_version() == published["metric_version"]
    assert retrieval_version(published["provenance"]) == published["retrieval_version"]


def test_sqlite_inventory_uses_exact_profile_question_gold_and_version(tmp_path):
    disk = DiskCache(tmp_path / "synthetic.sqlite", Timings(), "exact:")
    other = DiskCache(tmp_path / "synthetic.sqlite", Timings(), "incompatible:")
    try:
        runtime = SimpleNamespace(cache=disk, cache_identity="retrieval-v1")
        gold = {"question": "Вопрос", "question_id": "q", "qrels": {}, "document_ids": [], "evidence_provenance": []}
        first, second = select_jobs(("EXP-15",))["EXP-15"][:2]
        engine = QuestionRun(runtime, gold, "metrics-v1")
        disk.put("ofat_profile", profile_entry_key(engine, first.key), {"complete": True})
        other.put("ofat_profile", profile_entry_key(engine, second.key), {"complete": True})
        result = inventory(runtime, [gold], (first, second, first), "metrics-v1")
        assert (result["fully_reusable_pairs"], result["new_evaluations"], result["fully_reusable_profiles"]) == (1, 1, 1)
        assert inventory(runtime, [gold], (first,), "metrics-v2")["fully_reusable_pairs"] == 0
        assert inventory(runtime, [gold | {"qrels": {"d": 1}}], (first,), "metrics-v1")["fully_reusable_pairs"] == 0
        monitor = CacheMonitor(disk)
        assert monitor.get("ofat_profile", "missing") is None
        assert monitor.get_many("ofat_profile", [profile_entry_key(engine, first.key)])
        assert monitor.snapshot() == {"ofat_profile": {"hit": 1, "miss": 1}}
    finally:
        disk.db.close()
        other.db.close()


def test_text_loss_uses_exact_offsets_and_shared_source():
    span = {"document_id": "d", "text_sha256": "h", "start": 2, "end": 5}
    wide = span | {"start": 0, "end": 8}
    truncated = span | {"end": 4}
    other = span | {"text_sha256": "different"}
    assert text_diagnostics([wide], [span], [truncated], [wide], [span], [span]) == {
        "text_evidence_in_rank": 1, "text_evidence_in_context": 0, "text_evidence_rank_lost": 0,
        "text_evidence_packed_lost": 1, "text_evidence_packed_gained": 0}
    assert text_diagnostics([other], [], [], [span], [span], [span])["text_evidence_packed_lost"] == 0


def test_resume_preserves_completed_questions_and_seals_after_reports(monkeypatch, tmp_path):
    storage(monkeypatch)
    items = select_jobs(("EXP-15",))["EXP-15"][:2]
    control, changed = items
    roots = SimpleNamespace(output=tmp_path, workers=1)
    runtime = SimpleNamespace(timings=Timings())
    dataset = [{"question_id": qid} for qid in ("q1", "q2", "q3")]
    meta = {r["question_id"]: dict(category="multi_hop_specific", component=r["question_id"]) for r in dataset}
    shared = {"metric_version": "synthetic"}
    controls = {(control.method, row["question_id"]): {"key": control.key, "question_id": row["question_id"]} for row in dataset}
    visited = []
    failed = True

    class Engine:
        def __init__(self, _runtime, gold, _version):
            self.qid = gold["question_id"]

        async def evaluate(self, item):
            visited.append(self.qid)
            if self.qid == "q2" and failed:
                raise KeyboardInterrupt
            return {"key": item.key, "question_id": self.qid}

        async def diagnostics(self, _name, _item, row):
            return row

    def report(folder, config, rows, *_args):
        assert len(rows) == 6 and config["experiment"] == "EXP-15"
        save_json(folder / "summary.json", {"synthetic": True})

    extension = SimpleNamespace(folder=runner.Workflow.folder, configuration=configuration, engine=Engine,
                                advance=lambda _: None, report=report)
    arguments = dict(args=roots, runtime=runtime, dataset=dataset, meta=meta, shared=shared,
                     guard=lambda: None, memory=lambda: {"run": 1}, controls_by_id=controls,
                     name="EXP-15", items=items, extension=extension)
    folder = tmp_path / EXPERIMENTS["EXP-15"].directory
    with ThreadPoolExecutor(1) as pool:
        with pytest.raises(KeyboardInterrupt):
            ofat.run_job(pool=pool, **arguments)
    assert (folder / "checkpoints" / f"{digest('q1')}.json").is_file()
    assert not (folder / "complete.json").exists()
    assert not any((folder / "checkpoints").glob("*.tmp"))
    failed = False
    with ThreadPoolExecutor(1) as pool:
        ofat.run_job(pool=pool, **arguments)
        ofat.run_job(pool=pool, **arguments)
    assert visited == ["q1", "q2", "q2", "q3"]
    assert sealed(folder / "complete.json")["question_configurations"] == 6
    assert changed.key in {r["key"] for r in sealed(folder / "checkpoints" / f"{digest('q3')}.json")["rows"]}


def test_resource_guard_stops_on_rss_or_disk(tmp_path, monkeypatch):
    guard = ResourceGuard(SimpleNamespace(output=tmp_path, min_free_gib=4), lambda: None)
    monkeypatch.setattr("run_comp_ret_004.shutil.disk_usage", lambda _: SimpleNamespace(free=0))
    with pytest.raises(OSError):
        guard()

    def memory_limit():
        raise MemoryError("rss")

    guard = ResourceGuard(SimpleNamespace(output=tmp_path, min_free_gib=4), memory_limit)
    with pytest.raises(MemoryError, match="rss"):
        guard()


def test_publication_filters_contexts_and_checks_completeness(tmp_path, monkeypatch):
    save = storage(monkeypatch)
    source, target = tmp_path / "source", tmp_path / "target"
    source.mkdir()
    original = {"schema": "test", "cache": "C:/Users/Example/cache"}
    save(source / "manifest.json", original)
    publication.publication_copy(source / "manifest.json", target / "manifest.json")
    assert sealed(target / "manifest.json") == {"schema": "test", "source_manifest_sha256": digest(original)}
    csv_file = source / "per_question_metrics.csv"
    csv_file.write_text('key,question_id,all_required_evidence,evidence_recall,measurement,context_key\n'
                        'p,q,1,1,{},local\n', encoding="utf-8")
    publication.validate_observations(csv_file, {"p"}, {"q"})
    with pytest.raises(ValueError, match="Неполные"):
        publication.validate_observations(csv_file, {"p"}, {"q", "q2"})
    publication.publication_copy(csv_file, target / csv_file.name)
    with (target / csv_file.name).open(encoding="utf-8-sig", newline="") as stream:
        assert "context_key" not in next(csv.DictReader(stream))
    with pytest.raises(ValueError):
        publication.verified_release(source)
    (source / "README.md").write_text("password: secret", encoding="utf-8")
    with pytest.raises(ValueError):
        publication.publication_copy(source / "README.md", target / "README.md")


def test_synthetic_publication_package_is_idempotent_and_checksummed(tmp_path, monkeypatch):
    source, target = tmp_path / "source", tmp_path / "bundle"
    source.mkdir()
    (source / "summary.csv").write_text("metric,value\nrecall,1\n", encoding="utf-8")
    (source / "private.env").write_text("PRIVATE_TOKEN=local", encoding="utf-8")
    completed = {"plan": {"questions": 1}}
    monkeypatch.setattr(publication, "verified_release", lambda _: ([Path("summary.csv")], completed, {"q"}))
    monkeypatch.setattr(publication, "select_jobs", lambda: {})
    package = publication.prepare_publication(source, target)
    assert set(package) == {"summary.csv", "README.md", "publication.json"}
    assert publication.prepare_publication(source, target) == package
    (target / "summary.csv").write_text("replaced", encoding="utf-8")
    with pytest.raises(ValueError, match="контрольных сумм"):
        publication.prepare_publication(source, target)
