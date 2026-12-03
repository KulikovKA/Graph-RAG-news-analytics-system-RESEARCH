import json
from pathlib import Path
import sqlite3
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from corpus200_calibration import (CachedQueryEncoder, Config, evaluate_phase, factual_documents, linking_stage,
                                   sweep, verify_sources)
from corpus200_calibration_data import CATEGORIES, checkpoint_rows, digest, family, sample, seal, test_pool as eligible_pool, unseal
from corpus200_calibration_report import metrics, report


BASELINE = Config(.85, None, .5, 10, 32, 5, 200, 50, 1000, 5, "C")


def questions(families=13):
    for category in CATEGORIES:
        for n in range(families):
            key = f"{category}-{n}"
            docs = ["a"] if category == CATEGORIES[0] else ["a", "b"]
            yield dict(question_id=key, original_question_id=None, variant="original", question=key,
                       question_type=category, document_ids=docs)
            yield dict(question_id=key + "-p", original_question_id=key, variant="paraphrase", question=key + "-p",
                       question_type=category, document_ids=docs)


def test_family_isolation_and_frozen_snapshot(tmp_path):
    rows = list(questions())
    chosen = sample(rows, 12)
    assert chosen == sample(list(reversed(rows)), 12)
    roots = list(map(family, chosen))
    assert len(set(roots)) == 36
    new_variant = dict(rows[0], original_question_id=roots[0])
    assert len(eligible_pool([*rows, new_variant], [{"excluded_families": roots}])) == 6
    with pytest.raises(ValueError, match="eligible families"):
        sample(rows, 2, roots)
    path = tmp_path / "snapshot.json"
    seal(path, chosen)
    with pytest.raises(FileExistsError):
        seal(path, [])
    assert unseal(path) == chosen
    path.write_bytes(path.read_bytes().replace(b"original", b"changed", 1))
    with pytest.raises(ValueError, match="SHA-256"):
        unseal(path)


def test_read_checkpoint_observes_committed_wal(tmp_path):
    path = tmp_path / "live.sqlite3"
    row = next(questions())
    key = row["question_id"]
    with sqlite3.connect(path) as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("CREATE TABLE records(kind, id, value)")
        writer.executemany("INSERT INTO records VALUES (?,?,?)", [
            ("question", key, json.dumps(row)), ("question_provenance", key, "{}")])
        writer.commit()
        before = {item.name: item.read_bytes() for item in (path, tmp_path / "live.sqlite3-wal")}
        writer.execute("INSERT INTO records VALUES ('question', 'uncommitted', '{}')")
        assert checkpoint_rows(path) == ([row], {key: {}}, {})
        assert before == {name: (tmp_path / name).read_bytes() for name in before}
        writer.rollback()
    writer.close()


def test_final_has_90_separate_families():
    rows = list(questions(families=50))
    preliminary = set(map(family, sample(rows, 12)))
    final = set(map(family, sample(rows, 30, preliminary)))
    assert len(final) == 90
    assert preliminary.isdisjoint(final)
    eligible = eligible_pool(rows, [{"excluded_families": preliminary}, {"excluded_families": final}])
    assert len(eligible) == 48
    assert not (final | preliminary).intersection(map(family, eligible))


def test_embeddings_are_reused_across_resume(tmp_path):
    from types import SimpleNamespace

    loaded = []

    def encode(texts):
        loaded.append(texts)
        return SimpleNamespace(tolist=lambda: [[1.0, 0.0]])

    encoder = SimpleNamespace(encode=encode)
    query = ["sample"]
    cached = CachedQueryEncoder(encoder, tmp_path)
    assert cached.encode(query) == cached.encode(query) == CachedQueryEncoder(encoder, tmp_path).encode(query)
    assert loaded == [query]


def test_binary_document_metrics():
    values = metrics(["wrong", "a", "a", "b"], ["a", "b"], 3)
    assert values == pytest.approx(dict(precision=2 / 3, recall=1, hit_rate=1, mrr=.5,
                                       ndcg=.6934264036, all_sources=1))
    assert metrics(["a"], ["a", "b"], 3)["all_sources"] == 0
    assert metrics([], ["a"], 5) == dict.fromkeys(("precision", "recall", "hit_rate", "mrr", "ndcg"), 0) | {
        "all_sources": None}
    windows = [dict(document_id="bad", status="invalid"), dict(document_id="a", status="valid")]
    path = dict(evidence=dict(edges=[dict(source_relations=[{"windows": windows}])]))
    assert factual_documents({"paths": [path, path]}, 5) == ["a"]


def test_offsets_require_exact_unicode_source():
    row = next(questions()) | {"contexts": [dict(document_id="a", start=1, end=4, text="βé🟢", text_sha256="hash")],
                               "evidence": [dict(document_id="a", start=2, end=4, quote="é🟢")]}
    docs = {"a": dict(text="aβé🟢", text_sha256="hash")}
    verify_sources([row], docs)
    row["evidence"][0]["start"] = 1
    with pytest.raises(ValueError, match="Gold offsets"):
        verify_sources([row], docs)


def test_staged_sweep_uses_shortlists():
    phases = []

    def evaluate(configs, label):
        phases.append((label, configs))
        return configs

    sweep("preliminary", BASELINE, evaluate)
    assert phases[0] == ("EL", linking_stage(BASELINE))
    assert len(phases) == 7
    assert all(len(configs) <= 9 for label, configs in phases if label.startswith("Interactions"))
    assert any(config.max_seeds != 32 and config.k != 5 for config in phases[3][1])


def test_resume_and_report(tmp_path):
    rows = [next(row for row in questions() if row["question_type"] == category) for category in CATEGORIES]
    calls = []

    def measure(text, config):
        calls.append(text)
        if len(calls) == 2:
            raise RuntimeError("interrupted")
        return dict(documents=["a"], latency_seconds=.1, peak_rss=42, nodes=3, edges=2, candidates=1)

    with pytest.raises(RuntimeError, match="interrupted"):
        evaluate_phase(tmp_path / "checkpoints", [BASELINE], rows, measure, "test")
    assert evaluate_phase(tmp_path / "checkpoints", [BASELINE], rows, measure, "resume") == [BASELINE]
    assert calls == [rows[0]["question"], rows[1]["question"], rows[1]["question"], rows[2]["question"]]
    from dataclasses import asdict

    manifest = dict(mode="smoke", baseline=BASELINE.id, questions=[row["question_id"] for row in rows])
    seal(tmp_path / "manifest.json", manifest)
    seal(tmp_path / "complete.json", dict(manifest_sha256=digest(manifest), configurations={BASELINE.id: asdict(BASELINE)}))
    summaries = report(tmp_path)
    assert len(summaries) == 4
    assert summaries[0]["recall"] == pytest.approx(2 / 3)
    assert all((tmp_path / filename).stat().st_size > 0 for filename in
               ("results.json", "results.csv", "REPORT.md", "parameters.png"))
