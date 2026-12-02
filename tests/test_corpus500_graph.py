"""Синтетические проверки изоляции и восстановления; не метрики качества корпуса."""

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import corpus_graph_v2 as v2
import corpus_graph_v2_neo4j as db
import research_corpus500_graph as runner
from test_corpus_graph_v2 import MemoryNeo4j, Result, sources
from shared_concepts_v2_pipeline import load_checked, write_checked
from test_research_corpus_increment import work, documents
from cgraph.ner_v2.io import write_jsonl


class ScopedMemory(MemoryNeo4j):
    def run(self, query, **kwargs):
        ns = kwargs.get("ns")
        if query.startswith("CREATE INDEX"):
            return Result([])
        if query.startswith("MATCH (n {namespace:$ns}) RETURN labels"):
            return Result(dict(labels=[k], count=n) for k, n in Counter(
                row["label"] for row in self.nodes.values() if row["properties"]["namespace"] == ns).items())
        if query.startswith("MATCH ()-[r {namespace:$ns}]->() RETURN type"):
            return Result(dict(kind=k, count=n) for k, n in Counter(
                row["type"] for row in self.edges.values() if row["properties"]["namespace"] == ns).items())
        return super().run(query, **kwargs)


@pytest.mark.parametrize("names", [
    ("corpus500_random", "corpus500_balanced"),
    ("corpus500_paired_abstract", "corpus500_paired_fulltext"),
])
def test_two_namespaces_two_generations_and_commit_crash_replay(tmp_path, monkeypatch, names):
    server = ScopedMemory()
    protected = dict(label="ScientificWork", properties={"namespace": "corpus200", "key": "untouched"})
    server.nodes["untouched"] = deepcopy(protected)
    options = dict(threads=1, max_seconds=30, max_rss=2**30, checkpoint_every=1)
    parent = None
    original_write = v2.write_checked
    for namespace in names:
        output = tmp_path / namespace
        for batch, keys in enumerate(("a", "ab"), 1):
            marker = runner.current(output)
            plan = dict(base_generation=marker and marker["generation"], input_sha256={"fixture": str(batch)})
            monkeypatch.setattr(v2, "delta_identity", lambda _, plan=plan: plan)
            original_sources = sources(keys)
            for doc in original_sources.source["documents"].values():
                doc["text_sha256"] = "fixture"
            monkeypatch.setattr(v2, "delta_inputs", lambda *_, data=original_sources: data)
            prefix = [(f"doc-{k}", "fixture") for k in keys]
            kwargs = dict(delta=tmp_path / "delta", corpus200_order=prefix, namespace=namespace)
            if batch == 2:
                def interrupt(path, value):
                    if path.name == "CURRENT.json":
                        raise InterruptedError("after commit")
                    original_write(path, value)
                monkeypatch.setattr(v2, "write_checked", interrupt)
                with pytest.raises(InterruptedError):
                    v2.run_graph(server, db.CORPUS200_TARGET, output, v2.approved_config(), options, **kwargs)
                monkeypatch.setattr(v2, "write_checked", original_write)
                writes = server.writes
            result = v2.run_graph(server, db.CORPUS200_TARGET, output, v2.approved_config(), options, **kwargs)
            if batch == 2:
                assert result["mutations"] == 0 and server.writes == writes
            assert result["counts"]["nodes"]["RELEXDocument"] == batch
            assert result["readback"]["cross_namespace"] == 0
        if parent is not None:
            assert {k: v for k, v in server.nodes.items() if v["properties"]["namespace"] == names[0]} == parent
        parent = {k: deepcopy(v) for k, v in server.nodes.items() if v["properties"]["namespace"] == namespace}
    assert server.nodes["untouched"] == protected
    payload = v2.saved_payload(output / "generations" / runner.current(output)["request"])
    with pytest.raises(ValueError, match="namespace differs"):
        db.publish_append(server, "neo4j", None, payload, namespace=names[0])


def test_batch_stage_resume_order_policy_and_failure_status(tmp_path, monkeypatch):
    server = ScopedMemory()
    policy, options = {"test": "fixture"}, {"threads": 1}
    docs = [{"document_id": "doc-a"}, {"document_id": "doc-b"}]
    monkeypatch.setattr(runner.increment.upstream, "configure", lambda _: {})
    calls = []
    def extraction(folder, parent, documents, config, workers, report, *, phase):
        calls.append((phase, documents[0]["document_id"]))
        if phase == "re" and len(calls) == 2:
            raise InterruptedError("fixture failure")
    monkeypatch.setattr(runner.increment, "prepare_delta", extraction)
    def phase(name, p=policy):
        return runner.batch_phase(tmp_path, "corpus500_random", docs, 1, 1, name, p,
                                  options, connect=lambda _: server)
    with pytest.raises(ValueError, match="sequentially"):
        phase("re")
    phase("ner")
    phase("ner")
    assert calls == [("ner", "doc-a")]
    with pytest.raises(InterruptedError):
        phase("re")
    assert load_checked(tmp_path / "batch-01/progress.json")["status"] == "failed"
    phase("re")
    assert load_checked(tmp_path / "batch-01/stages.json")["completed"] == ["ner", "re"]
    with pytest.raises(ValueError, match="configuration changed"):
        phase("er", {"test": "changed"})


def test_scope_and_pending_request_are_distinct(tmp_path):
    target = db.CORPUS200_TARGET
    assert v2.graph_request(target, {}) != v2.graph_request(target, {}, "corpus500_random")
    assert v2.graph_request(target, {}, "corpus500_random") != v2.graph_request(target, {}, "corpus500_balanced")
    with pytest.raises(ValueError, match="namespace requires"):
        v2.run_graph(None, target, tmp_path, v2.approved_config(), {}, namespace="corpus500_random")


def test_historical_corpus200_allows_only_corpus500_neighbors():
    server = ScopedMemory()
    server.nodes["old"] = dict(label="RELEXDocument", properties=dict(namespace=v2.NAMESPACE, key="old"))
    server.nodes["new"] = dict(label="RELEXDocument", properties=dict(namespace="corpus500_random", key="new"))
    assert db.isolated(server) == dict(nodes={"RELEXDocument": 1}, relationships={})
    server.nodes["foreign"] = dict(label="RELEXDocument", properties=dict(namespace="other", key="foreign"))
    with pytest.raises(ValueError, match="empty outside"):
        db.isolated(server)


def test_progress_is_newline_delimited_with_known_total(capsys):
    from corpus500_progress import TaskTqdm
    with TaskTqdm(total=2, desc="NER", unit="doc") as progress:
        progress.update(2)
    text = capsys.readouterr().out
    assert "NER: 100% 2/2" in text and "<" in text and "doc/s" in text
    assert "\r" not in text and "\x1b" not in text


def test_snapshot_rejects_hash_changes_duplicate_ids_and_overlap(tmp_path, monkeypatch):
    pin_path = tmp_path / "pin.json"
    monkeypatch.setattr(runner, "PIN", pin_path)
    monkeypatch.setattr(runner.increment, "corpus200_documents", lambda: list(documents(
        work("W9999", "Baseline", "protected archived corpus")).values()))
    groups = {}
    for kind, name, start in (("random", "Corpus500-Random", 1), ("balanced", "Corpus500-Balanced", 1001)):
        folder = tmp_path / "frozen" / name
        folder.mkdir(parents=True)
        rows = [next(iter(documents(work(f"W{i}", f"Title {i}", f"distinct article {i}")).values()))
                for i in range(start, start + 500)]
        groups[kind] = (folder, name, rows)

    def publish_fixture():
        pin = dict(run="frozen")
        for kind, (folder, name, rows) in groups.items():
            write_jsonl(folder / "documents.jsonl", rows)
            manifest = dict(corpus=name, count=500,
                            files_sha256={"documents.jsonl": runner.increment.upstream.sha(folder / "documents.jsonl")})
            (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            pin[kind] = dict(manifest_sha256=runner.increment.upstream.sha(folder / "manifest.json"))
        pin_path.write_text(json.dumps(pin), encoding="utf-8")

    publish_fixture()
    assert len(runner.snapshot("random", tmp_path)[0]) == 500
    path = groups["random"][0] / "documents.jsonl"
    path.write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError, match="snapshot changed"):
        runner.snapshot("random", tmp_path)
    groups["random"][2][1] = groups["random"][2][0]
    publish_fixture()
    with pytest.raises(ValueError):
        runner.snapshot("random", tmp_path)
    groups["random"][2][1] = groups["balanced"][2][0]
    publish_fixture()
    with pytest.raises(ValueError, match="overlap"):
        runner.snapshot("random", tmp_path)


def test_stage_launcher_uses_fresh_process_and_skips_completed_stages(tmp_path, monkeypatch):
    import research_corpus500_launch as launcher
    monkeypatch.setattr(launcher.sys, "argv", ["launcher", "--corpus", "random", "--smoke", "fixture"])
    commands = []
    folder = tmp_path / "batch-01"
    folder.mkdir()
    def invoke(command, **kwargs):
        commands.append((command, kwargs))
        write_checked(tmp_path / f"batch-{int(command[-1]):02}" / "progress.json", {"status": "running"})
    monkeypatch.setattr(launcher.subprocess, "run", invoke)
    for batch in (1, 2):
        (tmp_path / f"batch-{batch:02}").mkdir(exist_ok=True)
        launcher.phase_subprocess(tmp_path, "corpus500_random", [], batch, 1, "embeddings", {}, {})
    assert len(commands) == 2
    assert all(command[0:2] == [sys.executable, "-u"] for command, _ in commands)
    assert commands[0][0][-4:] == ["--phase-worker", "embeddings", "--batch", "1"]
    assert commands[1][0][-1] == "2"
    assert all(kwargs["check"] and "CORPUS500_PHASE_PARENT" in kwargs["env"] for _, kwargs in commands)
    write_checked(folder / "stages.json", dict(policy={}, completed=["ner", "re"]))
    launcher.phase_subprocess(tmp_path, "corpus500_random", [], 1, 1, "ner", {}, {})
    assert len(commands) == 2
