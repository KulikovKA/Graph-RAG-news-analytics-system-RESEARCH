"""Регрессии совместимости и точных границ для восстановления Corpus500."""

import json
from pathlib import Path
import re
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from corpus500_catalog_history import history, load_catalog
from corpus500_relex import SpanBoundaries
from shared_concepts_v2_pipeline import CheckpointHistory, artifact_digest, load_checked, write_checked


class WhitespaceModel:
    model = object()

    def prepare_inputs(self, texts):
        batches = [list(re.finditer(r"\S+", text)) for text in texts]
        return tuple([[getattr(match, method)() for match in batch] for batch in batches]
                     for method in ("group", "start", "end"))


@pytest.mark.parametrize(("text", "spans", "expected"), [
    ("Cur-ZIF-8", [(4, 9)], ["Cur-", "ZIF-8"]),
    ("poly-Si/SiO2", [(5, 7), (8, 12)], ["poly-", "Si", "/", "SiO2"]),
    ("(TiO₂)-based", [(1, 5)], ["(", "TiO₂", ")-based"]),
    ("raw σ-phase", [(4, 11)], ["raw", "σ-phase"]),
    ("ABC-def/GHI", [(0, 7), (4, 11)], ["ABC-", "def", "/GHI"]),
])
def test_relations_preserve_nested_source_boundaries(text, spans, expected):
    offset = 19
    entities = [{"start": start + offset, "end": end + offset} for start, end in spans]
    original = [row.copy() for row in entities]
    model = WhitespaceModel()
    adapter = SpanBoundaries(model, entities, offset)
    assert adapter.model is model.model
    tokens, starts, ends = adapter.prepare_inputs([text])
    assert tokens == [expected]
    assert tokens[0] == [text[a:b] for a, b in zip(starts[0], ends[0], strict=True)]
    assert all(a in starts[0] and b in ends[0] for a, b in spans)
    assert entities == original


def test_disk_history_preserves_canonical_identity_and_recovers_segments(tmp_path):
    events = [dict(event_id=i, operation="append", reason="PRE_EC", value='escaped \\" [{}] Ω')
              for i in range(3100)]
    times = {str(i): i / 123 for i in range(0, 3100, 3)}
    state = dict(cc_counts={}, concepts=[{"documents": ["a"], "events": [12]}], edges=[["a", "b"]],
                 events=events, nesting_rejected=[])
    data = dict(event_seconds=times, fingerprints={}, generation="fixture", state=state)
    path = tmp_path / "catalog.json"
    write_checked(path, data)
    with history(tmp_path) as (rows, clock):
        restored = load_catalog(path, rows, clock)
        assert artifact_digest(restored) == artifact_digest(data)
        assert rows[123]["value"] == events[123]["value"]
        disk = tmp_path / "disk.json"
        write_checked(disk, restored)
        assert disk.read_bytes() == path.read_bytes()
        from types import SimpleNamespace
        checkpoint = CheckpointHistory(tmp_path / "checkpoint.json", "fixture", len(rows))
        rows.append({"event_id": 3100, "operation": "merge"})
        clock["3100"] = 0.1
        manifest = checkpoint.save(SimpleNamespace(events=rows, event_seconds=clock))
        assert manifest["initial"] == 3100
    with history(tmp_path) as store:
        load_catalog(path, *store)
        holder = {"history": manifest, "catalog": {}}
        CheckpointHistory(tmp_path / "checkpoint.json", "fixture").restore(holder, store)
        assert len(store[0]) == 3101 and store[1]["3100"] == 0.1
    path.write_bytes(path.read_bytes().replace(b"PRE_EC", b"INVALID", 1))
    with pytest.raises(ValueError, match="Corrupt checkpoint"):
        load_catalog(path)
