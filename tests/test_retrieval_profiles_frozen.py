import hashlib
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from calibration import comp_ret_006 as historical
from calibration import retrieval_profiles as frozen
from calibration.ofat_plan import digest


def test_frozen_registry_matches_original_profiles_exactly():
    selection, original = historical.load_selection()
    registry = json.loads(frozen.REGISTRY.read_bytes())
    assert frozen.load_frozen_profiles() == original
    assert registry["profiles"] == selection["profiles"]
    assert registry["models"] == selection["models"]
    assert registry["versions"] == selection["versions"]
    assert registry["provenance"] == selection["provenance"]
    assert registry["status"] == "FROZEN"
    assert registry["approval"]["approved_by"] == "user"
    assert registry["approval"]["calibration_closed"]
    assert registry["selection_snapshot"]["canonical_sha256"] == digest(selection)
    assert registry["selection_snapshot"]["file_sha256"] == hashlib.sha256(historical.LOCK.read_bytes()).hexdigest()
    for rationale in registry["selection_rationale"].values():
        assert any("А" <= char <= "я" for char in rationale)
        assert "?" not in rationale


def test_frozen_registry_has_published_sources_and_results():
    registry = json.loads(frozen.REGISTRY.read_bytes())
    assert {stage: run["commit"] for stage, run in registry["evidence"].items()} == {
        "COMP-RET-004": "0b0852de7fbe22888f21d44097581b4104220fe9",
        "COMP-RET-005": "c29cc6aba0ee2817b9bd41475966358b43d03a1d",
        "COMP-RET-006": "3858456ef34b8d3d085f97e67edfc64c5a41f2ec",
    }
    for run in registry["evidence"].values():
        for file, checksum in run["files_sha256"].items():
            assert hashlib.sha256((frozen.ROOT / file).read_bytes()).hexdigest() == checksum
    study = registry["final_validation"]
    source = frozen.ROOT / registry["evidence"]["COMP-RET-006"]["report"]
    summary = json.loads(source.with_name("summary.json").read_bytes())
    assert study["multi_hop_questions"] == 240
    assert study["bootstrap"] == summary["bootstrap"]
    assert registry["independent_holdout"] == summary["independent_holdout"] is False
    for method, result in study["results"].items():
        records = {row["control"]: row for row in summary["aggregates"]
                   if row["method"] == method and row["metric"] == "all_required_evidence"
                   and row["group"] == "multi_hop"}
        assert result["baseline_are"] == records[True]["mean"]
        assert result["selected_are"] == records[False]["mean"]
        assert result["paired_delta_ci_95"] == [records[False]["delta_low"], records[False]["delta_high"]]


def test_frozen_loader_rejects_an_implicit_default(tmp_path):
    registry = json.loads(frozen.REGISTRY.read_bytes())
    registry["profiles"][0]["parameters"].pop("top_k")
    registry["selection_snapshot"]["profiles_sha256"] = digest(registry["profiles"])
    path = tmp_path / "registry.json"
    path.write_text(json.dumps(registry), encoding="utf-8")
    with pytest.raises(ValueError, match="все параметры должны быть заданы явно"):
        frozen.load_frozen_profiles(path)


def test_frozen_loader_rejects_parameter_change(tmp_path):
    registry = json.loads(frozen.REGISTRY.read_bytes())
    registry["profiles"][0]["parameters"]["budget"] = 4096
    path = tmp_path / "registry.json"
    path.write_text(json.dumps(registry), encoding="utf-8")
    with pytest.raises(ValueError, match="Хеш утверждённых параметров"):
        frozen.load_frozen_profiles(path)
