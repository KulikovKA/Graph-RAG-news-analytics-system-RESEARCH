from collections import Counter
from contextlib import contextmanager
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "scripts/calibration")]

from calibration import comp_ret_010c as study  # noqa: E402
from calibration.comp_ret_010c import decision, technical  # noqa: E402
from calibration.comp_ret_010c_report import build_report, paired  # noqa: E402


def original(text, status="FAIL", finish="stop"):
    return dict(status=status, translated_en=text.strip() if status == "PASS" else None,
                attempts=[dict(raw_translation=text, finish_reason=finish, api_seconds=.25,
                               validation=dict(reason=status))])


def test_v1_and_raw_candidate():
    item = original("How does BRCA2 change by 60 mg? Another sentence.")
    assert not decision("C0", item)["accepted"]
    assert decision("C1", item)["text"] == item["attempts"][0]["raw_translation"]
    assert decision("C2", item)["accepted"]


def test_technical_failures():
    assert technical(original("")["attempts"][0]) == "EMPTY_OR_INVALID"
    assert technical(original("Incomplete", finish="length")["attempts"][0]) == "INCOMPLETE"
    assert technical(original("<think> text")["attempts"][0]) == "SPECIAL_TOKENS"
    assert technical(original("Это полностью русский текст вопроса")["attempts"][0]) == "OFF_TARGET"
    assert technical(original("What happens to H₂O and β-cells")["attempts"][0]) is None


def test_v1_acceptance():
    row = original(" One sentence. Second sentence  ", "PASS")
    assert all(decision(mode, row)["accepted"] for mode in ("C0", "C1", "C2"))
    assert decision("C0", row)["text"] == row["translated_en"]
    assert decision("C1", row)["text"] != row["translated_en"]


@pytest.mark.parametrize("text", ["ΔG = −RT ln K", "H₂O + CO₂ → H₂CO₃", "BRCA2 и TP53 interact. Compare β-cells"])
def test_technical_pass_with_missing_metadata(text):
    row = original(text)
    del row["attempts"][0]["finish_reason"]
    assert decision("C2", row)["text"] == text


@pytest.mark.parametrize("text", [None, [], "", "  "])
def test_no_validator_requires_nonblank_string(text):
    assert not decision("C1", original(text))["accepted"]
    assert not decision("C1", {"status": "FAIL", "attempts": []})["accepted"]


def test_structural_errors_are_only_c2_blocks():
    for text in ("Translation: English text", "```\nEnglish text\n```", "English\x00text"):
        assert decision("C1", original(text))["accepted"]
        assert decision("C2", original(text))["reason"] == "INVALID_STRUCTURE"


class Profile:
    def __init__(self, method):
        self.method = self.key = method

    def record(self):
        return {"method": self.method, "top_k": 5}


@pytest.fixture
def protocol(monkeypatch, tmp_path):
    profiles = tuple(map(Profile, ("bm25", "dense", "hybrid", "graph", "hybrid_graph", "full_hybrid_graph")))
    translations = {("q0", "A0"): original("English question", "PASS"),
                    ("q1", "A0"): original(" A result. −2μg β2  ")}
    meta = {qid: dict(category="multi_hop_2", component=qid, split="HOLDOUT") for qid, _ in translations}
    baseline, search = {}, {}
    for (qid, mode), old in translations.items():
        for profile in profiles:
            text = old["translated_en"]
            metrics = {k: float(text is not None) for k in study.ret.QUALITY}
            row = dict(metrics, question_id=qid, mode=mode, method=profile.method, profile_key=profile.key,
                       accepted=text is not None, retrieval_input_sha256=study.p.digest(text) if text else None,
                       status="ok" if text else "translation_failed", retrieval_with_packing_seconds=.1 if text else None)
            baseline[qid, mode, profile.method] = row
            # Похожий текст в архиве имеет другую метрику и не должен использоваться.
            archived = text or old["attempts"][0]["raw_translation"].strip()
            search[study.history.key_for(qid, archived, profile)] = row if text else dict(
                row, status="ok", accepted=True, retrieval_input_sha256=study.p.digest(archived),
            )
    archive = SimpleNamespace(profiles=profiles, translations=translations, meta=meta, baseline=baseline, search=search,
                              pairs=[dict(question_id=q) for q in meta], provenance=dict(evaluator_version="mock"),
                              manifest=dict(config=dict(statistics=dict(seed=42, draws=100)), models={}, transport={}))
    output = tmp_path / "synthetic"
    monkeypatch.setattr(study.ofat_runner, "paths", lambda _: None)
    monkeypatch.setattr(study.previous, "frozen_preflight", lambda _: None)
    monkeypatch.setattr(study.history, "load", lambda _: archive)
    monkeypatch.setattr(study, "load_010b", lambda _: "synthetic-010b")
    monkeypatch.setattr(study, "evidence_steps", lambda *_: [])
    calls = Counter()
    runtime_entries = []

    @contextmanager
    def runtime(*_):
        runtime_entries.append(True)
        yield SimpleNamespace(dataset=archive.pairs), "mock", lambda: None, lambda: {"run": 12345}

    class Engine:
        def __init__(self, runtime, gold, version):
            self.gold = gold

        async def evaluate(self, profile):
            calls[self.gold["question"], profile.method] += 1
            metrics = {k: 1.0 for k in study.ret.QUALITY}
            return dict(metrics=dict(metrics, retrieval_with_packing_seconds=.2), timing={})

    monkeypatch.setattr(study.ret, "runtime_context", runtime)
    monkeypatch.setattr(study, "QuestionRun", Engine)
    return output, archive, calls, runtime_entries


def test_published_archive_excludes_blocked(protocol):
    _, archive, _, _ = protocol
    indexed, baseline = study.history.index_saved_search(archive.profiles, archive.translations, archive.baseline.values())
    assert len(indexed) == 6
    assert len(baseline) == 12
    assert all(key[0] == "q0" for key in indexed)
    assert study.plan(archive)["unique_missing_profile_keys"] == 6


def test_cli_dry_run_and_preflight(protocol, capsys):
    output, _, calls, entries = protocol
    args = ["--output", str(output)]
    assert study.main([*args, "--dry-run"]) == 0
    expected = json.loads(capsys.readouterr().out)["expected"]
    assert expected == dict(questions=2, original_translations=2, v1_rejected=1, logical_observations=36,
                            archived_observations=18, blocked_observations=6, unique_missing_profile_keys=6, generations=0)
    assert study.main([*args, "--dry-run", "--max-rss-gib", "25"]) == 1
    assert not output.exists()
    assert not calls and not entries
    with pytest.raises(SystemExit) as exc:
        study.main([*args, "--phase", "generation"])
    assert exc.value.code == 2


def test_mock_resume_and_publication(protocol, monkeypatch):
    output, archive, calls, entries = protocol
    args = ["--output", str(output), "--workers", "1"]
    original_put = study.p.Checkpoints.put

    def interrupt_after_last_search(self, kind, key, row):
        original_put(self, kind, key, row)
        if kind == "search" and len(calls) == 6:
            raise KeyboardInterrupt

    monkeypatch.setattr(study.p.Checkpoints, "put", interrupt_after_last_search)
    assert study.main(args) == 130
    assert not (output / "complete.json").exists()
    assert len(calls) == 6

    monkeypatch.setattr(study.p.Checkpoints, "put", original_put)
    assert study.main(args) == 0
    assert study.main(args) == 0
    assert len(entries) == 1
    assert calls == {(archive.translations["q1", "A0"]["attempts"][0]["raw_translation"], p.method): 1
                     for p in archive.profiles}
    result = json.loads((output / "results.json").read_bytes())
    assert result["summary"]["retrieval_by_origin"] == dict(archive=18, blocked=6, evaluated=6, checkpoint=6)
    assert result["summary"]["peak_rss_bytes"] == 12345
    primary = {r["mode"]: r for r in result["retrieval"]
               if (r["split"], r["hop"], r["method"]) == ("HOLDOUT", "multi_hop", "mean_six")}
    assert primary["C0"]["all_required_evidence"] == .5
    assert primary["C0"]["are_conditional_on_accepted"] == 1
    assert primary["C0"]["end_to_end_n"] == 6
    assert primary["C0"]["mean_end_to_end_stage_sum_seconds"] == .35
    assert primary["C1"]["all_required_evidence"] == 1
    assert primary["C1"]["end_to_end_n"] == 12
    admission = next(r for r in result["admission"] if all(r[k] == v for k, v in
                     dict(split="HOLDOUT", hop="multi_hop", method="mean_six", mode="C1").items()))
    assert admission["admission_gain_pp"] == admission["delta_pp"] == 50
    assert admission["recovered_questions"] == 1
    assert admission["recovered_observations"] == 6
    primary_pairs = [r for r in result["paired"] if r["primary"]]
    assert len(primary_pairs) == 6
    first = primary_pairs[0]
    assert (first["n"], first["components"], first["effect_pp"]) == (2, 2, 50)
    assert first["ci_low_pp"] <= first["effect_pp"] <= first["ci_high_pp"]
    assert first["p_value"] <= first["p_holm"] <= 1
    with (output / "rejected_candidates.csv").open(encoding="utf-8-sig", newline="") as stream:
        [rejected] = list(csv.DictReader(stream))
    assert rejected["question_id"] == "q1"
    assert all(rejected[f"C2_{p.method}_all_required_evidence"] == "1.0" for p in archive.profiles)
    for ext in ("png", "svg", "pdf"):
        assert len(list((output / "plots").glob(f"*.{ext}"))) == 12
    report_manifest = json.loads((output / "report_manifest.json").read_bytes())
    assert all(study.p.file_hash(output / path) == sha for path, sha in report_manifest["files_sha256"].items())
    assert "ретроспективный HOLDOUT" in (output / "README.md").read_text(encoding="utf-8")
    (output / "results.json").write_text("{}", encoding="utf-8")
    assert study.main(args) == 1


def test_incomplete_report_is_rejected(protocol):
    output, archive, _, _ = protocol
    with pytest.raises(ValueError, match="Некорректное наблюдение"):
        build_report(output, archive, study.p.Checkpoints(output, "mock"), {}, {})


def test_paired_statistics_cluster_questions_by_shared_source(protocol):
    _, archive, _, _ = protocol
    archive.meta["q2"] = dict(archive.meta["q0"])
    rows = [dict(question_id=qid, mode=mode, method=profile.method,
                 all_required_evidence=int(qid in {"q0", "q2"} and mode != "C0"))
            for qid in archive.meta for mode in study.MODES for profile in archive.profiles]
    primary = [r for r in paired(rows, archive, dict(seed=42, draws=100)) if r["primary"]]
    assert len(primary) == 6
    assert primary[0]["n"] == 3
    assert primary[0]["components"] == 2
    assert primary[0]["effect_pp"] == pytest.approx(100 * 2 / 3)
    assert primary[0]["p_value"] == 1
