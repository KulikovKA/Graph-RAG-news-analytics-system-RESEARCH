import asyncio
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "scripts/calibration")]

from calibration import comp_ret_010_protocol as p  # noqa: E402
from calibration import comp_ret_010b as cli  # noqa: E402
from calibration import comp_ret_010b_archive as history  # noqa: E402
from calibration import comp_ret_010b_audit as review  # noqa: E402
from calibration import comp_ret_010b_policy as policy  # noqa: E402
from calibration import comp_ret_010b_report as reporting  # noqa: E402
from calibration.comp_ret_010_retrieval import QUALITY  # noqa: E402
from calibration.comp_ret_010_translation import Terminology, request_key  # noqa: E402
from calibration.comp_ret_010_validator import Validator  # noqa: E402
from calibration.ofat_report import write_csv  # noqa: E402


@pytest.fixture
def config():
    return json.loads(p.CONFIG.read_bytes())


def outcome(status, *, hints=(), rule="NUMERIC_VALUE_OR_RANGE"):
    return dict(status=status, issues=[] if status == "PASS" else [
        dict(rule=rule, severity="critical" if status == "FAIL" else "review", source=[], target=[], hints=list(hints))
    ], checks={"numeric": status == "PASS"}, reason=status, validator_version="fixture", validator_config_sha256="fixture")


def attempt(text, status, *, hints=(), source="comp-ret-009"):
    return dict(raw_translation=text, validation=outcome(status, hints=hints), request_id=p.digest(text),
                api_seconds=2.0, finish_reason="stop", source=source, input_tokens=8, output_tokens=4,
                peak_rss_bytes=1024**3)


@pytest.mark.parametrize(("mode", "v1", "v2", "repair", "expected"), [
    ("P0", "PASS", "PASS", False, "ALLOW"),
    ("P0", "FAIL", "FAIL", False, "BLOCK"),
    ("P1", "PASS", "PASS", False, "ALLOW"),
    ("P1", "PASS", "REVIEW", True, "BLOCK"),
    ("P1", "PASS", "FAIL", True, "BLOCK"),
    ("P2", "FAIL", "REVIEW", True, "ALLOW_WITH_WARNINGS"),
    ("P2", "PASS", "FAIL", True, "BLOCK"),
    ("P3", "PASS", "REVIEW", True, "ALLOW_WITH_WARNINGS"),
    ("P3", "PASS", "FAIL", True, "RETRY"),
    ("P3", "PASS", "FAIL", False, "BLOCK"),
    ("P4", "PASS", "FAIL", True, "ALLOW_WITH_WARNINGS"),
    ("P4", "FAIL", "PASS", True, "BLOCK"),
    ("P5", "PASS", "REVIEW", True, "RETRY"),
    ("P5", "PASS", "REVIEW", False, "ALLOW_WITH_WARNINGS"),
    ("P5", "PASS", "FAIL", True, "RETRY"),
    ("P5", "PASS", "FAIL", False, "BLOCK"),
    ("P6", "PASS", "REVIEW", True, "ALLOW_WITH_WARNINGS"),
])
def test_policies(mode, v1, v2, repair, expected):
    evidence = outcome(v2)
    action = policy.admission(mode, evidence, v1=v1, correction="prompt" if repair else None)
    assert action["action"] == expected and evidence["status"] == v2
    assert action["reason"] and action["policy_version"] == policy.VERSION
    if expected == "RETRY":
        assert policy.admission(mode, evidence, v1=v1, correction="prompt", attempted=True)["action"] != "RETRY"


def test_choice_is_deterministic_and_preserves_review():
    first = attempt("How?", "REVIEW")
    worse = attempt("What?", "FAIL")
    tied = attempt("Why?", "REVIEW")
    better = attempt("Which?", "PASS")
    assert policy.choose(first, worse) is first
    assert policy.choose(first, tied) is first
    assert policy.choose(first, better) is better
    choice = cli.finish_policy("q", "P5", first, "FAIL", dict(action="RETRY"), worse,
                               elapsed=0, validation_seconds=None)
    assert choice["admission"]["action"] == "ALLOW_WITH_WARNINGS"
    assert choice["validation"]["status"] == "REVIEW" and choice["translated_en"] == "How?"
    assert choice["api_seconds"] == 4 and len(choice["attempts"]) == 2
    assert choice["retry_overhead_seconds"] == 2


@pytest.mark.parametrize(("source", "text", "rule"), [
    ("Как измерили совместную ферментацию?", "How was co-fermentation measured?", "SCIENTIFIC_TERM"),
    ("Как изменилась доза между 30 днями и годом?", "How did the dose change between 30 days and a year?",
     "UNIT_OR_PERCENT"),
    ("Каков результат 20-дневной оценки?", "What was the result of the 20-day evaluation?", "UNIT_OR_PERCENT"),
    ("Где результаты двухэтапной проверки с тремя каналами?", "Where are the results of a two-stage check with three channels?",
     "NUMERIC_VALUE_OR_RANGE"),
    ("Измерение выполнено прибором. Как его проверили?", "The measurement used a device. How was it verified?",
     "EXTRA_SENTENCE"),
    ("Как это удалось благодаря тому, что сигнал присутствовал?", "How was this possible because the signal was present?",
     "ADDED_EXPLANATION"),
])
def test_v21_regressions(config, source, text, rule):
    v2, v21 = (factory(config["validator"]) for factory in (Validator, policy.ValidatorV21))
    archived = v2.validate(source, text)
    assert rule in {issue["rule"] for issue in archived["issues"]}, archived
    result = v21.validate(source, text)
    assert result["status"] == "PASS", result
    assert result["validator_version"] == "V2.1.0"
    assert result["validator_config_sha256"] != archived["validator_config_sha256"]
    assert v2.validate(source, text) == archived


@pytest.mark.parametrize(("source", "text", "status"), [
    ("Каков результат 20-дневной оценки?", "What was the result of the 25-day evaluation?", "FAIL"),
    ("Что обнаружили с Co?", "What was found with co-fermentation?", "FAIL"),
    ("Что измерили без BRCA1?", "What was measured with BRCA2?", "FAIL"),
    ("Как измеряли?", "How was it measured? Was it validated?", "REVIEW"),
])
def test_v21_preserves_conflicting_constraints(config, source, text, status):
    assert policy.ValidatorV21(config["validator"]).validate(source, text)["status"] == status


@pytest.mark.parametrize("target", ("How was BRCA1.2 measured?", "How was BRCA1+ measured?"))
def test_v21_protects_identifier_suffixes(config, target):
    source = "Как измеряли BRCA1?"
    assert Validator(config["validator"]).validate(source, target)["status"] == "PASS"
    result = policy.ValidatorV21(config["validator"]).validate(source, target)
    assert result["status"] == "FAIL" and result["issues"][0]["rule"] == "SCIENTIFIC_TERM"


def test_v21_preserves_offsets_and_fragments(config):
    validator = policy.ValidatorV21(config["validator"])
    result = validator.validate("Что сделали с тремя наборами без BRCA1 при наличии BRCA2?",
                                "What was done with four sets without BRCA2 in the presence of BRCA1?")
    found = {row["rule"]: row["source"] for row in result["issues"]}
    assert found["NUMERIC_VALUE_OR_RANGE"] == ["тремя"]
    assert found["NEGATION_ATTACHMENT"] == ["BRCA1"]


def archived_row(qid, mode, text, status, attempts, question):
    return dict(question_id=qid, mode=mode, question_ru=question, translated_en=text if status == "PASS" else None,
                status=status, attempts=attempts, retry_count=len(attempts) - 1)


def retrieval_row(qid, mode, profile, text, value):
    return dict(dict.fromkeys(QUALITY, value), question_id=qid, mode=mode, method=profile.method, profile_key=profile.key,
                accepted=text is not None, retrieval_input_sha256=p.digest(text) if text is not None else None,
                status="ok" if text is not None else "translation_failed", error_code=None,
                evidence_steps=[], retrieval_with_packing_seconds=0.1 if text is not None else None)


@pytest.fixture
def archive(config):
    qid, question = "q", "Как измеряли 20 мг?"
    profile = SimpleNamespace(method="hybrid_graph", key="frozen")
    first = attempt("How was 20 mg measured? Was it repeated?", "REVIEW", hints=(("20 мг", "20 mg"),))
    v1 = dict(first, validation=outcome("FAIL"))
    retry = attempt("How was 20 mg measured?", "PASS", source="comp-ret-010")
    manifest = dict(models={p.SMALL: {"revision": "fixture"}}, transport={"prompt": "fixture"}, config=config,
                    expected={})
    terms = Terminology(config["terminology"], config["validator"]["abbreviations"])
    repair = policy.correction(question, first, terms)
    key = request_key(manifest["models"][p.SMALL], manifest["transport"], repair)
    t = {(qid, m): archived_row(qid, m, r[-1]["raw_translation"], r[-1]["validation"]["status"], r, question)
         for m, r in {"A0": [v1], "A1": [first], "A3": [first, retry], "A4": [first, retry]}.items()}
    observations = [retrieval_row(qid, m, profile, t[qid, m]["translated_en"], 0 if m in ("A0", "A1") else 1)
                    for m in ("A0", "A1", "A3", "A4")]
    search, baseline = history.index_saved_search([profile], t, observations)
    return history.Archive([dict(question_id=qid, question_ru=question, question_en="GOLD", gold=["NO"])],
                           {qid: dict(split="HOLDOUT", category="multi_hop_specific", component=qid)},
                           (profile,), manifest, {}, t, {key: retry}, search, baseline, terms)


def test_archived_block_is_never_an_evaluation(archive):
    profile, = archive.profiles
    first = archive.translations["q", "A1"]["attempts"][0]["raw_translation"]
    assert history.key_for("q", first, profile) not in archive.search
    plan = history.dry_plan(archive)
    assert plan["known_new_retrieval_evaluations"] == 1
    assert plan["previously_excluded_query_texts"] == 1
    assert plan["maximum_new_generations"] == 0 and plan["reused_retry_requests"] == 1
    assert plan["reused_retrieval_observations"] == 1 and plan["blocked_observations"] == 4
    assert history.dry_plan(replace(archive, retry={}))["maximum_new_generations"] == 1
    assert not archive.search.get(history.key_for("different", archive.translations["q", "A3"]["translated_en"], profile))
    assert not archive.search.get(history.key_for("q", archive.translations["q", "A3"]["translated_en"],
                                                     SimpleNamespace(key="other")))


def test_audit_and_blind_review(archive, tmp_path):
    counts = review.write_audit(tmp_path, archive)
    assert counts["HOLDOUT"] == {"total": 1, "after_retry": 1}
    material, _ = review.packets(archive)
    sheet = tmp_path / "expert_review_holdout.csv"
    original, = p.read_csv(sheet)
    assert set(original) == set(review.FIELDS) and not original["label"]
    assert "GOLD" not in sheet.read_text(encoding="utf-8-sig")
    assert review.load_labels([], material) == {}
    write_csv(sheet, [dict(original, label="ACCEPTABLE")], review.FIELDS)
    review.write_audit(tmp_path, archive)
    assert review.load_labels([sheet], material) == {original["candidate_id"]: "ACCEPTABLE"}
    write_csv(sheet, [dict(original, label="ACCEPTABLE", candidate_en="Other text")], review.FIELDS)
    with pytest.raises(ValueError, match="слепому"):
        review.load_labels([sheet], material)


def test_phase_restart_and_archive_agreement(archive, config, tmp_path, monkeypatch):
    store = p.Checkpoints(tmp_path, "same")
    model = Mock(side_effect=AssertionError("unexpected generation"))
    monkeypatch.setattr(cli.old.Generator, "raw", model)
    validator = policy.ValidatorV21(config["validator"])
    cli.validate_phase(archive, store, validator, Mock())
    cli.generation_phase(archive, store, SimpleNamespace(), Mock())
    cli.generation_phase(archive, store, SimpleNamespace(), Mock())
    assert not model.called
    decisions = cli.decisions(archive, store)
    assert decisions["q", "P0"]["translated_en"] == decisions["q", "P4"]["translated_en"] is None
    assert decisions["q", "P1"]["translated_en"] is None
    assert decisions["q", "P5"]["translated_en"] == archive.translations["q", "A3"]["translated_en"]
    evaluated = Mock()

    async def evaluate(_):
        evaluated()
        return dict(metrics=dict.fromkeys(QUALITY, .5), timing={}, context_key=None)

    monkeypatch.setattr(cli, "QuestionRun", Mock(return_value=SimpleNamespace(evaluate=evaluate)))
    args = ("q", archive, store, decisions, {"question_id": "q", "qrels": {}, "question": "gold"}, None, "v",
            lambda: None, Mock())
    asyncio.run(cli.evaluate_question(*args))
    asyncio.run(cli.evaluate_question(*args))
    assert evaluated.call_count == 1
    assert store.get("retrieval", ("q", "P2", "hybrid_graph"))["origin"] == "evaluated"
    assert store.get("retrieval", ("q", "P3", "hybrid_graph"))["origin"] == "checkpoint_exact_text"
    assert store.get("retrieval", ("q", "P0", "hybrid_graph"))["all_required_evidence"] == 0
    assert store.get("retrieval", ("q", "P4", "hybrid_graph"))["all_required_evidence"] == 0
    assert store.get("retrieval", ("q", "P5", "hybrid_graph"))["origin"] == "archive_exact_text"


def test_retry_prompt_receives_only_russian_and_known_constraints(archive, config, tmp_path, monkeypatch):
    private = replace(archive, retry={})
    store = p.Checkpoints(tmp_path, "signed")
    cli.validate_phase(private, store, policy.ValidatorV21(config["validator"]), Mock())
    new = attempt("How was 20 mg measured?", "PASS", source="comp-ret-010b")
    fake = Mock(return_value=new)
    monkeypatch.setattr(cli.old.Generator, "raw", fake)
    cli.generation_phase(private, store, SimpleNamespace(), Mock())
    assert fake.call_count == 1
    assert "GOLD" not in fake.call_args.args[2] and "20 mg" in fake.call_args.args[2]
    assert len(cli.decisions(private, store)["q", "P5"]["attempts"]) == 2
    with pytest.raises(ValueError, match="Несовместимый"):
        p.Checkpoints(tmp_path, "different").get("policy", ("q", "P5"))


def test_frr_far_and_separate_denominators():
    a = attempt("How?", "REVIEW")
    b = attempt("What?", "FAIL")
    tagged = [cli.finish_policy(q, "P2", row, "FAIL", {"action": "BLOCK"}, None, elapsed=0, validation_seconds=None)
              for q, row in (("x", a), ("y", b))]
    questions = {"x": "Как?", "y": "Что?"}
    unlabelled = reporting.policy_summary(tagged, questions, {}, None)
    assert unlabelled["validator_pass_rate"] == 0 and unlabelled["admission_rate"] == .5
    assert unlabelled["warnings_rate"] == .5 and unlabelled["block_rate"] == .5
    assert unlabelled["false_rejection_rate"] is None and unlabelled["false_acceptance_rate"] is None
    labels = {review.candidate_id("Как?", "How?"): "UNACCEPTABLE", review.candidate_id("Что?", "What?"): "ACCEPTABLE"}
    observed = reporting.policy_summary(tagged, questions, labels, None)
    assert observed["false_rejection_rate"] == observed["false_acceptance_rate"] == 1


def test_report_from_synthetic_checkpoints(archive, config, tmp_path, monkeypatch):
    store = p.Checkpoints(tmp_path / "checkpoints", "sealed")
    a2 = deepcopy(archive.translations["q", "A1"]["attempts"][0])
    decisions = {}
    profile, = archive.profiles
    for mode in history.MODES:
        chosen = dict(a2, validation=outcome("PASS" if mode == "P5" else "REVIEW"))
        row = cli.finish_policy("q", mode, chosen, "FAIL", {"action": "BLOCK"}, None, elapsed=.1, validation_seconds=None)
        decisions["q", mode] = row
        text = row["translated_en"]
        record = retrieval_row("q", mode, profile, text, 1.0 if text else 0.0)
        store.put("retrieval", ("q", mode, profile.method),
                  dict(record, end_to_end_stage_sum_seconds=2.1 if text else None, origin="synthetic"))

    def svg_only(folder, figure, name):
        import matplotlib.pyplot as plt

        path = folder / "plots" / f"{name}.svg"
        path.parent.mkdir(exist_ok=True)
        figure.savefig(path)
        plt.close(figure)
        return [path.relative_to(folder).as_posix()]

    monkeypatch.setattr(reporting, "save_figure", svg_only)
    reporting.build_report(tmp_path, archive, store, decisions, dict(statistics=config["statistics"], expected={}), [])
    assert (tmp_path / "plots/v1_v2_transitions.svg").stat().st_size > 100
    actual = json.loads((tmp_path / "report_manifest.json").read_bytes())["actual"]
    assert actual["retrieval_observations"] == 7 and actual["independently_reviewed_candidates"] == 0
    rows = p.read_csv(tmp_path / "admission_contribution.csv")
    match = next(r for r in rows if (r["split"], r["hop"], r["baseline"], r["mode"], r["method"])
                 == ("HOLDOUT", "multi_hop", "P1", "P5", "mean_six"))
    assert match["admission_gain_pp"] == "100.0" and match["delta_pp"] == "100.0"


def test_pairing_and_cluster_holm(config):
    meta = {q: dict(split="HOLDOUT", component=c, category="multi_hop_specific")
            for q, c in (("x", "a"), ("y", "b"), ("z", "b"))}
    rows = [
        dict(question_id=q, mode=m, method=arch, all_required_evidence=float(q == "x" and m == "P5"))
        for q in meta for m in history.MODES for arch in ("hybrid_graph", "dense")
    ]
    results = reporting.paired(rows, meta, ("hybrid_graph", "dense"), config["statistics"])
    result = next(r for r in results if r["primary"] and (r["left"], r["right"], r["method"]) == ("P0", "P5", "mean_six"))
    assert result["n"] == 3 and result["components"] == 2
    assert result["effect_pp"] == pytest.approx(100 / 3)
    assert result["p_holm"] >= result["p_value"]


def test_cli_and_dry_run_never_executes_models(archive, tmp_path, monkeypatch, capsys):
    result = subprocess.run([sys.executable, cli.__file__, "--help"], check=True, capture_output=True)
    assert b"--dry-run" in result.stdout and b"--archive-010" in result.stdout
    monkeypatch.setattr(cli, "paths", Mock())
    monkeypatch.setattr(cli, "frozen_preflight", Mock())
    monkeypatch.setattr(history, "load", Mock(return_value=archive))
    monkeypatch.setattr(cli, "run_phases", Mock(side_effect=AssertionError("benchmark invoked")))
    out = tmp_path / "run"
    assert cli.main(["--dry-run", "--output", str(out)]) == 0
    assert json.loads(capsys.readouterr().out)["experiment_status"] == "NOT RUN"
    assert not out.exists()
    monkeypatch.setattr(history, "load", Mock(side_effect=FileNotFoundError("missing")))
    assert cli.main(["--dry-run", "--output", str(out)]) == 1
    assert not out.exists()
