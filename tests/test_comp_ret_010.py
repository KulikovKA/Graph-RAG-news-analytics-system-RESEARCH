import asyncio
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "scripts/calibration")]

from calibration import comp_ret_010 as cli  # noqa: E402
from calibration import comp_ret_010_protocol as protocol  # noqa: E402
from calibration import comp_ret_010_report as reporting  # noqa: E402
from calibration import comp_ret_010_retrieval as retrieval  # noqa: E402
from calibration import comp_ret_010_translation as translation  # noqa: E402
from calibration.comp_ret_010_validator import Validator  # noqa: E402
from calibration.ofat_report import write_csv  # noqa: E402


@pytest.fixture
def config():
    return cli.configuration(protocol.CONFIG)


@pytest.mark.parametrize(("source", "target"), [
    ("Что меняют ХОБЛ и КТ при дозе 600мг?", "What do COPD and CT change at 600 mg?"),
    ("Как измерили H₂O в диапазоне 1,5–2 мг?", "How was H2O measured in the range of 1.5 to 2 mg?"),
    ("Как измерили 2×10⁻³ моль?", "How was 2e-3 mol measured?"),
    ("Как оценили UDP‑глюкозы при 15％?", "How was UDP-glucose evaluated at 15%?"),
    ("Где указан результат 600\u00a0мг на грамм?", "Where is the result of 600 mg per gram reported?"),
    ("Где приведены более 15 мг?", "Where are more than fifteen mg reported?"),
    ("Вызывает ли BRCA1 BRCA2?", "Does BRCA1 cause BRCA2?"),
    ("Вызывает ли BRCA1 BRCA2?", "Is BRCA2 caused by BRCA1?"),
    ("Что нашли без BRCA1?", "What was found without BRCA1?"),
    ("Как применяли RAG-конвейер?", "How was the RAG pipeline applied?"),
    ("Как измерили РНК методом ПЦР?", "How was RNA measured using polymerase chain reaction?"),
])
def test_valid_normalization(config, source, target):
    result = Validator(config["validator"]).validate(source, target)
    assert result["status"] == "PASS", result
    assert result["validator_version"].startswith("V2")
    assert len(result["validator_config_sha256"]) == 64


@pytest.mark.parametrize(("source", "target", "rule"), [
    ("Что было при 600мг?", "What happened at 60 mg?", "NUMERIC_VALUE_OR_RANGE"),
    ("Что было при 600мг?", "What happened at 600 g?", "UNIT_OR_PERCENT"),
    ("Что было при 5 мМ?", "What happened at 5 mm?", "UNIT_OR_PERCENT"),
    ("Что было при 5 mM?", "What happened at 5 mm?", "UNIT_OR_PERCENT"),
    ("Что было при 15%?", "What happened at 50%?", "NUMERIC_VALUE_OR_RANGE"),
    ("Что было при 15%?", "What happened at 15 percentage points?", "UNIT_OR_PERCENT"),
    ("Что было при 2–5 мг?", "What happened at 2 and 5 mg?", "NUMERIC_VALUE_OR_RANGE"),
    ("Что было при −10 °C?", "What happened at 10 °C?", "NUMERIC_VALUE_OR_RANGE"),
    ("Что было при 1,000 мг?", "What happened at 1,000 mg?", "NUMERIC_VALUE_OR_RANGE"),
    ("Что было при 10 мг?", "What happened at 10 mg and 2 g?", "NUMERIC_VALUE_OR_RANGE"),
    ("Что было без BRCA1?", "What happened with BRCA1?", "NEGATION"),
    ("Что делает BRCA1 без BRCA2?", "What does BRCA2 do without BRCA1?", "NEGATION_ATTACHMENT"),
    ("Активировали ли BRCA1?", "Was BRCA1 inhibited?", "DIRECTION_ACTIVITY"),
    ("Как снизили дозу?", "How was the dose increased?", "DIRECTION_CHANGE"),
    ("Вызывает ли BRCA1 BRCA2?", "Does BRCA2 cause BRCA1?", "CAUSAL_ENDPOINTS"),
    ("Что делает BRCA1?", "What does BRCA2 do?", "SCIENTIFIC_TERM"),
    ("Что делает BRCA1?", "What does Brca1 do?", "SCIENTIFIC_TERM"),
    ("Что делает H₂O?", "What does H2O2 do?", "SCIENTIFIC_TERM"),
    ("Что делает Ca2+?", "What does Ca2 do?", "SCIENTIFIC_TERM"),
    ("Что делает p53?", "What does P53 do?", "SCIENTIFIC_TERM"),
    ("Что делает NCT01234?", "What does NCT01235 do?", "SCIENTIFIC_TERM"),
    ("Как менялась ХОБЛ?", "How did HOBL change?", "SCIENTIFIC_TERM"),
    ("Где три модели?", "Where are five models?", "NUMERIC_VALUE_OR_RANGE"),
    ("Как измерили дозу?", "Translation: How was the dose measured?", "OUTPUT_FORMAT"),
])
def test_critical_error_with_high_similarity(config, source, target, rule):
    result = Validator(config["validator"]).validate(source, target, similarity=0.999)
    assert result["status"] == "FAIL", result
    assert rule in {issue["rule"] for issue in result["issues"]}
    assert result["semantic_similarity"] == 0.999


def test_review_and_truncation(config):
    validator = Validator(config["validator"])
    assert validator.validate("Как измеряли?", "How did they measure? Was it measured?")["status"] == "REVIEW"
    assert validator.validate("Как измеряли?", "How did they measure because it was difficult?")["status"] == "REVIEW"
    assert validator.validate("Как измеряли?", "How did they measure?", finish="length")["status"] == "FAIL"
    assert validator.validate("Как измеряли?", None)["status"] == "FAIL"


def test_terminology_limits_and_index_provenance(config, tmp_path):
    terminology = translation.Terminology(config["terminology"], config["validator"]["abbreviations"])
    question = "Как рак молочной железы и данные пациентов связаны с ХОБЛ?"
    hints = terminology.select(question)
    assert {target for _, target in hints} == {"breast cancer", "patient data", "COPD"}
    assert translation.prompt(question, hints).endswith(question)
    assert terminology.select("Что исследовали?") == []
    assert translation.prompt(question, []) == protocol.plain(question)
    conflicting = deepcopy(config["terminology"])
    conflicting["max_hints"] = 1
    conflicting["mappings"].append(dict(source="ХОБЛ", target="CHF", confidence=1, origin="curated"))
    assert translation.Terminology(conflicting, config["validator"]["abbreviations"]).select("Как влияет ХОБЛ?") == []
    long = deepcopy(config["terminology"])
    long["max_context_chars"] = len(translation.HEADER)
    assert translation.Terminology(long, config["validator"]["abbreviations"]).select(question) == []

    bad = tmp_path / "config/terminology/gold_answers.csv"
    bad.parent.mkdir(parents=True)
    bad.write_text("invalid", encoding="utf-8")
    illegal = dict(config["terminology"], exports=[dict(path="config/terminology/gold_answers.csv",
                   sha256=sha256(bad.read_bytes()).hexdigest(), origins=["mapping"])])
    with pytest.raises(ValueError, match="Недопустимый"):
        translation.Terminology(illegal, config["validator"]["abbreviations"], root=tmp_path)


def generated(text, *, seconds=2, identifier="request"):
    return dict(raw_translation=text, api_seconds=seconds, input_tokens=12, output_tokens=8,
                finish_reason="stop", generation_tokens_per_second=4, source="comp-ret-010",
                request_id=identifier, peak_rss_bytes=1024**3)


def test_retry_and_budget(config):
    validator = Validator(config["validator"])
    terms = translation.Terminology(config["terminology"], config["validator"]["abbreviations"])
    source = "Что даёт 600 мг?"
    model = Mock(side_effect=[generated("What does 60 mg provide?"), generated("What does 600 mg provide?")])
    result = translation.run_translation(source, [], validator, terms, 1, model)
    assert result["status"] == "PASS"
    assert result["retry_count"] == 1
    assert result["api_seconds"] == 4
    assert result["extra_output_tokens"] == 8
    assert result["retry_reasons"] == [["NUMERIC_VALUE_OR_RANGE"]]
    assert "600 мг translates to 600 mg" in model.call_args.args[0]
    model = Mock(return_value=generated("What does 60 mg provide?"))
    result = translation.run_translation(source, [], validator, terms, 3, model)
    assert result["status"] == "FAIL" and result["translated_en"] is None
    assert model.call_count == 2
    model.reset_mock()
    result = translation.run_translation(source, [], validator, terms, 0, model)
    assert result["retry_count"] == 0 and model.call_count == 1


def test_keys_and_generation_resume(tmp_path):
    model, server = dict(revision="x", gguf_sha256="hash"), dict(generation={"temperature": 0})
    key = translation.request_key(model, server, "initial")
    assert key != translation.request_key(model, server, "retry")
    assert key != translation.request_key(dict(model, revision="y"), server, "initial")
    assert translation.decision_key(key, "A2", "V2a", 0) != translation.decision_key(key, "A4", "V2a", 1)
    assert translation.decision_key(key, "A2", "V2a", 0) != translation.decision_key(key, "A2", "V2b", 0)
    store = protocol.Checkpoints(tmp_path, "same")
    archive = dict(generated("How?"), question_ru="Как?")
    args = SimpleNamespace()
    with cli.Generator(args, server, {protocol.SMALL: model}, store) as transport:
        transport.client = Mock()
        transport.guard = Mock()
        transport.stats = dict(peak_tree_rss_bytes=1)
        with pytest.MonkeyPatch.context() as patch:
            request = Mock(return_value=generated("How?"))
            patch.setattr(cli, "raw_request", request)
            a2 = transport.raw(protocol.SMALL, archive, "initial")
            a4 = transport.raw(protocol.SMALL, archive, "initial")
            assert a2 == a4 and request.call_count == 1
    with cli.Generator(args, server, {protocol.SMALL: model}, store) as transport:
        assert transport.raw(protocol.SMALL, archive, "initial") == a2
        assert transport.client is None
    with pytest.raises(ValueError, match="Несовместимый"):
        protocol.Checkpoints(tmp_path, "different").get("generation", (key,))
    path, = (tmp_path / "generation").glob("*.json")
    path.write_text(path.read_text(encoding="utf-8").replace("How?", "What?"), encoding="utf-8")
    with pytest.raises(ValueError, match="Контрольная сумма"):
        store.get("generation", (key,))


def test_response_protocol():
    response = Mock()
    client = Mock()
    client.post.return_value = response
    response.json.return_value = {"choices": [{"message": {"content": "What?"}, "finish_reason": "stop"}],
                                  "usage": {"prompt_tokens": 2, "completion_tokens": 1}}
    assert translation.raw_request(client, "prompt")["output_tokens"] == 1
    assert client.post.call_args.kwargs["json"]["messages"] == [{"role": "user", "content": "prompt"}]
    response.json.return_value = {"choices": []}
    with pytest.raises(ValueError, match="Некорректный протокол"):
        translation.raw_request(client, "prompt")


def test_translation_phase_checkpoints_before_failure_and_keeps_gold_out(tmp_path, config):
    pair = dict(question_id="q", question_ru="Как лечат ХОБЛ?", question_en="GOLD NOT FOR PROMPTS",
                gold_answers=["GOLD ANSWER"], document_ids=["GOLD DOC"])
    row = dict(generated("How is COPD treated?"), question_ru=pair["question_ru"])
    archive = {("q", protocol.SMALL): row}
    store = protocol.Checkpoints(tmp_path, "same")
    validator = Validator(config["validator"])
    terms = translation.Terminology(config["terminology"], config["validator"]["abbreviations"])
    manifest = dict(models={protocol.SMALL: {}}, transport={},
                    configurations={mode: {"id": mode} for mode in cli.GENERATE})
    generator = Mock()
    generator.raw.side_effect = [row, OSError("transient"), row, row]

    def run():
        cli.translation_phase(cli.GENERATE, [pair], archive, store, validator, terms, config, manifest, generator, Mock())

    with pytest.raises(RuntimeError, match="q A3"):
        run()
    assert store.get("translation", ("q", "A2"))["status"] == "PASS"
    assert store.get("translation", ("q", "A3")) is None
    run()
    run()
    assert generator.raw.call_count == 4
    assert all("GOLD" not in request.args[2] for request in generator.raw.call_args_list)


def test_cli_help_and_dry_run_does_not_open_models(config, monkeypatch, capsys, tmp_path):
    result = subprocess.run([sys.executable, str(Path(cli.__file__)), "--help"], capture_output=True,
                            encoding="utf-8", errors="replace", check=True)
    assert "--dry-run" in result.stdout and "--phase" in result.stdout
    args = cli.parser().parse_args(["--dry-run", "--output", str(tmp_path / "new")])
    monkeypatch.setattr(cli, "check_paths", Mock())
    monkeypatch.setattr(cli, "preflight_retrieval", Mock())
    monkeypatch.setattr(cli, "configuration", Mock(return_value=config))
    pair = dict(question_id="q", question_type="multi_hop_specific", question_ru="Как влияет ХОБЛ?")
    profile = SimpleNamespace(record=lambda: {"method": "hybrid_graph"})
    monkeypatch.setattr(cli.core, "dataset", Mock(return_value=([pair], {})))
    args.questions_file = tmp_path / "questions.jsonl"
    args.questions_file.touch()
    monkeypatch.setattr(cli, "load_frozen_profiles", Mock(return_value=[profile]))
    model = dict(gguf_sha256="example")
    h = dict(configuration=dict(generation=cli.local.GENERATION, server={}, llama_cpp="mock", llama_binary_sha256="x",
                                prompt=cli.local.PROMPT, prompt_hash="x", validation={}),
             models={protocol.SMALL: model, protocol.LARGE: model}, source_manifest_sha256="x")
    meta = {"q": dict(split="HOLDOUT", category="multi_hop_specific", component="q")}
    monkeypatch.setattr(protocol, "read_public", Mock(return_value=(h, meta, {})))
    monkeypatch.setattr(protocol, "archived_translations", Mock(return_value={
        ("q", protocol.SMALL): {"status": "ok"}, ("q", protocol.LARGE): {"status": "validation_rejected"}}))
    monkeypatch.setattr(retrieval, "published", Mock(return_value={}))
    monkeypatch.setattr(cli.controls, "load", Mock(return_value=([], {}, {})))
    mock_server = Mock(side_effect=AssertionError("model launch"))
    monkeypatch.setattr(cli.local, "serve", mock_server)
    assert cli.execute(args) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["experiment_status"] == "NOT RUN"
    assert plan["expected"]["new_initial_generations"] == 1
    assert plan["expected"]["retrieval_observations"] == 10
    assert len(plan["configuration_ids"]) == 10 and not args.output.exists() and not mock_server.called


def test_retrieval_dedup_skips_fail_and_resumes(tmp_path, monkeypatch):
    qid = "q"
    p = SimpleNamespace(method="hybrid_graph", key="frozen")
    archive = {(qid, m, p.method): dict.fromkeys(retrieval.QUALITY, 0.5) | dict(status="ok", error_code=None)
               for m in protocol.ARCHIVED_MODES.values()}
    translations = {(qid, mode): dict(translated_en="What?", status="PASS", api_seconds=1) for mode in protocol.MODES}
    translations[qid, "A2"]["translated_en"] = "Which?"
    translations[qid, "A4"]["translated_en"] = "Which?"
    translations[qid, "A3"].update(translated_en=None, status="REVIEW")
    cache = protocol.Checkpoints(tmp_path, "signed")
    pair = dict(question_id=qid, question_en="What?")
    progress = Mock()
    evaluated = Mock()

    async def evaluate(_):
        evaluated()
        return dict(metrics=dict.fromkeys(retrieval.QUALITY, 1.0), timing={}, context_key=None)

    monkeypatch.setattr(retrieval, "QuestionRun", Mock(return_value=SimpleNamespace(evaluate=evaluate)))
    runtime = SimpleNamespace(baseline=SimpleNamespace(encoder=SimpleNamespace(encode=lambda _: [[1., 0.], [1., 0.]])))
    args = (qid, pair, pair, translations, [p], archive, {}, cache, runtime, "v", lambda: None, progress)
    asyncio.run(retrieval.evaluate_question(*args))
    asyncio.run(retrieval.evaluate_question(*args))
    assert evaluated.call_count == 1
    assert cache.get("retrieval", (qid, "A3", p.method))["all_required_evidence"] == 0
    assert cache.get("retrieval", (qid, "A1", p.method))["origin"] == "published_exact_text"
    assert cache.get("retrieval", (qid, "A4", p.method))["origin"] == "same_question_exact_text"
    assert progress.call_count == 20


def test_statistics_clustered_holm_and_pareto():
    effect = reporting.paired_effect([1.0, 0.0, 0.0], ["a", "b", "b"], 199, 300)
    assert effect["effect_pp"] == pytest.approx(100 / 3)
    assert effect["components"] == 2 and effect["ci_low_pp"] == 0.0
    assert reporting.paired_effect([1, 0, 0], ["a", "b", "b"], 199, 300) == effect
    p = [{"p_value": 0.01}, {"p_value": 0.05}, {"p_value": 0.04}]
    reporting.holm(p)
    assert [r["p_holm"] for r in p] == pytest.approx([0.03, 0.08, 0.08])
    a = dict(mode="A", mean_are=.5, hybrid_graph_are=.7, mean_latency=2, peak_tree_rss_gib=4)
    rows = reporting.pareto([a, dict(a, mode="B", mean_latency=3), dict(a, mode="C", peak_tree_rss_gib=None)])
    assert [r["pareto_frontier"] for r in rows] == [True, False, None]


def test_report_synthetic_and_independent_labels(tmp_path, config, monkeypatch):
    profiles = [SimpleNamespace(method="hybrid_graph", key="frozen")]
    store = protocol.Checkpoints(tmp_path / "checkpoints", "run")
    meta = {f"q{i}": dict(category="multi_hop_specific", component=f"c{i}", split="HOLDOUT") for i in range(2)}
    by_id = {}
    for qid in meta:
        for mode in protocol.MODES:
            score = 0.0 if mode == "A0" else 1.0
            raw = generated("What is it?" if score else "Which is it?", identifier=f"{qid}-{mode}")
            raw["validation"] = dict(checks=dict(terminology=True, numeric=None))
            by_id[qid, mode] = dict(question_id=qid, question_ru="Что это?", mode=mode,
                                    attempts=[raw], status="PASS" if score else "FAIL", api_seconds=2,
                                    retry_count=0, extra_input_tokens=0, extra_output_tokens=0,
                                    terminology_context_chars=0)
            store.put("retrieval", (qid, mode, "hybrid_graph"),
                      dict(dict.fromkeys(retrieval.QUALITY, score), question_id=qid, mode=mode, method="hybrid_graph",
                           profile_key="frozen", accepted=bool(score), semantic_similarity=.9 if score else None,
                           end_to_end_stage_sum_seconds=2.1 if score else None, origin="synthetic"))
    reviews, labels = reporting.review_material(by_id)
    assert not labels and len(reviews) == 4
    for row in reviews:
        row.update(label="ACCEPTABLE" if row["candidate_en"].startswith("Which") else "UNACCEPTABLE",
                   reviewer="fixture reviewer")
    labels_path = tmp_path / "labels.csv"
    write_csv(labels_path, reviews, reporting.REVIEW_FIELDS)
    monkeypatch.setattr(reporting, "save_figure", record_svg)
    report_manifest = dict(config=config, expected=dict(retrieval_observations=20))
    reporting.build_report(tmp_path, by_id, profiles, meta, store, report_manifest, labels_path)
    rows = protocol.read_csv(tmp_path / "translation_metrics.csv")
    a0 = next(row for row in rows if (row["mode"], row["hop"], row["split"]) == ("A0", "all", "HOLDOUT"))
    a4 = next(row for row in rows if (row["mode"], row["hop"], row["split"]) == ("A4", "all", "HOLDOUT"))
    assert a0["false_rejection_rate"] == "1.0" and a4["false_acceptance_rate"] == "1.0"
    assert (tmp_path / "plots/paired_effects.svg").stat().st_size > 100
    assert json.loads((tmp_path / "report_manifest.json").read_bytes())["actual"]["retrieval_observations"] == 20


def record_svg(folder, figure, name):
    import matplotlib.pyplot as plt

    path = folder / "plots" / f"{name}.svg"
    path.parent.mkdir(exist_ok=True)
    figure.savefig(path)
    plt.close(figure)
    return [path.relative_to(folder).as_posix()]
