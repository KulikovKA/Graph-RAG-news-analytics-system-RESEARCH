import asyncio
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from calibration import ofat_plan, ofat_report
from calibration.ofat_evaluate import QuestionRun
from calibration.retrieval_profiles import load_frozen_profiles
from calibration.translation_study import core, reporting, runner
from comp_ret_004_retrieval import DiskCache, Timings


SOURCE = core.ROOT.parent / "Graph-RAG-RESEARCH-corpus200-extension/reports/ragas/corpus200-hop-extension-v1/questions.jsonl"


def test_frozen_corpus_and_experiment_counts():
    pairs, manifest = core.dataset(SOURCE)
    assert len({row["question_id"] for row in pairs}) == 300
    assert manifest["english_source_sha256"] == core.ENGLISH_SHA
    assert manifest["category_counts"] == {"single_hop_specific": 60, "multi_hop_specific": 120, "multi_hop_abstract": 120}
    assert all(not {"gold", "document_ids", "evidence_provenance", "reference_answer"} & row.keys() for row in pairs)
    profiles = load_frozen_profiles()
    assert len(profiles) == 6 and {x.profile["budget"] for x in profiles} == {8192}
    assert core.experiment_spec("EXP-16")["observations"] == 5400
    spec = core.experiment_spec("EXP-17")
    assert (spec["beams"], spec["translation_requests"], spec["observations"], spec["reference_rows"]) == (
        (1, 2, 4, 8), 1200, 7200, 1800)


def test_query_and_translation_identity_includes_text_and_parameters():
    gold = dict(question_id="q", question="Question?", qrels={}, document_ids=[], evidence_provenance=[])
    runtime = SimpleNamespace(cache_identity="frozen")
    keys = [QuestionRun(runtime, dict(gold, question=q), "metric-v1").query_key
            for q in ("Question?", "Вопрос?", "Question?")]
    assert keys[0] == keys[2] and keys[0] != keys[1]
    assert len({core.translation_key("Как?", b, "model") for b in core.BEAMS}) == 4
    assert core.translation_key("Как?", 4, "model") != core.translation_key("Кто?", 4, "model")
    assert core.translation_key("Как?", 4, "model") != core.translation_key("Как?", 4, "other")
    assert core.beam_mode(4) == core.MT


def test_main_service_preserves_greedy_protected_retry():
    module = core.load_main(core.MAIN/"src/app/integrations/translation.py")
    study = core.TranslationStudy(module, Path("synthetic"), "pinned")
    study.loading_seconds = 0.0
    study.provider._tokenizer = SimpleNamespace(encode=lambda x: x.split())
    calls = []

    async def fake(text, *, protected_retry):
        calls.append((text, protected_retry, study.provider.beams))
        return "Find 21 mg" if not protected_retry else "Find ZXQ0000QXZ"

    study.provider.translate = fake
    row = asyncio.run(study.prepare("Найти 20 mg", 8))
    assert row["translated_en"] == "Find 20 mg"
    assert row["retry_count"] == 1 and row["validation_status"] == "passed"
    assert row["generation_parameters"]["retry_num_beams"] == 1
    assert calls == [("Найти 20 mg", False, 8), ("Найти ZXQ0000QXZ", True, 8)]


def test_translation_checkpoint_and_cross_experiment_reuse(monkeypatch, tmp_path):
    def save(path, payload):
        ofat_report.save_json(path, {"payload": payload, "sha256": ofat_plan.digest(payload)})
    monkeypatch.setitem(sys.modules, "cgraph.comparison.storage", SimpleNamespace(save=save))
    calls = []

    class Translator:
        loading_seconds = 0.0

        def __init__(self, *_):
            pass

        def close(self):
            pass

        async def prepare(self, text, beam):
            calls.append((text, beam))
            return {"translated_en": "Find it", "error_code": None}

    monkeypatch.setattr(core, "TranslationStudy", Translator)
    pairs = [dict(question_ru="Найди", question_en="Find it", question_id="q", question_type="multi_hop_specific")]
    cache = DiskCache(tmp_path/"translations.sqlite", Timings())
    try:
        first = runner.translate(tmp_path/"16", pairs, (4,), {"model":"locked"}, None, None, cache, lambda:None,
                                 "exp16", fresh=False, skip=False)[0]
        second = runner.translate(tmp_path/"17", pairs, core.BEAMS, {"model":"locked"}, None, None, cache, lambda:None,
                                  "exp17", fresh=False, skip=False)[0]
        resumed = runner.translate(tmp_path/"17", pairs, core.BEAMS, {"model":"locked"}, None, None, cache, lambda:None,
                                   "exp17", fresh=False, skip=True)[0]
        assert calls == [("Найди", 4), ("Найди", 1), ("Найди", 2), ("Найди", 8)]
        assert not first["q",4]["translation_cache_hit"] and second["q",4]["translation_cache_hit"]
        assert resumed == second
        with pytest.raises(ValueError, match="Checkpoint"):
            runner.translate(tmp_path/"17", pairs, (4,), {"model":"locked"}, None, None, cache, lambda:None,
                             "wrong", fresh=False, skip=True)
    finally:
        cache.db.close()


def test_actual_query_deduplication_and_translation_failure_denominator(monkeypatch):
    trial = load_frozen_profiles()[0]
    calls = []

    class Engine:
        def __init__(self, _runtime, gold, _version):
            self.gold = gold

        async def evaluate(self, item):
            calls.append((self.gold["question"], item.key))
            ok = int(self.gold["question"]=="Find")
            return dict(key=item.key, question_id=self.gold["question_id"],
                        metrics={"all_required_evidence":ok}, timing={}, diagnostics={}, stages=[])

    monkeypatch.setattr(runner, "QuestionRun", Engine)
    pairs = [dict(question_ru="Найди", question_en="Find", question_id=q) for q in ("q1", "q2")]
    mt = {("q1",4):dict(translated_en="Find", error_code=None),("q2",4):dict(translated_en=None,error_code="FAILED")}
    for row in mt.values():
        row.update(translation_latency=.1, language_detection_latency=0.0, validation_latency=0.0,
                   protected_retry_latency=0.0, translation_cache_hit=True)
    modes = (core.EN, core.RU, core.MT)
    rows = []
    for pair in pairs:
        rows.extend(asyncio.run(runner.evaluate_question(None, pair | {"question":"Find"}, pair, modes,
                            (trial,), mt, "v", False, lambda:None)))
    assert [query for query,_ in calls]==["Find","Найди","Find","Найди"]
    cfg = dict(profiles=[trial.record()], spec=dict(modes=modes), experiment="EXP-16")
    meta = {pair["question_id"]:dict(category="multi_hop_specific",component=pair["question_id"]) for pair in pairs}
    scores, comparisons = reporting.architecture_summary(cfg, rows, meta, samples=200)
    are = next(r for r in scores if (r["mode"],r["group"],r["metric"])==(core.MT,"multi_hop","all_required_evidence"))
    assert are["n"] == 2 and are["mean"] == .5 and are["successful_are"] == 1
    assert are["lost"] == 1 and are["unchanged"] == 1 and are["gained"] == 0
    paired = next(r for r in comparisons if (r["mode"],r["metric"],r["cohort"])==(core.MT,"all_required_evidence","multi_hop"))
    assert paired["delta"] == -.5 and paired["n"] == 2
    with pytest.raises(ValueError, match="матрица"):
        reporting.architecture_summary(cfg, rows[:-1], meta)


def test_formal_translation_metrics_and_synthetic_plot(tmp_path):
    module = core.load_main(core.MAIN/"src/app/integrations/translation.py")
    reference = "Keep NASA and 20 mg but do not drop TiO2."
    assert core.chrf(reference, reference)==1
    assert core.corpus_bleu([(reference,reference)])==1
    assert core.corpus_bleu([(reference,None)])==0
    score = core.formal_scores(reference, "Keep 21 mg and TiO2.",module)
    assert score["numbers_formal"] == 0 and score["negation_formal"] == 0
    records = [dict(method="bm25",group="multi_hop",mode=core.EN,metric=reporting.PRIMARY,mean=.7,
                    ci_low=.6,ci_high=.8)]
    filenames = reporting.draw(tmp_path, records, [], [], (core.EN,))
    assert (tmp_path/"plots"/"all_required_evidence_multi_hop.png").read_bytes().startswith(b"\x89PNG")
    assert any(p.endswith(".svg") for p in filenames) and any(p.endswith(".pdf") for p in filenames)


def test_fresh_cache_keeps_only_last_context_for_diagnostics():
    cache = runner.FreshCache(SimpleNamespace(db=None))
    cache.put("analysis", "en", {"old": True})
    cache.put("ofat_pack", "p", {"windows": []})
    assert cache.get("analysis", "en") is None
    assert cache.get("ofat_pack", "p") is None
    assert cache.get_many("evidence", ["p"]) == {}
    assert cache.context("p") == {"windows": []}
    assert cache.packed_at("p") > 0
    cache.put("ofat_pack", "q", {"windows": []})
    assert cache.context("p") is None


def test_synthetic_report_fills_translation_metrics(tmp_path, monkeypatch):
    profile = load_frozen_profiles()[0].record()
    module = core.load_main(core.MAIN/"src/app/integrations/translation.py")
    meta = {"q": {"category": "multi_hop_specific", "component": "q"}}
    modes = (core.EN, core.RU, core.MT)
    cfg = dict(experiment="EXP-16", spec=dict(modes=modes), profiles=[profile])
    rows = [dict(question_id="q", mode=mode, method=profile["method"], key=profile["key"],
                 metrics={"all_required_evidence": 1 if mode == core.EN else 0}, timing={},
                 diagnostics={"limits_hit": ["max_paths"]}, stages=[], status="ok", error_code=None,
                 evidence_steps=[0] if mode == core.EN else []) for mode in modes]
    translations = [dict(question_id="q", question_type="multi_hop_specific", num_beams=4, original_en="Find it",
                         translated_en="Find it", validation_status="passed", retry_count=0, error_code=None)]
    monkeypatch.setattr(reporting, "draw", lambda *_: [])
    reporting.export(tmp_path, cfg, rows, translations, module, meta, {}, {("q", 4): ["entity_loss"]})
    for name in ("summary.csv", "per_question_metrics.csv", "translation_metrics.csv", "translation_aggregate.csv",
                 "translation_errors.csv", "pairwise_statistics.csv", "limit_frequencies.csv", "pareto.csv"):
        assert (tmp_path/name).is_file()
    assert "entity_loss" in (tmp_path/"translation_errors.csv").read_text(encoding="utf-8-sig")
