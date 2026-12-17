import json
from contextlib import contextmanager, ExitStack
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "scripts/calibration")]

from calibration import comp_ret_011 as runner  # noqa: E402
from calibration import comp_ret_011_backends as hw  # noqa: E402
from calibration import comp_ret_011_ort as ort  # noqa: E402
from calibration import comp_ret_011_report as report  # noqa: E402
from calibration import comp_ret_011_retrieval as ret  # noqa: E402
from calibration import comp_ret_011_study as study  # noqa: E402
from calibration.comp_ret_011_telemetry import gpu_sample  # noqa: E402
from cgraph.entity_linking_v2 import EntityLinkerV2  # noqa: E402
from cgraph.semantic_concepts import pool_e5  # noqa: E402


def event(provider):
    return dict(cat="Node", name="MatMul_kernel_time", args=dict(provider=provider))


def test_device_proof_rejects_registration_and_cpu_only():
    with pytest.raises(ValueError, match="ORT profile"):
        ort.execution_evidence(ort.DML, [event(ort.CPU)], True)
    with pytest.raises(ValueError, match="CPU"):
        ort.execution_evidence(ort.DML, [event(ort.CPU), event(ort.DML)], False)
    assert ort.execution_evidence(ort.DML, [event(ort.CPU), event(ort.DML)], True)["execution"] == "mixed"
    with pytest.raises(ValueError, match="NPU"):
        ort.execution_evidence(ort.VITIS, [event(ort.VITIS)], True)
    assignment = {"deviceStat": [{"name": "NPU", "nodeNum": 12}, {"name": "CPU", "nodeNum": 1}]}
    assert ort.execution_evidence(ort.VITIS, [event(ort.VITIS)], True, assignment)["execution"] == "mixed"


def test_device_availability_and_vulkan_layers(monkeypatch, tmp_path):
    inventory = dict(providers=[ort.CPU, ort.DML], dxgi=[
        dict(vendor=0x1002, name="AMD Radeon 780M Graphics", index=2),
        dict(vendor=0x1414, name="Other", index=0)])
    monkeypatch.setattr(hw, "ort_probe", lambda path: inventory)
    options = hw.availability(tmp_path / "cpu", tmp_path / "dml", tmp_path / "npu", None, {}, False)
    assert options[ort.DML].options == {"device_id": 2}
    with pytest.raises(hw.Unsupported, match="VitisAI"):
        options[ort.VITIS].check()
    bad = hw.availability(tmp_path, tmp_path, tmp_path, 0, {}, False)
    with pytest.raises(hw.Unsupported, match="DXGI"):
        bad[ort.DML].check()
    log = ("using device Vulkan0 (AMD Radeon 780M Graphics)\n"
           "load_tensors: offloaded 16/33 layers to GPU\n"
           "load_tensors:      Vulkan0 model buffer size = 123.45 MiB")
    assert hw.gpu_devices("Available devices:\n  Vulkan0: AMD Radeon 780M Graphics") == ["Vulkan0"]
    evidence = hw.verified_offload(log, 16, "Vulkan0")
    assert evidence["execution"] == "mixed"
    assert evidence["gpu_model_buffer_mib"] == 123.45
    with pytest.raises(hw.Unsupported):
        hw.verified_offload(log, 33, "Vulkan0")
    with pytest.raises(hw.Unsupported):
        hw.verified_offload("Vulkan0 AMD Radeon 780M", 16, "Vulkan0")
    with pytest.raises(hw.Unsupported):
        hw.verified_offload(log.replace("123.45", "0.00"), 16, "Vulkan0")
    with pytest.raises(hw.Unsupported):
        hw.verified_offload(log, 0, None)


@pytest.mark.parametrize(("mode", "layers"), [("A0", 0), ("A1", 16), ("A2", 33)])
def test_translation_session_requests_offload_trace(mode, layers, tmp_path, monkeypatch):
    seen = []

    @contextmanager
    def serve(binary, model, settings, args, path):
        seen.append(settings)
        if layers:
            path.write_text(f"load_tensors: offloaded {layers}/33 layers to GPU\n"
                            "load_tensors: Vulkan0 model buffer size = 123 MiB", encoding="utf-8")
        else:
            path.write_text("model loaded", encoding="utf-8")
        yield object(), {}, lambda: None

    monkeypatch.setattr(hw.local, "serve", serve)
    hardware = {"llama_path": "llama-server", "llama_devices": "  Vulkan0: AMD Radeon 780M Graphics"}
    with hw.translation_session(None, mode, hardware, {"blocks": 32}, {}, tmp_path / "session.log") as (mt, *_):
        assert mt.evidence["offloaded_layers"] == layers
    assert seen[0].get("log_verbosity") == (4 if layers else None)


def test_batch16_from_271_frozen_chunks():
    chunks = [dict(id=f"chunk-{index}") for index in range(271)]
    batches = study.batch16_chunks(chunks, 30)
    assert batches == study.batch16_chunks(list(reversed(chunks)), 30)
    assert len(batches) == 30
    assert all(len({row["id"] for row in rows}) == 16 for rows in batches.values())
    assert {row["id"] for rows in batches.values() for row in rows} == {row["id"] for row in chunks}
    with pytest.raises(ValueError, match="16"):
        study.batch16_chunks(chunks[:15], 30)


def test_translation_uses_first_reply_and_frozen_parameters():
    response = Mock()
    response.json.return_value = dict(choices=[dict(message={"content": "  A valid translation.  "}, finish_reason="stop")],
                                      timings=dict(prompt_per_second=100.0), usage=dict(completion_tokens=4))
    client = Mock()
    client.post.return_value = response
    item = hw.LlamaTranslation(client, {}, None).translate("Исходный вопрос?")
    assert item["text"] == "  A valid translation.  "
    assert item["accepted"] and item["prompt_tps"] == 100
    posted = client.post.call_args.kwargs["json"]
    assert posted["messages"] == hw.local.messages("Исходный вопрос?")
    assert {k: posted[k] for k in hw.local.GENERATION} == hw.local.GENERATION
    assert client.post.call_count == 1


def test_preprocessing_pads_prefixes_and_masks():
    tokenizer = Mock()
    tokenizer.encode_batch.return_value = [
        SimpleNamespace(ids=[101, 42, 102], attention_mask=[1, 1, 1], type_ids=[0, 0, 0]),
        SimpleNamespace(ids=[101, 102], attention_mask=[1, 1], type_ids=[0, 0]),
    ]
    text = ["question", "document chunk"]
    inputs = hw.tokenize(tokenizer, text, 4)
    tokenizer.encode_batch.assert_called_once_with(["query: question", "query: document chunk"])
    assert inputs["input_ids"].tolist() == [[101, 42, 102, 0], [101, 102, 0, 0]]
    assert inputs["attention_mask"].tolist() == [[1, 1, 1, 0], [1, 1, 0, 0]]
    with pytest.raises(ValueError, match="truncation"):
        hw.tokenize(tokenizer, text, 2)
    hidden = np.array([[[1, 0], [1, 0], [1, 0], [0, 99]], [[0, 2], [0, 2], [99, 0], [99, 0]]], dtype=np.float32)
    assert np.array_equal(pool_e5(hidden, inputs["attention_mask"]), np.eye(2))


def test_c0_preserves_ties_and_threshold_and_ort_matmul(tmp_path):
    pytest.importorskip("onnx")
    py = Path(sys.executable)
    settings = hw.OrtSettings(py, ort.CPU, {}, False, hw.ort_probe(py))
    if ort.CPU not in settings.inventory["providers"]:
        pytest.skip("ONNX Runtime CPU отсутствует")
    matrix = np.array([[1.0, 0.0], [1.0, 0.0], [0.8, 0.6], [0.0, 1.0]])
    query = np.array([1.0, 0.0])
    ids = ["b", "a", "at-floor", "below"]
    baseline, ranking, timing = ret.search_observation(hw.ExactVectorSearch(), matrix, query, ids, 4, 0.8)
    assert ranking == ["a", "b", "at-floor"]
    assert timing["transfer_seconds"] == 0
    with hw.OrtWorker(settings, 2, tmp_path / "worker") as worker:
        candidate = hw.ExactVectorSearch(worker, tmp_path / "models")
        scores, actual, stages = ret.search_observation(candidate, matrix, query, ids, 4, 0.8)
        assert np.allclose(baseline, scores, atol=1e-7)
        assert actual == ranking
        assert stages["synchronized_run_seconds"] > 0
        assert stages["transfer_seconds"] is None
        assert candidate.sessions["dense"]["provider"] == ort.CPU
        assert candidate.sessions["dense"]["precision"] == "FP32"
        assert int(len(candidate.sessions)) == 1


def test_vector_identity_and_retrieval_routing():
    matrix = np.eye(384, dtype=np.float32)[:2]
    embedding = Mock()
    embedding.encode.return_value = matrix
    linker = SimpleNamespace(encoder=embedding, vectors=np.stack([matrix, matrix]), entities=[1, 2],
                             context_inputs=lambda _: ["right"])
    linker.similarities = EntityLinkerV2.similarities.__get__(linker)
    baseline = SimpleNamespace(encoder=embedding, vectors=matrix)
    runtime = SimpleNamespace(cache=object(), baseline=baseline, graph=SimpleNamespace(linker=linker), dataset=[])
    query = dict(mentions=[{"surface_text": "left"}])
    expected = linker.similarities(query)
    vector = Mock(wraps=hw.ExactVectorSearch())
    with ret.FrozenRetrieval(runtime) as retrieval:
        retrieval.configure(embedding, vector)
        assert np.array_equal(baseline.vectors @ matrix[0], matrix @ matrix[0])
        got = linker.similarities(query)
        assert np.array_equal(expected.name, got.name) and np.array_equal(expected.context, got.context)
        assert [x.args[-1] for x in vector.cosine.call_args_list] == ["entity-name", "entity-context"]
        runtime.cache.put_many("window", [("id", {"text": "valid"})])
        assert runtime.cache.get_many("window", ["id"])["id"]["text"] == "valid"
        runtime.cache.reset()
        assert runtime.cache.get("window", "id") is None
    assert baseline.vectors is matrix


def test_telemetry_filters_device_and_process():
    payload = dict(memory=[dict(Name="pid_4_luid_0x00000000_0x00000001_phys_0", SharedUsage=150, DedicatedUsage=12),
                           dict(Name="pid_5_luid_0x00000000_0x00000001_phys_0", SharedUsage=100, DedicatedUsage=20)],
                   engine=[dict(Name="pid_4_luid_0x00000000_0x00000001_phys_0_eng_0", UtilizationPercentage=27)])
    assert gpu_sample(payload, {4}, {"0x00000000_0x00000001"}) == dict(
        gpu_shared_bytes=150, gpu_dedicated_bytes=12, gpu_busiest_engine_percent=27)


def fixture_study(tmp_path):
    args = SimpleNamespace(output=tmp_path)
    resources = Mock()
    resources.metrics.return_value = {}
    return study.Study(args, {"synthetic": True}, [], [], {}, [], ({}, {}), {}, {}, resources)


def test_checkpoints_resume_and_cache_by_backend(tmp_path):
    experiment = fixture_study(tmp_path)
    inputs = {"sample-1": 1, "sample-2": 2}
    calls = []

    def interrupted(sample):
        calls.append(sample)
        if sample == "sample-2":
            raise KeyboardInterrupt
        return dict(latency_seconds=1)

    with pytest.raises(KeyboardInterrupt):
        experiment.collect("B", "batch1", "B0", inputs, interrupted)
    assert calls == ["sample-1", "sample-1", "sample-2"]
    calls.clear()

    def resume(sample):
        calls.append(sample)
        return dict(latency_seconds=2)

    restored = fixture_study(tmp_path)
    result = restored.collect("B", "batch1", "B0", inputs, resume)
    assert calls == ["sample-1", "sample-2"]
    assert [r["latency_seconds"] for r in result] == [1, 1, 2]
    assert restored.completed("B", "batch1", "B2", inputs) is None
    other = runner.p.Checkpoints(tmp_path / "checkpoints", "wrong")
    with pytest.raises(ValueError, match="checkpoint"):
        other.get("measurements", ("B", "batch1", "B0", "warm", "sample-1"))


def test_recover_a0_reuses_checkpoints_and_keeps_original_run(tmp_path, monkeypatch):
    pairs = [dict(question_id="q1", question_ru="Первый?"), dict(question_id="q2", question_ru="Второй?")]
    pilot = pairs[:1]
    original = tmp_path / "legacy"
    original.mkdir()
    old = dict(schema=runner.SCHEMA, code={"runner": "old"}, inputs={"index": "frozen"})
    new = dict(old, code={"runner": "new"})
    monkeypatch.setattr(runner, "LEGACY_CODE_SHA256", runner.p.digest(old["code"]))
    runner.write_once(original / "manifest.json", old)
    signature = runner.p.digest(old)
    store = runner.p.Checkpoints(original / "checkpoints", signature)
    rows = []
    for cohort, inputs in (("pilot", pilot), ("full", pairs)):
        keys = [("cold", "first"), *(("warm", pair["question_id"]) for pair in inputs)]
        for phase, sample in keys:
            row = dict(stage="A", mode="A0", phase=phase, cohort=cohort, sample=sample, latency_seconds=2.0)
            store.put("measurements", ("A", cohort, "A0", phase, sample), row)
            rows.append(dict(row, equal_cpu_text=True))
    result = study.result(rows, [], {"A0": {"status": "COMPLETE"}})
    report_file = original / "EXP-21A.json"
    runner.write_once(report_file, dict(signature=signature, stage="A", result=result))
    saved_report = report_file.read_bytes()
    args = SimpleNamespace(output=original, cache_dir=original / "cache", resume=True)
    with pytest.raises(ValueError, match="inputs"):
        runner.resume_output(args, dict(new, inputs={"index": "changed"}), pairs, pilot)
    identity, recovered = runner.resume_output(args, new, pairs, pilot)
    assert args.output == original / "recovery-v2"
    assert args.cache_dir == args.output / "cache"
    assert identity["recovered_a0"]["manifest_sha256"] == signature
    experiment = study.Study(args, identity, pairs, [], {}, pilot, None, {}, {}, None, recovered)
    monkeypatch.setattr(experiment, "translation", Mock(side_effect=AssertionError))
    for cohort, inputs in (("pilot", pilot), ("full", pairs)):
        assert experiment.translate_phase("A0", cohort, inputs) == recovered[cohort]
        assert experiment.translate_phase("A0", cohort, inputs) == recovered[cohort]
    assert report_file.read_bytes() == saved_report
    assert experiment.store.get("measurements", ("A", "full", "A0", "warm", "q2"))["latency_seconds"] == 2.0
    experiment.translation.assert_not_called()
    runner.write_once(original / "EXP-21B.json", {"stage": "B"})
    with pytest.raises(ValueError, match="Несовместимый манифест"):
        runner.resume_output(SimpleNamespace(output=original, resume=True), new, pairs, pilot)


def test_reports_compute_paired_speedup_and_plots(tmp_path):
    meta = {f"q{i}": dict(category="multi_hop_specific", split="HOLDOUT", component=f"doc{i}") for i in range(3)}
    quality, rows = [], []
    for mode, multiplier in (("H0", 2), ("H2", 1)):
        for i, qid in enumerate(meta):
            rows.append(dict(stage="D", cohort="pilot", mode=mode, sample=qid,
                             phase="warm", latency_seconds=multiplier * (i + 1), packing_seconds=0.1,
                             process_rss_gib=1.5, tree_rss_gib=2.0))
            quality.append(dict(comparison="D/full/H2", role="cpu" if mode == "H0" else "candidate",
                                question_id=qid, method="hybrid_graph",
                                **{metric: 1.0 for metric in ret.QUALITY}))
    report.report(tmp_path, {"D": study.result(rows, quality, {}, selected="H2")}, meta)
    result = json.loads((tmp_path / "results.json").read_bytes())
    assert result["timing"][1]["speedup"] == 2
    assert result["timing"][0]["latency_seconds_p95"] == pytest.approx(5.8)
    assert report.eligible(result["quality"], "D/full/H2", "HOLDOUT", require_ci=True)
    for extension in ("png", "svg", "pdf"):
        assert (tmp_path / "plots" / f"end_to_end_latency.{extension}").stat().st_size > 100


def test_fixed_pilot_and_cli_dry_run(monkeypatch, capsys):
    pairs, meta = [], {}
    for category in runner.p.core.COUNTS:
        for i in range(15):
            qid = f"{category}-{i}"
            pairs.append(dict(question_id=qid, question_type=category, question_ru="а" * i))
            meta[qid] = dict(split="HOLDOUT" if i < 2 else "CALIBRATION")
    pilot = runner.pilot_questions(pairs, meta)
    assert len(pilot) == 30
    assert pilot == runner.pilot_questions(list(reversed(pairs)), meta)
    assert all(meta[row["question_id"]]["split"] == "CALIBRATION" for row in pilot)
    monkeypatch.setattr(runner, "hardware_inventory", lambda *_: {"llama_devices": ""})
    monkeypatch.setattr(runner.hw, "availability", lambda *_: {})
    monkeypatch.setattr(runner, "preflight", lambda *_: (
        {"translation": {"blocks": 32}, "pilot": []}, pairs, (), meta, pilot, None))
    monkeypatch.setattr(runner, "check_other_run", Mock(side_effect=AssertionError))
    assert runner.main(["--dry-run", "--stage", "D"]) == 0
    assert "NOT RUN" in capsys.readouterr().out
    assert subprocess.run([sys.executable, str(ROOT / "scripts/calibration/comp_ret_011.py"), "--help"],
                          capture_output=True, check=True).returncode == 0


def test_profiles_only_one_extra_combination():
    options = study.backend_profiles("A1", ("A1", "B3", "C0"))
    assert [item.name for item in options] == ["H0", "H1", "H2", "H3", "H4"]
    assert options[2] == hw.HardwareProfile("H2", "A1", "B2", "C1")
    assert len(study.backend_profiles("A1", ("A1", "B2", "C1"))) == 4
    assert not runner.benchmark_entry(["-m", "pytest", "tests/test_comp_ret_011.py"])
    assert runner.benchmark_entry(["-u", "scripts/calibration/exp_19_hymt3_translation.py", "--resume"])



def test_sequential_four_stage_mock_pipeline(tmp_path, monkeypatch):
    pairs = [dict(question_id=f"q{i}", question_en=f"English {i}", question_ru=f"Русский {i}")
             for i in range(4)]
    meta = {r["question_id"]: dict(category="multi_hop_specific", split="CALIBRATION" if i < 2 else "HOLDOUT",
                                  component=f"doc-{i}") for i, r in enumerate(pairs)}
    profiles = [SimpleNamespace(method="hybrid_graph", key="frozen-hg", profile={"top_k": 2}),
                SimpleNamespace(method="dense", key="frozen-dense", profile={"top_k": 2})]
    quality = {name: 1.0 for name in ret.QUALITY}
    text = {r["question_id"]: dict(text=r["question_en"], raw=r["question_en"]) for r in pairs}
    archive = (text, {(r["question_id"], profile.method): quality for r in pairs for profile in profiles})
    matrix = np.zeros((40, 384), dtype=np.float64)
    matrix[:, 0] = 1
    window = {"document_id": "doc", "text_sha256": "fixture", "start": 0, "end": 7, "text": "fixture"}
    runtime = SimpleNamespace(
        baseline=SimpleNamespace(chunks=[dict(id=str(i), text="fixture") for i in range(len(matrix))]),
        provenance={"selected": {"dense": {"cosine": 0.8}}},
        timings=SimpleNamespace(snapshot=lambda: {}),
    )

    class FixtureRetrieval:
        dense = matrix
        embedding = object()
        linker = SimpleNamespace(vectors=np.stack((matrix, matrix)))

        def configure(self, encoder, vector):
            self.encoder = encoder

        def prepare(self, qid, value):
            assert value == text[qid]["text"]
            return value

        def context(self, state, trial):
            assert state.startswith("English")
            return {"windows": [window]}, {"retrieval_seconds": 0.002, "packing_seconds": 0.001}

        def restore_context(self, refs):
            assert refs == ret.window_references([window])
            return {"windows": [window]}

        async def score(self, qid, profile, context):
            assert context["windows"] == [window]
            return dict(quality, context_sha256="fixture")

    retrieval = FixtureRetrieval()
    retrieval.runtime = runtime
    factory = fixture_study(tmp_path)
    factory.resources.metrics.return_value = {"process_rss_gib": 1.0, "tree_rss_gib": 2.0}
    factory.args.profile = None
    factory.pairs, factory.profiles, factory.meta, factory.pilot = pairs, profiles, meta, pairs[:2]
    factory.archive = archive
    factory.ort = {ort.DML: Mock(), ort.VITIS: Mock(check=Mock(side_effect=hw.Unsupported("fixture unsupported")))}

    def translator(stack, mode, label):
        def translate(question):
            suffix = question.rsplit(" ", 1)[-1]
            value = f"English {suffix}"
            return dict(text=value, accepted=True, raw=value, latency_seconds=2 if mode == "A0" else 1,
                        technical_seconds=0.001, prompt_tps=100, generation_tps=30)
        return SimpleNamespace(translate=translate, evidence={"log": "fixture"}), {"cold_load_seconds": 1}, lambda: None

    def embedding(stack, mode, label):
        if mode == "B3":
            raise hw.Unsupported("fixture unsupported")
        return SimpleNamespace(sessions={}, setup_seconds=0, model=None, prepare_torch=lambda: None,
                               encode=lambda batch: np.tile(matrix[0], (len(batch), 1)),
                               measure=lambda batch: (np.tile(matrix[0], (len(batch), 1)),
                                                      dict(latency_seconds=1, inference_seconds=0.5)))

    def vector(stack, mode, label):
        if mode == "C2":
            raise hw.Unsupported("fixture unsupported")
        return hw.ExactVectorSearch()

    monkeypatch.setattr(factory, "retrieval", lambda *_: retrieval)
    monkeypatch.setattr(factory, "translation", translator)
    monkeypatch.setattr(factory, "embedding", embedding)
    monkeypatch.setattr(factory, "vector", vector)
    monkeypatch.setattr(study, "faster", lambda rows, cohort, mode, base: mode == "H2" and base == "H0")
    with ExitStack() as stack:
        results = {stage: getattr(factory, stage.lower())(stack) for stage in "ABC"}
        results["D"] = factory.d(stack, results)
    assert results["A"]["details"]["selected_gpu"] == "A1"
    assert all(r["origin"] == "COMP-RET-010C" for r in results["A"]["quality"])
    assert results["B"]["details"]["backends"]["B1"]["status"] == "COMPLETE"
    assert results["B"]["details"]["backends"]["B3"]["status"] == "UNSUPPORTED"
    assert results["C"]["details"]["backends"]["C2"]["status"] == "UNSUPPORTED"
    assert results["D"]["details"]["backends"]["H3"]["status"] == "UNSUPPORTED"
    assert results["D"]["details"]["selected"] == "H2"
    assert any(r["comparison"] == "D/full/H2" and r["question_id"] == "q3" for r in results["D"]["quality"])
    report.report(tmp_path, results, meta)
    assert (tmp_path / "report_manifest.json").is_file()
    assert len(list((tmp_path / "plots").glob("*"))) == 36
