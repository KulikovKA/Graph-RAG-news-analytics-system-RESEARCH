import asyncio
from contextlib import contextmanager
import json
from pathlib import Path
import re
import struct
import sys
from types import SimpleNamespace

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/calibration"))

import build_hymt3_translation_report as reporting  # noqa: E402
import exp_19_hymt3_translation as run  # noqa: E402
from calibration import hymt3_local as local  # noqa: E402
from calibration.groq_study import controls  # noqa: E402


def gguf_string(value):
    data = value.encode()
    return struct.pack("<Q", len(data)) + data


def test_gguf_header_and_inventory(tmp_path, monkeypatch):
    path = tmp_path / "Hy-MT3-1.8B/Hy-MT3-1.8B-Q4_K_M.gguf"
    path.parent.mkdir()
    content = (struct.pack("<4sIQQ", b"GGUF", 3, 1, 2)
               + gguf_string("tokenizer.chat_template") + struct.pack("<I", 8) + gguf_string("template")
               + gguf_string("general.file_type") + struct.pack("<II", 4, 15) + b"tensor")
    path.write_bytes(content)
    sha = local.file_hash(path)
    (tmp_path / "hy-mt3-sha256.csv").write_text(f"Algorithm,Hash,Path\nSHA256,{sha},{path}\n", encoding="utf-8")
    monkeypatch.setattr(local, "MODELS", {"Q4": ("1.8B", "Q4_K_M", len(content), sha)})
    assert local.inventory(tmp_path)["Q4"]["metadata"]["tokenizer.chat_template"] == "template"
    path.write_bytes(content[:-1] + b"x")
    with pytest.raises(ValueError, match="SHA-256"):
        local.inventory(tmp_path)
    path.write_bytes(b"GGUF\x03")
    with pytest.raises(ValueError, match="GGUF"):
        local.gguf_metadata(path)


@pytest.fixture
def policy():
    return SimpleNamespace(
        _PROTECTED=re.compile(r"\b(?:ХОБЛ|COPD|20 mg)\b"),
        _valid=lambda source, result: sorted(re.findall(r"ХОБЛ|COPD|20 mg", source)) ==
        sorted(re.findall(r"ХОБЛ|COPD|20 mg", result)),
    )


@pytest.mark.parametrize(("text", "finish", "status"), [
    ("Does COPD affect 20 mg?", "stop", "validation_rejected"),
    ("Does ХОБЛ affect 20 mg?", "length", "truncated"),
    ("<|suffix|>Does ХОБЛ affect 20 mg?", "stop", "format_error"),
])
def test_request_validation_and_no_gold(policy, text, finish, status):
    question = "Как ХОБЛ влияет на 20 mg?"

    def handle(request):
        body = json.loads(request.content)
        assert request.url.path == "/v1/chat/completions"
        assert body.pop("messages") == [{"role": "user", "content": local.PROMPT + question}]
        assert body == local.GENERATION
        return httpx.Response(200, json={"choices": [{"finish_reason": finish, "message": {"content": text}}]})

    with httpx.Client(base_url="http://127.0.0.1", transport=httpx.MockTransport(handle)) as client:
        result = local.translate(client, question, policy)
    assert result["status"] == status and result["translated_en"] is None
    if "COPD" in text:
        assert result["potential_false_rejection"] and result["protected_missing"] == {"ХОБЛ": 1}


@pytest.mark.parametrize("timeout", [False, True])
def test_protocol_and_timeout_are_retryable(policy, timeout):
    def handle(request):
        if timeout:
            raise httpx.ReadTimeout("timeout", request=request)
        return httpx.Response(200, json={"choices": []})

    with httpx.Client(base_url="http://127.0.0.1", transport=httpx.MockTransport(handle)) as client:
        with pytest.raises(httpx.ReadTimeout if timeout else ValueError):
            local.translate(client, "Вопрос?", policy)


@pytest.mark.parametrize("failure", [None, KeyboardInterrupt, MemoryError])
def test_server_lifecycle(tmp_path, monkeypatch, failure):
    class Process:
        stopped = False

        def poll(self):
            return 0 if self.stopped else None

        def terminate(self):
            self.stopped = True

        def wait(self, timeout=None):
            assert self.stopped

    process = Process()

    def spawn(command, **kwargs):
        assert "127.0.0.1" in command and "model.gguf" in command and "--jinja" in command
        assert kwargs["env"]["LLAMA_API_KEY"]
        return process

    def client(**kwargs):
        assert kwargs["trust_env"] is False
        return httpx.Client(**kwargs, transport=httpx.MockTransport(lambda request: httpx.Response(200)))

    monkeypatch.setattr(local.subprocess, "Popen", spawn)
    monkeypatch.setattr(local, "httpx", SimpleNamespace(Client=client))
    monkeypatch.setattr(local, "process_tree_rss", lambda: 1024)
    monkeypatch.setattr(local.psutil, "virtual_memory", lambda: SimpleNamespace(available=4 * local.GIB))
    args = SimpleNamespace(output=tmp_path, min_free_gib=0, max_rss_gib=1)
    settings = dict(threads=1, threads_batch=1, context_size=2048, batch_size=512, gpu_offload=0, parallel=1)

    def exercise():
        with local.serve(Path("llama-server"), {"path": "model.gguf"}, settings, args, tmp_path / "server.log") as (
                _, stats, guard):
            assert stats["peak_tree_rss_bytes"] == 1024
            if failure is MemoryError:
                monkeypatch.setattr(local, "process_tree_rss", lambda: 2 * local.GIB)
                guard()
            elif failure:
                raise failure

    if failure:
        with pytest.raises(failure):
            exercise()
    else:
        exercise()
    assert process.stopped


def test_cache_hits_resume_and_model_isolation(tmp_path, monkeypatch, policy):
    mode = next(iter(local.MODELS))
    model = dict(model_id="test", gguf_sha256="q4", quantization="Q4",
                 metadata={"tokenizer.chat_template": "template"})
    other = dict(model, quantization="Q8")
    config = dict(server={})
    assert run.cache_key(model, config, "вопрос") != run.cache_key(other, config, "вопрос")
    monkeypatch.setattr(run.local, "MODELS", {mode: None})
    monkeypatch.setattr(run.core, "load_main", lambda _: policy)
    calls = []

    def translate(client, question, validator):
        calls.append(question)
        return dict(temporary=False, special_tokens=False, finish_reason="stop", translated_en="Question?")

    @contextmanager
    def serve(*args):
        def handle(request):
            return httpx.Response(200, json={"prompt": local.PROMPT + local.WARMUP})

        with httpx.Client(base_url="http://127.0.0.1", transport=httpx.MockTransport(handle)) as client:
            yield client, {}, lambda: None

    monkeypatch.setattr(local, "translate", translate)
    monkeypatch.setattr(local, "serve", serve)
    pairs = [dict(question_id=str(i), question_type="test", question_ru="Вопрос?") for i in range(2)]
    args = SimpleNamespace(parallel=1)
    first = run.translate(tmp_path, pairs, {mode: model}, None, config, "signature", args)
    assert calls == [local.WARMUP, "Вопрос?"]
    assert [r["cache_hit"] for r in first] == [False, True]
    assert run.translate(tmp_path, pairs, {mode: model}, None, config, "signature", args) == first
    (tmp_path / "translation_complete.json").unlink()
    key = ["1", mode, first[1]["cache_key"]]
    (tmp_path / "translation_checkpoints" / f"{run.digest(key)}.json").unlink()
    assert run.translate(tmp_path, pairs, {mode: model}, None, config, "signature", args) == first
    assert calls == [local.WARMUP, "Вопрос?"]


def test_failed_translation_stays_in_denominator():
    trial = SimpleNamespace(key="key", method="dense")
    pair = dict(question_id="q", question_en="Question?")
    mode = next(iter(local.MODELS))
    packet = asyncio.run(run.exp18.evaluate_question(
        None, dict(question_id="q"), pair, [trial], {("q", mode): dict(translated_en=None,
        status="validation_rejected", api_seconds=1)}, {}, {}, None, False, lambda: None, only_mode=mode))
    assert packet["rows"][0]["metrics"]["all_required_evidence"] == 0
    assert packet["rows"][0]["status"] == "translation_failed"


def test_paired_statistics_and_factorial():
    meta = {"q1": dict(category="multi_hop_specific", component=1),
            "q2": dict(category="multi_hop_abstract", component=2)}
    modes = (*controls.BASELINES, *local.MODELS)
    outcomes = (1, 0, 0, 0, 1, 1, 1)
    rows = [dict(question_id=qid, method="dense", mode=mode, metrics={"all_required_evidence": value})
            for qid in meta for mode, value in zip(modes, outcomes, strict=True)]
    factorial = {r["effect"]: r for r in reporting.factorial(rows, meta) if r["group"] == "multi_hop"}
    assert {key: value["delta_are"] for key, value in factorial.items()} == {
        "size": .5, "quantization": .5, "interaction": -1,
    }
    pairs = reporting.common.paired(rows, meta, labels=local.MODELS)
    result = next(r for r in pairs if r["cohort"] == "multi_hop" and r["baseline"] == controls.MARIAN_2
                  and r["mode"] == list(local.MODELS)[1])
    assert (result["n"], result["delta"], result["ci_low"], result["ci_high"]) == (2, 1, 1, 1)
