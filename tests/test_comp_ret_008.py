import asyncio
from collections import Counter
from decimal import Decimal
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace

import httpx
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))

from calibration import ofat_runner
from calibration.groq_study import controls, design, overlap, provider, reporting, runner
from calibration.groq_study.quota import DailyQuota, Deferred, Quotas, round_robin
from calibration.ofat_plan import digest
from calibration.ofat_report import save_json
from calibration.retrieval_profiles import load_frozen_profiles
from calibration.translation_study import core, reporting as multilingual, runner as reuse


ROLE = dict(confirmed=True,model_id="openai/gpt-oss-20b",provider="groq",revision=None)
MODE = provider.MODES[0]
QUESTION = "Как ХОБЛ влияет на показатели при 20 mg?"


def source_pairs():
    return core.dataset(ofat_runner.parser("test").parse_args([]).questions_file)[0]


def test_frozen_questions_profiles_and_replayed_controls():
    pairs = source_pairs()
    profiles = load_frozen_profiles()
    assert len(pairs) == 300 and len(profiles) == 6
    assert all(item.profile["top_k"] == 20 and item.profile["budget"] == 8192 for item in profiles)
    rows, translations, meta = controls.load(pairs,profiles)
    assert len(rows)==5400 and len(translations)==600 and meta["commit"]==controls.SOURCE_COMMIT
    assert {row["mode"] for row in rows}==set(controls.BASELINES)
    assert {row["key"] for row in rows}=={trial.key for trial in profiles}


def test_prompts_and_cache_isolation():
    prompts = provider.prompts()
    assert len(set(prompts.values()))==3
    assert all("Do not answer the question" in text for text in prompts.values())
    assert "Do not perform query expansion" in prompts[provider.MODES[-1]]
    identity = {"model":"x","prompts":{mode:digest(text) for mode,text in prompts.items()}}
    key=provider.cache_key(QUESTION,MODE,identity)
    assert key != provider.cache_key(QUESTION,provider.MODES[1],identity)
    assert key != provider.cache_key(QUESTION,MODE,identity | {"model":"y"})
    assert key != provider.cache_key(QUESTION+"?",MODE,identity)
    assert provider.estimated_usd(1_000_000,1_000_000)==Decimal(".53")
    assert provider.estimated_usd(None,8) is None


def test_role_selection_blocks_example_and_non_groq(tmp_path):
    p=tmp_path/"groq.example.yaml"
    p.write_text("enabled: false\nroles:\n  analyst: {model_id: openai/gpt-oss-20b}\n",encoding="utf-8")
    assert not provider.analyst(tmp_path,p)["confirmed"]
    q=tmp_path/"actual.yaml"
    q.write_text("enabled: true\nroles:\n  analyst: {model_id: openai/gpt-oss-20b}\n",encoding="utf-8")
    provider.require_supported(provider.analyst(tmp_path,q))
    with pytest.raises(ValueError):
        provider.require_supported(ROLE | {"model_id":"other"})


def test_dry_run_and_estimate_never_use_network(tmp_path, monkeypatch, capsys):
    def forbidden(*_args,**_kwargs):
        pytest.fail("dry-run/estimate attempted Groq")
    monkeypatch.setattr(provider,"api_key",forbidden)
    monkeypatch.setattr(provider,"build_provider",forbidden)
    for mode in ("--dry-run","--estimate"):
        assert runner.main([mode,"--output",str(tmp_path)])==0
        data=json.loads(capsys.readouterr().out)
        assert data["plan"]["logical_api_requests"]==900
        assert data["plan"]["total_observations"]==10800
    assert not list(tmp_path.iterdir())


def test_key_sources_and_empty_fallback(tmp_path, monkeypatch):
    research, main = tmp_path/"research", tmp_path/"main"
    research.mkdir()
    main.mkdir()
    monkeypatch.setattr(provider,"ROOT",research)
    monkeypatch.delenv("GROQ_API_KEY",raising=False)
    with pytest.raises(ValueError,match=r"\.env корня RESEARCH"):
        provider.api_key(main)
    (main/".env.secrets").write_text("GROQ_API_KEY=main-test-value\n",encoding="utf-8")
    assert provider.api_key(main) == "main-test-value"
    (research/".env").write_text('export GROQ_API_KEY="research-test-value"\n',encoding="utf-8-sig")
    assert provider.api_key(main) == "research-test-value"
    monkeypatch.setenv("GROQ_API_KEY","  ")
    assert provider.api_key(main) == "research-test-value"
    monkeypatch.setenv("GROQ_API_KEY"," session-test-value ")
    assert provider.api_key(main) == "session-test-value"
    with pytest.raises(ValueError,match="неверный формат"):
        provider.api_key(main,research_only=True)
    (research/".env").write_text("GROQ_API_KEY=gsk_synthetic_fixture\n",encoding="utf-8")
    assert provider.api_key(main,research_only=True) == "gsk_synthetic_fixture"


def test_missing_key_creates_no_run_files(tmp_path, monkeypatch, capsys):
    def missing_key(_,**kwargs):
        assert kwargs["research_only"]
        raise ValueError("GROQ_API_KEY missing")

    monkeypatch.setattr(provider,"analyst",lambda *_: ROLE)
    monkeypatch.setattr(provider,"api_key",missing_key)
    result = runner.main(["--output",str(tmp_path),"--allow-groq","--rpm","1","--tpm","5000",
                          "--max-api-tokens","5000","--max-cost-usd","1"])
    assert result == 1
    assert "GROQ_API_KEY missing" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_fresh_entrypoint_resolves_storage_and_quota_from_comparison_checkout(tmp_path):
    parser = runner.parser()
    comparison = parser.parse_args([]).comparison_root
    if not (comparison/"src/cgraph/comparison/storage.py").is_file():
        pytest.skip("Требуется локальный comparison checkout")
    bootstrap = """
import sys
from pathlib import Path
sys.path.insert(0, "scripts")
from calibration.groq_study import runner

def check_runtime(args, *_data, api_key):
    from cgraph import corpus200_ragas_api
    from cgraph.comparison import storage
    from calibration.groq_study import quota

    source = args.comparison_root.resolve() / "src"
    assert Path(storage.__file__).resolve().is_relative_to(source)
    assert Path(corpus200_ragas_api.__file__).resolve().is_relative_to(source)
    assert quota.RateLimiter is corpus200_ragas_api.RateLimiter
    assert api_key == "fixture-only"
    raise quota.DailyQuota("synthetic quota pause")

runner.provider.analyst = lambda *_: dict(confirmed=True, model_id="openai/gpt-oss-20b")
runner.provider.api_key = lambda *_, **_options: "fixture-only"
runner.execute = check_runtime
sys.exit(runner.main(["--allow-groq", "--max-cost-usd", "2", "--output", sys.argv[1]]))
"""
    result = subprocess.run([sys.executable,"-c",bootstrap,str(tmp_path)],capture_output=True,encoding="utf-8",
                            errors="replace",cwd=runner.ROOT,check=False)
    assert result.returncode == 75, result.stderr
    assert "synthetic quota pause" in result.stderr
    assert not list(tmp_path.iterdir())


def response(translation="How does COPD affect the metrics at 20 mg?",finish="stop"):
    return httpx.Response(200,json={"model":"openai/gpt-oss-20b","choices":[{"finish_reason":finish,
        "message":{"role":"assistant","content":json.dumps({"translation":translation}),"reasoning":"not in output"}}],
        "usage":{"prompt_tokens":50,"completion_tokens":12,"completion_tokens_details":{"reasoning_tokens":3}}})


def mock_run(tmp_path, handler, *, attempts=2, timeout=1, max_requests=5, verify_stop=False):
    groq,runtime,translation,inference = provider.main_modules(core.MAIN)
    limits=provider.Limits(1,100,100000,max_requests,100000,Decimal("1"),attempts,timeout)

    async def work():
        async with httpx.AsyncClient(base_url="https://api.groq.com",transport=httpx.MockTransport(handler)) as client:
            adapter=provider.build_provider(client,groq,runtime,role=ROLE,key="test-only",limits=limits,
                                            ledger=tmp_path/"ledger.json",identity="mock")
            return await provider.one_translation(adapter,translation,inference,provider.prompts()[MODE],
                                                 QUESTION,MODE,"k")
    result=asyncio.run(work())
    if verify_stop:
        with pytest.raises(inference.InferenceUnavailable,match="budget exhausted"):
            asyncio.run(work())
    return result


def test_request_contains_only_system_and_question_and_uses_strict_schema(tmp_path):
    count=[]

    def handler(request):
        count.append(1)
        body=json.loads(request.content)
        assert body["messages"]==[{"role":"system","content":provider.prompts()[MODE]},
                                  {"role":"user","content":QUESTION}]
        assert body["response_format"]["json_schema"]["strict"] is True
        assert body["response_format"]["json_schema"]["schema"]["additionalProperties"] is False
        assert body["reasoning_effort"]=="low" and body["include_reasoning"] is False
        assert body["temperature"]==0 and body["max_completion_tokens"]==512
        return response()

    result=mock_run(tmp_path,handler,max_requests=1,verify_stop=True)
    assert count==[1]
    assert result["status"]=="validation_rejected" and result["potential_false_rejection"]
    assert result["raw_translation"].startswith("How does COPD") and result["translated_en"] is None
    assert result["reasoning_tokens"]==3 and "not in output" not in repr(result)


def test_429_retry_truncation_and_timeout(tmp_path):
    queue=[httpx.Response(429,headers={"Retry-After":"0"}),response(finish="length")]
    result=mock_run(tmp_path,lambda _:queue.pop(0))
    assert result["requests"]==2 and result["rate_limit_errors"]==1 and result["retries"]==1
    assert result["status"]=="truncated" and result["translated_en"] is None
    import asyncio as aio

    async def slow(_):
        await aio.sleep(.1)
        return response()

    timed=mock_run(tmp_path,slow,timeout=.01,attempts=1)
    assert timed["temporary"] and timed["status"]=="api_error"
    assert timed["estimated_cost_usd"] is None


def test_invalid_api_configuration_fails_before_remaining_questions(tmp_path):
    with pytest.raises(RuntimeError,match="HTTP 401"):
        mock_run(tmp_path,lambda _:httpx.Response(401))


def test_unknown_format_and_cache_resume(tmp_path):
    bad = httpx.Response(200,json={"choices":[{"finish_reason":"stop",
                 "message":{"role":"assistant","content":"{}"}}]})
    result=mock_run(tmp_path,lambda _:bad)
    assert result["status"]=="format_error" and result["raw_translation"] is None
    path=tmp_path/"translations.jsonl"
    pairs = [dict(question_id="q",question_type="test")]
    rows=[dict(row,temporary=False) for row in design.assignments(pairs)]
    path.write_bytes(reuse.jsonl_bytes(rows))
    stamp=dict(signature="s",records=3,translations_sha256=runner.file_hash(path))
    save_json(tmp_path/"translation_complete.json",{"payload":stamp,"sha256":digest(stamp)})
    assert runner.translations_for_retrieval(tmp_path,"s",pairs)==rows
    with pytest.raises(ValueError):
        runner.translations_for_retrieval(tmp_path,"other",pairs)


def test_latin_assignment_is_stratified_and_keys_include_model():
    pairs=source_pairs()
    matrix=design.assignments(pairs)
    assert design.assignments(list(reversed(pairs)))==matrix
    assert len(matrix)==900
    assert set(Counter((r["model_id"],r["prompt_id"]) for r in matrix).values())=={100}
    sizes=Counter((r["question_type"],r["model_id"],r["prompt_id"]) for r in matrix)
    assert sizes["single_hop_specific",design.MODELS[0],"P1"]==20
    for row in pairs:
        jobs=[job for job in matrix if job["question_id"]==row["question_id"]]
        assert {j["mode"] for j in jobs}==set(provider.MODES)
        assert {j["model_id"] for j in jobs}==set(design.MODELS)
    job=matrix[0]
    assert runner.translation_key("тест",job,{}) != runner.translation_key("тест",dict(job,model_id=design.MODELS[1]),{})


def test_translation_checks_catalog_before_installing_quota_hooks(tmp_path, monkeypatch):
    def save(path, values):
        save_json(path,{"payload":values,"sha256":digest(values)})

    monkeypatch.setitem(sys.modules,"cgraph.comparison.storage",SimpleNamespace(save=save))
    args=runner.parser().parse_args(["--independent-quotas","--allow-groq","--max-cost-usd","2"])
    requests=[]

    def handler(request):
        requests.append(request.method)
        if request.method=="GET":
            assert request.url.path=="/openai/v1/models"
            return httpx.Response(200,json={"data":[{"id":model} for model in design.MODELS]})
        body=json.loads(request.content)
        if body["model"]==design.MODELS[2]:
            assert body["reasoning_format"]=="hidden" and "include_reasoning" not in body
        payload=response().json()
        payload["model"]=body["model"]
        return httpx.Response(200,json=payload)

    client_type=httpx.AsyncClient
    monkeypatch.setattr(httpx,"AsyncClient",lambda **kwargs:client_type(transport=httpx.MockTransport(handler),**kwargs))
    pairs=[dict(question_id="q",question_type="test",question_ru=QUESTION)]
    rows=asyncio.run(runner.translate(args,pairs,provider.prompts(),{"role":ROLE},tmp_path,"s",
                                      lambda:None,api_key="test-only"))
    assert requests==["GET","POST","POST","POST"]
    qwen=next(row for row in rows if row["model_id"]==design.MODELS[2])
    assert Decimal(qwen["estimated_cost_usd"])==Decimal("0.000088")
    assert runner.translations_for_retrieval(tmp_path,"s",pairs)==rows


@pytest.mark.parametrize("attempted",[False,True])
def test_catalog_fix_recovers_only_a_pre_request_manifest(tmp_path, monkeypatch, attempted):
    def save(path, values):
        save_json(path,{"payload":values,"sha256":digest(values)})

    monkeypatch.setitem(sys.modules,"cgraph.comparison.storage",SimpleNamespace(save=save,checked=runner.sealed))
    path=tmp_path/"manifest.json"
    previous={"code":{"runner.py":runner.PRE_CATALOG_FIX_RUNNER_SHA256},"assignment_sha256":"same"}
    plan=dict(previous,code={"runner.py":"updated"})
    save(path,previous)
    with sqlite3.connect(tmp_path/"quota_0.sqlite") as db:
        db.execute("CREATE TABLE attempts(id INTEGER)")
        if attempted:
            db.execute("INSERT INTO attempts VALUES (1)")
    backup=tmp_path/"manifest.before-catalog-fix.json"
    if attempted:
        with pytest.raises(ValueError,match="Несовместимый манифест"):
            runner.write_run_manifest(path,plan,resume=True)
        assert runner.sealed(path)==previous
        assert not backup.exists()
    else:
        assert runner.write_run_manifest(path,plan,resume=True)==plan
        assert runner.sealed(backup)==previous


def test_unavailable_catalog_model_stops_before_translation():
    async def work():
        def handler(request):
            assert request.method=="GET"
            return httpx.Response(200,json={"data":[{"id":model} for model in design.MODELS[:2]]})
        async with httpx.AsyncClient(base_url="https://api.groq.com",transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(RuntimeError,match=design.MODELS[2]):
                await runner.verify_available(client,"test-only")
    asyncio.run(work())


def test_cell_retention_uses_matched_control_questions():
    meta = {"a":{"category":"multi_hop_specific","component":"d1"},
            "b":{"category":"multi_hop_specific","component":"d2"}}
    rows = [dict(question_id=q,method="bm25",mode=core.EN,metrics={reporting.PRIMARY:float(q=="a")})
            for q in meta]
    rows.append(dict(question_id="a",method="bm25",mode=MODE,model_id=design.MODELS[0],prompt_id="P1",
                    metrics={reporting.PRIMARY:1.0}))
    row=next(row for row in reporting.cells(rows,meta) if row["group"]=="multi_hop")
    assert row["n"]==1 and row["control_are"]==1 and row["retention"]==1


def test_round_robin_keeps_other_models_and_persists_429(tmp_path):
    args=runner.parser().parse_args(["--independent-quotas"])
    now=1000
    a,b,_=design.MODELS
    completed=[]
    response=httpx.Response(429,headers={"retry-after":"3600","x-ratelimit-remaining-requests":"0",
                                       "x-ratelimit-reset-requests":"1h","x-ratelimit-limit-requests":"100"})
    with Quotas(tmp_path,args,clock=lambda:now) as quota:
        async def work(model):
            attempts=quota.reserve(model,100)
            quota.finish(attempts,response if model==a else None)
            if model==a:
                raise Deferred("test")
            completed.append(model)
        with pytest.raises(DailyQuota):
            asyncio.run(round_robin({a:[a],b:[b]},lambda job:quota.blocks(job,100),work,clock=lambda:now))
    with Quotas(tmp_path,args,clock=lambda:now) as quota:
        assert quota.blocks(a,100)
        assert not quota.blocks(b,100)
    assert completed==[b]


def test_overlap_and_paired_denominator():
    assert overlap.set_overlap([],[])["jaccard"] is None
    assert overlap.set_overlap(["s1","s2"],["s2","s3"])["jaccard"]==pytest.approx(1/3)
    assert overlap.ranking_overlap(["a","b"],["b","a"])["mean_absolute_rank_shift"]==1
    assert overlap.embedding_distances([1,0],[0,2])["normalized_euclidean"]==pytest.approx(2**.5)
    meta={"q1":{"category":"multi_hop_specific","component":"d1"},
          "q2":{"category":"multi_hop_specific","component":"d2"}}
    profile=load_frozen_profiles()[0].record()
    rows=[]
    trial=load_frozen_profiles()[0]
    for mode in runner.MODES:
        for qid in meta:
            row=reuse.failed_row({"question_id":qid},trial,"format_error","translation_failed")
            if qid=="q1" or mode==core.EN:
                row["metrics"]["all_required_evidence"]=1
                row["status"]="ok"
            rows.append(dict(row,method="bm25",mode=mode))
    cfg=dict(experiment="EXP-18",spec=dict(modes=runner.MODES),profiles=[profile])
    summary,_=multilingual.architecture_summary(cfg,rows,meta)
    target=next(r for r in summary if (r["mode"],r["group"],r["metric"])==(MODE,"multi_hop","all_required_evidence"))
    assert target["n"]==2 and target["mean"]==.5
    paired=reporting.paired(rows,meta)
    assert any(r["baseline"]==controls.MARIAN_2 and r["mode"]==MODE and r["n"]==2 for r in paired)


def test_continuous_latency_fanout_and_resume(tmp_path, monkeypatch):
    def save(path, values):
        save_json(path,{"payload":values,"sha256":digest(values)})

    monkeypatch.setitem(sys.modules,"cgraph.comparison.storage",SimpleNamespace(save=save))
    gold = {"question_id":"q"}
    pair = {**gold,"question_en":"What changed?","question_ru":"Что изменилось?"}
    profiles = load_frozen_profiles()
    runtime = SimpleNamespace(dataset=[gold],cache=SimpleNamespace(packed_at=lambda _:perf_counter()))
    calls = []

    class SyntheticRun:
        def __init__(self,*_):
            pass

        async def evaluate(self,trial):
            calls.append(trial.method)
            row = reuse.failed_row(gold,trial,None,"ok")
            return dict(row,context_key="context")

    async def translate(_args,pairs,_prompts,_identity,_folder,_signature,_guard,consume,*,api_key):
        rows = [dict(mode=mode,translated_en="What changed?",api_seconds=0.1) for mode in provider.MODES]
        for row in rows:
            await consume(pairs[0],row["mode"],row,perf_counter())
        return rows

    monkeypatch.setattr(runner,"translate",translate)
    monkeypatch.setattr(runner,"QuestionRun",SyntheticRun)
    monkeypatch.setattr(reuse,"evidence_steps",lambda *_: [])
    controls_rows = [dict(question_id="q",method=trial.method,mode=mode,key=trial.key)
                     for trial in profiles for mode in controls.BASELINES]
    args = SimpleNamespace(workers=2)
    values = (args,tmp_path,runtime,[pair],profiles,controls_rows,{}, "v1","signature",lambda:None)
    result,_ = asyncio.run(runner.continuous(*values,api_key="test-only"))
    assert len(result["rows"])==36 and len(calls)==18
    assert all(row["timing"]["fresh_end_to_end_wall_seconds"]>=0
               for row in result["rows"] if row["mode"] in provider.MODES)
    assert asyncio.run(runner.continuous(*values,api_key="test-only"))[0]==result and len(calls)==18


def test_synthetic_plot_exports_all_formats(tmp_path):
    paths = reporting.charts(tmp_path,[],[dict(mode=MODE,group="multi_hop",translation_success=1,
                      api_seconds=.25,estimated_cost_usd=.01,bleu=0,chrf=0,semantic_similarity=.7)],[],
                      dict(rows=[],embedding_overlap=[],entity_overlap=[],path_overlap=[]),[],runner.MODES)
    assert {Path(path).suffix for path in paths}=={".png",".svg",".pdf"}
    assert all((tmp_path/path).is_file() for path in paths)
