"""План, перевод и retrieval EXP-18 с явным разрешением Groq."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from decimal import Decimal
import json
import os
from pathlib import Path
import shutil
import sqlite3
import sys
from time import perf_counter, process_time

from calibration import ofat_runner as ofat
from calibration.comp_ret_006 import check_runtime
from calibration.interactions.cache import evaluator_version, existing_keys, file_hash
from calibration.interactions.plan import DEFAULT_CACHE
from calibration.ofat_evaluate import QuestionRun
from calibration.ofat_plan import digest
from calibration.ofat_report import atomic_bytes, sealed
from calibration.retrieval_profiles import REGISTRY, load_frozen_profiles
from calibration.translation_study import core, runner as reuse
from comp_ret_004_retrieval import DiskCache, Timings
from run_comp_ret_004 import GIB, ResourceGuard
from . import controls, design, overlap, provider


ROOT = core.ROOT
OUTPUT = ROOT / "artifacts/comparison/COMP-RET-008-GROQ-LATIN"
SCHEMA = "comp-ret-008-groq-latin-v1"
MODES = (*controls.BASELINES, *provider.MODES)
PRE_CATALOG_FIX_RUNNER_SHA256 = "32ce2fc650cdb0eaf8c76d26c6270696b4594baf297960f79ae4c70d330fa676"


def parser():
    cli = ofat.parser("EXP-18")
    cli.description = "COMP-RET-008 · Groq RU -> EN"
    cli.set_defaults(output=OUTPUT, cache_dir=DEFAULT_CACHE)
    cli.add_argument("--phase", choices=("translation", "retrieval", "fresh-latency"), default="translation")
    cli.add_argument("--translator-main", type=Path, default=core.MAIN)
    cli.add_argument("--analyst-config", type=Path)
    cli.add_argument("--allow-groq", action="store_true")
    cli.add_argument("--fresh-latency", action="store_true")
    cli.add_argument("--concurrency", type=int, choices=(1,), default=1)
    for metric,default in (("rpm",10),("rpd",100),("tpm",8000),("tpd",200000)):
        cli.add_argument("--"+metric,type=int,default=default)
        cli.add_argument("--org-"+metric,type=int,default=default)
    cli.add_argument("--independent-quotas",action="store_true")
    cli.add_argument("--max-requests", type=int, default=1200)
    cli.add_argument("--max-api-tokens", type=int, default=3000000)
    cli.add_argument("--max-cost-usd", type=Decimal, default=Decimal("1"))
    cli.add_argument("--attempts", type=int, default=3)
    cli.add_argument("--api-timeout", type=float, default=30)
    return cli


def cached_keys(path, keys):
    wal = path.with_name(path.name+"-wal")
    if not path.is_file() or wal.is_file() and wal.stat().st_size:
        return set()
    with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro&immutable=1", uri=True)) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='cache'").fetchone():
            return set()
        return existing_keys(db, SCHEMA+":", "groq_translation", keys)


def translation_key(question, assignment, identity):
    return provider.cache_key(question,assignment["mode"],dict(identity,model_id=assignment["model_id"]))


def estimate(pairs, prompts, identity, cache, fresh=False):
    questions = {q["question_id"]:q["question_ru"] for q in pairs}
    matrix = design.assignments(pairs)
    entries = [(translation_key(questions[row["question_id"]],row,identity),row["model_id"],
                provider.request_bound(questions[row["question_id"]],prompts[row["mode"]],row["model_id"]))
               for row in matrix]
    cached = cached_keys(cache, (key for key, _, _ in entries)) if not fresh else set()
    remaining = [(model,bound) for key,model,bound in entries if key not in cached]
    completion = len(remaining)*512
    inputs = sum(bound for _,bound in remaining)-completion
    by_model = {}
    for model in design.MODELS:
        bounds = [bound for label,bound in remaining if label == model]
        out = len(bounds)*512
        by_model[model] = dict(requests=len(bounds),input_reserve=sum(bounds)-out,output_cap=out,
                              estimated_usd=str(provider.estimated_usd(sum(bounds)-out,out,model)))
    cost = sum(Decimal(row["estimated_usd"]) for row in by_model.values())
    return dict(questions=len(pairs), logical_api_requests=len(entries), cached_translations=len(cached),
                required_initial_requests=len(remaining), new_retrieval_observations=5400, controls=5400,
                total_observations=10800, input_token_reserve=inputs, output_token_cap_total=completion,
                estimated_reserved_usd_without_retries=str(cost),by_model=by_model,
                assignment_sha256=digest(matrix),maximum_single_request_reserve=max((n for _,n in remaining),default=0),
                actual_api_usage=None, actual_quota=None)


def validate_api_args(args, role):
    if not args.allow_groq:
        raise ValueError("Для сетевого этапа укажите --allow-groq")
    provider.require_supported(role)
    if any(getattr(args,prefix+metric) <= 0 for prefix in ("","org_") for metric in ("rpm","tpm","rpd","tpd")):
        raise ValueError("Ограничения квот должны быть положительными")
    limits = provider.Limits(args.concurrency,args.rpm,args.tpm,args.max_requests,args.max_api_tokens,
                             args.max_cost_usd,args.attempts,args.api_timeout)
    limits.check()
    return limits


async def translate(args, pairs, prompts, identity, folder, signature, guard, on_translation=None, *, api_key):
    import httpx
    from cgraph.comparison.storage import save
    from tqdm import tqdm
    from .quota import Quotas, round_robin

    role = identity["role"]
    limits = validate_api_args(args, role)
    if any(provider.request_bound(pair["question_ru"],prompt,max(design.MODELS,key=len)) >
           min(args.tpm,args.tpd,args.org_tpm,args.org_tpd)
           for pair in pairs for prompt in prompts.values()):
        raise ValueError("TPM ниже резерва одного запроса. Проверьте квоту до запуска.")
    groq, runtime, translation, inference = provider.main_modules(args.translator_main)
    disk = DiskCache(folder/"groq_cache.sqlite", Timings(), namespace=SCHEMA+":")
    ledger = folder/"api_usage.json"
    by_id = {pair["question_id"]:pair for pair in pairs}
    jobs = design.assignments(pairs)
    rows = []
    try:
        with Quotas(folder,args) as quota:
            async with httpx.AsyncClient(base_url="https://api.groq.com", trust_env=False,
                                     timeout=limits.timeout) as client:
                # Запрос каталога не использует контекст и лимитер перевода.
                await verify_available(client,api_key)
                adapter = provider.build_provider(client,groq,runtime,role=role,key=api_key,limits=limits,
                                                  ledger=ledger,identity=digest(identity),quota=quota)
                with tqdm(total=len(jobs),desc="Groq RU->EN",unit="запрос") as bar:
                    async def work(job):
                        pair, mode = by_id[job["question_id"]],job["mode"]
                        row = await translate_job(pair,job)
                        rows.append(row)
                        bar.update()

                    async def translate_job(pair, job):
                        return await translation_job(pair,job,adapter,quota,translation,inference,disk,
                            folder,signature,identity,prompts,args.fresh_latency,guard,on_translation)

                    def blocks(job):
                        question = by_id[job["question_id"]]["question_ru"]
                        address = translation_key(question,job,identity)
                        checkpoint = folder/"translation_checkpoints"/f"{digest([job['question_id'],job['mode'],address])}.json"
                        if checkpoint.is_file() or not args.fresh_latency and disk.get("groq_translation",address) is not None:
                            return []
                        return quota.blocks(job["model_id"],provider.request_bound(question,prompts[job["mode"]],job["model_id"]))

                    try:
                        await round_robin({model:[j for j in jobs if j["model_id"] == model]
                                           for model in design.MODELS},blocks,work)
                    finally:
                        from calibration.ofat_report import save_json

                        adapter.budget.persist()
                        save_json(folder/"quota_usage.json",{name:limiter.stats()
                                  for name,limiter in quota.limiters.items()})
    finally:
        disk.db.close()
    atomic_bytes(folder/"translations.jsonl",reuse.jsonl_bytes(rows))
    missing = sum(row["temporary"] for row in rows)
    if missing:
        raise ValueError(f"{missing} временных сбоев. Выполните --phase {args.phase} --resume")
    save(folder/"translation_complete.json",dict(signature=signature,records=len(rows),
                                                  translations_sha256=file_hash(folder/"translations.jsonl")))
    return rows


async def verify_available(client, key):
    import httpx

    try:
        response = await client.get("/openai/v1/models",headers={"Authorization":"Bearer "+key})
    except httpx.RequestError as error:
        raise RuntimeError(f"Сетевая ошибка при проверке списка моделей Groq ({type(error).__name__})") from None
    if response.status_code != 200:
        raise RuntimeError(f"Проверка моделей Groq завершилась HTTP {response.status_code}")
    available = {row["id"] for row in response.json()["data"] if row.get("active",True)}
    missing = set(design.MODELS)-available
    if missing:
        raise RuntimeError("Модели недоступны для ключа: "+", ".join(sorted(missing)))


def write_run_manifest(path, plan, *, resume):
    from cgraph.comparison.storage import save

    if resume and path.is_file():
        plan = json.loads(json.dumps(plan))
        previous = sealed(path)
        old_code = {**plan["code"],"runner.py":PRE_CATALOG_FIX_RUNNER_SHA256}
        if previous != plan and previous == dict(plan,code=old_code):
            folder = path.parent
            known = {"manifest.json","manifest.before-catalog-fix.json","configuration.json","assignments.json",
                     ".lock","memory.json"}
            databases = {"groq_cache.sqlite":"cache",**{f"quota_{i}.sqlite":"attempts" for i in range(4)}}
            known.update(databases)
            known.update(f"{name}-{suffix}" for name in databases for suffix in ("shm","wal"))
            empty = all(item.is_file() and item.name in known for item in folder.iterdir())
            for name,table in databases.items():
                database = folder/name
                if empty and database.is_file():
                    with closing(sqlite3.connect(database.resolve().as_uri()+"?mode=ro",uri=True)) as db:
                        empty = db.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone() is None
            if empty:
                ofat.write_once(folder/"manifest.before-catalog-fix.json",previous)
                save(path,plan)
    return ofat.write_once(path,plan)


async def translation_job(pair,job,adapter,quota,translation,inference,disk,folder,signature,identity,prompts,
                          fresh,guard,on_translation):
    from cgraph.comparison.storage import save

    mode,model = job["mode"],job["model_id"]
    qid,question = pair["question_id"],pair["question_ru"]
    guard()
    address = translation_key(question,job,identity)
    cp_key = [qid,mode,address]
    path = folder/"translation_checkpoints"/f"{digest(cp_key)}.json"
    previous = reuse.checkpoint(path,signature,cp_key)
    if previous is not None:
        if on_translation is not None:
            await on_translation(pair,mode,previous,None)
        return previous
    started = perf_counter()
    cached = None if fresh else disk.get("groq_translation",address)
    result = cached if cached is not None else await provider.one_translation(
        adapter,translation,inference,prompts[mode],question,mode,address,model=model,quota=quota)
    if cached is None:
        result = result | quota.history(model,address)
    row = dict(result,**job,cache_hit=cached is not None,cache_key=address,input_sha256=digest(question),
               generation=design.generation(model),api_requests_this_execution=0 if cached is not None else result["requests"])
    if result["temporary"]:
        save(folder/"transient"/f"{digest(cp_key)}.json",dict(signature=signature,key=cp_key,rows=row))
    else:
        if not fresh and cached is None and result["status"] != "api_error":
            disk.put("groq_translation",address,result)
        save(path,dict(signature=signature,key=cp_key,rows=row))
        if on_translation is not None:
            await on_translation(pair,mode,row,started if cached is None else None)
    return row


def translations_for_retrieval(folder, signature, pairs):
    marker = sealed(folder/"translation_complete.json")
    path = folder/"translations.jsonl"
    rows = core.jsonl(path)
    expected = {(row["question_id"],row["mode"],row["model_id"],row["prompt_id"]) for row in design.assignments(pairs)}
    if (marker["signature"] != signature or marker["translations_sha256"] != file_hash(path)
            or marker["records"] != len(expected) or len(rows) != len(expected)
            or {(row["question_id"],row["mode"],row["model_id"],row["prompt_id"]) for row in rows} != expected
            or any(row["temporary"] for row in rows)):
        raise ValueError("Переводы EXP-18 не завершены или повреждены")
    return rows


async def evaluate_question(runtime, gold, pair, profiles, translations, archived, marian, version, fresh, guard,
                            *, only_mode=None, continuous_start=None):
    qid, original = pair["question_id"], pair["question_en"]
    rows, embeddings, entities, paths = [], [], [], []
    engines, observed, diagnostics, traces = {}, {}, {}, {}

    def engine(text):
        if text not in engines:
            engines[text] = QuestionRun(runtime, dict(gold,question=text),version)
        return engines[text]

    def trace_mode(mode, text, assignment=None):
        if fresh or text is None:
            return
        if text not in diagnostics:
            diagnostics[text] = overlap.diagnose(runtime, dict(gold, question=original),text,engine(text),
                                                engine(original),profiles,traces)
        e, n, p = diagnostics[text]
        labels = {field:assignment.get(field) for field in ("model_id","prompt_id")} if assignment else {}
        embeddings.append(dict(e,question_id=qid,mode=mode,**labels))
        entities.extend(dict(x,question_id=qid,mode=mode,**labels) for x in n)
        paths.extend(dict(x,question_id=qid,mode=mode,**labels) for x in p)

    if only_mode is None:
        for mode in controls.BASELINES:
            rows.extend(archived[qid,trial.method,mode] for trial in profiles)
            if mode != core.EN:
                trace_mode(mode,marian[qid,mode]["translated_en"])
    for mode in (only_mode,) if only_mode else provider.MODES:
        translation = translations[qid,mode]
        text = translation["translated_en"]
        for trial in profiles:
            guard()
            timing = {}
            if text is None:
                row = reuse.failed_row(gold,trial,translation["status"],"translation_failed")
            elif not fresh and (text,trial.key) in observed:
                row = observed[text,trial.key]
                timing["identical_query_reused"] = True
            else:
                one = QuestionRun(runtime,dict(gold,question=text),version) if fresh else engine(text)
                try:
                    start = perf_counter()
                    result = await one.evaluate(trial)
                    steps = reuse.evidence_steps(runtime,result.get("context_key"),gold)
                    row = dict(result,status="ok",error_code=None,evidence_steps=steps)
                    if fresh:
                        packed_at = runtime.cache.packed_at(result["context_key"])
                        if packed_at is not None:
                            timing["fresh_retrieval_to_context_wall_seconds"] = packed_at-start
                            timing["end_to_end_fresh_stage_sum_seconds"] = packed_at-start+translation["api_seconds"]
                            if continuous_start is not None:
                                timing["fresh_end_to_end_wall_seconds"] = packed_at-continuous_start
                except (ValueError,RuntimeError) as error:
                    if "out of memory" in str(error).lower():
                        raise
                    row = reuse.failed_row(gold,trial,type(error).__name__,"retrieval_failed")
                if not fresh:
                    observed[text,trial.key] = row
            rows.append(dict(row,mode=mode,method=trial.method,model_id=translation.get("model_id"),
                             prompt_id=translation.get("prompt_id"),timing=dict(row["timing"],**timing,
                                   translation_latency=translation["api_seconds"])))
        if all(r["status"] == "ok" for r in rows[-len(profiles):]):
            trace_mode(mode,text,translation)
    return dict(rows=rows,embedding_overlap=embeddings,entity_overlap=entities,path_overlap=paths)


def retrieve(args, folder, runtime, pairs, profiles, translations, previous, marian, version, signature, guard):
    from cgraph.comparison.storage import save
    from tqdm import tqdm

    dataset = {q["question_id"]:q for q in runtime.dataset}
    by_translation = {(r["question_id"],r["mode"]):r for r in translations}
    by_control = {(r["question_id"],r["method"],r["mode"]):r for r in previous}
    result = {key:[] for key in ("rows","embedding_overlap","entity_overlap","path_overlap")}
    expected = {(mode,trial.key) for mode in MODES for trial in profiles}
    pending = []

    def append(pair, packet):
        if (len(packet["rows"]) != len(expected) or {(r["mode"],r["key"]) for r in packet["rows"]} != expected
                or any(r["question_id"] != pair["question_id"] for r in packet["rows"])):
            raise ValueError(f"Неполный checkpoint {pair['question_id']}")
        for field in result:
            result[field].extend(packet[field])

    for pair in pairs:
        qid = pair["question_id"]
        path = folder/"checkpoints"/f"{digest(qid)}.json"
        previous = reuse.checkpoint(path,signature,qid)
        if previous is None:
            pending.append((pair,path))
        else:
            append(pair,previous)
    with ThreadPoolExecutor(max_workers=args.workers) as pool, tqdm(total=len(pairs)*len(expected),
            initial=len(result["rows"]),desc="Retrieval",unit="наблюдение") as bar:
        def work(entry):
            pair = entry[0]
            return asyncio.run(evaluate_question(runtime,dataset[pair["question_id"]],pair,profiles,
                                                by_translation,by_control,marian,version,args.fresh_latency,guard))

        def collect(entry, packet):
            pair,path = entry
            append(pair,packet)
            save(path,dict(signature=signature,key=pair["question_id"],rows=packet))
            bar.update(len(packet["rows"]))

        ofat.run_questions(pool,pending,args.workers,work,collect,guard)
    return result


async def continuous(args, folder, runtime, pairs, profiles, archived, identity, version, signature, guard, *, api_key):
    from cgraph.comparison.storage import save
    from tqdm import tqdm

    gold = {row["question_id"]:row for row in runtime.dataset}
    archived_by_question = {}
    for row in archived:
        archived_by_question.setdefault(row["question_id"],[]).append(row)
    measured = {}
    expected = {trial.key for trial in profiles}
    with ThreadPoolExecutor(max_workers=args.workers) as pool, tqdm(
            total=len(pairs)*len(profiles)*len(provider.MODES),desc="До готового контекста",unit="наблюдение") as bar:
        async def consume(pair, mode, translation, started):
            qid = pair["question_id"]
            key = [qid,mode]
            path = folder/"continuous_checkpoints"/f"{digest(key)}.json"
            rows = reuse.checkpoint(path,signature,key)
            if rows is None:
                def work(trial):
                    packet = asyncio.run(evaluate_question(runtime,gold[qid],pair,(trial,),{(qid,mode):translation},
                                                          {},{},version,True,guard,only_mode=mode,
                                                          continuous_start=started))
                    return packet["rows"][0]

                loop = asyncio.get_running_loop()
                rows = await asyncio.gather(*(loop.run_in_executor(pool,work,trial) for trial in profiles))
                save(path,dict(signature=signature,key=key,rows=rows))
            if (len(rows) != len(expected) or {row["key"] for row in rows} != expected
                    or any(row["question_id"] != qid or row["mode"] != mode for row in rows)):
                raise ValueError(f"Неполный checkpoint {qid} {mode}")
            measured[qid,mode] = rows
            bar.update(len(rows))

        translations = await translate(args,pairs,provider.prompts(),identity,folder,signature,guard,consume,api_key=api_key)
    result = {key:[] for key in ("rows","embedding_overlap","entity_overlap","path_overlap")}
    for pair in pairs:
        qid = pair["question_id"]
        rows = list(archived_by_question[qid])
        rows.extend(row for mode in provider.MODES for row in measured[qid,mode])
        packet = {**result,"rows":rows}
        save(folder/"checkpoints"/f"{digest(qid)}.json",dict(signature=signature,key=qid,rows=packet))
        result["rows"].extend(rows)
    return result, translations


def execute(args, pairs, data_manifest, profiles, identity, archived, marian, controls_manifest, *, api_key):
    from cgraph.comparison.storage import save
    from filelock import FileLock
    import torch
    from .reporting import export

    torch.set_num_threads(args.torch_threads)
    torch.set_num_interop_threads(1)
    folder = args.output.resolve()
    folder.mkdir(parents=True,exist_ok=True)
    args.cache_dir.mkdir(parents=True,exist_ok=True)
    manifest_path = folder/"manifest.json"
    matrix = design.assignments(pairs)
    plan = dict(schema=SCHEMA,dataset=data_manifest,translation=identity,controls=controls_manifest,
                assignment_sha256=digest(matrix),assignment_seed=design.SEED,
                questions=[q["question_id"] for q in pairs], profiles=[p.record() for p in profiles],
                independent_holdout=False,fresh_latency=args.fresh_latency,
                continuous_latency=args.phase=="fresh-latency",
                registry_sha256=file_hash(REGISTRY), code={p.name:file_hash(p) for p in Path(__file__).parent.glob("*.py")},
                resources=dict(workers=args.workers,torch_threads=args.torch_threads,blas_threads=1))
    with ExitStack() as stack:
        stack.enter_context(FileLock(str(folder/".lock"),timeout=0))
        if args.resume and not manifest_path.is_file():
            raise ValueError("--resume требует существующий манифест")
        checkpoint_folder = "checkpoints" if args.phase == "retrieval" else "translation_checkpoints"
        if not args.resume and (folder/checkpoint_folder).is_dir():
            raise ValueError("Для продолжения укажите --resume")
        plan = write_run_manifest(manifest_path,plan,resume=args.resume)
        ofat.write_once(folder/"assignments.json",matrix)
        ofat.write_once(folder/"configuration.json",dict(experiment="EXP-18",modes=list(MODES),
                                                        generation=identity["models"],tariffs=design.TARIFFS,
                                                        assignment_sha256=plan["assignment_sha256"],profiles=plan["profiles"],
                                                        continuous_latency=plan["continuous_latency"]))
        signature = digest(plan)
        if (folder/"complete.json").is_file():
            marker = sealed(folder/"complete.json")
            if marker["signature"] != signature or any(file_hash(folder/name) != sha for name,sha in marker["files_sha256"].items()):
                raise ValueError("Хеш завершённого прогона нарушен")
            print("EXP-18 уже завершён")
            return 0
        phase, check, memory = stack.enter_context(ofat.base.watch_memory(int(args.max_rss_gib*GIB),folder))
        rss_guard = ResourceGuard(args,check)

        def guard():
            rss = rss_guard()
            if args.phase != "translation" and shutil.disk_usage(args.cache_dir).free < args.min_free_gib*GIB:
                raise OSError("Свободное место в общем кеше ниже лимита")
            return rss
        if args.phase == "translation":
            phase[0] = "translation"
            asyncio.run(translate(args,pairs,provider.prompts(),identity,folder,signature,guard,api_key=api_key))
            return 0
        continuous_latency = args.phase == "fresh-latency"
        rows = None if continuous_latency else translations_for_retrieval(folder,signature,pairs)
        args.cache_dir.mkdir(parents=True, exist_ok=True)
        stack.enter_context(FileLock(str(args.cache_dir/".ofat-cache.lock"),timeout=0))
        blocked = [] if continuous_latency else ofat.base.block_external_network()
        from comp_ret_004_retrieval import open_runtime

        phase[0] = "retrieval_setup"
        guard()
        runtime = stack.enter_context(closing(open_runtime(args)))
        version = evaluator_version()
        registry = json.loads(REGISTRY.read_bytes())
        check_runtime(registry,dict(retrieval_version=runtime.cache_identity,metric_version=version,provenance=runtime.provenance))
        warm = {}
        if args.fresh_latency:
            runtime.cache = reuse.FreshCache(runtime.cache)
            runtime.baseline.encoder.cache = reuse.FreshEncoder()
            warm = reuse.warm_retrieval(runtime)
        phase[0] = "retrieval"
        start = perf_counter()
        cpu_start = process_time()
        if continuous_latency:
            result, rows = asyncio.run(continuous(args,folder,runtime,pairs,profiles,archived,identity,
                                                  version,signature,guard,api_key=api_key))
        else:
            result = retrieve(args,folder,runtime,pairs,profiles,rows,archived,marian,version,signature,guard)
        timings = dict(pipeline_wall_seconds=perf_counter()-start,pipeline_cpu_seconds=process_time()-cpu_start,
                       memory=memory(),warmup=warm,fresh_latency=args.fresh_latency,
                       continuous_latency=continuous_latency,controls=controls_manifest,resources=plan["resources"])
        if blocked:
            raise RuntimeError(f"Внешняя сеть заблокирована: {blocked}")
        meta = ofat.question_metadata(runtime.dataset)
        ofat.write_once(folder/"question_meta.json",meta)
        phase[0] = "reporting"
        export(folder,plan,result,rows,meta,timings,pairs,args.translator_main,marian)
        guard()
        hashes = {p.relative_to(folder).as_posix():file_hash(p) for p in folder.iterdir()
                  if p.is_file() and p.suffix in {".json",".jsonl",".csv",".md"} and p.name != "memory.json"}
        hashes.update({p.relative_to(folder).as_posix():file_hash(p) for p in (folder/"plots").iterdir() if p.is_file()})
        hashes.update({p.relative_to(folder).as_posix():file_hash(p) for p in (folder/"by_model"/"plots").iterdir()
                       if p.is_file()})
        save(folder/"complete.json",dict(signature=signature,observations=len(result["rows"]),files_sha256=hashes))
    return 0


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        reuse.validate_resources(args)
        pairs, data = core.dataset(args.questions_file)
        profiles = load_frozen_profiles()
        args.translator_main = args.translator_main.resolve()
        args.fresh_latency |= args.phase == "fresh-latency"
        role = provider.analyst(args.translator_main,args.analyst_config)
        identity = provider.adapter_identity(args.translator_main,role)
        planning = estimate(pairs,provider.prompts(),identity,args.output/"groq_cache.sqlite",args.fresh_latency)
        print(json.dumps(dict(plan=planning, analyst=role, tariff=design.TARIFFS, generation=identity["models"],
                              quota_policy=dict(confirmed=False,independent=args.independent_quotas,
                                  **{prefix+metric:getattr(args,prefix+metric) for prefix in ("","org_")
                                     for metric in ("rpm","tpm","rpd","tpd")})),
                         ensure_ascii=False,indent=2),flush=True)
        if args.dry_run or args.estimate:
            return 0
        api_key = None
        if args.phase != "retrieval":
            validate_api_args(args,role)
            api_key = provider.api_key(args.translator_main,research_only=True)
            if not (args.output/"api_usage.json").is_file() and args.max_cost_usd < Decimal(
                    planning["estimated_reserved_usd_without_retries"]):
                raise ValueError(f"Денежный лимит ниже резерва {planning['estimated_reserved_usd_without_retries']} USD. "
                                 "Подтвердите новый предел через --max-cost-usd.")
        ofat.paths(args)
        if any(args.output.is_relative_to(path.resolve()) for path in (
                core.OUTPUT,ROOT/"artifacts/comparison/COMP-RET-004-OFAT",args.translator_main)):
            raise ValueError("Укажите отдельный выходной каталог COMP-RET-008")
        comparison = args.comparison_root.resolve()/"src"
        if not (comparison/"cgraph/comparison/storage.py").is_file():
            raise ValueError(f"В checkout --comparison-root отсутствует cgraph.comparison: {comparison}")
        # Этот checkout должен определять пакет cgraph до загрузки лимитера.
        sys.path.insert(0,str(comparison))
        sys.path.append(str(args.mlflow_deps.resolve()))
        from .quota import DailyQuota
        os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",RAGAS_DO_NOT_TRACK="true",
                          HF_HUB_DISABLE_TELEMETRY="1",MLFLOW_DISABLE_TELEMETRY="true",
                          OMP_NUM_THREADS=str(args.torch_threads),MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
                          TOKENIZERS_PARALLELISM="false")
        args.architectures = tuple(item.method for item in profiles)
        args.ofat = True
        archived, marian, ctrl = controls.load(pairs,profiles)
        print("ПРЕДУПРЕЖДЕНИЕ: EXP-18 МОЖЕТ ПОТРЕБОВАТЬ ВРЕМЯ, RAM, МЕСТО НА ДИСКЕ И БЮДЖЕТ API.",
              file=sys.stderr,flush=True)
        with ofat.base.quiet_empty_context_warning():
            try:
                return execute(args,pairs,data,profiles,identity,archived,marian,ctrl,api_key=api_key)
            except DailyQuota as error:
                print(error,file=sys.stderr)
                return 75
    except KeyboardInterrupt:
        print("Прервано. Для продолжения укажите --resume.",file=sys.stderr)
        return 130
    except (OSError,ValueError,ImportError,RuntimeError,MemoryError) as error:
        print(f"COMP-RET-008: {error}",file=sys.stderr)
        return 1
