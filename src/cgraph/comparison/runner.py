"""Последовательная оценка retrieval, атомарное возобновление и фиксация финалистов."""

from contextlib import contextmanager
from pathlib import Path
from statistics import mean
import threading
from time import perf_counter

from filelock import FileLock
import psutil
from tqdm import tqdm

from .adapters import Baseline, CHANNELS, GraphReplay, pack, retrieve
from .contracts import Query, ROOT, audit_split, validate_documents
from .metrics import retrieval_metrics
from .planning import profiles, validate_config
from .storage import canonical, checked, digest, file_sha, implementation, revision, save


@contextmanager
def memory_peak():
    stop = threading.Event()
    process = psutil.Process()
    def rss():
        values = [process, *process.children(recursive=True)]
        total = 0
        for item in values:
            try:
                total += item.memory_info().rss
            except psutil.NoSuchProcess:
                pass
        return total
    state = {"bytes": rss()}

    def sample():
        while not stop.wait(0.01):
            state["bytes"] = max(state["bytes"], rss())

    worker = threading.Thread(target=sample, daemon=True)
    worker.start()
    try:
        yield state
    finally:
        stop.set()
        worker.join()
        state["bytes"] = max(state["bytes"], rss())


def identity(config, corpus, plan, index, main_identity, graph_seal, features):
    from importlib.metadata import PackageNotFoundError, version
    versions = {}
    for name in ("numpy", "psutil", "tqdm", "filelock", "tokenizers", "transformers", "torch"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = "NOT_INSTALLED"
    return dict(schema="comp-run-1", config_sha256=digest(config), corpus_sha256=digest(corpus),
                plan_sha256=digest(plan), index_sha256=digest(index), main=main_identity,
                graph_sha256=digest(graph_seal), features_sha256=digest(features),
                code=implementation(ROOT), commit=revision(ROOT), packages=versions,
                measurement="local_snapshot_replay", reranker=config["reranker_recipe"],
                embedding_recipe="E5 symmetric query prefix, masked_mean, l2, 512")


def evaluate(config, corpus, plan, index, primitives, main_identity, tokenizer, encoder,
             output, *, phase, graph_seal=None, features=None, frozen=None, stop_after=None, smoke=False):
    validate_config(config)
    if phase not in ("calibration", "test", "ablation") or (smoke and phase != "calibration"):
        raise ValueError("Smoke допускается только на calibration")
    if stop_after is not None and stop_after < 1:
        raise ValueError("stop_after должен быть положительным")
    part = "calibration" if phase == "calibration" else "test"
    audit_split(plan["questions"], plan["split"])
    if plan["config_sha256"] != digest(config):
        raise ValueError("План не соответствует конфигурации")
    documents = validate_documents(corpus["documents"])
    if not corpus.get("fixture"):
        source = plan["question_source_corpus"]
        paired_names = {"Corpus500-Abstract-Paired", "Corpus500-FullText-Paired"}
        if source != corpus["corpus"]:
            if ({source, corpus["corpus"]} != paired_names
                    or set(plan["question_source_documents"]) != set(documents)):
                raise ValueError("Перенос вопросов допустим только между одними paired документами")
            if plan["question_source_manifest_sha256"] != corpus["source_manifest_sha256"]:
                raise ValueError("Виды paired относятся к разным paired manifest")
        elif plan["question_source_corpus_sha256"] != digest(corpus):
            raise ValueError("Question plan относится к другому снимку корпуса")
    if any(not set(row["qrels"]) <= documents.keys() for row in plan["questions"]):
        raise ValueError("Вопросы вне корпуса")
    if not corpus.get("fixture") and tokenizer.fixture:
        raise ValueError("Fixture tokenizer запрещён для corpus measurements")
    baseline = Baseline(index, corpus, tokenizer, encoder, primitives)
    if index["chunk_tokens"] != config["chunk_tokens"]:
        raise ValueError("Chunk budget отличается от индекса")
    query_features = features
    if not corpus.get("fixture"):
        if not features or not {"recipe", "queries"} <= features.keys():
            raise ValueError("Нужен закреплённый manifest query features")
        query_features = features["queries"]
        expected_queries = {digest(row["question"]) for row in plan["questions"]
                            if plan["split"]["assignments"][row["question_id"]] == part}
        if (features.get("phase") != part or features.get("plan_sha256") != digest(plan)
                or set(query_features) != expected_queries):
            raise ValueError("Query features относятся к другому плану или split")
        ids = plan["e2e_ids"]
        if (len(plan["questions"]) != config["dataset_sizes"][corpus["corpus"]]
                or len(ids) != config["e2e_questions"] or len(set(ids)) != len(ids)
                or any(plan["split"]["assignments"].get(key) != "test" for key in ids)):
            raise ValueError("Dataset/E2E plan не соответствует конфигурации")
    signature = identity(config, corpus, plan, index, main_identity, graph_seal, features)
    signature["feature_recipe_sha256"] = digest(features.get("recipe")) if features else None
    if phase in ("test", "ablation"):
        frozen_identity = frozen["identity"] if frozen else {}
        if not frozen or {k: v for k, v in signature.items() if k != "features_sha256"} != {
                k: v for k, v in frozen_identity.items() if k != "features_sha256"}:
            raise ValueError("До test нужен совместимый frozen config")
    selected = [row for row in plan["questions"] if plan["split"]["assignments"][row["question_id"]] == part]
    settings = {method: profiles(config, method) if phase == "calibration" else [frozen["selected"][method]]
                for method in config["methods"]}
    if smoke:
        per_category = {}
        for row in sorted(selected, key=lambda row: (row["variant"] != "original", row["question_id"])):
            per_category.setdefault(row["question_type"], row)
        selected = list(per_category.values())
        settings = {method: [config["base"]] for method in config["methods"]}
    if phase == "ablation":
        settings = {method: [dict(frozen["selected"][method], reranker=value) for value in (False, True)]
                    for method in config["methods"]}
        settings["hybrid_graph_no_graph"] = [dict(frozen["selected"]["hybrid_graph"])]
    jobs = [(method, profile, row) for method in settings
            for profile in settings[method] for row in selected]
    from .reranker import scorer
    score = scorer(config["reranker_recipe"], main_identity["root"], primitives, encoder, encoder.cache)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if not graph_seal:
        raise ValueError("Для пяти методов нужен закреплённый готовый граф")
    if graph_seal["namespace"] != corpus["namespace"] or graph_seal["corpus_sha256"] != digest(corpus):
        raise ValueError("Граф другого корпуса")
    for path, pin in graph_seal["files"].items():
        if file_sha(path) != pin:
            raise ValueError("Graph snapshot изменился")
    graph = None
    start = perf_counter()
    with FileLock(str(output / ".lock"), timeout=0):
        manifest_path = output / "manifest.json"
        manifest = dict(identity=signature, phase=phase, smoke=smoke, jobs=len(jobs), selected=settings,
                        configuration=config,
                        fixture=corpus.get("fixture", False), plan=plan,
                        index_build_seconds=index["build_seconds"], selection_metric=config["selection_metric"],
                        index_bytes=len(canonical({"sha256": digest(index), "payload": index}))+1,
                        graph_bytes=graph_seal["graph_bytes"] if graph_seal else 0)
        if manifest_path.exists():
            if checked(manifest_path) != manifest:
                raise ValueError("Несовместимый checkpoint: config/data/model/code/split drift")
        else:
            save(manifest_path, manifest)
        run_sha = digest(manifest)
        corpus_sha = digest(corpus)
        split_sha = digest(plan["split"])
        completed = []
        new_checkpoints = 0
        for method, profile, question in tqdm(jobs, desc=phase, unit="query"):
            key = digest([method, profile, question["question_id"]])
            path = output / "checkpoints" / (key + ".json")
            if path.exists():
                result = checked(path)
                if result["job_sha256"] != key or result["run_sha256"] != run_sha:
                    raise ValueError("Checkpoint принадлежит другому запуску")
                completed.append(result)
                continue
            if perf_counter()-start > config["max_seconds"]:
                raise RuntimeError("Исчерпан бюджет времени; checkpoint сохранён")
            if psutil.Process().memory_info().rss > config["max_rss_mb"] * 1024**2:
                raise RuntimeError("Исчерпан бюджет RSS; checkpoint сохранён")
            if "graph" in CHANNELS[method] and graph is None:
                setup_start = perf_counter()
                graph = GraphReplay(graph_seal, corpus)
                graph.configure_linker(encoder, tokenizer)
                save(output / "graph_setup.json", dict(seconds=perf_counter()-setup_start,
                     graph_bytes=graph_seal["graph_bytes"], mode="local_snapshot_replay"))
            query = Query(question["question"])
            analysis = query_features.get(digest(query.text)) if query_features else None
            began = perf_counter()
            prior_hits, prior_misses = encoder.hits, encoder.misses
            with memory_peak() as memory:
                candidates, diagnostics = retrieve(method, query, profile, baseline, primitives, graph, analysis, score)
                context = pack(candidates, tokenizer, config["context_tokens"], profile["top_k"])
            elapsed = perf_counter()-began
            metrics = retrieval_metrics(context["document_ids"], question["qrels"], question["document_ids"],
                                        question["question_type"].startswith("multi"), question["qrels_complete"])
            unanswerable = corpus["corpus"] == "Corpus500-Abstract-Paired" and question["answer_scope"] == "fulltext_only"
            result = dict(job_sha256=key, run_sha256=run_sha, method=method, profile=profile,
                profile_sha256=digest(profile), question_id=question["question_id"],
                family_id=question.get("original_question_id") or question["question_id"],
                question_sha256=digest(query.text), qrels_sha256=digest([question["qrels"], question["document_ids"]]),
                question_type=question["question_type"], variant=question["variant"], answer_scope=question["answer_scope"],
                qrels_complete=question["qrels_complete"], unanswerable=unanswerable,
                corpus=corpus["corpus"], corpus_sha256=corpus_sha, split=part,
                split_sha256=split_sha, context_budget=config["context_tokens"],
                metrics=metrics, context=context, latency_seconds=elapsed, peak_rss_bytes=memory["bytes"],
                diagnostics=diagnostics, embedding_cache_hits=encoder.hits-prior_hits,
                embedding_cache_misses=encoder.misses-prior_misses,
                timing_mode="embedding_miss" if encoder.misses-prior_misses else "embedding_hit_or_unused",
                fixture=corpus.get("fixture", False))
            save(path, result)
            completed.append(result)
            if memory["bytes"] > config["max_rss_mb"] * 1024**2:
                raise RuntimeError("Превышен RSS; последний результат сохранён")
            new_checkpoints += 1
            if stop_after is not None and new_checkpoints >= stop_after:
                raise InterruptedError("Остановка после checkpoint; повторите ту же команду без --stop-after")
        save(output / "complete.json", {"manifest_sha256": run_sha,
             "rows": {row["job_sha256"]: digest(row) for row in completed}})
    return completed


def load_run(output):
    output = Path(output)
    manifest = checked(output / "manifest.json")
    marker = checked(output / "complete.json")
    if marker["manifest_sha256"] != digest(manifest):
        raise ValueError("Run не завершён или изменился")
    rows = [checked(output / "checkpoints" / (key + ".json")) for key in marker["rows"]]
    if len(rows) != manifest["jobs"] or any(digest(row) != marker["rows"][row["job_sha256"]]
            or row["run_sha256"] != digest(manifest) for row in rows):
        raise ValueError("Повреждены результаты run")
    return manifest, rows


def freeze(calibration, output):
    manifest, rows = load_run(calibration)
    if manifest["phase"] != "calibration" or manifest.get("smoke") or Path(output).exists():
        raise ValueError("Freeze требует calibration и новый output")
    # Критерий хранится в manifest через SHA конфигурации и явно передаётся при выборе.
    metric = manifest["selection_metric"]
    selected = {}
    for method, profiles_ in manifest["selected"].items():
        scores = []
        for profile in profiles_:
            measured = [row["metrics"][metric] for row in rows if row["method"] == method
                        and row["profile_sha256"] == digest(profile) and not row["unanswerable"]]
            if not measured:
                raise ValueError("Нет answerable calibration для выбора")
            scores.append((-mean(measured), profile["reranker"], profile["candidates"], digest(profile), profile))
        selected[method] = min(scores, key=lambda row: row[:-1])[-1]
    result = dict(schema="comp-frozen-1", identity=manifest["identity"], selected=selected,
                  selection_metric=metric, calibration_manifest_sha256=digest(manifest),
                  calibration_results_sha256=digest(rows))
    save(output, result)
    return result
