"""Последовательное сравнение трёх режимов BFS на двух опубликованных графах V2."""
from argparse import ArgumentParser
from contextlib import ExitStack
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from tqdm import tqdm

import run_corpus130_benchmark as runner
from integrated_benchmark_reporting import atomic_text, encode_json, write_json

from cgraph.retrieval_types import CORPUS30_SHARED_CONCEPTS_V2_NAMESPACE, SHARED_CONCEPTS_V2_NAMESPACE
from cgraph.search_profile import SEARCH_PROFILE
from search_shared_concepts_v2 import analyze_question, prepare_search, search_prepared


CORPORA = {"Corpus30": (CORPUS30_SHARED_CONCEPTS_V2_NAMESPACE, 30, 811),
           "Corpus130": (SHARED_CONCEPTS_V2_NAMESPACE, 130, 5317)}
BUDGETS = ((runner.LIMITS.max_candidates, runner.LIMITS.max_neighbors, runner.LIMITS.max_relationships),
           (400, 100, 2000), (800, 200, 4000))
CONFIGS = {f"{mode}{candidates}": (mode, replace(runner.LIMITS, max_candidates=candidates,
                                               max_neighbors=neighbors, max_relationships=relationships))
           for candidates, neighbors, relationships in BUDGETS for mode in ("A", "B", "C")}
NAME = "shared-concepts-v2-bfs-study"


def cached_operation(path, identity, operation):
    key = runner.historical.digest(identity)
    cached = runner.historical.read_record(path, key)
    if cached is not None:
        return cached
    value = operation()
    save(path, key, value)
    return value


def save(path, key, value):
    write_json(path, dict(key=key, record=value, sha256=runner.historical.digest(value)))


def checkpoint(directory, fingerprint, corpus, label, question):
    path = runner.historical.checkpoint_path(directory / corpus, question, label)
    key = runner.historical.digest([fingerprint, corpus, label, question.key])
    return path, key


def compact(row):
    omitted = {"candidate_paths", "query_analysis", "ranking_excluded"}
    result = {key: value for key, value in row.items() if key not in omitted}
    if "linking" in row:
        result["linking"] = {key: val for key, val in row["linking"].items() if key != "candidates"}
    return result


def read_checkpoint(directory, fingerprint, corpus, label, question):
    path, key = checkpoint(directory, fingerprint, corpus, label, question)
    row = runner.historical.read_record(path, key)
    if (isinstance(row, dict) and (row.get("corpus"), row.get("variant"), row.get("key"), row.get("question"))
            == (corpus, label, question.key, question.text) and row.get("status") in ("COMPLETE", "ERROR")):
        return compact(row)
    return None


def error_record(corpus, label, question, stage, exc, seconds):
    code = getattr(exc, "code", None)
    classification = getattr(exc, "gql_status", None)
    timeout = "timedout" in (code or "").lower() or isinstance(exc, TimeoutError)
    if not timeout and (code or "").endswith("Transaction.Terminated"):
        timeout = "timeout" in str(exc).lower() or "timed out" in str(exc).lower()
    return dict(corpus=corpus, variant=label, status="ERROR", key=question.key, dataset_group=question.group,
                question_id=question.question_id, question=question.text, stage_seconds=seconds,
                error=dict(type=type(exc).__name__, stage=stage, code=code, gql_status=classification,
                           timeout=timeout, message=str(exc)))


def evaluate(corpus, label, question, gold, prepared, retrieval):
    retriever, extractor, fingerprint, nodes = retrieval
    mode, limits = CONFIGS[label]
    seconds = {}
    search_done = False

    def search(_):
        nonlocal search_done
        result = search_prepared(prepared, retriever, extractor, limits=limits, mode=mode, measure=True, observed=seconds)
        search_done = True
        return result

    try:
        row = runner.evaluate(question, gold, nodes, search, fingerprint, variant=label)
    except Exception as exc:
        stages = ("graph_retrieval", "evidence_extraction", "path_reranking")
        stage = "metrics" if search_done else next(
            (name for name in reversed(stages) if name in seconds), "graph_retrieval")
        return error_record(corpus, label, question, stage, exc, seconds)
    row["corpus"] = corpus
    paths = row["candidate_paths"]
    row["candidate_shared_concept_paths"] = sum(any(e["type"] == "HAS_SHARED_CONCEPT" for e in p["edges"]) for p in paths)
    row["candidate_multidoc_fact_paths"] = sum(len({e["document_id"] for e in p["edges"] if e["type"] == "RELEX_REL"}) >= 2
                                                 for p in paths)
    row["seeds_omitted"] = max(0, row["linking"]["seeds_before_cap"] - limits.max_seeds)
    row["cached_query_stages"] = True
    return row


def run_matrix(directory, fingerprint, questions, labels, references, contexts, analyzer, saved, *, progress=True):
    total = len(questions) * len(labels) * len(contexts)
    with tqdm(total=total, initial=len(saved), unit="eval", desc="V2 BFS", disable=not progress) as bar:
        for corpus, (linker, retrieval) in contexts.items():
            for index, question in enumerate(questions):
                # Ротация порядка по вопросам распределяет эффект прогрева между вариантами.
                start = index % len(labels)
                pending = [label for label in labels[start:] + labels[:start] if (corpus, label, question.key) not in saved]
                if not pending:
                    continue
                try:
                    analysis, analysis_seconds = cached_operation(
                        directory / "cache" / "ner" / f"{question.question_id}.json", [fingerprint, "ner", question.key],
                        lambda: analyze_question(question.text, analyzer))
                    prepared = cached_operation(
                        directory / "cache" / corpus / f"{question.question_id}.json", [fingerprint, corpus, question.key],
                        lambda: prepare_search(analysis, analysis_seconds, runner.POLICY, linker))
                    failure = None
                except Exception as exc:
                    failure = exc
                for label in pending:
                    bar.set_postfix_str(f"{corpus} {question.question_id} {label}", refresh=False)
                    row = (evaluate(corpus, label, question, references[question.key], prepared, retrieval)
                           if failure is None else error_record(corpus, label, question, "query_preparation", failure, {}))
                    path, key = checkpoint(directory, fingerprint, corpus, label, question)
                    save(path, key, row)
                    saved[corpus, label, question.key] = compact(row)
                    bar.update()
                    if row["status"] == "ERROR":
                        error = row["error"]
                        tqdm.write(f"{corpus} {question.key} {label} | {error['stage']} | {error['code'] or error['type']}")


def load_contexts(stack, roots, credentials, e5_model, originals, cold):
    contexts, graphs, shared_encoder = {}, {}, None
    for corpus, root in roots.items():
        start = perf_counter()
        inputs, graph = runner.load_generation(root, include_publication=True)
        expected = CORPORA[corpus]
        runner.require((graph["namespace"], graph["document_count"], graph["entity_count"]) == expected,
                       f"Неверное опубликованное поколение {corpus}")
        runner.verify_source_documents(originals, inputs.source["documents"], corpus)
        linker = runner.build_linker(inputs, e5_model, encoder=shared_encoder)
        shared_encoder = linker.encoder
        del inputs
        cold[f"{corpus}_artifacts_and_vectors"] = perf_counter() - start
        driver = stack.enter_context(runner.GraphDatabase.driver(graph["target"]["uri"], auth=credentials,
                                                               connection_timeout=10, max_transaction_retry_time=0))
        retrieval = runner.verify_graph(driver, graph, originals, linker.entities)
        graph["graph_fingerprint"] = retrieval[2]
        graphs[corpus] = graph
        contexts[corpus] = (linker, retrieval)
    return contexts, graphs, shared_encoder


def run(directory, args):
    started = perf_counter()
    prior = runner.historical.read_json(directory / "config.json") if args.resume else None
    originals = runner.documents()
    questions, references = runner.load_references(originals)
    ids = {i if i.startswith("3A52-") else f"3A52-{i}" for i in args.question_id or ()}
    if prior and not ids:
        ids = set(prior["question_ids"])
    runner.require(ids <= {q.question_id for q in questions}, "Неизвестный ID вопроса")
    questions = [q for q in questions if not ids or q.question_id in ids]
    labels = args.config or (prior["config_ids"] if prior else list(CONFIGS))
    runner.require(len(labels) == len(set(labels)), "Повтор конфигурации")
    roots = {"Corpus30": args.control_root, "Corpus130": args.expanded_root}
    credential = runner.read_credentials(args.neo4j_env)
    attempt = dict(status="RUNNING", started_at_utc=runner.historical.utc_now(), cold_seconds={},
                   git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=runner.ROOT, text=True).strip())
    with ExitStack() as stack:
        contexts, graphs, encoder = load_contexts(stack, roots, credential, args.e5_model, originals, attempt["cold_seconds"])
        tracked = [Path(__file__).resolve(), Path(runner.__file__).resolve(),
                   *(runner.ROOT / "scripts" / f"{name}.py" for name in ("search_shared_concepts_v2", "link_corpus100")),
                   *(runner.ROOT / "src/cgraph" / f"{name}.py" for name in (
                       "query_analysis", "entity_linking", "entity_linking_v2", "graph_retrieval", "retrieval_types",
                       "evidence_extraction", "path_reranking", "document_ranking", "search_profile")),
                   *(runner.historical.HERE / f"{name}.py" for name in (
                       "integrated_benchmark_reporting", "run_integrated_benchmark", "run_document_aware", "run_block_c",
                       "validate_draft"))]
        config = dict(study=NAME, schema_version=1, graphs=graphs, question_ids=[q.question_id for q in questions],
                      config_ids=labels, configs={label: dict(mode=CONFIGS[label][0], limits=runner.asdict(CONFIGS[label][1]))
                                                for label in labels}, linking=runner.asdict(runner.POLICY),
                      gliner_threshold=SEARCH_PROFILE.gliner_threshold, gliner_sha256=runner.E3_HASHES, e5_sha256={
                          Path(f["path"]).name: f["sha256"] for f in encoder.description["files"]},
                      fifo=SEARCH_PROFILE.order == "FIFO", rerank_top_k=runner.RERANK_TOP_K,
                      reranker=SEARCH_PROFILE.reranker, order="question_index_rotation",
                      search_profile_sha256=SEARCH_PROFILE.sha256,
                      questions_sha256=runner.historical.DATASET_HASHES["approved"], source_lock_sha256=runner.historical.LOCK_SHA256,
                      python=sys.version.split()[0], versions={name: version(name) for name in (
                          "torch", "neo4j", "numpy", "gliner2", "tokenizers", "transformers")},
                      code_sha256={p.relative_to(runner.ROOT).as_posix(): runner.sha(p) for p in tracked})
        fingerprint = runner.historical.digest(config)
        if prior is not None:
            runner.require(config == prior, "Для resume нужны те же графы, код, модели, вопросы и конфигурации")
        else:
            write_json(directory / "config.json", config)
        mp = directory / "manifest.json"
        manifest = runner.historical.read_json(mp) if mp.exists() else dict(fingerprint=fingerprint, attempts=[])
        runner.require(manifest["fingerprint"] == fingerprint, "Manifest принадлежит другому запуску")
        keys = [(corpus, label, q) for corpus in contexts for q in questions for label in labels]
        saved = {}
        for corpus, label, question in keys:
            row = read_checkpoint(directory, fingerprint, corpus, label, question)
            if row is not None:
                saved[corpus, label, question.key] = row
        if manifest["attempts"] and manifest["attempts"][-1]["status"] == "RUNNING":
            manifest["attempts"][-1]["status"] = "INTERRUPTED"
        attempt["restored_evaluations"] = len(saved)
        manifest["attempts"].append(attempt)
        manifest.update(status="RUNNING", expected_evaluations=len(keys), recorded_evaluations=len(saved))
        write_json(mp, manifest)
        return_code = 0
        try:
            if len(saved) < len(keys):
                e3 = runner.E3Extractor()
                with runner.historical.model_output(directory / "model_load.log"):
                    for name, load in (("gliner", e3.load), ("e5", encoder.load)):
                        clock = perf_counter()
                        load()
                        attempt["cold_seconds"][name] = perf_counter() - clock
                write_json(mp, manifest)
                run_matrix(directory, fingerprint, questions, labels, references, contexts,
                           runner.QueryAnalyzer(e3, threshold=config["gliner_threshold"]), saved, progress=not args.no_progress)
            attempt["status"] = "COMPLETE"
        except KeyboardInterrupt:
            return_code, attempt["status"] = 130, "INTERRUPTED"
        except Exception as exc:
            return_code, attempt["status"] = 3, "FAILED"
            attempt["error"] = f"{type(exc).__name__}: {exc}"
            tqdm.write(attempt["error"], file=sys.stderr)
        finally:
            count = sum(row["status"] == "COMPLETE" for row in saved.values())
            errors = len(saved) - count
            status = "PARTIAL" if len(saved) < len(keys) else "COMPLETE_WITH_ERRORS" if errors else "COMPLETE"
            attempt.update(finished_at_utc=runner.historical.utc_now(), wall_seconds=perf_counter() - started)
            manifest.update(status=status, recorded_evaluations=len(saved), completed_evaluations=count, error_evaluations=errors)
            write_json(mp, manifest)
            atomic_text(directory / "per_evaluation.jsonl", "".join(
                encode_json(saved[corpus, label, q.key]) + "\n" for corpus, label, q in keys if (corpus, label, q.key) in saved))
        print(f"{status} | {count} успешных / {errors} ошибок / {len(keys)} ожидаемых | {directory}")
        return return_code


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--control-root", type=Path, default=runner.ROOT / "artifacts" / CORPUS30_SHARED_CONCEPTS_V2_NAMESPACE)
    parser.add_argument("--expanded-root", type=Path, default=runner.GRAPH_ROOT)
    parser.add_argument("--neo4j-env", type=Path)
    parser.add_argument("--e5-model", type=Path, default=runner.DEFAULT_MODEL)
    parser.add_argument("--question-id", nargs="+", type=str.upper)
    parser.add_argument("--config", nargs="+", choices=tuple(CONFIGS))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args(argv)
    directory = args.output_dir.resolve()
    try:
        runner.require(Path.cwd().resolve() == runner.ROOT, "Запустите из корня RESEARCH")
        runner.require(not any(directory.is_relative_to(root.resolve()) for root in (args.control_root, args.expanded_root)),
                       "Выберите каталог вне артефактов графов")
        if args.resume:
            runner.require(runner.historical.read_json(directory / "config.json").get("study") == NAME,
                           "Каталог принадлежит другому исследованию")
        else:
            directory.mkdir(parents=True, exist_ok=False)
        print("ПРЕДУПРЕЖДЕНИЕ: ИССЛЕДОВАНИЕ BFS ЗАПУСКАЕТ ТРАНЗАКЦИИ ПОСЛЕДОВАТЕЛЬНО И МОЖЕТ ЗАНЯТЬ ДЛИТЕЛЬНОЕ ВРЕМЯ.",
              file=sys.stderr, flush=True)
        with runner.historical.run_lock(directory):
            return run(directory, args)
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f"FAILED | {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
