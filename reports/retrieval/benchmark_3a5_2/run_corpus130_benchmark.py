"""Shared Concepts V2 на 30 исходных вопросах Stage 3A.5.2."""
from argparse import ArgumentParser
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from statistics import mean
import subprocess
import sys
from time import perf_counter

from neo4j import GraphDatabase, unit_of_work
from tqdm import tqdm

import run_integrated_benchmark as historical
from integrated_benchmark_reporting import (
    MAIN_FIELDS, evaluate_metrics, format_table, summarize, variant_deltas, write_csv, write_json, write_report_files,
)
from validate_draft import CATEGORY_COUNTS, REVIEWED_CATEGORIES, documents, jsonl, require, validate

ROOT = historical.ROOT
sys.path.insert(0, str(ROOT / "scripts"))
from build_corpus_graph import sha
from corpus_graph_v2_neo4j import read_credentials
from search_shared_concepts_v2 import (
    DEFAULT_MODEL, GRAPH_ROOT, LIMITS, NAMESPACE, RERANK_TOP_K, build_linker, describe_path, load_generation, search_stages,
)
from cgraph.evidence_extraction import EvidenceExtractor
from cgraph.graph_retrieval import GraphRetriever, SharedConceptsGeneration
from cgraph.query_analysis import E3Extractor, E3_HASHES, MODEL_ID, QueryAnalyzer
from cgraph.retrieval_types import CORPUS30_SHARED_CONCEPTS_V2_NAMESPACE
from cgraph.search_profile import SEARCH_PROFILE


VARIANT = "Corpus130-C1"
CONTROL_VARIANT = "Corpus30-C1"
POLICY = SEARCH_PROFILE.linking
BASELINE = historical.HERE / "integrated_runs/20261122T191609-112996Z"
BASELINE_HASHES = {
    "config.json": "0a5fec77bfc48657415affac73f6850094311bf50c70fd153cfa74608bc99291",
    "per_question.jsonl": "e4ef363bc80e27b0e46c8bbaa613f47172be4b10d0bec41c1de8a624ee61ea03",
}
QUALITY = (*MAIN_FIELDS, "candidate_recall_micro", "candidate_recall_macro", "factual_candidate_recall_micro",
           "factual_recall_macro", "window_overlap_macro", "mean_unique_documents")
SOURCE_FIELDS = ("text", "revision_id", "text_sha256", "title", "source_url", "doi")


def load_references(originals):
    require(sha(historical.GOLD) == historical.DATASET_HASHES["approved"], "Исходный JSONL изменился")
    questions, gold = [], {}
    expected = [(group, f"3A52-{group}{number:02d}") for group, count in CATEGORY_COUNTS.items()
                for number in range(1, count + 1)]
    rows = list(jsonl(historical.GOLD))
    require([(row["category"], row["question_id"]) for row in rows] == expected, "Неверный состав вопросов")
    for row in rows:
        validate(row, originals)
        question = historical.Question(row["category"], row["question_id"], row["question"])
        questions.append(question)
        gold[question.key] = {**row, "evidence": [{**span, "evidence_id": span.get("evidence_id", f"E{i:02d}")}
                                                   for i, span in enumerate(row["evidence"], 1)]}
    return questions, gold


def load_baseline(questions, gold):
    for file, checksum in BASELINE_HASHES.items():
        require(sha(BASELINE / file) == checksum, f"Архив профиля C изменился: {file}")
    config = historical.read_json(BASELINE / "config.json")
    graph = config["identity"]["graph"]
    require(config["variants"]["C"] == historical.VARIANTS["C"], "Архив использует другой профиль C")
    expected = {q.key: q.text for q in questions if q.group in REVIEWED_CATEGORIES}
    baseline = {}
    for row in jsonl(BASELINE / "per_question.jsonl"):
        if row["variant"] != "C" or row["dataset_group"] not in REVIEWED_CATEGORIES:
            continue
        key = row["key"]
        require(key in expected and key not in baseline and row["status"] == "COMPLETE"
                and row["question"] == expected[key] and row["gold_docs"] == sorted(gold[key]["document_contributions"])
                and row["gold_evidence_count"] == len(gold[key]["evidence"]), f"Несовместимая строка профиля C: {key}")
        baseline[key] = row
    require(baseline.keys() == expected.keys(), "Архив профиля C не покрывает все 25 вопросов A–C")
    return baseline, dict(directory=str(BASELINE.relative_to(ROOT)), namespace=graph["namespace"],
                          graph_fingerprint=graph["graph_fingerprint"], document_count=graph["node_counts"]["RELEXDocument"],
                          files_sha256=BASELINE_HASHES)


def verify_source_documents(originals, current, label):
    for key, document in originals.items():
        require(key in current and all(document[field] == current[key].get(field) for field in SOURCE_FIELDS),
                f"{label}: исходный документ {key} отличается по тексту или метаданным")


@unit_of_work(timeout=LIMITS.timeout_seconds)
def read_graph_sources(tx, document_ids, namespace=NAMESPACE):
    rows = tx.run("""
        MATCH (d:RELEXDocument {namespace: $namespace}) WHERE d.document_id IN $ids
        RETURN d.document_id AS id, d {.text, .revision_id, .text_sha256, .title, .source_url, .doi} AS source
    """, namespace=namespace, ids=list(document_ids))
    sources = {}
    for row in rows:
        require(row["id"] not in sources, f"Повтор документа Neo4j: {row['id']}")
        sources[row["id"]] = row["source"]
    nodes = {r["key"]: {"document_id": r["document_id"]} for r in tx.run("""
        MATCH (n {namespace: $namespace}) WHERE n:RELEXEntity OR n:RELEXConcept
        RETURN n.key AS key, n.document_id AS document_id
    """, namespace=namespace)}
    return sources, nodes


def verify_graph(driver, graph, originals, entities):
    target, namespace = graph["target"], graph["namespace"]
    database = target["database"]
    generation = SharedConceptsGeneration(graph["generation"], graph["catalog_sha256"])
    retriever = GraphRetriever(driver, database=database, namespace=namespace, generation=generation)
    extractor = EvidenceExtractor(driver, database=database, namespace=namespace)
    fingerprint = retriever.retrieve([], LIMITS, mode=SEARCH_PROFILE.mode,
                                     seed_fair=SEARCH_PROFILE.seed_fair)["graph_fingerprint"]
    with driver.session(database=database) as session:
        live, nodes = session.execute_read(read_graph_sources, list(originals), namespace)
    verify_source_documents(originals, live, "Neo4j")
    require({key: node["document_id"] for key, node in nodes.items() if node["document_id"] is not None}
            == {f"{namespace}:{entity.entity_id}": entity.document_id for entity in entities},
            "Neo4j и векторы расходятся по сущности или её документу")
    return retriever, extractor, fingerprint, nodes


def historical_timings(seconds):
    def stage(value, **extra):
        return dict(seconds=value, origin="computed", **extra)

    similarity, encoding = seconds["e5_and_cosine"], seconds["e5_encoding"]
    return dict(ner=stage(seconds["query_analysis"]),
                e5=stage(similarity, encoding_seconds=encoding, cosine_and_validation_seconds=similarity - encoding),
                linking=stage(seconds["entity_linking"] - similarity), bfs=stage(seconds["graph_retrieval"]),
                evidence=stage(seconds["evidence_extraction"]),
                rerank=stage(seconds["path_reranking"] + seconds["document_ranking"]))


def evaluate(question, gold, nodes, search, expected_fingerprint, *, variant=VARIANT):
    started = perf_counter()
    result = search(question.text)
    retrieval, linking = result["retrieval"], result["linking"]
    require(retrieval["graph_fingerprint"] == expected_fingerprint, "Отпечаток Neo4j изменился")
    timings = historical_timings(result["seconds"])
    trace = dict(seeds=result["seeds"], seeds_before_cap=len(linking["seeds"]),
                 candidates=linking["candidates"], unresolved_mentions=linking["unresolved_mentions"])
    row = evaluate_metrics(question, variant, retrieval, result["evidence"], result["ranking"], gold, nodes,
                           timings, trace, include_evidence_text=True)
    row.update(wall_seconds=perf_counter() - started, stage_seconds=result["seconds"],
               assessment="diagnostic_draft" if question.group == "D" else "human_reviewed",
               review_status=gold["review_status"], query_analysis=result["analysis"],
               ranking_excluded=result["ranking"]["excluded"],
               candidate_paths=[describe_path(path) | dict(evidence_status=bundle["status"],
                                                          navigation_valid=bundle["navigation_valid"])
                                for path, bundle in zip(retrieval["paths"], result["evidence"], strict=True)])
    return row


def run_questions(directory, fingerprint, questions, saved, operation, *, progress=True, variant=VARIANT):
    with tqdm(total=len(questions), initial=len(saved), unit="вопрос", desc=variant, disable=not progress) as bar:
        for question in questions:
            if question.key in saved:
                continue
            bar.set_postfix_str(question.question_id)
            row = operation(question)
            key = historical.digest([fingerprint, question.key, variant])
            write_json(historical.checkpoint_path(directory, question, variant),
                       dict(key=key, record=row, sha256=historical.digest(row)))
            saved[question.key] = row
            bar.update()


def restore(directory, fingerprint, questions, *, variant=VARIANT):
    saved = {}
    for q in questions:
        path = historical.checkpoint_path(directory, q, variant)
        row = historical.read_record(path, historical.digest([fingerprint, q.key, variant]))
        if row and (row["question"], row["key"], row["variant"], row["status"]) == (q.text, q.key, variant, "COMPLETE"):
            saved[q.key] = row
        elif path.is_file():
            tqdm.write(f"{q.key} | checkpoint будет пересчитан")
    return saved


def summary(rows):
    result = summarize(rows)
    if rows:
        result["mean_unique_documents"] = mean(len(row["top_docs"]) for row in rows)
        if "stage_seconds" in rows[0]:
            for name in ("path_reranking", "document_ranking"):
                result[f"mean_{name}_seconds"] = mean(row["stage_seconds"][name] for row in rows)
    return result


def publish_reports(directory, config, manifest, questions, saved, baseline, *, variant=VARIANT):
    summaries, comparisons = [], {}
    rows = [saved[q.key] for q in questions if q.key in saved]
    for group in ("ALL", "A", "B", "C"):
        keys = [q.key for q in questions if q.group in REVIEWED_CATEGORIES and group in ("ALL", q.group)]
        paired = [key for key in keys if key in saved]
        if not keys:
            continue
        for profile, source in (("Historical-C", baseline), (variant, saved)):
            summaries.append(dict(group=group, variant=profile, completed=len(paired), expected=len(keys),
                                  **summary([source[key] for key in paired])))
        if paired:
            before, after = (summary([source[key] for key in paired]) for source in (baseline, saved))
            comparisons[group] = dict(questions=paired, delta={k: after[k] - before[k] for k in QUALITY})
    diagnostic = [row for row in rows if row["dataset_group"] == "D"]
    results = dict(manifest=manifest, summary=summaries, paired_effects=comparisons,
                   historical_c_all_25=summary(list(baseline.values())),
                   questions=[dict(key=row["key"], **variant_deltas(baseline[row["key"]], row))
                              for row in rows if row["key"] in baseline],
                   diagnostic_questions=[dict(key=row["key"], assessment=row["assessment"], metrics=row["metrics"])
                                         for row in diagnostic], SemanticEvidenceCoverage="NOT_EVALUATED")
    graph = config["identity"]["graph"]
    corpus = variant.removesuffix("-C1")
    comparison_note = ("Тем же документам соответствуют новый слой концептов и другой формат фактологических рёбер."
                       if variant == CONTROL_VARIANT else "Дельты отражают совместное изменение корпуса, графа и линковки.")
    fields = {**MAIN_FIELDS, "candidate_recall_micro": "Candidate Recall", "mean_unique_documents": "All Docs"}
    report = [f"# {corpus} — Shared Concepts V2", "",
              f"**{manifest['status']}** · {len(rows)}/{len(questions)} вопросов", "",
              f"Профиль {POLICY.variant}, Name {POLICY.threshold_name:.2f}, alpha {POLICY.alpha:.2f}, "
              f"Top-K {POLICY.top_k}. Поколение `{graph['generation']}`.", "",
              f"Сравнение A–C использует одинаковые вопросы и Gold. Исторический граф содержит "
              f"{config['identity']['baseline']['document_count']} документов, текущий — {graph['document_count']}. "
              f"{comparison_note} Документы вне Gold могут быть релевантны.", "",
              "## Метрики A–C", "",
              *format_table(("Группа", "Профиль", "Пар", *fields.values()),
                            ((s["group"], s["variant"], f"{s['completed']}/{s['expected']}",
                              *(f"{s[k]:.3f}" if k in s else "—" for k in fields)) for s in summaries)), "",
              "Исторический latency включает наблюдавшиеся холодные загрузки и использует кэш стадий. "
              f"{corpus} измеряет загрузку в отдельной секции. Задержки двух запусков зависят от среды.", "",
              "## Холодная загрузка по попыткам, с", "",
              *format_table(("Попытка", "Артефакты и векторы", "GLiNER", "E5"),
                            ((i, *(f"{a['cold_seconds'][k]:.3f}" if k in a['cold_seconds'] else "—"
                                   for k in ("artifacts_and_vectors", "gliner", "e5")))
                             for i, a in enumerate(manifest["attempts"], 1))), "",
              "## D — диагностика черновой разметки", "",
              *format_table(("Вопрос", "Draft Recall", "Factual", "Кандидаты", "Документы Top-5"),
                            ((r["key"], f"{r['metrics']['GoldDocRecall@5']:.3f}",
                              f"{r['metrics']['FactualGoldDocRecall@5']:.3f}", r["candidate_count"],
                              len(r["top_docs"])) for r in diagnostic)), "",
              "Подробности сохранены в [per_question.jsonl](per_question.jsonl), "
              "[per_question.csv](per_question.csv) и [results.json](results.json).", ""]
    write_report_files(directory, results, rows, summaries, "\n".join(report))
    scalar_metrics = ("GoldDocRecall@5", "FactualGoldDocRecall@5", "AllRequiredDocs@5", "EvidenceWindowOverlap@5",
                      "GoldDocCandidateRecall", "FactualGoldDocCandidateRecall", "unique_factual_documents")
    columns = ("key", "assessment", "top_documents", "candidate_documents", "candidate_count", "wall_seconds",
               *scalar_metrics, "query_analysis", "e5_encoding", "e5_and_cosine", "entity_linking", "graph_retrieval",
               "evidence_extraction", "path_reranking", "document_ranking")
    csv_rows = [dict(key=r["key"], assessment=r["assessment"], top_documents=len(r["top_docs"]),
                     candidate_documents=len(r["candidate_documents"]), candidate_count=r["candidate_count"],
                     wall_seconds=r["wall_seconds"], **{k: r["metrics"][k] for k in scalar_metrics},
                     **r["stage_seconds"]) for r in rows]
    write_csv(directory / "per_question.csv", csv_rows, columns)


def run(directory, args):
    started = perf_counter()
    attempt = dict(started_at_utc=historical.utc_now(), cold_seconds={}, status="RUNNING")
    originals = documents()
    all_questions, references = load_references(originals)
    baseline, baseline_identity = load_baseline(all_questions, references)
    config_path = directory / "config.json"
    previous = historical.read_json(config_path) if args.resume else None
    requested = {key if key.startswith("3A52-") else f"3A52-{key}" for key in args.question_id or ()}
    require(requested <= {q.question_id for q in all_questions}, "Неизвестный ID вопроса")
    if previous and not requested:
        requested = set(previous["question_ids"])
    questions = [q for q in all_questions if not requested or q.question_id in requested]
    credentials = read_credentials(args.neo4j_env)

    clock = perf_counter()
    inputs, graph = load_generation(args.graph_root, include_publication=True)
    namespace = graph["namespace"]
    variant = CONTROL_VARIANT if namespace == CORPUS30_SHARED_CONCEPTS_V2_NAMESPACE else VARIANT
    verify_source_documents(originals, inputs.source["documents"], "Файловое поколение")
    linker = build_linker(inputs, args.e5_model)
    recipe = inputs.metadata["recipe"]
    del inputs
    attempt["cold_seconds"]["artifacts_and_vectors"] = perf_counter() - clock

    target = graph["target"]
    with GraphDatabase.driver(target["uri"], auth=credentials, connection_timeout=10,
                              max_transaction_retry_time=0) as driver:
        clock = perf_counter()
        retriever, extractor, fingerprint, nodes = verify_graph(driver, graph, originals, linker.entities)
        attempt["preflight_seconds"] = perf_counter() - clock
        graph["graph_fingerprint"] = fingerprint
        tracked_code = [Path(__file__), historical.HERE / "integrated_benchmark_reporting.py",
                        historical.HERE / "run_integrated_benchmark.py", historical.HERE / "run_document_aware.py",
                        historical.HERE / "run_block_c.py", historical.HERE / "validate_draft.py"]
        tracked_code.extend(ROOT / "scripts" / name for name in ("search_shared_concepts_v2.py", "link_corpus100.py"))
        tracked_code.extend(ROOT / "src/cgraph" / f"{name}.py" for name in (
            "query_analysis", "entity_linking", "entity_linking_v2", "graph_retrieval", "retrieval_types",
            "evidence_extraction", "path_reranking", "document_ranking", "search_profile"))
        identity = dict(graph=graph, baseline=baseline_identity, questions_sha256=historical.DATASET_HASHES["approved"],
                        source_lock_sha256=historical.LOCK_SHA256,
                        models=dict(GLiNER=dict(id=MODEL_ID, files_sha256=E3_HASHES),
                                    E5=dict(id=recipe["model"], revision=recipe["revision"],
                                            files_sha256=recipe["model_files_sha256"])),
                        python=sys.version.split()[0], versions={pkg: version(pkg) for pkg in (
                            "torch", "gliner2", "tokenizers", "transformers", "numpy", "neo4j")},
                        code_sha256={p.relative_to(ROOT).as_posix(): sha(p) for p in tracked_code})
        config = dict(benchmark=variant, schema_version=1, identity=identity, question_ids=[q.question_id for q in questions],
                      linking=asdict(POLICY), traversal=dict(limits=asdict(LIMITS), seed_fair=SEARCH_PROFILE.seed_fair),
                      reranker=dict(policy=SEARCH_PROFILE.reranker, top_k=RERANK_TOP_K),
                      gliner_threshold=SEARCH_PROFILE.gliner_threshold,
                      search_profile=dict(sha256=SEARCH_PROFILE.sha256, mode=SEARCH_PROFILE.mode,
                                          order=SEARCH_PROFILE.order))
        run_fingerprint = historical.digest(config)
        if previous is not None:
            require(previous == config, "Resume требует то же поколение, вопросы, код, модели и настройки")
        else:
            write_json(config_path, config)
        manifest_path = directory / "manifest.json"
        manifest = historical.read_json(manifest_path) if manifest_path.is_file() else dict(
            started_at_utc=attempt["started_at_utc"], fingerprint=run_fingerprint, expected_questions=len(questions),
            attempts=[])
        require(manifest["fingerprint"] == run_fingerprint, "Manifest принадлежит другому запуску")
        saved = restore(directory, run_fingerprint, questions, variant=variant)
        attempt.update(restored_questions=len(saved), git_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip())
        if manifest["attempts"] and manifest["attempts"][-1]["status"] == "RUNNING":
            manifest["attempts"][-1]["status"] = "INTERRUPTED"
        manifest["attempts"].append(attempt)
        manifest.update(status="RUNNING", completed_questions=len(saved))
        write_json(manifest_path, manifest)
        remaining = len(questions) - len(saved)
        tqdm.write(f"Восстановлено {len(saved)}/{len(questions)} вопросов; в очереди {remaining}.")
        code = 0
        try:
            if remaining:
                e3 = E3Extractor()
                with historical.model_output(directory / "model_load.log"):
                    for name, load in (("gliner", e3.load), ("e5", linker.encoder.load)):
                        clock = perf_counter()
                        load()
                        attempt["cold_seconds"][name] = perf_counter() - clock
                write_json(manifest_path, manifest)
                analyzer = QueryAnalyzer(e3, threshold=config["gliner_threshold"])

                def search(text):
                    return search_stages(text, POLICY, analyzer, linker, retriever, extractor)

                def operation(question):
                    attempt["last_question"] = question.key
                    return evaluate(question, references[question.key], nodes, search, fingerprint, variant=variant)

                run_questions(directory, run_fingerprint, questions, saved, operation,
                              progress=not args.no_progress, variant=variant)
            attempt["status"] = "COMPLETE"
        except KeyboardInterrupt:
            code, attempt["status"] = 130, "INTERRUPTED"
        except Exception as exc:
            code, attempt["status"] = 3, "FAILED"
            attempt["error"] = f"{type(exc).__name__}: {exc}"
            tqdm.write(attempt["error"], file=sys.stderr)
        finally:
            attempt.update(finished_at_utc=historical.utc_now(), wall_seconds=perf_counter() - started)
            manifest.update(status="COMPLETE" if len(saved) == len(questions) else "PARTIAL",
                            completed_questions=len(saved), finished_at_utc=attempt["finished_at_utc"])
            write_json(manifest_path, manifest)
            publish_reports(directory, config, manifest, questions, saved, baseline, variant=variant)
        print(f"{manifest['status']} | {len(saved)}/{len(questions)} | {directory}")
        return code


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--graph-root", type=Path, default=GRAPH_ROOT)
    parser.add_argument("--e5-model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--neo4j-env", type=Path)
    parser.add_argument("--question-id", nargs="+", type=str.upper, help="Фильтр для smoke, например A04 D01")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args(argv)
    directory = args.output_dir.resolve()
    require(Path.cwd().resolve() == ROOT, "Запустите из корня RESEARCH")
    require(not directory.is_relative_to(args.graph_root.resolve()), "Выберите каталог вне артефактов графа")
    print("ПРЕДУПРЕЖДЕНИЕ: ЗАГРУЗКА ЛОКАЛЬНЫХ МОДЕЛЕЙ И ОБХОД ГРАФА МОГУТ ЗАНЯТЬ ВРЕМЯ.",
          file=sys.stderr, flush=True)
    try:
        if args.resume:
            require((directory / "config.json").is_file(), "Для resume нужен существующий config.json")
            require(historical.read_json(directory / "config.json").get("benchmark") in (VARIANT, CONTROL_VARIANT),
                    "Этот каталог принадлежит другому benchmark")
        else:
            directory.mkdir(parents=True, exist_ok=False)
        with historical.run_lock(directory):
            return run(directory, args)
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f"FAILED | {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
