"""Сравнение Historical C, контрольного Corpus30 V2 и Corpus130 V2."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

import run_corpus130_benchmark as runner
from integrated_benchmark_reporting import atomic_text, format_table, write_csv, write_json

import build_corpus30_control as control
import corpus_graph_v2 as graph
import import_hybrid_concept_2g3 as stage2g3
from cgraph.entity_linking import PINNED_HASHES
from cgraph.search_profile import SEARCH_PROFILE
from shared_concepts_v2_pipeline import load_checked

HISTORICAL = "Historical-C"
PROFILE_NAMES = (HISTORICAL, runner.CONTROL_VARIANT, runner.VARIANT)
EXPANDED = runner.historical.HERE / "corpus130_runs/run-20261129-221828"
METRICS = (
    ("gold_recall_micro", "Gold micro"), ("gold_recall_macro", "Gold macro"),
    ("factual_recall_micro", "Factual micro"), ("all_required_rate", "AllRequired"),
    ("window_overlap_micro", "Window overlap"), ("candidate_recall_micro", "Candidate micro"),
    ("mean_unique_documents", "Документы"), ("mean_standalone_seconds", "Этапы, с"),
)
FIELDS = ("document_id", "head_id", "relation_type", "tail_id")


def fact_inventory(edges, *, historical):
    multiplicity, sources = Counter(), {}
    for edge in edges:
        if edge["type"] != "RELEX_REL":
            continue
        props = edge["properties"]
        fact = tuple(props[k] for k in FIELDS)
        multiplicity[fact] += 1
        rows = (json.loads(props["source_relations_json"]) if historical
                else [json.loads(props["source_relation_json"])])
        ids = props["source_triple_ids"] if historical else [props["triple_id"]]
        runner.require(set(ids) == {row["triple_id"] for row in rows}, "Факт не совпадает с provenance")
        for row in rows:
            key = row["triple_id"]
            runner.require(key not in sources and row["document_id"] == props["document_id"], "Повтор исходной тройки")
            spans = sorted(tuple(w[k] for k in ("document_id", "window_id", "start", "end", "text"))
                           for w in row["evidence"])
            sources[key] = (fact, tuple(row[k] for k in FIELDS), spans)
    return multiplicity, sources


def fact_comparison(before, after):
    a, left = fact_inventory(before, historical=True)
    b, right = fact_inventory(after, historical=False)
    shared = left.keys() & right.keys()
    return dict(historical_edges=sum(a.values()), control_edges=sum(b.values()),
                historical_unique_signatures=len(a), control_unique_signatures=len(b),
                historical_only_signatures=len(a.keys() - b.keys()), control_only_signatures=len(b.keys() - a.keys()),
                multiplicity_changed_signatures=sum(a[k] != b[k] for k in a.keys() & b.keys()),
                historical_self_loops=sum(v for (_, h, _, t), v in a.items() if h == t),
                control_self_loops=sum(v for (_, h, _, t), v in b.items() if h == t),
                historical_source_triples=len(left), control_source_triples=len(right), shared_source_triples=len(shared),
                canonical_changed=sum(left[k][0] != right[k][0] for k in shared),
                source_fields_changed=sum(left[k][1] != right[k][1] for k in shared),
                source_windows_changed=sum(left[k][2] != right[k][2] for k in shared))


def load_run(directory, variant, questions):
    config = runner.historical.read_json(directory / "config.json")
    manifest = runner.historical.read_json(directory / "manifest.json")
    raw = runner.historical.read_json(directory / "results.json")
    rows = list(runner.jsonl(directory / "per_question.jsonl"))
    runner.require(config["benchmark"] == variant and manifest["status"] == "COMPLETE"
                   and runner.historical.digest(config) == manifest["fingerprint"] and raw["manifest"] == manifest
                   and manifest["completed_questions"] == 30 and len(rows) == len(questions) == 30
                   and config["linking"] == runner.asdict(runner.POLICY)
                   and config["traversal"] == dict(limits=runner.asdict(runner.LIMITS), seed_fair=SEARCH_PROFILE.seed_fair)
                   and config["reranker"] == dict(policy=SEARCH_PROFILE.reranker, top_k=runner.RERANK_TOP_K)
                   and config["gliner_threshold"] == SEARCH_PROFILE.gliner_threshold, "Неверный или неполный запуск")
    for q, row in zip(questions, rows, strict=True):
        runner.require((q.key, q.text) == (row["key"], row["question"]) and row["variant"] == variant
                       and row["status"] == "COMPLETE", "Строка не совпадает с исходным вопросом")
    return {row["key"]: row for row in rows}, config, manifest


def missing_reason(row, document_id):
    edge_paths = [p for p in row.get("candidate_paths", [])
                  if any(e["type"] == "RELEX_REL" and e["document_id"] == document_id for e in p["edges"])]
    relevant_ids = {p["path_id"] for p in edge_paths}
    reasons = Counter(entry["reason"] for entry in row.get("ranking_excluded", []) if entry["path_id"] in relevant_ids)
    seeded = any(s["document_id"] == document_id for s in row["linking"]["seeds"])
    linking_candidates = sum(s["document_id"] == document_id for s in row["linking"].get("candidates", []))
    if document_id not in row["candidate_documents"]:
        stage = "BFS: документ не появился среди кандидатов"
    elif document_id not in row["candidate_factual_documents"]:
        stage = "Кандидаты без подтверждённого фактологического ребра документа"
    elif any(reasons[code] for code in ("outside_top_k", "duplicate_factual_sources")):
        stage = "Допустимый кандидат за пределами Top-5 или дубликат"
    else:
        stage = "Факты среди кандидатов без допустимого пути в Top-5"
    return dict(stage=stage, seeded=seeded, linking_candidates=linking_candidates, factual_edge_candidates=len(edge_paths),
                ranking_exclusions=dict(sorted(reasons.items())), limits_hit=row["limits_hit"])


def verified_counts(root, config):
    actual = load_checked(root / "CURRENT.json")
    pinned = config["identity"]["graph"]
    runner.require(all(actual[k] == pinned[k] for k in ("request", "generation", "payload_sha256")),
                   "CURRENT расходится с benchmark")
    folder = root / "generations" / actual["request"]
    verification = load_checked(folder / "verification.json")
    runner.require(verification["status"] == "PASS" and runner.sha(folder / "catalog/catalog.json") == pinned["catalog_sha256"],
                   "Каталог или верификация не соответствуют benchmark")
    return folder, actual, verification


def graph_comparison(base, control_config, expanded_config):
    historical_config = runner.historical.read_json(runner.BASELINE / "config.json")["identity"]["graph"]
    snapshot = runner.ROOT / ".cache/semantic_concept_sweep/baseline.json"
    runner.require(runner.sha(snapshot) == PINNED_HASHES["baseline.json"], "Изменился исторический snapshot")
    nodes, edges = stage2g3.graph.unpack_snapshot(runner.historical.read_json(snapshot))
    original = runner.historical.read_json(stage2g3.REPORT / "manifest.json")
    runner.require(stage2g3.graph.snapshot_hash(nodes, edges) == original["source_sha256"]
                   and historical_config["graph_fingerprint"] == base["graph_fingerprint"],
                   "Исторический слой фактов не соответствует источнику Stage 2G.3")
    folder, pointer, measured = verified_counts(control.OUTPUT, control_config)
    expanded_dir, expanded_pointer, expanded = verified_counts(graph.OUTPUT, expanded_config)
    payload = graph.saved_payload(folder, pointer)
    catalog = load_checked(folder / "catalog/catalog.json")
    control_members = {r["properties"]["entity_id"] for r in payload["nodes"].values() if r["label"] == "RELEXEntity"}
    historical_members = {r["properties"]["entity_id"] for r in nodes.values() if r["label"] == "RELEXEntity"}
    runner.require(control_members == historical_members and len(control_members) == 811 and catalog["identity"]["parent"] is None,
                   "Контрольный граф использует другой набор сущностей или родительский каталог")
    facts = fact_comparison(edges.values(), payload["edges"].values())
    runner.require(facts["historical_edges"] == historical_config["relationship_counts"]["RELEX_REL"]
                   and measured["first"]["outside"] == measured["repeated"]["outside"]
                   and all(v["counts"]["relationships"].get("SIMILAR_TO", 0) == 0 for v in (measured, expanded)),
                   "Расходится исторический слой или проверка изоляции Neo4j")
    inventories = {HISTORICAL: dict(nodes=historical_config["node_counts"], relationships=historical_config["relationship_counts"]),
                   runner.CONTROL_VARIANT: measured["counts"], runner.VARIANT: expanded["counts"]}
    return dict(counts=inventories, facts=facts, exact_same_entity_ids=len(control_members),
                control_generation=pointer["generation"], expanded_generation=expanded_pointer["generation"],
                control_configuration=catalog["identity"]["config"], ee=catalog["identity"]["ee"],
                input=catalog["identity"]["input"], catalog_parent=catalog["identity"]["parent"],
                catalog_counts=catalog["statistics"], catalog_wall_seconds=catalog["wall_seconds"],
                publication=measured, expanded_verification_sha256=runner.sha(expanded_dir / "verification.json"),
                historical_facts_snapshot_sha256=runner.sha(snapshot))


def compare_questions(questions, gold, runs):
    rows, losses, misses = [], [], []
    for question in questions:
        if question.group not in runner.REVIEWED_CATEGORIES:
            continue
        key = question.key
        reference = gold[key]
        titles = {e["document_id"]: e["title"] for e in reference["evidence"]}
        views = {}
        for profile in PROFILE_NAMES:
            row = runs[profile][key]
            views[profile] = dict(metrics=row["metrics"], documents=row["top_docs"], factual_documents=row["top_factual_docs"],
                                  candidate_documents=row["candidate_documents"], limits_hit=row["limits_hit"],
                                  standalone_seconds=row["standalone_seconds"], timings=row["timings"],
                                  stage_seconds=row.get("stage_seconds"))
        rows.append(dict(key=key, question=question.text, gold_documents=sorted(titles), profiles=views))
        for profile in PROFILE_NAMES[1:]:
            row = runs[profile][key]
            for did in row["metrics"]["missing_gold_documents"]:
                misses.append(dict(question=key, profile=profile, document_id=did, title=titles[did],
                                   **missing_reason(row, did)))
        for before, after in ((HISTORICAL, runner.CONTROL_VARIANT), (HISTORICAL, runner.VARIANT),
                              (runner.CONTROL_VARIANT, runner.VARIANT)):
            a = set(runs[before][key]["metrics"]["gold_documents_in_top_5"])
            b = set(runs[after][key]["metrics"]["gold_documents_in_top_5"])
            for did in sorted(a - b):
                losses.append(dict(question=key, before=before, after=after, document_id=did, title=titles[did],
                                   **missing_reason(runs[after][key], did)))
    return rows, losses, misses


def aggregate(questions, runs):
    return {group: {profile: runner.summary([runs[profile][q.key] for q in questions
                                              if q.group in runner.REVIEWED_CATEGORIES and group in ("ALL", q.group)])
                    for profile in PROFILE_NAMES} for group in ("ALL", "A", "B", "C")}


def markdown(counts, summaries, rows, losses, misses, timing, diagnostics):
    facts = counts["facts"]
    missed_by_stage = Counter((r["profile"], r["stage"]) for r in misses)
    lines = ["# Контрольный эксперимент Shared Concepts V2 на Corpus30", "",
             "Здесь сопоставлены одни и те же 25 утверждённых вопросов. Контрольный и исторический графы содержат "
             "те же 30 документов и те же 811 идентификаторов сущностей. Контрольный каталог рассчитан заново "
             "на этих векторах Name/S1. Corpus30 V2 и Corpus130 V2 используют одинаковый профиль поиска C1.", "",
             "## Инвентарь графов", "",
             *format_table(("Профиль", "Документы", "Сущности", "Концепты", "Memberships", "RELEX_REL", "SIMILAR_TO"),
                           ((profile, *(item["nodes"].get(k, 0) for k in ("RELEXDocument", "RELEXEntity", "RELEXConcept")),
                             *(item["relationships"].get(k, 0) for k in ("HAS_SHARED_CONCEPT", "RELEX_REL", "SIMILAR_TO")))
                            for profile, item in counts["counts"].items())), "",
             f"В истории {facts['historical_edges']} фактологических рёбер, в контроле {facts['control_edges']}. "
             f"Сопоставлены {facts['shared_source_triples']} исходных троек и {facts['control_unique_signatures']} "
             "различимых направленных фактов по документу, каноническим концам и предикату. "
             f"Кратность различается для {facts['multiplicity_changed_signatures']} фактов. "
             f"Физических петель {facts['historical_self_loops']} и {facts['control_self_loops']} соответственно. "
             f"Поменялись канонические привязки {facts['canonical_changed']} исходных троек, "
             f"поля {facts['source_fields_changed']} троек и окна {facts['source_windows_changed']} троек.", "",
             "Исторические рёбра могут объединять исходные тройки. V2 хранит каждую тройку отдельным ребром. "
             "Это меняет гранулярность обхода и конкуренцию кандидатов за одинаковые лимиты BFS. "
             "Исторический профиль также использовал другой линкер и переходы SIMILAR_TO. Сравнение отражает "
             "совместный эффект этих условий и слоя концептов.", "", "## Метрики A–C", "",
             *format_table(("Группа", "Профиль", *(label for _, label in METRICS)),
                           ((group, profile, *(f"{metrics[k]:.3f}" for k, _ in METRICS))
                            for group, profiles in summaries.items() for profile, metrics in profiles.items())), "",
             "Число документов означает среднее число уникальных документов в Top-5. Остальные документы вне Gold "
             "сохраняются как найденные и могут быть релевантны.", "", "## Время", "",
             *format_table(("Профиль", "NER", "E5 и cosine", "Linking", "BFS", "Evidence", "Реранкинг", "Этапы суммарно"),
                           ((profile, *(f"{s[f'mean_{stage}_seconds']:.3f}" for stage in (
                               "ner", "e5", "linking", "bfs", "evidence", "rerank", "standalone")))
                            for profile, s in summaries["ALL"].items())), "",
             "Значения в секундах усреднены по A–C. Исторический standalone latency учитывает измеренные затраты "
             "на первое использование моделей и переиспользуемые стадии. V2 измеряет холодную загрузку отдельно. "
             "Показатели зависят от среды и не дают сопоставимой оценки ускорения.", "",
             *format_table(("Профиль V2", "Попытка", "Артефакты и векторы, с", "GLiNER, с", "E5, с", "Wall, с"),
                           ((profile, i, *(f"{a['cold_seconds'][k]:.3f}" if k in a['cold_seconds'] else "—"
                                           for k in ("artifacts_and_vectors", "gliner", "e5")),
                             f"{a['wall_seconds']:.3f}" if "wall_seconds" in a else "—")
                            for profile, attempts in timing.items() for i, a in enumerate(attempts, 1))), "",
             "## Отдельные вопросы A–C", "",
             "Ячейка содержит Gold Recall@5 и Candidate Recall через `/`.", "",
             *format_table(("Вопрос", *PROFILE_NAMES), ((row["key"], *(
                 f"{view['metrics']['GoldDocRecall@5']:.2f}/{view['metrics']['GoldDocCandidateRecall']:.2f}"
                 for view in row["profiles"].values())) for row in rows)), "", "## Потерянные Gold-документы", "",
             "Для каждого изменения указана первая наблюдаемая стадия потери. Попадание в кандидаты и причина "
             "исключения взяты из сохранённой трассы. Достижение лимита само по себе не объясняет потерю документа. "
             "Кандидаты EL посчитаны после порога Name и Top-K для каждого упоминания, до общего лимита seeds.", "",
             *format_table(("Профиль", "Стадия", "Пропущено пар вопрос–документ"),
                           ((profile, stage, n) for (profile, stage), n in sorted(missed_by_stage.items()))), "",
             *format_table(("Вопрос", "Переход", "Документ", "Стадия", "Кандидаты EL", "Seed", "Исключения"), (
                 (r["question"], f"{r['before']} → {r['after']}", r["title"].replace("|", "\\|"), r["stage"],
                  r["linking_candidates"], "да" if r["seeded"] else "нет",
                  ", ".join(f"{k}={n}" for k, n in r["ranking_exclusions"].items()) or "—")
                 for r in losses)), "", "## D · диагностические результаты", "",
             *format_table(("Вопрос", "Corpus30 V2 Draft Recall", "Corpus130 V2 Draft Recall"), (
                 (key, *(f"{by_profile[p]['GoldDocRecall@5']:.3f}" for p in PROFILE_NAMES[1:]))
                 for key, by_profile in diagnostics.items())), "",
             "Полные машинные данные о стадиях, потерях и происхождении графов сохранены в [three_graphs.json](three_graphs.json).", ""]
    return "\n".join(lines)


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--control-run", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    questions, gold = runner.load_references(runner.documents())
    baseline, base = runner.load_baseline(questions, gold)
    small, small_config, small_manifest = load_run(args.control_run, runner.CONTROL_VARIANT, questions)
    large, large_config, large_manifest = load_run(EXPANDED, runner.VARIANT, questions)
    runs = dict(zip(PROFILE_NAMES, (baseline, small, large), strict=True))
    counts = graph_comparison(base, small_config, large_config)
    summaries = aggregate(questions, runs)
    rows, losses, misses = compare_questions(questions, gold, runs)
    timing = {runner.CONTROL_VARIANT: small_manifest["attempts"], runner.VARIANT: large_manifest["attempts"]}
    diagnostics = {q.key: {p: runs[p][q.key]["metrics"] for p in PROFILE_NAMES[1:]}
                   for q in questions if q.group == "D"}
    result = dict(graphs=counts, summary=summaries, questions=rows, gold_losses=losses, gold_misses=misses, timing=timing,
                  diagnostic_d=diagnostics)
    write_json(args.output_dir / "three_graphs.json", result)
    atomic_text(args.output_dir / "three_graphs.md", markdown(counts, summaries, rows, losses, misses, timing, diagnostics))
    flat = [dict(question=row["key"], profile=profile, GoldDocRecall=view["metrics"]["GoldDocRecall@5"],
                 CandidateRecall=view["metrics"]["GoldDocCandidateRecall"],
                 FactualRecall=view["metrics"]["FactualGoldDocRecall@5"],
                 WindowOverlap=view["metrics"]["EvidenceWindowOverlap@5"], documents=len(view["documents"]),
                 stage_seconds=view["standalone_seconds"])
            for row in rows for profile, view in row["profiles"].items()]
    write_csv(args.output_dir / "three_graphs_per_question.csv", flat, tuple(flat[0]))
    print(f"PASS | {len(rows)} парных вопросов, {len(losses)} переходов с потерей Gold | {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
