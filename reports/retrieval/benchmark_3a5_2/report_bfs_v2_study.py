"""Отчёт матрицы BFS V2 по зафиксированным checkpoint-результатам."""
from argparse import ArgumentParser
from collections import Counter
from math import ceil
from pathlib import Path
from statistics import mean, median

import run_bfs_v2_study as study
from integrated_benchmark_reporting import atomic_text, encode_json, format_table, write_csv, write_json

runner = study.runner
LIMITS = ("max_candidates", "max_neighbors", "max_relationships", "max_hops", "max_seeds")
QUALITY = ("gold_recall_micro", "gold_recall_macro", "factual_recall_micro", "factual_recall_macro", "all_required_rate",
           "window_overlap_micro", "window_overlap_macro", "candidate_recall_micro", "candidate_recall_macro",
           "factual_candidate_recall_micro", "factual_candidate_recall_macro")
HEADLINES = (("factual_recall_micro", "Factual Recall micro"),
             ("gold_recall_micro", "Gold Recall micro"), ("window_overlap_micro", "Window Overlap micro"),
             ("p50_postlink_seconds", "p50 BFS + Evidence + rerank, с"))
COUNTERS = ("states_examined", "states_expanded", "relationships_examined", "candidate_count",
            "filtered_navigation_candidates", "candidate_shared_concept_paths", "candidate_multidoc_fact_paths",
            "seeds_omitted")
DOC_SETS = ("reached_documents", "candidate_documents", "candidate_factual_documents", "top_docs", "top_factual_docs")
DISPLAY = ("ALL", "A", "B", "C")


def later_seconds(row):
    times = row["stage_seconds"]
    return dict(bfs=times["graph_retrieval"], evidence=times["evidence_extraction"],
                rerank=times["path_reranking"] + times["document_ranking"])


def summarize(rows, expected):
    good = [row for row in rows if row["status"] == "COMPLETE"]
    failed = [row for row in rows if row["status"] == "ERROR"]
    timedout = [r for r in failed if r["error"]["timeout"]]
    result = dict(expected=expected, recorded=len(rows), successful=len(good), errors=len(failed),
                  timeouts=len(timedout), bfs_timeouts=sum(r["error"]["stage"] == "graph_retrieval" for r in timedout))
    if rows:
        result.update(error_rate=len(failed)/len(rows), timeout_rate=len(timedout)/len(rows))
    if timedout:
        result["timeout_stage_wall_seconds"] = {
            stage: list(round(r["stage_seconds"][stage], 6) for r in timedout
                        if r["error"]["stage"] == stage and stage in r["stage_seconds"])
            for stage in sorted({r["error"]["stage"] for r in timedout})}
    if not good:
        return result
    result.update(runner.summary(good))
    result.update({f"mean_{key}": mean(r[key] for r in good) for key in COUNTERS})
    result.update({f"mean_{key}": mean(len(r[key]) for r in good) for key in DOC_SETS})
    result["mean_validated_candidate_multidoc_fact_paths"] = mean(
        r["metrics"]["candidate_cross_document_factual_paths"] for r in good)
    result["mean_top5_validated_multidoc_fact_paths"] = mean(
        r["metrics"]["top_cross_document_factual_paths"] for r in good)
    result["reached_gold_recall_micro"] = sum(
        len(set(r["gold_docs"]) & set(r["reached_documents"])) for r in good) / result["gold_total"]
    for limit in LIMITS:
        result[f"{limit}_reached_rate"] = mean(limit in r["budgets_reached"] for r in good)
    stages = [later_seconds(row) for row in good]
    distributions = {name: sorted(s[name] for s in stages) for name in ("bfs", "evidence", "rerank")}
    distributions["postlink"] = sorted(sum(s.values()) for s in stages)
    for name, values in distributions.items():
        result.update({f"mean_{name}_seconds": mean(values), f"p50_{name}_seconds": median(values),
                       f"p95_{name}_seconds": values[ceil(.95 * len(values))-1]})
    # Подготовленная NLP-стадия общая для конфигураций, даже если runner записал её длительность в каждую строку.
    result["mean_computed_stage_seconds"] = result["mean_postlink_seconds"]
    return result


def matrix(config, rows, questions):
    groups = {name: [q.key for q in questions if q.group in runner.REVIEWED_CATEGORIES and (
        name == "ALL" or name == q.group)] for name in DISPLAY}
    cells, paired, best = [], [], []
    labels = config["config_ids"]
    index = {(r["corpus"], r["variant"], r["key"]): r for r in rows}
    for corpus in config["graphs"]:
        for group, keys in groups.items():
            if not keys:
                continue
            by_label = {label: {key: index[corpus, label, key] for key in keys if (corpus, label, key) in index}
                        for label in labels}
            for label, by_key in by_label.items():
                cells.append(dict(corpus=corpus, group=group, config=label, **summarize(list(by_key.values()), len(keys))))
                # Парные дельты используют вопросы с результатами с обеих сторон.
                for baseline in dict.fromkeys(("A200", f"A{label[1:]}")):
                    if baseline not in by_label or baseline == label:
                        continue
                    shared = [k for k in keys if k in by_key and k in by_label[baseline]
                              and by_key[k]["status"] == by_label[baseline][k]["status"] == "COMPLETE"]
                    if not shared:
                        continue
                    before, after = (summarize([b[k] for k in shared], len(shared)) for b in (by_label[baseline], by_key))
                    paired.append(dict(corpus=corpus, group=group, config=label, baseline=baseline, paired=len(shared),
                                       delta={key: after[key] - before[key] for key in (*QUALITY, "p50_postlink_seconds")}))
            if group not in ("ALL", "C"):
                continue
            # Для сравнения всех вариантов используем их общее множество успешных вопросов.
            shared = [k for k in keys if all(k in b and b[k]["status"] == "COMPLETE" for b in by_label.values())]
            if shared:
                comparable = {label: summarize([b[k] for k in shared], len(shared)) for label, b in by_label.items()}
                for metric, title in HEADLINES:
                    choose = min if metric.startswith("p50") else max
                    value = choose(s[metric] for s in comparable.values())
                    best.append(dict(corpus=corpus, group=group, title=title, metric=metric, value=value,
                                     paired=len(shared), expected=len(keys),
                                     configs=[label for label, s in comparable.items() if s[metric] == value]))
    return cells, paired, best


def decimal(value, decimals=3):
    return "—" if value is None else f"{value:.{decimals}f}"


def markdown(config, manifest, rows, cells, best):
    limits = [entry["limits"] for entry in config["configs"].values()]
    budgets = dict.fromkeys(tuple(limit[k] for k in ("max_candidates", "max_neighbors", "max_relationships"))
                            for limit in limits)
    budget_text = ", ".join("/".join(f"{value:,}".replace(",", " ") for value in budget) for budget in budgets)
    common = limits[0]
    linking = config["linking"]
    variant = "C1" if linking["threshold_score"] is None else "C2"
    lines = ["# Режимы FIFO BFS для Shared Concepts V2", "",
             f"**{manifest['status']}** · {manifest['recorded_evaluations']}/{manifest['expected_evaluations']} записей · "
             f"{manifest['completed_evaluations']} успешных · {manifest['error_evaluations']} ошибок", "",
             "A возвращает все допустимые кандидаты. B требует хотя бы один RELEX_REL. C требует RELEX_REL "
             "на последнем шаге. Во всех режимах FIFO сохраняет путь целиком и продолжает обход допустимых "
             "навигационных состояний. Фильтр B/C применяется к выдаче. При одинаковом бюджете "
             "отфильтрованный путь не расходует лимит возвращённых кандидатов.", "",
             f"Бюджеты кандидаты/соседи/отношения в этом запуске — {budget_text}. "
             f"Общие параметры включают {common['max_hops']} hops, {common['max_seeds']} seeds, "
             f"timeout {common['timeout_seconds']:g} с, GLiNER {config['gliner_threshold']:g}, Entity Linking {variant} "
             f"(Name {linking['threshold_name']:.2f}, alpha {linking['alpha']:.2f}, Top-K {linking['top_k']}) "
             f"и реранкер {config['reranker']} Top-{config['rerank_top_k']}. Оба графа читаются последовательными "
             "транзакциями чтения. Порядок конфигураций циклически сдвигается для каждого вопроса.", "",
             "## Покрытие и лучшие результаты", "",
             "Лидеры рассчитаны на общем наборе успешно обработанных вопросов для всех запущенных вариантов каждого корпуса. "
             "Таблицы ниже показывают метрики по успешным оценкам каждого варианта. Ошибки и timeout имеют собственные "
             "знаменатели. Выбор production-конфигурации остаётся открытым.", "",
             *format_table(("Корпус", "Группа", "Метрика", "Варианты", "Значение", "Общие вопросы"), (
                 (r["corpus"], r["group"], r["title"], ", ".join(r["configs"]), decimal(r["value"]),
                  f"{r['paired']}/{r['expected']}") for r in best)), ""]
    for corpus in config["graphs"]:
        for title, groups in (("Все утверждённые и категории A/B", ("ALL", "A", "B")), ("Категория C", ("C",))):
            subset = [s for s in cells if s["corpus"] == corpus and s["group"] in groups]
            if not subset:
                continue
            lines += [f"## {corpus} · {title}", "",
                      *format_table(("Группа", "Вариант", "Успех", "Ошибки", "Timeout", "Gold μ", "Gold M", "Factual μ",
                                     "AllRequired", "Window μ", "Candidate μ", "p50 после EL, с"), (
                          (s["group"], s["config"], f"{s['successful']}/{s['expected']}", s["errors"], s["timeouts"],
                           *(decimal(s.get(k)) for k in ("gold_recall_micro", "gold_recall_macro", "factual_recall_micro",
                                                        "all_required_rate", "window_overlap_micro", "candidate_recall_micro",
                                                        "p50_postlink_seconds"))) for s in subset)), ""]
        for group in ("ALL", "C"):
            subset = [s for s in cells if s["corpus"] == corpus and s["group"] == group]
            if not subset:
                continue
            lines += [f"### {corpus} · обход и время · {group}", "",
                      *format_table(("Вариант", "Состояния", "Выдано", "Отсеяно B/C", "Через концепт", "≥2 факт. док.",
                                     "≥2 валид. факт. док. Top-5", "Док. обхода / выдачи / с фактами",
                                     "BFS p50/p95, с", "Evidence p50/p95, с", "Rerank p50/p95, с"), (
                          (s["config"], *(decimal(s.get(k), 2) for k in (
                              "mean_states_examined", "mean_candidate_count", "mean_filtered_navigation_candidates",
                              "mean_candidate_shared_concept_paths", "mean_candidate_multidoc_fact_paths",
                              "mean_top5_validated_multidoc_fact_paths")),
                           " / ".join(decimal(s.get(k), 2) for k in ("mean_reached_documents", "mean_candidate_documents",
                                                                     "mean_candidate_factual_documents")),
                           *("/".join(decimal(s.get(f"{p}_{stage}_seconds")) for p in ("p50", "p95"))
                             for stage in ("bfs", "evidence", "rerank"))) for s in subset)), "",
                      *format_table(("Вариант", *(f"{name}, доля" for name in LIMITS)), (
                          (s["config"], *(decimal(s.get(f"{name}_reached_rate")) for name in LIMITS)) for s in subset)), ""]
        c = {(r["key"], r["variant"]): r for r in rows if r["corpus"] == corpus and r["dataset_group"] == "C"}
        if c:
            def c_cell(key, label):
                row = c.get((key, label))
                if row is None or row["status"] != "COMPLETE":
                    return "—" if row is None else row["error"]["stage"]
                metrics = row["metrics"]
                return f"{metrics['FactualGoldDocRecall@5']:.2f}/{metrics['top_cross_document_factual_paths']}"
            lines += [f"### {corpus} · вопросы C", "", "В ячейке Factual Recall и число проверенных многодокументных путей в Top-5.", "",
                      *format_table(("Вопрос", *config["config_ids"]), (
                          (key, *(c_cell(key, label) for label in config["config_ids"])) for key in sorted({x[0] for x in c}))), ""]
    errors = [r for r in rows if r["status"] == "ERROR"]
    lines += ["## Наблюдения и ограничения", "",
              "«Состояние» означает извлечение элемента очереди. Документы обхода включают проверенные seeds и "
              "документы допустимых состояний, поставленных в очередь, включая невыданный следующий кандидат "
              "при проверке лимита. Пул выдачи и документы с подтверждёнными фактами считаются отдельно. "
              "Отсев B/C считает только полные кандидаты, которые можно было бы выдать в A. "
              "Незавершённая половина концептуального перехода остаётся состоянием BFS.", "",
              "Частота достижения лимитов вычислена на успешных транзакциях с диагностикой. Для timeout измерено время "
              "вызова и сохранён серверный код ошибки. p95 использует nearest rank. Холодная загрузка записана в "
              "manifest.json. Latency после EL исключает общие кэшированные стадии NER и линковки. Поле standalone_seconds в исходных строках включает эти стадии для совместимости с прежним runner.", "",
              "## Ошибки", "",
              *format_table(("Корпус", "Вопрос", "Вариант", "Стадия", "Timeout", "Код / класс"),
                            ((r["corpus"], r["key"], r["variant"], r["error"]["stage"],
                              r["error"]["timeout"], r["error"]["code"] or r["error"]["type"]) for r in errors)), "",
              "## Группа D", "",
              "Пять черновых вопросов каждого корпуса доступны в разбивке per_evaluation.csv и в diagnostic_d "
              "results.json. Их метрики не входят в агрегаты A–C и рейтинг.", "",
              "[Агрегаты и парные дельты](results.json) · [Таблица оценок](per_evaluation.csv) · "
              "[Сырые ошибки](errors.jsonl)", ""]
    return "\n".join(lines)


def publish(source, output):
    config = runner.historical.read_json(source / "config.json")
    manifest = runner.historical.read_json(source / "manifest.json")
    runner.require(config["study"] == study.NAME and manifest["fingerprint"] == runner.historical.digest(config),
                   "Несогласованный manifest")
    questions, _ = runner.load_references(runner.documents())
    questions = [q for q in questions if q.question_id in config["question_ids"]]
    rows = list(runner.jsonl(source / "per_evaluation.jsonl"))
    original = {q.key: q.text for q in questions}
    unique = {(r["corpus"], r["variant"], r["key"]) for r in rows}
    runner.require(len(rows) == len(unique) == manifest["recorded_evaluations"] and all(
        r["corpus"] in config["graphs"] and r["variant"] in config["config_ids"] and r["question"] == original.get(r["key"])
        and r["status"] in ("COMPLETE", "ERROR") for r in rows), "Некорректный состав оценок")
    cells, paired, best = matrix(config, rows, questions)
    diagnostics = [dict(corpus=r["corpus"], config=r["variant"], question=r["key"], status=r["status"],
                        metrics=r.get("metrics"), error=r.get("error")) for r in rows if r["dataset_group"] == "D"]
    errors = [r for r in rows if r["status"] == "ERROR"]
    runner.require(len(errors) == manifest["error_evaluations"], "Число ошибок расходится с manifest")
    write_json(output / "results.json", dict(summary=cells, paired=paired, best=best, diagnostic_d=diagnostics,
                                              error_counts=dict(Counter(f"{r['error']['stage']}:{r['error']['type']}" for r in errors))))
    fields = list(dict.fromkeys(k for cell in cells for k in cell if k != "timeout_stage_wall_seconds"))
    write_csv(output / "comparison.csv", [{k: r[k] for k in fields if k in r} for r in cells], fields)
    entries = []
    keys = ("GoldDocRecall@5", "FactualGoldDocRecall@5", "EvidenceWindowOverlap@5", "GoldDocCandidateRecall",
            "FactualGoldDocCandidateRecall", "AllRequiredDocs@5")
    for row in rows:
        common = dict(corpus=row["corpus"], config=row["variant"], question=row["key"], status=row["status"],
                      error_stage=row.get("error", {}).get("stage"), timeout=row.get("error", {}).get("timeout", False))
        if row["status"] == "COMPLETE":
            common.update({k: row["metrics"][k] for k in keys}, **{k: row[k] for k in COUNTERS},
                          **{k: len(row[k]) for k in DOC_SETS}, **later_seconds(row),
                          postlink_seconds=sum(later_seconds(row).values()),
                          top5_validated_multidoc_fact_paths=row["metrics"]["top_cross_document_factual_paths"],
                          limits=" ".join(row["budgets_reached"]))
        else:
            common.update(**row["stage_seconds"])
        entries.append(common)
    write_csv(output / "per_evaluation.csv", entries, list(dict.fromkeys(k for item in entries for k in item)))
    atomic_text(output / "errors.jsonl", "".join(encode_json(row) + "\n" for row in errors))
    atomic_text(output / "comparison.md", markdown(config, manifest, rows, cells, best))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    publish(args.run, args.output_dir or args.run)


if __name__ == "__main__":
    main()
