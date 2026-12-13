"""Парные отчёты, графики и Pareto для COMP-RET-007."""

from collections import defaultdict
import csv
from statistics import mean

import numpy as np

from calibration import ofat_report as report
from . import core


PRIMARY = "all_required_evidence"
CHARTS = (PRIMARY, "evidence_recall", "ndcg", "mrr", "map", "f1", "retention", "delta_are",
          "linked_entities", "seeds", "stage_loss", "latency_seconds", "end_to_end_attributed_stage_sum_seconds",
          "end_to_end_fresh_stage_sum_seconds")


def translation_metrics(rows, module, semantic_review):
    results = []
    for row in rows:
        translated, original = row["translated_en"], row["original_en"]
        metrics = core.formal_scores(original, translated, module) if translated is not None else {}
        changed = semantic_review.get((row["question_id"], row["num_beams"]))
        results.append(dict(row, **metrics, translation_success=float(translated is not None),
                            validation_failure=float(row["validation_status"] == "failed"),
                            protected_retry=float(row["retry_count"] > 0),
                            chrf=core.chrf(original, translated), exact_match=float(original == translated),
                            semantic_review_status="reviewed" if changed is not None else "unreviewed",
                            semantic_errors=changed))
    return results


def read_semantic_review(path):
    if path is None:
        return {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reviewed = {}
        for row in csv.DictReader(stream):
            key = row["question_id"], int(row["num_beams"])
            errors = row["error_types"].split("|") if row["error_types"] else []
            if key in reviewed or key[1] not in core.BEAMS or not set(errors) <= set(core.ERROR_TYPES):
                raise ValueError(f"Некорректная запись семантической проверки {key}")
            reviewed[key] = errors
    return reviewed


def paired_values(configuration, rows, meta):
    methods = tuple(item["method"] for item in configuration["profiles"])
    modes = configuration["spec"]["modes"]
    expected = {(qid, method, mode) for qid in meta for method in methods for mode in modes}
    observed = {(row["question_id"], row["method"], row["mode"]): row for row in rows}
    if len(observed) != len(rows) or set(observed) != expected:
        raise ValueError("Неполная или неоднозначная матрица наблюдений")
    if any(row["metrics"].get(PRIMARY) not in (0, 1) for row in rows):
        raise ValueError("Для каждого наблюдения нужен бинарный end-to-end ARE")
    return observed


def architecture_summary(configuration, rows, meta, samples=report.SAMPLES):
    observed = paired_values(configuration, rows, meta)
    modes = configuration["spec"]["modes"]
    methods = tuple(item["method"] for item in configuration["profiles"])
    weights = report.build_draws(meta, samples=samples)
    output, comparisons = [], []
    values = {key: report.values(row) for key, row in observed.items()}
    for group, (ids, indices, draws, components) in weights.items():
        if not ids:
            continue
        for method in methods:
            en = np.asarray([values[qid, method, core.EN][PRIMARY] for qid in ids])
            en_rate = float(en.mean())
            for mode in modes:
                data = [values[qid, method, mode] for qid in ids]
                chunks = [observed[qid, method, mode] for qid in ids]
                are = np.asarray([row[PRIMARY] for row in data])
                lo, hi = report.interval(draws, indices, are, np.ones(len(ids), dtype=bool))
                successful = [item["metrics"][PRIMARY] for item in chunks
                              if (item["status"] != "translation_failed" if mode.startswith(core.MT)
                                  else item["status"] == "ok")]
                output.append(dict(method=method, mode=mode, group=group, metric=PRIMARY, mean=float(are.mean()),
                                   ci_low=lo, ci_high=hi, n=len(ids), successful_n=len(successful),
                                   successful_are=mean(successful) if successful else None,
                                   lost=int(np.count_nonzero(en > are)), gained=int(np.count_nonzero(en < are)),
                                   unchanged=int(np.count_nonzero(en == are))))
                for metric, mean_value in (("retention", float(are.mean())/en_rate if en_rate else None),
                                           ("delta_are", float((are-en).mean()))):
                    output.append(dict(method=method, mode=mode, group=group, metric=metric, mean=mean_value, n=len(ids)))
                names = sorted(set().union(*data))
                for metric in names:
                    a = np.asarray([item.get(metric, np.nan) for item in data])
                    valid = a[np.isfinite(a)]
                    if metric != PRIMARY:
                        output.append(dict(method=method, mode=mode, group=group, metric=metric,
                                           mean=float(valid.mean()) if valid.size else None, n=int(valid.size),
                                           p50=float(np.percentile(valid, 50)) if valid.size else None,
                                           p95=float(np.percentile(valid, 95)) if valid.size else None))
                    references = [core.EN]
                    if configuration["experiment"] == "EXP-17" and mode not in (core.EN, core.MT):
                        references.append(core.MT)
                    for anchor in references:
                        if mode == anchor:
                            continue
                        b = np.asarray([values[qid, method, anchor].get(metric, np.nan) for qid in ids])
                        mask = np.isfinite(a) & np.isfinite(b)
                        delta = a-b
                        low, high = report.interval(draws, indices, delta, mask)
                        comparisons.append(dict(method=method, mode=mode, baseline=anchor, cohort=group,
                                                metric=metric, n=int(mask.sum()), components=components,
                                                delta=float(delta[mask].mean()) if mask.any() else None,
                                                ci_low=low, ci_high=high, exploratory=True))
    return output, comparisons


def translation_summary(rows):
    groups = defaultdict(list)
    for row in rows:
        cohort = row["question_type"]
        for group in ("all", cohort, *(("multi_hop",) if cohort.startswith("multi_hop_") else ())):
            groups[row["num_beams"], group].append(row)
    result = []
    for (beam, group), batch in sorted(groups.items()):
        record = dict(num_beams=beam, group=group, n=len(batch), semantic_reviewed=sum(
            row["semantic_review_status"] == "reviewed" for row in batch),
            bleu=core.corpus_bleu((row["original_en"], row["translated_en"]) for row in batch))
        for key in ("chrf", "exact_match", "translation_success", "validation_failure", "protected_retry",
                    "semantic_similarity", "names_entities_formal", "numbers_formal", "units_formal",
                    "abbreviations_formulas_formal", "negation_formal", "translation_latency",
                    "validation_latency", "protected_retry_latency", "language_detection_latency"):
            numbers = [row[key] for row in batch if row.get(key) is not None]
            record[key] = mean(numbers) if numbers else None
            if key.endswith("latency"):
                record[key+"_p50"] = float(np.percentile(numbers, 50)) if numbers else None
                record[key+"_p95"] = float(np.percentile(numbers, 95)) if numbers else None
        record["error_rate"] = 1 - record["translation_success"]
        result.append(record)
    return result


def pareto(summary, translations):
    points = []
    for row in translations:
        if row["group"] != "multi_hop":
            continue
        beam = row["num_beams"]
        mode = core.beam_mode(beam)
        quality = [item["mean"] for item in summary if (item["mode"], item["group"], item["metric"]) ==
                   (mode, "multi_hop", PRIMARY)]
        if not quality:
            continue
        for objectives, result, cost in (
                ("are_translation_latency", mean(quality), row["translation_latency"]),
                ("semantic_similarity_translation_latency", row["semantic_similarity"], row["translation_latency"])):
            if result is not None and cost is not None:
                points.append(dict(front=objectives, num_beams=beam, quality=result, seconds=cost))
        for field in ("end_to_end_attributed_stage_sum_seconds", "end_to_end_fresh_stage_sum_seconds"):
            times = [item["mean"] for item in summary if (item["mode"], item["group"], item["metric"]) ==
                     (mode, "multi_hop", field) and item["mean"] is not None]
            if times:
                points.append(dict(front="are_"+field, num_beams=beam, quality=mean(quality), seconds=mean(times)))
    for row in points:
        row["pareto"] = not any(other["front"] == row["front"] and other["quality"] >= row["quality"]
                                and other["seconds"] <= row["seconds"]
                                and (other["quality"] > row["quality"] or other["seconds"] < row["seconds"])
                                for other in points)
    return points


def limit_frequencies(configuration, observed, question_meta):
    results = []
    for mode in configuration["spec"]["modes"]:
        for profile in configuration["profiles"]:
            method = profile["method"]
            for group in report.COHORTS:
                ids = [qid for qid, meta in question_meta.items() if group in report.cohorts(meta)]
                diagnostics = [observed[qid, method, mode]["diagnostics"] for qid in ids]
                for field in ("limits_hit", "budgets_reached"):
                    records = [row[field] for row in diagnostics if isinstance(row.get(field), list)]
                    for limit in sorted({"__any__"} | {item for record in records for item in record}):
                        hits = sum(bool(record) if limit=="__any__" else limit in record for record in records)
                        results.append(dict(method=method, mode=mode, group=group, field=field, limit=limit,
                                            hits=hits, observed=len(records), missing=len(ids)-len(records),
                                            frequency=hits/len(records) if records else None))
    return results


def draw(folder, summary, translations, frontier, modes):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    written = []
    charts = [(metric, "multi_hop") for metric in CHARTS]
    charts.extend((PRIMARY, cohort) for cohort in report.COHORTS if cohort != "multi_hop")
    for metric, group in charts:
        rows = [row for row in summary if (row["metric"], row["group"]) == (metric, group) and row["mean"] is not None]
        if not rows:
            continue
        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        for method, color in report.COLORS.items():
            points = sorted((row for row in rows if row["method"] == method), key=lambda row: modes.index(row["mode"]))
            if points:
                x = [modes.index(row["mode"]) for row in points]
                ax.plot(x, [row["mean"] for row in points], marker="o", color=color, label=method)
                for index, row in zip(x, points, strict=True):
                    if row.get("ci_low") is not None:
                        ax.vlines(index, row["ci_low"], row["ci_high"], color=color, alpha=.5)
        ax.set_xticks(range(len(modes)), modes, rotation=20, ha="right")
        ax.set(title=group, ylabel=metric)
        ax.legend(fontsize=7)
        ax.grid(alpha=.25)
        written.extend(report.save_figure(folder, fig, f"{metric}_{group}"))
    for name in ("chrf", "bleu", "semantic_similarity", "translation_latency", "translation_success", "error_rate",
                 "validation_failure", "protected_retry"):
        rows = [row for row in translations if row["group"] == "multi_hop" and row.get(name) is not None]
        if rows:
            fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
            ax.plot([row["num_beams"] for row in rows], [row[name] for row in rows], marker="o", color="#3565a4")
            ax.set(xlabel="num_beams", ylabel=name)
            ax.grid(alpha=.25)
            written.extend(report.save_figure(folder, fig, f"{name}_beams"))
    for label in sorted({row["front"] for row in frontier}):
        rows = [row for row in frontier if row["front"] == label]
        fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
        ax.scatter([row["seconds"] for row in rows], [row["quality"] for row in rows], color="#3565a4")
        for row in rows:
            ax.annotate(str(row["num_beams"]), (row["seconds"], row["quality"]))
        front = sorted((row for row in rows if row["pareto"]), key=lambda row: row["seconds"])
        ax.plot([row["seconds"] for row in front], [row["quality"] for row in front], "k--")
        ax.set(xlabel="Секунды", ylabel=label)
        ax.grid(alpha=.25)
        written.extend(report.save_figure(folder, fig, "pareto_"+label))
    return written


def export(folder, configuration, rows, translations, module, question_meta, timings, semantic_review=None):
    formal = translation_metrics(translations, module, semantic_review or {})
    summary, comparisons = architecture_summary(configuration, rows, question_meta)
    metrics = translation_summary(formal)
    frontier = pareto(summary, metrics)
    grouped = paired_values(configuration, rows, question_meta)
    limits = limit_frequencies(configuration, grouped, question_meta)
    diagnostics = []
    for row in rows:
        qid, mode, method = row["question_id"], row["mode"], row["method"]
        baseline = grouped[qid, method, core.EN]
        a, b = baseline["evidence_steps"], row["evidence_steps"]
        changes = {}
        if a is not None and b is not None:
            changes = dict(evidence_lost=len(set(a)-set(b)), evidence_gained=len(set(b)-set(a)))
        for name in ("linked_entities", "seeds", "mentions"):
            x, y = baseline["diagnostics"].get(name), row["diagnostics"].get(name)
            changes["delta_"+name] = None if x is None or y is None else y-x
        for stage in row["stages"] or [{}]:
            diagnostics.append(dict(question_id=qid, mode=mode, method=method, **row["diagnostics"], **changes, **stage))
    report.write_csv(folder/"per_question_metrics.csv",
                     [dict(question_id=row["question_id"], mode=row["mode"], method=row["method"], key=row["key"],
                           status=row["status"], error_code=row["error_code"], **row["metrics"], **row["timing"])
                      for row in rows])
    report.write_csv(folder/"diagnostics.csv", diagnostics)
    report.write_csv(folder/"limit_frequencies.csv", limits)
    report.write_csv(folder/"summary.csv", summary)
    report.write_csv(folder/"pairwise_statistics.csv", comparisons)
    review_fields = ("question_id", "question_type", "num_beams", "translation_success", "validation_failure",
                     "protected_retry", "chrf", "exact_match", "semantic_similarity", "names_entities_formal",
                     "numbers_formal", "units_formal", "abbreviations_formulas_formal", "negation_formal",
                     "semantic_review_status", "semantic_errors")
    report.write_csv(folder/"translation_metrics.csv",
                     [{name: row.get(name) for name in review_fields} for row in formal], list(review_fields))
    report.write_csv(folder/"translation_aggregate.csv", metrics)
    report.write_csv(folder/"translation_errors.csv",
                     [dict(question_id=row["question_id"], num_beams=row["num_beams"], error_code=row["error_code"],
                           semantic_review_status=row["semantic_review_status"], semantic_errors=row["semantic_errors"],
                           validation_status=row["validation_status"], retry_count=row["retry_count"]) for row in formal])
    report.write_csv(folder/"pareto.csv", frontier, ["front","num_beams","quality","seconds","pareto"])
    report.save_json(folder/"timings.json", timings)
    report.save_json(folder/"summary.json", dict(experiment=configuration["experiment"], independent_holdout=False,
                     exploratory_intervals=True, bootstrap=dict(samples=report.SAMPLES, seed=report.SEED,
                     confidence=0.95, unit="source_component"), question_count=len(question_meta), summary=summary, translations=metrics,
                     pareto=frontier, comparisons=comparisons, limit_frequencies=limits))
    plots = draw(folder, summary, metrics, frontier, configuration["spec"]["modes"])
    text = [f"# COMP-RET-007 · {configuration['experiment']}", "",
            "Оценка на калибровочных вопросах Corpus200. Ошибки обработки остаются в знаменателе ARE.",
            "Bootstrap по компонентам источников, 2000 повторов, seed 20261203. Интервалы exploratory.",
            "В повторах из кеша замеры этапов сохраняются. Поле attributed — сумма этапов, "
            "fresh_stage_sum использует замеры с прогретыми моделями и без кеша запросов.",
            "Формальные метрики и косинус E5 — диагностические признаки, смысловые ошибки оцениваются по разметке.",
            "Профиль переводчика выбирает пользователь. ARE и две задержки представлены на Pareto совместно по архитектурам.",
            "", "- [Итоги](summary.csv)", "- [Парные сравнения](pairwise_statistics.csv)",
            "- [Переводы](translations.jsonl)", "- [Метрики перевода](translation_metrics.csv)",
            "- [Агрегаты переводчика](translation_aggregate.csv)", "- [Лимиты retrieval](limit_frequencies.csv)",
            "- [Ошибки](translation_errors.csv)", "- [Pareto](pareto.csv)", ""]
    text.extend(f"- [{name}]({name})" for name in plots if name.endswith(".png"))
    report.atomic_bytes(folder/"README.md", ("\n".join(text)+"\n").encode())
