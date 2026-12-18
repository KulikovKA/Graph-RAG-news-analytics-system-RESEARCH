"""Сводки и парный анализ финального retrieval benchmark."""

from collections import defaultdict
from itertools import combinations
from math import isfinite
from statistics import mean

from calibration.comp_ret_010_report import holm, paired_effect
from calibration.comp_ret_010b_audit import sets_for
from calibration.comp_ret_011_report import latencies, QUALITY
from calibration.interactions.cache import file_hash
from calibration.ofat_report import atomic_bytes, save_figure, save_json, write_csv


ARE = QUALITY[0]
TIMES = ("translation_seconds", "technical_seconds", "retrieval_seconds", "packing_seconds",
         "latency_seconds", "attempt_seconds", "process_rss_gib", "tree_rss_gib",
         "gpu_shared_gib", "gpu_dedicated_gib", "gpu_busiest_engine_percent")


def validate_matrix(rows, ids, methods, *, quality=True):
    keys = [(row["question_id"], row["method"]) for row in rows]
    expected = {(qid, method) for qid in ids for method in methods}
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError("Неполная матрица или повтор наблюдения")
    if quality and any(not 0 <= row[name] <= 1 for row in rows for name in QUALITY):
        raise ValueError("Некорректные quality metrics")


def validate_timing(row):
    for key in TIMES:
        value = row.get(key)
        if value is not None and (type(value) not in (int, float) or not isfinite(value) or value < 0):
            raise ValueError(f"Некорректное измерение: {key}")
    required = ("translation_seconds", "technical_seconds", "attempt_seconds", "tree_rss_gib", "process_rss_gib")
    if any(row.get(key) is None for key in required):
        raise ValueError("Неполная попытка")
    if row["context_ready"] != row["accepted"] or row["context_ready"] != (row.get("latency_seconds") is not None):
        raise ValueError("Несогласованный статус C2")
    if row["context_ready"]:
        parts = sum(row[key] for key in ("translation_seconds", "technical_seconds", "retrieval_seconds", "packing_seconds"))
        if parts > row["latency_seconds"] + 1e-6 or row["latency_seconds"] != row["attempt_seconds"]:
            raise ValueError("Несогласованные части wall-clock")


def quality_analysis(rows, meta, methods, config):
    validate_matrix(rows, meta, methods)
    cells = {(row["question_id"], row["method"]): row for row in rows}
    strata = defaultdict(list)
    for qid, item in meta.items():
        for key in sets_for(item):
            strata[key].append(qid)
    summary, effects = [], []
    for (split, hop), qids in sorted(strata.items()):
        qids = sorted(qids)
        components = [meta[qid]["component"] for qid in qids]
        for method in methods:
            summary.append(dict(split=split, hop=hop, method=method, n=len(qids),
                                components=len(set(components)), **{metric: mean(cells[qid, method][metric]
                                for qid in qids) for metric in QUALITY}))
        family = []
        for left, right in combinations(methods, 2):
            for metric in QUALITY:
                delta = [cells[qid, right][metric] - cells[qid, left][metric] for qid in qids]
                family.append(dict(split=split, hop=hop, left=left, right=right, metric=metric,
                                   primary=split == "HOLDOUT" and hop == "multi_hop", p_holm=None,
                                   **paired_effect(delta, components, config["seed"], config["draws"])))
        holm(family)
        effects.extend(family)
    return summary, effects


def performance(rows, meta, methods):
    groups = defaultdict(list)
    for row in rows:
        validate_timing(row)
        for split, hop in sets_for(meta[row["question_id"]]):
            groups[split, hop, row["method"]].append(row)
    summary = []
    for (split, hop, method), group in sorted(groups.items()):
        for metric in TIMES:
            values = [row[metric] for row in group if row.get(metric) is not None]
            stats = latencies(values) if values else dict(mean=None, p50=None, p95=None, n=0)
            summary.append(dict(split=split, hop=hop, method=method, metric=metric, attempts=len(group),
                                maximum=max(values) if values else None,
                                ready=sum(row["context_ready"] for row in group), **stats))
    return summary


def paired_latency(rows, meta, methods, config):
    cells = {(row["question_id"], row["method"]): row for row in rows}
    ids = sorted({row["question_id"] for row in rows})
    validate_matrix(rows, ids, methods, quality=False)
    strata = defaultdict(list)
    for qid in ids:
        for key in sets_for(meta[qid]):
            strata[key].append(qid)
    output = []
    for (split, hop), qids in sorted(strata.items()):
        family = []
        for left, right in combinations(methods, 2):
            for metric in TIMES[:6]:
                matched = [q for q in qids if cells[q, left].get(metric) is not None
                           and cells[q, right].get(metric) is not None]
                stats = dict(n=0, components=0, effect_pp=None, ci_low_pp=None, ci_high_pp=None, p_value=None)
                if matched:
                    delta = [cells[q, right][metric] - cells[q, left][metric] for q in matched]
                    stats = paired_effect(delta, [meta[q]["component"] for q in matched], config["seed"], config["draws"])
                for key in ("effect", "ci_low", "ci_high"):
                    value = stats.pop(key + "_pp")
                    stats[key + "_seconds"] = value / 100 if value is not None else None
                family.append(dict(split=split, hop=hop, left=left, right=right, metric=metric,
                                   attempted_pairs=len(qids), p_holm=None, **stats))
        holm(family)
        output.extend(family)
    return output


def frontier(quality, timing):
    # Полное время сравнимо только при успешном прохождении всех запросов пилота.
    speed = {row["method"]: row for row in timing if row["split"] == "CALIBRATION" and row["hop"] == "all"
             and row["metric"] == "latency_seconds"}
    points = [dict(method=row["method"], are=row[ARE], p95=speed[row["method"]]["p95"],
                   eligible=speed[row["method"]]["ready"] == speed[row["method"]]["attempts"])
              for row in quality if row["split"] == "HOLDOUT" and row["hop"] == "multi_hop"]
    for row in points:
        row["pareto"] = row["eligible"] and not any(other["eligible"] and other["are"] >= row["are"]
            and other["p95"] <= row["p95"] and (other["are"] > row["are"] or other["p95"] < row["p95"])
            for other in points)
    return points


def plots(folder, quality, timing, points, methods):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    x = np.arange(len(methods))
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
    for ax, metric in zip(axes.flat, QUALITY):
        for i, hop in enumerate(("single_hop_specific", "multi_hop")):
            values = {r["method"]: r[metric] for r in quality if r["split"] == "HOLDOUT" and r["hop"] == hop}
            ax.bar(x + (i - 0.5) * 0.36, [values[m] for m in methods], 0.36, label=hop)
        ax.set(title=metric, ylim=(0, 1), xticks=x, xticklabels=methods)
        ax.tick_params(axis="x", labelrotation=35)
        ax.legend(fontsize=8)
    axes.flat[-1].axis("off")
    paths = save_figure(folder, fig, "holdout_hop_quality")
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
    for ax, metric in zip(axes.flat, QUALITY):
        for i, split in enumerate(("ALL_DESCRIPTIVE", "HOLDOUT")):
            values = {r["method"]: r[metric] for r in quality if r["split"] == split and r["hop"] == "all"}
            ax.bar(x + (i - 0.5) * 0.36, [values[m] for m in methods], 0.36, label=split)
        ax.set(title=metric, ylim=(0, 1), xticks=x, xticklabels=methods)
        ax.tick_params(axis="x", labelrotation=35)
        ax.legend(fontsize=8)
    axes.flat[-1].axis("off")
    paths += save_figure(folder, fig, "quality")
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
    for ax, metric in zip(axes.flat, ("translation_seconds", "retrieval_seconds", "packing_seconds", "latency_seconds")):
        values = {r["method"]: r for r in timing if r["split"] == "CALIBRATION" and r["hop"] == "all" and r["metric"] == metric}
        for i, stat in enumerate(("mean", "p50", "p95")):
            ax.bar(x + (i - 1) * 0.25, [values[m][stat] if values[m][stat] is not None else np.nan for m in methods],
                   0.25, label=stat)
        ax.set(title=metric, ylabel="seconds", xticks=x, xticklabels=methods)
        ax.tick_params(axis="x", labelrotation=35)
        ax.legend()
    paths += save_figure(folder, fig, "latency")
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    for row in points:
        if row["eligible"]:
            ax.scatter(row["p95"], row["are"], color="tab:green" if row["pareto"] else "tab:gray")
            ax.annotate(row["method"], (row["p95"], row["are"]), xytext=(4, 4), textcoords="offset points")
    ax.set(xlabel="CALIBRATION pilot pipeline p95 (s)", ylabel="HOLDOUT multi-hop ARE", ylim=(0, 1))
    return paths + save_figure(folder, fig, "pareto")


def build(folder, quality, timing, meta, profiles, identity, config):
    methods = [p.method for p in profiles]
    validate_matrix(timing, identity["pilot"], methods, quality=False)
    top = {p.method: p.profile["top_k"] for p in profiles}
    quality = [dict(row, **meta[row["question_id"]], top_k=top[row["method"]]) for row in quality]
    timing = [dict(row, **meta[row["question_id"]]) for row in timing]
    summary, effects = quality_analysis(quality, meta, methods, config)
    for row in summary:
        row["top_k"] = top[row["method"]]
    speed = performance(timing, meta, methods)
    points = frontier(summary, speed)
    recommendation = min((row for row in points if row["pareto"]),
                         key=lambda r: (-r["are"], r["p95"], r["method"]), default=None)
    tables = dict(per_question_metrics=quality, quality=summary, per_question_latency=timing,
                  latency=speed, paired_statistics=effects, paired_latency=paired_latency(timing, meta, methods, config),
                  pareto=points)
    files = []
    for name, rows in tables.items():
        path = f"{name}.csv"
        write_csv(folder / path, rows)
        files.append(path)
    files += plots(folder, summary, speed, points, methods)
    lines = ["# COMP-RET-012 · Final Retrieval Benchmark", "", "## HOLDOUT multi-hop и warm pilot", "",
             "| Architecture | ARE | Evidence Recall | Recall@K | MRR | nDCG | Pipeline p95 (s) | Pareto |",
             "|---|---:|---:|---:|---:|---:|---:|---| "]
    for point in points:
        row = next(r for r in summary if r["method"] == point["method"] and r["split"] == "HOLDOUT" and r["hop"] == "multi_hop")
        values = " | ".join(f"{row[m]:.4f}" for m in (ARE, "evidence_recall", "recall", "mrr", "ndcg"))
        p95 = f"{point['p95']:.4f}" if point["p95"] is not None else "NA"
        lines.append(f"| {point['method']} | {values} | {p95} | {point['pareto']} |")
    lines += ["", "## Recommendation for MAIN", ""]
    if recommendation:
        lines.append(f"{recommendation['method']} (H4): максимальный HOLDOUT multi-hop ARE на Pareto frontier, "
                     f"ARE={recommendation['are']:.4f}, pilot p95={recommendation['p95']:.4f} s.")
        lines += ["", "Парные эффекты ARE выбранной архитектуры относительно остальных (HOLDOUT multi-hop)."]
        for row in effects:
            if not row["primary"] or row["metric"] != ARE or recommendation["method"] not in (row["left"], row["right"]):
                continue
            sign = 1 if row["right"] == recommendation["method"] else -1
            other = row["left"] if sign == 1 else row["right"]
            ci = (sorted([sign * row["ci_low_pp"], sign * row["ci_high_pp"]]) if row["ci_low_pp"] is not None else None)
            lines.append(f"- {other}: Δ={sign * row['effect_pp']:.2f} п.п., 95% CI={ci}, Holm p={row['p_holm']}.")
    else:
        lines.append("BLOCKED — ни одна архитектура не завершила все запросы пилота.")
    lines += ["", "Выбор ретроспективный, независимого HOLDOUT нет. Профили используют собственные FROZEN K и бюджеты. "
              "Latency только на CALIBRATION, один запрос за раз, без LLM. Сессии COMP-RET-011 и EXP-22 разнесены во времени. "
              "GPU counters выборочные, разделяемая GPU RAM и RSS не суммируются. Holm по 75 quality тестам и отдельно "
              "90 latency тестам на страту; CI номинальные. Парные latency эффекты рассчитаны на общих наблюдаемых запросах, "
              "число попыток и совпавших наблюдений указано в paired_latency.csv.",
              "", f"Переиспользовано quality: {len(quality)}; latency: {sum(r['source'].startswith('COMP-RET-011') for r in timing)}. "
              f"Новые latency: {sum(r['source'] == 'COMP-RET-012' for r in timing)}. "
              f"Переводы, отличные от H4 pilot: {sum(not r.get('translation_matches_pilot', True) for r in timing)}. "
              f"Контексты, отличные от архивного quality: {sum(r.get('context_matches_quality') is False for r in timing)}. "
              "Различия переводов ограничивают прямую сопоставимость исторического качества с новыми latency.",
              "", "## Артефакты", "", *[f"- [{name}]({name})" for name in files]]
    atomic_bytes(folder / "README.md", ("\n".join(lines) + "\n").encode("utf-8"))
    files.append("README.md")
    save_json(folder / "complete.json", dict(status="COMPLETE", signature=file_hash(folder / "manifest.json"),
              quality_rows=len(quality), latency_rows=len(timing),
              recommendation=recommendation, files_sha256={name: file_hash(folder / name) for name in files}))
