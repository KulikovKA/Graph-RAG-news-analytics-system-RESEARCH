"""Атомарный отчёт и графики по наблюдениям COMP-RET-011."""

from collections import defaultdict
from statistics import mean

import numpy as np

from calibration.comp_ret_010_report import holm, paired_effect
from calibration.comp_ret_010_retrieval import QUALITY
from calibration.comp_ret_010b_audit import sets_for
from calibration.interactions.cache import file_hash
from calibration.ofat_report import atomic_bytes, save_figure, save_json, write_csv


SEED = 20261217
DRAWS = 2000
ARE = QUALITY[0]
PRIMARY_METRICS = ((ARE, "mean_six"), (ARE, "hybrid_graph"), ("evidence_recall", "mean_six"))


def latencies(values):
    return dict(mean=mean(values), p50=float(np.percentile(values, 50)),
                p95=float(np.percentile(values, 95)), n=len(values))


def speedup(base, variant):
    return base / variant if base is not None and variant and variant > 0 else None


def timing_summary(rows):
    groups = defaultdict(list)
    for row in rows:
        if row.get("phase") != "warm":
            continue
        groups[row["stage"], row["cohort"], row["mode"]].append(row)
    result = []
    baseline = dict(A="A0", B="B0", C="C0", D="H0")
    for (stage, cohort, mode), group in sorted(groups.items()):
        reference = groups.get((stage, cohort, baseline[stage]), [])
        matched = {r["sample"] for r in reference} & {r["sample"] for r in group}
        pair_a = [r["latency_seconds"] for r in reference if r["sample"] in matched]
        pair_b = [r["latency_seconds"] for r in group if r["sample"] in matched]
        acceleration = speedup(latencies(pair_a)["p50"], latencies(pair_b)["p50"]) if matched else None
        values = {key: latencies(observed) for key in sorted({key for row in group for key in row})
                  if (observed := [r[key] for r in group if type(r.get(key)) in (int, float)])}
        rates = {f"{key}_rate": mean(r[key] for r in group if isinstance(r.get(key), bool))
                 for key in ("accepted", "equal_archived_text", "equal_archived_raw", "equal_cpu_text",
                             "equal_cpu_raw", "ranking_equal", "context_ready")
                 if any(isinstance(r.get(key), bool) for r in group)}
        result.append(dict(stage=stage, cohort=cohort, mode=mode, speedup=acceleration, n_paired=len(matched),
                           **rates,
                           **{f"{name}_{stat}": value for name, stats in values.items()
                              for stat, value in stats.items()}))
    return result


def quality_summary(rows, meta):
    grouped = defaultdict(dict)
    for row in rows:
        for split, hop in sets_for(meta[row["question_id"]]):
            grouped[row["comparison"], split, hop, row["method"]][row["question_id"], row["role"]] = row
            grouped[row["comparison"], split, hop, "mean_six"].setdefault(
                (row["question_id"], row["role"]), {})[row["method"]] = row

    output = []
    for (comparison, split, hop, method), cells in sorted(grouped.items()):
        qids = sorted({qid for qid, _ in cells})
        if any((qid, role) not in cells for qid in qids for role in ("cpu", "candidate")):
            raise ValueError(f"Неполная парная матрица {comparison} {method}")
        for metric in QUALITY:
            def value(qid, role):
                cell = cells[qid, role]
                return mean(r[metric] for r in cell.values()) if method == "mean_six" else cell[metric]

            base = [value(qid, "cpu") for qid in qids]
            candidate = [value(qid, "candidate") for qid in qids]
            delta = [b - a for a, b in zip(base, candidate, strict=True)]
            stats = paired_effect(delta, [meta[q]["component"] for q in qids], SEED, DRAWS)
            if method == "mean_six":
                pairs = [(cells[q, "cpu"][m], cells[q, "candidate"][m])
                         for q in qids for m in cells[q, "cpu"]]
            else:
                pairs = [(cells[q, "cpu"], cells[q, "candidate"]) for q in qids]
            comparable_context = [(left, right) for left, right in pairs
                                  if left.get("context_sha256") and right.get("context_sha256")]
            primary = split == "HOLDOUT" and hop == "multi_hop" and (metric, method) in PRIMARY_METRICS
            output.append(dict(comparison=comparison, split=split, hop=hop, method=method, metric=metric,
                               cpu=mean(base), candidate=mean(candidate), changed_questions=sum(d != 0 for d in delta),
                               changed_cells=sum(a[metric] != b[metric] for a, b in pairs),
                               contexts_comparable=len(comparable_context),
                               contexts_changed=sum(a["context_sha256"] != b["context_sha256"]
                                                    for a, b in comparable_context),
                               primary=primary, p_holm=None, **stats))
    primary_by_comparison = defaultdict(list)
    for row in output:
        if row["primary"]:
            primary_by_comparison[row["comparison"]].append(row)
    for rows in primary_by_comparison.values():
        holm(rows)
    return output


def eligible(summary, comparison, split, *, require_ci):
    group = [r for r in summary if r["comparison"] == comparison and r["split"] == split
             and r["hop"] == "multi_hop" and (r["metric"], r["method"]) in PRIMARY_METRICS]
    return len(group) == len(PRIMARY_METRICS) and all(
        r["effect_pp"] >= -1.0 - 1e-10
        and (not require_ci or (r["ci_low_pp"] is not None and r["ci_low_pp"] >= -3.0 - 1e-10))
        for r in group
    )


def plots(folder, timing, quality):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def draw(name, title, source, fields):
        points = [(label, row) for label, row in source if any(row.get(field) is not None for field, _ in fields)]
        if not points:
            return []
        figure, axis = plt.subplots(figsize=(max(6, min(len(points) * 0.8, 24)), 4.5), layout="constrained")
        x = np.arange(len(points))
        width = 0.8 / len(fields)
        for index, (field, legend) in enumerate(fields):
            axis.bar(x + (index - (len(fields) - 1) / 2) * width,
                     [row[field] if row.get(field) is not None else np.nan for _, row in points], width, label=legend)
        axis.set_xticks(x, [label for label, _ in points], rotation=30, ha="right")
        axis.set_ylabel(title)
        if len(fields) > 1:
            axis.legend()
        axis.grid(axis="y", alpha=0.25)
        return save_figure(folder, figure, name)

    def series(stage=None):
        return [(f"{row['mode']} · {row['cohort']}", row) for row in timing if stage in (None, row["stage"])]

    latency = [(f"latency_seconds_{field}", field) for field in ("mean", "p50", "p95")]
    fields = [
        ("translation_latency", "Translation (s)", series("A"), latency),
        ("translation_tokens", "Tokens/s", series("A"),
         [("prompt_tps_mean", "Prompt"), ("generation_tps_mean", "Generation")]),
        ("embedding_latency", "Embedding (s)", series("B"), latency),
        ("embedding_throughput", "Embeddings/s", series("B"), [("throughput_mean", "Throughput")]),
        ("embedding_similarity", "Distance to PyTorch", series("B"),
         [("cosine_error_mean", "1 − cosine"), ("l2_mean", "L2")]),
        ("vector_search_latency", "Vector search (s)", series("C"), latency),
        ("top_k_overlap", "Top-K overlap", [*series("B"), *series("C")], [("overlap_mean", "Overlap")]),
        ("end_to_end_latency", "End-to-end (s)", series("D"), latency),
        ("speedup", "CPU p50 / backend p50", series(), [("speedup", "Speedup")]),
        ("memory", "Peak resident memory (GiB)", series(),
         [("process_rss_gib_mean", "Process"), ("tree_rss_gib_mean", "Tree"),
          ("gpu_shared_gib_mean", "GPU shared"), ("gpu_dedicated_gib_mean", "GPU dedicated")]),
        ("are_evidence_recall", "Retrieval quality", [
            (f"{r['comparison']} · {r['method']} · {r['metric']}", r) for r in quality
            if r["method"] in ("mean_six", "hybrid_graph") and (r["metric"], r["method"]) in PRIMARY_METRICS
            and r["hop"] == "multi_hop"
            and r["split"] == ("HOLDOUT" if r["comparison"].startswith(("A/", "D/full")) else "CALIBRATION")
        ], [("cpu", "CPU"), ("candidate", "Candidate")]),
        ("breakdown", "Stage duration (s)", series("D"),
         [(key + "_seconds_mean", label) for key, label in
          (("translation", "Translation"), ("technical", "C2"), ("embedding", "Embedding"),
           ("vector", "Vector / linking matrix"), ("retrieval_other", "Other retrieval"), ("packing", "Packing"))]),
    ]
    return [path for arguments in fields for path in draw(*arguments)]


def report(folder, results, meta):
    measurements = [row for result in results.values() for row in result["measurements"]]
    quality = [row for result in results.values() for row in result["quality"]]
    timings = timing_summary(measurements)
    comparisons = quality_summary(quality, meta)
    statuses = {key: value["status"] for key, value in results.items()}
    details = {key: value["details"] for key, value in results.items()}
    for name, rows in (("measurements", measurements), ("timings", timings), ("quality", quality),
                       ("paired_quality", comparisons)):
        write_csv(folder / f"{name}.csv", rows)
    save_json(folder / "results.json", dict(status=statuses, details=details, timing=timings, quality=comparisons))
    figures = plots(folder, timings, comparisons)
    lines = ["# COMP-RET-011 · Аппаратное ускорение", "", "## Исполнение", ""]
    lines.extend(f"- EXP-21{stage} · {status}" for stage, status in statuses.items())
    for stage, detail in details.items():
        lines.append("")
        lines.extend(f"- {stage}/{mode} · {item['status']} · {item.get('reason', 'измерено')}"
                     for mode, item in detail.get("backends", {}).items())
    if "D" in details:
        lines.extend(("", f"Итоговый профиль · `{details['D'].get('selected', 'H0')}`"))
    lines.extend(("", "## Warm latency", "",
                  "| Этап | Режим | Набор | n | Mean, с | p50, с | p95, с | Парный speedup |",
                  "|---|---|---|---:|---:|---:|---:|---:|"))

    def display(value):
        return f"{value:.4f}" if value is not None else "—"

    for row in timings:
        cells = [f"EXP-21{row['stage']}", row["mode"], row["cohort"], str(row.get("latency_seconds_n", 0)),
                 *(display(row.get(f"latency_seconds_{key}")) for key in ("mean", "p50", "p95")),
                 display(row["speedup"])]
        lines.append("| " + " | ".join(cells) + " |")
    key_comparisons = [row for row in comparisons if row["primary"]]
    if key_comparisons:
        lines.extend(("", "## HOLDOUT multi-hop", "",
                      "| Сравнение | Архитектура | Метрика | CPU | Кандидат | Δ, п.п. | 95% CI, п.п. |",
                      "|---|---|---|---:|---:|---:|---:|"))
        for row in key_comparisons:
            cells = [row["comparison"], row["method"], row["metric"], display(row["cpu"]),
                     display(row["candidate"]), display(row["effect_pp"]),
                     f"[{display(row['ci_low_pp'])}, {display(row['ci_high_pp'])}]"]
            lines.append("| " + " | ".join(cells) + " |")
    lines.extend(("", "## Наблюдения", "",
                  "Латентность измерена по запросам после прогрева. Сводка и парные оценки доступны в CSV.",
                  "Windows GPU Performance Counters дают выборочные значения GPU памяти и загрузки процессов.",
                  "Пропуски счётчиков, NPU telemetry и отдельное время DMA обозначены как NOT AVAILABLE.",
                  "Память iGPU и NPU использует общую RAM. RSS и ёмкости устройства указываются отдельно.",
                  "Отдельные значения профилирования подтверждают выполнение, а парные CI оценивают качество.",
                  "Отсутствие значимого различия не устанавливает эквивалентность.", ""))
    lines.extend(f"- [{name}](plots/{name}.png)" for name in sorted(
        {name.split("/")[1].removesuffix(".png") for name in figures if name.endswith(".png")}))
    atomic_bytes(folder / "README.md", ("\n".join(lines) + "\n").encode())
    files = ("README.md", "results.json", "measurements.csv", "timings.csv", "quality.csv", "paired_quality.csv", *figures)
    save_json(folder / "report_manifest.json", dict(files_sha256={name: file_hash(folder / name) for name in files}))
