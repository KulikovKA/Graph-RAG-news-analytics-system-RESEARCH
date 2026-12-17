"""Отчёт COMP-RET-010C по завершённым наблюдениям."""

from collections import Counter, defaultdict
from itertools import product
from statistics import mean

from calibration import comp_ret_010_protocol as p
from calibration import comp_ret_010_report as stats
from calibration.comp_ret_010_retrieval import QUALITY
from calibration.comp_ret_010b_audit import sets_for
from calibration.comp_ret_010b_report import quantile
from calibration.ofat_report import atomic_bytes, save_figure, save_json, write_csv


MODES = ("C0", "C1", "C2")
PAIRS = (("C0", "C1"), ("C0", "C2"), ("C1", "C2"))
PRIMARY = ("HOLDOUT", "multi_hop")
ARE = stats.ARE


def paired(rows, archive, settings):
    values = {(r["question_id"], r["mode"], r["method"]): r["all_required_evidence"] for r in rows}
    pairs, primary = [], []
    for split, hop in (("HOLDOUT", "multi_hop"), ("HOLDOUT", "all"), ("CALIBRATION", "all"),
                       ("ALL_DESCRIPTIVE", "multi_hop"), ("ALL_DESCRIPTIVE", "all")):
        qids = sorted(q for q, meta in archive.meta.items() if (split, hop) in sets_for(meta))
        if not qids:
            continue
        for left, right in PAIRS:
            for method in ("mean_six", "hybrid_graph"):
                profiles = archive.profiles if method == "mean_six" else [v for v in archive.profiles if v.method == method]
                differences = [mean(values[q, right, v.method] - values[q, left, v.method] for v in profiles) for q in qids]
                is_primary = (split, hop) == ("HOLDOUT", "multi_hop")
                result = dict(split=split, hop=hop, left=left, right=right, method=method, primary=is_primary,
                              p_holm=None, **stats.paired_effect(differences, [archive.meta[q]["component"] for q in qids],
                                                               settings["seed"], settings["draws"]))
                pairs.append(result)
                if is_primary:
                    primary.append(result)
    stats.holm(primary)
    return pairs


def rejected_table(by_key, archive):
    rejected = []
    for qid, meta in sorted(archive.meta.items()):
        old = archive.translations[qid, "A0"]
        if old["status"] == "PASS":
            continue
        line = dict(question_id=qid, split=meta["split"], hop=meta["category"], v1_status=old["status"],
                    v1_reason=old["attempts"][0]["validation"]["reason"])
        for mode in MODES:
            group = [by_key[qid, mode, profile.method] for profile in archive.profiles]
            line[mode + "_accepted"] = group[0]["accepted"]
            line[mode + "_mean_are"] = mean(r["all_required_evidence"] for r in group)
            for row in group:
                for metric in QUALITY:
                    line[f"{mode}_{row['method']}_{metric}"] = row[metric]
                line[f"{mode}_{row['method']}_origin"] = row["origin"]
        rejected.append(line)
    return rejected


def admission_metrics(rows, by_key):
    groups = defaultdict(list)
    for row in rows:
        for (split, hop), method in product(sets_for(row), (row["method"], "mean_six")):
            groups[split, hop, method, row["mode"]].append(row)
    result = []
    for (split, hop, method, mode), group in sorted(groups.items()):
        prior = [by_key[r["question_id"], "C0", r["method"]] for r in group]
        transitions = list(zip(group, prior, strict=True))
        rejected = [r for r, b in transitions if not b["accepted"]]
        gained = [r for r in rejected if r["accepted"]]
        lost = [b for r, b in transitions if b["accepted"] and not r["accepted"]]
        kept = [(r, b) for r, b in transitions if r["accepted"] and b["accepted"]]
        n = len(group)
        question_rows = {r["question_id"]: r for r in group}
        validation = [r["validation_seconds"] for r in question_rows.values()]
        result.append(dict(
            split=split, hop=hop, method=method, mode=mode, n_observations=n,
            n_questions=len(question_rows), admission_rate=sum(r["accepted"] for r in group) / n,
            block_rate=sum(not r["accepted"] for r in group) / n,
            v1_rejected_n=len({r["question_id"] for r in rejected}),
            v1_rejected_are=stats.average(r[ARE] for r in rejected),
            newly_admitted_questions=len({r["question_id"] for r in gained}),
            recovered_questions=len({r["question_id"] for r in gained if r[ARE]}),
            recovered_observations=sum(bool(r[ARE]) for r in gained),
            admission_gain_pp=100 * sum(r[ARE] for r in gained) / n,
            block_loss_pp=-100 * sum(r[ARE] for r in lost) / n,
            within_admitted_delta_pp=100 * sum(r[ARE] - b[ARE] for r, b in kept) / n,
            delta_pp=100 * sum(r[ARE] - b[ARE] for r, b in transitions) / n,
            validation_seconds_mean=stats.average(validation), validation_seconds_p50=quantile(validation, 50),
            validation_seconds_p95=quantile(validation, 95),
            validation_n=sum(v is not None for v in validation),
        ))
    return result


def build_report(folder, archive, store, manifest, memory):
    by_key = {}
    for qid, mode, profile in product(sorted(archive.meta), MODES, archive.profiles):
        key = qid, mode, profile.method
        row = store.get("retrieval", key)
        if (row is None or tuple(row[k] for k in ("question_id", "mode", "method")) != key
                or row["profile_key"] != profile.key or any(not 0 <= row[k] <= 1 for k in QUALITY)
                or (not row["accepted"] and any(row[k] for k in QUALITY))):
            raise ValueError(f"Некорректное наблюдение: {key}")
        by_key[key] = dict(row, **archive.meta[qid])
    rows = list(by_key.values())
    metrics = stats.retrieval_aggregates(rows, archive.meta)
    admission = admission_metrics(rows, by_key)
    pairs = paired(rows, archive, manifest["statistics"])
    rejected = rejected_table(by_key, archive)
    tables = dict(retrieval_metrics=metrics, per_question_metrics=rows, paired_statistics=pairs,
                  admission_metrics=admission, rejected_candidates=rejected)
    for name, table in tables.items():
        write_csv(folder / (name + ".csv"), table)
    origins = Counter(r["origin"] for r in rows)
    evaluated = [r for r in rows if r["origin"] == "evaluated"]
    walls = [r["retrieval_current_eval_wall_seconds"] for r in evaluated
             if r.get("retrieval_current_eval_wall_seconds") is not None]
    cache_sources = Counter((r.get("retrieval_measurement") or {}).get("retrieval_observation", "unknown")
                            for r in evaluated)
    summary = dict(status="COMPLETE", observations=len(rows), rejected_candidates=len(rejected),
                   retrieval_by_origin=dict(origins), unique_new_evaluations=origins["evaluated"],
                   evaluated_cache_sources=dict(cache_sources), current_evaluation_worker_seconds=sum(walls),
                   current_evaluation_timed_n=len(walls),
                   generations=0, peak_rss_bytes=memory.get("run"), rss_by_stage_bytes=memory,
                   independently_reviewed_candidates=0)
    save_json(folder / "summary.json", summary)
    save_json(folder / "results.json", dict(summary=summary, retrieval=metrics, admission=admission, paired=pairs))
    write_markdown(folder, metrics, admission, pairs, summary)
    figures = plots(folder, metrics, admission, pairs, summary, [v.method for v in archive.profiles])
    files = [*(name + ".csv" for name in tables), "summary.json", "results.json", "README.md", *figures]
    save_json(folder / "report_manifest.json", dict(actual=summary, input_manifest_sha256=p.digest(manifest),
              files_sha256={name: p.file_hash(folder / name) for name in files}))


def write_markdown(folder, metrics, admission, pairs, summary):
    def primary(table, mode, method):
        return next(r for r in table if (r["split"], r["hop"], r["mode"], r["method"]) == (*PRIMARY, mode, method))

    def percent(value):
        return "—" if value is None else f"{100 * value:.2f}%"

    lines = [
        "# COMP-RET-010C · Validator Ablation", "",
        "Основной разрез — ретроспективный HOLDOUT multi-hop. Блокировки остаются в знаменателе.",
        "При неизменном тексте и независимом поиске снятие блокировок не снижает безусловный ARE "
        "ранее допущенных запросов. Абляция измеряет покрытие retrieval. "
        "Успешный поиск не подтверждает лингвистическую или научную корректность перевода. "
        "Независимые экспертные метки отсутствуют.", "",
        "| Режим | Mean ARE | Hybrid Graph ARE | Допуск | Conditional Mean ARE | "
        "Mean ARE V1-block | Hybrid Graph ARE V1-block | Восстановлено вопросов | Вклад допуска, п.п. |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode in MODES:
        mean = primary(metrics, mode, "mean_six")
        hg = primary(metrics, mode, "hybrid_graph")
        a = primary(admission, mode, "mean_six")
        b = primary(admission, mode, "hybrid_graph")
        values = (mean[ARE], hg[ARE], a["admission_rate"], mean["are_conditional_on_accepted"],
                  a["v1_rejected_are"], b["v1_rejected_are"])
        lines.append("| " + " | ".join([mode, *map(percent, values), str(a["recovered_questions"]),
                                        f"{a['admission_gain_pp']:.2f}"]) + " |")
    lines += ["", "Восстановленный вопрос достигает ARE хотя бы в одной архитектуре после снятия блокировки.",
              "", "## Парные эффекты", "",
              "Разность правого и левого режима усредняется по question ID. Bootstrap и sign-flip "
              "используют компоненты общих источников. Holm применяется к шести основным сравнениям. "
              "Отсутствие значимости не устанавливает эквивалентность.", "",
              "| Пара | Endpoint | Δ, п.п. | 95% ДИ | p | p Holm |", "|---|---|---:|---|---:|---:|"]
    for r in pairs:
        if r["primary"]:
            fmt = lambda value: "—" if value is None else f"{value:.4g}"  # noqa: E731
            lines.append(f"| {r['left']} → {r['right']} | {r['method']} | {r['effect_pp']:.2f} | "
                         f"{fmt(r['ci_low_pp'])} … {fmt(r['ci_high_pp'])} | "
                         f"{fmt(r['p_value'])} | {fmt(r['p_holm'])} |")
    lines += ["", "## Измерения и происхождение", "",
              "| Режим | Проверка, мс (n) | Stage-sum, с | Покрытие наблюдений |",
              "|---|---:|---:|---:|"]
    for mode in MODES:
        r = primary(metrics, mode, "mean_six")
        a = primary(admission, mode, "mean_six")
        validation = a["validation_seconds_mean"]
        stage_sum = r["mean_end_to_end_stage_sum_seconds"]
        validation_ms = "—" if validation is None else f"{1e3 * validation:.3f}"
        stage_seconds = "—" if stage_sum is None else f"{stage_sum:.3f}"
        lines.append(f"| {mode} | {validation_ms} ({a['validation_n']}) | {stage_seconds} | "
                     f"{r['end_to_end_n']}/{r['n_observations']} |")
    rss = summary["peak_rss_bytes"]
    peak = "—" if rss is None else f"{rss / 1024**3:.2f} GiB"
    lines += ["", f"Peak process RSS по retrieval-сессиям — {peak}. "
              f"Уникальных вызовов evaluator — {summary['unique_new_evaluations']}. Новых переводов — 0.",
              f"Суммарное время вызовов по worker — {summary['current_evaluation_worker_seconds']:.2f} с "
              f"(n={summary['current_evaluation_timed_n']}).",
              "C0 использует архивное решение V1. Время самой проверки V1 отсутствует. "
              "C1/C2 измеряют текущую проверку. Stage-sum складывает архивное время генерации, "
              "известное время проверки и retrieval с упаковкой. Архивные и кешированные составляющие "
              "сохраняют происхождение в per_question_metrics.csv. Stage-sum не измеряет время текущего запуска.",
              "", "Профили, хеши входов и версии указаны в manifest.json. Контрольные суммы отчёта "
              "записаны в report_manifest.json.", ""]
    atomic_bytes(folder / "README.md", "\n".join(lines).encode("utf-8"))


def plots(folder, metrics, admission, pairs, summary, methods):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figures = []
    colors = ("#4863a0", "#23847f", "#cf8045")
    indexed = {(r["split"], r["hop"], r["method"], r["mode"]): r for r in (*metrics, *admission)}
    for r in metrics:
        key = r["split"], r["hop"], r["method"], r["mode"]
        indexed[key] = dict(r, **{k: v for k, v in indexed[key].items() if k not in r})

    def values(field, method="mean_six", hop="multi_hop", scale=1):
        known = [indexed.get(("HOLDOUT", hop, method, mode), {}).get(field) for mode in MODES]
        return [v * scale if v is not None else None for v in known]

    def bars(name, ylabel, series):
        fig, ax = plt.subplots(figsize=(max(5, len(series) * 1.25), 3.5), layout="constrained")
        for i, (mode, color) in enumerate(zip(MODES, colors, strict=True)):
            for j, (_, points) in enumerate(series):
                x = j + (i - 1) * .25
                if points[i] is None:
                    ax.annotate("NA", (x, 0), ha="center", fontsize=8)
                else:
                    ax.bar(x, points[i], .23, color=color, label=mode if j == 0 else None)
            if series[0][1][i] is None:
                ax.bar([], [], color=color, label=mode)
        ax.set_xticks(range(len(series)), [label for label, _ in series], rotation=15 if len(series) > 3 else 0)
        ax.set_ylabel(ylabel)
        ax.legend()
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
        figures.extend(save_figure(folder, fig, name))

    bars("mean_are", "Mean ARE (%)", [("HOLDOUT multi-hop", values(ARE, scale=100))])
    bars("hybrid_graph_are", "Hybrid Graph ARE (%)", [("HOLDOUT multi-hop", values(ARE, "hybrid_graph", scale=100))])
    bars("architectures", "ARE (%) · HOLDOUT multi-hop", [(m.replace("_", " "), values(ARE, m, scale=100)) for m in methods])
    hops = sorted({r["hop"] for r in metrics if r["split"] == "HOLDOUT"} - {"all", "multi_hop"})
    bars("hop_strata", "Mean ARE (%) · HOLDOUT", [(h, values(ARE, hop=h, scale=100)) for h in hops])
    bars("admission", "Rate (%) · HOLDOUT multi-hop",
         [(label, values(field, scale=100)) for label, field in (("Admission", "admission_rate"), ("Block", "block_rate"))])
    endpoints = (("Mean", "mean_six"), ("Hybrid Graph", "hybrid_graph"))
    for name, field, ylabel, scale in (
        ("v1_rejected", "v1_rejected_are", "ARE (%) · V1-blocked", 100),
        ("recovered", "recovered_questions", "Recovered questions", 1),
        ("admission_contribution", "admission_gain_pp", "Admission gain (pp)", 1),
        ("conditional_are", "are_conditional_on_accepted", "Conditional ARE (%)", 100),
    ):
        bars(name, ylabel + " · HOLDOUT multi-hop", [(label, values(field, method, scale=scale)) for label, method in endpoints])
    bars("validation_latency", "Check time (ms) · HOLDOUT multi-hop",
         [("p50", values("validation_seconds_p50", scale=1000)), ("p95", values("validation_seconds_p95", scale=1000))])
    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    primary = [r for r in pairs if r["primary"]]
    for i, r in enumerate(primary):
        if r["ci_low_pp"] is not None:
            ax.hlines(i, r["ci_low_pp"], r["ci_high_pp"], color=colors[0])
        ax.plot(r["effect_pp"], i, "o", color=colors[0])
    ax.set_yticks(range(len(primary)), [f"{r['left']} → {r['right']} · {r['method']}" for r in primary])
    ax.axvline(0, color="grey", linestyle="--")
    ax.set_xlabel("Paired Δ ARE (pp), 95% cluster bootstrap CI")
    figures.extend(save_figure(folder, fig, "paired_effects"))
    fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
    origins = summary["retrieval_by_origin"]
    labels = sorted(origins)
    ax.barh([label.replace("_", " ") for label in labels], [origins[label] for label in labels], color=colors[1])
    ax.set_xlabel("Logical retrieval observations (evaluated = unique calls)")
    ax.set_title(f"Evaluation cost: {summary['current_evaluation_worker_seconds']:.2f} worker-s")
    figures.extend(save_figure(folder, fig, "reuse_cost"))
    return figures
