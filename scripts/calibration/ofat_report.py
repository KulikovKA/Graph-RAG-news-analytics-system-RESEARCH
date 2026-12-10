"""Сводки независимой калибровки и парный bootstrap по источникам."""

from collections import defaultdict
import csv
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np

from comp_ret_003_stats import _mcnemar
from .ofat_plan import EXPERIMENTS, digest

SEED = 20261203
SAMPLES = 2000
COLORS = {"bm25": "#3565a4", "dense": "#dd8452", "hybrid": "#3e8b6a", "graph": "#c44e52",
          "hybrid_graph": "#8172b3", "full_hybrid_graph": "#93705b"}
CATEGORIES = ("single_hop_specific", "multi_hop_specific", "multi_hop_abstract")
COHORTS = ("all", "multi_hop", *CATEGORIES)
CHARTS = (
    ("all_required_evidence", "AllRequiredEvidence"), ("evidence_recall", "Evidence Recall"),
    ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"), ("mrr", "MRR"),
    ("map", "MAP"), ("ndcg", "nDCG"), ("hit_rate", "Hit Rate"),
    ("tokens", "Tokens"),
    ("latency_seconds", "Задержка поиска, с"),
    ("candidate_recall", "Полнота кандидатов"), ("seeds", "Seeds"),
    ("returned_paths", "Пути"), ("nodes_read", "Прочитанные вершины"),
    ("edges_read", "Прочитанные рёбра"), ("stage_loss", "Потери документов"),
)


def atomic_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def save_json(path, value):
    atomic_bytes(path, (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8"))


def write_csv(path, rows, columns=None):
    import io

    rows = list(rows)
    fields = columns or sorted({key for row in rows for key in row})
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: json.dumps(value, ensure_ascii=False, sort_keys=True) if isinstance(value, (dict, list))
                         else value for key, value in row.items()})
    atomic_bytes(path, ("\ufeff" + stream.getvalue()).encode("utf-8"))


def number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def cohorts(meta):
    category = meta["category"]
    return ("all", "multi_hop", category) if category.startswith("multi_hop_") else ("all", category)


def build_draws(question_meta, samples=SAMPLES, seed=SEED):
    result = {}
    for index, group in enumerate(COHORTS):
        ids = sorted(qid for qid, meta in question_meta.items() if group in cohorts(meta))
        components = sorted({str(question_meta[qid]["component"]) for qid in ids})
        positions = {component: i for i, component in enumerate(components)}
        indices = np.asarray([positions[str(question_meta[qid]["component"])] for qid in ids], dtype=int)
        rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
        draws = (rng.multinomial(len(components), np.full(len(components), 1 / len(components)), size=samples)
                 if components else np.zeros((samples, 0), dtype=int))
        result[group] = (ids, indices, draws, len(components))
    return result


def interval(draws, indices, values, mask):
    if not mask.any():
        return None, None
    size = draws.shape[1]
    sums = np.bincount(indices[mask], weights=values[mask], minlength=size)
    counts = np.bincount(indices[mask], minlength=size)
    numerator, denominator = draws @ sums, draws @ counts
    valid = denominator > 0
    if not valid.any():
        return None, None
    lower, upper = np.percentile(numerator[valid] / denominator[valid], (2.5, 97.5))
    return float(lower), float(upper)


def collect(configuration, rows, question_meta):
    profiles = configuration["profiles"]
    known = {profile["key"] for profile in profiles} | set(configuration["baselines"].values())
    observed = {}
    for row in rows:
        pair = row["key"], row["question_id"]
        if pair in observed or pair[0] not in known or pair[1] not in question_meta:
            raise ValueError(f"Неизвестный или повторный профиль/вопрос {pair}")
        observed[pair] = row
    expected = {(key, qid) for key in known for qid in question_meta}
    if set(observed) != expected:
        raise ValueError(f"Неполные checkpoint: {len(expected - set(observed))}")
    if any(meta.get("category") not in CATEGORIES or meta.get("component") is None or meta.get("component") == "" for meta in question_meta.values()):
        raise ValueError("Неверная категория или компонент источников")
    return observed


def values(row):
    combined = {}
    for source in (row.get("metrics", {}), row.get("diagnostics", {}), row.get("timing", {})):
        combined.update((key, value) for key, value in source.items() if number(value) is not None)
    losses = []
    for item in row.get("stages", []):
        loss = item.get("lost")
        if isinstance(loss, (list, tuple)):
            loss = len(loss)
        loss = number(loss)
        if loss is not None:
            combined["stage_loss_" + item["stage"]] = loss
            losses.append(loss)
    if losses and "stage_loss" not in combined:
        combined["stage_loss"] = sum(losses)
    return combined


def aggregate(configuration, observed, question_meta, samples=SAMPLES):
    draws = build_draws(question_meta, samples=samples)
    measurable = {pair: values(row) for pair, row in observed.items()}
    rows = []
    for profile in configuration["profiles"]:
        key, method = profile["key"], profile["method"]
        baseline = configuration["baselines"][method]
        for group, (ids, indices, weights, component_count) in draws.items():
            measured = [measurable[key, qid] for qid in ids]
            reference = [measurable[baseline, qid] for qid in ids]
            metrics = set().union(*measured)
            for metric in sorted(metrics):
                observed_values = np.asarray([row.get(metric, np.nan) for row in measured], dtype=float)
                baseline_values = np.asarray([row.get(metric, np.nan) for row in reference], dtype=float)
                mask = np.isfinite(observed_values)
                paired = mask & np.isfinite(baseline_values)
                low, high = interval(weights, indices, observed_values, mask)
                delta_low, delta_high = interval(weights, indices, observed_values - baseline_values, paired)
                valid = observed_values[mask]
                rows.append(dict(name=profile["name"], key=key, method=method, value=profile["value"],
                                 control=profile["control"], group=group, metric=metric, n=int(mask.sum()),
                                 paired_n=int(paired.sum()), components=component_count,
                                 mean=float(valid.mean()) if valid.size else None,
                                 p50=float(np.percentile(valid, 50)) if valid.size else None,
                                 p95=float(np.percentile(valid, 95)) if valid.size else None,
                                 ci_low=low, ci_high=high,
                                 delta=float((observed_values[paired] - baseline_values[paired]).mean()) if paired.any() else None,
                                 delta_low=delta_low, delta_high=delta_high))
    return rows


def final_statistics(configuration, observed, question_meta):
    output = []
    for group in COHORTS:
        ids = [qid for qid, meta in sorted(question_meta.items()) if group in cohorts(meta)]
        comparisons = []
        unique = {}
        for profile in configuration["profiles"]:
            baseline = configuration["baselines"][profile["method"]]
            if profile["key"] == baseline:
                continue
            identity = (profile["method"], profile["key"], baseline)
            if identity in unique:
                comparisons.append(dict(unique[identity], name=profile["name"]))
                continue
            pairs = [(number(observed[baseline, qid]["metrics"].get("all_required_evidence")),
                      number(observed[profile["key"], qid]["metrics"].get("all_required_evidence"))) for qid in ids]
            pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
            left = np.asarray([a for a, _ in pairs])
            right = np.asarray([b for _, b in pairs])
            result = _mcnemar(left, right)
            record = dict(group=group, name=profile["name"], method=profile["method"],
                          key=profile["key"], baseline=baseline, n=len(pairs), **result)
            unique[identity] = record
            comparisons.append(record)
        available = sorted((row for row in unique.values() if row["p_raw"] is not None), key=lambda row: row["p_raw"])
        maximum = 0.0
        for index, row in enumerate(available):
            maximum = max(maximum, row["p_raw"] * (len(available) - index))
            row["p_holm"] = min(1.0, maximum)
        for row in comparisons:
            source = unique[(row["method"], row["key"], row["baseline"])]
            row["p_holm"] = source.get("p_holm")
            row["holm_family_size"] = len(available)
        output.extend(comparisons)
    return output


def maxima(aggregates):
    groups = defaultdict(list)
    for row in aggregates:
        if row["metric"] == "all_required_evidence" and row["group"] == "multi_hop" and row["mean"] is not None:
            groups[row["method"]].append(row)
    return [{"method": method, "mean": max(row["mean"] for row in rows),
             "profiles": [{"name": row["name"], "value": row["value"], "key": row["key"]}
                          for row in rows if row["mean"] == max(item["mean"] for item in rows)]}
            for method, rows in sorted(groups.items())]


def plot_metric(folder, data, metric, label, axis, *, delta=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    chosen = [row for row in data if row["metric"] == metric and row["group"] == "multi_hop"
              and row["delta" if delta else "mean"] is not None]
    if not chosen:
        return []
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    ax.set_prop_cycle(None)
    for method in COLORS:
        points = [row for row in chosen if row["method"] == method]
        if not points:
            continue
        points.sort(key=lambda row: (row["value"] is None, row["value"] if row["value"] is not None else 0,
                                     row["name"]))
        x = [row["value"] if row["value"] is not None else row["name"] for row in points]
        y_field = "delta" if delta else "mean"
        low_field, high_field = ("delta_low", "delta_high") if delta else ("ci_low", "ci_high")
        ax.plot(x, [row[y_field] for row in points], marker="o", color=COLORS[method], label=method)
        for position, row in zip(x, points, strict=True):
            if row.get(low_field) is not None and row.get(high_field) is not None:
                ax.vlines(position, row[low_field], row[high_field], color=COLORS[method], alpha=.55)
        if metric == "latency_seconds" and not delta:
            ax.plot(x, [row["p50"] for row in points], linestyle=":", color=COLORS[method], alpha=.7)
            ax.plot(x, [row["p95"] for row in points], linestyle="--", color=COLORS[method], alpha=.7)
    if delta:
        ax.axhline(0, color="0.35", linewidth=1)
    ax.set(xlabel=axis or "Профиль", ylabel=label)
    ax.grid(alpha=.25)
    handles, labels = ax.get_legend_handles_labels()
    if metric == "latency_seconds" and not delta:
        from matplotlib.lines import Line2D
        handles.extend(Line2D([], [], color="0.25", linestyle=style) for style in ("-", ":", "--"))
        labels.extend(("Среднее", "p50", "p95"))
    ax.legend(handles, labels, fontsize=7)
    return save_figure(folder, fig, f"{metric}{'_delta' if delta else ''}")



def pareto(aggregates):
    grouped = defaultdict(dict)
    for row in aggregates:
        if row["group"] == "multi_hop" and row["metric"] in {"all_required_evidence", "latency_seconds"}:
            grouped[(row["key"], row["name"], row["method"], row["value"])][row["metric"]] = row["mean"]
    records = []
    for (key, name, method, value), metrics in grouped.items():
        quality, latency = metrics.get("all_required_evidence"), metrics.get("latency_seconds")
        if quality is not None and latency is not None:
            records.append(dict(name=name, key=key, method=method, value=value,
                                quality=quality, latency=latency))
    for row in records:
        row["pareto"] = not any(other["quality"] >= row["quality"] and other["latency"] <= row["latency"]
                                and (other["quality"] > row["quality"] or other["latency"] < row["latency"])
                                for other in records)
    return records


def limit_frequencies(configuration, observed, question_meta):
    output = []
    for profile in configuration["profiles"]:
        for group in COHORTS:
            ids = [qid for qid, meta in question_meta.items() if group in cohorts(meta)]
            if not ids:
                continue
            diagnostics = [observed[profile["key"], qid].get("diagnostics", {}) for qid in ids]
            for source in ("limits_hit", "budgets_reached"):
                names = sorted({item for diag in diagnostics if isinstance(diag.get(source), list)
                                for item in diag[source]})
                available = [diag[source] for diag in diagnostics if isinstance(diag.get(source), list)]
                for name in ["__any__", *names]:
                    hits = sum(bool(items) if name == "__any__" else name in items for items in available)
                    output.append(dict(name=profile["name"], key=profile["key"], method=profile["method"],
                                       group=group, source=source, limit=name, hit=hits,
                                       observed=len(available), unavailable=len(ids) - len(available),
                                       frequency=hits / len(available) if available else None))
            names = sorted({key for diag in diagnostics for key, value in diag.items() if isinstance(value, bool)})
            for name in names:
                available = [diag[name] for diag in diagnostics if isinstance(diag.get(name), bool)]
                hits = sum(available)
                output.append(dict(name=profile["name"], key=profile["key"], method=profile["method"],
                                   group=group, source="boolean", limit=name, hit=hits, observed=len(available),
                                   unavailable=len(ids) - len(available), frequency=hits / len(available)))
    return output


def save_figure(folder, figure, name):
    from io import BytesIO
    import matplotlib
    import matplotlib.pyplot as plt
    paths = []
    with matplotlib.rc_context({"svg.fonttype": "none", "pdf.fonttype": 42}):
        for suffix in ("png", "svg", "pdf"):
            stream = BytesIO()
            figure.savefig(stream, format=suffix, dpi=300)
            path = f"plots/{name}.{suffix}"
            atomic_bytes(Path(folder) / path, stream.getvalue())
            paths.append(path)
    plt.close(figure)
    return paths


def plot_categories(folder, aggregates):
    import matplotlib.pyplot as plt
    rows = [row for row in aggregates if row["metric"] == "all_required_evidence"
            and row["group"] in CATEGORIES and row["mean"] is not None]
    if not rows:
        return []
    fig, panels = plt.subplots(1, len(CATEGORIES), figsize=(11, 4), sharey=True, layout="constrained")
    for ax, category in zip(panels, CATEGORIES, strict=True):
        ax.set_title(category.replace("_", " "))
        for method, color in COLORS.items():
            points = sorted((row for row in rows if row["group"] == category and row["method"] == method),
                            key=lambda row: (row["value"] is None, row["value"] or 0, row["name"]))
            if not points:
                continue
            x = [row["name"] if row["value"] is None else row["value"] for row in points]
            ax.plot(x, [row["mean"] for row in points], marker="o", color=color, label=method)
            for position, row in zip(x, points, strict=True):
                if row["ci_low"] is not None and row["ci_high"] is not None:
                    ax.vlines(position, row["ci_low"], row["ci_high"], color=color, alpha=.55)
        ax.tick_params(axis="x", labelrotation=35)
        ax.grid(alpha=.25)
    panels[0].set_ylabel("AllRequiredEvidence")
    handles, labels = next((ax.get_legend_handles_labels() for ax in panels if ax.lines), ([], []))
    fig.legend(handles, labels, loc="outside lower center", ncols=3, fontsize=8)
    return save_figure(folder, fig, "quality_categories")


def plot_stages(folder, aggregates):
    import matplotlib.pyplot as plt
    from .ofat_evaluate import STAGE_NAMES
    rows = [row for row in aggregates if row["metric"].startswith("stage_loss_")
            and row["group"] == "multi_hop" and row["mean"] is not None]
    if not rows:
        return []
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    available = {row["metric"].removeprefix("stage_loss_") for row in rows}
    stages = [stage for stage in STAGE_NAMES if stage in available]
    for profile in sorted({row["name"] for row in rows}):
        points = {row["metric"].removeprefix("stage_loss_"): row for row in rows if row["name"] == profile}
        x = [i for i, stage in enumerate(stages) if stage in points]
        if x:
            method = points[stages[x[0]]]["method"]
            ax.plot(x, [points[stages[i]]["mean"] for i in x], marker="o", label=profile, color=COLORS[method])
    ax.set_xticks(range(len(stages)), stages, rotation=35, ha="right")
    ax.set_ylabel("Потери документов на вопрос")
    ax.grid(alpha=.25)
    ax.legend(fontsize=7)
    return save_figure(folder, fig, "stage_losses")


def plot_pareto(folder, records):
    import matplotlib.pyplot as plt
    if not records:
        return []
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    for method in COLORS:
        points = [row for row in records if row["method"] == method]
        if points:
            ax.scatter([row["latency"] for row in points], [row["quality"] for row in points],
                       color=COLORS[method], label=method)
    frontier = sorted((row for row in records if row["pareto"]), key=lambda row: row["latency"])
    ax.plot([row["latency"] for row in frontier], [row["quality"] for row in frontier],
            color="black", linestyle="--", linewidth=1)
    ax.set(xlabel="Задержка поиска, с", ylabel="AllRequiredEvidence на multi-hop")
    ax.grid(alpha=.25)
    ax.legend(fontsize=7)
    return save_figure(folder, fig, "quality_latency_pareto")


def final_table(configuration, aggregates, tests):
    results = defaultdict(dict)
    for row in aggregates:
        if row["group"] == "multi_hop":
            results[row["name"]][row["metric"]] = row
    comparisons = {row["name"]: row for row in tests if row["group"] == "multi_hop"}
    for profile in configuration["profiles"]:
        evidence = results[profile["name"]]["all_required_evidence"]
        row = dict(name=profile["name"], architecture=profile["method"], parameters=profile["profile"],
                   control=profile["control"], n=evidence["n"], delta_evidence=evidence["delta"],
                   delta_ci_low=evidence["delta_low"], delta_ci_high=evidence["delta_high"],
                   mcnemar_p=comparisons.get(profile["name"], {}).get("p_raw"),
                   mcnemar_p_holm=comparisons.get(profile["name"], {}).get("p_holm"))
        row.update({name: results[profile["name"]].get(name, {}).get("mean") for name in (
            "all_required_evidence", "evidence_recall", "all_required_documents", "document_recall", "precision",
            "f1", "mrr", "map", "ndcg", "hit_rate", "tokens", "latency_seconds")})
        yield row


def export_report(folder, configuration, rows, question_meta, timings):
    folder = Path(folder)
    observed = collect(configuration, rows, question_meta)
    aggregates = aggregate(configuration, observed, question_meta)
    tests = final_statistics(configuration, observed, question_meta) if configuration["experiment"] == "final_validation" else []
    frontier = pareto(aggregates)
    limits = limit_frequencies(configuration, observed, question_meta)
    summary = {"experiment": configuration["experiment"], "axis": configuration["axis"],
               "bootstrap": {"seed": SEED, "samples": SAMPLES, "unit": "source_component",
                             "interval": "percentile_95", "shared_draws": True},
               "independent_holdout": False, "aggregates": aggregates, "maxima": maxima(aggregates),
               "comparisons": tests, "pareto": frontier, "limit_frequencies": limits}
    flat, diagnostics = [], []
    for (key, qid), row in sorted(observed.items()):
        flat.append(dict(key=key, question_id=qid, **question_meta[qid], **row.get("metrics", {}),
                         **({"context_key": row["context_key"]} if row.get("context_key") is not None else {}),
                         **{name: value for name, value in row.get("timing", {}).items()
                            if name not in row.get("metrics", {})}, measurement=row.get("measurement", {})))
        for stage in row.get("stages", []):
            diagnostics.append({"key": key, "question_id": qid, **row.get("diagnostics", {}), **stage})
    write_csv(folder / "per_question_metrics.csv", flat)
    write_csv(folder / "diagnostics.csv", diagnostics,
              None if diagnostics else ["key", "question_id", "stage", "recall", "lost", "gained"])
    write_csv(folder / "summary.csv", aggregates)
    write_csv(folder / "pareto.csv", frontier, ["name", "key", "method", "value", "quality", "latency", "pareto"])
    write_csv(folder / "limit_frequencies.csv", limits, ["name", "key", "method", "group", "source", "limit", "hit", "observed", "unavailable", "frequency"])
    save_json(folder / "summary.json", summary)
    save_json(folder / "timings.json", timings)
    if configuration["experiment"] == "final_validation":
        write_csv(folder / "comparison_multi_hop.csv", final_table(configuration, aggregates, tests))
        write_csv(folder / "paired_statistics.csv", tests)
    plots = []
    for metric, label in CHARTS:
        plots.extend(plot_metric(folder, aggregates, metric, label, configuration["axis"]))
    for metric, label in (("all_required_evidence", "Delta AllRequiredEvidence"),
                          ("evidence_recall", "Delta Evidence Recall"), ("recall", "Delta Recall")):
        plots.extend(plot_metric(folder, aggregates, metric, label, configuration["axis"], delta=True))
    plots.extend(plot_categories(folder, aggregates))
    plots.extend(plot_stages(folder, aggregates))
    plots.extend(plot_pareto(folder, frontier))
    lines = [f"# {configuration['experiment']}", "", "Исследовательская оценка на вопросах калибровки.",
             "Все 300 вопросов использованы в предыдущих экспериментах.",
             "Интервалы — 95% парный bootstrap по компонентам общих источников, 2000 повторов.",
             "Задержка поиска — сумма отнесённых фаз, включая сохранённые измерения общих вычислений.",
             "Наблюдения без попаданий в кеш, с переиспользованными этапами и чтением кеша помечены в per-question CSV.",
             "Совместные профили оцениваются отдельно по выбранным пользователем значениям.", "",
             "## Наблюдаемые максимумы AllRequiredEvidence на multi-hop", ""]
    for row in summary["maxima"]:
        lines.append(f"- {row['method']} — {row['mean']:.6f}, профили: " +
                     ", ".join(str(profile["name"]) for profile in row["profiles"]))
    lines += ["", "## Файлы", "", "- [Агрегаты](summary.csv)", "- [Метрики по вопросам](per_question_metrics.csv)",
              "- [Диагностика](diagnostics.csv)", "- [Полная сводка и парные сравнения](summary.json)",
              "- [Времена](timings.json)"]
    lines.extend(["- [Pareto](pareto.csv)", "- [Limit frequencies](limit_frequencies.csv)"])
    if configuration["experiment"] == "final_validation":
        lines.extend(["- [Сравнение на multi-hop](comparison_multi_hop.csv)",
                      "- [Парные статистические тесты](paired_statistics.csv)"])
    lines += [f"- [{name}]({name})" for name in plots if name.endswith(".png")]
    atomic_bytes(folder / "README.md", ("\n".join(lines) + "\n").encode("utf-8"))
    return summary


def sealed(path):
    row = json.loads(path.read_text(encoding="utf-8-sig"))
    if set(row) != {"payload", "sha256"} or row["sha256"] != digest(row["payload"]):
        raise ValueError(f"Контрольная сумма файла не совпала: {path}")
    return row["payload"]


def build_summary(output):
    output = Path(output)
    target = output / "summary"
    reports, aggregates = [], []
    for experiment, spec in EXPERIMENTS.items():
        folder = output / spec.directory
        marker = folder / "complete.json"
        if not marker.is_file():
            continue
        summary = folder / "summary.json"
        manifest = sealed(folder / "manifest.json")
        configuration = sealed(folder / "configuration.json")
        if configuration != manifest["configuration"] or configuration["experiment"] != experiment:
            raise ValueError(f"Несовместимый манифест эксперимента: {folder}")
        keys = {row["key"] for row in configuration["profiles"]} | set(configuration["baselines"].values())
        raw = summary.read_bytes()
        expected = dict(signature=digest(manifest), question_configurations=len(keys) * len(manifest["question_meta"]),
                        summary_sha256=sha256(raw).hexdigest())
        if sealed(marker) != expected:
            raise ValueError(f"Несовместимый маркер завершения: {folder}")
        data = json.loads(raw)
        if data["experiment"] != experiment or data["axis"] != spec.axis:
            raise ValueError(f"Сводка относится к другому эксперименту: {folder}")
        reports.append({"experiment": data["experiment"], "axis": data["axis"],
                        "path": folder.name, "maxima": data["maxima"]})
        for row in data["aggregates"]:
            aggregates.append(dict(row, experiment=data["experiment"],
                                   name=f"{data['experiment']} / {row['name']}"))
    frontier = pareto(aggregates)
    result = {"experiments": reports, "independent_holdout": False,
              "aggregates": aggregates, "pareto": frontier}
    save_json(target / "summary.json", result)
    write_csv(target / "summary.csv", aggregates,
              None if aggregates else ["experiment", "name", "method", "value", "group", "metric", "mean"])
    write_csv(target / "pareto.csv", frontier, ["name", "key", "method", "value", "quality", "latency", "pareto"])
    points = [dict(metric="all_required_evidence", group="multi_hop", mean=item["mean"],
                   p50=item["mean"], p95=item["mean"], method=item["method"],
                   value=report["experiment"], name=report["experiment"])
              for report in reports for item in report["maxima"]]
    plots = plot_metric(target, points, "all_required_evidence", "AllRequiredEvidence",
                        "Experiment") if points else []
    plots.extend(plot_pareto(target, frontier))
    text = ["# COMP-RET-004 · независимые эксперименты", "",
            "Все результаты получены на вопросах калибровки. Каждая ось сверяется со своим контролем.", "",
            "- [Агрегаты](summary.csv)", "- [Pareto](pareto.csv)", "- [Полные данные](summary.json)", ""]
    indexed = {(row["name"], row["metric"]): row for row in aggregates if row["group"] == "multi_hop"}
    for report in reports:
        text.append(f"- [{report['experiment']} · {report['axis']}](../{report['path']}/README.md)")
        for item in report["maxima"]:
            for profile in item["profiles"]:
                label = f"{report['experiment']} / {profile['name']}"
                quality = indexed[label, "all_required_evidence"]
                latency = indexed.get((label, "latency_seconds"), {}).get("delta")
                note = f". Изменение средней задержки {latency:+.3f} с" if latency is not None else ""
                delta = quality["delta"]
                interval_text = (f" Δ {delta:+.4f}, 95% ДИ [{quality['delta_low']:+.4f}; {quality['delta_high']:+.4f}]"
                                 if delta is not None and quality["delta_low"] is not None else "")
                text.append(f"  - {item['method']} при {profile['value']} — {item['mean']:.4f}{interval_text}{note}")
    for name in plots:
        if name.endswith(".png"):
            text.append(f"- [{name}]({name})")
    nondominated = sum(row["pareto"] for row in frontier)
    text.extend(["", f"Профили на Pareto-фронте — {nondominated} из {len(frontier)}.",
                 "Наблюдаемые максимумы относятся к отдельным осям. Совместные значения проверяются отдельным запуском."])
    atomic_bytes(target / "README.md", ("\n".join(text) + "\n").encode("utf-8"))
    return result
