"""Парные взаимодействия параметров и отчёты COMP-RET-005."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from calibration import ofat_report as base
from calibration.ofat_plan import digest
from calibration.interactions.plan import EXPERIMENTS, SOURCE, plan_counts, select_jobs

METRICS = (
    "all_required_evidence", "evidence_recall", "precision", "recall", "f1", "mrr", "map", "ndcg",
    "hit_rate", "all_required", "id_based_context_precision", "id_based_context_recall",
    "non_llm_context_precision_with_reference", "non_llm_context_recall", "candidate_recall", "tokens", "documents", "latency_seconds",
    "retrieval_with_packing_seconds", "retrieval_wall_seconds", "packing_seconds", "metrics_seconds",
    "ranking_cache_read_seconds", "profile_cache_read_seconds", "seeds", "linked_entities", "returned_paths",
    "nodes_read", "edges_read", "candidates_examined", "candidate_documents", "stage_loss", "text_evidence_rank_lost",
    "text_evidence_packed_lost", "text_evidence_packed_gained", "text_evidence_in_rank",
    "text_evidence_in_context",
)


def interaction_statistics(configuration, observed, question_meta, samples=base.SAMPLES):
    first, second = configuration["axes"]
    profiles = {}
    for profile in configuration["profiles"]:
        coord = profile["coordinates"]
        identity = (profile["method"], coord[first["field"]], coord[second["field"]])
        if identity in profiles and profiles[identity] != profile["key"]:
            raise ValueError(f"Conflicting interaction coordinates: {identity}")
        profiles[identity] = profile["key"]
    measured = {pair: base.values(row) for pair, row in observed.items()}
    metrics = set(METRICS)
    metrics.update(name for row in measured.values() for name in row)
    draws = base.build_draws(question_meta, samples=samples)
    output = []
    for method in sorted({p["method"] for p in configuration["profiles"]}):
        for a in first["values"]:
            for b in second["values"]:
                positions = ((a, b), (a, second["control"]), (first["control"], b),
                             (first["control"], second["control"]))
                keys = [profiles.get((method, x, y)) for x, y in positions]
                for group, (ids, indices, weights, component_count) in draws.items():
                    for metric in sorted(metrics):
                        result = dict(method=method, a=a, b=b, group=group, metric=metric,
                                      n=0, components=component_count, mean=None, ci_low=None, ci_high=None,
                                      classification="missing_cell" if None in keys else "unavailable",
                                      anchor=(a == first["control"] or b == second["control"]))
                        if None not in keys:
                            values = np.asarray([[base.number(measured[key, qid].get(metric))
                                                  if base.number(measured[key, qid].get(metric)) is not None
                                                  else np.nan for key in keys] for qid in ids], dtype=float).reshape(-1, 4)
                            mask = np.isfinite(values).all(axis=1)
                            if mask.any():
                                contrast = values[:, 0] - values[:, 1] - values[:, 2] + values[:, 3]
                                if result["anchor"]:
                                    contrast = np.zeros(len(values), dtype=float)
                                low, high = base.interval(weights, indices, contrast, mask)
                                result.update(n=int(mask.sum()), mean=float(contrast[mask].mean()),
                                              ci_low=low, ci_high=high)
                                if result["anchor"]:
                                    result["classification"] = "anchor_zero"
                                elif low is None or high is None:
                                    result["classification"] = "unavailable_interval"
                                elif low <= 0 <= high:
                                    result["classification"] = "includes_zero"
                                else:
                                    result["classification"] = "positive" if low > 0 else "negative"
                        output.append(result)
    return output


def plot_grid(folder, configuration, method, data, metric, *, field="mean", interaction=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    first, second = configuration["axes"]
    xvalues, yvalues = first["values"], second["values"]
    matrix = np.full((len(yvalues), len(xvalues)), np.nan)
    for row in data:
        if row.get("method") != method or row.get("group") != "multi_hop" or row.get("metric") != metric:
            continue
        coords = (row["a"], row["b"]) if interaction else (row["coordinates"][first["field"]],
                                                            row["coordinates"][second["field"]])
        value = row.get(field)
        if value is not None:
            matrix[yvalues.index(coords[1]), xvalues.index(coords[0])] = value
    fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    finite = matrix[np.isfinite(matrix)]
    color_limits = {}
    if interaction and finite.size:
        bound = max(float(np.max(np.abs(finite))), 1e-12)
        color_limits = {"vmin": -bound, "vmax": bound}
    image = ax.imshow(np.ma.masked_invalid(matrix), aspect="auto", cmap="coolwarm" if interaction else "viridis",
                      **color_limits)
    fig.colorbar(image, ax=ax)
    ax.set_xticks(range(len(xvalues)), list(map(str, xvalues)))
    ax.set_yticks(range(len(yvalues)), list(map(str, yvalues)))
    ax.set(xlabel=first["field"], ylabel=second["field"], title=f"{method} · {metric} · {field}")
    for y in range(len(yvalues)):
        for x in range(len(xvalues)):
            if np.isfinite(matrix[y, x]):
                ax.text(x, y, f"{matrix[y, x]:.3g}", ha="center", va="center", color="white", fontsize=7)
    name = f"heatmap_{method}_{metric}_{field}"
    if interaction:
        name += "_interaction"
    return base.save_figure(folder, fig, name)


def plot_curves(folder, configuration, method, aggregates, metric, *, delta=False):
    import matplotlib.pyplot as plt
    first, second = configuration["axes"]
    field = "delta" if delta else "mean"
    low, high = ("delta_low", "delta_high") if delta else ("ci_low", "ci_high")
    rows = [row for row in aggregates if row["method"] == method and row["metric"] == metric
            and row["group"] == "multi_hop" and row.get(field) is not None]
    if not rows:
        return []
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    for level in second["values"]:
        points = sorted((row for row in rows if row["coordinates"][second["field"]] == level),
                        key=lambda row: first["values"].index(row["coordinates"][first["field"]]))
        if not points:
            continue
        x = [row["coordinates"][first["field"]] for row in points]
        line, = ax.plot(x, [row[field] for row in points], marker="o", label=f"{second['field']}={level}")
        for position, row in zip(x, points, strict=True):
            if row.get(low) is not None and row.get(high) is not None:
                ax.vlines(position, row[low], row[high], color=line.get_color(), alpha=.55)
    ax.set(xlabel=first["field"], ylabel=("Delta " if delta else "") + metric, title=method)
    ax.grid(alpha=.25)
    ax.legend(fontsize=7)
    return base.save_figure(folder, fig, f"curve_{method}_{metric}" + ("_delta" if delta else ""))


def pareto(aggregates, cost):
    combined = defaultdict(dict)
    for row in aggregates:
        if row["group"] == "multi_hop" and row["metric"] in ("all_required_evidence", cost):
            key = row["method"], row["key"], row["name"]
            combined[key][row["metric"]] = row["mean"]
    result = []
    for (method, key, name), metrics in combined.items():
        quality, amount = metrics.get("all_required_evidence"), metrics.get(cost)
        if quality is not None and amount is not None:
            result.append(dict(method=method, key=key, name=name, quality=quality, cost=amount, cost_metric=cost))
    for row in result:
        row["pareto"] = not any(other["quality"] >= row["quality"] and other["cost"] <= row["cost"]
                                and (other["quality"] > row["quality"] or other["cost"] < row["cost"])
                                for other in result)
    return result


def plot_pareto(folder, records, cost):
    import matplotlib.pyplot as plt
    if not records:
        return []
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    for method, color in base.COLORS.items():
        points = [row for row in records if row["method"] == method]
        if points:
            ax.scatter([row["cost"] for row in points], [row["quality"] for row in points], label=method, color=color)
    frontier = sorted((row for row in records if row["pareto"]), key=lambda row: row["cost"])
    ax.plot([row["cost"] for row in frontier], [row["quality"] for row in frontier], color="black", linestyle="--")
    ax.set(xlabel=cost, ylabel="AllRequiredEvidence · multi-hop")
    ax.grid(alpha=.25)
    ax.legend(fontsize=7)
    return base.save_figure(folder, fig, "pareto_" + cost)



def plot_limits(folder, limits):
    import matplotlib.pyplot as plt
    rows = [row for row in limits if row["group"] == "multi_hop" and row["source"] != "boolean"
            and row["limit"] != "__any__" and row["frequency"] is not None]
    if not rows:
        return []
    labels = sorted({row["limit"] for row in rows})
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    for profile in sorted({row["name"] for row in rows}):
        selected = [row for row in rows if row["name"] == profile]
        points = {row["limit"]: row for row in selected}
        x = [i for i, label in enumerate(labels) if label in points]
        if x:
            ax.plot(x, [points[labels[i]]["frequency"] for i in x], marker="o", label=profile,
                    color=base.COLORS[selected[0]["method"]])
    ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
    ax.set_ylabel("Limit hit frequency")
    ax.legend(fontsize=6)
    ax.grid(alpha=.25)
    return base.save_figure(folder, fig, "limit_frequencies")


def plot_latency(folder, configuration, method, aggregates):
    import matplotlib.pyplot as plt
    first, second = configuration["axes"]
    rows = [row for row in aggregates if row["method"] == method and row["metric"] == "latency_seconds"
            and row["group"] == "multi_hop" and row["p50"] is not None]
    if not rows:
        return []
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    for level in second["values"]:
        points = sorted((row for row in rows if row["coordinates"][second["field"]] == level),
                        key=lambda row: first["values"].index(row["coordinates"][first["field"]]))
        if not points:
            continue
        x = [row["coordinates"][first["field"]] for row in points]
        line, = ax.plot(x, [row["p50"] for row in points], marker="o", label=f"{level} p50")
        ax.plot(x, [row["p95"] for row in points], linestyle="--", color=line.get_color(), label=f"{level} p95")
    ax.set(xlabel=first["field"], ylabel="Retrieval latency, s", title=method)
    ax.grid(alpha=.25)
    ax.legend(fontsize=7)
    return base.save_figure(folder, fig, f"latency_p50_p95_{method}")


def observed_maxima(aggregates):
    groups = defaultdict(list)
    for row in aggregates:
        if row["group"] == "multi_hop" and row["metric"] == "all_required_evidence" and row["mean"] is not None:
            groups[(row["experiment"], row["method"])].append(row)
    output = []
    for (experiment, method), rows in sorted(groups.items()):
        maximum = max(row["mean"] for row in rows)
        for row in rows:
            if row["mean"] == maximum:
                output.append(dict(experiment=experiment, method=method, name=row["name"], key=row["key"],
                                   coordinates=row["coordinates"], mean=maximum,
                                   ci_low=row["ci_low"], ci_high=row["ci_high"]))
    return output


def plot_comparison(folder, maxima):
    import matplotlib.pyplot as plt
    if not maxima:
        return []
    experiments = sorted({row["experiment"] for row in maxima})
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    for method, color in base.COLORS.items():
        points = [row for row in maxima if row["method"] == method]
        if not points:
            continue
        x = [experiments.index(row["experiment"]) for row in points]
        ax.scatter(x, [row["mean"] for row in points], label=method, color=color)
        for position, row in zip(x, points, strict=True):
            if row["ci_low"] is not None and row["ci_high"] is not None:
                ax.vlines(position, row["ci_low"], row["ci_high"], color=color, alpha=.55)
    ax.set_xticks(range(len(experiments)), experiments)
    ax.set_ylabel("Observed maximum AllRequiredEvidence ? multi-hop")
    ax.grid(alpha=.25)
    ax.legend(fontsize=7)
    return base.save_figure(folder, fig, "experiment_comparison")

def export_report(folder, configuration, rows, question_meta, timings):
    folder = Path(folder)
    axes = configuration["axes"]
    if len(axes) != 2 or axes[0]["field"] == axes[1]["field"]:
        raise ValueError("Two distinct axes are required")
    for axis in axes:
        if axis["control"] not in axis["values"] or len(set(axis["values"])) != len(axis["values"]):
            raise ValueError("Invalid axis control or duplicate values")
    observed = base.collect(configuration, rows, question_meta)
    aggregates = base.aggregate(configuration, observed, question_meta)
    profiles = {(p["method"], p["name"], p["key"]): p for p in configuration["profiles"]}
    for row in aggregates:
        row["coordinates"] = profiles[row["method"], row["name"], row["key"]]["coordinates"]
    interaction = interaction_statistics(configuration, observed, question_meta)
    fronts = {cost: pareto(aggregates, cost) for cost in ("latency_seconds", "tokens")}
    limits = base.limit_frequencies(configuration, observed, question_meta)
    summary = {"experiment": configuration["experiment"], "axis": configuration["axis"], "axes": axes,
               "bootstrap": {"seed": base.SEED, "samples": base.SAMPLES, "unit": "source_component",
                             "interval": "percentile_95", "shared_draws": True},
               "independent_holdout": False, "aggregates": aggregates, "interactions": interaction,
               "pareto": fronts, "limit_frequencies": limits, "timings": timings,
               "cache_records": [{"key": key, "question_id": qid,
                                  "profile_cache_hit": row.get("measurement", {}).get("profile_cache_hit")}
                                 for (key, qid), row in sorted(observed.items())]}
    flat, diagnostics = [], []
    for (key, qid), row in sorted(observed.items()):
        flat.append({"key": key, "question_id": qid, **question_meta[qid], **row.get("metrics", {}),
                     **{name: value for name, value in row.get("timing", {}).items()
                        if name not in row.get("metrics", {})},
                     "context_key": row.get("context_key"), "measurement": row.get("measurement", {})})
        for stage in row.get("stages", []):
            diagnostics.append({"key": key, "question_id": qid, **row.get("diagnostics", {}), **stage})
    base.write_csv(folder / "per_question_metrics.csv", flat)
    base.write_csv(folder / "diagnostics.csv", diagnostics,
                   None if diagnostics else ["key", "question_id", "stage", "recall", "lost", "gained"])
    base.write_csv(folder / "summary.csv", aggregates)
    base.write_csv(folder / "interactions.csv", interaction)
    base.save_json(folder / "interactions.json", interaction)
    base.write_csv(folder / "limit_frequencies.csv", limits,
                   ["name", "key", "method", "group", "source", "limit", "hit", "observed", "unavailable", "frequency"])
    for cost, front in fronts.items():
        base.write_csv(folder / f"pareto_{cost}.csv", front,
                       ["method", "key", "name", "quality", "cost", "cost_metric", "pareto"])
    base.save_json(folder / "timings.json", timings)
    base.save_json(folder / "summary.json", summary)
    plots = []
    metrics = set(METRICS)
    metrics.update(row["metric"] for row in aggregates if row["metric"].startswith(("stage_loss_", "evidence_step_")))
    for method in sorted({p["method"] for p in configuration["profiles"]}):
        for metric in sorted(metrics):
            relevant = [row for row in aggregates if row["method"] == method and row["metric"] == metric
                        and row["group"] == "multi_hop"]
            if not relevant:
                continue
            plots.extend(plot_grid(folder, configuration, method, aggregates, metric))
            if metric in ("all_required_evidence", "evidence_recall", "recall", "latency_seconds"):
                plots.extend(plot_grid(folder, configuration, method, aggregates, metric, field="delta"))
                plots.extend(plot_curves(folder, configuration, method, aggregates, metric))
                plots.extend(plot_curves(folder, configuration, method, aggregates, metric, delta=True))
                plots.extend(plot_grid(folder, configuration, method, interaction, metric, interaction=True))
            if metric in ("latency_seconds", "retrieval_with_packing_seconds", "retrieval_wall_seconds"):
                plots.extend(plot_grid(folder, configuration, method, aggregates, metric, field="p95"))
    plots.extend(plot_limits(folder, limits))
    for method in sorted({p["method"] for p in configuration["profiles"]}):
        plots.extend(plot_latency(folder, configuration, method, aggregates))
    plots.extend(base.plot_categories(folder, aggregates))
    for cost, front in fronts.items():
        plots.extend(plot_pareto(folder, front, cost))
    text = [f"# {configuration['experiment']}", "", "Исследовательская оценка на вопросах калибровки.",
            "Интервалы — 2000 парных bootstrap-выборок компонент общих источников, seed 20261203.",
            "Интервалы взаимодействий exploratory, без поправки на множественные сравнения.",
            "Ячейки, отсутствующие в данных, остаются пустыми.", "",
            "- [Агрегаты](summary.csv)", "- [Взаимодействия](interactions.csv)",
            "- [По вопросам](per_question_metrics.csv)", "- [Диагностика](diagnostics.csv)",
            "- [Ограничения](limit_frequencies.csv)", "- [Pareto задержка](pareto_latency_seconds.csv)",
            "- [Pareto токены](pareto_tokens.csv)", "- [Времена](timings.json)", ""]
    text.extend(f"- [{name}]({name})" for name in plots if name.endswith(".png"))
    base.atomic_bytes(folder / "README.md", ("\n".join(text) + "\n").encode("utf-8"))
    return summary


def load_completed(folder, experiment):
    folder = Path(folder)
    marker = base.sealed(folder / "complete.json")
    manifest = base.sealed(folder / "manifest.json")
    configuration = base.sealed(folder / "configuration.json")
    spec = EXPERIMENTS.get(experiment)
    axes = ([dict(field=field, values=list(values), control=control) for field, values, control in spec.axes]
            if spec else None)
    if (spec is None or configuration != manifest["configuration"] or configuration["experiment"] != experiment
            or configuration["directory"] != folder.name or folder.name != spec.directory
            or configuration.get("source_revision") != SOURCE or configuration["axes"] != axes):
        raise ValueError(f"Incompatible experiment configuration: {folder}")
    raw = (folder / "summary.json").read_bytes()
    keys = {row["key"] for row in configuration["profiles"]} | set(configuration["baselines"].values())
    expected = dict(signature=digest(manifest), question_configurations=len(keys) * len(manifest["question_meta"]),
                    summary_sha256=sha256(raw).hexdigest())
    if marker != expected:
        raise ValueError(f"Incompatible completion seal: {folder}")
    data = json.loads(raw)
    if (data["experiment"] != experiment or data["axis"] != configuration["axis"]
            or data["axes"] != configuration["axes"]):
        raise ValueError(f"Summary belongs to a different experiment: {folder}")
    records = data.get("cache_records", [])
    pairs = [(row["key"], row["question_id"]) for row in records]
    expected_pairs = {(key, qid) for key in keys for qid in manifest["question_meta"]}
    if len(pairs) != len(expected_pairs) or set(pairs) != expected_pairs:
        raise ValueError(f"Incomplete per-question cache inventory: {folder}")
    return data



def summarize_cache(states):
    return {"unique_question_profiles": len(states),
            "new_question_profiles": sum(any(value is False for value in values) for values in states.values()),
            "cached_question_profiles": sum(all(value is True for value in values) for values in states.values()),
            "unknown_question_profiles": sum(not any(value is False for value in values)
                                             and not all(value is True for value in values)
                                             for values in states.values())}

def build_summary(output):
    output = Path(output)
    target = output / "summary"
    reports, aggregates, interactions = [], [], []
    cache_states = defaultdict(list)
    for experiment, spec in EXPERIMENTS.items():
        folder = output / spec.directory
        if not (folder / "complete.json").is_file():
            continue
        data = load_completed(folder, experiment)
        reports.append({"experiment": experiment, "axis": data["axis"], "path": folder.name,
                        "timings": data["timings"]})
        for row in data["cache_records"]:
            cache_states[row["key"], row["question_id"]].append(row["profile_cache_hit"])
        aggregates.extend(dict(row, experiment=experiment, name=f"{experiment} / {row['name']}")
                          for row in data["aggregates"])
        interactions.extend(dict(row, experiment=experiment) for row in data["interactions"])
    fronts = {cost: pareto(aggregates, cost) for cost in ("latency_seconds", "tokens")}
    maxima = observed_maxima(aggregates)
    observed_counts = summarize_cache(cache_states)
    planned = plan_counts(select_jobs())
    result = {"experiments": reports, "independent_holdout": False, "aggregates": aggregates,
              "interactions": interactions, "pareto": fronts, "maxima": maxima,
              "planned": planned, "observed_cache": observed_counts}
    base.save_json(target / "summary.json", result)
    base.write_csv(target / "summary.csv", aggregates,
                   None if aggregates else ["experiment", "name", "method", "group", "metric", "mean"])
    base.write_csv(target / "interactions.csv", interactions,
                   None if interactions else ["experiment", "method", "a", "b", "group", "metric", "mean"])
    plots = plot_comparison(target, maxima)
    base.write_csv(target / "maxima.csv", maxima, ["experiment", "method", "name", "key", "coordinates", "mean", "ci_low", "ci_high"])
    base.write_csv(target / "pareto.csv", [row for front in fronts.values() for row in front],
                   ["method", "key", "name", "quality", "cost", "cost_metric", "pareto"])
    for cost, front in fronts.items():
        base.write_csv(target / f"pareto_{cost}.csv", front,
                       ["method", "key", "name", "quality", "cost", "cost_metric", "pareto"])
        plots.extend(plot_pareto(target, front, cost))
    text = ["# COMP-RET-005", "", "Завершённые исследовательские эксперименты.",
            "Все вопросы использовались для калибровки и не являются независимым HOLDOUT.", "",
            "- [Агрегаты](summary.csv)", "- [Взаимодействия](interactions.csv)",
            "- [Pareto задержка](pareto_latency_seconds.csv)", "- [Pareto токены](pareto_tokens.csv)"]
    text.append(f"Planned profiles: {planned['logical_configurations']} logical, {planned['unique_configurations']} unique, "
                f"{planned['ofat_matching_configurations']} overlap with OFAT.")
    text.append(f"Observed unique question profiles: {observed_counts['unique_question_profiles']}, "
                f"new: {observed_counts['new_question_profiles']}, cached: {observed_counts['cached_question_profiles']}, "
                f"unknown: {observed_counts['unknown_question_profiles']}.")
    text.append("- [Maxima](maxima.csv)")
    text.append("- [Combined Pareto](pareto.csv)")
    text.extend(f"- [{row['experiment']}](../{row['path']}/README.md)" for row in reports)
    text.extend(f"- [{name}]({name})" for name in plots if name.endswith(".png"))
    base.atomic_bytes(target / "README.md", ("\n".join(text) + "\n").encode("utf-8"))
    return result
