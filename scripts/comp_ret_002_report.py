"""Локальные отчёты, парные интервалы и экспорт RAGAS-контекстов."""

from collections import defaultdict
from contextlib import contextmanager
import csv
from itertools import combinations
import json
import os
from pathlib import Path
from statistics import mean, median
import tempfile

import numpy as np

from cgraph.comparison.metrics import percentile
from cgraph.comparison.storage import atomic, checked, digest


@contextmanager
def text_output(path):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                     dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            yield stream
            stream.close()
            temporary.replace(path)
        finally:
            stream.close()
            temporary.unlink(missing_ok=True)


def write_csv(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with text_output(path) as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def paired_intervals(left, right, samples, seed):
    if not left or left.keys() != right.keys():
        raise ValueError("Для bootstrap нужны идентичные question IDs")
    keys = sorted(left)
    names = sorted(set().union(*(row.keys() for row in left.values()), *(row.keys() for row in right.values())))
    deltas = np.array([[np.nan if left[key].get(name) is None or right[key].get(name) is None
                        else left[key][name] - right[key][name] for name in names] for key in keys])
    groups = defaultdict(list)
    for column, mask in enumerate(np.isfinite(deltas).T):
        groups[mask.tobytes()].append(column)
    for mask, columns in groups.items():
        matrix = deltas[np.frombuffer(mask, dtype=bool)][:, columns]
        n = len(matrix)
        if not n:
            for col in columns:
                yield dict(metric=names[col], n=0, delta=None, low=None, high=None)
            continue
        rng = np.random.default_rng(seed)
        weights = rng.multinomial(n, np.full(n, 1 / n), size=samples)
        averages = weights.astype(float) @ matrix / n
        low, high = np.percentile(averages, (2.5, 97.5), axis=0)
        for i, value in enumerate(matrix.mean(axis=0)):
            yield dict(metric=names[columns[i]], n=n, delta=float(value), low=float(low[i]), high=float(high[i]))


def collect(output, checkpoints, dataset, check_memory):
    per_view, performance = [], []
    gold_by_id = {row["question_id"]: row for row in dataset}
    with text_output(output / "ragas_contexts.jsonl") as stream:
        for (method, key), path in sorted(checkpoints.items()):
            row = checked(path)
            gold = gold_by_id[key]
            fields = dict(method=method, question_id=key, question_type=gold["question_type"],
                          required_steps=len(gold["evidence_provenance"]))
            performance.append(dict(**fields, latency_seconds=row["latency_seconds"], workers=row["workers"],
                                    **row["diagnostics"]))
            for label, scores in row["views"].items():
                context = row["contexts"].get(label.removeprefix("tokens"))
                extra = dict(tokens=context["tokens"], packing_seconds=context["packing_seconds"]) if context else {}
                per_view.append(dict(**fields, view=label, **scores["metrics"], **extra,
                                     unavailable=json.dumps(scores["unavailable"], ensure_ascii=False)))
            for budget, context in row["contexts"].items():
                e2e = dict(**fields, context_budget=int(budget), context_tokens=context["tokens"],
                           user_input=gold["question"], reference=gold["reference_answer"],
                           reference_context_ids=gold["document_ids"],
                           reference_contexts=[step["quote"] for step in gold["evidence_provenance"]],
                           retrieved_context_ids=context["document_ids"],
                           retrieved_contexts=[window["text"] for window in context["windows"]],
                           retrieved_spans=[{key: window[key] for key in ("document_id", "text_sha256", "start", "end")}
                                            for window in context["windows"]])
                print(json.dumps(e2e, ensure_ascii=False, allow_nan=False), file=stream)
            check_memory()
    return per_view, performance


def strata(row):
    groups = ["all", "type/" + row["question_type"], f"steps/{row['required_steps']}"]
    if row["required_steps"] > 1:
        groups.append("multi_hop")
    return groups


def summarize(per_view, performance, manifest, check_memory):
    settings = ("method", "question_id", "question_type", "required_steps", "view", "unavailable")
    grouped = defaultdict(dict)
    for row in per_view:
        metrics = {key: value for key, value in row.items() if key not in settings}
        for group in strata(row):
            grouped[group, row["method"], row["view"]][row["question_id"]] = metrics
    aggregates = []
    for (group, method, view), rows in sorted(grouped.items()):
        by_metric = defaultdict(list)
        for metrics in rows.values():
            for key, value in metrics.items():
                if value is not None:
                    by_metric[key].append(value)
                else:
                    by_metric.setdefault(key, [])
        aggregates.extend(dict(group=group, method=method, view=view, metric=metric, n=len(values),
                               questions=len(rows), mean=mean(values) if values else None)
                          for metric, values in sorted(by_metric.items()))

    bootstrap = []
    methods = sorted(manifest["selected"])
    rng = dict(samples=manifest["bootstrap_samples"], seed=manifest["seed"])
    for group in sorted({key[0] for key in grouped}):
        views = sorted({view for subgroup, _, view in grouped if subgroup == group})
        for view in views:
            for left, right in combinations(methods, 2):
                stats = paired_intervals(grouped[group, left, view], grouped[group, right, view], **rng)
                bootstrap.extend(dict(group=group, left=left, right=right, left_view=view, right_view=view,
                                      **stat) for stat in stats)
            check_memory()
        for method in methods:
            for view in (label for label in views if label.startswith("tokens") and label != "tokens4096"):
                stats = paired_intervals(grouped[group, method, view], grouped[group, method, "tokens4096"], **rng)
                bootstrap.extend(dict(group=group, left=method, right=method, left_view=view,
                                      right_view="tokens4096", **stat) for stat in stats)

    operational = defaultdict(list)
    for row in performance:
        for group in strata(row):
            operational[group, row["method"], row["workers"]].append(row)
    operations = []
    for (group, method, workers), rows in sorted(operational.items()):
        latencies = [row["latency_seconds"] for row in rows]
        operations.append(dict(group=group, method=method, workers=workers, questions=len(rows),
                               latency_mean_seconds=mean(latencies), latency_median_seconds=median(latencies),
                               latency_p95_seconds=percentile(latencies, 0.95),
                               nodes_read_mean=mean(row["nodes_read"] for row in rows),
                               edges_read_mean=mean(row["edges_read"] for row in rows),
                               nodes_read_total=sum(row["nodes_read"] for row in rows),
                               edges_read_total=sum(row["edges_read"] for row in rows)))
    return aggregates, bootstrap, operations


def plot(output, aggregate):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    methods = sorted({row["method"] for row in aggregate})
    for group, metric, prefix, levels, xlabel in (
        ("all", "ndcg", "k", (1, 3, 5, 10, 20), "K"),
        ("multi_hop", "all_required_evidence", "tokens", (512, 1024, 2048, 4096), "Токен-бюджет"),
        ("all", "evidence_recall", "tokens", (512, 1024, 2048, 4096), "Токен-бюджет"),
    ):
        fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
        lookup = {(row["method"], row["view"]): row["mean"] for row in aggregate
                  if row["group"] == group and row["metric"] == metric}
        for method in methods:
            ax.plot(levels, [lookup[method, f"{prefix}{level}"] for level in levels], "o-", label=method)
        ax.set(xlabel=xlabel, ylabel=metric, xticks=levels, ylim=(-0.03, 1.03))
        ax.grid(alpha=0.25)
        ax.legend()
        fig.savefig(output / f"{metric}.png", dpi=150)
        plt.close(fig)


def log_local(output, mlflow, manifest, aggregate, operations, peaks):
    # Локальный file store не требует сервера и не использует настройки пользователя.
    mlflow.set_tracking_uri((output / "mlruns").as_uri())
    experiment = mlflow.set_experiment("COMP-RET-002")
    client = mlflow.MlflowClient()
    identity = digest(manifest)
    existing = client.search_runs([experiment.experiment_id], filter_string=f"tags.manifest_sha = '{identity}'")
    finished = next((row for row in existing if row.info.status == "FINISHED"), None)
    if finished:
        return finished.info.run_id
    os.environ["MLFLOW_ENABLE_SYSTEM_METRICS_LOGGING"] = "false"
    with mlflow.start_run(run_id=existing[0].info.run_id if existing else None,
                          run_name=manifest["mode"], tags={"manifest_sha": identity}) as active:
        mlflow.log_params(dict(mode=manifest["mode"], questions=len(manifest["questions"]),
                               frozen_sha=manifest["frozen_sha256"], ragas=manifest["packages"]["ragas"]))
        metrics = {f"{row['method']}.{row['view']}.{row['metric']}": row["mean"] for row in aggregate
                   if row["group"] == "all" and row["mean"] is not None}
        for row in operations:
            if row["group"] == "all":
                for key, value in row.items():
                    if key.startswith(("latency_", "nodes_", "edges_")):
                        metrics[f"{row['method']}.workers{row['workers']}.{key}"] = value
        mlflow.log_metrics({**metrics, **{f"rss.{key}": value for key, value in peaks.items()}})
        for name in ("manifest.json", "summary.json", "aggregate.csv", "paired_bootstrap.csv",
                     "performance.csv", "REPORT.md", "ndcg.png", "all_required_evidence.png", "evidence_recall.png"):
            mlflow.log_artifact(str(output / name))
        return active.info.run_id


def export(output, manifest, checkpoints, dataset, mlflow, check_memory, snapshot_memory):
    per_view, performance = collect(output, checkpoints, dataset, check_memory)
    aggregate, bootstrap, operations = summarize(per_view, performance, manifest, check_memory)
    for name, rows in (("per_question", per_view), ("performance", operations),
                       ("aggregate", aggregate), ("paired_bootstrap", bootstrap)):
        write_csv(output / f"{name}.csv", rows)
    atomic(output / "per_question.json", dict(quality=per_view, performance=performance))
    plot(output, aggregate)
    combined = snapshot_memory()
    atomic(output / "summary.json", dict(stage=manifest["stage"], mode=manifest["mode"],
                peak_rss_bytes=combined, aggregate=aggregate, paired_bootstrap=bootstrap, performance=operations))
    with text_output(output / "REPORT.md") as report:
        print(f"# COMP-RET-002 · {manifest['mode']}\n\n"
              f"Вопросов — {len(dataset)}. Записей метод–вопрос — {len(checkpoints)}. "
              f"Пиковый RSS процесса — {combined['run'] / 1024**3:.2f} ГиБ.\n\n"
              "## Многосоставные вопросы при бюджете 4096 токенов\n\n"
              "| Метод | Evidence Recall | AllRequiredEvidence | Токены |\n"
              "| --- | ---: | ---: | ---: |", file=report)
        table = {(row["method"], row["metric"]): row["mean"] for row in aggregate
                 if row["group"] == "multi_hop" and row["view"] == "tokens4096"}
        for method in sorted(manifest["selected"]):
            print(f"| {method} | {table[method, 'evidence_recall']:.4f} | "
                  f"{table[method, 'all_required_evidence']:.4f} | {table[method, 'tokens']:.1f} |", file=report)
        primary = next(row for row in bootstrap if row["group"] == "multi_hop" and row["left"] == "hybrid"
                       and row["right"] == "hybrid_graph" and row["left_view"] == row["right_view"] == "tokens4096"
                       and row["metric"] == "all_required_evidence")
        print(f"\nHybrid GraphRAG − Hybrid RAG по AllRequiredEvidence "
              f"= {-primary['delta']:.4f}, 95% ДИ [{-primary['high']:.4f}, {-primary['low']:.4f}] "
              f"на {primary['n']} парных вопросах.\n", file=report)
        print("[Агрегаты по типу и числу шагов](aggregate.csv) · [Парные интервалы](paired_bootstrap.csv) · "
              "[Latency и графовые счётчики](performance.csv) · [Данные по вопросам](per_question.csv) · "
              "[Контексты для E2E](ragas_contexts.jsonl)\n\n"
              "![nDCG по K](ndcg.png)\n\n![Полнота цепочек по бюджету](all_required_evidence.png)\n\n"
              "![Evidence Recall по бюджету](evidence_recall.png)", file=report)
    run_id = log_local(output, mlflow, manifest, aggregate, operations, combined)
    atomic(output / "mlflow.json", dict(run_id=run_id, tracking="mlruns"))
