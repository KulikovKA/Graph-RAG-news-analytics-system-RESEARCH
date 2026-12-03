"""Метрики и экспорт результатов поиска документов Corpus200."""
import csv
import math
from statistics import mean, median

from corpus200_calibration_data import CATEGORIES, digest, encoded, unseal


def metrics(documents, gold, k):
    relevant = set(gold)
    hits = [doc in relevant for doc in list(dict.fromkeys(documents))[:k]]
    matched = sum(hits)
    dcg = sum(hit / math.log2(rank + 2) for rank, hit in enumerate(hits))
    ideal = sum(1 / math.log2(rank + 2) for rank in range(min(k, len(relevant))))
    return dict(precision=matched / k, recall=matched / len(relevant), hit_rate=float(bool(matched)),
                mrr=next((1 / rank for rank, hit in enumerate(hits, 1) if hit), 0.0), ndcg=dcg / ideal,
                all_sources=float(matched == len(relevant)) if len(relevant) > 1 else None)


def aggregate(rows):
    timings = sorted(row["latency_seconds"] for row in rows)
    values = {}
    for metric in ("precision", "recall", "hit_rate", "mrr", "ndcg", "all_sources", "nodes", "edges", "candidates"):
        present = [row[metric] for row in rows if row[metric] is not None]
        values[metric] = mean(present) if present else None
    return dict(values, n=len(rows), latency_mean=mean(timings), latency_median=median(timings),
                latency_p95=timings[math.ceil(0.95 * len(timings)) - 1], peak_rss=max(row["peak_rss"] for row in rows))


def score(summary):
    quality = (summary["recall"] + summary["ndcg"] + (summary["all_sources"] or 0)) / 3
    cost = (summary["latency_p95"] / 10 + summary["edges"] / 1000
            + summary["nodes"] / 1000 + summary["candidates"] / 200 + summary["peak_rss"] / (4 * 1024**3))
    return quality - 0.01 * cost


def plots(directory, rows):
    from matplotlib.figure import Figure

    figure = Figure(figsize=(13, 12), layout="constrained")
    axes = figure.subplots(4, 3).ravel()
    for axis, field in zip(axes, rows[0]["parameters"], strict=False):
        options = sorted({str(row["parameters"][field]) for row in rows})
        for label in options:
            ys = [row["recall"] for row in rows if str(row["parameters"][field]) == label]
            axis.scatter([label] * len(ys), ys, alpha=0.35)
        axis.set(xlabel=field, ylabel="Recall@K", ylim=(-0.02, 1.02))
        axis.tick_params(axis="x", labelrotation=35)
    for axis in axes[len(rows[0]["parameters"]):]:
        axis.set_visible(False)
    figure.savefig(directory / "parameters.png", dpi=140)


def report(directory):
    manifest = unseal(directory / "manifest.json")
    completion = unseal(directory / "complete.json")
    if completion["manifest_sha256"] != digest(manifest):
        raise ValueError("Report manifest differs from the completed run")
    output = []
    for config_id, parameters in completion["configurations"].items():
        rows = [unseal(directory / "checkpoints" / config_id / f"{qid}.json") for qid in manifest["questions"]]
        if any(row["config_id"] != config_id or row["question_id"] != qid
               for qid, row in zip(manifest["questions"], rows, strict=True)):
            raise ValueError("Report contains a checkpoint from a different evaluation")
        for category in ("all", *CATEGORIES):
            summary = aggregate([row for row in rows if category == "all" or row["category"] == category])
            output.append(dict(config_id=config_id, category=category, parameters=parameters,
                               score=score(summary), **summary))
    output.sort(key=lambda row: (row["category"] != "all", row["category"], -row["score"], row["config_id"]))
    overall = [row for row in output if row["category"] == "all"]
    (directory / "results.json").write_bytes(encoded(dict(manifest=manifest, rows=output)) + b"\n")
    flat = [{k: v for k, v in row.items() if k != "parameters"} | row["parameters"] for row in output]
    with (directory / "results.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    lines = [f"# Corpus200 GraphRAG · {manifest['mode']}", "", f"Baseline `{manifest['baseline']}`", "",
             "| Config | Category | K | Score | Precision | Recall | Hit Rate | MRR | nDCG | All sources | p95 s | RSS MiB |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in output:
        all_sources = "—" if r["all_sources"] is None else f"{r['all_sources']:.3f}"
        lines.append(f"| {r['config_id']} | {r['category']} | {r['parameters']['k']} | {r['score']:.3f} |"
                     f" {r['precision']:.3f} | {r['recall']:.3f} | {r['hit_rate']:.3f} | {r['mrr']:.3f} |"
                     f" {r['ndcg']:.3f} | {all_sources} | {r['latency_p95']:.3f} | {r['peak_rss'] / 1024**2:.1f} |")
    lines.extend(("", "[Parameter plots](parameters.png) · [Full metrics and settings](results.csv)"))
    (directory / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    plots(directory, overall)
    return output


def log_mlflow(directory, results):
    import mlflow

    mlflow.set_tracking_uri(f"sqlite:///{(directory / 'mlflow.sqlite').resolve().as_posix()}")
    experiment = mlflow.set_experiment("Corpus200 GraphRAG calibration")
    client = mlflow.tracking.MlflowClient()
    manifest_sha256 = unseal(directory / "complete.json")["manifest_sha256"]
    for row in results:
        tags = {"config_id": row["config_id"], "category": row["category"]}
        tags["manifest_sha256"] = manifest_sha256
        query = " AND ".join(f"tags.{key} = '{value}'" for key, value in tags.items()) + " AND attributes.status = 'FINISHED'"
        if client.search_runs([experiment.experiment_id], filter_string=query, max_results=1):
            continue
        with mlflow.start_run(experiment_id=experiment.experiment_id, tags=tags):
            mlflow.log_params(row["parameters"])
            mlflow.log_metrics({key: value for key, value in row.items() if isinstance(value, (int, float))})
