"""Экспорт агрегатов, парные CI, графики и безопасная отправка в MLflow."""

from collections import defaultdict
import csv
from itertools import combinations
from pathlib import Path
from statistics import mean, median

from .metrics import bootstrap, paired, percentile
from .runner import load_run
from .storage import atomic, checked, digest, save


def summarize(rows, samples=2000, seed=20261203):
    groups = defaultdict(list)
    for row in rows:
        profile = row["profile_sha256"]
        common = f"{row['method']}/{profile}"
        groups[common + "/all_diagnostic"].append(row)
        if not row["unanswerable"]:
            groups[common + "/answerable"].append(row)
        for field in ("question_type", "variant", "answer_scope", "qrels_complete", "timing_mode"):
            groups[common + f"/{field}={row[field]}"].append(row)
    result = {}
    for name, items in groups.items():
        cohorts = defaultdict(list)
        for row in items:
            cohorts[row.get("execution_workers", 1)].append(row)
        times = [row["latency_seconds"] for row in items]
        cache_modes = {(row.get("execution_workers", 1), row["timing_mode"]) for row in items}
        latency = dict(mean=mean(times), median=median(times), p95=percentile(times, 0.95))
        if len(cache_modes) > 1:
            latency = dict(mean=None, median=None, p95=None)
        latency_by_cache = {}
        for workers, mode in sorted(cache_modes):
            values = [row["latency_seconds"] for row in cohorts[workers] if row["timing_mode"] == mode]
            label = mode if workers == 1 else f"workers={workers}/{mode}"
            latency_by_cache[label] = dict(n=len(values), mean=mean(values), median=median(values),
                                         p95=percentile(values, 0.95))
        peaks = {workers: max(row["peak_rss_bytes"] for row in cohort) for workers, cohort in cohorts.items()}
        result[name] = dict(n=len(items), fixture=any(r["fixture"] for r in items),
            metrics={metric: bootstrap(items, metric, samples, seed) for metric in items[0]["metrics"]},
            latency=latency, latency_by_cache_state=latency_by_cache,
            peak_rss_bytes=next(iter(peaks.values())) if len(peaks) == 1 else None,
            peak_rss_by_worker_count=peaks,
            context_tokens_mean=mean(row["context"]["tokens"] for row in items),
            diagnostics={key: mean(row["diagnostics"][key] for row in items)
                         for key in ("candidates_examined", "nodes_read", "edges_read")})
    return result


def export(output, *, samples=None, seed=None):
    output = Path(output)
    manifest, rows = load_run(output)
    samples = manifest["configuration"]["bootstrap_samples"] if samples is None else samples
    seed = manifest["configuration"]["seed"] if seed is None else seed
    summary = summarize(rows, samples, seed)
    save(output / "summary.json", summary)
    flat = []
    for row in rows:
        flat.append({**{key: row[key] for key in ("method", "profile_sha256", "question_id", "question_type",
                     "variant", "answer_scope", "qrels_complete", "unanswerable", "latency_seconds", "peak_rss_bytes")},
                     "execution_workers": row.get("execution_workers", 1),
                     "context_tokens": row["context"]["tokens"], **row["diagnostics"], **row["metrics"]})
    csv_path = output / "per_question.csv"
    save(output / "per_question.json", flat)
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted({key for row in flat for key in row}))
        writer.writeheader()
        writer.writerows(flat)
    comparisons = {}
    if manifest["phase"] == "test":
        for a, b in combinations(manifest["selected"], 2):
            left = [r for r in rows if r["method"] == a and not r["unanswerable"]]
            right = [r for r in rows if r["method"] == b and not r["unanswerable"]]
            if left:
                comparisons[a + "-" + b] = {metric: paired(left, right, metric, samples, seed)
                    for metric in ("recall@20", "ndcg@10", "all_required@20")}
    save(output / "paired.json", comparisons)
    if manifest["phase"] == "ablation":
        ablations = {}
        for method in manifest["selected"]:
            aa = [r for r in rows if r["method"] == method and not r["profile"]["reranker"]]
            bb = [r for r in rows if r["method"] == method and r["profile"]["reranker"]]
            if aa and bb:
                ablations[method+"/reranker_off_minus_on"] = {m: paired(aa, bb, m, samples, seed)
                    for m in ("recall@20", "ndcg@10", "all_required@20")}
        removed = [r for r in rows if r["method"] == "hybrid_graph_no_graph"]
        if removed:
            active = [r for r in rows if r["method"] == "hybrid_graph"
                      and r["profile"] == removed[0]["profile"]]
            ablations["hybrid_graph/graph_on_minus_off"] = {m: paired(active, removed, m, samples, seed)
                for m in ("recall@20", "ndcg@10", "all_required@20")}
        save(output / "ablations.json", ablations)
    lines = ["# COMP-RET-001 · " + manifest["phase"], "",
             "Синтетический fixture; корпусное качество НЕ измерено." if manifest["fixture"] else
             "Локальный replay проекции; latency не является Neo4j latency.", "",
             "Неполные qrels: recall относится к известным источникам; unjudged не означает нерелевантный.", "",
             "| Метод / профиль | n | Recall@20 | nDCG@10 | AllRequired@20 | mean / median / p95, с |",
             "| --- | ---: | ---: | ---: | ---: | --- |"]
    for name, group in sorted(summary.items()):
        if not name.endswith("/answerable"):
            continue
        def display(metric):
            value = group["metrics"][metric]
            return "N/A" if value["mean"] is None else f"{value['mean']:.3f} [{value['low']:.3f}, {value['high']:.3f}]"
        latency = group["latency"]
        timing = (f"{latency['mean']:.4f} / {latency['median']:.4f} / {latency['p95']:.4f}"
                  if latency["mean"] is not None else "N/A: см. отдельные cache states в JSON")
        lines.append(f"| {name.rsplit('/',1)[0]} | {group['n']} | {display('recall@20')} | "
                     f"{display('ndcg@10')} | {display('all_required@20')} | "
                     f"{timing} |")
    lines += ["", "CI: cluster bootstrap по original-family; exploratory paired differences — paired.json.",
              "Unanswerable Abstract/fulltext_only выведены отдельно в summary.json.",
              f"Построение baseline: {manifest['index_build_seconds']:.4f} с; "
              f"baseline index: {manifest['index_bytes']} байт; graph payload: {manifest['graph_bytes']} байт.", ""]
    (output / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    shown = [(name, value) for name, value in sorted(summary.items()) if name.endswith("/answerable")]
    if shown:
        labels = [name.split("/")[0] + "/" + name.split("/")[1][:6] for name, _ in shown]
        fig, axes = plt.subplots(1, 3, figsize=(max(12, len(shown)*0.45), 4))
        for ax, title, values in (
            (axes[0], "nDCG@10 (known qrels)", [v["metrics"]["ndcg@10"]["mean"] for _, v in shown]),
            (axes[1], "Latency p95, seconds (local replay)",
             [v["latency"]["p95"] if v["latency"]["p95"] is not None else float("nan") for _, v in shown]),
            (axes[2], "Process peak RSS, MiB (sampled)", [v["peak_rss_bytes"]/1024**2
                if v["peak_rss_bytes"] is not None else float("nan") for _, v in shown])):
            ax.bar(labels, values)
            ax.set_title(title)
            ax.tick_params(axis="x", labelrotation=90)
        fig.tight_layout()
        fig.savefig(output / "quality_performance.png", dpi=140)
        plt.close(fig)
    return summary


def log_mlflow(output, uri):
    """В tracking попадают только численные агрегаты, IDs и хеши."""
    import mlflow
    output = Path(output)
    manifest, _ = load_run(output)
    summary = checked(output / "summary.json")
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("retrieval_quality")
    marker = output / "mlflow.json"
    prior = checked(marker) if marker.exists() else None
    if prior and prior["uri"] != uri:
        raise ValueError("Tracking URI изменился")
    with mlflow.start_run(run_id=prior["run_id"] if prior else None,
                         run_name="COMP-RET-001-" + manifest["phase"]) as run:
        save(marker, dict(uri=uri, run_id=run.info.run_id))
        mlflow.log_params(dict(phase=manifest["phase"], fixture=manifest["fixture"],
                              manifest_sha256=digest(manifest), **{key: manifest["identity"][key] for key in
                              ("commit", "config_sha256", "corpus_sha256", "index_sha256", "plan_sha256")}))
        mlflow.set_tag("measurement", "local_snapshot_replay")
        for method, profiles_ in manifest["selected"].items():
            for i, profile in enumerate(profiles_):
                mlflow.log_params({f"{method}.{i}.{key}": "disabled" if value is None else value
                                   for key, value in profile.items()})
        for name, group in summary.items():
            key = name.replace("=", "_")
            metrics = {key + "/" + metric: value["mean"] for metric, value in group["metrics"].items()
                       if value["mean"] is not None}
            metrics.update({key + "/latency_" + field: value for field, value in group["latency"].items()
                            if value is not None})
            mlflow.log_metrics(metrics)
        safe = output / "tracking_manifest.json"
        atomic(safe, {"identity": manifest["identity"], "phase": manifest["phase"], "fixture": manifest["fixture"]})
        for name in ("tracking_manifest.json", "summary.json", "paired.json", "SUMMARY.md", "quality_performance.png"):
            if (output / name).exists():
                mlflow.log_artifact(str(output / name))
    return run.info.run_id
