"""Локальная публикация измерений COMP-RET-003."""

from collections import Counter, defaultdict
from itertools import groupby
import json
from statistics import mean, median

from tqdm import tqdm

from cgraph.comparison.metrics import percentile
from cgraph.comparison.storage import atomic, checked, digest, file_sha
from comp_ret_002_report import strata, text_output, write_csv

CONFIG = ("experiment", "method", "path_limit", "top", "measurement")
IDENTITY = ("question_id", "question_type", "required_steps")
TIMES = ("retrieval_seconds", "reranking_seconds", "packing_seconds")


def flatten(checkpoints, check_memory):
    results, diagnostics = [], []
    for path in tqdm(checkpoints.values(), desc="Проверка результатов", unit="вопрос"):
        row = checked(path)
        question = {key: row[key] for key in IDENTITY}
        for observation in row["observations"]:
            profile = {key: observation[key] for key in CONFIG if key != "measurement"}
            profile.update(observation["timing"], workers=row["workers"])
            for label, view in observation["views"].items():
                complete_timing = [profile.get(key, view.get(key)) for key in TIMES]
                latency = sum(complete_timing) if None not in complete_timing else None
                extras = {key: view.get(key) for key in ("tokens", "fill_fraction", "documents", "packing_seconds")}
                results.append(dict(**question, **profile, view=label,
                                    ranking_sha256=observation["ranking_sha256"],
                                    parity_checked=observation["parity_checked"], **view["metrics"], **extras,
                                    latency_seconds=latency, unavailable=json.dumps(view["unavailable"], sort_keys=True)))
        for diagnostic in row["diagnosis"]:
            for stage in diagnostic["stages"]:
                diagnostics.append(dict(**question, method=diagnostic["method"], cohort=diagnostic["cohort"], **stage))
        check_memory()
    return results, diagnostics


def aggregate(rows):
    grouped = defaultdict(list)
    for row in rows:
        for group in strata(row):
            grouped[tuple(row[field] for field in CONFIG) + (row["view"], row["workers"], group)].append(row)
    result = []
    metadata = {*CONFIG, *IDENTITY, "view", "workers", "ranking_sha256", "unavailable", "parity_checked"}
    for key, group_rows in grouped.items():
        config = dict(zip((*CONFIG, "view", "workers", "group"), key, strict=True))
        metrics = set().union(*(row.keys() for row in group_rows)) - metadata
        for metric in sorted(metrics):
            values = [row[metric] for row in group_rows if row.get(metric) is not None]
            row = dict(**config, metric=metric, n=len(values), questions=len(group_rows),
                       mean=mean(values) if values else None)
            if metric in (*TIMES, "latency_seconds"):
                row.update(median=median(values) if values else None,
                           p95=percentile(values, 0.95) if values else None)
            result.append(row)
    return result


def diagnostic_summary(rows):
    keys = ("method", "cohort", "stage")
    output = []
    for key, records in groupby(sorted(rows, key=lambda row: tuple(row[k] for k in keys)),
                                key=lambda row: tuple(row[k] for k in keys)):
        group = list(records)
        means = {}
        for field in ("candidates", "unique_documents", "recall"):
            values = [row[field] for row in group if row[field] is not None]
            means[field] = mean(values) if values else None
        output.append(dict(zip(keys, key, strict=True), questions=len(group), **means,
                           lost_gold=sum(len(row["lost_gold_ids"] or []) for row in group),
                           gained_gold=sum(len(row["gained_gold_ids"] or []) for row in group)))
    return output


def saturation(rows):
    counts = defaultdict(list)
    for row in rows:
        if (row["experiment"] == "EXP-01" and row["measurement"] == "checkpoint"
                and row["view"] == "tokens16384"):
            counts[row["method"]].append(row["documents"] == 20 and row["fill_fraction"] < 1)
    return [dict(method=method, n=len(values), saturated=sum(values), fraction=mean(values))
            for method, values in sorted(counts.items())]


def figures(output, aggregates):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scores = [row for row in aggregates if row["group"] == "all" and row["view"].startswith("tokens")]
    created = []
    for name, xlabel, pick in (
        ("quality_by_budget.png", "Токен-бюджет",
         lambda r: int(r["view"][6:]) if r["experiment"] in {"EXP-01", "EXP-05", "EXP-06"} else None),
        ("quality_by_paths.png", "Запрошенный лимит путей",
         lambda r: r["path_limit"] if r["experiment"] in {"EXP-03", "EXP-04"} and r["view"] == "tokens4096" else None),
    ):
        series = defaultdict(list)
        for r in scores:
            x = pick(r)
            if x is not None and r["metric"] == "all_required_evidence":
                tag = f"{r['experiment']} {r['method']} · {r['top']} / {r['measurement']} / w{r['workers']}"
                series[tag].append((x, r["mean"]))
        if not series:
            continue
        fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
        for label, points in sorted(series.items()):
            x, y = zip(*sorted(points), strict=True)
            ax.plot(x, y, marker=".", label=label)
        if name == "quality_by_paths.png":
            controls = {(r["method"], r["workers"], r["mean"]) for r in scores
                        if r["experiment"] in {"EXP-03", "EXP-04"} and r["method"] == "hybrid"
                        and r["view"] == "tokens4096" and r["metric"] == "all_required_evidence"}
            for method, workers, value in sorted(controls):
                ax.axhline(value, linestyle="--", label=f"{method} · контроль / w{workers}")
        ax.set(xlabel=xlabel, ylabel="AllRequiredEvidence", ylim=(-0.03, 1.03))
        ax.grid(alpha=0.25)
        ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), fontsize=7)
        fig.savefig(output / name, dpi=140)
        plt.close(fig)
        created.append(name)

    pairs = defaultdict(dict)
    for row in scores:
        if row["measurement"] == "live_shared" and row["mean"] is not None and row["view"] == "tokens4096":
            key = tuple(row[name] for name in (*CONFIG, "workers"))
            pairs[key][row["metric"]] = row["mean"]
    if pairs:
        fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
        for key, metrics in pairs.items():
            if "latency_seconds" in metrics:
                ax.scatter(metrics["latency_seconds"], metrics["all_required_evidence"])
                ax.annotate(f"{key[0]} {key[1]} {key[2] or ''}", (metrics["latency_seconds"],
                            metrics["all_required_evidence"]), fontsize=7)
        ax.set(xlabel="Поиск + реранкинг + упаковка, с (общие вычисления)",
               ylabel="AllRequiredEvidence", ylim=(-0.03, 1.03))
        ax.grid(alpha=0.25)
        name = "quality_latency.png"
        fig.savefig(output / name, dpi=140)
        plt.close(fig)
        created.append(name)
    return created


def log_local(output, mlflow, manifest, summary, artifacts):
    mlflow.set_tracking_uri((output / "mlruns").as_uri())
    experiment = mlflow.set_experiment("COMP-RET-003")
    client = mlflow.MlflowClient()
    key = digest(manifest)
    report_sha = file_sha(output / "summary.json")
    existing = client.search_runs([experiment.experiment_id],
                                  filter_string=f"tags.manifest_sha = '{key}' AND tags.report_sha = '{report_sha}'")
    finished = next((row for row in existing if row.info.status == "FINISHED"), None)
    if finished:
        return finished.info.run_id
    with mlflow.start_run(run_id=existing[0].info.run_id if existing else None,
                          run_name=manifest["mode"], tags={"manifest_sha": key, "report_sha": report_sha}) as run:
        mlflow.log_params(dict(mode=manifest["mode"], questions=len(manifest["questions"]),
                               experiments=",".join(manifest["experiments"]), source_commit=manifest["source_commit"]))
        mlflow.log_metrics(dict(peak_rss_bytes=summary["peak_rss_bytes"]["run"],
                                observations=summary["observations"], parity_checks=summary["parity_checks"]))
        for name in artifacts:
            mlflow.log_artifact(str(output / name))
        return run.info.run_id


def export(output, manifest, checkpoints, dataset, cohorts, mlflow, snapshot_memory, check_memory):
    results, diagnostics = flatten(checkpoints, check_memory)
    aggregates = aggregate(results)
    diag = diagnostic_summary(diagnostics)
    stat, dependency = [], {}
    if "EXP-06" in manifest["experiments"]:
        from comp_ret_003_stats import compare_architectures

        source_experiment = "EXP-05" if "EXP-05" in manifest["experiments"] else "EXP-06"
        selected = [r for r in results if r["experiment"] == source_experiment and r["view"].startswith("tokens")]
        with tqdm(total=1, desc="EXP-06 · статистика", unit="анализ") as bar:
            stat, dependency = compare_architectures(selected, dataset, samples=manifest["statistic_samples"],
                                                      seed=manifest["seed"])
            bar.update()
        check_memory()
    parity = {(row["question_id"], row["experiment"], row["method"], row["measurement"])
              for row in results if row["parity_checked"]}
    plots = figures(output, aggregates)
    summary = dict(mode=manifest["mode"], observations=len(results), parity_checks=len(parity),
                   peak_rss_bytes=snapshot_memory(), saturation_top20=saturation(results),
                   source_cohorts=dict(Counter(cohorts.values())),
                   selected_cohorts=dict(Counter(cohorts[row["question_id"]] for row in dataset)),
                   aggregates=aggregates, diagnostic_summary=diag, statistics=stat, dependency=dependency)
    artifact_names = ["manifest.json", "summary.json", "REPORT.md"]
    atomic(output / "summary.json", summary)
    for stem, rows in (("per_question", results), ("aggregate", aggregates), ("diagnostics", diagnostics),
                       ("diagnostic_summary", diag), ("statistics", stat)):
        if rows:
            converted = [{k: json.dumps(v, ensure_ascii=False, sort_keys=True) if isinstance(v, (list, dict)) else v
                          for k, v in row.items()} for row in rows]
            filename = stem + ".csv"
            write_csv(output / filename, converted)
            artifact_names.append(filename)
    atomic(output / "per_question.json", results)
    atomic(output / "diagnostics.json", diagnostics)
    artifact_names.extend(plots)
    with text_output(output / "REPORT.md") as stream:
        print(f"# COMP-RET-003 · {manifest['mode']}\n\n"
              f"Эксперименты {' / '.join(manifest['experiments'])}. Вопросов — {len(dataset)}. "
              f"Строк метрик — {len(results)}. Peak RSS — {summary['peak_rss_bytes']['run'] / 1024**3:.2f} ГиБ.\n\n"
              f"С COMP-RET-002 совпали {len(parity)} проверенных конфигураций на уровне вопроса, "
              "включая ranking и метрики общих бюджетов.\n\n"
              "Живой поиск указан отдельно от упаковки сохранённого ranking. Время конфигурации "
              "включает измеренное общее построение каналов, ранжирование до максимального лимита "
              "и упаковку. Совпадающие выдачи используют время первой упаковки. Это совместные "
              "замеры, отдельная холодная latency для каждого лимита не измерялась. "
              "Полный пик RSS, включая финальный экспорт, сохраняется в memory.json.\n\n"
              "Насыщение Top-20 засчитано при 20 документах и запасе токенов на бюджете 16384. "
              "Значения опубликованы в summary.json.\n\n"
              "Статистические сравнения exploratory. Оценка мощности относится к будущей "
              "независимой выборке. Чувствительность к общим источникам дана отдельно.\n",
              file=stream)
        if dependency:
            print(f"Связанных компонент по источникам — {dependency['components']}. "
                  f"Размеры компонент — {dependency['component_sizes']}. "
                  f"В подвыборке без общих источников — {dependency['source_disjoint_n']} вопросов.\n\n"
                  f"{dependency['note']}\n\n{dependency['power_method']}\n", file=stream)
        for name in artifact_names:
            if name in {"REPORT.md", "manifest.json"}:
                continue
            prefix = "!" if name.endswith(".png") else ""
            print(f"{prefix}[{name}]({name})\n", file=stream)
    run_id = log_local(output, mlflow, manifest, summary, artifact_names)
    atomic(output / "mlflow.json", dict(run_id=run_id, tracking="mlruns"))
