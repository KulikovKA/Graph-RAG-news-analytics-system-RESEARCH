"""Сводка и визуализация проверенных наблюдений EXP-19."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

import numpy as np

import exp_19_hymt3_translation as run
from calibration import ofat_report as report
from calibration.groq_study import controls, reporting as common
from calibration.interactions.publication import source_file
from calibration.interactions.cache import file_hash
from calibration.ofat_plan import digest
from calibration.translation_study import core, reporting as translation, runner as reuse


def performance(folder, rows):
    sessions = defaultdict(list)
    for path in sorted((folder / "server_logs").glob("*.json")):
        entry = json.loads(path.read_bytes())
        sessions[entry["mode"]].append(entry)
    timing, memory = {}, {}
    for mode in run.local.MODELS:
        entries = [r for r in rows if r["mode"] == mode and not r["cache_hit"]]
        seconds = [r["api_seconds"] for r in entries]
        loads = sessions[mode]
        timing[mode] = dict(
            n=len(entries), mean=mean(seconds) if seconds else None,
            p50=float(np.percentile(seconds, 50)) if seconds else None,
            p95=float(np.percentile(seconds, 95)) if seconds else None,
            sessions=loads, continuous_batch_wall_seconds=(
                loads[0].get("translation_wall_seconds") if len(loads) == 1 and
                loads[0].get("new_translations") == sum(r["mode"] == mode for r in rows) else None),
        )
        for field in ("prompt_tokens_per_second", "generation_tokens_per_second", "ttft_seconds"):
            values = [r[field] for r in entries if r[field] is not None]
            timing[mode][field] = mean(values) if values else None
        for field in ("input_tokens", "output_tokens"):
            timing[mode][field] = sum(r[field] or 0 for r in entries)
        memory[mode] = max((r["peak_tree_rss_bytes"] for r in loads), default=None)
    return timing, memory


def estimate(folder):
    path = folder / "timings.json"
    if not path.is_file():
        return {"source": "smoke unavailable", "translation_seconds": None}
    data = json.loads(path.read_bytes())
    return {mode: dict(sequential_300_seconds=300 * row["mean"] if row["mean"] is not None else None,
                       smoke_n=row["n"]) for mode, row in data.items()}


def factorial(rows, meta):
    primary = common.PRIMARY
    observed = {(r["question_id"], r["method"], r["mode"]): r["metrics"][primary] for r in rows}
    effects = dict(size=(-.5, -.5, .5, .5), quantization=(-.5, .5, -.5, .5),
                   interaction=(1, -1, -1, 1))
    result = []
    for group, (ids, indices, weights, components) in report.build_draws(meta).items():
        if not ids:
            continue
        for method in sorted({r["method"] for r in rows}):
            scores = np.asarray([[observed[qid, method, mode] for qid in ids] for mode in run.local.MODELS])
            for name, contrast in effects.items():
                delta = np.asarray(contrast) @ scores
                lo, hi = report.interval(weights, indices, delta, np.ones(len(ids), dtype=bool))
                result.append(dict(group=group, method=method, effect=name, n=len(ids), components=components,
                                   delta_are=float(delta.mean()), ci_low=lo, ci_high=hi, exploratory=True))
    return result


def pareto(macros, timings, memory):
    output = []
    for row in macros:
        mode = row["mode"]
        if row["group"] != "multi_hop" or mode not in timings:
            continue
        for name, value in (("translation_p95_seconds", timings[mode]["p95"]),
                            ("peak_tree_rss_gib", memory[mode] / run.GIB if memory[mode] is not None else None)):
            if value is not None:
                output.append(dict(mode=mode, objective=name, value=value, macro_are=row["macro_are"]))
    for row in output:
        row["pareto"] = not any(other["objective"] == row["objective"] and other["value"] <= row["value"]
                                and other["macro_are"] >= row["macro_are"] and
                                (other["value"] < row["value"] or other["macro_are"] > row["macro_are"])
                                for other in output)
    return output


def draw(folder, summary, comparisons, factorial_rows, aggregate, errors, result, fronts, timing, memory):
    import matplotlib.pyplot as plt

    common.charts(folder, summary, aggregate, errors, result, fronts, run.MODES)

    def bars(name, ylabel, labels, values):
        fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
        ax.bar(labels, [np.nan if value is None else value for value in values])
        ax.set(ylabel=ylabel)
        ax.tick_params(axis="x", rotation=25)
        ax.grid(axis="y", alpha=.25)
        report.save_figure(folder, fig, name)

    for metric, title in (("evidence_recall", "Evidence Recall"), ("retention", "ARE retention")):
        selected = [r for r in summary if r["group"] == "multi_hop" and r["metric"] == metric]
        for method in report.COLORS:
            subset = [r for r in selected if r["method"] == method]
            bars(f"{metric}_{method}", title, [r["mode"] for r in subset], [r["mean"] for r in subset])
    for baseline in (controls.MARIAN_2, controls.MARIAN_4):
        selected = [r for r in comparisons if r["metric"] == common.PRIMARY and r["cohort"] == "multi_hop"
                    and r["baseline"] == baseline and r["mode"] in run.local.MODELS]
        for method in report.COLORS:
            subset = [r for r in selected if r["method"] == method]
            bars(f"delta_{baseline}_{method}", "Δ ARE", [r["mode"] for r in subset], [r["delta"] for r in subset])
    for effect in ("size", "quantization"):
        subset = [r for r in factorial_rows if r["group"] == "multi_hop" and r["effect"] == effect]
        bars(effect, "Δ ARE", [r["method"] for r in subset], [r["delta_are"] for r in subset])
    modes = list(run.local.MODELS)
    for field in ("p50", "p95", "generation_tokens_per_second"):
        bars(field, field, modes, [timing[mode][field] for mode in modes])
    bars("peak_ram", "RSS, GiB", modes, [memory[m] / run.GIB if memory[m] is not None else None for m in modes])
    are = {r["mode"]: r["macro_are"] for r in common.macro(summary) if r["group"] == "multi_hop"}
    heat = np.asarray([are[m] for m in modes]).reshape(2, 2)
    fig, ax = plt.subplots(figsize=(5, 4), layout="constrained")
    image = ax.imshow(heat, vmin=0, vmax=1, cmap="Blues")
    ax.set(xticks=(0, 1), xticklabels=("Q4", "Q8"), yticks=(0, 1), yticklabels=("1.8B", "7B"))
    for (i, j), value in np.ndenumerate(heat):
        ax.text(j, i, f"{value:.3f}", ha="center", va="center", color="white" if value > .55 else "black")
    fig.colorbar(image, ax=ax, label="Multi-hop ARE")
    report.save_figure(folder, fig, "factorial_heatmap")


def finished(folder):
    manifest = report.sealed(folder / "manifest.json")
    marker = report.sealed(folder / "complete.json")
    required = {"configuration.json", "model_inventory.json", "manifest.json", "translations.jsonl",
                "translation_metrics.csv", "translation_errors.csv", "per_question_metrics.csv",
                "embedding_overlap.csv", "entity_overlap.csv", "path_overlap.csv", "summary.csv", "summary.json",
                "pairwise_statistics.csv", "factorial_comparison.csv", "diagnostics.csv", "timings.json",
                "memory.json", "pareto.csv", "README.md"}
    hashes = marker["files_sha256"]
    if (manifest["schema"] != run.SCHEMA or manifest["smoke"] or marker["signature"] != digest(manifest)
            or marker["observations"] != 12600 or not required <= hashes.keys()
            or not any(name.startswith("plots/") for name in hashes)
            or any(file_hash(source_file(folder, name)) != checksum for name, checksum in hashes.items())):
        raise ValueError("Повреждённая или неполная публикация EXP-19")
    return marker


def build(folder):
    if (folder / "complete.json").is_file():
        return finished(folder)
    manifest = report.sealed(folder / "manifest.json")
    signature = digest(manifest)
    retrieval = report.sealed(folder / "retrieval_complete.json")
    if manifest["smoke"] or retrieval["signature"] != signature or retrieval["observations"] != 12600:
        raise ValueError("Отчёт требует завершённого полного retrieval")
    pairs, metadata = core.dataset(run.ofat.parser("EXP-19").parse_args([]).questions_file)
    if metadata != manifest["dataset"]:
        raise ValueError("Датасет не совпадает с манифестом")
    translations = run.read_translations(folder, pairs, signature)
    result = {field: [] for field in run.FIELDS}
    for qid in manifest["qids"]:
        packet = reuse.checkpoint(run.checkpoint_path(folder, qid), signature, qid)
        run.validate_packet(packet, qid, {(mode, p["key"]) for mode in run.MODES for p in manifest["profiles"]})
        for field in result:
            result[field].extend(packet[field])
    meta = json.loads((folder / "question_meta.json").read_bytes())
    cfg = dict(experiment="EXP-19", spec=dict(modes=run.MODES), profiles=manifest["profiles"])
    rows = result["rows"]
    summary, comparisons = translation.architecture_summary(cfg, rows, meta)
    comparisons.extend(common.paired(rows, meta, run.local.MODELS))
    tr_modes = (*controls.BASELINES[1:], *run.local.MODELS)
    profiles = run.load_frozen_profiles()
    _, marian, _ = controls.load(pairs, profiles)
    policy_path = run.policy_source(core.MAIN)
    if run.policy_identity(policy_path) != manifest["configuration"]["validation"]["main_sha256"]:
        raise ValueError("Политика MAIN отличается от манифеста")
    policy = core.load_main(policy_path)
    for (qid, mode), row in marian.items():
        translations.append(dict(row, question_id=qid, mode=mode, model_id="MarianMT", prompt_id=None,
                                 status="ok" if row["validation_status"] == "passed" else "validation_rejected",
                                 api_seconds=row["translation_latency"],
                                 remaining_cyrillic=bool(run.exp18.provider.CYRILLIC.search(row["translated_en"] or "")),
                                 potential_false_rejection=False, estimated_cost_usd=None, cache_hit=True,
                                 input_tokens=None, output_tokens=None, reasoning_tokens=None))
    data = common.translation_metrics(translations, pairs, policy, result["embedding_overlap"])
    agg = common.translation_aggregate(data, translations, pairs, meta, labels=tr_modes)
    for row in agg:
        cohort = [r for r in data if r["mode"] == row["mode"] and
                  row["group"] in report.cohorts(meta[r["question_id"]])]
        for field in ("exact_match", "units_formal"):
            values = [r[field] for r in cohort if r.get(field) is not None]
            row[field] = mean(values) if values else None
    successful = defaultdict(list)
    valid = {(r["question_id"], r["mode"]) for r in translations if r["translated_en"] is not None}
    for row in rows:
        if (row["question_id"], row["mode"]) in valid:
            for group in report.cohorts(meta[row["question_id"]]):
                successful[row["mode"], row["method"], group].append(report.values(row))
    for row in summary:
        if row["mode"] in tr_modes and row["metric"] not in ("retention", "delta_are"):
            cohort = successful[row["mode"], row["method"], row["group"]]
            values = [record[row["metric"]] for record in cohort if row["metric"] in record]
            row.update(successful_n=len(values), successful_mean=mean(values) if values else None)
            if row["metric"] == common.PRIMARY:
                row["successful_are"] = row["successful_mean"]
    factors = factorial(rows, meta)
    timing, memory = performance(folder, [r for r in translations if r["mode"] in run.local.MODELS])
    macros = common.macro(summary)
    front = pareto(macros, timing, memory)
    errors = [{k: v for k, v in r.items() if k not in ("question_ru", "raw_translation", "translated_en")}
              for r in translations if r["mode"] in run.local.MODELS and r["status"] != "ok"]
    per_question = [dict(question_id=r["question_id"], method=r["method"], mode=r["mode"], status=r["status"],
                         error_code=r["error_code"], evidence_steps=r.get("evidence_steps"), **report.values(r))
                    for r in rows]
    diagnostics = [dict(question_id=r["question_id"], method=r["method"], mode=r["mode"],
                        **(r["diagnostics"] | stage)) for r in rows for stage in r["stages"] or [{}]]
    for name, records in dict(translation_metrics=data, translation_errors=errors, per_question_metrics=per_question,
                              summary=summary, pairwise_statistics=comparisons, factorial_comparison=factors,
                              diagnostics=diagnostics, pareto=front, **{k: result[k] for k in run.FIELDS[1:]}).items():
        report.write_csv(folder / f"{name}.csv", records)
    report.save_json(folder / "summary.json", dict(summary=summary, translation=agg, macro=macros,
                                                  exploratory=True, independent_holdout=False,
                                                  bootstrap=dict(samples=2000, seed=20261203, confidence=.95)))
    control_timings = {}
    for mode in controls.BASELINES[1:]:
        values = [r["translation_latency"] for (_, label), r in marian.items()
                  if label == mode and r["translation_latency"] is not None]
        if values:
            p50, p95 = map(float, np.percentile(values, (50, 95)))
            control_timings[mode] = dict(n=len(values), mean=mean(values), p50=p50, p95=p95,
                                         source="COMP-RET-007")
    report.save_json(folder / "timings.json", dict(translation=timing, retrieval=retrieval, controls=control_timings))
    report.save_json(folder / "memory.json", dict(translation_peak_tree_rss_bytes=memory,
                                                 retrieval=retrieval["retrieval_peak_rss_bytes"]))
    draw(folder, summary, comparisons, factors, agg, errors, result, front, timing, memory)
    text = ["# COMP-RET-009 · Hy-MT3 RU → EN", "",
            "12600 наблюдений, включая 5400 контролей COMP-RET-007.",
            "Интервалы exploratory, bootstrap по компонентам источников. Независимый holdout отсутствует.", "",
            "| Режим | Multi-hop ARE, среднее по 6 архитектурам | Retention |",
            "| --- | ---: | ---: |"]
    for row in macros:
        if row["group"] == "multi_hop":
            retention = "—" if row["retention"] is None else f'{row["retention"]:.3f}'
            text.append(f'| {row["mode"]} | {row["macro_are"]:.3f} | {retention} |')
    text.extend(("", "Политика валидации унаследована. Лексические прокси требуют семантической проверки.",
                 "Latency относится к новым локальным запросам. Сессии и warm-up приведены в timings.json.", ""))
    report.atomic_bytes(folder / "README.md", "\n".join(text).encode())
    names = [p for p in folder.iterdir() if p.is_file() and p.suffix in {".json", ".jsonl", ".csv", ".md"}]
    names.extend(p for p in (folder / "plots").iterdir() if p.is_file())
    run.seal(folder / "complete.json", dict(signature=signature, observations=len(rows), files_sha256={
        p.relative_to(folder).as_posix(): file_hash(p) for p in names}))
    return finished(folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=run.OUTPUT)
    args = parser.parse_args()
    from filelock import FileLock

    with FileLock(str(run.OUTPUT.parent / ".comp-ret-009.lock"), timeout=0):
        build(args.output.resolve())


if __name__ == "__main__":
    main()
