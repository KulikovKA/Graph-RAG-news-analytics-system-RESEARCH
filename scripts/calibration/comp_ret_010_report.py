"""Отчёт, экспертная разметка и парные оценки COMP-RET-010."""

from collections import Counter, defaultdict
from itertools import product
import json
from statistics import mean

import numpy as np

from calibration.comp_ret_010_protocol import MODES, PUBLIC, read_csv
from calibration.comp_ret_010_retrieval import QUALITY
from calibration.interactions.cache import file_hash
from calibration.ofat_plan import digest
from calibration.ofat_report import atomic_bytes, cohorts, save_figure, save_json, write_csv
from calibration.translation_study.runner import jsonl_bytes


PAIRS = (("A0", "A1"), ("A1", "A2"), ("A1", "A3"), ("A2", "A4"), ("A3", "A4"), ("A4", "B0"))
ARE = "all_required_evidence"
MAIN = ("mean_six", "hybrid_graph")
REVIEW_FIELDS = ("question_id", "candidate_sha256", "question_ru", "candidate_en", "label", "reviewer", "notes")


def average(values):
    observed = [v for v in values if v is not None]
    return mean(observed) if observed else None


def fraction(num, denominator):
    return num / denominator if denominator else None


def review_material(translations, labels_path=None):
    candidates = {}
    for (qid, _), row in translations.items():
        for attempt in row["attempts"]:
            raw = attempt["raw_translation"]
            if not raw.strip():
                continue
            checksum = digest(raw)
            candidates[qid, checksum] = dict(question_id=qid, candidate_sha256=checksum, question_ru=row["question_ru"],
                                             candidate_en=raw, label="", reviewer="", notes="")
    labels = {}
    if labels_path is not None:
        for row in read_csv(labels_path):
            if set(row) != set(REVIEW_FIELDS):
                raise ValueError("Неверные поля CSV независимой разметки")
            key = row["question_id"], row["candidate_sha256"]
            candidate = candidates.get(key)
            if candidate is None or any(row[k] != candidate[k] for k in ("question_ru", "candidate_en")):
                raise ValueError(f"Разметка относится к другому кандидату: {key}")
            label = row["label"].strip().upper()
            if not label:
                continue
            if key in labels or label not in ("ACCEPTABLE", "UNACCEPTABLE", "UNSURE") or not row["reviewer"].strip():
                raise ValueError(f"Непроверяемая или повторная экспертная оценка: {key}")
            labels[key] = label
    return [candidates[key] for key in sorted(candidates)], labels


def translation_metrics(rows, labels, similarity, historical_memory):
    attempts = [attempt for row in rows for attempt in row["attempts"]]
    final = [(row, row["attempts"][-1]) for row in rows if row["attempts"]]
    checked = [(row["status"], labels.get((row["question_id"], digest(a["raw_translation"]))))
               for row, a in final]
    good = [status for status, label in checked if label == "ACCEPTABLE"]
    bad = [status for status, label in checked if label == "UNACCEPTABLE"]
    latencies = [r["api_seconds"] for r in rows if r["api_seconds"] is not None]
    token_rates = [a["generation_tokens_per_second"] for a in attempts if a["generation_tokens_per_second"] is not None]
    retries = [r for r in rows if r["retry_count"]]
    accepted = sum(row["status"] == "PASS" for row in rows)
    counted = {k: [a["validation"]["checks"].get(k) for _, a in final] for k in ("terminology", "numeric")}
    ram = [a["peak_rss_bytes"] for a in attempts if a.get("peak_rss_bytes") is not None]
    ram.extend(historical_memory[a["model"]] for a in rows if a.get("model") in historical_memory
               and any(t["source"] == "comp-ret-009" for t in a["attempts"]))
    scores = [similarity.get((r["question_id"], r["mode"])) for r in rows]
    return dict(
        n=len(rows), accepted=accepted, review=sum(r["status"] == "REVIEW" for r in rows),
        failed=sum(r["status"] == "FAIL" for r in rows), translation_success_rate=fraction(accepted, len(rows)),
        false_rejection_rate=fraction(sum(s != "PASS" for s in good), len(good)),
        false_acceptance_rate=fraction(sum(s == "PASS" for s in bad), len(bad)),
        independently_acceptable=len(good), independently_unacceptable=len(bad),
        en_reference_cosine=average(scores), en_reference_cosine_n=sum(s is not None for s in scores),
        terminology_preservation=average(counted["terminology"]),
        terminology_preservation_n=sum(x is not None for x in counted["terminology"]),
        numeric_preservation=average(counted["numeric"]),
        numeric_preservation_n=sum(x is not None for x in counted["numeric"]),
        retry_rate=fraction(len(retries), len(rows)), retry_success_rate=fraction(sum(r["status"] == "PASS" for r in retries),
                                                                                len(retries)),
        mean_latency=average(latencies), p50_latency=float(np.percentile(latencies, 50)) if latencies else None,
        p95_latency=float(np.percentile(latencies, 95)) if latencies else None, latency_n=len(latencies),
        generation_tokens_per_second=average(token_rates), token_rate_n=len(token_rates),
        peak_tree_rss_gib=max(ram) / 1024**3 if ram else None,
        extra_input_tokens=total_if_known(rows, "extra_input_tokens"),
        extra_output_tokens=total_if_known(rows, "extra_output_tokens"),
        mean_terminology_context_chars=average(r["terminology_context_chars"] for r in rows),
    )


def total_if_known(rows, key):
    values = [row[key] for row in rows]
    return sum(values) if all(value is not None for value in values) else None


def retrieval_aggregates(rows, meta):
    groups = defaultdict(list)
    for row in rows:
        info = meta[row["question_id"]]
        for split, hop, method in product((info["split"], "ALL_DESCRIPTIVE"), cohorts(info),
                                         (row["method"], "mean_six")):
            groups[split, hop, method, row["mode"]].append(row)
    result = []
    for (split, hop, method, mode), group in sorted(groups.items()):
        accepted = [r for r in group if r["accepted"]]
        latency = [r["end_to_end_stage_sum_seconds"] for r in group if r["end_to_end_stage_sum_seconds"] is not None]
        result.append(dict(
            split=split, hop=hop, method=method, mode=mode, n_questions=len({r["question_id"] for r in group}),
            n_observations=len(group), n_accepted_observations=len(accepted),
            are_conditional_on_accepted=average(r[ARE] for r in accepted),
            **{metric: average(r[metric] for r in group) for metric in QUALITY},
            mean_retrieval_wall_seconds=average(r.get("retrieval_wall_seconds") for r in group),
            mean_end_to_end_stage_sum_seconds=average(latency), end_to_end_n=len(latency),
        ))
    return result


def paired_effect(differences, components, seed, draws):
    if not differences or len(differences) != len(components):
        raise ValueError("Неполное парное сравнение")
    grouped = defaultdict(list)
    for delta, component in zip(differences, components, strict=True):
        grouped[component].append(delta)
    sums = np.array([sum(v) for _, v in sorted(grouped.items())])
    sizes = np.array([len(v) for _, v in sorted(grouped.items())])
    n_clusters = len(sums)
    effect = float(sums.sum() / sizes.sum())
    if n_clusters < 2:
        return dict(n=len(differences), components=n_clusters, effect_pp=100 * effect,
                    ci_low_pp=None, ci_high_pp=None, p_value=None)
    rng = np.random.default_rng(seed)
    threshold = abs(sums.sum()) - 1e-12
    # Ограничиваем объём памяти независимо от предела числа повторов.
    bootstrap, extreme = [], 0
    for offset in range(0, draws, 1000):
        count = min(1000, draws - offset)
        sampled = rng.integers(n_clusters, size=(count, n_clusters))
        bootstrap.extend(sums[sampled].sum(axis=1) / sizes[sampled].sum(axis=1))
        if n_clusters > 14:
            signs = 2 * rng.integers(2, size=(count, n_clusters)) - 1
            extreme += int(np.count_nonzero(np.abs(signs @ sums) >= threshold))
    if n_clusters <= 14:
        exact = sum(abs(np.dot(signs, sums)) >= threshold for signs in product((-1, 1), repeat=n_clusters))
        p_value = exact / (2 ** n_clusters)
    else:
        p_value = (extreme + 1) / (draws + 1)
    low, high = map(float, np.percentile(bootstrap, (2.5, 97.5)))
    return dict(n=len(differences), components=n_clusters, effect_pp=100 * effect,
                ci_low_pp=100 * low, ci_high_pp=100 * high, p_value=float(p_value))


def holm(rows):
    pvalues = sorted((r for r in rows if r["p_value"] is not None), key=lambda r: r["p_value"])
    m, previous = len(rows), 0.0
    for rank, row in enumerate(pvalues):
        previous = min(1.0, max(previous, (m - rank) * row["p_value"]))
        row["p_holm"] = previous


def paired(rows, meta, methods, settings):
    values = {(r["question_id"], r["mode"], r["method"]): r[ARE] for r in rows}
    out, primary = [], []
    for hop in ("all", "multi_hop"):
        qids = sorted(q for q, m in meta.items() if m["split"] == "HOLDOUT" and hop in cohorts(m))
        if not qids:
            continue
        ids = [meta[q]["component"] for q in qids]
        for left, right in (*PAIRS, ("EN_ORIGINAL", "A4")):
            for method in ("mean_six", *methods):
                selected = methods if method == "mean_six" else (method,)
                differences = [mean(values[q, right, m] - values[q, left, m] for m in selected) for q in qids]
                main = hop == "multi_hop" and method in MAIN and (left, right) in PAIRS
                result = dict(left=left, right=right, hop=hop, method=method, primary=main, p_holm=None,
                              **paired_effect(differences, ids, settings["seed"], settings["draws"]))
                out.append(result)
                if main:
                    primary.append(result)
    holm(primary)
    return out


def pareto(rows):
    objectives = ("mean_are", "hybrid_graph_are", "mean_latency", "peak_tree_rss_gib")
    eligible = [r for r in rows if all(r.get(k) is not None for k in objectives)]

    def point(row):
        return (row["mean_are"], row["hybrid_graph_are"], -row["mean_latency"], -row["peak_tree_rss_gib"])

    out = []
    for row in rows:
        frontier = None
        if row in eligible:
            q = point(row)
            frontier = not any(all(a >= b for a, b in zip(point(other), q, strict=True)) and point(other) != q
                               for other in eligible)
        out.append(dict(row, pareto_frontier=frontier))
    return out


def plots(folder, aggs, trans, effects, tradeoffs, methods):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = []
    modes = MODES

    def bars(name, ylabel, series):
        if not any(value is not None for _, values in series for value in values):
            return
        fig, ax = plt.subplots(figsize=(11, 4.8), layout="constrained")
        x = np.arange(len(modes))
        width = 0.8 / len(series)
        for i, (label, values) in enumerate(series):
            ax.bar(x + width * (i - (len(series) - 1) / 2), [np.nan if v is None else v for v in values],
                   width=width, label=label)
        ax.set_xticks(x, modes, rotation=28, ha="right")
        ax.set_ylabel(ylabel)
        if len(series) > 1:
            ax.legend()
        paths.extend(save_figure(folder, fig, name))

    holdout = {(r["mode"], r["hop"], r["method"]): r for r in aggs if r["split"] == "HOLDOUT"}
    by_mode = {r["mode"]: r for r in trans if r["split"] == "HOLDOUT" and r["hop"] == "all"}

    def by_retrieval(hop, method, field):
        return [holdout.get((m, hop, method), {}).get(field) for m in modes]

    def by_translation(field):
        return [by_mode.get(m, {}).get(field) for m in modes]

    bars("mean_are", "Mean ARE · held-out multi-hop", [("Mean", by_retrieval("multi_hop", "mean_six", ARE))])
    bars("architectures", "ARE · held-out multi-hop", [(m, by_retrieval("multi_hop", m, ARE)) for m in methods])
    hops = ("single_hop_specific", "multi_hop_specific", "multi_hop_abstract")
    bars("hop_strata", "Mean ARE · held-out", [(h, by_retrieval(h, "mean_six", ARE)) for h in hops])
    bars("end_to_end_latency", "Stage-sum end-to-end latency (s)",
         [(m, by_retrieval("all", m, "mean_end_to_end_stage_sum_seconds")) for m in MAIN])
    bars("validator", "Validator status · held-out",
         [(k, by_translation(k)) for k in ("accepted", "review", "failed")])
    bars("translation_success", "Translation success rate", [("PASS", by_translation("translation_success_rate"))])
    bars("false_rates", "Independently reviewed error rates",
         [(k, by_translation(k)) for k in ("false_rejection_rate", "false_acceptance_rate")])
    bars("retry", "Retry rates", [(k, by_translation(k)) for k in ("retry_rate", "retry_success_rate")])
    bars("translation_latency", "Translation latency (s)",
         [(k, by_translation(k)) for k in ("mean_latency", "p50_latency", "p95_latency")])
    eligible = [r for r in tradeoffs if r["pareto_frontier"] is not None]
    if eligible:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
        for ax, metric in zip(axes, ("mean_are", "hybrid_graph_are"), strict=True):
            for row in eligible:
                x, y = row["mean_latency"], row[metric]
                ax.scatter(x, y, s=24 * row["peak_tree_rss_gib"], marker="o" if row["pareto_frontier"] else "x")
                ax.annotate(row["mode"], (x, y), xytext=(3, 5), textcoords="offset points")
            ax.set(xlabel="Mean translation latency (s)", ylabel=metric)
        paths.extend(save_figure(folder, fig, "pareto"))
    observed = [row for row in effects if row["primary"] and row["ci_low_pp"] is not None]
    if observed:
        fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
        for i, row in enumerate(observed):
            ax.hlines(i, row["ci_low_pp"], row["ci_high_pp"])
            ax.plot(row["effect_pp"], i, "o")
        ax.set_yticks(range(len(observed)), [f'{r["left"]} → {r["right"]}  {r["method"]}' for r in observed])
        ax.axvline(0, color="grey", linestyle="--")
        ax.set_xlabel("Paired Δ ARE (pp), 95% cluster bootstrap CI")
        paths.extend(save_figure(folder, fig, "paired_effects"))
    return paths


def build_report(folder, translations, profiles, meta, checkpoints, manifest, review_csv=None):
    methods = tuple(p.method for p in profiles)
    rows = []
    for qid, mode, p in product(sorted(meta), MODES, profiles):
        row = checkpoints.get("retrieval", (qid, mode, p.method))
        if (row is None or (row["question_id"], row["mode"], row["method"], row["profile_key"])
                != (qid, mode, p.method, p.key)):
            raise ValueError(f"Сначала завершите retrieval: {qid} {mode} {p.method}")
        if not all(0 <= row[k] <= 1 for k in QUALITY) or (not row["accepted"] and any(row[k] for k in QUALITY)):
            raise ValueError(f"Метрики вне контракта: {qid} {mode} {p.method}")
        rows.append(dict(row, **meta[qid]))
    review, labels = review_material(translations, review_csv)
    similarity = {(r["question_id"], r["mode"]): r["semantic_similarity"] for r in rows}
    memory = json.loads((PUBLIC / "memory.json").read_bytes())["translation_peak_tree_rss_bytes"]
    groups = defaultdict(list)
    for (qid, mode), row in translations.items():
        info = meta[qid]
        for split, hop in product((info["split"], "ALL_DESCRIPTIVE"), cohorts(info)):
            groups[split, hop, mode].append(row)
    trans = [dict(split=s, hop=h, mode=m, **translation_metrics(group, labels, similarity, memory))
             for (s, h, m), group in sorted(groups.items())]
    aggs = retrieval_aggregates(rows, meta)
    effects = paired(rows, meta, methods, manifest["config"]["statistics"])
    principal = {(r["mode"], r["method"]): r[ARE] for r in aggs if r["split"] == "HOLDOUT" and r["hop"] == "multi_hop"}
    subset = [r for r in trans if r["split"] == "HOLDOUT" and r["hop"] == "multi_hop"]
    tradeoffs = pareto([dict(r, mean_are=principal.get((r["mode"], "mean_six")),
                            hybrid_graph_are=principal.get((r["mode"], "hybrid_graph"))) for r in subset])
    template = "expert_review_template.csv"
    if review_csv is not None and review_csv.resolve() == (folder / template).resolve():
        template = "expert_review_unlabeled.csv"
    files = {
        "retrieval_metrics.csv": aggs, "per_question_metrics.csv": rows, "translation_metrics.csv": trans,
        "paired_statistics.csv": effects, "pareto.csv": tradeoffs, template: review,
    }
    for name, data in files.items():
        write_csv(folder / name, data, REVIEW_FIELDS if name == template else None)
    atomic_bytes(folder / "translations.jsonl", jsonl_bytes([
        dict(r, en_reference_e5_cosine=similarity.get(key)) for key, r in sorted(translations.items())
    ]))
    markdown = [
        "# COMP-RET-010 · Translation Quality Finalization\n",
        "Основной разрез — отложенные multi-hop вопросы. ALL_DESCRIPTIVE включает CALIBRATION.",
        "E5 cosine сравнивает принятые английские переводы с EN Original. End-to-end latency — сумма стадий.",
        "FRR и FAR используют независимую разметку. Пропуски означают отсутствие подходящих измерений.",
        "Pareto учитывает два ARE, latency и peak RSS. Peak RSS включает консервативную атрибуцию пика сессии.",
        "\n| Конфигурация | Mean ARE | Hybrid Graph ARE | PASS | Средняя latency, с | Peak RSS, GiB | Pareto |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]

    def format_value(value, percent=False):
        return "—" if value is None else f"{value:.2%}" if percent else f"{value:.3f}"

    for row in tradeoffs:
        cells = [row["mode"], *(format_value(row[k], True) for k in ("mean_are", "hybrid_graph_are",
                                                                     "translation_success_rate")),
                 *(format_value(row[k]) for k in ("mean_latency", "peak_tree_rss_gib")),
                 {None: "—", True: "Да", False: "Нет"}[row["pareto_frontier"]]]
        markdown.append("| " + " | ".join(cells) + " |")
    markdown.extend(("", "Парные эффекты и интервалы находятся в paired_statistics.csv. Отсутствие значимого "
                         "различия не является критерием эквивалентности."))
    atomic_bytes(folder / "README.md", ("\n".join(markdown) + "\n").encode())
    figures = plots(folder, aggs, trans, effects, tradeoffs, methods)
    sources = Counter(r["origin"] for r in rows)
    generations = {a["request_id"] for r in translations.values() for a in r["attempts"] if a["source"] == "comp-ret-010"}
    save_json(folder / "report_manifest.json", dict(
        expected=manifest["expected"], actual=dict(retrieval_observations=len(rows), retrieval_by_origin=dict(sources),
                     unique_new_generations=len(generations), translation_records=len(translations),
                     independently_reviewed_candidates=len(labels)),
        review_csv_sha256=file_hash(review_csv) if review_csv is not None else None,
        files_sha256={name: file_hash(folder / name) for name in (*files, "README.md", "translations.jsonl", *figures)},
    ))
