"""Метрики допуска, парные оценки и графики COMP-RET-010B."""

from collections import Counter, defaultdict
from itertools import product
import json
from statistics import mean

import numpy as np

from calibration import comp_ret_010_protocol as p
from calibration import comp_ret_010_report as previous
from calibration.comp_ret_010_retrieval import QUALITY
from calibration.comp_ret_010b_archive import MODES
from calibration.comp_ret_010b_audit import audit, candidate_id, load_labels, packets, sets_for
from calibration.ofat_report import atomic_bytes, save_figure, save_json, sealed, write_csv
from calibration.translation_study.runner import jsonl_bytes


ARE = previous.ARE
ENDPOINTS = ("mean_six", "hybrid_graph")
PAIRS = (("P0", "P1"), ("P1", "P2"), ("P2", "P3"), ("P0", "P3"),
         ("P0", "P4"), ("P2", "P5"), ("P0", "P5"))
RISK = {
    "P0": "Решение полагается на V1 и наследует его пропуски научных ошибок.",
    "P1": "Блокируются FAIL и REVIEW, включая пригодные кандидаты среди предупреждений.",
    "P2": "REVIEW допускается, поэтому часть неоднозначных научных ошибок может пройти.",
    "P3": "Повтор исправимого FAIL может завершиться допуском с предупреждением.",
    "P4": "Предупреждения V2 описывают риски. Допуск определяется V1.",
    "P5": "Улучшение статуса после повтора не гарантирует научную эквивалентность.",
    "P6": "Исправленная диагностика сохраняет решения V1 и наследует пропуски V1.",
}


def quantile(values, q):
    observed = [value for value in values if value is not None]
    return float(np.percentile(observed, q)) if observed else None


def policy_summary(rows, questions, labels, archived_ram):
    n = len(rows)
    if not n:
        raise ValueError("Пустая ячейка оценки допуска")
    statuses = Counter(r["validation"]["status"] for r in rows)
    decisions = Counter(r["admission"]["action"] for r in rows)
    retried = [r for r in rows if len(r["attempts"]) > 1]
    from calibration.comp_ret_010b_policy import RANK

    improved = [r for r in retried if RANK[r["attempts"][-1]["validation"]["status"]]
                > RANK[r["attempts"][0]["validation"]["status"]]]
    accepted = decisions["ALLOW"] + decisions["ALLOW_WITH_WARNINGS"]
    stats = dict(n=n, validator_pass_rate=statuses["PASS"] / n, validator_review_rate=statuses["REVIEW"] / n,
                 validator_fail_rate=statuses["FAIL"] / n, admission_rate=accepted / n,
                 allow_rate=decisions["ALLOW"] / n, warnings_rate=decisions["ALLOW_WITH_WARNINGS"] / n,
                 block_rate=decisions["BLOCK"] / n, retry_rate=len(retried) / n,
                 retry_success_rate=previous.fraction(len(improved), len(retried)),
                 retry_final_admitted_rate=previous.fraction(sum(r["translated_en"] is not None for r in retried), len(retried)),
                 retry_pass_rate=previous.fraction(sum(r["attempts"][-1]["validation"]["status"] == "PASS"
                                                       for r in retried), len(retried)))
    for metric, field in (("terminology", "terminology_preservation"), ("numeric", "numeric_preservation")):
        observed = [r["validation"]["checks"].get(metric) for r in rows]
        stats[field] = previous.average(observed)
        stats[field + "_n"] = sum(x is not None for x in observed)
    for field in ("api_seconds", "validation_seconds", "admission_seconds", "retry_overhead_seconds"):
        observed = [r[field] for r in rows]
        stats.update({f"{field}_mean": previous.average(observed), f"{field}_p50": quantile(observed, 50),
                      f"{field}_p95": quantile(observed, 95), f"{field}_n": sum(x is not None for x in observed)})
    reviewed = defaultdict(list)
    sources = Counter()
    retry_tokens = 0
    known_retry_tokens = True
    new = set()
    ram = []
    for row in rows:
        qid = row["question_id"]
        picked = row["attempts"][row["selected_attempt"]]
        label = labels.get(candidate_id(questions[qid], picked["raw_translation"]))
        if label in ("ACCEPTABLE", "UNACCEPTABLE"):
            reviewed[label].append(row["translated_en"] is not None)
        for i, attempt in enumerate(row["attempts"]):
            sources[attempt["source"]] += 1
            if attempt["source"] == "comp-ret-010b":
                new.add(attempt["request_id"])
            if attempt["source"] == "comp-ret-009" and archived_ram is not None:
                ram.append(archived_ram)
            if attempt.get("peak_rss_bytes") is not None:
                ram.append(attempt["peak_rss_bytes"])
            if i:
                counts = [attempt.get("input_tokens"), attempt.get("output_tokens")]
                if all(value is not None for value in counts):
                    retry_tokens += sum(counts)
                else:
                    known_retry_tokens = False
    good, bad = reviewed["ACCEPTABLE"], reviewed["UNACCEPTABLE"]
    return dict(stats, false_rejection_rate=previous.fraction(good.count(False), len(good)),
                false_acceptance_rate=previous.fraction(bad.count(True), len(bad)),
                independently_acceptable=len(good), independently_unacceptable=len(bad),
                peak_tree_rss_gib=max(ram) / 1024**3 if ram else None,
                retry_tokens=retry_tokens if known_retry_tokens else None,
                translation_attempt_sources=dict(sources), unique_new_generations=len(new))


def paired(rows, meta, methods, settings):
    values = {(r["question_id"], r["mode"], r["method"]): r[ARE] for r in rows}
    out, primary = [], []
    for split, hop in (("HOLDOUT", "multi_hop"), ("HOLDOUT", "all"), ("CALIBRATION", "all"),
                       ("ALL_DESCRIPTIVE", "multi_hop"), ("ALL_DESCRIPTIVE", "all")):
        qids = sorted(q for q, info in meta.items() if (split, hop) in sets_for(info))
        if not qids:
            continue
        ids = [meta[q]["component"] for q in qids]
        for left, right in PAIRS:
            for method in ("mean_six", *methods):
                selected = methods if method == "mean_six" else (method,)
                deltas = [mean(values[q, right, m] - values[q, left, m] for m in selected) for q in qids]
                main = (split, hop) == ("HOLDOUT", "multi_hop") and method in ENDPOINTS
                row = dict(split=split, hop=hop, left=left, right=right, method=method, primary=main, p_holm=None,
                           **previous.paired_effect(deltas, ids, settings["seed"], settings["draws"]))
                out.append(row)
                if main:
                    primary.append(row)
    previous.holm(primary)
    return out


def contribution(rows):
    observed = {(row["question_id"], row["mode"], row["method"]): row for row in rows}
    totals = defaultdict(Counter)
    for row in rows:
        qid, mode, method = row["question_id"], row["mode"], row["method"]
        for baseline in ("P0", "P1"):
            prior = observed[qid, baseline, method]
            for (split, hop), profile in product(sets_for(row), (method, "mean_six")):
                count = totals[split, hop, profile, baseline, mode]
                count["n"] += 1
                count["delta"] += row[ARE] - prior[ARE]
                if row["accepted"] and not prior["accepted"]:
                    count["newly_admitted"] += 1
                    count["admission_gain"] += row[ARE]
                elif not row["accepted"] and prior["accepted"]:
                    count["newly_blocked"] += 1
                    count["block_loss"] -= prior[ARE]
                elif row["accepted"] and prior["accepted"]:
                    count["within_admitted_delta"] += row[ARE] - prior[ARE]
    return [
        dict(split=s, hop=h, method=m, baseline=b, mode=mode, n=counts["n"], newly_admitted=counts["newly_admitted"],
             newly_blocked=counts["newly_blocked"], **{f"{k}_pp": 100 * counts[k] / counts["n"]
                                                       for k in ("delta", "admission_gain", "block_loss", "within_admitted_delta")})
        for (s, h, m, b, mode), counts in sorted(totals.items())
    ]


def pareto(rows):
    maximize = ("mean_are", "hybrid_graph_are")
    minimize = ("api_seconds_mean", "peak_tree_rss_gib", "block_rate", "retry_overhead_seconds_mean")
    points = {}
    for row in rows:
        if all(row[k] is not None for k in (*maximize, *minimize)):
            points[row["mode"]] = tuple(row[k] for k in maximize) + tuple(-row[k] for k in minimize)

    def frontier(mode):
        x = points.get(mode)
        return None if x is None else not any(
            other != x and all(a >= b for a, b in zip(other, x, strict=True)) for other in points.values())

    return [dict(row, pareto_frontier=frontier(row["mode"])) for row in rows]


def plots(folder, metrics, translation, transitions, rules, contributions, effects, tradeoffs, methods):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = []

    def save(figure, name):
        output.extend(save_figure(folder, figure, name))

    def bars(name, y, series):
        if not any(value is not None for _, values in series for value in values):
            return
        fig, ax = plt.subplots(figsize=(10, 4.8), layout="constrained")
        x, width = np.arange(len(MODES)), 0.8 / len(series)
        for i, (label, values) in enumerate(series):
            ax.bar(x + width * (i - (len(series) - 1) / 2),
                   [np.nan if v is None else v for v in values], width=width, label=label)
        ax.set_xticks(x, MODES)
        ax.set_ylabel(y)
        if len(series) > 1:
            ax.legend()
        save(fig, name)

    heldout = {(r["mode"], r["hop"], r["method"]): r for r in metrics if r["split"] == "HOLDOUT"}
    trans = {r["mode"]: r for r in translation if r["split"] == "HOLDOUT" and r["hop"] == "multi_hop"}

    def ret(hop, method):
        return [heldout.get((m, hop, method), {}).get(ARE) for m in MODES]

    def tx(fields):
        return [(field, [trans.get(mode, {}).get(field) for mode in MODES]) for field in fields]

    bars("mean_are", "Mean ARE · held-out multi-hop", [("Mean", ret("multi_hop", "mean_six"))])
    bars("hybrid_graph_are", "Hybrid Graph ARE · held-out multi-hop", [("Hybrid Graph", ret("multi_hop", "hybrid_graph"))])
    bars("architectures", "ARE · held-out multi-hop", [(m, ret("multi_hop", m)) for m in methods])
    bars("hop_strata", "Mean ARE · held-out", [(h, ret(h, "mean_six"))
         for h in ("single_hop_specific", "multi_hop_specific", "multi_hop_abstract")])
    bars("validator_status", "Share of queries", tx(("validator_pass_rate", "validator_review_rate", "validator_fail_rate")))
    bars("admission", "Share of queries", tx(("allow_rate", "warnings_rate", "block_rate")))
    bars("retry", "Retry rates", tx(("retry_rate", "retry_success_rate")))
    bars("translation_latency", "Translation time (s)", tx(("api_seconds_mean", "api_seconds_p50", "api_seconds_p95")))
    bars("validation_latency", "Measured time (s)", tx(("validation_seconds_mean", "admission_seconds_mean")))
    bars("false_rates", "Independently reviewed error rates", tx(("false_rejection_rate", "false_acceptance_rate")))
    c = {r["mode"]: r for r in contributions if (r["split"], r["hop"], r["method"], r["baseline"])
         == ("HOLDOUT", "multi_hop", "mean_six", "P1")}
    bars("admission_contribution", "Δ ARE vs P1 (pp)", [(k, [c.get(m, {}).get(k) for m in MODES])
         for k in ("admission_gain_pp", "block_loss_pp", "within_admitted_delta_pp")])
    src, dst = ("PASS", "FAIL"), ("PASS", "REVIEW", "FAIL")
    hits = {(r["before"], r["after"]): r["n"] for r in transitions
            if (r["split"], r["hop"], r["comparison"]) == ("HOLDOUT", "multi_hop", "V1_TO_V2")}
    if hits:
        fig, ax = plt.subplots(figsize=(6, 3.8), layout="constrained")
        mat = [[hits.get((a, b), 0) for b in dst] for a in src]
        ax.imshow(mat, cmap="Blues")
        for i, row in enumerate(mat):
            for j, count in enumerate(row):
                ax.text(j, i, count, ha="center", va="center", color="white" if count > max(hits.values()) / 2 else "black")
        ax.set(xticks=range(3), xticklabels=dst, yticks=range(2), yticklabels=src, xlabel="V2", ylabel="V1")
        save(fig, "v1_v2_transitions")
    frequencies = [r for r in rules if (r["split"], r["hop"]) == ("HOLDOUT", "multi_hop")]
    if frequencies:
        fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
        ax.barh([r["rule"] for r in frequencies], [r["fired"] for r in frequencies])
        ax.set_xlabel("Questions flagged in historical V2")
        save(fig, "rule_frequencies")
    eligible = [r for r in tradeoffs if r["pareto_frontier"] is not None]
    if eligible:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), layout="constrained")
        for ax, metric in zip(axes, ("mean_are", "hybrid_graph_are"), strict=True):
            for row in eligible:
                x, y = row["api_seconds_mean"], row[metric]
                ax.scatter(x, y, s=22 * row["peak_tree_rss_gib"], marker="o" if row["pareto_frontier"] else "x")
                ax.annotate(row["mode"], (x, y), xytext=(3, 5), textcoords="offset points")
            ax.set(xlabel="Mean translation latency (s)", ylabel=metric)
        save(fig, "pareto")
    shown = [r for r in effects if r["primary"] and r["ci_low_pp"] is not None]
    if shown:
        fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
        for i, row in enumerate(shown):
            ax.hlines(i, row["ci_low_pp"], row["ci_high_pp"])
            ax.plot(row["effect_pp"], i, "o")
        ax.set_yticks(range(len(shown)), [f'{r["left"]} → {r["right"]}  {r["method"]}' for r in shown])
        ax.axvline(0, color="grey", linestyle="--")
        ax.set_xlabel("Paired Δ ARE (pp), 95% component bootstrap CI")
        save(fig, "paired_effects")
    return output


def build_report(folder, archive, store, policies, manifest, label_paths):
    rows = []
    for qid, mode, profile in product(sorted(archive.meta), MODES, archive.profiles):
        row = store.get("retrieval", (qid, mode, profile.method))
        text = policies[qid, mode]["translated_en"]
        if (row is None or row["profile_key"] != profile.key or row["accepted"] != (text is not None)
                or row["retrieval_input_sha256"] != (p.digest(text) if text is not None else None)
                or any(not 0 <= row[k] <= 1 for k in QUALITY)
                or (text is None and any(row[k] for k in QUALITY))):
            raise ValueError(f"Сначала завершите retrieval: {qid}, {mode}, {profile.method}")
        rows.append(dict(row, **archive.meta[qid]))
    materials, packet_counts = packets(archive)
    labels = load_labels(label_paths, materials)
    question = {q["question_id"]: q["question_ru"] for q in archive.pairs}
    ram = json.loads((p.PUBLIC / "memory.json").read_bytes())["translation_peak_tree_rss_bytes"][p.SMALL]
    grouped = defaultdict(list)
    rules = Counter()
    retry_transitions = Counter()
    for (qid, mode), row in policies.items():
        for split, hop in sets_for(archive.meta[qid]):
            grouped[split, hop, mode].append(row)
            for rule in {x["rule"] for x in row["validation"]["issues"]}:
                rules[split, hop, mode, rule] += 1
            if len(row["attempts"]) == 2:
                before, after = [item["validation"]["status"] for item in row["attempts"]]
                retry_transitions[split, hop, mode, before, after, row["validation"]["status"]] += 1
    translation = [dict(split=s, hop=h, mode=m, **policy_summary(data, question, labels, ram))
                   for (s, h, m), data in sorted(grouped.items())]
    metrics = previous.retrieval_aggregates(rows, archive.meta)
    for row in metrics:
        row["are_conditional_on_admitted"] = row.pop("are_conditional_on_accepted")
    methods = tuple(f.method for f in archive.profiles)
    effects = paired(rows, archive.meta, methods, manifest["statistics"])
    contributors = contribution(rows)
    historical_transitions, historical_rules, cooccurrence = audit(archive)
    principal = {(r["mode"], r["method"]): r[ARE] for r in metrics if (r["split"], r["hop"]) == ("HOLDOUT", "multi_hop")}
    tradeoffs = pareto([dict(r, mean_are=principal.get((r["mode"], "mean_six")),
                            hybrid_graph_are=principal.get((r["mode"], "hybrid_graph")))
                        for r in translation if (r["split"], r["hop"]) == ("HOLDOUT", "multi_hop")])
    tables = {
        "retrieval_metrics.csv": metrics, "per_question_metrics.csv": rows, "admission_metrics.csv": translation,
        "paired_statistics.csv": effects, "admission_contribution.csv": contributors, "pareto.csv": tradeoffs,
        "validator_transitions.csv": historical_transitions, "historical_rule_frequencies.csv": historical_rules,
        "historical_rule_cooccurrence.csv": cooccurrence,
        "historical_controls.csv": archive.historical_controls,
        "policy_rules.csv": [dict(split=s, hop=h, mode=m, rule=r, n=n) for (s, h, m, r), n in sorted(rules.items())],
        "retry_transitions.csv": [dict(split=s, hop=h, mode=m, before=a, retry=b, selected=c, n=n)
                                  for (s, h, m, a, b, c), n in sorted(retry_transitions.items())],
    }
    for name, data in tables.items():
        write_csv(folder / name, data)
    atomic_bytes(folder / "policies.jsonl", jsonl_bytes([row for _, row in sorted(policies.items())]))
    actual = dict(retrieval_observations=len(rows), retrieval_by_origin=dict(Counter(r["origin"] for r in rows)),
                  unique_new_evaluations=len(list((store.path / "search").glob("*.json"))),
                  unique_new_generations=len(list((store.path / "generation").glob("*.json"))),
                  independently_reviewed_candidates=len(labels), expert_packet_counts=packet_counts)
    memory = folder / "memory.json"
    retrieval_memory = sealed(memory) if memory.is_file() else {}
    save_json(folder / "summary.json", dict(actual=actual, heldout_multi_hop=tradeoffs, risk=RISK,
                                             measured_retrieval_peak_rss_bytes=retrieval_memory))
    lines = ["# COMP-RET-010B · Validation Policy Finalization", "",
             "Основной разрез — 91 multi-hop вопрос ретроспективного HOLDOUT. Метрики включают блокировки.",
             "Время перевода содержит архивные и новые замеры. Время решения и доступное время валидации измеряются "
             "отдельно. Сквозная latency представлена суммой доступных стадий с покрытием.",
             "FRR/FAR используют только независимые оценки. Отсутствие значимого различия не доказывает эквивалентность.",
             "", "| Политика | Mean ARE | Hybrid Graph ARE | PASS | Допуск | Блок | Retry | Pareto |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for row in tradeoffs:
        cells = [row["mode"], *(f"{row[k]:.2%}" for k in ("mean_are", "hybrid_graph_are", "validator_pass_rate",
                                                        "admission_rate", "block_rate", "retry_rate")),
                 {True: "Да", False: "Нет", None: "—"}[row["pareto_frontier"]]]
        lines.append("| " + " | ".join(cells) + " |")
    historical = {(row["mode"], row["method"]): float(row[ARE]) for row in archive.historical_controls
                  if (row["split"], row["hop"]) == ("HOLDOUT", "multi_hop")}
    if historical:
        lines.extend(["", "Архив COMP-RET-010 на этом же разрезе, Mean ARE / Hybrid Graph ARE.", ""])
        for mode, name in ((p.LARGE_V1, "7B Q4 + V1"), (p.core.EN, "EN Original")):
            lines.append(f"- {name}. {historical[mode, 'mean_six']:.2%} / {historical[mode, 'hybrid_graph']:.2%}.")
    lines.extend(["", "## Риски допуска", ""])
    lines.extend(f"- {mode}. {risk}" for mode, risk in RISK.items())
    lines.extend(["", "При отсутствии практического преимущества используйте P0 или P4 как исходную конфигурацию. "
                  "Окончательный выбор учитывает независимую оценку и стоимость дополнительных попыток."])
    atomic_bytes(folder / "README.md", ("\n".join(lines) + "\n").encode())
    figures = plots(folder, metrics, translation, historical_transitions, historical_rules,
                    contributors, effects, tradeoffs, methods)
    files = (*tables, "policies.jsonl", "summary.json", "README.md", *figures,
             *(("memory.json",) if retrieval_memory else ()))
    save_json(folder / "report_manifest.json", dict(expected=manifest["expected"], actual=actual,
              review_sources_sha256=[p.file_hash(path) for path in label_paths],
              files_sha256={name: p.file_hash(folder / name) for name in files}))
