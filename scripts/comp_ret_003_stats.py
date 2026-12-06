"""Парная статистика и проверка зависимости по источникам для EXP-06."""

from collections import Counter, defaultdict
from itertools import combinations
from math import comb, erfc, sqrt
from statistics import NormalDist

import numpy as np


ALPHA = 0.05
TARGET_POWER = 0.8
DESIGN_DELTA = 0.05
Z_CRITICAL = NormalDist().inv_cdf(1 - ALPHA / 2)
BINARY_METRIC = "all_required_evidence"
QUALITY_METRICS = {
    "all_required", BINARY_METRIC, "evidence_recall", "f1", "hit_rate",
    "id_based_context_precision", "id_based_context_recall", "map", "mrr", "ndcg",
    "non_llm_context_precision_with_reference", "non_llm_context_recall", "precision", "recall",
}


def _is_metric(name):
    return name in QUALITY_METRICS or (
        name.startswith("evidence_step_") and name.removeprefix("evidence_step_").isdigit()
    )


def _source_dependence(dataset, question_ids):
    sources = {}
    for row in dataset:
        question_id = row["question_id"]
        if question_id not in question_ids:
            continue
        if question_id in sources:
            raise ValueError(f"Повтор вопроса в датасете: {question_id}")
        sources[question_id] = set(row["document_ids"]) | {
            span["document_id"] for span in row.get("evidence_provenance", ())
        }
    if sources.keys() != question_ids:
        raise ValueError(f"Отсутствуют вопросы в датасете: {sorted(question_ids - sources.keys())}")

    by_document = defaultdict(list)
    disjoint, used_documents = [], set()
    for question_id, documents in sorted(sources.items()):
        if not documents:
            raise ValueError(f"У вопроса нет идентификаторов источников: {question_id}")
        for document in documents:
            by_document[document].append(question_id)
        if used_documents.isdisjoint(documents):
            disjoint.append(question_id)
            used_documents.update(documents)

    component_sizes, visited_questions, visited_documents = [], set(), set()
    for question_id in sorted(sources):
        if question_id in visited_questions:
            continue
        pending, size = [question_id], 0
        while pending:
            current = pending.pop()
            if current in visited_questions:
                continue
            visited_questions.add(current)
            size += 1
            for document in sources[current] - visited_documents:
                pending.extend(by_document[document])
                visited_documents.add(document)
        component_sizes.append(size)

    return set(disjoint), {
        "questions": len(sources),
        "source_documents": len(by_document),
        "shared_documents": sum(len(ids) > 1 for ids in by_document.values()),
        "components": len(component_sizes),
        "component_sizes": sorted(component_sizes, reverse=True),
        "component_size_histogram": dict(sorted(Counter(component_sizes).items())),
        "questions_in_shared_components": sum(size for size in component_sizes if size > 1),
        "source_disjoint_n": len(disjoint),
        "source_disjoint_question_ids": disjoint,
        "source_disjoint_strategy": "greedy_sorted_question_id_all_gold_documents",
        "note": (
            "Общие эталонные документы могут связывать вопросы. Подвыборка без общих источников "
            "меняет состав вопросов и не подтверждает независимость полного набора. Её p-value "
            "даны без поправки Холма."
        ),
    }


def _mcnemar(left, right):
    if not (np.isin(left, (0, 1)).all() and np.isin(right, (0, 1)).all()):
        raise ValueError(f"{BINARY_METRIC} должен принимать значения 0 и 1")
    left_only = int(np.count_nonzero(left > right))
    right_only = int(np.count_nonzero(right > left))
    discordant = left_only + right_only
    lower_tail = sum(comb(discordant, k) for k in range(min(left_only, right_only) + 1))
    return dict(
        both_success=int(np.count_nonzero((left == 1) & (right == 1))),
        left_only=left_only, right_only=right_only,
        neither_success=int(np.count_nonzero((left == 0) & (right == 0))),
        p_raw=min(1.0, 2 * lower_tail / (1 << discordant)) if len(left) else None,
    )


def _normal_power(n, delta, null_sd, alternative_sd):
    threshold = Z_CRITICAL * null_sd
    location = delta * sqrt(n)
    if alternative_sd == 0:
        return float(location > threshold)
    scale = sqrt(2) * alternative_sd
    return (erfc((threshold - location) / scale) + erfc((threshold + location) / scale)) / 2


def _power_scenario(n, delta, null_sd, alternative_sd, minimum):
    if null_sd == 0 or n < minimum:
        return None, None
    power = _normal_power(n, delta, null_sd, alternative_sd)
    if delta == 0:
        return power, None

    lo, hi = minimum - 1, minimum
    while _normal_power(hi, delta, null_sd, alternative_sd) < TARGET_POWER:
        hi *= 2
    while hi - lo > 1:
        middle = (hi + lo) // 2
        if _normal_power(middle, delta, null_sd, alternative_sd) >= TARGET_POWER:
            hi = middle
        else:
            lo = middle
    return power, hi


def _power_estimates(deltas, cells):
    n = len(deltas)
    delta = abs(float(deltas.mean())) if n else None
    discordance = design_discordance = None
    if cells is not None and n:
        discordance = (cells["left_only"] + cells["right_only"]) / n
        design_discordance = max(discordance, DESIGN_DELTA)
        observed_args = sqrt(discordance), sqrt(max(0.0, discordance - delta**2)), 1
        design_args = sqrt(design_discordance), sqrt(design_discordance - DESIGN_DELTA**2), 1
    else:
        sd = float(deltas.std(ddof=1)) if n >= 2 else 0.0
        observed_args = design_args = (sd, sd, 2)
    observed_power, observed_n = _power_scenario(n, delta, *observed_args)
    design_power, design_n = _power_scenario(n, DESIGN_DELTA, *design_args)
    return dict(
        observed_abs_delta=delta, observed_discordance=discordance,
        observed_power=observed_power, observed_required_n=observed_n,
        design_abs_delta=DESIGN_DELTA, design_discordance=design_discordance,
        design_power=design_power, design_required_n=design_n,
    )


def _resample(groups, samples, seed):
    for n, items in sorted(groups.items()):
        bootstrap_rng, sign_rng = map(np.random.default_rng, np.random.SeedSequence([seed, n]).spawn(2))
        weights = bootstrap_rng.multinomial(n, np.full(n, 1 / n), size=samples).astype(float)
        # Один набор весов и знаков на размер выборки используется для всех сравнений.
        signs = sign_rng.integers(0, 2, size=(samples, n), dtype=np.int8).astype(float)
        signs *= 2
        signs -= 1
        for start in range(0, len(items), 128):
            batch = items[start:start + 128]
            matrix = np.column_stack([deltas for _, _, deltas, _ in batch])
            low, high = np.percentile(weights @ matrix / n, (2.5, 97.5), axis=0)
            for column, (row, prefix, _, _) in enumerate(batch):
                row[prefix + "low"], row[prefix + "high"] = float(low[column]), float(high[column])

            quantitative = [column for column, (_, _, _, binary) in enumerate(batch) if not binary]
            if quantitative:
                differences = matrix[:, quantitative]
                threshold = np.abs(differences.sum(axis=0))
                randomized = np.abs(signs @ differences)
                # Учитываем округление сумм при перестановках, совпадающих с наблюдением.
                tolerance = np.finfo(float).eps * n * np.abs(differences).sum(axis=0)
                extremes = (randomized >= threshold - tolerance).sum(axis=0)
                for column, count in zip(quantitative, extremes):
                    row, prefix, _, _ = batch[column]
                    row[prefix + "p_raw"] = (int(count) + 1) / (samples + 1)


def _adjust_holm(rows):
    by_metric = defaultdict(list)
    for row in rows:
        by_metric[row["metric"]].append(row)
    for family in by_metric.values():
        for row in family:
            row["p_holm"] = None
            row["holm_family_size"] = len(family)
        available = sorted((row for row in family if row["p_raw"] is not None), key=lambda row: row["p_raw"])
        running_max = 0.0
        for rank, row in enumerate(available):
            running_max = max(running_max, row["p_raw"] * (len(family) - rank))
            row["p_holm"] = min(1.0, running_max)


def _paired_arrays(left, right, question_ids, metric):
    paired = [
        (question_id, left[question_id].get(metric), right[question_id].get(metric))
        for question_id in question_ids
    ]
    paired = [(question_id, a, b) for question_id, a, b in paired if a is not None and b is not None]
    values = np.asarray([(a, b) for _, a, b in paired], dtype=float).reshape(-1, 2)
    valid = np.isfinite(values).all(axis=1)
    return [question_id for (question_id, _, _), keep in zip(paired, valid) if keep], values[valid]


def _summarize_pair(row, prefix, values, resampling, binary):
    n = len(values)
    left, right = values.T
    deltas = right - left
    row.update({prefix + key: value for key, value in dict(
        n=n, left_mean=float(left.mean()) if n else None, right_mean=float(right.mean()) if n else None,
        delta=float(deltas.mean()) if n else None, low=None, high=None, p_raw=None,
    ).items()})
    cells = _mcnemar(left, right) if binary else None
    if cells is not None:
        row.update({prefix + key: value for key, value in cells.items()})
    if n:
        resampling[n].append((row, prefix, deltas, binary))
    return deltas, cells


def compare_architectures(observations, dataset, *, samples=10000, seed=20261203):
    """Сопоставить строки архитектур по ID и бюджету. Разность равна правой минус левая."""
    if samples < 1:
        raise ValueError("Число повторов должно быть положительным")

    by_view = defaultdict(lambda: defaultdict(dict))
    metrics = set()
    methods, observed_ids = set(), set()
    for row in observations:
        view = row["view"]
        if not (view.startswith("tokens") and view.removeprefix("tokens").isdigit()):
            continue
        method, question_id = row["method"], row["question_id"]
        questions = by_view[view][method]
        if question_id in questions:
            raise ValueError(f"Повтор наблюдения: {view}, {method}, {question_id}")
        questions[question_id] = row
        observed_ids.add(question_id)
        methods.add(method)
        metrics.update(name for name in row if _is_metric(name))

    disjoint_ids, dependency = _source_dependence(dataset, observed_ids)
    dependency.update(
        samples=samples, seed=seed, alpha=ALPHA, target_power=TARGET_POWER, design_abs_delta=DESIGN_DELTA,
        interval_method="paired_percentile_bootstrap_95",
        quantitative_test="two_sided_sign_permutation_absolute_mean_plus_one",
        holm_family="all_method_pairs_and_token_budgets_for_each_metric",
        power_method=(
            "Двустороннее нормальное приближение для будущего независимого набора при alpha 0,05 "
            "без поправки Холма, по модулю наблюдаемой разности и проектной разности 0,05. "
            "Для долей дисперсия парной разности под H0 равна доле несогласованных пар q, "
            "под H1 равна q − delta². В проектном сценарии q = max(q наблюдаемое, 0,05). "
            "Для количественных метрик используется выборочная дисперсия парных разностей. "
            "При нулевой оценке дисперсии под H0 сценарий не определён. "
            "Требуемый n — минимальное целое число пар для мощности 80%."
        ),
    )
    rows, resampling = [], defaultdict(list)
    for view, by_method in sorted(by_view.items(), key=lambda item: int(item[0].removeprefix("tokens"))):
        for left, right in combinations(sorted(methods), 2):
            left_rows, right_rows = by_method.get(left, {}), by_method.get(right, {})
            common = sorted(left_rows.keys() & right_rows.keys())
            for metric in sorted(metrics):
                ids, values = _paired_arrays(left_rows, right_rows, common, metric)
                subset = np.fromiter((question_id in disjoint_ids for question_id in ids), dtype=bool, count=len(ids))
                binary = metric == BINARY_METRIC
                row = dict(
                    left=left, right=right, view=view, metric=metric,
                    left_questions=len(left_rows), right_questions=len(right_rows), paired_questions=len(common),
                    test="mcnemar_exact" if binary else "paired_sign_permutation",
                )
                deltas, cells = _summarize_pair(row, "", values, resampling, binary)
                row.update(_power_estimates(deltas, cells))
                _summarize_pair(row, "source_disjoint_", values[subset], resampling, binary)
                rows.append(row)

    _resample(resampling, samples, seed)
    _adjust_holm(rows)
    return rows, dependency
