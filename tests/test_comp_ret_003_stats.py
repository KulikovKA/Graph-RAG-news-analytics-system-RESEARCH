import json

import pytest

from scripts.comp_ret_003_stats import compare_architectures


def _dataset(documents):
    return [dict(question_id=key, document_ids=ids) for key, ids in documents.items()]


def _rows(method, view, values, metric="all_required_evidence"):
    return [dict(question_id=key, method=method, view=view, experiment="EXP-05", top=20,
                 tokens=17, packing_seconds=3.0, **{metric: value}) for key, value in values.items()]


def test_exact_mcnemar_orientation_cells_and_holm_family():
    ids = list("abcdefghijk")
    dataset = _dataset({key: [key] for key in ids})
    left = dict(zip(ids, [1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0]))
    right = dict(zip(ids, [1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1]))
    observations = _rows("a", "tokens512", left) + _rows("b", "tokens512", right)
    observations += _rows("a", "tokens4096", left) + _rows("b", "tokens4096", left)
    observations += _rows("a", "k20", left) + _rows("b", "k20", right)
    results, dependency = compare_architectures(observations, dataset, samples=300)
    decisive, identical = results

    assert decisive["view"] == "tokens512"
    assert decisive["metric"] == "all_required_evidence"
    assert (decisive["both_success"], decisive["left_only"], decisive["right_only"],
            decisive["neither_success"]) == (1, 2, 7, 1)
    assert decisive["delta"] == pytest.approx(5 / 11)
    assert decisive["p_raw"] == 2 * (1 + 9 + 36) / 512
    assert decisive["p_holm"] == 2 * decisive["p_raw"]
    assert decisive["holm_family_size"] == 2
    assert identical["p_raw"] == identical["p_holm"] == 1
    assert identical["observed_power"] is None
    assert identical["observed_required_n"] is None
    assert identical["design_required_n"] > len(ids)
    assert dependency["source_disjoint_n"] == len(ids)


def test_quantitative_intersection_bootstrap_sign_test_and_power():
    dataset = _dataset({key: [key] for key in "abcdefghij"})
    left = {key: 0.0 for key in "abcdefghi"}
    right = dict(zip("abcdefghij", [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, None, float("nan"), 1.0]))
    observations = _rows("a", "tokens2048", left, "ndcg") + _rows("b", "tokens2048", right, "ndcg")
    (result,), dependency = compare_architectures(observations, dataset)

    assert (result["left_questions"], result["right_questions"], result["paired_questions"], result["n"]) == (
        9, 10, 9, 7,
    )
    assert result["delta"] == pytest.approx(0.4)
    assert 0.2 < result["low"] < 0.4 < result["high"] < 0.6
    assert result["p_raw"] == pytest.approx(2 / 2**7, abs=0.005)
    assert result["p_holm"] == result["p_raw"]
    assert (result["p_raw"] * 10001) == pytest.approx(round(result["p_raw"] * 10001))
    assert result["observed_power"] > result["design_power"]
    assert result["observed_required_n"] < result["design_required_n"]
    assert result["source_disjoint_p_raw"] == result["p_raw"]
    assert dependency["samples"] == 10000
    assert dependency["seed"] == 20261203
    assert ([result], dependency) == compare_architectures(reversed(observations), reversed(dataset))
    json.dumps([result, dependency], allow_nan=False)


def test_sources_are_transitive_and_disjoint_sensitivity_changes_composition():
    dataset = _dataset({"a": ["first"], "b": ["first"], "c": ["second"], "d": ["other"]})
    dataset[1]["evidence_provenance"] = [dict(document_id="second")]
    observations = _rows("a", "tokens4096", dict(a=0, b=1, c=0, d=0))
    observations += _rows("b", "tokens4096", dict(a=1, b=0, c=0, d=1))
    (result,), info = compare_architectures(observations, dataset, samples=300)

    assert info["components"] == 2
    assert info["component_sizes"] == [3, 1]
    assert info["component_size_histogram"] == {1: 1, 3: 1}
    assert info["shared_documents"] == 2
    assert info["source_disjoint_question_ids"] == ["a", "c", "d"]
    assert result["source_disjoint_n"] == 3
    assert result["delta"] == 0.25
    assert result["source_disjoint_delta"] == pytest.approx(2 / 3)
    assert result["source_disjoint_p_raw"] == 0.5


def test_unavailable_metric_preserves_family_and_never_creates_false_p_values():
    dataset = _dataset({"a": ["one"], "b": ["two"]})
    observations = _rows("a", "tokens4096", dict(a=None, b=0.0), "non_llm_context_recall")
    observations += _rows("b", "tokens4096", dict(a=0.3), "non_llm_context_recall")
    observations += _rows("c", "tokens2048", dict(a=0.3), "non_llm_context_recall")
    results, _ = compare_architectures(observations, dataset, samples=10)

    assert len(results) == 6
    assert all(row["holm_family_size"] == 6 for row in results)
    assert all(row["n"] == 0 and row["delta"] is None and row["low"] is None and
               row["p_raw"] is None and row["p_holm"] is None for row in results)


def test_duplicate_checkpoint_rows_and_invalid_binary_values_are_rejected():
    dataset = _dataset({"a": ["one"]})
    left = _rows("a", "tokens4096", dict(a=0))
    right = _rows("b", "tokens4096", dict(a=0.5))

    with pytest.raises(ValueError, match="Повтор наблюдения"):
        compare_architectures(left * 2 + right, dataset, samples=10)
    with pytest.raises(ValueError, match="all_required_evidence"):
        compare_architectures(left + right, dataset, samples=10)
