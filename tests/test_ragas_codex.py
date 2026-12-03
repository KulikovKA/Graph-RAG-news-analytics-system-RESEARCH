import hashlib
from contextlib import closing
from types import SimpleNamespace

import pytest

from cgraph import corpus200_ragas as pipeline, ragas_codex as codex
from cgraph.corpus200_ragas_api import InvalidResult, Store


def source(key, text):
    return dict(document_id=key, text=text, start=0, end=len(text),
                text_sha256=hashlib.sha256(text.encode()).hexdigest())


def scenario():
    return dict(id="a" * 64, category=pipeline.CATEGORIES[1], variant="original", persona="Research Analyst",
                contexts=[source("A", "α increased to 35% after treatment."),
                          source("B", "The control group showed no change.")])


def draft():
    return dict(question="What happened after treatment and in the control group?",
                answer="The treated group reached 35%, and the control group showed no change.",
                quotes=[dict(document_id="A", quote="increased to 35% after treatment"),
                        dict(document_id="B", quote="control group showed no change")])


def review():
    return dict(reviewer="independent", blind_answer="35% with treatment and no change in controls",
                missing={"A": "treatment result", "B": "control result"},
                english=True, grounded=True, equivalent=True, duplicate=False)


def test_candidate_offsets_and_distinct_source_review():
    row = codex.candidate(scenario(), draft())
    assert row["evidence"][0]["start"] == 2
    with pytest.raises(InvalidResult, match="missing_source_evidence"):
        codex.candidate(scenario(), dict(draft(), quotes=draft()["quotes"][:1]))
    with pytest.raises(InvalidResult, match="source_necessity"):
        codex.check_review(dict(review(), missing={"A": "treatment result"}), row, [])
    with pytest.raises(ValueError, match="E5"):
        codex.check_review(review(), row, [(0.96, "prior", "Other question?")])
    codex.check_review(review(), row, [])


def test_atomic_checkpoint_and_blind_material(tmp_path):
    item = scenario()
    key = item["id"]
    row = codex.candidate(item, draft())
    batch = dict(id="0001", scenarios=[item], author="Codex", draft_sha256="hash",
                 prepared={key: dict(row=row, neighbors=[])})
    manifest = dict(baseline={category: dict(original=0, paraphrase=0) for category in pipeline.CATEGORIES},
                    dataset="Corpus200", graph_sha256="hash")
    codex.materials(tmp_path, batch)
    blind = codex.read(tmp_path / "0001-blind.json")
    assert list(blind[0]) == ["category", "contexts", "id", "question"]
    assert row["reference_answer"] not in str(blind)
    path = tmp_path / "state.sqlite3"
    with closing(Store(path)) as store:
        store.put("codex_batch", batch["id"], batch)
        with pytest.raises(ValueError, match="решение"):
            codex.accept(store, batch, {}, manifest, item["contexts"])
        assert store.count("question") == 0
        codex.accept(store, batch, {key: review()}, manifest, item["contexts"])
    with closing(Store(path)) as store:
        assert store.rows("question") == [row]
        assert store.get("codex_batch", batch["id"])["done"]
        assert store.get("candidate", key)["reason"] == "accepted"
        with pytest.raises(ValueError, match="повторный вопрос"):
            codex.accept(store, batch, {key: review()}, manifest, item["contexts"])
        assert store.count("question") == 1


def test_next_batch_combines_cells_without_exceeding_remaining_quota(tmp_path, monkeypatch):
    def originals(output, category, config, processed):
        return (dict(id=f"{category}-{i}", category=category) for i in range(20))

    monkeypatch.setattr(codex, "original_scenarios", originals)
    baseline = {category: dict(original=0, paraphrase=0) for category in pipeline.CATEGORIES}
    counts = {category: dict(original=pair[0] - 4, paraphrase=0) for category, pair in codex.PILOT.items()}
    args = SimpleNamespace(output=tmp_path, size=10, category=None)
    with closing(Store(tmp_path / "run.sqlite3")) as store:
        batch = codex.next_batch(args, store, None, dict(baseline=baseline), counts, False)
        assert [row["category"] for row in batch["scenarios"]] == [
            pipeline.CATEGORIES[0]] * 4 + [pipeline.CATEGORIES[1]] * 4 + [pipeline.CATEGORIES[2]] * 2


def test_retarget_keeps_oldest_original_and_archives_its_excluded_peers():
    category = pipeline.CATEGORIES[1]
    original = codex.candidate(scenario(), draft())
    later = dict(original, question_id="q-later")
    preserved = pipeline.rewrite_row(original, "How did treatment and control outcomes differ?")
    excluded = pipeline.rewrite_row(later, "How did the control compare with treatment?")
    provenance = {later["question_id"]: dict(batch_id="0002"),
                  original["question_id"]: dict(batch_id="0001")}
    overflow = codex.quota_selection([later, excluded, original, preserved], provenance,
                                     {category: dict(original=1, paraphrase=1)})
    reasons = {item["question"]["question_id"]: item["reason"] for item in overflow}
    assert reasons == {later["question_id"]: "quota", excluded["question_id"]: "parent_outside_quota"}
    assert overflow[0]["provenance"] == provenance[later["question_id"]]


def test_target_sizes():
    assert codex.protocol_targets("Corpus200") == {
        "single_hop_specific": {"original": 53, "paraphrase": 22},
        "multi_hop_specific": {"original": 84, "paraphrase": 36},
        "multi_hop_abstract": {"original": 73, "paraphrase": 32},
    }
    for dataset in codex.ragas_corpus.DATASETS[1:]:
        targets = codex.protocol_targets(dataset)
        assert [sum(cell.values()) for cell in targets.values()] == [125, 200, 175]
        assert sum(cell["original"] for cell in targets.values()) == 350
