from contextlib import closing

import numpy as np
import pytest

from cgraph import corpus200_hop_extension as extension


@pytest.fixture
def sources():
    return {key: dict(document_id=key, text=text, text_sha256=extension.sha256(text.encode()).hexdigest(),
                     title=key, source_url="https://example.test/" + key, doi=None, license=None)
            for key, text in {"a": "Ω. The morning route uses Cedar Bridge.",
                              "b": "Cedar Bridge is closed on Sundays."}.items()}


def draft():
    return dict(question_id="x-c200-fixture", question_type="multi_hop_specific",
                question="Can the morning route run on Sundays?", reference_answer="No, its bridge is closed on Sundays.",
                steps=[dict(document_id="a", claim="The route crosses Cedar Bridge", output="Cedar Bridge",
                            quote="The morning route uses Cedar Bridge."),
                       dict(document_id="b", input="Cedar Bridge", claim="The bridge closes on Sundays", output="No",
                            quote="Cedar Bridge is closed on Sundays.")])


def test_chain_offsets_and_public_projection(sources):
    del sources["b"]["license"]
    row = extension.draft_row(draft(), sources)
    assert row["evidence"][0]["start"] == 3
    assert row["contexts"][0]["text"] == sources["a"]["text"][3:]
    assert row["contexts"][1]["license"] is None
    assert extension.draft_row(dict(row, steps=row["evidence_chain"]), sources) == row
    public = extension.public_row(row)
    assert "contexts" not in public and "quote" not in public["evidence_provenance"][0]
    assert public["evidence_provenance"][0]["quote_sha256"] == extension.sha256(row["evidence"][0]["quote"].encode()).hexdigest()


@pytest.mark.parametrize("change, pattern", [
    (lambda value: value.update(question="Does Cedar Bridge close on Sundays?"), "раскрыт"),
    (lambda value: value["steps"][1].update(input="Oak Bridge"), "Результат предыдущего"),
    (lambda value: value["steps"][1].update(document_id="a"), "разные источники"),
    (lambda value: value["steps"][1].update(quote="Invented Sunday restriction"), "non_verbatim"),
])
def test_rejects_bad_evidence_or_chain(sources, change, pattern):
    from cgraph.corpus200_ragas_api import InvalidResult

    value = draft()
    change(value)
    with pytest.raises((ValueError, InvalidResult), match=pattern):
        extension.draft_row(value, sources)


def test_semantic_review_requires_necessity_and_novelty(sources):
    row = extension.draft_row(draft(), sources)
    passed = dict(question_id=row["question_id"], answer_from_sources="No", answer_matches=True,
                  unambiguous=True, no_paraphrase=True, independently_addressable=False,
                  dependency="The morning route names the otherwise hidden bridge.",
                  missing_without_source={"a": "Bridge identity", "b": "Sunday availability"},
                  novelty={"old": "The predecessor asks about its distance."})
    neighbors = [{"question_id": "old"}]
    assert extension.validate_review(passed, row, neighbors)
    with pytest.raises(ValueError, match="необходимость"):
        extension.validate_review(dict(passed, missing_without_source={"a": "Bridge"}), row, neighbors)
    with pytest.raises(ValueError, match="новизне"):
        extension.validate_review(dict(passed, novelty={}), row, neighbors)
    with pytest.raises(ValueError, match="зависимость"):
        extension.validate_review(dict(passed, independently_addressable=True), row, neighbors)


def test_stage_resume_and_review_checkpoint(tmp_path, sources, monkeypatch):
    stage_file = tmp_path / "drafts.jsonl"
    review_file = tmp_path / "reviews.jsonl"
    extension.write_rows(stage_file, [draft()])
    baseline = [dict(question_id="old", question="How long is the night detour?")]
    config = dict(embedding_files={}, lexical_duplicate_threshold=.97, semantic_candidate_threshold=.85)
    calls = []

    def fake_encode(texts, *_args):
        calls.append(texts)
        return np.eye(len(texts))

    monkeypatch.setattr(extension, "encode", fake_encode)
    state = tmp_path / "state.sqlite3"
    with closing(extension.Store(state)) as store:
        extension.stage(stage_file, tmp_path, store, baseline, sources, config, tmp_path)
        packet = extension.rows(tmp_path / "review-input.jsonl")[0]
        assert "reference_answer" not in packet and "evidence_chain" not in packet
    with closing(extension.Store(state)) as store:
        extension.stage(stage_file, tmp_path, store, baseline, sources, config, tmp_path)
        assert len(calls) == 1
        extension.write_rows(review_file, [dict(question_id=draft()["question_id"], reject="Ambiguous scope")])
        extension.record_reviews(review_file, store)
        extension.record_reviews(review_file, store)
        assert store.count("review") == 1 and store.count("pending") == 0
        with pytest.raises(ValueError, match="300 принятых"):
            extension.export(tmp_path, store, [], sources, {})


def test_duplicate_question_is_rejected(sources):
    row = extension.draft_row(draft(), sources)
    prior = dict(question_id="old", question=row["question"].upper().rstrip("?"))
    with pytest.raises(ValueError, match="Лексический дубль"):
        extension.candidate_neighbors(row, [prior], np.array([1.]),
                                      dict(lexical_duplicate_threshold=.9, semantic_candidate_threshold=.8))


def test_full_cue_screen_keeps_missing_signals_separate():
    from cgraph.corpus200_cue_audit import screen

    docs = {"a": dict(title="Vienna Model", text="Vienna electrolysis"),
            "b": dict(title="Bordeaux Case", text="Bordeaux distillation")}
    case = dict(question_type="multi_hop_specific", variant="original", document_ids=["a", "b"])
    explicit = dict(case, question_id="explicit", question="How do Vienna electrolysis and Bordeaux distillation differ?")
    hidden = dict(case, question_id="hidden", question="What contrast with Vienna electrolysis was reported?")
    out = list(screen([explicit, hidden], docs))
    assert out[0]["has_separate_lexical_cues"] is True
    assert out[1]["has_separate_lexical_cues"] is False and not out[1]["cues"]["b"]
