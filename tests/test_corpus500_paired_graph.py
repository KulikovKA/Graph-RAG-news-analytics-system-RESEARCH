"""Проверки общего manifest, offsets и ограничений до обращения к Neo4j."""

from pathlib import Path

import pytest

from cgraph import corpus500_paired as export
from cgraph import corpus500_paired_graph as paired
from cgraph.common import file_sha256
from cgraph.ner import windows
from test_corpus500_paired import API, candidate, fake_fetch, sources


@pytest.fixture
def snapshot(sources, tmp_path):
    root, pins = sources
    output = tmp_path / "source_export"
    for stage in export.STAGES:
        export.run(stage, output, root, pins, {"smoke": True}, client=API(), fetch=fake_fetch)
    return output, file_sha256(output / "manifest.json")


def test_input_gate_rejects_smoke_as_full_invalid_hash_and_pdf_tamper(snapshot):
    folder, digest = snapshot
    with pytest.raises(ValueError, match="500 verified pairs"):
        paired.verify_source(folder, digest, smoke=False)
    with pytest.raises(ValueError, match="pinned"):
        paired.verify_source(folder, "0" * 64, smoke=True)
    order, abstracts = paired.verify_source(folder, digest, smoke=True)
    assert [row["document_id"] for row in order] == [doc["document_id"] for doc in abstracts]
    pdf = folder / order[-1]["pdf_path"]
    pdf.write_bytes(pdf.read_bytes() + b"x")
    with pytest.raises(ValueError):
        paired.verify_source(folder, digest, smoke=True)


def test_input_gate_rejects_forged_order(snapshot):
    folder, digest = snapshot
    manifest = export.read_json(folder / "manifest.json")
    manifest["order"][0], manifest["order"][1] = manifest["order"][1], manifest["order"][0]
    export.save(folder / "manifest.json", manifest)
    with pytest.raises(ValueError):
        paired.verify_source(folder, file_sha256(folder / "manifest.json"), smoke=True)


def test_blank_pdf_does_not_seal_prepared_manifest(snapshot, tmp_path):
    folder, digest = snapshot
    work = tmp_path / "prepared"
    with pytest.raises(ValueError, match="no extractable text"):
        paired.prepare(work, folder, digest, smoke=True)
    assert not (work / "manifest.json").exists()


def test_pdf_normalization_page_windows_and_document_revision(tmp_path, monkeypatch):
    path = tmp_path / "document.pdf"
    path.write_bytes(b"fixture")
    pair = dict(document_id="W1", pdf_sha256=file_sha256(path), pdf_pages=3,
                final_url="https://example.org/article.pdf", license="cc-by")

    class Page:
        def __init__(self, value):
            self.value = value

        def extract_text(self):
            return self.value

    class Reader:
        is_encrypted = False
        pages = [Page("ﬂuorine\x00  α\u00adβ.\r\n" * 20), Page(None), Page("End\t of\u00a0 article")]

        def __init__(self, *_, **__):
            pass

    monkeypatch.setattr(paired, "PdfReader", Reader)
    text, pages = paired.extract(path, pair)
    assert paired.extract(path, pair) == (text, pages)
    assert text[pages[0]["start"]:pages[0]["end"]].startswith("fluorine αβ.")
    assert pages[1]["start"] == pages[1]["end"]
    assert text[pages[2]["start"]:pages[2]["end"]] == "End of article"
    covered = list(windows(text, max_words=7, overlap=2))
    assert covered[0][0] == 0 and covered[-1][1] == len(text)
    assert all(a <= b and c <= d and c <= b for (a, b), (c, d) in zip(covered, covered[1:]))
    doc = paired.document_from_pdf(candidate(1)["document"], pair, text)
    assert doc["document_id"] == "W1"
    assert doc["revision_id"] != candidate(1)["document"]["revision_id"]
    assert doc["source_reference"]["pdf_sha256"] == pair["pdf_sha256"]


def test_preparation_recovers_each_pdf_and_seals_one_manifest(snapshot, tmp_path, monkeypatch):
    folder, digest = snapshot
    work = tmp_path / "prepared"
    calls = []
    text = "Abstract " + "full text words " * 200

    def fake_extract(_, pair):
        calls.append(pair["document_id"])
        if len(calls) == 2:
            raise OSError("intentional failure")
        return text, [dict(page=1, start=0, end=len(text))]

    monkeypatch.setattr(paired, "extract", fake_extract)
    with pytest.raises(OSError):
        paired.prepare(work, folder, digest, smoke=True)
    assert len(list((work / "pairs").glob("*.json"))) == 1
    assert not (work / "manifest.json").exists()
    manifest = paired.prepare(work, folder, digest, smoke=True)
    assert calls == [manifest["order"][i]["document_id"] for i in (0, 1, 1)]
    assert paired.prepare(work, folder, digest, smoke=True) == manifest
    assert len(calls) == 3
    abstract = paired.documents(work, manifest, "abstract", 1, 1, "ner")
    pdf = paired.documents(work, manifest, "fulltext", 1, 1, "ner")
    assert [doc["document_id"] for doc in abstract] == [doc["document_id"] for doc in pdf]
    assert len(pdf[0]["text"]) > len(abstract[0]["text"])
    assert "text" not in pdf[1]
    result = paired.documents(work, manifest, "fulltext", 1, 1, "publish")
    assert all("text" not in row for row in result)
    (work / "pairs" / f"{pdf[0]['document_id']}.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="checkpoint changed"):
        paired.documents(work, manifest, "fulltext", 1, 1, "ner")


def test_source_path_cannot_escape(tmp_path):
    assert paired.source_folder(tmp_path, "0" * 64, True).name == "paired-recovery-v2"
    with pytest.raises(ValueError):
        paired.source_folder(tmp_path, "../secret", False)
    with pytest.raises(ValueError):
        paired.source_path(tmp_path, Path("../secret"))


def test_paired_namespaces_and_exact_random_balanced_checkpoint_compatibility(monkeypatch):
    from test_corpus500_graph import db, runner

    path = Path(runner.__file__).with_name("corpus500_paired_scope_lock.json")
    lock = export.read_json(path)
    monkeypatch.setattr(runner, "runtime_vector_recipe", dict)
    for variant in ("random", "balanced"):
        scope = f"corpus500_{variant}"
        code = runner.policy_for(variant, scope, {}, 50, 10, {})["code_sha256"]
        assert lock["baseline"].items() <= code.items()
    for variant in ("abstract", "fulltext"):
        scope = f"corpus500_paired_{variant}"
        assert db.isolated_corpus_namespace(scope)
        assert not db.isolated_corpus_namespace(f"{scope}_arbitrary")
        code = runner.policy_for(f"paired_{variant}", scope, {}, 50, 10, {})["code_sha256"]
        assert lock["paired"].items() <= code.items()
    assert not db.isolated_corpus_namespace("corpus200")


def test_scope_seal_requires_same_source_options_and_models_for_both_graphs(tmp_path):
    import research_corpus500_paired_graph as runner

    path = tmp_path / "scopes/full.json"
    shared = {"pin": {"source_sha256": "a" * 64}, "extraction_recipe": {"model": "locked"},
              "options": {"threads": 2}}
    runner.scope_seal(path, shared | {"corpus": "paired_abstract", "namespace": "abstract"}, create=True)
    fulltext = shared | {"corpus": "paired_fulltext", "namespace": "fulltext"}
    runner.scope_seal(path, fulltext)
    for changed in (
        {"pin": {"source_sha256": "b" * 64}}, {"extraction_recipe": {"model": "new"}},
        {"options": {"threads": 4}},
    ):
        with pytest.raises(ValueError, match="same source and model recipe"):
            runner.scope_seal(path, fulltext | changed, create=True)


def test_full_gate_and_batch_ten_use_all_500_fixture_pairs(sources, tmp_path, monkeypatch):
    root, pins = sources
    folder = tmp_path / "export_500"

    class AllOpen(API):
        def get(self, endpoint, params):
            result = super().get(endpoint, params)
            for record in result["results"]:
                record["locations"] = candidate(int(export.work_id(record["id"])[1:]))["locations"]
            return result

    api = AllOpen()
    for stage in export.STAGES:
        export.run(stage, folder, root, pins, {}, client=api, fetch=fake_fetch)
    digest = file_sha256(folder / "manifest.json")
    order, abstracts = paired.verify_source(folder, digest, smoke=False)
    assert len(order) == len(abstracts) == 500
    assert len({row["document_id"] for row in order}) == 500
    text = "Full text from synthetic PDF."
    monkeypatch.setattr(paired, "extract", lambda *_: (text, [dict(page=1, start=0, end=len(text))]))
    work = tmp_path / "prepared"
    manifest = paired.prepare(work, folder, digest, smoke=False)
    assert len(manifest["order"]) == 500
    for variant in paired.VARIANTS:
        docs = paired.documents(work, manifest, variant, 10, 50, "ner")
        assert len(docs) == 500 and sum("text" in doc for doc in docs) == 50
        assert [doc["document_id"] for doc in docs] == [row["document_id"] for row in order]
