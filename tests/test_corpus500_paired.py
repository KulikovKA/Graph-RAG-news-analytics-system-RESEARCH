"""Контракты парного отбора; сетевые отказы проверяются без внешнего API."""

import io as byteio
import json
import threading
import time
from datetime import date
from pathlib import Path
from random import Random

import pytest
import requests
from pypdf import PdfWriter

from cgraph import corpus500 as baseline
from cgraph import corpus500_paired as paired
from cgraph import corpus500_paired_recovery as recovery
from cgraph.common import file_sha256, read_json
from cgraph.ner_v2 import io


def document(number):
    work = {
        "id": f"https://openalex.org/W{number}", "doi": f"https://doi.org/10.1000/{number}",
        "title": f"Paper {number}", "language": "en", "type": "article", "is_retracted": False,
        "publication_date": "2026-11-01", "publication_year": 2026,
        "primary_topic": {"id": "https://openalex.org/T1000",
                          "domain": {"id": f"https://openalex.org/domains/{number % 4 + 1}"},
                          "field": {"id": "https://openalex.org/fields/11", "display_name": "Test field"}},
        "primary_location": {"source": {"type": "journal"}},
        "abstract_inverted_index": {"word": list(range(79)), str(number): [79]},
    }
    return baseline.candidate(work, baseline.configuration({"month": "2026-11"}, date(2026, 12, 1))), work


def pdf_bytes(label="valid", encrypted=False):
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.add_metadata({"/Title": label})
    if encrypted:
        writer.encrypt("password")
    stream = byteio.BytesIO()
    writer.write(stream)
    return stream.getvalue()


def fake_fetch(url, path):
    paired.atomic(path, pdf_bytes(url))
    return {"status": "success", "url": url, "final_url": url, **paired.validate_pdf(path),
            "events": [{"attempt": 1, "bytes": path.stat().st_size, "result": "valid", "seconds": 0.1}]}


def candidate(number):
    return {"id": f"W{number}", "document": document(number)[0], "source_corpus": baseline.CORPORA[0],
            "locations": [{"pdf_url": f"https://example.org/{number}.pdf", "is_oa": True,
                           "license": "cc-by", "version": "publishedVersion"}],
            "capture": {"path": "test.json", "sha256": "0" * 64}}


@pytest.fixture
def sources(tmp_path):
    source_root = tmp_path / "source"
    source = source_root / paired.SOURCE_RUN
    pins = {"run": paired.SOURCE_RUN}
    root = {"schema": "corpus500-1", "snapshot_sha256": "a" * 64, "config": {"month": "2026-11"},
            "corpus200_documents_sha256": "b" * 64, "files_sha256": {}}
    for label, name, start in (("random", baseline.CORPORA[0], 1), ("balanced", baseline.CORPORA[1], 501)):
        docs, works = zip(*(document(number) for number in range(start, start + 500)))
        folder = source / name
        io.write_jsonl(folder / "documents.jsonl", docs)
        io.write_jsonl(folder / "openalex_metadata.jsonl", works)
        hashes = {name: file_sha256(folder / name) for name in ("documents.jsonl", "openalex_metadata.jsonl")}
        manifest = {key: root[key] for key in ("schema", "snapshot_sha256", "config", "corpus200_documents_sha256")}
        manifest.update(corpus=name, count=500, size=500, files_sha256=hashes)
        paired.save(folder / "manifest.json", manifest)
        pins[label] = {"manifest_sha256": file_sha256(folder / "manifest.json"), "documents_sha256": hashes["documents.jsonl"]}
        root["files_sha256"].update({f"{name}/{key}": value for key, value in hashes.items()})
        root["files_sha256"][f"{name}/manifest.json"] = pins[label]["manifest_sha256"]
    paired.save(source / "manifest.json", root)
    pins_path = tmp_path / "pins.json"
    paired.save(pins_path, pins)
    return source_root, pins_path


class API:
    def __init__(self):
        self.calls = []

    def get(self, endpoint, params):
        assert endpoint == "works" and "cursor" not in params
        ids = params["filter"].split(":", 1)[1].split("|")
        self.calls.append(ids)
        result = []
        for identifier in ids:
            number = int(identifier[1:])
            result.append({"id": f"https://openalex.org/{identifier}", "doi": f"10.1000/{number}",
                           "is_retracted": False, "updated_date": "2026-12-01",
                           "locations": candidate(number)["locations"] if number <= 20 else []})
        return {"results": list(reversed(result))}


@pytest.mark.parametrize("conf", [{"workers": 0}, {"workers": 5}, {"seed": True}, {"smoke": 5},
                                  {"count": 5}, {"month": "2026-11"}, {"seed": -1}])
def test_invalid_configuration(conf):
    with pytest.raises(ValueError):
        paired.configuration(conf)


def test_sources_and_tamper(sources):
    root, pins = sources
    docs, binding = paired.source_inputs(root / paired.SOURCE_RUN, read_json(pins))
    assert len(docs) == 1000 and set(binding["corpora"]) == set(baseline.CORPORA)
    path = root / paired.SOURCE_RUN / baseline.CORPORA[0] / "documents.jsonl"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="замороженному"):
        paired.source_inputs(root / paired.SOURCE_RUN, read_json(pins))


def rebind_source(root, pins_path, name):
    source = root / paired.SOURCE_RUN
    folder = source / name
    manifest = read_json(folder / "manifest.json")
    hashes = {key: file_sha256(folder / key) for key in ("documents.jsonl", "openalex_metadata.jsonl")}
    manifest["files_sha256"] = hashes
    paired.save(folder / "manifest.json", manifest)
    pins = read_json(pins_path)
    label = "random" if name == baseline.CORPORA[0] else "balanced"
    pins[label] = {"manifest_sha256": file_sha256(folder / "manifest.json"),
                   "documents_sha256": hashes["documents.jsonl"]}
    paired.save(pins_path, pins)
    root_manifest = read_json(source / "manifest.json")
    root_manifest["files_sha256"].update({f"{name}/{key}": value for key, value in hashes.items()})
    root_manifest["files_sha256"][f"{name}/manifest.json"] = pins[label]["manifest_sha256"]
    paired.save(source / "manifest.json", root_manifest)


def test_source_cross_corpus_duplicate(sources):
    root, pins = sources
    source = root / paired.SOURCE_RUN
    for name in ("documents.jsonl", "openalex_metadata.jsonl"):
        path = source / baseline.CORPORA[1] / name
        rows = path.read_text(encoding="utf-8").splitlines()
        rows[0] = (source / baseline.CORPORA[0] / name).read_text(encoding="utf-8").splitlines()[0]
        path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    rebind_source(root, pins, baseline.CORPORA[1])
    with pytest.raises(ValueError, match="пересечение"):
        paired.source_inputs(source, read_json(pins))


def test_source_snapshot_mismatch(sources):
    root, pins = sources
    folder = root / paired.SOURCE_RUN / baseline.CORPORA[1]
    manifest = read_json(folder / "manifest.json")
    manifest["snapshot_sha256"] = "c" * 64
    paired.save(folder / "manifest.json", manifest)
    rebind_source(root, pins, baseline.CORPORA[1])
    with pytest.raises(ValueError, match="замороженному"):
        paired.source_inputs(root / paired.SOURCE_RUN, read_json(pins))


def test_oa_locations_only_and_dedup():
    loc = {"is_oa": True, "pdf_url": "https://example.org/p.pdf", "license": None}
    assert len(paired.locations({"best_oa_location": loc, "locations": [loc, {"is_oa": False, "pdf_url": "https://x/a"}]})) == 1
    assert not paired.locations({"locations": [{"is_oa": True, "pdf_url": "file:///x"}]})
    assert paired.locations({"locations": [loc]})[0]["license"] is None


def test_refresh_checkpoint_and_missing_id(tmp_path):
    docs = [{"document": document(n)[0]} for n in range(1, 4)]
    api = API()
    paired.refresh(tmp_path, docs, api)
    paired.refresh(tmp_path, docs, api)
    assert len(api.calls) == 1
    cp = tmp_path / "openalex/0000.json"
    captured = paired.checked(cp)
    captured["response"]["results"].pop()
    paired.checkpoint(cp, captured)
    with pytest.raises(ValueError, match="неполный"):
        paired.refresh(tmp_path, docs, api)


def test_seeded_order_and_synthetic_five_document_run(sources, tmp_path):
    root, pins = sources
    out, api = tmp_path / "output", API()
    conf = {"smoke": True, "workers": 2}
    for stage in paired.STAGES:
        paired.run(stage, out, root, pins, conf, client=api, fetch=fake_fetch)
    manifest = read_json(out / "manifest.json")
    assert manifest["count"] == 5 and manifest["statistics"]["candidates"] == 20
    order = paired.checked(out / "candidates.json")["order"]
    expected = sorted([f"W{n}" for n in range(1, 21)])
    Random(5002026).shuffle(expected)
    assert [row["id"] for row in order] == expected
    assert [row["document_id"] for row in manifest["order"]] == expected[:5]
    original = file_sha256(out / "manifest.json")
    calls = len(api.calls)
    def forbidden(*args):
        raise AssertionError("Повтор не должен скачивать PDF")
    for stage in paired.STAGES:
        paired.run(stage, out, root, pins, conf, client=api, fetch=forbidden)
    assert len(api.calls) == calls and file_sha256(out / "manifest.json") == original
    path = out / manifest["order"][0]["pdf_path"]
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="контрольная сумма"):
        paired.run("verify_pairs", out, root, pins, conf)


def pool(tmp_path, count=10):
    rows = [candidate(number) for number in range(1, count + 1)]
    paired.checkpoint(tmp_path / "candidates.json", {"order": rows})
    return rows


def test_fallback_order_bounded_parallel_and_resume(tmp_path):
    pool(tmp_path)
    lock, active, peak, calls = threading.Lock(), 0, 0, []
    def fetch(url, path):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(active, peak)
            calls.append(url)
        try:
            if url.endswith("1.pdf"):
                time.sleep(0.03)
                return {"status": "failed", "url": url, "events": []}
            if url.endswith("2.pdf"):
                time.sleep(0.06)
            return fake_fetch(url, path)
        finally:
            with lock:
                active -= 1
    config = paired.configuration({"smoke": True, "workers": 2})
    paired.download(tmp_path, config, fetch)
    assert [row["id"] for row in paired.selected(tmp_path, config)["accepted"]] == [f"W{n}" for n in range(2, 7)]
    assert len(calls) == 6 and peak == 2
    paired.download(tmp_path, config, lambda *args: pytest.fail("Лишняя загрузка"))
    assert len(calls) == 6


def test_interrupted_download_and_url_fallback(tmp_path):
    rows = pool(tmp_path)
    rows[0]["locations"].insert(0, {"pdf_url": "https://example.org/bad.pdf"})
    paired.checkpoint(tmp_path / "candidates.json", {"order": rows})
    calls = []
    def interrupted(url, path):
        calls.append(url)
        if "bad" in url:
            return {"status": "failed", "url": url, "events": []}
        if url.endswith("3.pdf"):
            raise KeyboardInterrupt()
        return fake_fetch(url, path)
    conf = paired.configuration({"smoke": True, "workers": 1})
    with pytest.raises(KeyboardInterrupt):
        paired.download(tmp_path, conf, interrupted)
    assert paired.checked(tmp_path / "selection.json")["accepted"][-1]["id"] == "W2"
    paired.download(tmp_path, conf, fake_fetch)
    assert paired.selected(tmp_path, conf)["accepted"][0]["id"] == "W1"
    assert len(paired.checked(tmp_path / "downloads/W1.json")["attempts"]) == 2


def test_duplicate_pdf_and_exhaustion(tmp_path):
    pool(tmp_path, 6)
    def duplicate(url, path):
        return fake_fetch("https://example.org/same.pdf", path)
    with pytest.raises(ValueError, match="исчерпаны"):
        paired.download(tmp_path, paired.configuration({"smoke": True}), duplicate)
    selection = paired.checked(tmp_path / "selection.json")
    assert len(selection["accepted"]) == 1
    assert selection["attempted"][1]["status"] == "duplicate_pdf"
    assert not (tmp_path / "manifest.json").exists()


@pytest.mark.parametrize("payload", [b"<html>login</html>", b"%PDF-1.7\ntruncated", b"%PDF-1.7\n%%EOF", pdf_bytes(encrypted=True)])
def test_invalid_pdf(tmp_path, payload):
    path = tmp_path / "test.pdf"
    path.write_bytes(payload)
    with pytest.raises(Exception):
        paired.validate_pdf(path)


class Response:
    def __init__(self, status=200, payload=None):
        self.status_code, self.payload = status, payload or pdf_bytes()
        self.headers, self.history, self.url = {}, [], "https://example.org/a.pdf"

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def iter_content(self, chunk_size):
        yield self.payload


def test_network_retries_and_no_auth_bypass(tmp_path):
    results = [requests.Timeout(), Response(429), Response()]
    waits = []
    def get(*args, **kwargs):
        value = results.pop(0)
        if isinstance(value, Exception):
            raise value
        return value
    result = paired.fetch_pdf("https://example.org/a.pdf", tmp_path / "a.pdf", get=get, sleep=waits.append)
    assert result["status"] == "success" and len(result["events"]) == 3 and waits == [2, 4]
    failed = paired.fetch_pdf("https://example.org/a.pdf", tmp_path / "b.pdf", get=lambda *a, **k: Response(403), sleep=lambda _: pytest.fail("403 retry"))
    assert len(failed["events"]) == 1 and failed["status"] == "failed"
    assert not (tmp_path / "b.pdf").exists()


def test_checkpoint_and_identity_tamper(sources, tmp_path):
    root, pins = sources
    out = tmp_path / "output"
    paired.run("prepare_sources", out, root, pins, {"smoke": True})
    with pytest.raises(ValueError, match="конфигурация"):
        paired.run("refresh_links", out, root, pins, {"smoke": False})
    envelope = read_json(out / "run.json")
    envelope["payload"]["config"]["seed"] = 1
    paired.save(out / "run.json", envelope)
    with pytest.raises(ValueError, match="Повреждён checkpoint"):
        paired.checked(out / "run.json")


def test_recovery_keeps_prefix_retries_transient_and_uses_new_oa(sources, tmp_path):
    root, pins = sources
    source = root / paired.SOURCE_RUN
    baseline_docs = [document(i)[0] for i in range(2001, 2201)]
    baseline_path = tmp_path / "corpus200.jsonl"
    baseline_manifest = tmp_path / "corpus200.json"
    io.write_jsonl(baseline_path, baseline_docs)
    baseline_sha = file_sha256(baseline_path)
    paired.save(baseline_manifest, dict(dataset="Corpus200", documents_sha256=baseline_sha,
                                       order=[{key: doc[key] for key in ("document_id", "text_sha256")}
                                              for doc in baseline_docs]))
    manifest = read_json(source / "manifest.json")
    manifest["corpus200_documents_sha256"] = baseline_sha
    paired.save(source / "manifest.json", manifest)
    for name in baseline.CORPORA:
        manifest_path = source / name / "manifest.json"
        manifest = read_json(manifest_path) | {"corpus200_documents_sha256": baseline_sha}
        paired.save(manifest_path, manifest)
        rebind_source(root, pins, name)

    original = tmp_path / "legacy"
    conf = {"smoke": True}
    for stage in paired.STAGES[:3]:
        paired.run(stage, original, root, pins, conf, client=API())

    def failed(url, path):
        i = int(url.rsplit("/", 1)[-1].split(".")[0])
        if i <= 2:
            return fake_fetch(url, path)
        return dict(status="failed", url=url, events=[
            dict(attempt=1, bytes=0, result="network_error" if i == 3 else "http_unavailable")])

    with pytest.raises(ValueError, match="2 из 5"):
        paired.run("download_pdfs", original, root, pins, conf, fetch=failed)
    old = paired.checked(original / "run.json")
    old["code_sha256"]["corpus500_paired.py"] = recovery.LEGACY_CODE
    paired.checkpoint(original / "run.json", old)
    frozen_selection = (original / "selection.json").read_bytes()
    prefix = [row["id"] for row in paired.checked(original / "selection.json")["accepted"]]
    downloaded = []

    class Refreshed(API):
        def get(self, endpoint, params):
            page = super().get(endpoint, params)
            for row in page["results"]:
                i = int(paired.work_id(row["id"])[1:])
                if i in (4, 5):
                    row["locations"] = [dict(candidate(i)["locations"][0],
                                             pdf_url=f"https://example.org/new/{i}.pdf")]
                elif i != 3:
                    row["locations"] = []
            return page

    def fetch(url, path):
        downloaded.append(url)
        return fake_fetch(url, path)

    args = original, root, pins, conf, baseline_path, baseline_manifest
    recovery.run("download_pdfs", *args, client=Refreshed(), fetch=fetch)
    recovery.run("export_pairs", *args)
    report = recovery.run("verify_pairs", *args)
    assert [row["document_id"] for row in report["order"]][:2] == prefix
    assert set(downloaded) == {"https://example.org/3.pdf", "https://example.org/new/4.pdf",
                               "https://example.org/new/5.pdf"}
    assert report["count"] == 5 and report["identity"]["recovery"] == recovery.VERSION
    assert (original / "selection.json").read_bytes() == frozen_selection


def test_extension_is_checksum_bound_and_deterministic(tmp_path, monkeypatch):
    files = ("snapshot.json", "population.json", "candidates.jsonl")
    paired.save(tmp_path / files[0], {})
    paired.save(tmp_path / files[1], {})
    io.write_jsonl(tmp_path / files[2], [document(i)[0] for i in range(1, 11)])
    hashes = {name: file_sha256(tmp_path / name) for name in files}
    paired.save(tmp_path / "manifest.json", dict(files_sha256=hashes, snapshot_sha256=hashes[files[0]],
                                                 file_sha256=hashes[files[2]]))
    excluded = baseline.keys(document(1)[0]) | baseline.keys(document(2)[0])
    monkeypatch.setattr(recovery, "EXTENSION_LIMIT", 4)
    one = recovery.extension(tmp_path, excluded.copy(), 123)
    two = recovery.extension(tmp_path, excluded.copy(), 123)
    assert one == two and len(one) == 4
    assert not any(baseline.keys(row["document"]) & excluded for row in one)
    (tmp_path / files[2]).write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="снимка изменился"):
        recovery.extension(tmp_path, excluded.copy(), 123)
