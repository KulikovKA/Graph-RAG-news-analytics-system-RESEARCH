import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from pypdf import PdfReader

repo = Path(__file__).resolve().parents[2]
source_root = repo.parent / "Graph-based RAG for article analysis/data/corpus500"
key = "9a4281f08d47a5d87960c2a9cc447bbab196604d90b9bee3fd72e1d27cfa37cf"
folder = source_root / "paired" / key
load = lambda p: json.loads(p.read_text(encoding="utf-8"))
digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
manifest = load(folder / "manifest.json")
pins = load(repo / "config/corpus500_graph_inputs.json")
sources = {}
for corpus, label in (("Corpus500-Random", "random"), ("Corpus500-Balanced", "balanced")):
    original = source_root / pins["run"] / corpus
    assert digest(original / "manifest.json") == pins[label]["manifest_sha256"]
    assert digest(original / "documents.jsonl") == pins[label]["documents_sha256"]
    for line in (original / "documents.jsonl").read_text(encoding="utf-8").splitlines():
        doc = json.loads(line)
        assert doc["document_id"] not in sources
        sources[doc["document_id"]] = doc
assert len(sources) == 1000
for name, checksum in manifest["files_sha256"].items():
    assert digest(folder / name) == checksum, name
raw_works = [work for capture in sorted((folder / "openalex").glob("*.json"))
             for work in load(capture)["payload"]["response"]["results"]]
assert len(raw_works) == 1000
eligible = []
for work in raw_works:
    candidates = [work.get("best_oa_location"), work.get("primary_location"), *(work.get("locations") or [])]
    if work["is_retracted"] is False and any(
        isinstance(loc, dict) and loc.get("is_oa") is True and
        isinstance(loc.get("pdf_url"), str) and loc["pdf_url"].startswith(("http://", "https://"))
        for loc in candidates
    ):
        eligible.append(work["id"].split("/")[-1])
eligible.sort()
random.Random(manifest["identity"]["config"]["seed"]).shuffle(eligible)
candidate_order = load(folder / "candidates.json")["payload"]["order"]
assert eligible == [row["id"] for row in candidate_order]
selection = load(folder / "selection.json")["payload"]
assert [item["id"] for item in selection["attempted"]] == eligible[:len(selection["attempted"])]
expected = [item["id"] for item in selection["attempted"] if item["status"] == "success"]
abstracts = [json.loads(line) for line in (folder / "Corpus500-Abstract-Paired/documents.jsonl").read_text(encoding="utf-8").splitlines()]
fulltexts = [json.loads(line) for line in (folder / "Corpus500-FullText-Paired/documents.jsonl").read_text(encoding="utf-8").splitlines()]
assert len(abstracts) == len(fulltexts) == 5
assert [doc["document_id"] for doc in abstracts] == [doc["document_id"] for doc in fulltexts] == expected
assert fulltexts == manifest["order"]
for position, (abstract, fulltext) in enumerate(zip(abstracts, fulltexts), 1):
    assert abstract == sources[abstract["document_id"]]
    assert fulltext["position"] == position
    assert hashlib.sha256(abstract["text"].encode()).hexdigest() == fulltext["abstract_sha256"]
    path = folder / fulltext["pdf_path"]
    assert digest(path) == fulltext["pdf_sha256"]
    reader = PdfReader(path, strict=True)
    assert not reader.is_encrypted and len(reader.pages) == fulltext["pdf_pages"] > 0
assert len(list((folder / "Corpus500-FullText-Paired/pdf").glob("*.pdf"))) == 5
counts = dict(Counter(doc["primary_topic"]["domain"]["id"].split("/")[-1] for doc in abstracts))
assert counts == manifest["domains"]
state = {p.relative_to(folder).as_posix(): digest(p) for p in folder.rglob("*") if p.is_file() and p.name != ".lock"}
report = repo / "reports/corpus500_paired"
report.mkdir(parents=True, exist_ok=True)
baseline = report / "smoke_evidence.json"
evidence = {
    "independent_verification": "PASS", "airflow_run_id": "paired_smoke_20261201_v1", "run_key": key,
    "manifest_sha256": digest(folder / "manifest.json"), "source_bindings_unchanged": True,
    "exact_abstracts_and_pairing": True, "independent_permutation_and_prefix": True,
    "physical_pdf_files": 5, "source_documents": 1000, "statistics": manifest["statistics"],
    "domains": manifest["domains"], "candidate_domains": manifest["candidate_domains"],
    "stage_seconds": manifest["stage_seconds"], "identity": manifest["identity"],
    "order": [{k: item[k] for k in ("position", "document_id", "doi", "license", "pdf_bytes", "pdf_pages", "pdf_sha256", "abstract_sha256")} for item in fulltexts],
    "artifact_hashes": state,
}
if baseline.exists():
    previous = load(baseline)
    assert previous["artifact_hashes"] == state
    evidence["replay_unchanged"] = True
baseline.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
print(json.dumps({k: evidence[k] for k in ("independent_verification", "manifest_sha256", "physical_pdf_files", "statistics", "domains")}, ensure_ascii=False))
