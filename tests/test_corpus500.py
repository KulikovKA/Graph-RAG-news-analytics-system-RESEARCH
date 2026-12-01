import gzip
import json
from datetime import date
from pathlib import Path
from random import Random

import pytest

from cgraph import corpus500 as corpus
from cgraph.common import file_sha256, read_json
from cgraph.ner_v2 import io, openalex


ROOT = Path(__file__).resolve().parents[1]


def work(number, bucket=1, **changes):
    return {
        "id": f"https://openalex.org/W{number}", "doi": f"https://doi.org/10.1000/{number}",
        "title": f"Paper number {number}", "language": "en", "type": "article",
        "is_retracted": False, "publication_date": "2024-02-29", "publication_year": 2024,
        "primary_topic": {"id": "https://openalex.org/T1000",
                          "domain": {"id": f"https://openalex.org/domains/{bucket}"},
                          "field": {"id": "https://openalex.org/fields/11", "display_name": "Test field"}},
        "primary_location": {"source": {"type": "journal"}},
        "abstract_inverted_index": {"word": list(range(79)), f"detail{number}": [79]},
    } | changes


class FixtureAPI:
    def __init__(self, by_cursor):
        self.by_cursor = by_cursor
        self.calls = []

    def get(self, endpoint, params):
        assert endpoint == "works"
        assert "from_publication_date:2024-02-01,to_publication_date:2024-02-29" in params["filter"]
        cursor = params["cursor"]
        self.calls.append(cursor)
        if cursor not in self.by_cursor:
            raise RuntimeError("interrupted")
        rows, following = self.by_cursor[cursor]
        return {"results": rows, "meta": {"count": 200, "next_cursor": following}}


@pytest.fixture
def config():
    return corpus.configuration({}, date(2024, 3, 1))


def test_month_and_invalid_configuration(config):
    assert (config["month"], config["start"], config["end"]) == ("2024-02", "2024-02-01", "2024-02-29")
    assert corpus.configuration({}, date(2025, 1, 1))["month"] == "2024-12"
    for bad in ({"month": "2024-03"}, {"month": "2024-2"}, {"seed": True}, {"count": 2}, {"max_pages": 0}):
        with pytest.raises(ValueError):
            corpus.configuration(bad, date(2024, 3, 1))


@pytest.mark.parametrize("changes", [
    {"language": "fr"}, {"is_retracted": True}, {"is_retracted": None}, {"publication_date": "2024-03-01"},
    {"primary_topic": None}, {"primary_location": {"source": {"type": "repository"}}},
    {"abstract_inverted_index": {"gap": [1]}}, {"title": "!"},
])
def test_candidate_rejections(config, changes):
    with pytest.raises((ValueError, TypeError)):
        corpus.candidate(work(1, **changes), config)


def test_balancing_when_domain_is_scarce(config):
    pool = [corpus.candidate(work(i, bucket), config) for i, bucket in enumerate([1] + [2] * 8 + [3] * 10)]
    random_docs = corpus.random_sample(pool, 4, 8)
    assert random_docs == Random(4).sample(pool, 8)
    balanced, available = corpus.balanced_sample(pool, random_docs, 4, 8)
    counts = corpus.distribution(balanced)
    assert sum(counts.values()) == 8
    assert counts["1"] == available["1"]
    assert counts["4"] == 0
    assert all(not (counts[j] < available[j] and counts[i] > counts[j] + 1)
               for i in counts for j in counts)
    with pytest.raises(ValueError, match="18"):
        corpus.random_sample(pool[:10], 4, 9)


def test_page_limit_and_corrupt_checkpoint(tmp_path, config):
    client = FixtureAPI({"*": ([work(1)], "next")})
    with pytest.raises(ValueError, match="max_pages"):
        list(corpus.pages(tmp_path, config | {"max_pages": 1}, client))
    assert not (tmp_path / "snapshot.json").exists()
    path = tmp_path / "openalex/00001.json.gz"
    stored = json.loads(gzip.decompress(path.read_bytes()))
    stored["page"]["results"] = []
    path.write_bytes(gzip.compress(corpus.canonical(stored)))
    with pytest.raises(ValueError, match="checkpoint"):
        list(corpus.pages(tmp_path, config, client))


def test_existing_transport_retries_rate_limit(monkeypatch):
    waits = []
    monkeypatch.setattr(openalex.time, "sleep", waits.append)

    class Session:
        def get(self, *args, **kwargs):
            if len(waits) == 1:
                return type("Throttled", (), {"status_code": 429, "headers": {"Retry-After": "2"}})()
            return type("OK", (), {"status_code": 200, "json": lambda self: {"results": []}})()

    assert openalex.OpenAlexClient(Session()).get("works") == {"results": []}
    assert waits == [0.25, 2, 2]


def test_smoke_resume_replay_and_four_exclusion_keys(tmp_path, config):
    baseline = tmp_path / "baseline.jsonl"
    lock = tmp_path / "baseline.json"
    folder = tmp_path / "experiment"
    baseline_docs = [corpus.candidate(work(i), config) for i in range(1, 201)]
    io.write_jsonl(baseline, baseline_docs)
    corpus.save(lock, {"dataset": "Corpus200", "documents_sha256": file_sha256(baseline),
                       "order": [{key: doc[key] for key in ("document_id", "text_sha256")}
                                 for doc in baseline_docs]})
    exclusions = [
        work(1),
        work(201, doi=" DOI:10.1000/2"),
        work(202, title="Paper Number！3"),
        work(203, abstract_inverted_index={"WORD": list(range(79)), "Detail4!": [79]}),
        work(204, abstract_inverted_index=work(5)["abstract_inverted_index"]),
    ]
    first = exclusions + [work(i, 1 + i % 4) for i in range(301, 321)]
    second = [work(i, 1 + i % 4) for i in range(321, 341)] + [work(301, 2)]
    client = FixtureAPI({"*": (first, "next")})
    with pytest.raises(RuntimeError, match="interrupted"):
        corpus.run("discovery", folder, config, baseline, lock, size=8, client=client)
    client = FixtureAPI({"next": (second, None)})
    corpus.run("discovery", folder, config, baseline, lock, size=8, client=client)
    assert client.calls == ["next"]
    for stage in corpus.STAGES[1:]:
        corpus.run(stage, folder, config, baseline, lock, size=8)
    manifest = read_json(folder / "manifest.json")
    assert manifest["candidate_count"] == 40
    assert read_json(folder / "population.json")["duplicates"] == 6
    assert manifest["domains"]["Corpus500-Balanced"] == dict.fromkeys(corpus.DOMAINS, 2)
    assert all(file_sha256(folder / path) == digest for path, digest in manifest["files_sha256"].items())
    for stage in corpus.STAGES:
        corpus.run(stage, folder, config, baseline, lock, size=8, client=FixtureAPI({}))
    assert manifest == read_json(folder / "manifest.json")
    (folder / "balanced.jsonl").write_bytes((folder / "random.jsonl").read_bytes())
    with pytest.raises(ValueError, match="не воспроизводятся"):
        corpus.run("validation", folder, config, baseline, lock, size=8)


@pytest.mark.skipif(not (ROOT / "data/corpus200/documents.jsonl").exists(), reason="Corpus200 is local")
def test_actual_frozen_corpus200():
    docs = corpus.load_baseline(ROOT / "data/corpus200/documents.jsonl", ROOT / "config/corpus200_manifest.json")
    assert len(docs) == 200 and all(corpus.keys(doc) for doc in docs)
