"""Изолированные синтетические проверки, без моделей, API и Neo4j."""

from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import json

import pytest

from cgraph.comparison import adapters, contracts, generation, metrics, planning, reporting, runner
from cgraph.comparison.storage import Cache, checked, digest, file_sha, read, save

MAIN = Path(__file__).resolve().parents[2] / "Graph-RAG-MAIN-comparison"


@pytest.fixture
def primitives():
    if not (MAIN / "src/app/services/retrieval_primitives.py").exists():
        pytest.skip("Укажите соседний MAIN worktree из инструкции COMP-RET-001")
    return adapters.main_primitives(MAIN)


def doc(key, text):
    return dict(document_id=key, text=text, text_sha256=sha256(text.encode()).hexdigest())


def question(key, source, *, parent=None, category="single_hop_specific"):
    return dict(question_id=key, question=f"What uses RNA {key}?", document_ids=source,
                question_type=category, variant="paraphrase" if parent else "original",
                original_question_id=parent, reference_answer="RNA uses ATP", contexts=[],
                qrels={s: 1 for s in source}, qrels_complete=False, answer_scope="shared")


def fixture_config():
    config = read(contracts.ROOT / "config/comparison/experiment.json")
    config["sweep"] = {}
    config["context_tokens"] = 40
    config["chunk_tokens"] = 5
    config["bootstrap_samples"] = 20
    config["base"]["cosine"] = 0
    return config


def make_graph(tmp_path, corpus):
    ns = corpus["namespace"]
    nodes, edges = {}, {}
    for source in corpus["documents"]:
        did = source["document_id"]
        prop = dict(source, key=ns + ":" + did, namespace=ns, fingerprint="fp",
                    revision_id="sha256:" + source["text_sha256"], title="Fixture",
                    source_url="https://example.org/" + did, source_reference_json='{"fixture":true}')
        nodes[prop["key"]] = dict(label="RELEXDocument", properties=prop)
        for suffix in ("a", "b"):
            entity = did + ":" + suffix
            key = ns + ":" + entity
            nodes[key] = dict(label="RELEXEntity", properties=dict(key=key, namespace=ns,
                fingerprint="fp", entity_id=entity, document_id=did))
        key = ns + ":r:" + did
        source_relation = dict(triple_id="t:" + did, document_id=did, head_id="old-a", tail_id="old-b",
            relation_type="USES", confidence=0.9, evidence=[dict(document_id=did, window_id="w:" + did,
            start=0, end=len(source["text"]), text=source["text"], entity_ids=["old-a", "old-b"])])
        props = dict(key=key, namespace=ns, fingerprint="fp", head_id=did+":a", tail_id=did+":b",
            document_id=did, relation_type="USES", source_relation_count=1,
            triple_id=source_relation["triple_id"], source_relation_json=json.dumps(source_relation))
        edges[key] = dict(type="RELEX_REL", head=ns+":"+did+":a", tail=ns+":"+did+":b", properties=props)
    payload = dict(nodes=nodes, edges=edges, generation="gen", catalog_sha256="catalog", fingerprint="fp")
    folder = tmp_path / "projection"
    save(folder / "payload.json", payload)
    from cgraph.comparison.storage import file_sha
    return dict(namespace=ns, corpus_sha256=digest(corpus), folder=str(folder), generation="gen",
                catalog_sha256="catalog", files={str(folder/"payload.json"): file_sha(folder/"payload.json")},
                graph_bytes=(folder/"payload.json").stat().st_size)


@pytest.fixture
def environment(tmp_path, primitives, monkeypatch):
    primitive, main_id = primitives
    corpus = dict(schema="comp-corpus-1", corpus="Corpus200", fixture=True,
                  namespace="relex_corpus100_shared_concepts_v2",
                  documents=[doc("d1", "RNA uses ATP with proteins"), doc("d2", "RNA binds proteins in cells"),
                             doc("d3", "Saturn has rings around planet"), doc("d4", "Venus has clouds and heat")])
    tokenizer = adapters.TextTokenizer(fixture=True)
    encoder = adapters.Encoder({"fixture": True}, Cache(tmp_path/"cache", "fixture"))
    config = fixture_config()
    index = adapters.build_index(corpus, tokenizer, encoder, config["chunk_tokens"], tmp_path/"index.json")
    items = [question("q1", ["d1"]), question("q2", ["d2"]), question("q3", ["d3"]), question("q4", ["d4"])]
    split = contracts.split_questions(items, 7, .5)
    plan = dict(questions=items, split=split, config_sha256=digest(config),
                e2e_ids=[key for key, part in split["assignments"].items() if part == "test"])
    graph = make_graph(tmp_path, corpus)

    def configure(self, encoder, tokenizer):
        ns = self.seal["namespace"]
        self.linker = SimpleNamespace(link=lambda analysis, policy: dict(seeds=[dict(
            node_key=ns+":d1:a", entity_id="d1:a", document_id="d1", mention_id=None,
            score=1.0, match_method="exact")]))
    monkeypatch.setattr(adapters.GraphReplay, "configure_linker", configure)
    features = {digest(row["question"]): {"text": row["question"], "mentions": []} for row in items}
    kwargs = dict(config=config, corpus=corpus, plan=plan, index=index, primitives=primitive,
        main_identity=main_id, tokenizer=tokenizer, encoder=encoder, graph_seal=graph, features=features)
    return kwargs


def test_metrics_manual_and_partial_qrels():
    result = metrics.retrieval_metrics(["x", "a", "b"], {"a": 1, "b": 1, "negative": 0}, ["a", "b"], True)
    assert result["precision@3"] == pytest.approx(2/3)
    assert result["recall@3"] == 1
    assert result["mrr@3"] == .5
    assert result["hit_rate@1"] == 0
    assert result["all_required@3"] == 1
    assert result["ndcg@3"] == pytest.approx((1/metrics.log2(3)+.5)/(1+1/metrics.log2(3)))
    assert result["unjudged_fraction@3"] == pytest.approx(1/3)
    assert result["judged_precision@3"] == 1
    empty = metrics.retrieval_metrics([], {"a": 1}, ["a"], False)
    assert empty["all_required@20"] is None and empty["recall@20"] == 0
    with pytest.raises(ValueError):
        metrics.retrieval_metrics(["a", "a"], {"a": 1}, ["a"], False)


def test_source_and_paraphrase_split_and_corruption():
    items = [question("a", ["d1"]), question("ap", ["d1"], parent="a"),
             question("b", ["d1", "d2"], category="multi_hop_specific"), question("c", ["d3"])]
    split = contracts.split_questions(items, 12, .5)
    assert len({split["assignments"][key] for key in ("a", "ap", "b")}) == 1
    assert contracts.audit_split(items, split)["source_overlap"] == []
    bad = deepcopy(split)
    bad["assignments"]["ap"] = "test" if split["assignments"]["a"] == "calibration" else "calibration"
    with pytest.raises(ValueError):
        contracts.audit_split(items, bad)
    with pytest.raises(ValueError, match="невозможен"):
        contracts.split_questions(items[:3], 12)


def test_ragas_codex_dataset_offsets_and_parent(tmp_path):
    document = doc("d1", "β RNA uses ATP")
    row = question("a", ["d1"])
    row["contexts"] = [dict(document_id="d1", start=2, end=5, text="RNA", text_sha256=document["text_sha256"])]
    path = tmp_path/"questions.jsonl"
    path.write_text(json.dumps(row)+"\n", encoding="utf-8")
    assert contracts.questions(path, {"d1": document})[0]["question_id"] == "a"
    row["contexts"][0]["start"] = 1
    path.write_text(json.dumps(row), encoding="utf-8")
    with pytest.raises(ValueError, match="offsets"):
        contracts.questions(path, {"d1": document})
    row = question("a", ["d1"], parent="missing")
    row["contexts"] = []
    path.write_text(json.dumps(row), encoding="utf-8")
    with pytest.raises(ValueError, match="оригинал"):
        contracts.questions(path, {"d1": document})


def test_sweep_limits_sizes_and_stratification():
    config = planning.validate_config(read(contracts.ROOT / "config/comparison/experiment.json"))
    assert all(len(planning.profiles(config, method)) <= 48 for method in config["methods"])
    assert config["dataset_sizes"]["Corpus200"] == 300 and config["e2e_questions"] == 80
    items = [question(f"q{i}", [f"d{i}"], category="single_hop_specific" if i % 2 else "multi_hop_abstract")
             for i in range(120)]
    chosen = planning.stratified(items, 80, 7)
    assert chosen == planning.stratified(items, 80, 7)
    assert sum(r["question_type"] == "single_hop_specific" for r in chosen) == 40
    families = [question("a", ["d1"]), question("ap", ["d1"], parent="a"), question("b", ["d2"])]
    assert {q["question_id"] for q in planning.allocate(families, 2, 1)} == {"a", "ap"}
    config["sweep"]["cosine"] = [.81]
    with pytest.raises(ValueError, match="0.05"):
        planning.validate_config(config)


def test_baseline_isolation_graph_difference_and_context(environment):
    kw = environment
    baseline = adapters.Baseline(kw["index"], kw["corpus"], kw["tokenizer"], kw["encoder"], kw["primitives"])
    class ForbiddenGraph:
        def retrieve(self, *args):
            raise AssertionError("Baseline accessed graph")
    for method in ("bm25", "dense", "hybrid"):
        found, diag = adapters.retrieve(method, contracts.Query("Saturn rings"), kw["config"]["base"], baseline,
                                      kw["primitives"], ForbiddenGraph())
        assert diag["nodes_read"] == diag["edges_read"] == 0
    assert adapters.CHANNELS["graph"] != adapters.CHANNELS["hybrid_graph"]
    class OnlyGraph:
        def retrieve(self, query, config, analysis):
            return [dict(kw["index"]["chunks"][0], score=1)], dict(candidates_examined=1, nodes_read=2, edges_read=1)
    graph, _ = adapters.retrieve("graph", contracts.Query("Saturn rings"), kw["config"]["base"], baseline,
                                kw["primitives"], OnlyGraph())
    hybrid, _ = adapters.retrieve("hybrid_graph", contracts.Query("Saturn rings"), kw["config"]["base"], baseline,
                                 kw["primitives"], OnlyGraph())
    assert {r["document_id"] for r in graph} < {r["document_id"] for r in hybrid}
    packed = adapters.pack(hybrid, kw["tokenizer"], 6, 20)
    assert packed["tokens"] <= 6
    documents = contracts.validate_documents(kw["corpus"]["documents"])
    for row in packed["windows"]:
        assert documents[row["document_id"]]["text"][row["start"]:row["end"]] == row["text"]


def test_graph_replay_real_bfs_and_evidence(environment):
    kw = environment
    graph = adapters.GraphReplay(kw["graph_seal"], kw["corpus"])
    graph.configure_linker(kw["encoder"], kw["tokenizer"])
    query = contracts.Query("RNA uses ATP")
    found, diag = graph.retrieve(query, kw["config"]["base"], {"text": query.text})
    assert found and found[0]["document_id"] == "d1"
    assert diag["edges_read"] > 0 and diag["nodes_read"] > 0
    corrupted = deepcopy(kw["corpus"])
    corrupted["namespace"] = "corpus500_random"
    with pytest.raises(ValueError):
        adapters.GraphReplay(kw["graph_seal"], corrupted)


def test_resume_freeze_test_exports_and_drift(tmp_path, environment):
    kw = environment
    with pytest.raises(InterruptedError):
        runner.evaluate(**kw, output=tmp_path/"cal", phase="calibration", stop_after=1)
    rows = runner.evaluate(**kw, output=tmp_path/"cal", phase="calibration")
    assert len(rows) == 10
    frozen = runner.freeze(tmp_path/"cal", tmp_path/"frozen.json")
    assert len(frozen["selected"]) == 5
    assert runner.evaluate(**kw, output=tmp_path/"cal", phase="calibration") == rows
    changed = deepcopy(kw["config"])
    changed["context_tokens"] += 1
    bad = dict(kw, config=changed)
    with pytest.raises(ValueError):
        runner.evaluate(**bad, output=tmp_path/"cal", phase="calibration")
    test = runner.evaluate(**kw, output=tmp_path/"test", phase="test", frozen=frozen)
    assert len(test) == 10
    summary = reporting.export(tmp_path/"test", samples=20)
    assert summary and (tmp_path/"test/quality_performance.png").stat().st_size > 100
    assert (tmp_path/"test/per_question.csv").exists()
    row_path = next((tmp_path/"test/checkpoints").glob("*.json"))
    value = read(row_path)
    value["payload"]["context"]["text"] = "corrupt"
    row_path.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ValueError, match="checkpoint"):
        runner.load_run(tmp_path/"test")


def test_e2e_separate_cache_gold_boundary_and_resume(tmp_path, environment):
    kw = environment
    runner.evaluate(**kw, output=tmp_path/"cal", phase="calibration")
    frozen = runner.freeze(tmp_path/"cal", tmp_path/"frozen.json")
    runner.evaluate(**kw, output=tmp_path/"test", phase="test", frozen=frozen)
    config = read(contracts.ROOT/"config/comparison/generation.json")
    config["model_revision"] = "fixture-v1"
    calls = []
    def backend(prompt, role):
        calls.append((prompt, role))
        if role == "generation":
            assert '"reference"' not in prompt
            return dict(value={"answer": "RNA uses ATP"}, usage={"prompt_tokens": 10, "completion_tokens": 3})
        return dict(value={key: .75 for key in generation.JUDGE_METRICS}, usage={"prompt_tokens": 20, "completion_tokens": 6})
    with pytest.raises(ValueError, match="отключён"):
        generation.run_e2e(tmp_path/"test", tmp_path/"disabled", config)
    with pytest.raises(InterruptedError):
        generation.run_e2e(tmp_path/"test", tmp_path/"e2e", config, backend=backend, stop_after=1)
    result = generation.run_e2e(tmp_path/"test", tmp_path/"e2e", config, backend=backend)
    count = len(calls)
    assert len(result) == 10
    assert generation.run_e2e(tmp_path/"test", tmp_path/"e2e", config, backend=backend) == result
    assert len(calls) == count
    assert generation.export_e2e(tmp_path/"e2e")
    config["seed"] += 1
    with pytest.raises(ValueError, match="Несовместимый"):
        generation.run_e2e(tmp_path/"test", tmp_path/"e2e", config, backend=backend)


def test_paired_alignment_and_cluster_ci(tmp_path, environment):
    kw = environment
    runner.evaluate(**kw, output=tmp_path/"cal", phase="calibration")
    frozen = runner.freeze(tmp_path/"cal", tmp_path/"frozen.json")
    rows = runner.evaluate(**kw, output=tmp_path/"test", phase="test", frozen=frozen)
    left = [r for r in rows if r["method"] == "bm25"]
    assert metrics.paired(left, left, "recall@20", 20)["high"] == 0
    right = deepcopy(left)
    right[0]["question_sha256"] = "different"
    with pytest.raises(ValueError, match="Несопоставимая"):
        metrics.paired(left, right, "recall@20", 20)


def test_ablations_fix_other_parameters(tmp_path, environment):
    kw = environment
    runner.evaluate(**kw, output=tmp_path/"cal", phase="calibration")
    frozen = runner.freeze(tmp_path/"cal", tmp_path/"frozen.json")
    rows = runner.evaluate(**kw, output=tmp_path/"ablation", phase="ablation", frozen=frozen)
    assert len(rows) == 22
    for row in rows:
        if row["method"] == "hybrid_graph_no_graph":
            assert row["profile"] == frozen["selected"]["hybrid_graph"]
            assert row["diagnostics"]["nodes_read"] == row["diagnostics"]["edges_read"] == 0
    reporting.export(tmp_path/"ablation", samples=20)
    assert (tmp_path/"ablation/ablations.json").exists()


@pytest.mark.parametrize("namespace", ["corpus500_random", "corpus500_balanced",
                                     "corpus500_paired_abstract", "corpus500_paired_fulltext"])
def test_all_corpus_namespaces_use_same_bfs(namespace, tmp_path, environment):
    corpus = deepcopy(environment["corpus"])
    corpus["namespace"] = namespace
    seal = make_graph(tmp_path, corpus)
    graph = adapters.GraphReplay(seal, corpus)
    graph.configure_linker(environment["encoder"], environment["tokenizer"])
    found, measured = graph.retrieve(contracts.Query("RNA"), environment["config"]["base"], {"text": "RNA"})
    assert found and measured["edges_read"] > 0


def test_api_budget_cache_and_resume_with_mock_transport(tmp_path):
    import httpx
    import threading
    from cgraph.corpus200_ragas_api import Groq, RateLimiter, Settings, Store, ProviderError
    config = read(contracts.ROOT/"config/comparison/generation.json")["api"]
    config.update(max_requests=1, max_tokens=2000, max_completion_tokens=30, prompt_token_overhead=0)
    settings = Settings(**config)
    calls = []
    def transport(request):
        calls.append(request)
        return httpx.Response(200, json=dict(choices=[dict(finish_reason="stop", message=dict(content='{"answer":"ok"}'))],
                                usage=dict(prompt_tokens=5, completion_tokens=2)))
    store = Store(tmp_path/"quota.sqlite3")
    limiter = RateLimiter(store, settings, threading.Event())
    encoding = SimpleNamespace(encode=lambda text, **kwargs: [1]*5)
    with httpx.Client(transport=httpx.MockTransport(transport)) as client:
        provider = Groq(client, limiter, encoding, 7)
        first = provider.complete("query")
        assert provider.complete("query") == first and len(calls) == 1
        with pytest.raises(ProviderError, match="бюджет"):
            provider.complete("other")
    assert limiter.stats()["prompt_tokens"] == 5
    assert limiter.stats()["completion_tokens"] == 2
    store.close()
    reopened = Store(tmp_path/"quota.sqlite3")
    assert RateLimiter(reopened, settings, threading.Event()).stats()["accounted_tokens"] == 7
    reopened.close()


def test_cli_without_installation():
    import subprocess
    import sys
    result = subprocess.run([sys.executable, str(contracts.ROOT/"scripts/comparative_retrieval.py"), "--help"],
                            capture_output=True, text=True, check=True)
    assert "seal-corpus" in result.stdout and "e2e" in result.stdout


def test_parallel_calibration_reuses_sequential_checkpoint(tmp_path, environment, monkeypatch):
    import threading

    original = tmp_path / "sequential"
    with pytest.raises(InterruptedError):
        runner.evaluate(**environment, phase="calibration", output=original, stop_after=1)
    old_file = next((original / "checkpoints").glob("*.json"))
    old_sha = file_sha(old_file)
    old_key = checked(old_file)["job_sha256"]
    target = tmp_path / "parallel"
    threads = set()
    ready = threading.Barrier(4)
    real_retrieve = runner.retrieve

    def observe(*args):
        threads.add(threading.get_ident())
        ready.wait(timeout=10)
        return real_retrieve(*args)

    with monkeypatch.context() as context:
        context.setattr(runner, "retrieve", observe)
        with pytest.raises(InterruptedError):
            runner.evaluate(**environment, phase="calibration", output=target, workers=4,
                            reuse_sequential=original, stop_after=4)
    assert len(threads) == 4
    rows = runner.evaluate(**environment, phase="calibration", output=target, workers=4, reuse_sequential=original)
    imported = next(row for row in rows if row["job_sha256"] == old_key)
    assert imported["execution_workers"] == 1 and imported["metrics"] == checked(old_file)["metrics"]
    assert file_sha(old_file) == old_sha
    assert {row["execution_workers"] for row in rows} == {1, 4}
    group = reporting.summarize(rows, samples=8)[f"{imported['method']}/{imported['profile_sha256']}/answerable"]
    assert group["latency"]["mean"] is None and group["peak_rss_bytes"] is None
    assert set(group["peak_rss_by_worker_count"]) == {1, 4}


def test_native_corpus200_publication_without_validation(tmp_path):
    adapters.scripts_on_path()
    from corpus_graph_payload import dumps
    from corpus_graph_v2_neo4j import count_payload
    from shared_concepts_v2_pipeline import write_checked

    corpus = dict(corpus="Corpus200", namespace="relex_corpus100_shared_concepts_v2",
                  documents=[doc("d1", "Unicode λ exact source")])
    root = tmp_path / "production"
    request = "a" * 64
    folder = root / "generations" / request
    catalog = folder / "catalog"
    catalog.mkdir(parents=True)
    for name in ("memberships.json", "ee.json"):
        write_checked(catalog / name, {"generation": "gen"})
    write_checked(catalog / "catalog.json", dict(generation="gen", status="complete", fingerprints={},
        event_seconds={}, state=dict(cc_counts={}, concepts=[], edges=[], events=[], nesting_rejected=[]),
        memberships_sha256=file_sha(catalog / "memberships.json"), ee_artifact_sha256=file_sha(catalog / "ee.json")))
    anchor = corpus["namespace"] + ":d1"
    catalog_sha = file_sha(catalog / "catalog.json")
    nodes = {anchor: dict(label="RELEXDocument", properties=dict(corpus["documents"][0], key=anchor,
        fingerprint="fp", namespace=corpus["namespace"], scv2_generation="gen", scv2_catalog_sha256=catalog_sha))}
    counts = count_payload(nodes, {})
    write_checked(folder / "payload.json", dict(nodes=nodes, edges={}, expected=counts, anchor=anchor,
        fingerprint="fp", generation="gen", catalog_sha256=catalog_sha))
    write_checked(folder / "source.json", dict(documents={"d1": corpus["documents"][0]}, resolution={"entities": {}}))
    write_checked(folder / "entities.json", {"entities": []})
    write_checked(folder / "inputs.json", dict(request=request, metadata={"research_graph": corpus["namespace"]},
        files_sha256={name: file_sha(folder / name) for name in ("entities.json", "source.json")}))
    report = dict(status="PASS", counts=counts, readback=dict(nodes=1, relationships=0,
        cross_namespace=0, sha256=sha256((dumps(nodes[anchor]) + "\n").encode()).hexdigest()))
    write_checked(folder / "verification.json", report)
    current = dict(request=request, generation="gen", anchor=anchor, fingerprint="fp", documents=1,
                   payload_sha256=file_sha(folder / "payload.json"))
    write_checked(root / "CURRENT.json", current)
    output = tmp_path / "seal.json"
    adapters.seal_graph(root, corpus, output)
    assert checked(output)["publication"] == "historical-phase-none"
    assert not (folder / "validation.json").exists()
    write_checked(folder / "validation.json", {"generation": "wrong"})
    with pytest.raises(ValueError, match="validation"):
        adapters.seal_graph(root, corpus, tmp_path / "bad-validation.json")
    write_checked(folder / "validation.json", {key: current[key] for key in ("request", "generation", "payload_sha256")})
    adapters.seal_graph(root, corpus, tmp_path / "staged.json")
    assert checked(tmp_path / "staged.json")["publication"] == "staged"
    report["readback"]["sha256"] = "bad"
    write_checked(folder / "verification.json", report)
    with pytest.raises(ValueError, match="read-back"):
        adapters.seal_graph(root, corpus, tmp_path / "bad-readback.json")
    marker = root / "CURRENT.json"
    marker.write_bytes(marker.read_bytes().replace(b'"fp"', b'"zz"'))
    with pytest.raises(ValueError, match="Corrupt checkpoint"):
        adapters.checked_graph(marker)


def test_feature_and_smoke_boundaries(tmp_path, environment, monkeypatch):
    from cgraph import query_analysis
    from cgraph.comparison.__main__ import features

    plan = environment["plan"]
    save(tmp_path / "plan.json", plan)
    calls = []

    def analyze(text):
        calls.append(text)
        return {"text": text, "mentions": []}

    monkeypatch.setattr(query_analysis, "E3_HASHES", {})
    monkeypatch.setattr(query_analysis, "QueryAnalyzer", lambda *_args, **_kw: SimpleNamespace(analyze=analyze))
    out = tmp_path / "features.json"
    features(SimpleNamespace(allow_local_models=True, model_root=tmp_path, cache=tmp_path / "cache",
                             plan=tmp_path / "plan.json", output=out, phase="calibration"))
    selected = [row for row in plan["questions"] if plan["split"]["assignments"][row["question_id"]] == "calibration"]
    assert calls == [row["question"] for row in selected]
    assert set(checked(out)["queries"]) == {digest(row["question"]) for row in selected}
    output = tmp_path / "run"
    result = runner.evaluate(**environment, phase="calibration", output=output, smoke=True)
    assert len(result) == 5
    assert {row["split"] for row in result} == {"calibration"}
    with pytest.raises(ValueError, match="Freeze"):
        runner.freeze(output, tmp_path / "frozen.json")
    with pytest.raises(ValueError, match="Smoke"):
        runner.evaluate(**environment, phase="test", output=tmp_path / "test", smoke=True)


def test_exact_source_split_uses_complete_components():
    rows = [question(f"q{i}-{j}", [f"d{i}"]) for i, size in enumerate((5, 3, 2)) for j in range(size)]
    for seed in range(10):
        assert contracts.audit_split(rows, contracts.split_questions(rows, seed, .5, exact=True))["questions"]["test"] == 5
    with pytest.raises(ValueError, match="ровно 4"):
        contracts.split_questions(rows, 7, .4, exact=True)


def test_context_packing_avoids_retokenizing_a_full_prefix(monkeypatch):
    tokenizer = adapters.TextTokenizer(fixture=True)
    candidates = [dict(document_id=f"W{i}", start=7, text="α beta tail " * 100) for i in range(25)]
    wrapped = tokenizer.count
    calls = []

    def count(text):
        calls.append(text)
        return wrapped(text)

    monkeypatch.setattr(tokenizer, "count", count)
    result = adapters.pack(candidates, tokenizer, 400, 20)
    assert max(map(len, calls[:-1])) <= len(candidates[0]["text"])
    tokenizer.separate_counts = False
    assert result == adapters.pack(candidates, tokenizer, 400, 20)
    assert result["tokens"] == 400
    assert result["windows"][-1]["end"] == 7 + len(result["windows"][-1]["text"])


def test_linker_pins_preserve_subdirectories(tmp_path):
    (tmp_path / "1_Pooling").mkdir()
    names = ("config.json", "model.safetensors", "tokenizer.json", "1_Pooling/config.json")
    pins = {}
    for name in names:
        path = tmp_path / name
        path.write_text(name, encoding="utf-8")
        pins[name] = file_sha(path)
    dense = dict(root=str(tmp_path), files=[dict(path=str(tmp_path / name), sha256=pins[name]) for name in names[:3]])
    adapters.verify_graph_model_files(pins, dense)
    (tmp_path / "1_Pooling/config.json").write_text("corrupt", encoding="utf-8")
    with pytest.raises(ValueError, match="1_Pooling/config.json"):
        adapters.verify_graph_model_files(pins, dense)


def test_mlflow_exports_only_aggregates_and_resumes(tmp_path, environment, monkeypatch):
    import contextlib
    import sys
    kw = environment
    runner.evaluate(**kw, output=tmp_path/"cal", phase="calibration")
    frozen = runner.freeze(tmp_path/"cal", tmp_path/"frozen.json")
    runner.evaluate(**kw, output=tmp_path/"test", phase="test", frozen=frozen)
    reporting.export(tmp_path/"test", samples=20)
    logged = []
    @contextlib.contextmanager
    def start_run(**kwargs):
        logged.append(("start", kwargs))
        yield SimpleNamespace(info=SimpleNamespace(run_id="fixture-run"))
    def artifact(path):
        path = Path(path)
        assert path.name not in ("manifest.json", "per_question.json", "results.json")
        if path.suffix != ".png":
            assert "RNA uses ATP" not in path.read_text(encoding="utf-8-sig")
            assert "reference_answer" not in path.read_text(encoding="utf-8-sig")
        logged.append(("artifact", path.name))
    fake = SimpleNamespace(set_tracking_uri=lambda uri: None, set_experiment=lambda name: None,
        start_run=start_run, log_params=lambda params: logged.append(("params", params)),
        set_tag=lambda *args: None, log_metrics=lambda values: logged.append(("metrics", values)),
        log_artifact=artifact)
    monkeypatch.setitem(sys.modules, "mlflow", fake)
    assert reporting.log_mlflow(tmp_path/"test", "http://fixture.invalid") == "fixture-run"
    assert reporting.log_mlflow(tmp_path/"test", "http://fixture.invalid") == "fixture-run"
    assert [value for kind, value in logged if kind == "start"][-1]["run_id"] == "fixture-run"
    with pytest.raises(ValueError, match="URI"):
        reporting.log_mlflow(tmp_path/"test", "http://other.invalid")


def test_mixed_cache_latencies_are_not_aggregated(tmp_path, environment):
    kw = environment
    rows = runner.evaluate(**kw, output=tmp_path/"cal", phase="calibration")
    sample = [deepcopy(row) for row in rows if row["method"] == "dense"]
    sample[0]["timing_mode"] = "embedding_miss"
    sample[1]["timing_mode"] = "embedding_hit_or_unused"
    summary = reporting.summarize(sample, samples=20)
    group = next(value for name, value in summary.items() if name.endswith("/answerable"))
    assert group["latency"]["mean"] is None
    assert len(group["latency_by_cache_state"]) == 2


def test_paired_transfer_requires_same_pdf_manifest(tmp_path, environment):
    kw = dict(environment)
    corpus = deepcopy(kw["corpus"])
    corpus.update(fixture=False, corpus="Corpus500-Abstract-Paired", source_manifest_sha256="new-pdf-snapshot")
    plan = deepcopy(kw["plan"])
    plan.update(question_source_corpus="Corpus500-FullText-Paired",
                question_source_documents={d["document_id"]: d["text_sha256"] for d in corpus["documents"]},
                question_source_manifest_sha256="old-pdf-snapshot")
    with pytest.raises(ValueError, match="paired manifest"):
        runner.evaluate(**dict(kw, corpus=corpus, plan=plan), output=tmp_path/"bad-transfer", phase="calibration")
