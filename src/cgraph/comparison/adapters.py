"""Переиспользуемые baseline и файловый replay утверждённого BFS без Neo4j."""

from collections import defaultdict
from hashlib import sha256
import importlib.util
from pathlib import Path
import re
from time import perf_counter

import numpy as np
from tqdm import tqdm

from .contracts import validate_documents
from .storage import checked, digest, file_sha, revision, save

CHANNELS = {"bm25": ("bm25",), "dense": ("dense",), "hybrid": ("bm25", "dense"),
            "graph": ("graph",), "hybrid_graph": ("graph", "dense"),
            "hybrid_graph_no_graph": ("dense",)}


def main_primitives(root):
    root = Path(root).resolve()
    path = root / "src/app/services/retrieval_primitives.py"
    spec = importlib.util.spec_from_file_location("comparison_main_primitives", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    supports = [root / "src/app" / p for p in ("integrations/reranker_local.py", "domain/inference.py")]
    return module, {"commit": revision(root), "sha256": file_sha(path), "root": str(root),
                    "support_files_sha256": {str(p.relative_to(root)): file_sha(p) for p in supports}}


class TextTokenizer:
    def __init__(self, path=None, expected=None, *, fixture=False):
        self.fixture = fixture
        if fixture:
            self.identity = {"fixture": "unicode-whitespace-1"}
            self.tokenizer = None
        else:
            if not expected or file_sha(path) != expected:
                raise ValueError("Нужен закреплённый локальный tokenizer.json")
            from tokenizers import Tokenizer
            self.tokenizer = Tokenizer.from_file(str(path))
            self.tokenizer.no_padding()
            self.tokenizer.no_truncation()
            self.identity = {"tokenizer_sha256": expected}

    def offsets(self, text):
        if self.fixture:
            return [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
        return [(a, b) for a, b in self.tokenizer.encode(text, add_special_tokens=False).offsets if b > a]

    def count(self, text):
        return len(self.offsets(text))


class Encoder:
    """Симметричный E5/query recipe, как в существующих векторах Shared Concepts."""
    def __init__(self, recipe, cache, *, allow_models=False):
        self.recipe, self.cache, self.allow_models = recipe, cache, allow_models
        self.encoder = None
        self.hits = self.misses = 0
        if recipe.get("fixture"):
            self.description = {"fixture": "lexical-vectors-1"}
        else:
            self.description = recipe["model"]
            for item in self.description["files"]:
                if file_sha(item["path"]) != item["sha256"]:
                    raise ValueError("Изменились файлы E5")

    def encode(self, texts):
        def compute(text):
            if self.recipe.get("fixture"):
                terms = re.findall(r"\w+", text.lower())
                value = [0.0] * 16
                for term in terms:
                    value[int(sha256(term.encode()).hexdigest()[:8], 16) % 16] += 1
                if not any(value):
                    value[0] = 1
                return value
            if not self.allow_models:
                raise ValueError("Cache miss: локальные модели требуют --allow-local-models")
            if self.encoder is None:
                from cgraph.entity_linking import E5Encoder
                self.encoder = E5Encoder(self.description)
            return self.encoder.encode([text])[0].tolist()
        vectors = []
        for text in texts:
            value, hit = self.cache.get("embedding", [self.description, text], lambda: compute(text))
            self.hits += int(hit)
            self.misses += int(not hit)
            vectors.append(value)
        array = np.asarray(vectors, dtype=np.float64)
        if not len(texts):
            return array
        norms = np.linalg.norm(array, axis=1, keepdims=True)
        if not np.isfinite(array).all() or np.any(norms == 0):
            raise ValueError("Неверные embedding vectors")
        return array / norms

    def release(self):
        # Qwen запускается только после освобождения E5; модели не сосуществуют.
        if self.encoder is not None:
            self.encoder._model = None
            self.encoder._tokenizer = None
            self.encoder = None
            import gc
            gc.collect()


def build_index(corpus, tokenizer, encoder, chunk_tokens, output):
    if Path(output).exists() or type(chunk_tokens) is not int or chunk_tokens < 1:
        raise ValueError("Нужен новый индекс и положительный chunk_tokens")
    start = perf_counter()
    chunks = []
    for doc in tqdm(corpus["documents"], desc="Baseline chunks", unit="doc"):
        offsets = tokenizer.offsets(doc["text"])
        for i in range(0, len(offsets), chunk_tokens):
            left, right = offsets[i][0], offsets[min(i + chunk_tokens, len(offsets)) - 1][1]
            text = doc["text"][left:right]
            identity = [doc["document_id"], doc["text_sha256"], left, right]
            chunks.append(dict(id=digest(identity), document_id=doc["document_id"],
                               text_sha256=doc["text_sha256"], start=left, end=right, text=text))
    vectors = []
    for chunk in tqdm(chunks, desc="Baseline embeddings", unit="chunk"):
        vectors.append(encoder.encode([chunk["text"]])[0].tolist())
    result = dict(schema="comp-index-1", corpus_sha256=digest(corpus), tokenizer=tokenizer.identity,
                  chunk_tokens=chunk_tokens, chunks=chunks, vectors=vectors,
                  embedding=encoder.description, recipe=encoder.recipe, build_seconds=perf_counter()-start)
    save(output, result)
    return result


class Baseline:
    def __init__(self, index, corpus, tokenizer, encoder, primitives):
        if (index["corpus_sha256"] != digest(corpus) or index["tokenizer"] != tokenizer.identity
                or index["embedding"] != encoder.description):
            raise ValueError("Индекс не соответствует корпусу/tokenizer/model")
        self.chunks, self.encoder, self.primitives = index["chunks"], encoder, primitives
        docs = validate_documents(corpus["documents"])
        seen = set()
        for chunk in self.chunks:
            doc = docs[chunk["document_id"]]
            if (chunk["id"] in seen or doc["text"][chunk["start"]:chunk["end"]] != chunk["text"]
                    or doc["text_sha256"] != chunk["text_sha256"]
                    or digest([doc["document_id"], doc["text_sha256"], chunk["start"], chunk["end"]]) != chunk["id"]):
                raise ValueError("Повреждён baseline chunk")
            seen.add(chunk["id"])
        self.vectors = np.asarray(index["vectors"], dtype=np.float64)
        if (self.vectors.ndim != 2 or self.vectors.shape[0] != len(self.chunks)
                or not np.isfinite(self.vectors).all()
                or not np.allclose(np.linalg.norm(self.vectors, axis=1), 1, atol=1e-5)):
            raise ValueError("Повреждён dense index")

    def retrieve(self, channel, query, config):
        if channel == "bm25":
            scores = self.primitives.lexical_scores(query.text, [c["text"] for c in self.chunks])
            floor = 0
        elif channel == "dense":
            scores = self.vectors @ self.encoder.encode([query.text])[0]
            floor = config["cosine"]
        else:
            raise ValueError("Baseline не имеет доступа к графовому каналу")
        ordered = sorted(zip(self.chunks, map(float, scores), strict=True), key=lambda x: (-x[1], x[0]["id"]))
        return [dict(chunk, score=score) for chunk, score in ordered
                if score > floor or (channel == "dense" and score == floor)][:config["candidates"]], {
                    "candidates_examined": len(self.chunks), "nodes_read": 0, "edges_read": 0}


def seal_graph(graph_root, corpus, output):
    root = Path(graph_root).resolve()
    if Path(output).resolve().is_relative_to(root):
        raise ValueError("Graph seal должен находиться вне исходного графа")
    before = file_sha(root / "CURRENT.json")
    current = checked(root / "CURRENT.json")
    request = current["request"]
    if not re.fullmatch("[0-9a-f]{64}", request):
        raise ValueError("Некорректный graph request")
    folder = root / "generations" / request
    payload = checked(folder / "payload.json")
    validation = checked(folder / "validation.json")
    verification = checked(folder / "verification.json")
    if (file_sha(folder / "payload.json") != current["payload_sha256"]
            or payload["generation"] != current["generation"]
            or validation != dict(request=request, generation=current["generation"],
                                  payload_sha256=current["payload_sha256"])
            or verification["counts"]["nodes"]["RELEXDocument"] != len(corpus["documents"])):
        raise ValueError("Граф не полностью опубликован или не прошёл validation")
    if payload["catalog_sha256"] != file_sha(folder / "catalog/catalog.json"):
        raise ValueError("Граф отсоединён от каталога")
    inputs = checked(folder / "inputs.json")
    if inputs["request"] != request:
        raise ValueError("Неверный seal графовых входов")
    for name, pin in inputs["files_sha256"].items():
        if name not in ("entities.json", "source.json") or file_sha(folder / name) != pin:
            raise ValueError("Изменились входы графа")
    files = [root / "CURRENT.json"] + [folder / p for p in
        ("payload.json", "validation.json", "verification.json", "inputs.json", "source.json", "entities.json",
         "catalog/catalog.json", "catalog/memberships.json", "catalog/ee.json")]
    value = dict(schema="comp-graph-1", namespace=corpus["namespace"], corpus_sha256=digest(corpus),
                 folder=str(folder), generation=current["generation"], catalog_sha256=payload["catalog_sha256"],
                 files={str(p): file_sha(p) for p in files}, graph_bytes=(folder / "payload.json").stat().st_size)
    GraphReplay(value, corpus)
    if before != file_sha(root / "CURRENT.json") or Path(output).exists():
        raise ValueError("CURRENT изменился либо output уже существует")
    save(output, value)


class SnapshotTransaction:
    def __init__(self, payload, namespace):
        self.payload, self.namespace = payload, namespace
        self.adjacency = defaultdict(list)
        for key, edge in payload["edges"].items():
            if edge["type"] not in ("RELEX_REL", "HAS_SHARED_CONCEPT"):
                continue
            for endpoint in set((edge["head"], edge["tail"])):
                self.adjacency[endpoint].append((key, edge))
        for values in self.adjacency.values():
            values.sort(key=lambda pair: pair[0])

    def run(self, statement, **params):
        from cgraph.graph_retrieval import _GENERATION_QUERY, _V2_NODE_QUERY, _V2_ENTITY_ADJACENCY, _V2_CONCEPT_ADJACENCY
        if params["namespace"] != self.namespace:
            raise ValueError("Попытка чтения другого namespace")
        if statement == _GENERATION_QUERY:
            return [dict(fingerprint=self.payload["fingerprint"], generation=self.payload["generation"],
                         catalog_sha256=self.payload["catalog_sha256"])]
        if statement == _V2_NODE_QUERY:
            node = self.payload["nodes"].get(params["key"])
            return [dict(node=node["properties"], labels=[node["label"]])] if node and node["label"] == "RELEXEntity" else []
        if statement not in (_V2_ENTITY_ADJACENCY, _V2_CONCEPT_ADJACENCY):
            raise ValueError("Неизвестная операция локального replay")
        result = []
        for _, edge in self.adjacency.get(params["key"], [])[:params["limit"]]:
            head, tail = (self.payload["nodes"][edge[field]] for field in ("head", "tail"))
            result.append(dict(head=head["properties"], tail=tail["properties"], head_labels=[head["label"]],
                               tail_labels=[tail["label"]], kind=edge["type"], properties=edge["properties"]))
        return result


class GraphReplay:
    def __init__(self, seal, corpus):
        from cgraph.graph_retrieval import GraphRetriever, SharedConceptsGeneration
        if seal["namespace"] != corpus["namespace"] or seal["corpus_sha256"] != digest(corpus):
            raise ValueError("Граф принадлежит другому корпусу")
        for name, pin in seal["files"].items():
            if file_sha(name) != pin:
                raise ValueError(f"Изменилась проекция графа: {name}")
        self.seal, self.corpus = seal, corpus
        self.folder = Path(seal["folder"])
        self.payload = checked(self.folder / "payload.json")
        if (self.payload["generation"] != seal["generation"]
                or self.payload["catalog_sha256"] != seal["catalog_sha256"]):
            raise ValueError("Граф не соответствует зафиксированному поколению")
        self.documents = {node["properties"]["document_id"]: node["properties"]
                          for node in self.payload["nodes"].values() if node["label"] == "RELEXDocument"}
        if len(self.documents) != sum(n["label"] == "RELEXDocument" for n in self.payload["nodes"].values()):
            raise ValueError("Повторный document ID в графе")
        expected = validate_documents(corpus["documents"])
        if set(self.documents) != set(expected) or any(self.documents[key]["text"] != expected[key]["text"]
                or self.documents[key]["text_sha256"] != expected[key]["text_sha256"] for key in expected):
            raise ValueError("Графовые тексты/ID отличаются от baseline corpus")
        for key, node in self.payload["nodes"].items():
            if (node["properties"].get("namespace") != seal["namespace"]
                    or node["label"] not in ("RELEXDocument", "RELEXEntity", "RELEXConcept")
                    or node["properties"].get("key") != key
                    or node["properties"].get("fingerprint") != self.payload["fingerprint"]):
                raise ValueError("Некорректная вершина проекции")
        for key, edge in self.payload["edges"].items():
            if (edge["head"] not in self.payload["nodes"] or edge["tail"] not in self.payload["nodes"]
                    or edge["properties"].get("namespace") != seal["namespace"]
                    or edge["properties"].get("key") != key or edge["type"] == "SIMILAR_TO"):
                raise ValueError("Некорректное ребро проекции V2")
        generation = SharedConceptsGeneration(seal["generation"], seal["catalog_sha256"])
        self.retriever = GraphRetriever(None, namespace=seal["namespace"], generation=generation)
        self.transaction = SnapshotTransaction(self.payload, seal["namespace"])
        self.linker = None

    def configure_linker(self, encoder, tokenizer):
        from cgraph.entity_linking_v2 import EntityLinkerV2
        from cgraph.shared_concepts_v2 import Entity
        bundle = checked(self.folder / "entities.json")
        entities = [Entity.create(**row) for row in bundle["entities"]]
        metadata = checked(self.folder / "inputs.json")["metadata"]
        pinned = metadata["recipe"]["model_files_sha256"]
        actual = {Path(row["path"]).name: row["sha256"] for row in encoder.description["files"]}
        if not pinned.items() <= actual.items():
            raise ValueError("Linker и Dense используют разные файлы E5")
        # Штатный S1 контекст использует тот же tokenizer и точные offsets упоминаний.
        import sys
        scripts = str(Path(__file__).resolve().parents[3] / "scripts")
        if scripts not in sys.path:
            sys.path.insert(0, scripts)
        from link_corpus100 import QueryContexts
        self.linker = EntityLinkerV2(entities, encoder.description, QueryContexts(tokenizer.tokenizer),
                                   encoder=encoder, namespace=self.seal["namespace"])

    def retrieve(self, query, config, analysis):
        from cgraph.entity_linking_v2 import LinkingPolicy
        from cgraph.graph_retrieval import TraversalLimits
        from cgraph.evidence_extraction import extract_evidence
        if analysis["text"] != query.text or self.linker is None:
            raise ValueError("Нет query-only анализа/линковщика")
        policy = LinkingPolicy(config["cosine"], 0.5, config["initial_entities"], config["relevance_threshold"])
        seeds = self.linker.link(analysis, policy)["seeds"][:32]
        limits = TraversalLimits(max_hops=config["bfs_depth"], max_neighbors=config["neighbors"],
            max_relationships=config["edges"], max_candidates=config["candidates"], max_seeds=32)
        raw = self.retriever._retrieve(self.transaction, seeds, limits, seed_fair=False, mode="A", measure=True)
        evidence = extract_evidence(raw["paths"], self.documents, namespace=self.seal["namespace"],
                                    graph_fingerprint=raw["graph_fingerprint"])
        # Штатный C отбирает до пяти доказательных путей до общего ranking head.
        from cgraph.path_reranking import rerank_paths
        ranking = rerank_paths(query.text, raw, evidence, seeds, policy="C", top_k=5)
        evidence = [row["evidence"] for row in ranking["paths"]]
        results, seen = [], set()
        for bundle in evidence:
            if not bundle["navigation_valid"] or bundle["status"] != "valid":
                continue
            for edge in bundle["edges"]:
                for source in edge["source_relations"]:
                    for window in source["windows"]:
                        if window["status"] != "valid":
                            continue
                        identity = [window[k] for k in ("document_id", "text_sha256", "start", "end")]
                        key = digest(identity)
                        if key not in seen:
                            seen.add(key)
                            results.append(dict(id=key, **{k: window[k] for k in
                                ("document_id", "text_sha256", "start", "end", "text")}, score=1/(len(results)+1)))
        diagnostics = raw["diagnostics"]
        return results[:config["candidates"]], dict(candidates_examined=len(raw["paths"]),
            nodes_read=diagnostics["nodes_examined"], edges_read=diagnostics["relationships_examined"],
            limits_hit=diagnostics["limits_hit"])


def retrieve(method, query, config, baseline, primitives, graph=None, analysis=None, reranker=None):
    streams, diagnostics = [], {"candidates_examined": 0, "nodes_read": 0, "edges_read": 0}
    for channel in CHANNELS[method]:
        found, measured = (graph.retrieve(query, config, analysis) if channel == "graph"
                           else baseline.retrieve(channel, query, config))
        streams.append(found)
        for key in diagnostics:
            diagnostics[key] += measured[key]
    if len(streams) == 1:
        candidates = streams[0]
    else:
        by_id = {}
        for stream in streams:
            for row in stream:
                by_id.setdefault(row["document_id"], row)
        ranked = [list(dict.fromkeys(row["document_id"] for row in stream)) for stream in streams]
        fused = primitives.fuse_ranked_ids(ranked,
                    k=config["rrf_k"], weights=[config["fusion_weight"], 1.0])
        candidates = [dict(by_id[key], score=score) for key, score in fused]
    candidates = candidates[:config["candidates"]]
    if config["reranker"]:
        texts = [row["text"] for row in candidates]
        scores = (reranker(query.text, texts) if reranker else primitives.lexical_scores(query.text, texts))
        if len(scores) != len(texts) or not np.isfinite(scores).all():
            raise ValueError("Некорректные scores реранкера")
        candidates = [dict(row, score=score) for row, score in sorted(zip(candidates, scores, strict=True),
                      key=lambda pair: (-pair[1], pair[0]["id"]))]
    # Дополнительный relevance gate для baseline вычисляется только из query/text.
    if config["relevance_threshold"] is not None and candidates:
        vectors = baseline.encoder.encode([row["text"] for row in candidates])
        scores = vectors @ baseline.encoder.encode([query.text])[0]
        candidates = [row for row, score in zip(candidates, scores, strict=True)
                      if score >= config["relevance_threshold"]]
    return candidates, diagnostics


def pack(candidates, tokenizer, budget, top_k):
    windows, seen, text = [], set(), ""
    for row in candidates:
        if row["document_id"] in seen:
            continue
        if len(seen) == top_k:
            break
        piece = dict(row)
        prefix = ("\n\n" if text else "") + f"[{row['document_id']}] "
        offsets = tokenizer.offsets(row["text"])
        while offsets and tokenizer.count(text + prefix + row["text"][:offsets[-1][1]]) > budget:
            offsets.pop()
        if not offsets:
            continue
        piece["text"] = row["text"][:offsets[-1][1]]
        piece["end"] = row["start"] + len(piece["text"])
        windows.append(piece)
        text += prefix + piece["text"]
        seen.add(row["document_id"])
    return dict(document_ids=[row["document_id"] for row in windows], windows=windows,
                text=text, tokens=tokenizer.count(text))
