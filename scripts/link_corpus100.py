"""Поиск seeds в опубликованном поколении Corpus100 без подключения к Neo4j."""
from argparse import ArgumentParser
import json
from pathlib import Path
import re

from tokenizers import Tokenizer

from benchmark_contextual_shared_concepts import MODEL as DEFAULT_MODEL
from build_corpus_graph import sha
from contextual_shared_concepts import DocumentWindows, fit_window
from corpus_graph_v2 import OUTPUT as GRAPH_ROOT, stored_inputs
from shared_concepts_v2_pipeline import RECIPE, REVISION, WINDOW, load_checked
from cgraph.entity_linking_v2 import NAMESPACE, EntityLinkerV2, LinkingPolicy
from cgraph.ner_v2.io import validate_span
from cgraph.query_analysis import QueryAnalyzer
from cgraph.retrieval_types import CORPUS30_SHARED_CONCEPTS_V2_NAMESPACE, SHARED_CONCEPTS_V2_NAMESPACES
from cgraph.search_profile import SEARCH_PROFILE
from cgraph.shared_concepts_v2 import MODEL, digest


class QueryContexts:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, query):
        text = query["text"]
        windows = DocumentWindows(text)
        result = []
        for mention in query["mentions"]:
            name, start, end = (mention[key] for key in ("surface_text", "start", "end"))
            validate_span(text, start, end, name)
            left, right = windows.window(WINDOW, start, end)
            lo, hi = fit_window(self.tokenizer, text, name, left, right, start, end)
            result.append(f"{name}. {text[lo:hi]}")
        return result


def load_generation(graph_root: Path, *, include_publication: bool = False):
    current_path = graph_root / "CURRENT.json"
    current = load_checked(current_path)
    request = current["request"]
    if not re.fullmatch(r"[0-9a-f]{64}", request):
        raise ValueError("Invalid graph generation request ID")
    folder = graph_root / "generations" / request
    inputs = stored_inputs(folder, request)
    catalog_path = folder / "catalog" / "catalog.json"
    catalog_sha256 = sha(catalog_path) if include_publication else None
    catalog = load_checked(catalog_path)
    verification = load_checked(folder / "verification.json")
    recipe = inputs.metadata["recipe"]
    fingerprints = {entity.entity_id: entity.fingerprint for entity in inputs.entities}
    documents = inputs.source["documents"]
    namespace = inputs.metadata["research_graph"]
    if (namespace not in SHARED_CONCEPTS_V2_NAMESPACES
            or catalog["generation"] != current["generation"] or catalog["status"] != "complete"
            or verification["status"] != "PASS" or fingerprints != catalog["fingerprints"]
            or len(fingerprints) != len(inputs.entities)
            or fingerprints.keys() != inputs.source["resolution"]["entities"].keys()
            or any(entity.document_id not in documents for entity in inputs.entities)):
        raise ValueError("Entity bundle differs from the published Corpus100 generation")
    recipe_hash = digest(recipe)
    if (recipe["model"] != MODEL or recipe["revision"] != REVISION or recipe["tokenizer_revision"] != REVISION
            or recipe["window"] != WINDOW or recipe["embedding"] != RECIPE
            or not {"tokenizer.json", "model.safetensors", "config.json"} <= recipe["model_files_sha256"].keys()
            or any(entity.recipe_hash != recipe_hash for entity in inputs.entities)):
        raise ValueError("Corpus100 vectors do not match the supported E5/S1 recipe")
    if load_checked(current_path) != current:
        raise ValueError("Corpus100 CURRENT changed during loading, retry with the new generation")
    if namespace == CORPUS30_SHARED_CONCEPTS_V2_NAMESPACE and (len(documents), len(inputs.entities)) != (30, 811):
        raise ValueError("Control generation requires 30 documents and 811 entities")
    snapshot = dict(namespace=namespace, generation=current["generation"], request=request,
                    payload_sha256=current["payload_sha256"], recipe_sha256=recipe_hash,
                    entity_index_sha256=digest(fingerprints), entity_count=len(inputs.entities),
                    document_count=len(documents))
    if include_publication:
        counts = verification["counts"]["nodes"]
        if (counts["RELEXDocument"] != len(documents) or counts["RELEXEntity"] != len(inputs.entities)
                or sha(catalog_path) != catalog_sha256):
            raise ValueError("Published node counts or catalog checksum differ from local inputs")
        snapshot.update(target=current["target"], catalog_sha256=catalog_sha256)
    return inputs, snapshot


def build_linker(inputs, model_path: Path, *, encoder=None):
    tokenizer = model_path / "tokenizer.json"
    model = dict(root=str(model_path), tokenizer=str(tokenizer), files=[
        dict(path=str(model_path / name), sha256=digest)
        for name, digest in inputs.metadata["recipe"]["model_files_sha256"].items()
    ])
    raw_tokenizer = Tokenizer.from_file(str(tokenizer))
    raw_tokenizer.no_padding()
    raw_tokenizer.no_truncation()
    if encoder is not None and encoder.description != model:
        raise ValueError("Cannot share an encoder across different pinned E5 files")
    return EntityLinkerV2(inputs.entities, model, QueryContexts(raw_tokenizer), encoder=encoder,
                          namespace=inputs.metadata["research_graph"])


def add_linking_arguments(parser):
    baseline = SEARCH_PROFILE.linking
    parser.add_argument("--threshold-name", type=float, default=baseline.threshold_name)
    parser.add_argument("--alpha", type=float, default=baseline.alpha)
    parser.add_argument("--top-k", type=int, default=baseline.top_k)
    parser.add_argument("--threshold-score", type=float, default=baseline.threshold_score)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--graph-root", type=Path, default=GRAPH_ROOT)
    parser.add_argument("--e5-model", type=Path, default=DEFAULT_MODEL)
    add_linking_arguments(parser)
    args = parser.parse_args()
    policy = LinkingPolicy(args.threshold_name, args.alpha, args.top_k, args.threshold_score)
    inputs, snapshot = load_generation(args.graph_root)
    linker = build_linker(inputs, args.e5_model)
    result = linker.link(QueryAnalyzer(threshold=SEARCH_PROFILE.gliner_threshold).analyze(args.question), policy)
    print(json.dumps(result | {"graph": snapshot}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
