"""Сборка контрольного Shared Concepts V2 из готовых фактов и Name/S1-векторов Corpus30."""
from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter

from filelock import FileLock

import append_corpus30 as append
import corpus_graph_v2 as v2
import corpus_graph_v2_neo4j as publication
from build_corpus_graph import load_checkpoint, sha, stamp
from cgraph.ner_v2.io import read_documents
from cgraph.retrieval_types import CORPUS30_SHARED_CONCEPTS_V2_NAMESPACE as NAMESPACE
from cgraph.shared_concepts_v2 import digest
from corpus_graph_v2_inputs import Inputs, delta_identity
from run_shared_concepts_v2 import limits, resource_options
from shared_concepts_v2_pipeline import ROOT, check_windows, load_checked, run_catalog, write_checked

OUTPUT = ROOT / "artifacts" / NAMESPACE


def control_inputs(delta, cached, source_pointer):
    source = delta / "documents.jsonl"
    if sha(source) != append.LOCKED[append.SOURCE]:
        raise ValueError("The control requires the exact historical Corpus30 source file")
    locked = delta_identity(delta)
    if cached.metadata["delta"] != locked:
        raise ValueError("Cached vectors and historical ER belong to different input artifacts")
    documents = {doc["document_id"]: doc for doc in read_documents(source)}
    resolution = load_checkpoint(delta / "entity_resolution.json", {"stage": "entity_resolution"}, lambda _: None)
    if resolution is None:
        raise ValueError("Invalid historical ER checkpoint")
    vectors = [entity for entity in cached.entities if entity.document_id in documents]
    by_id = {entity.entity_id: entity for entity in vectors}
    current = cached.source["resolution"]
    if (len(documents), len(vectors), len(by_id), len(resolution["mapping"]), len(resolution["relations"])) != (
            30, 811, 811, 993, 1490) or by_id.keys() != resolution["entities"].keys():
        raise ValueError("Historical control requires 30 documents, 811 entities, 993 original entities and 1490 facts")
    if (any(doc != cached.source["documents"][key] for key, doc in documents.items())
            or any(row != current[part][key] for part in ("mapping", "entities") for key, row in resolution[part].items())
            or resolution["relations"] != [row for row in current["relations"] if row["document_id"] in documents]):
        raise ValueError("Frozen Corpus30 documents, entities or facts differ from the verified append")
    recipe = cached.metadata["recipe"]
    if any(entity.recipe_hash != digest(recipe) for entity in vectors):
        raise ValueError("Name/S1 vector recipe mismatch")
    check_windows([e.profile for e in vectors],
                  [dict(entity_id=e.entity_id, contexts=json.loads(e.windows_json)) for e in vectors], documents)
    metadata = dict(corpus="Corpus30", research_graph=NAMESPACE, recipe=recipe, delta=locked,
                    vectors_source={key: source_pointer[key] for key in ("generation", "request")},
                    entity_index_sha256=digest({key: e.fingerprint for key, e in sorted(by_id.items())}))
    return Inputs(dict(documents=documents, resolution=resolution), vectors, metadata)


def publish(driver, target, delta, output, options):
    started = perf_counter()
    source_current = v2.OUTPUT / "CURRENT.json"
    pointer = load_checked(source_current)
    if pointer["target"] != target.record():
        raise ValueError("Unexpected physical Neo4j target")
    cache_folder = v2.OUTPUT / "generations" / pointer["request"]
    cached = v2.stored_inputs(cache_folder, pointer["request"])
    inputs = control_inputs(delta, cached, pointer)
    del cached
    configuration = v2.approved_config()
    request = digest(dict(target=target.record(), config=sha(v2.APPROVED), metadata=inputs.metadata,
                          code=sha(Path(__file__)), threads=options["threads"]))
    current_path = output / "CURRENT.json"
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(output / ".lock", timeout=0):
        current = load_checked(current_path) if current_path.exists() else None
        if current is not None and current["request"] != request:
            raise ValueError("Control namespace already has a different immutable generation")
        folder = output / "generations" / request
        folder.mkdir(parents=True, exist_ok=True)
        inputs = v2.prepare_inputs(folder, request, lambda: inputs)
        if (folder / "payload.json").is_file():
            payload = v2.saved_payload(folder, current)
        else:
            catalog_dir = folder / v2.CATALOG
            run_catalog(inputs.entities, configuration, f"research:corpus30:{NAMESPACE}", catalog_dir,
                        metadata=inputs.metadata, **options)
            catalog = load_checked(catalog_dir / "catalog.json")
            if (catalog["identity"]["parent"] is not None
                    or sha(catalog_dir / "memberships.json") != catalog["memberships_sha256"]):
                raise ValueError("Control must use an independent catalog with verified memberships")
            payload = v2.assemble(inputs, catalog, load_checked(catalog_dir / "memberships.json"),
                                  sha(catalog_dir / "catalog.json"), namespace=NAMESPACE)
            write_checked(folder / "payload.json", payload)
        nodes, edges = payload["nodes"], payload["edges"]
        counts = publication.count_payload(nodes, edges)
        if (counts != payload["expected"] or counts["nodes"].get("RELEXDocument") != 30
                or counts["nodes"].get("RELEXEntity") != 811 or counts["relationships"].get("RELEX_REL") != 1490
                or set(counts["relationships"]) - set(publication.V2_RELATIONSHIP_TYPES)
                or any(row["properties"]["namespace"] != NAMESPACE or not key.startswith(NAMESPACE + ":")
                       for table in (nodes, edges) for key, row in table.items())):
            raise ValueError("Unexpected control graph inventory or namespace")
        if current:
            with driver.session(database=target.database) as session:
                readback, _ = session.execute_read(v2.graph.verify_neo4j, NAMESPACE, nodes, edges)
            return dict(status="PASS", counts=counts, readback=readback, generation=payload["generation"])
        result = v2.graph.import_neo4j(driver, target.database, NAMESPACE, nodes, edges,
                                      relationship_types=publication.V2_RELATIONSHIP_TYPES)
        if load_checked(source_current) != pointer:
            raise ValueError("Source CURRENT changed during import")
        verification = result | dict(counts=counts, generation=payload["generation"], request=request,
                                     verified_at=stamp(), wall_seconds=perf_counter() - started)
        write_checked(folder / "verification.json", verification)
        write_checked(current_path, dict(request=request, generation=payload["generation"],
                                         payload_sha256=sha(folder / "payload.json"), target=target.record()))
        return verification


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--neo4j-env", type=Path)
    parser.add_argument("--allow-shared-neo4j", action="store_true")
    resource_options(parser)
    args = parser.parse_args(argv)
    shared = load_checked(v2.OUTPUT / "CURRENT.json")["target"]
    target = publication.Target(**shared, allow_shared_neo4j=args.allow_shared_neo4j)
    print("ПРЕДУПРЕЖДЕНИЕ: ПОСТРОЕНИЕ КОНТРОЛЬНОГО КАТАЛОГА И ПРОВЕРКА NEO4J МОГУТ ЗАНЯТЬ ВРЕМЯ.",
          flush=True)
    with publication.connect(target, args.neo4j_env) as driver:
        result = publish(driver, target, append.WORK / "delta", OUTPUT, limits(args))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
