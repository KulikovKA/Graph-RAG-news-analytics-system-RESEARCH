"""Два последовательных каталога на первых 16 документах сохранённого Corpus200."""

from argparse import ArgumentParser
from collections import Counter
from functools import wraps
import json
from pathlib import Path
import tempfile
from time import perf_counter

import psutil

from cgraph.shared_concepts_v2 import Catalog, digest
from corpus_graph_v2_inputs import approved_config
import corpus_graph_payload
import shared_concepts_v2_pipeline as pipeline


def profile(bundle, manifest, output, verify_provenance=False):
    seal = pipeline.load_checked(bundle.with_name("inputs.json"))
    bundle_sha = pipeline.sha(bundle)
    if bundle_sha != seal["files_sha256"][bundle.name]:
        raise ValueError("Bundle checksum differs from the frozen source")
    entities = pipeline.read_entity_bundle(bundle)
    order = [row["document_id"] for row in pipeline.load_checked(manifest)["order"][:16]]
    selected = set(order)
    metadata = dict(recipe=seal["metadata"]["recipe"])
    assert selected <= {e.document_id for e in entities}
    times, counters = Counter(), Counter()
    process = psutil.Process()
    original_write = pipeline.write_checked

    def timed(owner, name):
        original = getattr(owner, name)

        @wraps(original)
        def wrapper(*args, **kwargs):
            started = perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                times[name] += perf_counter() - started
                if name in {"enqueue", "merge_next", "retry_nesting"}:
                    counters["peak_queue"] = max(counters["peak_queue"], len(args[0].queue))

        setattr(owner, name, wrapper)

    def write(path, data):
        started = perf_counter()
        original_write(path, data)
        if path.name == "checkpoint.json" or path.name.startswith("events-"):
            times["checkpoint_write"] += perf_counter() - started
            counters["checkpoint_bytes_written"] += path.stat().st_size
            counters["checkpoint_writes"] += 1
        else:
            times["other_write"] += perf_counter() - started

    for name in ("append", "initialize", "enqueue", "merge_next", "retry_nesting", "snapshot"):
        timed(Catalog, name)
    timed(pipeline, "ee_edges")
    pipeline.write_checked = write
    results = {}
    base = None
    sources = []
    for end in (8, 16):
        times.clear()
        counters.clear()
        rows = [e for e in entities if e.document_id in set(order[:end])]
        start, cpu, io = perf_counter(), sum(process.cpu_times()[:2]), process.io_counters()
        dest = output / str(end)
        result = pipeline.run_catalog(rows, approved_config(), "research:performance:corpus200", dest,
                                      metadata=metadata, base=base, threads=2, checkpoint_every=25,
                                      max_seconds=300)
        wall = perf_counter() - start
        after = process.io_counters()
        membership = pipeline.load_checked(dest / "memberships.json")["memberships"]
        for row in membership:
            del row["generation"]
        assert len({(row["entity_id"], row["concept_id"]) for row in membership}) == len(membership)
        ee = pipeline.load_checked(dest / "ee.json")
        results[end] = dict(
            wall=wall, cpu=sum(process.cpu_times()[:2])-cpu,
            io_read=after.read_bytes-io.read_bytes, io_write=after.write_bytes-io.write_bytes,
            peak_rss=result["peak_rss_bytes"], times=dict(times), counters=dict(counters),
            entities=len(rows), events=len(result["state"]["events"]), concepts=len(result["state"]["concepts"]),
            memberships=len(membership), artifact_bytes=sum(f.stat().st_size for f in dest.rglob("*.json")),
            catalog_sha=digest(result["state"]), memberships_sha=digest(membership),
            ee_sha=digest([ee["edges"], ee["metrics"]]), profiles_sha=digest(result["fingerprints"]),
            operations=result["statistics"]["operations"],
        )
        base = result
        sources.append({e.entity_id for e in rows})
    if verify_provenance:
        verify_facts(bundle, seal, order, sources, results)
    results["input_sha256"] = bundle_sha
    return results


def verify_facts(bundle, seal, order, sources, results):
    source_path = bundle.with_name("source.json")
    if pipeline.sha(source_path) != seal["files_sha256"][source_path.name]:
        raise ValueError("Source checksum differs from the frozen seal")
    source = pipeline.load_checked(source_path)
    payload = pipeline.load_checked(bundle.with_name("payload.json"))
    resolution = source["resolution"]
    factual_kinds = {"RELEX_REL", "RELEX_MENTIONS"}
    for (end, keys) in zip((8, 16), sources, strict=True):
        documents = {key: source["documents"][key] for key in order[:end]}
        mapping = {key: entity for key, entity in resolution["mapping"].items() if entity in keys}
        subset = dict(entities={key: resolution["entities"][key] for key in keys}, mapping=mapping,
                      relations=[row for row in resolution["relations"]
                                 if row["head_id"] in mapping and row["tail_id"] in mapping])
        nodes, edges = corpus_graph_payload.build_payload(
            pipeline.RESEARCH_GRAPH_NAMESPACE, payload["fingerprint"], documents, subset, (),
            dict(concepts=[], memberships=[]))
        expected = {key: row for key, row in payload["edges"].items()
                    if row["type"] in factual_kinds and row["head"] in nodes and row["tail"] in nodes}
        if edges != expected:
            raise ValueError("Factual edges or mention provenance differ from the frozen payload")
        for kind in sorted(factual_kinds):
            results[end][kind] = sum(row["type"] == kind for row in edges.values())
        results[end]["factual_sha"] = digest(edges)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--manifest", type=Path, default=pipeline.ROOT / "config/corpus200_manifest.json")
    parser.add_argument("--verify-provenance", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="scv2-profile-") as directory:
        print(json.dumps(profile(args.bundle, args.manifest, Path(directory), args.verify_provenance), ensure_ascii=False))


if __name__ == "__main__":
    main()
