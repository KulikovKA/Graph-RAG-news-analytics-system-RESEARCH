"""Пакетная сборка готовых Corpus500 штатными компонентами графа."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import signal
from time import perf_counter

import corpus500_progress
from corpus500_compat import compatible_policy
corpus500_progress.install()

import psutil
from filelock import FileLock
from tqdm import tqdm

import research_corpus_increment as increment
import corpus_graph_v2 as v2
import corpus_graph_v2_neo4j as db
from corpus_graph_v2_inputs import delta_identity
from cgraph.ner_v2.io import read_documents
from shared_concepts_v2_pipeline import load_checked, write_checked
from shared_concepts_v2_pipeline import source_identity
from corpus_graph_v2_inputs import runtime_vector_recipe
from run_shared_concepts_v2 import limits, resource_options

ROOT = increment.upstream.ROOT
PIN = ROOT / "config/corpus500_graph_inputs.json"
PHASES = increment.PHASES[1:]
OUTPUT = ROOT / "artifacts/corpus500_graphs"
WORK = Path(os.environ.get("SCV2_CHECKPOINT_DIR", str(OUTPUT / "work"))) / "corpus500"


def snapshot(corpus, input_root):
    pinned = json.loads(PIN.read_text(encoding="utf-8"))
    all_docs = {}
    for variant, name in (("random", "Corpus500-Random"), ("balanced", "Corpus500-Balanced")):
        folder = input_root / pinned["run"] / name
        manifest_path = folder / "manifest.json"
        if increment.upstream.sha(manifest_path) != pinned[variant]["manifest_sha256"]:
            raise ValueError("Corpus500 manifest changed")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        path = folder / "documents.jsonl"
        if (manifest["corpus"] != name or manifest["count"] != 500
                or increment.upstream.sha(path) != manifest["files_sha256"]["documents.jsonl"]):
            raise ValueError("Corpus500 document snapshot changed")
        docs = read_documents(path)
        if len(docs) != 500 or len({d["document_id"] for d in docs}) != 500:
            raise ValueError("Expected 500 unique documents")
        all_docs[variant] = docs
    former = increment.corpus200_documents()
    groups = [set(d["document_id"] for d in docs) for docs in (*all_docs.values(), former)]
    if any(groups[i] & groups[j] for i in range(3) for j in range(i)):
        raise ValueError("Corpus snapshots overlap")
    return all_docs[corpus], pinned[corpus]


def current(output):
    path = output / "CURRENT.json"
    return load_checked(path) if path.exists() else None


def policy_for(corpus, namespace, pin, size, batches, options):
    sources = (Path(__file__), Path(v2.__file__), Path(db.__file__), Path(increment.__file__),
               Path(corpus500_progress.__file__), Path(__file__).with_name("research_corpus500_launch.py"),
               Path(increment.upstream.__file__), Path(__file__).with_name("corpus500_relex.py"))
    code = {p.name: increment.upstream.sha(p) for p in sources}
    if corpus in ("random", "balanced"):
        scope_lock = json.loads(Path(__file__).with_name("corpus500_paired_scope_lock.json").read_text(
            encoding="utf-8"))
        # Разрешаем только проверенный переход, добавляющий отдельные namespaces.
        if scope_lock["paired"].items() <= code.items():
            code.update(scope_lock["baseline"])
    return dict(corpus=corpus, namespace=namespace, pin=pin, batch_size=size, batches=batches,
                workers=1, options=options, approved_sha256=increment.upstream.sha(v2.APPROVED),
                runtime=source_identity(), vector_recipe=runtime_vector_recipe(),
                code_sha256=code)


def batch_phase(output, namespace, documents, batch, size, phase, policy, options, *, connect,
                model=increment.E5):
    folder = output / f"batch-{batch:02}"
    folder.mkdir(parents=True, exist_ok=True)
    context_path = folder / "stages.json"
    context = load_checked(context_path) if context_path.exists() else None
    lower, upper = size * (batch - 1), size * batch
    now = current(output)
    if context is None:
        if phase != PHASES[0] or (now["documents"] if now else 0) != lower:
            raise ValueError("Batches and phases must run sequentially")
        if now and now["target"] != db.CORPUS200_TARGET.record():
            raise ValueError("Unexpected Neo4j target")
        with connect(db.CORPUS200_TARGET) as driver, driver.session(database=db.SHARED_DATABASE) as session:
            if now:
                payload = v2.saved_payload(output / "generations" / now["request"], now)
                actual = session.execute_read(db.verify, payload, namespace)["counts"]
            else:
                actual = session.execute_read(db.isolated, namespace)
            if actual["nodes"].get("RELEXDocument", 0) != lower or (not lower and any(actual.values())):
                raise ValueError("Unexpected Neo4j namespace baseline")
        context = dict(policy=policy, parent=now, completed=[])
        write_checked(context_path, context)
    if not compatible_policy(context["policy"], policy):
        raise ValueError("Batch checkpoint configuration changed")
    completed = context["completed"]
    index = PHASES.index(phase)
    if completed != list(PHASES[:len(completed)]) or index > len(completed):
        raise ValueError("Previous phases are incomplete")
    if index < len(completed):
        return load_checked(folder / "progress.json")
    parent = context["parent"]
    delta = folder / "delta"
    plan = delta_identity(delta) if (delta / "manifest.json").exists() else None
    replay = (phase == "publish" and now and plan
              and now["request"] == v2.graph_request(db.CORPUS200_TARGET, plan, namespace))
    if now != parent and not replay:
        raise ValueError("Pinned parent changed")
    report = increment.Report(folder / "progress.json", context["policy"], increment.emit)
    if context["policy"] != policy:
        report.values["resume_runtime"] = policy
    report.enter(phase)
    cpu_start = cpu_seconds()
    started = perf_counter()
    succeeded = False
    with increment.upstream.MemorySampler() as sampler:
        try:
            if phase in ("ner", "re", "er"):
                config = increment.upstream.configure(options["threads"])
                config.update(workers=1, namespace=namespace)
                increment.prepare_delta(folder, parent and parent["generation"], documents[lower:upper],
                                        config, 1, report, phase=phase)
            else:
                if plan is None:
                    raise ValueError("ER delta is incomplete")
                with connect(db.CORPUS200_TARGET) as driver:
                    result = v2.run_graph(
                        driver, db.CORPUS200_TARGET, output, v2.approved_config(), options,
                        delta=delta, model=model, phase=phase, namespace=namespace,
                        corpus200_order=[(d["document_id"], d["text_sha256"]) for d in documents[:upper]],
                        checkpoint_dir=WORK / namespace, publish_progress=report.progress)
                if phase in ("validation", "publish"):
                    counts = result["counts"]
                    if (counts["nodes"].get("RELEXDocument", 0) != upper
                            or counts["relationships"].get("SIMILAR_TO", 0)):
                        raise ValueError("Unexpected graph projection")
                    report.values["metrics"] = dict(
                        documents_new=size, documents_total=upper,
                        entities_total=counts["nodes"].get("RELEXEntity", 0),
                        concepts_total=counts["nodes"].get("RELEXConcept", 0),
                        relations_total=counts["relationships"].get("RELEX_REL", 0),
                        mentions_total=counts["relationships"].get("RELEX_MENTIONS", 0),
                        memberships_total=counts["relationships"].get("HAS_SHARED_CONCEPT", 0))
            report.progress(phase, 1, 1, force=True)
            succeeded = True
        except (Exception, KeyboardInterrupt) as error:
            report.values["failure"] = increment.safe_failure(error, phase)
            if phase == "re" and "document_failure" in report.values:
                report.values["failure"].update(report.values["document_failure"])
            report.save("failed")
            raise
        finally:
            report.values["peak_rss_bytes"] = max(report.values.get("peak_rss_bytes", 0), sampler.peak)
            cpu = report.values.setdefault("stage_cpu_seconds", {})
            cpu[phase] = cpu.get(phase, 0) + max(0, cpu_seconds() - cpu_start)
            report.values["last_phase_wall_seconds"] = perf_counter() - started
            report.save("failed" if not succeeded else "complete" if phase == "publish" else "running")
    report.values.pop("failure", None)
    report.values.pop("document_failure", None)
    report.save("complete" if phase == "publish" else "running")
    if phase == "publish":
        report.values["generation"] = current(output)["generation"]
        write_checked(folder / "result.json", report.values)
    completed.append(phase)
    write_checked(context_path, context)
    return report.values


def cpu_seconds():
    times = psutil.Process().cpu_times()
    return sum(getattr(times, name, 0) for name in ("user", "system", "children_user", "children_system"))


def run(corpus, input_root, options, *, smoke=None, stop_after=None, execute_phase=None):
    if execute_phase is None:
        from research_corpus500_launch import phase_subprocess
        execute_phase = phase_subprocess
    documents, pin = snapshot(corpus, input_root)
    namespace = f"corpus500_{corpus}" if smoke is None else f"corpus500_smoke_{smoke}_{corpus}"
    import re
    if not re.fullmatch(r"corpus500_(?:random|balanced|smoke_[a-z0-9_]{1,48})", namespace):
        raise ValueError("Invalid namespace")
    size, batches = (50, 10) if smoke is None else (1, 2)
    output = OUTPUT / namespace
    output.mkdir(parents=True, exist_ok=True)
    policy = policy_for(corpus, namespace, pin, size, batches, options)
    with FileLock(WORK.parent / "corpus500-heavy.lock", timeout=0), FileLock(output / ".increment.lock", timeout=0):
        for batch in tqdm(range(1, batches + 1), desc=f"{namespace} documents", unit="batch"):
            corpus500_progress.BATCH = f"{namespace} batch={batch:02}/{batches:02}"
            for phase in PHASES:
                execute_phase(output, namespace, documents, batch, size, phase, policy, options,
                              connect=db.connect_shared_docker)
                if stop_after == f"{batch}:{phase}":
                    raise RuntimeError("Intentional smoke interruption after durable stage checkpoint")
        marker = current(output)
        with db.connect_shared_docker(db.CORPUS200_TARGET) as driver, driver.session(database=db.SHARED_DATABASE) as session:
            payload = v2.saved_payload(output / "generations" / marker["request"], marker)
            session.execute_read(db.verify, payload, namespace)
        summary = aggregate(output, batches, policy)
        write_checked(output / "result.json", summary)
        print("CORPUS500_RESULT " + str(output / "result.json"), flush=True)
        return summary


def aggregate(output, batches, policy):
    reports = [load_checked(output / f"batch-{batch:02}" / "result.json") for batch in range(1, batches + 1)]
    result = dict(configuration=policy, metrics=reports[-1]["metrics"], status="complete",
                  generation=current(output)["generation"], stage_seconds={}, stage_cpu_seconds={},
                  peak_rss_bytes=max(r["peak_rss_bytes"] for r in reports))
    for key in ("stage_seconds", "stage_cpu_seconds"):
        for report in reports:
            for stage, seconds in report[key].items():
                result[key][stage] = result[key].get(stage, 0) + seconds
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", choices=("random", "balanced"), required=True)
    parser.add_argument("--input-root", type=Path, default=Path("/opt/corpus500-output"))
    parser.add_argument("--smoke")
    parser.add_argument("--stop-after")
    resource_options(parser)
    parser.set_defaults(threads=2, max_rss_mib=8192, max_seconds=21600)
    args = parser.parse_args()
    if args.stop_after and not args.smoke:
        parser.error("--stop-after is allowed only for isolated smoke")
    WORK.mkdir(parents=True, exist_ok=True)
    print("ПРЕДУПРЕЖДЕНИЕ: ПОСЛЕДОВАТЕЛЬНОЕ ПОСТРОЕНИЕ ГРАФА МОЖЕТ ЗАНЯТЬ ДЛИТЕЛЬНОЕ ВРЕМЯ", flush=True)
    try:
        run(args.corpus, args.input_root, limits(args), smoke=args.smoke, stop_after=args.stop_after)
    except (Exception, KeyboardInterrupt) as error:
        print(f"CORPUS500_FAILURE {type(error).__name__}: {error}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, increment.interrupted)
    raise SystemExit(main())
