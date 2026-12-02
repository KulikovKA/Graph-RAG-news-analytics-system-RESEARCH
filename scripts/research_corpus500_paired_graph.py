"""Два графа на одном замороженном входе Corpus500 Paired."""

from argparse import ArgumentParser
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
from time import perf_counter

import research_corpus500_graph as engine
from cgraph import corpus500_paired as paired
from cgraph import corpus500_paired_graph as inputs
from cgraph.common import file_sha256, fingerprint
from filelock import FileLock
from shared_concepts_v2_pipeline import load_checked, write_checked
from tqdm import tqdm

WORK = engine.WORK.parent / "corpus500-paired"
PHASES = engine.PHASES


def namespace(variant, smoke):
    if smoke is None:
        return f"corpus500_paired_{variant}"
    return f"corpus500_smoke_paired_{smoke}_{variant}"


def paths(args):
    name = namespace(args.variant, args.smoke)
    scope = "smoke" if args.smoke else "full"
    work = WORK / "snapshots" / args.source_sha256 / scope / fingerprint(inputs.extractor())
    return work, WORK / "graphs" / name, name


def graph_policy(args, work, name, size, batches):
    pin = dict(source_sha256=args.source_sha256,
               paired_manifest_sha256=file_sha256(work / "manifest.json"))
    policy = engine.policy_for(f"paired_{args.variant}", name, pin, size, batches, engine.limits(args))
    policy["code_sha256"][Path(__file__).name] = file_sha256(Path(__file__))
    recipe = engine.increment.upstream.configure(policy["options"]["threads"])
    recipe.pop("namespace")
    policy["extraction_recipe"] = recipe | {"workers": policy["workers"]}
    return policy


def scope_seal(path, policy, *, create=False):
    shared = {key: value for key, value in policy.items() if key not in {"corpus", "namespace"}}
    if path.exists():
        if load_checked(path) != shared:
            raise ValueError("The paired graphs must share the same source and model recipe")
    elif create:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_checked(path, shared)
    else:
        raise ValueError("Missing paired scope seal")


def scope_path(args):
    scope = f"smoke-{args.smoke}" if args.smoke else "full"
    return WORK / "scopes" / f"{scope}.json"


def phase_worker(args, size, batches):
    if (os.environ.get("CORPUS500_PHASE_PARENT") != str(os.getppid())
            or args.batch is None or not 1 <= args.batch <= batches):
        raise ValueError("Phase worker requires the parent holding the corpus locks")
    work, output, name = paths(args)
    policy = graph_policy(args, work, name, size, batches)
    if os.environ["CORPUS500_PAIRED_MANIFEST"] != policy["pin"]["paired_manifest_sha256"]:
        raise ValueError("Pair manifest changed during build")
    scope_seal(scope_path(args), policy)
    manifest = paired.checked(work / "manifest.json")
    if manifest["count"] != size * batches or manifest["source_sha256"] != args.source_sha256:
        raise ValueError("Invalid prepared pair manifest")
    docs = inputs.documents(work, manifest, args.variant, args.batch, size, args.phase_worker)
    engine.corpus500_progress.BATCH = f"{name} batch={args.batch:02}/{batches:02}"
    return engine.batch_phase(output, name, docs, args.batch, size, args.phase_worker,
                              policy, engine.limits(args), connect=engine.db.connect_shared_docker)


def build(args, report):
    work, output, name = paths(args)
    size, batches = (1, inputs.SMOKE_SIZE) if args.smoke else (50, 10)
    folder = inputs.source_folder(args.input_root, args.source_run, args.recovery)
    engine.WORK.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(engine.WORK.parent / "corpus500-heavy.lock", timeout=0):
        report["stage"] = "prepare"
        seal = scope_path(args)
        if seal.exists() and load_checked(seal)["pin"]["source_sha256"] != args.source_sha256:
            raise ValueError("The paired scope is already pinned to another source export")
        started = perf_counter()
        with engine.increment.upstream.MemorySampler() as sampler:
            try:
                manifest = inputs.prepare(work, folder, args.source_sha256, smoke=bool(args.smoke))
            finally:
                report.update(prepare_seconds=perf_counter() - started, peak_rss_bytes=sampler.peak)
        policy = graph_policy(args, work, name, size, batches)
        scope_seal(seal, policy, create=True)
        report.update(prepared_documents=manifest["count"], processed_pdfs=manifest["count"],
                      input_tokens=sum(row[f"{args.variant}_tokens"] for row in manifest["order"]),
                      paired_manifest_sha256=policy["pin"]["paired_manifest_sha256"],
                      config_hash=fingerprint(policy), graph_started=True)
        output.mkdir(parents=True, exist_ok=True)
        env = os.environ | {"CORPUS500_PHASE_PARENT": str(os.getpid()),
                            "CORPUS500_PAIRED_MANIFEST": policy["pin"]["paired_manifest_sha256"]}
        with FileLock(output / ".increment.lock", timeout=0):
            for batch in tqdm(range(1, batches + 1), desc=f"{name} documents", unit="batch"):
                state_path = output / f"batch-{batch:02}" / "stages.json"
                state = load_checked(state_path) if state_path.exists() else dict(policy=policy, completed=[])
                done = state["completed"]
                if state["policy"] != policy or done != list(PHASES[:len(done)]):
                    raise ValueError("Invalid paired batch checkpoint")
                for phase in PHASES:
                    report.update(stage=phase, batch=batch)
                    if phase not in done:
                        print(f"CORPUS500_PAIRED_STAGE batch={batch:02} phase={phase} mode=execute", flush=True)
                        subprocess.run([sys.executable, "-u", str(Path(__file__).resolve()), *sys.argv[1:],
                                        "--phase-worker", phase, "--batch", str(batch)], env=env, check=True)
                        if args.stop_after == f"{batch}:{phase}":
                            raise RuntimeError("Intentional smoke interruption after durable stage checkpoint")
                    else:
                        print(f"CORPUS500_PAIRED_STAGE batch={batch:02} phase={phase} mode=resume", flush=True)
            report["stage"] = "readback"
            marker = engine.current(output)
            with engine.db.connect_shared_docker(engine.db.CORPUS200_TARGET) as driver, driver.session(
                    database=engine.db.SHARED_DATABASE) as session:
                payload = engine.v2.saved_payload(output / "generations" / marker["request"], marker)
                readback = session.execute_read(engine.db.verify, payload, name)
            result = engine.aggregate(output, batches, policy)
            result.update(pair_manifest_sha256=policy["pin"]["paired_manifest_sha256"], readback=readback)
            write_checked(output / "result.json", result)
            report["status"] = "complete"
            print(f"CORPUS500_PAIRED_RESULT {output / 'result.json'}", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=inputs.VARIANTS, required=True)
    parser.add_argument("--source-run", required=True)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--recovery", action="store_true")
    parser.add_argument("--input-root", type=Path, default=Path("/opt/corpus500-output/paired"))
    parser.add_argument("--smoke")
    parser.add_argument("--confirm-full", action="store_true")
    parser.add_argument("--stop-after")
    parser.add_argument("--report-key", required=True)
    parser.add_argument("--phase-worker", choices=PHASES)
    parser.add_argument("--batch", type=int)
    engine.resource_options(parser)
    parser.set_defaults(threads=2, max_rss_mib=8192, max_seconds=21600)
    args = parser.parse_args()
    size, batches = (1, inputs.SMOKE_SIZE) if args.smoke else (50, 10)
    if any(not inputs.KEY.fullmatch(key) for key in (args.source_run, args.source_sha256, args.report_key)):
        parser.error("Expected SHA-256 identifiers")
    if ((args.smoke is None) != args.confirm_full
            or (args.smoke is not None and not re.fullmatch(r"[a-z0-9_]{1,25}", args.smoke))
            or (args.stop_after and (not args.smoke or args.stop_after not in
                                     {f"{i}:{p}" for i in range(1, batches + 1) for p in PHASES}))):
        parser.error("Expected either isolated smoke or explicit full confirmation")
    if args.phase_worker:
        phase_worker(args, size, batches)
        return 0
    print("ПРЕДУПРЕЖДЕНИЕ: СБОРКА ПАРНОГО ГРАФА МОЖЕТ ЗАНЯТЬ ДЛИТЕЛЬНОЕ ВРЕМЯ", flush=True)
    report = dict(status="failed", stage="startup", graph_started=False)
    try:
        build(args, report)
    except (Exception, KeyboardInterrupt) as error:
        print(f"CORPUS500_PAIRED_FAILURE {type(error).__name__}: {error}", flush=True)
        return 1
    finally:
        attempts = WORK / "attempts"
        attempts.mkdir(parents=True, exist_ok=True)
        write_checked(attempts / f"{args.report_key}.json", report)
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, engine.increment.interrupted)
    raise SystemExit(main())
