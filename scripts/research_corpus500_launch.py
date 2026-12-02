"""Изоляция этапов Corpus500: один свежий процесс на этап, общий lock у родителя."""

from argparse import ArgumentParser
import os
import re
from pathlib import Path
import signal
import subprocess
import sys

import research_corpus500_graph as engine
from corpus500_compat import compatible_policy
from run_shared_concepts_v2 import limits, resource_options
from shared_concepts_v2_pipeline import write_checked, load_checked


def phase_subprocess(output, namespace, documents, batch, size, phase, policy, options, **_):
    folder = output / f"batch-{batch:02}"
    if (folder / "stages.json").exists():
        state = load_checked(folder / "stages.json")
        completed = state["completed"]
        if not compatible_policy(state["policy"], policy) or completed != list(engine.PHASES[:len(completed)]):
            raise ValueError("Invalid batch phase checkpoint")
        if phase in completed:
            return load_checked(folder / "progress.json")
    # Процесс наследует stdout/stderr и process group задачи Airflow.
    command = [sys.executable, "-u", str(Path(__file__).resolve()), *sys.argv[1:],
               "--phase-worker", phase, "--batch", str(batch)]
    env = os.environ.copy()
    env["CORPUS500_PHASE_PARENT"] = str(os.getpid())
    subprocess.run(command, env=env, check=True)
    return load_checked(folder / "progress.json")


def worker():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", choices=("random", "balanced"), required=True)
    parser.add_argument("--input-root", type=Path, default=Path("/opt/corpus500-output"))
    parser.add_argument("--smoke")
    parser.add_argument("--stop-after")
    parser.add_argument("--phase-worker", choices=engine.PHASES, required=True)
    parser.add_argument("--batch", type=int, required=True)
    resource_options(parser)
    parser.set_defaults(threads=2, max_rss_mib=8192, max_seconds=21600)
    args = parser.parse_args()
    if os.environ.get("CORPUS500_PHASE_PARENT") != str(os.getppid()):
        parser.error("Phase workers require a running parent holding the corpus locks")
    if args.smoke is not None and not re.fullmatch(r"[a-z0-9_]{1,25}", args.smoke):
        parser.error("Invalid smoke ID")
    namespace = (f"corpus500_{args.corpus}" if args.smoke is None
                 else f"corpus500_smoke_{args.smoke}_{args.corpus}")
    size, batches = (50, 10) if args.smoke is None else (1, 2)
    if not 1 <= args.batch <= batches:
        parser.error("Invalid batch")
    docs, pin = engine.snapshot(args.corpus, args.input_root)
    options = limits(args)
    policy = engine.policy_for(args.corpus, namespace, pin, size, batches, options)
    engine.corpus500_progress.BATCH = f"{namespace} batch={args.batch:02}/{batches:02}"
    return engine.batch_phase(engine.OUTPUT / namespace, namespace, docs, args.batch, size,
                              args.phase_worker, policy, options, connect=engine.db.connect_shared_docker)


def main():
    signal.signal(signal.SIGTERM, engine.increment.interrupted)
    if "--phase-worker" in sys.argv:
        try:
            worker()
        except (Exception, KeyboardInterrupt) as error:
            print(f"CORPUS500_FAILURE {type(error).__name__}: {error}", flush=True)
            return 1
        return 0
    # Идентичность вычислений и checkpoint остаётся у engine; launcher фиксируется отдельно.
    engine.OUTPUT.mkdir(parents=True, exist_ok=True)
    write_checked(engine.OUTPUT / f"launcher-{os.getpid()}.json", dict(
        launcher_sha256=engine.increment.upstream.sha(Path(__file__)),
        engine_sha256=engine.increment.upstream.sha(Path(engine.__file__)),
        arguments=sys.argv[1:], created_at=engine.increment.upstream.stamp()))
    return engine.main()


if __name__ == "__main__":
    raise SystemExit(main())
