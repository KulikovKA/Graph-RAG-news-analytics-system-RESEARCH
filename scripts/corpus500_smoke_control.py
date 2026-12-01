"""Ограниченный запуск и read-only аудит smoke Corpus500 в существующем Airflow."""

from argparse import ArgumentParser
import json
from pathlib import Path
import re
import subprocess
from datetime import datetime, timedelta, timezone


def trigger(args):
    for corpus in args.corpora:
        dag = f"research_corpus500_{corpus}"
        subprocess.run(["airflow", "dags", "unpause", dag], check=True)
        conf = dict(smoke=args.smoke)
        if args.stop_after:
            conf["stop_after"] = args.stop_after
        subprocess.run(["airflow", "dags", "trigger", dag, "--run-id", args.run_id,
                        "--exec-date", (datetime.now(timezone.utc) - timedelta(minutes=2)).isoformat(),
                        "--conf", json.dumps(conf)], check=True)


def audit(args):
    import corpus_graph_payload as graph
    import corpus_graph_v2_neo4j as db
    import research_corpus_increment as increment
    from shared_concepts_v2_pipeline import load_checked, write_checked

    prefix = f"corpus500_smoke_{args.smoke}_"
    folder = increment.upstream.ROOT / "artifacts/corpus500_graphs"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"smoke-{args.smoke}-outside.json"
    with db.connect_shared_docker(db.CORPUS200_TARGET) as driver, driver.session(database=db.SHARED_DATABASE) as session:
        def outside(tx, exclude=prefix):
            class Outside:
                def run(self, query, **kwargs):
                    query = query.replace("coalesce(n.namespace,'')<>$ns", "NOT coalesce(n.namespace,'') STARTS WITH $ns")
                    query = query.replace("coalesce(r.namespace,'')<>$ns", "NOT coalesce(r.namespace,'') STARTS WITH $ns")
                    return tx.run(query, **kwargs)
            return graph.outside_snapshot(Outside(), exclude)
        protected = session.execute_read(outside)
        protected["indexes"] = [r.data() for r in session.run(
            "SHOW INDEXES YIELD name, labelsOrTypes, properties RETURN name, labelsOrTypes, properties ORDER BY name")
            if not r["name"].startswith(prefix)]
        protected["corpus200_files"] = {
            str(p.relative_to(increment.CORPUS200_OUTPUT)): increment.upstream.sha(p)
            for p in (increment.CORPUS200_OUTPUT / "CURRENT.json",)
            if p.exists()}
        if args.action == "capture":
            if path.exists():
                raise ValueError("Baseline already exists; choose a fresh smoke ID")
            write_checked(path, protected)
            print(json.dumps(dict(baseline=protected, path=str(path))))
            return
        if load_checked(path) != protected:
            raise ValueError("Protected graph, index or Corpus200 file changed")
        historical = session.execute_read(db.isolated)
        if historical["nodes"].get("RELEXDocument", 0) != 200:
            raise ValueError("Historical Corpus200 namespace differs")
        original_check = None
        if args.original_smoke:
            original_check = session.execute_read(outside, "corpus500_smoke_")
            before = load_checked(folder / f"smoke-{args.original_smoke}-outside.json")
            if original_check != {key: before[key] for key in ("nodes", "relationships", "sha256")}:
                raise ValueError("Original protected graph changed since the first smoke")
            base_indexes = [r.data() for r in session.run(
                "SHOW INDEXES YIELD name, labelsOrTypes, properties RETURN name, labelsOrTypes, properties ORDER BY name")
                if not r["name"].startswith("corpus500_smoke_")]
            if base_indexes != before["indexes"]:
                raise ValueError("Original indexes changed")
        results = {}
        for corpus in ("random", "balanced"):
            ns = prefix + corpus
            duplicates = session.run(
                "MATCH (n:RELEXDocument {namespace:$ns}) RETURN count(n) AS total, "
                "count(DISTINCT n.document_id) AS unique", ns=ns).single(strict=True).data()
            if duplicates != dict(total=2, unique=2):
                raise ValueError(f"Unexpected smoke document counts: {duplicates}")
            output = folder / ns
            marker = load_checked(output / "CURRENT.json")
            import corpus_graph_v2 as v2
            payload = v2.saved_payload(output / "generations" / marker["request"], marker)
            checked = session.execute_read(db.verify, payload, ns)
            if checked["counts"]["relationships"].get("SIMILAR_TO", 0):
                raise ValueError("SIMILAR_TO is forbidden")
            results[corpus] = checked | dict(documents=duplicates, generation=marker["generation"])
        result = dict(status="PASS", protected=protected, results=results,
                      historical_corpus200=historical, original_protected=original_check)
        write_checked(folder / f"smoke-{args.smoke}-audit.json", result)
        print(json.dumps(result))


def evidence(args):
    import sqlite3
    import os
    from airflow.models import DagRun, TaskInstance, Pool
    from airflow.utils.session import create_session

    dags = {f"research_corpus500_{kind}" for kind in ("random", "balanced")}
    records, windows = [], []
    log_root = Path("/opt/airflow/logs")
    with create_session() as session:
        pool = session.query(Pool).filter(Pool.pool == "research_corpus500_heavy").one()
        for run in session.query(DagRun).filter(DagRun.dag_id.in_(dags)).all():
            if (run.conf or {}).get("smoke") != args.smoke:
                continue
            task = session.query(TaskInstance).filter(TaskInstance.dag_id == run.dag_id,
                        TaskInstance.run_id == run.run_id, TaskInstance.task_id == "build_batches").one_or_none()
            if task is None:
                continue
            logs = list((log_root / f"dag_id={run.dag_id}" / f"run_id={run.run_id}" /
                         "task_id=build_batches").glob("attempt=*.log"))
            text = "\n".join(p.read_text(encoding="utf-8") for p in logs)
            labels = ("NER:", "RE:", "ER:", "E5:", "Initialize EC:", "CC comparisons:",
                      "CC merge attempts:", "Neo4j atomic append:", "Validation read-back:")
            item = dict(dag=run.dag_id, run=run.run_id, state=task.state,
                        start=str(task.start_date), end=str(task.end_date), pool=task.pool,
                        progress={label: bool(re.search(r"\b" + re.escape(label), text)) for label in labels},
                        ansi="\x1b" in text, mlflow_delivered="delivery=delivered" in text,
                        log_paths=[str(p) for p in logs])
            records.append(item)
            if task.start_date and task.end_date:
                windows.append((task.start_date, task.end_date))
    ordered = sorted(windows)
    overlap = any(left[1] > right[0] for left, right in zip(ordered, ordered[1:]))
    tracking = []
    with sqlite3.connect(os.environ["TRACKING_OUTBOX"]) as connection:
        for raw, delivered in connection.execute("SELECT payload, delivered FROM events"):
            event = json.loads(raw)
            params = event.get("params", {})
            if params.get("dag_id") in dags and any(params.get("run_id") == r["run"] for r in records):
                tracking.append(dict(params=params, metrics=event["metrics"], delivered=bool(delivered),
                                     status=event["status"]))
    result = dict(pool_slots=pool.slots, task_windows_overlap=overlap, tasks=records, tracking=tracking)
    root = Path("/opt/research/artifacts/corpus500_graphs")
    root.mkdir(parents=True, exist_ok=True)
    (root / f"smoke-{args.smoke}-airflow.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))


def replay_files(args):
    import build_corpus_graph as core
    from shared_concepts_v2_pipeline import load_checked, write_checked
    root = core.ROOT / "artifacts/corpus500_graphs"
    for corpus in args.corpora:
        output = root / f"corpus500_smoke_{args.smoke}_{corpus}"
        if load_checked(output / "result.json")["status"] != "complete":
            raise ValueError("Replay capture requires a completed graph")
        values = {str(p.relative_to(output)): core.sha(p) for p in sorted(output.rglob("*.json"))}
        path = root / f"smoke-{args.smoke}-{corpus}-replay.json"
        if args.action == "replay-capture":
            if path.exists():
                raise ValueError("Replay baseline already exists")
            write_checked(path, values)
        elif load_checked(path) != values:
            raise ValueError("Replay changed a checkpoint, generation or result")
        print(json.dumps(dict(corpus=corpus, status="PASS", json_files=len(values), action=args.action)))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("trigger", "capture", "audit", "evidence", "replay-capture", "replay-check"))
    parser.add_argument("--smoke", required=True)
    parser.add_argument("--corpora", nargs="+", choices=("random", "balanced"), default=["random", "balanced"])
    parser.add_argument("--run-id")
    parser.add_argument("--stop-after")
    parser.add_argument("--original-smoke")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9_]{1,25}", args.smoke):
        parser.error("Invalid smoke ID")
    if args.original_smoke and not re.fullmatch(r"[a-z0-9_]{1,25}", args.original_smoke):
        parser.error("Invalid original smoke ID")
    if args.action == "trigger":
        if not args.run_id:
            parser.error("--run-id is required")
        trigger(args)
    elif args.action == "evidence":
        evidence(args)
    elif args.action.startswith("replay-"):
        replay_files(args)
    else:
        audit(args)


if __name__ == "__main__":
    main()
