"""Фиксация калибровочных вопросов и исключение семейств из тестового пула."""
import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import random
import sqlite3
import tempfile


CATEGORIES = ("single_hop_specific", "multi_hop_specific", "multi_hop_abstract")
SEED = 20261203
CHECKPOINT = Path("artifacts/corpus200_ragas_codex_v2_300/state.sqlite3")
PILOT_BATCHES = frozenset(f"{n:04d}" for n in range(1, 9))


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf-8")


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def write_once(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        temporary.unlink()


def seal(path, payload):
    write_once(path, encoded({"sha256": digest(payload), "payload": payload}) + b"\n")


def unseal(path):
    data = json.loads(path.read_bytes())
    if data["sha256"] != digest(data["payload"]):
        raise ValueError(f"SHA-256 mismatch: {path}")
    return data["payload"]


def family(row):
    return row["original_question_id"] or row["question_id"]


def checkpoint_rows(path):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        records = {kind: {} for kind in ("question", "question_provenance", "codex")}
        for kind, key, value in db.execute(
            "SELECT kind,id,value FROM records WHERE kind IN ('question','question_provenance','codex') ORDER BY id"
        ):
            records[kind][key] = json.loads(value)
    questions, traces = records["question"], records["question_provenance"]
    pilot = records["codex"].get("pilot", {})
    for key, row in questions.items():
        original = questions.get(family(row))
        if (row["question_id"] != key or row["question_type"] not in CATEGORIES or not row["question"].strip()
                or original is None or original["original_question_id"] is not None
                or original["question_type"] != row["question_type"]
                or original["document_ids"] != row["document_ids"]
                or row["variant"] != ("original" if key == family(row) else "paraphrase")
                or key not in traces):
            raise ValueError(f"Invalid accepted question or family: {key}")
    return list(questions.values()), traces, pilot


def pilot_pool(rows, traces, pilot):
    inherited, new = [], []
    for row in rows:
        batch = traces[row["question_id"]].get("batch_id")
        if batch is None:
            inherited.append(row)
        elif batch in PILOT_BATCHES:
            new.append(row)
    counts = Counter((row["question_type"], row["variant"]) for row in new)
    observed = {c: [counts[c, "original"], counts[c, "paraphrase"]] for c in CATEGORIES}
    if (pilot.get("status") != "PASS" or len(inherited) != 25 or len(new) != 50
            or pilot.get("inherited_byte_identical") != 25 or pilot.get("new_accepted") != 50
            or observed != pilot.get("new_counts") or not pilot.get("corpus_sha256")):
        raise ValueError("The accepted records do not reconstruct the PASS pilot of 75 questions")
    return inherited + new


def sample(rows, count, excluded=()):
    rng = random.Random(SEED)
    selected = []
    for category in CATEGORIES:
        groups = {}
        for row in sorted(rows, key=lambda row: row["question_id"]):
            root = family(row)
            if row["question_type"] == category and root not in excluded:
                groups.setdefault(root, []).append(row)
        if len(groups) < count:
            raise ValueError(f"{category}: {len(groups)} eligible families, need {count}")
        selected.extend(rng.choice(groups[root]) for root in rng.sample(sorted(groups), count))
    return selected


def test_pool(rows, snapshots):
    excluded = {root for snapshot in snapshots for root in snapshot["excluded_families"]}
    return [row for row in rows if family(row) not in excluded]


def load_snapshot(path, kind=None):
    value = unseal(path)
    size = {"preliminary": 12, "final": 30}.get(value["kind"])
    roots = sorted({family(row) for row in value["rows"]})
    counts = Counter(row["question_type"] for row in value["rows"])
    if (size is None or (kind is not None and value["kind"] != kind) or value["schema"] != 1
            or counts != dict.fromkeys(CATEGORIES, size) or len(roots) != len(value["rows"])
            or roots != value["excluded_families"] or not value["corpus_sha256"]):
        raise ValueError("Invalid calibration snapshot")
    return value


def verify_membership(snapshot, rows):
    accepted = {row["question_id"]: row for row in rows}
    if any(accepted.get(row["question_id"]) != row for row in snapshot["rows"]):
        raise ValueError("A calibration question differs from the accepted checkpoint record")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("status", "preliminary", "final", "exclude-test"))
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--preliminary", type=Path)
    parser.add_argument("--final", type=Path)
    args = parser.parse_args(argv)
    rows, traces, pilot = checkpoint_rows(args.checkpoint)
    pool = pilot_pool(rows, traces, pilot)
    print(json.dumps({"pilot": "PASS", "pilot_accepted": len(pool), "current_accepted": len(rows),
                      "target": 300, "categories": Counter(row["question_type"] for row in rows)}))
    if args.action == "status":
        return
    if args.output is None:
        parser.error("--output is required")
    if args.action != "preliminary" and (args.preliminary is None or len(rows) != 300):
        parser.error("A preliminary snapshot and all 300 accepted questions are required")
    preliminary = load_snapshot(args.preliminary, "preliminary") if args.action != "preliminary" else None
    if preliminary:
        if preliminary["corpus_sha256"] != pilot["corpus_sha256"] or preliminary["pilot_sha256"] != digest(pilot):
            raise ValueError("Different Corpus200 source snapshots or pilot")
        verify_membership(preliminary, pool)
    if args.action == "exclude-test":
        if args.final is None:
            parser.error("--final is required")
        final = load_snapshot(args.final, "final")
        if final["preliminary_sha256"] != digest(preliminary) or final["corpus_sha256"] != pilot["corpus_sha256"]:
            raise ValueError("Final calibration references a different preliminary snapshot or corpus")
        verify_membership(final, rows)
        excluded_pool = test_pool(rows, [preliminary, final])
        write_once(args.output, b"".join(encoded(row) + b"\n" for row in excluded_pool))
        print(f"Test pool: {len(excluded_pool)} eligible questions")
        return
    selected = (sample(pool, 12) if preliminary is None else sample(rows, 30, preliminary["excluded_families"]))
    seal(args.output, dict(schema=1, kind=args.action, seed=SEED, pilot_sha256=digest(pilot),
                           corpus_sha256=pilot["corpus_sha256"], source_rows_sha256=digest(pool if preliminary is None else rows),
                           preliminary_sha256=digest(preliminary) if preliminary else None,
                           excluded_families=sorted(map(family, selected)), rows=selected))
    print(f"Snapshot: {args.output} ({len(selected)} questions)")


if __name__ == "__main__":
    main()
