"""Проверка ключей существующего кеша OFAT и счётчики обращений."""

from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
import sqlite3
from threading import Lock

from calibration.ofat_evaluate import QuestionRun
from calibration.ofat_plan import digest
from calibration.ofat_report import sealed
from .plan import PUBLISHED_OFAT, ROOT


DATABASE = "comp_ret_004.sqlite"
METRIC_FILES = ("calibration/ofat_evaluate.py", "comp_ret_004_evaluation.py",
                "comp_ret_002_metrics.py", "comp_ret_003_trials.py")


def file_hash(path):
    with path.open("rb") as stream:
        checksum = sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def evaluator_version(scripts=ROOT / "scripts"):
    return digest({name: file_hash(scripts / name) for name in METRIC_FILES})


def retrieval_version(provenance, scripts=ROOT / "scripts"):
    return digest(dict(provenance=provenance, retrieval_sha256=file_hash(scripts / "comp_ret_004_retrieval.py"),
                       grid_sha256=file_hash(scripts / "comp_ret_004_grid.py"), cache_schema="comp-ret-004-ofat-v1"))


def cache_bytes(directory):
    return sum(path.stat().st_size for path in directory.glob(DATABASE + "*") if path.is_file())


def dry_cache_plan(directory, args, potential):
    """Проверяет опубликованный namespace в SQLite без чтения Gold или моделей."""
    manifest = sealed(PUBLISHED_OFAT / "manifest.json")
    current_metrics = evaluator_version()
    current_retrieval = retrieval_version(manifest["provenance"])
    inputs = {
        "questions": file_hash(args.questions_file) == manifest["provenance"]["questions_sha256"]
        if args.questions_file.is_file() else None,
        "corpus": file_hash(args.corpus) == manifest["provenance"]["corpus_source_sha256"]
        if args.corpus.is_file() else None,
    }
    compatible = current_metrics == manifest["metric_version"] and current_retrieval == manifest["retrieval_version"]
    database = directory / DATABASE
    wal = directory / (DATABASE + "-wal")
    records = None
    if compatible and database.is_file() and (not wal.exists() or wal.stat().st_size == 0):
        with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
            if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='cache'").fetchone():
                prefix = current_retrieval + ":"
                records = db.execute("SELECT count(*) FROM cache WHERE kind=? AND key>=? AND key<?",
                                     ("ofat_profile", prefix, current_retrieval + ";")).fetchone()[0]
    return dict(directory=str(directory), size_bytes=cache_bytes(directory), pinned_versions_match=compatible,
                input_hashes_match=inputs, profile_records_in_compatible_namespace=records,
                potentially_reusable_ofat_pairs=potential,
                fully_reusable_pairs=None, new_evaluations=None,
                note="Точные ключи проверяются после загрузки валидированных вопросов в рабочем запуске.")


def profile_entry_key(engine, profile_key):
    return digest([engine.query_key, engine.label_key, profile_key])


def existing_keys(db, namespace, kind, keys):
    found = set()
    keys = list(dict.fromkeys(keys))
    for offset in range(0, len(keys), 500):
        batch = [namespace + key for key in keys[offset:offset + 500]]
        slots = ",".join("?" for _ in batch)
        cursor = db.execute(f"SELECT key FROM cache WHERE kind=? AND key IN ({slots})", (kind, *batch))
        found.update(key[len(namespace):] for (key,) in cursor)
    return found


def inventory(runtime, dataset, items, version):
    """Считает только записи в точном namespace версии, вопроса и Gold."""
    profile_keys = tuple(dict.fromkeys(item.key for item in items))
    keys = {key: [] for key in profile_keys}
    for gold in dataset:
        engine = QuestionRun(runtime, gold, version)
        for key in profile_keys:
            keys[key].append(profile_entry_key(engine, key))
    disk = runtime.cache
    with disk.lock:
        seen = existing_keys(disk.db, disk.namespace, "ofat_profile", (p for group in keys.values() for p in group))
    hits = {key: sum(item in seen for item in group) for key, group in keys.items()}
    total = len(profile_keys) * len(dataset)
    return dict(question_profiles=total, fully_reusable_pairs=len(seen), new_evaluations=total - len(seen),
                fully_reusable_profiles=sum(count == len(dataset) for count in hits.values()), by_profile=hits)


class CacheMonitor:
    def __init__(self, disk):
        self.disk = disk
        self.counts = defaultdict(Counter)
        self.lock = Lock()

    def __getattr__(self, name):
        return getattr(self.disk, name)

    def get(self, kind, key):
        result = self.disk.get(kind, key)
        with self.lock:
            self.counts[kind]["hit" if result is not None else "miss"] += 1
        return result

    def get_many(self, kind, keys):
        keys = tuple(dict.fromkeys(keys))
        result = self.disk.get_many(kind, keys)
        with self.lock:
            self.counts[kind].update(hit=len(result), miss=len(keys) - len(result))
        return result

    def snapshot(self):
        with self.lock:
            return {key: {"hit": value["hit"], "miss": value["miss"]} for key, value in self.counts.items()}
