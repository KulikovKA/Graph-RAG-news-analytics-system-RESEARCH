"""Потоковое чтение и запись канонической истории каталога Corpus500."""

from contextlib import contextmanager
from hashlib import sha256
import json
import mmap
from pathlib import Path
import re
import sqlite3
import tempfile

from cgraph.shared_concepts_v2 import canonical


_TOKEN = re.compile(rb'"(?:[^"\\]|\\.)*"|[{}\[\]]')
_TIME = re.compile(rb'"([0-9]+)":([^,}]+)')
_SEAL = re.compile(rb',"checksum":"([0-9a-f]{64})"}\n?\Z')


class EventRows:
    def __init__(self, db):
        self.db = db

    def __len__(self):
        return self.db.execute("SELECT COALESCE(MAX(id)+1,0) FROM event").fetchone()[0]

    def append(self, value):
        self.db.execute("INSERT INTO event VALUES (?,?)", (value["event_id"], canonical(value)))

    def __getitem__(self, key):
        if isinstance(key, slice):
            return [json.loads(row[0]) for row in self.db.execute(
                "SELECT body FROM event WHERE id>=? AND id<? ORDER BY id", (key.start, key.stop))]
        row = self.db.execute("SELECT body FROM event WHERE id=?", (key,)).fetchone()
        if row is None:
            raise IndexError(key)
        return json.loads(row[0])

    def __iter__(self):
        return (json.loads(row[0]) for row in self.db.execute("SELECT body FROM event ORDER BY id"))

    def chunks(self):
        yield from _chunks(self.db.execute("SELECT body FROM event ORDER BY id"), b"[", b"]")


class EventTimes:
    def __init__(self, db):
        self.db = db

    def __getitem__(self, key):
        row = self.db.execute("SELECT seconds FROM timing WHERE id=?", (key,)).fetchone()
        if row is None:
            raise KeyError(key)
        return json.loads(row[0])

    def __contains__(self, key):
        return self.db.execute("SELECT 1 FROM timing WHERE id=?", (key,)).fetchone() is not None

    def __setitem__(self, key, value):
        self.db.execute("INSERT INTO timing VALUES (?,?)", (key, canonical(value)))

    def items(self):
        return ((key, json.loads(value)) for key, value in self.db.execute("SELECT id,seconds FROM timing ORDER BY id"))

    def chunks(self):
        yield from _chunks(self.db.execute(
            """SELECT '"' || id || '":' || seconds FROM timing ORDER BY id"""), b"{", b"}")


def _chunks(rows, opening, closing):
    yield opening
    group = []
    for (row,) in rows:
        group.append(row)
        if len(group) == 2048:
            yield ",".join(group).encode("utf-8")
            group.clear()
            group.append("")
    if group and group != [""]:
        yield ",".join(group).encode("utf-8")
    yield closing


@contextmanager
def history(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="catalog-history-", dir=directory) as work:
        db = sqlite3.connect(Path(work) / "history.sqlite3")
        try:
            db.execute("PRAGMA cache_size=-8192")
            db.execute("CREATE TABLE event (id INTEGER PRIMARY KEY, body TEXT NOT NULL)")
            db.execute("CREATE TABLE timing (id TEXT PRIMARY KEY, seconds TEXT NOT NULL) WITHOUT ROWID")
            yield EventRows(db), EventTimes(db)
        finally:
            db.close()


def _event_rows(raw, start, end):
    depth, entry = 0, start
    for token in _TOKEN.finditer(raw, start, end):
        marker = token[0][:1]
        if marker in (b"{", b"["):
            if depth == 0:
                entry = token.start()
            depth += 1
        elif marker in (b"}", b"]"):
            depth -= 1
            if depth == 0:
                yield json.loads(raw[entry:token.end()])


def load_catalog(path, rows=None, times=None):
    """Проверяет исходный SHA без полной материализации старого JSON."""
    with path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as raw:
        seal = _SEAL.search(raw, max(0, len(raw) - 96))
        if seal is None:
            raise ValueError(f"Invalid catalog checksum envelope: {path.name}")
        checksum = sha256()
        for offset in range(0, seal.start(), 2**20):
            checksum.update(raw[offset:min(offset + 2**20, seal.start())])
        checksum.update(b"}")
        if checksum.hexdigest().encode() != seal[1]:
            raise ValueError(f"Corrupt checkpoint: {path.name}")
        state = raw.find(b',"state":{"cc_counts":')
        timing_key = b'"event_seconds":{'
        event_key = b',"events":['
        timing = raw.find(timing_key)
        timing_end = raw.find(b'},"fingerprint":', timing)
        if timing_end < 0:
            timing_end = raw.find(b'},"fingerprints":', timing)
        edges = raw.find(b'],"edges":[', state)
        events = raw.find(b']' + event_key, edges) + 1
        events_end = raw.find(b'],"nesting_rejected":', events)
        if not 0 < timing < timing_end < state < edges < events < events_end < seal.start():
            raise ValueError(f"Invalid catalog history layout: {path.name}")
        value = json.loads(raw[:timing + len(timing_key)] + raw[timing_end:events + len(event_key)]
                           + raw[events_end:seal.start()] + b"}")
        if rows is not None:
            for index, event in enumerate(_event_rows(raw, events + len(event_key), events_end)):
                if event["event_id"] != index:
                    raise ValueError("Noncontiguous catalog history")
                rows.append(event)
            for match in _TIME.finditer(raw, timing + len(timing_key), timing_end):
                times[match[1].decode()] = json.loads(match[2])
            value["state"]["events"], value["event_seconds"] = rows, times
        return value
