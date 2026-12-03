"""Контентные ключи, проверяемые атомарные записи и идентичность кода."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(canonical(value) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def save(path, payload):
    atomic(path, {"sha256": digest(payload), "payload": payload})


def checked(path):
    row = read(path)
    if set(row) != {"sha256", "payload"} or digest(row["payload"]) != row["sha256"]:
        raise ValueError(f"Повреждён checkpoint: {path}")
    return row["payload"]


def revision(root):
    return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()


def implementation(root):
    root = Path(root)
    paths = list((root / "src/cgraph/comparison").glob("*.py"))
    paths += [root / "src/cgraph" / name for name in (
        "graph_retrieval.py", "retrieval_types.py", "evidence_extraction.py",
        "entity_linking_v2.py", "path_reranking.py", "entity_linking.py",
        "shared_concepts_v2.py", "semantic_concepts.py", "concepts.py", "query_analysis.py")]
    paths += [root / "scripts" / name for name in (
        "comparative_retrieval.py", "link_corpus100.py", "contextual_shared_concepts.py")]
    return {str(p.relative_to(root)).replace("\\", "/"): file_sha(p) for p in paths}


class Cache:
    def __init__(self, root, recipe):
        self.root, self.recipe = Path(root), recipe

    def get(self, stage, inputs, compute):
        key = digest([self.recipe, stage, inputs])
        path = self.root / stage / (key + ".json")
        if path.exists():
            return checked(path), True
        value = compute()
        save(path, value)
        return value, False
