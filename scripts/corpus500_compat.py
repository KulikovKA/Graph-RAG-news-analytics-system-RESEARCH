"""Проверка разрешённого перехода ночных чекпоинтов Corpus500."""

import json
from pathlib import Path
import re


LOCK = Path(__file__).with_name("corpus500_recovery_lock.json")
OLD_POLICY = {
    "corpus_graph_v2.py": "37729be16f8778e200c373ab0db50d8e2b00622c1ac1b4c35eccafdb7a8ff107",
    "research_corpus500_graph.py": "09267033d9fadb434a5f4db26fc67e2ebdd6bc3e781335208e61ab0e5286cdc3",
    "research_corpus500_launch.py": "ca3b4900a76d14d622a8078abe9f17fcb62be3a35eab5567950bfc82b2e299ec",
    "research_corpus_increment.py": "f636ee0c6a0579b422959c5dccb3074b36793e03b8687c8ff5cdca9850e7ec33",
}
OLD_RUNTIME = {
    "shared_concepts_v2_pipeline.py": "aedd3153b7037d80a9befd3ae0ef4b4481911d48daf4c836e80a3383bfc007f9",
}


def predecessor(identity, category, old_hashes):
    approved = json.loads(LOCK.read_text(encoding="utf-8"))[category]
    current = identity["code_sha256"]
    if not approved.items() <= current.items():
        return None
    hashes = {name: checksum for name, checksum in current.items() if name not in approved}
    return identity | {"code_sha256": hashes | old_hashes}


def previous_runtime(runtime):
    return predecessor(runtime, "runtime", OLD_RUNTIME)


def compatible_policy(saved, runtime):
    if saved == runtime:
        return True
    namespace = runtime.get("namespace", "")
    if not re.fullmatch(r"corpus500_(?:random|balanced|smoke_[a-z0-9_]{1,48})", namespace):
        return False
    expected = (1, 2) if namespace.startswith("corpus500_smoke_") else (50, 10)
    if (runtime.get("batch_size"), runtime.get("batches")) != expected:
        return False
    old = predecessor(runtime, "policy", OLD_POLICY)
    return old is not None and saved == (old | {"runtime": previous_runtime(runtime["runtime"])})
