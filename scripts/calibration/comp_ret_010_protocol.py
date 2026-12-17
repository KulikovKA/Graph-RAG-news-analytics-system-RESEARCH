"""Закреплённые входы, план и контрольные точки COMP-RET-010."""

from collections import Counter, defaultdict
import csv
import json

from calibration import hymt3_local as local
from calibration import exp_19_hymt3_translation as previous
from calibration.groq_study import controls
from calibration.interactions.cache import file_hash
from calibration.ofat_plan import digest
from calibration.ofat_report import sealed
from calibration.retrieval_profiles import REGISTRY
from calibration.translation_study import core


ROOT = core.ROOT
OUTPUT = ROOT / "artifacts/comparison/COMP-RET-010-TRANSLATION"
ARCHIVE = previous.OUTPUT
PUBLIC = ROOT / "reports/retrieval/comp-ret-009-hymt3-translation-corpus200-hop-extension-v1"
PUBLIC_HASH = "359bd12ed5804a864a19f1f864c5ec15a05bd0cf51ee1297131024e98736c6bc"
CONFIG = ROOT / "config/comp_ret_010.json"
SPLIT = ROOT / "config/comp_ret_010_split.json"
SMALL, LARGE = "HY_MT3_1_8B_Q4", "HY_MT3_7B_Q4"
LARGE_V1 = "HY_MT3_7B_Q4_V1"
MATRIX = {
    "A0": (SMALL, "V1", False, False),
    "A1": (SMALL, "V2", False, False),
    "A2": (SMALL, "V2", True, False),
    "A3": (SMALL, "V2", False, True),
    "A4": (SMALL, "V2", True, True),
    "B0": (LARGE, "V2", False, False),
}
ARCHIVED_MODES = dict(zip((*controls.BASELINES, "A0", LARGE_V1), (*controls.BASELINES, SMALL, LARGE), strict=True))
MODES = (*MATRIX, *controls.BASELINES, LARGE_V1)
SEED = 20261217
AUDIT_IDS = tuple("x-c200-" + key for key in (
    "ma-activity-days-vs-participants", "ma-linked-crystallinity-chemical-microscopy",
    "ma-lipid-class-inference", "ma-repeat-stability", "s10",
    "ma-linked-methanol-fragile-condition", "s154",
))


def build_split(meta):
    categories = Counter(r["category"] for r in meta.values())
    groups = defaultdict(Counter)
    for row in meta.values():
        groups[row["component"]][row["category"]] += 1
    excluded = {meta[qid]["component"] for qid in AUDIT_IDS}
    remaining = set(groups) - excluded
    target = {key: 0.4 * value for key, value in categories.items()}
    chosen, counts = set(), Counter()

    def loss(observed):
        return sum(((observed[key] - value) / value) ** 2 for key, value in target.items())

    while remaining:
        group = min(remaining, key=lambda g: (loss(counts + groups[g]), digest([SEED, g])))
        fresh = counts + groups[group]
        if loss(fresh) >= loss(counts):
            break
        remaining.remove(group)
        chosen.add(group)
        counts = fresh
    if set(counts) != set(categories):
        raise ValueError("Разбиение не покрывает все hop strata")
    return dict(seed=SEED, holdout_fraction_target=0.4, calibration_audit_ids=list(AUDIT_IDS),
                question_meta_sha256=file_hash(PUBLIC / "question_meta.json"),
                assignments={qid: "HOLDOUT" if row["component"] in chosen else "CALIBRATION"
                             for qid, row in sorted(meta.items())})


def read_public(pairs, profiles):
    path = PUBLIC / "publication.json"
    if file_hash(path) != PUBLIC_HASH:
        raise ValueError("Изменился закреплённый реестр публикации COMP-RET-009")
    names = ("manifest.json", "translation_complete.json", "question_meta.json", "per_question_metrics.csv",
             "translations.jsonl", "memory.json", "embedding_overlap.csv", "translation_errors.csv")
    files = json.loads(path.read_bytes())["files_sha256"]
    for name in names:
        if files.get(name) != file_hash(PUBLIC / name):
            raise ValueError(f"Контрольный артефакт COMP-RET-009 изменён: {name}")
    manifest = sealed(PUBLIC / "manifest.json")
    meta = json.loads((PUBLIC / "question_meta.json").read_bytes())
    expected = {p["question_id"]: p["question_type"] for p in pairs}
    if (manifest["registry_sha256"] != file_hash(REGISTRY)
            or manifest["profiles"] != [p.record() for p in profiles]
            or set(manifest["qids"]) != set(expected)
            or {qid: r["category"] for qid, r in meta.items()} != expected):
        raise ValueError("Профили или вопросы COMP-RET-009 расходятся с FROZEN")
    split = build_split(meta)
    if split != json.loads(SPLIT.read_bytes()):
        raise ValueError("Изменились закреплённые CALIBRATION / HOLDOUT")
    meta = {qid: dict(row, split=split["assignments"][qid]) for qid, row in meta.items()}
    return manifest, meta, {name: files[name] for name in names}


def archived_translations(folder, pairs, manifest):
    signature = manifest["source_manifest_sha256"]
    local_manifest = sealed(folder / "manifest.json")
    if digest(local_manifest) != signature:
        raise ValueError("Локальный манифест COMP-RET-009 не соответствует публикации")
    if sealed(folder / "translation_complete.json") != sealed(PUBLIC / "translation_complete.json"):
        raise ValueError("Маркер локальных переводов не соответствует публикации")
    rows = previous.read_translations(folder, pairs, signature)
    result = {}
    for row in rows:
        mode = row["mode"]
        if mode not in (SMALL, LARGE):
            continue
        raw = row.get("raw_translation")
        status = row["status"]
        if (not isinstance(raw, str) or row["translated_en"] != (raw.strip() if status == "ok" else None)
                or row["cache_key"] != previous.cache_key(local_manifest["models"][mode],
                                                         local_manifest["configuration"], row["question_ru"])):
            raise ValueError(f"Непроверяемый локальный ответ COMP-RET-009: {row['question_id']} {mode}")
        result[row["question_id"], mode] = row
    return result


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class Checkpoints:
    def __init__(self, path, signature):
        self.path = path
        self.signature = signature

    def get(self, kind, key):
        path = self.path / kind / f"{digest(key)}.json"
        if not path.exists():
            return None
        row = sealed(path)
        if row["signature"] != self.signature or row["key"] != list(key):
            raise ValueError(f"Несовместимый checkpoint: {path}")
        return row["rows"]

    def put(self, kind, key, rows):
        path = self.path / kind / f"{digest(key)}.json"
        previous.write_once(path, dict(signature=self.signature, key=list(key), rows=rows))


def model_settings(manifest):
    return {mode: {key: value for key, value in manifest["models"][mode].items() if key != "path"}
            for mode in (SMALL, LARGE)}


def plain(question):
    return local.messages(question)[0]["content"]
