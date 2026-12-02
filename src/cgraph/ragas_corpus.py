"""Проверка закреплённых входов генератора RAGAS."""

import json
import re
from hashlib import sha256

from cgraph import corpus200_ragas as legacy
from cgraph.corpus500 import WORK_ID as OPENALEX_ID, canonical
from cgraph.corpus200_ragas_api import digest, file_sha
from cgraph.ner_v2.io import read_documents, validate_document

DATASETS = ("Corpus200", "Corpus500-Random", "Corpus500-Balanced",
            "Corpus500-Abstract-Paired", "Corpus500-FullText-Paired")
HASH = re.compile(r"[0-9a-f]{64}")
WORK_ID = re.compile(r"W[0-9]+")


def pinned_read(path, pin):
    if not pin or not HASH.fullmatch(pin):
        raise ValueError(f"Укажите SHA-256 закреплённого манифеста {path}")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError(f"SHA-256 не совпадает — {path}")
    return json.loads(raw)


def load(args):
    dataset = args.corpus
    if dataset == DATASETS[0]:
        if args.input_root or args.input_sha256:
            raise ValueError("Corpus200 использует закреплённый путь из v1")
        docs, checksum = legacy.read_corpus()
        return docs, checksum, file_sha(legacy.CORPUS_MANIFEST)
    if args.input_root is None:
        raise ValueError("Для Corpus500 укажите --input-root")
    if dataset in DATASETS[1:3]:
        pins = json.loads((legacy.ROOT / "config/corpus500_graph_inputs.json").read_text(encoding="utf-8"))
        pin = pins[dataset.removeprefix("Corpus500-").lower()]
        if args.input_sha256 and args.input_sha256 != pin["manifest_sha256"]:
            raise ValueError("Указанный SHA-256 расходится с pin в репозитории")
        folder = args.input_root / pins["run"] / dataset
        manifest_pin = pin["manifest_sha256"]
        manifest = pinned_read(folder / "manifest.json", manifest_pin)
        path = folder / "documents.jsonl"
        checksum = pin["documents_sha256"]
        if (manifest["corpus"] != dataset or manifest["count"] != 500
                or manifest["files_sha256"]["documents.jsonl"] != checksum or file_sha(path) != checksum):
            raise ValueError("Снимок Corpus500 расходится с закреплённым манифестом")
        docs = read_documents(path)
    else:
        manifest_pin = args.input_sha256
        docs, checksum = paired_documents(args.input_root, manifest_pin, dataset)
    if (len(docs) != 500 or len({doc["document_id"] for doc in docs}) != 500
            or len({doc["text_sha256"] for doc in docs}) != 500
            or any(doc.get("language") != "en" for doc in docs)):
        raise ValueError("Снимок должен содержать 500 уникальных английских документов")
    return docs, checksum, manifest_pin


def paired_documents(folder, pin, dataset):
    manifest = paired_checkpoint(folder / "manifest.json", pin)
    order = manifest["order"]
    if (manifest["schema"] != "corpus500-paired-kg-input-1"
            or manifest["count"] != 500 or manifest["smoke"] is not False or len(order) != 500
            or [row["position"] for row in order] != list(range(1, 501))
            or len({row["pdf_sha256"] for row in order}) != 500
            or not HASH.fullmatch(manifest["source_sha256"])):
        raise ValueError("Требуется полный подготовленный снимок из 500 пар")
    variant = "abstract" if dataset == DATASETS[3] else "fulltext"
    docs = []
    for row in order:
        identifier = row["document_id"]
        if not WORK_ID.fullmatch(identifier):
            raise ValueError("Некорректный ID пары")
        pair_path = folder / "pairs" / f"{identifier}.json"
        pair = paired_checkpoint(pair_path, row["checkpoint_sha256"])
        source = pair["source"]
        doc = validate_document(pair[variant])
        openalex = OPENALEX_ID.fullmatch(doc["openalex_id"])
        if (source["document_id"] != identifier or not openalex or openalex[1] != identifier
                or doc["document_id"] != pair["abstract"]["document_id"]
                or doc["openalex_id"] != source["openalex_id"] or doc.get("doi") != source["doi"]
                or source["pdf_sha256"] != row["pdf_sha256"] or source["license"] != row["license"]
                or doc["text_sha256"] != row[f"{variant}_sha256"] or pair["pages"] != row["pages"]):
            raise ValueError(f"Нарушена provenance пары {identifier}")
        if variant == "fulltext":
            reference = doc["source_reference"]
            if (reference.get("pdf_sha256") != row["pdf_sha256"]
                    or reference.get("pdf_license") != row["license"] or doc["source_url"] != source["final_url"]):
                raise ValueError(f"FullText не соответствует закреплённому PDF {identifier}")
            doc = dict(doc, license=row["license"])
        docs.append(doc)
    return docs, digest([[doc["document_id"], doc["text_sha256"]] for doc in docs])


def paired_checkpoint(path, pin):
    envelope = pinned_read(path, pin)
    payload = envelope["payload"]
    if sha256(canonical(payload)).hexdigest() != envelope["sha256"]:
        raise ValueError(f"Повреждён checkpoint пары — {path}")
    return payload
