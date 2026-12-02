"""Общий снимок входов для двух графов Corpus500 Paired."""

from hashlib import file_digest
from importlib.metadata import version
from pathlib import Path
import re
import unicodedata

from pypdf import PdfReader
from tqdm import tqdm

from cgraph import corpus500_paired as paired
from cgraph.common import file_sha256, read_json, sha256
from cgraph.ner_v2 import io

VARIANTS = ("abstract", "fulltext")
SOURCE_FOLDERS = {"abstract": paired.ABSTRACT, "fulltext": paired.FULLTEXT}
KEY = re.compile(r"[0-9a-f]{64}")
SMOKE_SIZE = 2


def source_folder(base, run, recovery):
    if not KEY.fullmatch(run):
        raise ValueError("Invalid paired source run")
    base = base.resolve()
    folder = base / run
    if recovery:
        folder /= "paired-recovery-v2"
    if not folder.resolve().is_relative_to(base):
        raise ValueError("Paired source is outside the input root")
    return folder


def source_path(folder, name):
    path = (folder / name).resolve()
    if not path.is_relative_to(folder.resolve()):
        raise ValueError("Paired file is outside the export")
    return path


def verify_source(folder, digest, *, smoke):
    path = source_path(folder, "manifest.json")
    if not KEY.fullmatch(digest) or not path.is_file() or file_sha256(path) != digest:
        raise ValueError("Expected the pinned, complete paired manifest")
    manifest = read_json(path)
    config = manifest["identity"]["config"]
    expected = paired.configuration({key: config[key] for key in ("smoke", "seed", "workers")})
    if (manifest["schema"] != paired.SCHEMA or manifest["status"] != "complete"
            or config != expected or manifest["count"] != expected["target"]
            or (not smoke and config["smoke"])):
        raise ValueError("Full graph build requires 500 verified pairs")
    order = manifest["order"]
    if (len(order) != manifest["count"]
            or len({row["document_id"] for row in order}) != len(order)
            or len({row["pdf_sha256"] for row in order}) != len(order)
            or manifest["corpora"] != list(SOURCE_FOLDERS.values())):
        raise ValueError("Invalid paired document order or duplicate PDF")
    files = manifest["files_sha256"]
    required = {"run.json", "selection.json", "candidates.json"}
    for subfolder in SOURCE_FOLDERS.values():
        required.update({f"{subfolder}/manifest.json", f"{subfolder}/documents.jsonl"})
    for row in order:
        if files.get(row["pdf_path"]) != row["pdf_sha256"]:
            raise ValueError("PDF is not pinned in paired manifest")
    if not required <= files.keys():
        raise ValueError("Incomplete paired export")
    # Штатная проверка также сверяет PDF parser и префикс перестановки.
    for name in tqdm(files, desc="Verify paired source paths", unit="file"):
        source_path(folder, name)
    selection = paired.checked(folder / "selection.json")
    for row in selection["accepted"]:
        source_path(folder, row["pdf"]["path"])
    identity = paired.checked(folder / "run.json")
    verified = paired.verify(folder, identity)
    if verified != manifest or file_sha256(path) != digest:
        raise ValueError("Paired manifest changed during verification")
    abstracts = io.read_documents(folder / paired.ABSTRACT / "documents.jsonl")
    for variant, name in SOURCE_FOLDERS.items():
        doc_manifest = read_json(folder / name / "manifest.json")
        if (doc_manifest["schema"] != paired.SCHEMA or doc_manifest["corpus"] != name
                or doc_manifest["count"] != len(order) or doc_manifest["order"] != order
                or doc_manifest["documents_sha256"] != files[f"{name}/documents.jsonl"]):
            raise ValueError(f"Invalid paired {variant} manifest")
    for doc, row in zip(abstracts, order, strict=True):
        if (doc["text_sha256"] != row["abstract_sha256"]
                or paired.work_id(doc["openalex_id"]) != row["document_id"]
                or doc["openalex_id"] != row["openalex_id"] or doc.get("doi") != row["doi"]):
            raise ValueError("Paired article provenance mismatch")
    return order, abstracts


def extractor():
    return dict(pypdf=version("pypdf"), unicode=unicodedata.unidata_version,
                source_sha256=file_sha256(Path(__file__)))


def clean_page(raw):
    text = unicodedata.normalize("NFKC", raw).replace("\u00ad", "")
    clean = "".join(char for char in text if char.isspace() or unicodedata.category(char) not in {"Cc", "Cs"})
    return " ".join(clean.split())


def extract(path, pair):
    parts, pages = [], []
    offset = 0
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != pair["pdf_sha256"]:
            raise ValueError("PDF checksum changed before extraction")
        stream.seek(0)
        reader = PdfReader(stream, strict=True)
        if reader.is_encrypted or len(reader.pages) != pair["pdf_pages"]:
            raise ValueError("Unexpected PDF page structure")
        for number, page in enumerate(tqdm(reader.pages, desc=f"PDF {pair['document_id']}", unit="page"), 1):
            content = clean_page(page.extract_text() or "")
            if number > 1:
                offset += 2
            pages.append(dict(page=number, start=offset, end=offset + len(content)))
            parts.append(content)
            offset += len(content)
        stream.seek(0)
        if file_digest(stream, "sha256").hexdigest() != pair["pdf_sha256"]:
            raise ValueError("PDF checksum changed during extraction")
    text = "\n\n".join(parts)
    if not text.strip():
        raise ValueError(f"PDF has no extractable text: {pair['document_id']}")
    return text, pages


def document_from_pdf(abstract, pair, text):
    digest = sha256(text.encode("utf-8"))
    reference = dict(abstract["source_reference"], source_url=pair["final_url"],
                     text_sha256=digest, abstract_source_url=abstract["source_url"],
                     pdf_sha256=pair["pdf_sha256"], pdf_license=pair["license"])
    return io.validate_document(dict(abstract, text=text, text_sha256=digest,
                                     revision_id="pdf:" + sha256((pair["pdf_sha256"] + digest).encode("ascii")),
                                     source_url=pair["final_url"], source_reference=reference))

def prepared_pair(work, folder, pair, abstract):
    path = work / "pairs" / f"{pair['document_id']}.json"
    if path.is_file():
        payload = paired.checked(path)
    else:
        text, pages = extract(source_path(folder, pair["pdf_path"]), pair)
        payload = dict(source=pair, abstract=abstract, pages=pages,
                       fulltext=document_from_pdf(abstract, pair, text))
        paired.checkpoint(path, payload)
    if payload["source"] != pair or payload["abstract"] != abstract:
        raise ValueError("PDF checkpoint source changed")
    for variant in VARIANTS:
        io.validate_document(payload[variant])
    return path, payload


def prepare(work, folder, digest, *, smoke):
    order, abstracts = verify_source(folder, digest, smoke=smoke)
    if smoke:
        order, abstracts = order[:SMOKE_SIZE], abstracts[:SMOKE_SIZE]
    identity = extractor()
    record_path = work / "manifest.json"
    files = []
    with tqdm(zip(order, abstracts, strict=True), total=len(order), desc="Prepare paired PDFs", unit="pair") as bar:
        for pair, abstract in bar:
            path, data = prepared_pair(work, folder, pair, abstract)
            files.append(dict(
                position=pair["position"], document_id=pair["document_id"],
                pdf_sha256=pair["pdf_sha256"], pdf_pages=pair["pdf_pages"], license=pair["license"],
                checkpoint_sha256=file_sha256(path), pages=data["pages"],
                **{f"{v}_sha256": data[v]["text_sha256"] for v in VARIANTS},
                **{f"{v}_tokens": len(data[v]["text"].split()) for v in VARIANTS},
            ))
    manifest = dict(schema="corpus500-paired-kg-input-1", source_sha256=digest, smoke=smoke,
                    extraction=identity, count=len(files), order=files)
    if record_path.exists():
        if paired.checked(record_path) != manifest:
            raise ValueError("Prepared paired manifest changed")
    else:
        paired.checkpoint(record_path, manifest)
    return manifest


def documents(work, manifest, variant, batch, size, phase):
    lower, upper = size * (batch - 1), size * batch
    docs = [dict(document_id=row["document_id"], text_sha256=row[f"{variant}_sha256"])
            for row in manifest["order"]]
    if phase in ("ner", "re", "er"):
        for index in range(lower, upper):
            row = manifest["order"][index]
            path = work / "pairs" / f"{row['document_id']}.json"
            if file_sha256(path) != row["checkpoint_sha256"]:
                raise ValueError("Prepared document checkpoint changed")
            full = io.validate_document(paired.checked(path)[variant])
            if any(full[k] != value for k, value in docs[index].items()):
                raise ValueError("Prepared document provenance changed")
            docs[index] = full
    return docs
