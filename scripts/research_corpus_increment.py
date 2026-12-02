
"""Ручной инкремент OpenAlex в опубликованный граф Shared Concepts V2."""

from argparse import ArgumentParser
from importlib.metadata import version
import os
from pathlib import Path
import re
import runpy
import signal
import psutil
from time import perf_counter

from filelock import FileLock
from tqdm import tqdm

import build_corpus_graph as upstream
import corpus_graph_v2 as v2
import corpus_graph_v2_neo4j as publication
from cgraph.ner_v2.io import read_documents, validate_document, write_jsonl
from cgraph.ner_v2.openalex import SELECT, OpenAlexClient, source_record
from corpus_graph_v2_inputs import (
    ResourceBudgetExceeded,
    check_delta_recipe,
    delta_identity,
    runtime_vector_recipe,
)
from run_shared_concepts_v2 import limits, resource_options
from scv2_source_compat import compatible_source
from shared_concepts_v2_pipeline import load_checked, source_identity, write_checked
from shared_concepts_v2_pipeline import SharedConceptBudgetReached


BASELINE_DOCUMENTS = 200
CORPUS200_OUTPUT = upstream.ROOT / "artifacts/corpus200_production_shared_concepts_v2"
CORPUS200_MANIFEST = upstream.ROOT / "config/corpus200_manifest.json"
CORPUS200_DOCUMENTS = upstream.ROOT / "data/corpus200/documents.jsonl"
TOPIC_ID = re.compile(r"T[0-9]{1,15}")
JOB_ID = re.compile(r"[a-f0-9]{64}")
PHASES = ("discovery", "ner", "re", "er", "embeddings", "shared_concepts", "validation", "publish")
PAGE_SIZE = 50
SEARCH_PROFILE = upstream.ROOT / "config/shared_concepts_v2_search.json"
E5 = upstream.ROOT.parent / "embedding-models/intfloat__e5-small-v2"
MODEL_PATHS = dict(ner=upstream.ROOT / "artifacts/ner_v2/models/gliner25",
                   re=upstream.ROOT / "artifacts/models/gliner-relex-base-v1.0",
                   re_common=upstream.ROOT / "artifacts/models/gliner-relex-large-v1.0")


def settings(count, topics, workers=2, threads=2, max_pages=20):
    if (type(count) is not int or count < 1 or type(max_pages) is not int or max_pages < 1
            or count > max_pages * PAGE_SIZE):
        raise ValueError("Invalid document count or discovery page budget")
    if type(workers) is not int or not 1 <= workers <= 2 or type(threads) is not int or not 1 <= threads <= 64:
        raise ValueError("Invalid worker or CPU thread count")
    if (not isinstance(topics, list) or not 1 <= len(topics) <= 10
            or any(not isinstance(topic, str) or not TOPIC_ID.fullmatch(topic) for topic in topics)
            or len(set(topics)) != len(topics)):
        raise ValueError("Expected 1–10 distinct OpenAlex Topic IDs")
    return dict(count=count, topics=sorted(topics), workers=workers, threads=threads, max_pages=max_pages)


def work_ids(doc):
    ids = (doc["document_id"], doc.get("openalex_id"), doc.get("source_url"))
    valid = re.compile(r"(?:https://openalex\.org/)?(W[0-9]+)", re.IGNORECASE)
    return {match[1].upper() for value in ids if isinstance(value, str) and (match := valid.fullmatch(value))}


def select_document(work, topics):
    topic = work.get("primary_topic") or {}
    topic_id = topic.get("id", "").removeprefix("https://openalex.org/")
    if (topic_id not in topics or work.get("language") != "en" or work.get("type") != "article"
            or work.get("is_retracted") is not False
            or not re.fullmatch(r"https://openalex\.org/W[0-9]+", work.get("id", ""))):
        raise ValueError("Work does not satisfy the corpus contract")
    field = topic["field"]
    return source_record(work, dict(discipline=field["display_name"], field=field))


def discover(path, parent_docs, config, client, progress):
    # Используем те же сравнения DOI, заголовка и текста, что и в Corpus100.
    rules = runpy.run_path(str(upstream.FROZEN / "prepare.py"))
    pair_keys, overlap = rules["pair_keys"], rules["overlap"]
    state = (load_checked(path) if path.is_file() else
             dict(cursor="*", cursors=[], documents=[], pages=0, found=0, duplicates=0, skipped=0))
    known = list(parent_docs.values()) + [validate_document(doc) for doc in state["documents"]]
    keys = [pair_keys(doc) for doc in known]
    ids = set().union(*(work_ids(doc) for doc in known))
    query_filter = "has_abstract:true,language:en,type:article,is_retracted:false,primary_topic.id:" + "|".join(
        config["topics"])
    with tqdm(total=config["count"], initial=len(state["documents"]), desc="OpenAlex", unit="doc") as bar:
        progress(bar.n, bar.total)
        while bar.n < bar.total and state["cursor"] is not None and state["pages"] < config["max_pages"]:
            cursor = state["cursor"]
            page = client.get("works", {"filter": query_filter, "sort": "publication_date:desc",
                               "cursor": cursor, "per_page": PAGE_SIZE, "select": SELECT + ",is_retracted"})
            rows, next_cursor = page["results"], page["meta"]["next_cursor"]
            if (not isinstance(rows, list) or len(rows) > PAGE_SIZE
                    or next_cursor is not None and (not isinstance(next_cursor, str) or not next_cursor
                                                    or len(next_cursor) > 4096
                                                    or next_cursor in [cursor, *state["cursors"]])):
                raise ValueError("Invalid or repeated OpenAlex cursor")
            state["pages"] += 1
            for row in rows:
                if bar.n == bar.total:
                    break
                state["found"] += 1
                try:
                    doc = select_document(row, config["topics"])
                    key = pair_keys(doc)
                except (ValueError, KeyError, TypeError, AttributeError):
                    state["skipped"] += 1
                    continue
                identifiers = work_ids(doc)
                if identifiers & ids or any(overlap(key, old) for old in keys):
                    state["duplicates"] += 1
                    continue
                ids.update(identifiers)
                keys.append(key)
                state["documents"].append(doc)
                bar.update(1)
            state["cursors"].append(cursor)
            state["cursor"] = next_cursor if rows else None
            write_checked(path, state)
            progress(bar.n, bar.total)
    return state


class Extraction(upstream.Run):
    def __init__(self, folder, config, memory, report):
        self.report = report
        super().__init__(folder, (folder / "manifest.json").is_file(), config, memory)

    def stage(self, name, finished, total, recovered, previous, start, errors=0):
        super().stage(name, finished, total, recovered, previous, start, errors)
        if self.report.stage == name:
            self.report.progress(name, finished, total)

    def error(self, stage, unit, message):
        super().error(stage, unit, "document_worker_failed")
        self.report.values["errors"] += 1
        if self.config["namespace"].startswith("corpus500_"):
            last = message.strip().splitlines()[-1]
            reason = "document_worker_failed"
            for prefix, code in (
                ("ValueError: E3 span not aligned", "re_span_alignment"),
                ("ValueError: Actual collator token budget", "re_token_budget"),
            ):
                if last.startswith(prefix):
                    reason = code
                    break
            self.report.values["document_failure"] = {"document_id": unit, "code": reason}
            print(f"CORPUS500_DOCUMENT_FAILURE stage={stage} id={unit} code={reason}", flush=True)


def prepare_delta(folder, parent, documents, config, workers, report, *, phase=None):
    delta = folder / "delta"
    if (delta / "manifest.json").is_file():
        if delta_identity(delta)["base_generation"] != parent:
            raise ValueError("Delta belongs to another parent")
        return delta
    delta.mkdir(exist_ok=True)
    with upstream.MemorySampler() as memory:
        run = Extraction(folder / "extraction", config, memory, report)
        if phase in (None, "ner"):
            report.enter("ner")
        ner = run.documents("ner", documents, upstream.inference.ner_worker, MODEL_PATHS, ("ner",),
                            workers=workers, allow_inference=phase in (None, "ner"))
        if phase == "ner":
            report.values["model_peak_rss_bytes"] = max(report.values.get("model_peak_rss_bytes", 0), memory.peak)
            return None
        if phase in (None, "re"):
            report.enter("re")
        factory = upstream.inference.re_worker
        if config["namespace"].startswith("corpus500_"):
            from corpus500_relex import re_worker_corpus500
            factory = re_worker_corpus500
        re_results = run.documents("re", documents, factory, MODEL_PATHS,
                                   ("re", "re_common"), ner, workers=workers,
                                   allow_inference=phase in (None, "re"))
        if phase == "re":
            report.values["model_peak_rss_bytes"] = max(report.values.get("model_peak_rss_bytes", 0), memory.peak)
            return None

        combined = dict(entities={}, mapping={}, relations=[])
        report.enter("er")
        with tqdm(documents, desc="ER", unit="doc") as bar:
            for index, doc in enumerate(bar, 1):
                did = doc["document_id"]
                identity = run.identity("entity_resolution", upstream.source_identity(doc), [ner[did], re_results[did]],
                                        (), upstream.sha(Path(upstream.graph.__file__)))
                path = run.output / "checkpoints" / "entity_resolution" / f"{did}.json"

                def verify(resolution):
                    upstream.graph.build_payload(v2.NAMESPACE, run.fingerprint, {did: doc}, resolution, (),
                                                 dict(concepts=[], memberships=[]))

                resolution = upstream.load_checkpoint(path, identity, verify)
                if resolution is None:
                    started = perf_counter()
                    resolution = upstream.graph.resolve_entities({did: doc}, {did: ner[did]}, {did: re_results[did]},
                                                                 config["er"]["threshold"])
                    verify(resolution)
                    upstream.checkpoint(path, identity, resolution, perf_counter() - started)
                for key in ("entities", "mapping"):
                    if combined[key].keys() & resolution[key].keys():
                        raise ValueError("ER identities overlap between documents")
                    combined[key].update(resolution[key])
                combined["relations"].extend(resolution["relations"])
                report.progress("er", index, len(documents))

    path = delta / "entity_resolution.json"
    upstream.checkpoint(path, dict(stage="entity_resolution", recipe=run.fingerprint), combined, 0)
    report.values["model_peak_rss_bytes"] = max(report.values.get("model_peak_rss_bytes", 0), memory.peak)
    report.values["metrics"] = report.values.get("metrics", {}) | {
        "ner_entities": sum(len(item["mentions"]) for item in ner.values()),
        "re_entities": sum(len(item["entities"]) for item in re_results.values()),
        "factual_relations": sum(len(item["relations"]) for item in re_results.values()),
        "er_entities": len(combined["entities"]),
    }
    report.save("running")
    write_jsonl(delta / "documents.jsonl", documents)
    write_checked(delta / "manifest.json", dict(base_generation=parent, upstream_recipe=run.fingerprint,
                  files_sha256={name: upstream.sha(delta / name)
                                for name in ("documents.jsonl", "entity_resolution.json")}))
    return delta


class Report:
    def __init__(self, path, config, emit):
        self.path, self.emit = path, emit
        self.values = load_checked(path) if path.is_file() else dict(errors=0, attempts=0, stage_seconds={})
        if self.values.get("configuration", config) != config:
            raise ValueError("Checkpoint configuration differs")
        self.values.update(configuration=config, status="running", attempts=self.values["attempts"] + 1)
        self.started = perf_counter()
        self.elapsed = self.values.get("pipeline_seconds", 0)
        self.stage = "preflight"
        self.stage_started = self.started
        self.save("running")
        self.last_progress = (0, self.started)
        self.progress(self.stage, 0, 0, force=True)

    def enter(self, stage):
        self.finish_stage()
        self.stage = stage
        self.stage_started = perf_counter()
        self.last_progress = (0, self.stage_started)
        self.progress(stage, 0, 0, force=True)

    def progress(self, stage, finished, total, *, force=False):
        now = perf_counter()
        last_count, last_time = self.last_progress
        percent_step = total > 0 and int(100 * finished / total) >= int(100 * last_count / total) + 5
        if force or finished == total or now - last_time >= 10 or percent_step:
            elapsed = self.values["stage_seconds"].get(stage, 0) + now - self.stage_started
            rate = finished / elapsed if elapsed > 0 else 0.
            eta = (total - finished) / rate if rate > 0 and total else 0.
            self.emit(stage, finished, total, elapsed, eta)
            self.last_progress = (finished, now)

    def finish_stage(self):
        seconds = self.values["stage_seconds"]
        seconds[self.stage] = seconds.get(self.stage, 0) + perf_counter() - self.stage_started
        self.stage_started = perf_counter()

    def save(self, status):
        self.finish_stage()
        self.values.update(status=status, stage=self.stage, pipeline_seconds=self.elapsed + perf_counter() - self.started)
        write_checked(self.path, self.values)


def check_models(e5_model):
    if any(not path.is_dir() for path in (*MODEL_PATHS.values(), e5_model)):
        raise ValueError("A local model mount is missing")
    if version("en-core-web-sm") != "3.8.0":
        raise ValueError("The approved spaCy package is missing")
    v2.approved_config()


def check_runtime(parent_folder, e5_model, *, catalog=None):
    sealed = load_checked(parent_folder / "inputs.json")
    if catalog is None:
        catalog = load_checked(parent_folder / "catalog" / "catalog.json")
    if not compatible_source(catalog["identity"]["source"], source_identity(),
                             catalog["identity"]["namespace"] == v2.RESEARCH_CATALOG_NAMESPACE):
        raise ValueError("Runtime differs from the published catalog")
    check_delta_recipe(sealed["metadata"]["recipe"], runtime_vector_recipe())
    check_models(e5_model)


def operation(job, config, options, *, connect, e5_model=E5, client_factory=OpenAlexClient, emit=lambda *_: None):
    if not JOB_ID.fullmatch(job):
        raise ValueError("Invalid execution identifier")
    output = CORPUS200_OUTPUT
    if not (output / "CURRENT.json").is_file():
        raise ValueError("Complete the four Corpus200 batches before OpenAlex expansion")
    with FileLock(output / ".increment.lock", timeout=0):
        folder = output / "increments" / job
        folder.mkdir(parents=True, exist_ok=True)
        result_path = folder / "result.json"
        policy = config | dict(approved_sha256=upstream.sha(v2.APPROVED), search_sha256=upstream.sha(SEARCH_PROFILE),
                               resource_limits=options)
        if result_path.is_file():
            result = load_checked(result_path)
            if result["configuration"] != policy:
                raise ValueError("Completed run has different configuration")
            return result

        report = Report(folder / "progress.json", policy, emit)
        try:
            current = load_checked(output / "CURRENT.json")
            target = publication.CORPUS200_TARGET
            if current["target"] != target.record():
                raise ValueError("Unapproved shared target")
            pinned_path = folder / "parent.json"
            pinned = load_checked(pinned_path) if pinned_path.is_file() else current
            delta = folder / "delta"
            plan = delta_identity(delta) if (delta / "manifest.json").is_file() else None
            request = v2.graph_request(target, plan) if plan else None
            if (pinned["target"] != current["target"]
                    or pinned["request"] != current["request"] and request != current["request"]):
                raise ValueError("Pinned parent is no longer current")
            pending = output / "PENDING.json"
            if pending.exists() and load_checked(pending)["request"] != request:
                raise ValueError("Resume the existing pending generation")
            parent_folder = output / "generations" / pinned["request"]
            if not plan:
                check_runtime(parent_folder, e5_model)
            payload = v2.saved_payload(parent_folder, pinned)
            expected = payload["expected"]
            parent_document_count = expected["nodes"]["RELEXDocument"]
            if parent_document_count < BASELINE_DOCUMENTS:
                raise ValueError("Complete the four Corpus200 batches before OpenAlex expansion")
            if not pinned_path.exists():
                write_checked(pinned_path, pinned)
            stage_path = folder / "discovery.json"
            if not plan:
                # Подтверждаем физическую цель до API или инференса.
                with connect(target) as driver, driver.session(database=target.database) as session:
                    session.execute_read(publication.verify, payload)
                del payload
                payload_path = parent_folder / "payload.json"
                if payload_path.is_file():
                    report.values["parent_payload_bytes"] = payload_path.stat().st_size
                report.values["process_rss_after_payload_release_bytes"] = psutil.Process().memory_info().rss
                report.save("running")
                previous_docs = load_checked(parent_folder / "source.json")["documents"]
                report.enter("discovery")
                client = client_factory()
                with client.session:
                    discovery = discover(stage_path, previous_docs, config, client,
                                         lambda n, total: report.progress("discovery", n, total))
                del previous_docs
                docs = discovery["documents"]
                report.values["metrics"] = discovery_metrics(discovery)
                if docs:
                    model_config = upstream.configure(config["threads"])
                    model_config["workers"] = config["workers"]
                    delta = prepare_delta(folder, pinned["generation"], docs, model_config, config["workers"], report)
            else:
                del payload
            discovery = load_checked(stage_path)
            metrics = discovery_metrics(discovery)
            report.values["metrics"] = metrics
            if metrics["documents_new"]:
                report.enter("embeddings")
                with connect(target) as driver:
                    verified = v2.run_graph(driver, target, output, v2.approved_config(), options,
                                            delta=delta, model=e5_model, progress=report.enter,
                                            publish_progress=report.progress)
                ending = load_checked(output / "CURRENT.json")
                counts = verified["counts"]
            else:
                ending, counts = pinned, expected
            if (counts["nodes"]["RELEXDocument"] != parent_document_count
                    + metrics["documents_new"] or counts["relationships"].get("SIMILAR_TO", 0)):
                raise ValueError("Unexpected published graph counts")
            metrics.update(documents_total=counts["nodes"]["RELEXDocument"],
                           entities_total=counts["nodes"].get("RELEXEntity", 0),
                           relations_total=counts["relationships"].get("RELEX_REL", 0),
                           concepts_total=counts["nodes"].get("RELEXConcept", 0),
                           memberships_total=counts["relationships"].get("HAS_SHARED_CONCEPT", 0))
            resource_path = output / "generations" / ending["request"] / "inputs.json"
            if resource_path.is_file():
                metadata = load_checked(resource_path)["metadata"]
                runtime_metrics = metadata.get("delta_embedding_runtime_metrics", {})
                report.values.update(runtime_metrics)
            report.values.update(metrics=metrics, generation=ending["generation"])
            report.enter("validation")
            report.save("complete")
            write_checked(result_path, report.values)
            return report.values
        except (Exception, KeyboardInterrupt) as error:
            report.values["errors"] += 1
            detail = safe_failure(error, report.stage)
            report.values["failure"] = detail
            report.save("failed")
            write_checked(folder / "failure.json", detail)
            emit("failure", report.values["errors"], report.values["errors"])
            raise


def discovery_metrics(state):
    return {name: state[name] for name in ("pages", "found", "duplicates", "skipped")} | {
        "documents_new": len(state["documents"]),
    }


def staged_operation(job, config, options, phase, *, connect, e5_model, emit):
    if not JOB_ID.fullmatch(job) or phase not in PHASES:
        raise ValueError("Invalid execution phase or identifier")
    output = CORPUS200_OUTPUT
    output.mkdir(parents=True, exist_ok=True)
    batch = config.get("batch")
    target = publication.CORPUS200_TARGET
    policy = config | dict(resource_limits=options, approved_sha256=upstream.sha(v2.APPROVED))
    if batch:
        policy["manifest_sha256"] = upstream.sha(CORPUS200_MANIFEST)
    else:
        policy["search_sha256"] = upstream.sha(SEARCH_PROFILE)
    with FileLock(output / ".increment.lock", timeout=0):
        folder = output / "increments" / job
        folder.mkdir(parents=True, exist_ok=True)
        result_path = folder / "result.json"
        if result_path.exists():
            saved = load_checked(result_path)
            if saved["configuration"] != policy or saved["status"] != "complete":
                raise ValueError("Completed run configuration differs")
            return
        report = Report(folder / "progress.json", policy, emit)
        report.enter(phase)
        try:
            context_path = folder / "stages.json"
            context = load_checked(context_path) if context_path.exists() else None
            completed = context["completed"] if context else []
            index = PHASES.index(phase)
            if completed != list(PHASES[:len(completed)]) or len(completed) < index:
                raise ValueError("Previous increment phases are incomplete")
            if index < len(completed):
                report.save("running")
                return
            marker_path = output / "CURRENT.json"
            current = load_checked(marker_path) if marker_path.exists() else None
            if current and current["target"] != target.record():
                raise ValueError("Invalid Corpus200 target")
            pending_path = output / "PENDING.json"
            pending = load_checked(pending_path) if pending_path.exists() else None
            delta = folder / "delta"
            plan = delta_identity(delta) if (delta / "manifest.json").exists() else None
            request = v2.graph_request(target, plan) if plan else None
            if pending and pending["request"] != request:
                raise ValueError("Resume the existing pending generation")
            discovery_path = folder / "discovery.json"
            if context is None:
                parent_path = folder / "staged-parent.json"
                if parent_path.exists():
                    if load_checked(parent_path) != {"current": current}:
                        raise ValueError("Pinned parent is no longer current")
                else:
                    if (folder / "parent.json").exists() or plan:
                        raise ValueError("Resume the monolithic run before switching to phases")
                    write_checked(parent_path, {"current": current})
                parent_folder = output / "generations" / current["request"] if current else None
                with connect(target) as driver, driver.session(database=target.database) as session:
                    if current:
                        parent_payload = v2.saved_payload(
                            parent_folder, current,
                            catalog_check=lambda catalog: check_runtime(parent_folder, e5_model, catalog=catalog))
                        counts = session.execute_read(publication.verify, parent_payload)["counts"]
                        del parent_payload
                    else:
                        counts = session.execute_read(publication.isolated)
                        if any(counts.values()):
                            raise ValueError("Unexpected Corpus200 Neo4j baseline")
                lower = counts["nodes"].get("RELEXDocument", 0)
                if batch and lower != 50 * (batch - 1) or not batch and lower < BASELINE_DOCUMENTS:
                    raise ValueError("Unexpected published document count")
                if not current:
                    check_models(e5_model)
                if batch:
                    documents = corpus200_documents()[lower:lower + 50]
                    write_checked(discovery_path, dict(documents=documents, pages=0, found=50, duplicates=0, skipped=0))
                else:
                    previous = load_checked(parent_folder / "source.json")["documents"]
                    client = OpenAlexClient()
                    with client.session:
                        discover(discovery_path, previous, config, client,
                                 lambda n, total: report.progress("discovery", n, total))
                context = dict(parent=current, counts=counts, completed=completed,
                               discovery_sha256=upstream.sha(discovery_path))
            else:
                if context["parent"] != current and not (
                        phase == "publish" and current and request == current["request"]):
                    raise ValueError("Pinned parent is no longer current")
                if upstream.sha(discovery_path) != context["discovery_sha256"]:
                    raise ValueError("Discovery checkpoint changed")
            discovery = load_checked(discovery_path)
            docs = discovery["documents"]
            metrics = discovery_metrics(discovery)
            report.values["metrics"] = report.values.get("metrics", {}) | metrics
            parent = context["parent"]
            if docs and phase in ("ner", "re", "er"):
                model_config = upstream.configure(options["threads"])
                model_config["workers"] = config["workers"]
                prepare_delta(folder, parent and parent["generation"], docs, model_config,
                              config["workers"], report, phase=phase)
            counts = context["counts"]
            if docs and phase in PHASES[4:]:
                if not plan:
                    raise ValueError("ER delta is incomplete")
                upper = counts["nodes"].get("RELEXDocument", 0) + len(docs)
                order = ([(doc["document_id"], doc["text_sha256"]) for doc in corpus200_documents()[:upper]]
                         if batch else None)
                checkpoint_dir = os.environ.get("SCV2_CHECKPOINT_DIR")
                if phase in ("embeddings", "publish"):
                    with connect(target) as driver:
                        verified = v2.run_graph(driver, target, output, v2.approved_config(), options,
                                                delta=delta, model=e5_model, phase=phase,
                                                corpus200_order=order, publish_progress=report.progress,
                                                checkpoint_dir=checkpoint_dir)
                else:
                    verified = v2.run_graph(None, target, output, v2.approved_config(), options,
                                            delta=delta, phase=phase, corpus200_order=order,
                                            checkpoint_dir=checkpoint_dir)
                if phase in ("validation", "publish"):
                    counts = verified["counts"]
                    if (counts["nodes"].get("RELEXDocument", 0) != upper
                            or counts["relationships"].get("SIMILAR_TO", 0)):
                        raise ValueError("Unexpected validated graph counts")
            report.progress(phase, 1, 1)
            if phase == "publish":
                ending = load_checked(marker_path) if docs else parent
                metrics.update(documents_total=counts["nodes"]["RELEXDocument"],
                               entities_total=counts["nodes"].get("RELEXEntity", 0),
                               relations_total=counts["relationships"].get("RELEX_REL", 0),
                               concepts_total=counts["nodes"].get("RELEXConcept", 0),
                               memberships_total=counts["relationships"].get("HAS_SHARED_CONCEPT", 0))
                if docs:
                    seal = load_checked(output / "generations" / ending["request"] / "inputs.json")
                    report.values.update(seal["metadata"].get("delta_embedding_runtime_metrics", {}))
                report.values.update(generation=ending["generation"], metrics=report.values["metrics"] | metrics)
                report.values.pop("failure", None)
                report.save("complete")
                write_checked(result_path, report.values)
            else:
                report.save("running")
                completed.append(phase)
                write_checked(context_path, context)
        except (Exception, KeyboardInterrupt) as error:
            detail = safe_failure(error, phase)
            report.values["errors"] += 1
            report.values["failure"] = detail
            report.save("failed")
            write_checked(folder / "failure.json", detail)
            raise


def corpus200_documents():
    manifest = load_checked(CORPUS200_MANIFEST)
    if manifest["dataset"] != "Corpus200" or upstream.sha(CORPUS200_DOCUMENTS) != manifest["documents_sha256"]:
        raise ValueError("Corpus200 snapshot differs from the pinned manifest")
    documents = read_documents(CORPUS200_DOCUMENTS)
    keys = [(doc["document_id"], doc["text_sha256"]) for doc in documents]
    expected = [(item["document_id"], item["text_sha256"]) for item in manifest["order"]]
    if len(keys) != 200 or len({key[0] for key in keys}) != 200 or keys != expected:
        raise ValueError("Corpus200 document order or identities differ")
    return documents


def corpus200_operation(job, batch, workers, options, *, connect, e5_model=E5, emit=lambda *_: None):
    if (not JOB_ID.fullmatch(job) or type(batch) is not int or not 1 <= batch <= 4
            or type(workers) is not int or not 1 <= workers <= 2):
        raise ValueError("Invalid Corpus200 job or batch")
    output = CORPUS200_OUTPUT
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(output / ".increment.lock", timeout=0):
        folder = output / "increments" / job
        folder.mkdir(parents=True, exist_ok=True)
        policy = dict(batch=batch, count=50, workers=workers, resource_limits=options,
                      manifest_sha256=upstream.sha(CORPUS200_MANIFEST), approved_sha256=upstream.sha(v2.APPROVED))
        result_path = folder / "result.json"
        if result_path.is_file():
            result = load_checked(result_path)
            if result["configuration"] != policy:
                raise ValueError("Completed run has different configuration")
            return result
        report = Report(folder / "progress.json", policy, emit)
        try:
            target = publication.CORPUS200_TARGET
            marker_path = output / "CURRENT.json"
            current = load_checked(marker_path) if marker_path.is_file() else None
            lower, upper = 50 * (batch - 1), 50 * batch
            documents = corpus200_documents()
            delta = folder / "delta"
            plan = delta_identity(delta) if (delta / "manifest.json").is_file() else None
            request = v2.graph_request(target, plan) if plan else None
            replay = current is not None and request == current["request"]
            if current is not None and current["target"] != target.record():
                raise ValueError("Invalid Corpus200 target")
            if (current["documents"] if current else 0) != (upper if replay else lower):
                raise ValueError("Corpus200 batches must run in order")
            pending = output / "PENDING.json"
            if pending.is_file() and load_checked(pending)["request"] != request:
                raise ValueError("Resume the pending Corpus200 batch")
            parent = plan["base_generation"] if replay else current and current["generation"]
            report.enter("discovery")
            batch_docs = list(tqdm(documents[lower:upper], desc="Corpus200", unit="doc"))
            report.progress("discovery", 50, 50)
            with connect(target) as driver:
                if plan is None:
                    with driver.session(database=target.database) as session:
                        actual = session.execute_read(publication.isolated)
                    if actual["nodes"].get("RELEXDocument", 0) != lower or (not lower and any(actual.values())):
                        raise ValueError("Unexpected Corpus200 Neo4j baseline")
                    if current:
                        check_runtime(output / "generations" / current["request"], e5_model)
                    else:
                        check_models(e5_model)
                    config = upstream.configure(options["threads"])
                    config["workers"] = workers
                    delta = prepare_delta(folder, parent, batch_docs, config, workers, report)
                verified = v2.run_graph(
                    driver, target, output, v2.approved_config(), options, delta=delta, model=e5_model,
                    progress=report.enter,
                    corpus200_order=[(doc["document_id"], doc["text_sha256"]) for doc in documents[:upper]],
                    publish_progress=report.progress,
                )
            report.enter("validation")
            counts = verified["counts"]
            if counts["nodes"].get("RELEXDocument") != upper or counts["relationships"].get("SIMILAR_TO"):
                raise ValueError("Unexpected published Corpus200 graph")
            report.progress("validation", upper, upper)
            report.values.update(generation=load_checked(marker_path)["generation"], metrics=dict(
                documents_new=50, documents_total=upper,
                entities_total=counts["nodes"].get("RELEXEntity", 0),
                relations_total=counts["relationships"].get("RELEX_REL", 0),
                concepts_total=counts["nodes"].get("RELEXConcept", 0),
                memberships_total=counts["relationships"].get("HAS_SHARED_CONCEPT", 0),
            ))
            report.save("complete")
            write_checked(result_path, report.values)
            return report.values
        except (Exception, KeyboardInterrupt) as error:
            detail = safe_failure(error, report.stage)
            report.values["errors"] += 1
            report.values["failure"] = detail
            report.save("failed")
            write_checked(folder / "failure.json", detail)
            raise


def safe_failure(error, stage):
    failure = {
        "stage": stage,
        "exception_type": type(error).__name__,
        "code": "increment_failed",
    }
    if isinstance(error, ResourceBudgetExceeded):
        failure.update(
            code="resource_budget",
            rss_bytes=error.rss_bytes,
            rss_limit_bytes=error.max_rss_bytes,
            elapsed_seconds=round(error.elapsed_seconds, 3),
            time_limit_seconds=error.max_seconds,
        )
    elif isinstance(error, SharedConceptBudgetReached):
        failure.update(code="resource_budget", **error.resources)
    elif publication.is_memory_failure(error):
        failure["code"] = "neo4j_memory"
    elif isinstance(error, publication.AppendBudgetExceeded):
        failure["code"] = "append_budget"
    return failure


def emit(stage, finished, total, elapsed=0., eta=0.):
    rate = finished / elapsed if elapsed > 0 else 0.
    print(f"SCV2_PROGRESS {stage} {finished} {total} {elapsed:.3f} {rate:.3f} {eta:.3f}", flush=True)


def preflight(connect, e5_model):
    corpus200_documents()
    target = publication.CORPUS200_TARGET
    marker = CORPUS200_OUTPUT / "CURRENT.json"
    with connect(target) as driver, driver.session(database=target.database) as session:
        if marker.is_file():
            current = load_checked(marker)
            if current["target"] != target.record():
                raise ValueError("Invalid Corpus200 target")
            parent = CORPUS200_OUTPUT / "generations" / current["request"]
            payload = v2.saved_payload(
                parent, current, catalog_check=lambda catalog: check_runtime(parent, e5_model, catalog=catalog))
            actual = session.execute_read(publication.verify, payload)["counts"]
        else:
            check_models(e5_model)
            actual = session.execute_read(publication.isolated)
            if any(actual.values()):
                raise ValueError("Expected empty Neo4j before the first Corpus200 batch")
    print(f"PASS documents={actual['nodes'].get('RELEXDocument', 0)}", flush=True)


def run_phase(args, config, options, connect):
    with upstream.MemorySampler() as sampler:
        try:
            staged_operation(args.job, config, options, args.phase, connect=connect,
                             e5_model=args.e5_model, emit=emit)
        finally:
            print(f"SCV2_RSS {args.phase} {sampler.peak}", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--job", help="Стабильный SHA-256 ключ запуска")
    parser.add_argument("--count", type=int)
    parser.add_argument("--corpus200-batch", type=int, choices=range(1, 5))
    parser.add_argument("--topics", nargs="+")
    parser.add_argument("--preflight", action="store_true", help="Сверка снимка, окружения и Neo4j без записи")
    parser.add_argument("--phase", choices=PHASES)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-pages", type=int, default=20)
    parser.add_argument("--docker", action="store_true")
    parser.add_argument("--neo4j-env", type=Path)
    parser.add_argument("--e5-model", type=Path, default=E5)
    resource_options(parser)
    parser.set_defaults(threads=2)
    args = parser.parse_args()
    try:
        if args.docker and args.neo4j_env is not None:
            raise ValueError("Docker requires injected credentials")
        connect = publication.connect_shared_docker if args.docker else lambda target: publication.connect(
            target, args.neo4j_env)
        if args.preflight:
            preflight(connect, args.e5_model)
            return 0
        if args.job is None:
            raise ValueError("Expected a job identifier")
        options = limits(args)
        print("ПРЕДУПРЕЖДЕНИЕ: РУЧНОЙ ЗАПУСК МОЖЕТ ЗАНЯТЬ ПРОДОЛЖИТЕЛЬНОЕ ВРЕМЯ.", flush=True)
        if args.corpus200_batch:
            if not args.docker or args.count is not None or args.topics is not None or not 1 <= args.workers <= 2:
                raise ValueError("Corpus200 runs only with the shared Docker service and frozen inputs")
            if args.phase:
                run_phase(args, dict(batch=args.corpus200_batch, count=50, workers=args.workers), options, connect)
            else:
                corpus200_operation(args.job, args.corpus200_batch, args.workers, options,
                                    connect=connect, e5_model=args.e5_model, emit=emit)
            return 0
        config = settings(args.count, args.topics, args.workers, args.threads, args.max_pages)
        if args.phase:
            run_phase(args, config, options, connect)
        else:
            operation(args.job, config, options, connect=connect, e5_model=args.e5_model, emit=emit)
        return 0
    except (Exception, KeyboardInterrupt) as error:
        try:
            if not args.job or not JOB_ID.fullmatch(args.job):
                raise ValueError("Invalid execution identifier")
            failure = load_checked(CORPUS200_OUTPUT / "increments" / args.job / "failure.json")
        except (OSError, ValueError, KeyError, TypeError):
            failure = safe_failure(error, args.phase or "preflight")
        fields = " ".join(
            f"{key}={failure[key]}"
            for key in ("code", "stage", "exception_type", "rss_bytes", "rss_limit_bytes",
                        "elapsed_seconds", "time_limit_seconds")
            if key in failure
        )
        print(f"SCV2_FAILURE {fields}", flush=True)
        return 1


def interrupted(*_):
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, interrupted)
    raise SystemExit(main())
