"""Пакетная генерация научных вопросов средствами Codex."""

import argparse
import json
import os
import shutil
import sqlite3
import tempfile
import threading
import tomllib
from collections import Counter
from contextlib import closing
from pathlib import Path

from filelock import FileLock
from tqdm import tqdm

from cgraph import corpus200_ragas as pipeline, ragas_corpus
from cgraph.corpus200_ragas_api import InvalidResult, Store, digest, file_sha, json_text

PILOT = dict(zip(pipeline.CATEGORIES, ((10, 3), (15, 4), (15, 3)), strict=True))
VARIANTS = ("original", "paraphrase")
METHOD = "RAGAS-inspired testset generation with direct Codex generation"
EMBEDDING = pipeline.ROOT.parent / "embedding-models/intfloat__e5-small-v2"
CORPUS200_TARGETS = dict(zip(pipeline.CATEGORIES, (
    dict(original=53, paraphrase=22),
    dict(original=84, paraphrase=36),
    dict(original=73, paraphrase=32),
), strict=True))


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, value):
    pipeline.atomic_text(path, json_text(value) + "\n")


def protocol_targets(dataset):
    return CORPUS200_TARGETS if dataset == "Corpus200" else pipeline.targets(500)


def records(items, allowed):
    result = {}
    if not isinstance(items, list):
        raise ValueError("Ожидается список записей")
    for row in items:
        key = row.get("id") if isinstance(row, dict) else None
        if not isinstance(key, str) or key not in allowed or key in result:
            raise ValueError(f"Недопустимый или повторный ID {key}")
        result[key] = row
    return result


def context(node, documents, chunks):
    ctx = dict(node.properties["document_metadata"], text=node.properties["page_content"])
    doc = documents[ctx["document_id"]]
    start, end = ctx["start"], ctx["end"]
    if (type(start) is not int or type(end) is not int or not 0 <= start < end <= len(doc["text"])
            or ctx["text"] != doc["text"][start:end] or ctx["text_sha256"] != doc["text_sha256"]
            or (not chunks and (start or end != len(doc["text"])))):
        raise ValueError(f"Граф расходится со снимком: {ctx['document_id']}")
    return ctx


def initialize(args):
    from cgraph.corpus200_ragas_graph import graph_load

    source, output = args.source.resolve(), args.output.resolve()
    if output.exists() or output.is_relative_to(source):
        raise ValueError("Нужен новый выходной каталог вне исходного checkpoint")
    source_manifest = read(source / "manifest.json")
    args.corpus = source_manifest["dataset"]
    docs, corpus_sha, manifest_sha = ragas_corpus.load(args)
    graph_path = source / "ragas_graph.json"
    graph_sha = file_sha(graph_path)
    if (corpus_sha != source_manifest["corpus_sha256"]
            or manifest_sha != source_manifest["corpus_manifest_sha256"]
            or graph_sha != source_manifest["artifacts_sha256"]["ragas_graph.json"]):
        raise ValueError("Хеши графа или снимка отличаются от базового манифеста")
    graph_data = read(graph_path)
    graph = graph_load(graph_data)
    chunks = args.corpus == ragas_corpus.DATASETS[-1]
    by_id = {doc["document_id"]: doc for doc in docs}
    for node in graph.nodes:
        context(node, by_id, chunks)
    with closing(sqlite3.connect((source / "state.sqlite3").as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        if db.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("Исходный SQLite checkpoint повреждён")
        inherited = db.execute(
            "SELECT kind,id,value FROM records WHERE kind IN ('question','question_provenance','graph','stage') "
            "AND (kind != 'stage' OR id='graph') ORDER BY kind,id"
        ).fetchall()
    baseline = [json.loads(value) for kind, _, value in inherited if kind == "question"]
    stored = {(kind, key): json.loads(value) for kind, key, value in inherited if kind in {"graph", "stage"}}
    if (stored.get(("graph", "complete")) != graph_data or stored.get(("stage", "graph")) !=
            {"nodes": len(graph.nodes), "relationships": len(graph.relationships)}):
        raise ValueError("Файл графа расходится с исходным checkpoint")
    if args.corpus == "Corpus200" and len(baseline) != 25:
        raise ValueError("Для Corpus200 ожидается актуальный checkpoint с 25 принятыми вопросами")
    quota = protocol_targets(args.corpus)
    counts = pipeline.validate_rows(baseline, quota, docs, partial=True, chunks=chunks)
    config = pipeline.Config.model_validate(tomllib.loads(pipeline.DEFAULT_CONFIG.read_text(encoding="utf-8")))
    if config.embedding_revision != source_manifest["embedding_revision"]:
        raise ValueError("Ревизия E5 отличается от базового манифеста")
    pipeline.verified_embedding(args.embedding_model, config)
    for category, amounts in PILOT.items():
        if any(counts[category][variant] + amount > quota[category][variant]
               for variant, amount in zip(VARIANTS, amounts, strict=True)):
            raise ValueError("Базовый checkpoint не оставляет места для квоты пилота")
    provenance = {key for kind, key, _ in inherited if kind == "question_provenance"}
    manifest = dict(method=METHOD, schema_version=3, dataset=args.corpus,
                    question_count=sum(sum(cell.values()) for cell in quota.values()), targets=quota,
                    run_id="codex-v2-" + digest([corpus_sha, graph_sha, baseline, config.model_dump(), quota]),
                    licenses=source_manifest["licenses"], corpus_sha256=corpus_sha,
                    corpus_manifest_sha256=manifest_sha, graph_sha256=graph_sha, baseline=counts,
                    baseline_sha256=digest(baseline), source_manifest_sha256=file_sha(source / "manifest.json"),
                    baseline_run_id=source_manifest["run_id"], embedding_revision=config.embedding_revision,
                    git_revision=pipeline.git_revision(), configuration_sha256=digest(config.model_dump()),
                    input_root=str(args.input_root.resolve()) if args.input_root else None,
                    input_sha256=args.input_sha256, embedding_model=str(args.embedding_model.resolve()))
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".ragas-codex-") as directory:
        work = Path(directory) / "run"
        work.mkdir()
        shutil.copyfile(graph_path, work / "ragas_graph.json")
        if file_sha(work / "ragas_graph.json") != graph_sha:
            raise ValueError("Граф изменился во время копирования")
        with closing(Store(work / "state.sqlite3", legacy=False)) as store:
            with store.transaction() as db:
                db.executemany("INSERT INTO records VALUES (?,?,?)", inherited)
                for row in baseline:
                    key = row["question_id"]
                    if key not in provenance:
                        Store.write(db, "question_provenance", key, dict(
                            question_id=key, baseline_run_id=manifest["baseline_run_id"],
                            checkpoint_status="inherited", per_question_trace="unavailable_in_source"))
        write(work / "configuration.json", config.model_dump())
        write(work / "manifest.json", manifest)
        work.rename(output)


def quota_selection(rows, provenance, quota):
    def ordering(row):
        trace = provenance.get(row["question_id"], {})
        return trace.get("batch_id", ""), row["question_id"]

    kept, overflow = set(), []
    counts = Counter()
    for variant in VARIANTS:
        for row in sorted((row for row in rows if row["variant"] == variant), key=ordering):
            key, category = row["question_id"], row["question_type"]
            trace = provenance.get(key, {})
            parent = row["original_question_id"]
            if counts[(category, variant)] < quota[category][variant] and (parent is None or parent in kept):
                counts[(category, variant)] += 1
                kept.add(key)
            else:
                overflow.append(dict(question=row, provenance=trace,
                                     reason="parent_outside_quota" if parent and parent not in kept else "quota"))
    return overflow


def migrate_targets(args):
    source, output = args.source.resolve(), args.output
    if output.exists() or output.is_relative_to(source):
        raise ValueError("Нужен новый выходной каталог вне исходного checkpoint")
    if not (source / "manifest.json").is_file() or not (source / "state.sqlite3").is_file():
        raise ValueError("Исходный checkpoint Codex отсутствует")
    quota = protocol_targets("Corpus200")
    with FileLock(str(source) + ".lock", timeout=0):
        original = read(source / "manifest.json")
        if original.get("method") != METHOD or original["dataset"] != "Corpus200" or original["question_count"] != 1000:
            raise ValueError("Ожидается исходный Codex checkpoint Corpus200 на 1000 вопросов")
        args.corpus, args.input_root, args.input_sha256 = "Corpus200", None, None
        docs, corpus_sha, manifest_sha = ragas_corpus.load(args)
        if (corpus_sha != original["corpus_sha256"] or manifest_sha != original["corpus_manifest_sha256"]
                or file_sha(source / "ragas_graph.json") != original["graph_sha256"]):
            raise ValueError("Исходный снимок или граф изменились")
        ignored = {"STATE.md", "progress.json", "coverage.json", "questions.jsonl", "questions.csv",
                   "question_provenance.jsonl", "api_stats.json", "REPORT.md"}
        with tempfile.TemporaryDirectory(dir=output.parent, prefix=".ragas-retarget-") as directory:
            work = Path(directory) / "run"
            shutil.copytree(source, work, ignore=lambda _, names: {
                name for name in names if name.startswith("state.sqlite3") or name in ignored})
            uri = (source / "state.sqlite3").as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True)) as src, closing(sqlite3.connect(work / "state.sqlite3")) as dest:
                if src.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                    raise ValueError("Исходный SQLite checkpoint повреждён")
                src.backup(dest)
            if file_sha(work / "ragas_graph.json") != original["graph_sha256"]:
                raise ValueError("Копия графа отличается от снимка")
            with closing(Store(work / "state.sqlite3", legacy=False)) as store:
                rows = store.rows("question")
                pipeline.validate_rows(rows, original["targets"], docs, partial=True)
                provenance = {row["question_id"]: row for row in store.rows("question_provenance")}
                overflow = quota_selection(rows, provenance, quota)
                with store.transaction() as db:
                    for item in overflow:
                        key = item["question"]["question_id"]
                        Store.write(db, "codex_overflow", key, item)
                        db.execute("DELETE FROM records WHERE kind IN ('question','question_provenance') AND id=?",
                                   (key,))
                pipeline.validate_rows(store.rows("question"), quota, docs, partial=True)
            manifest = dict(original, question_count=300, targets=quota,
                            run_id="codex-v2-" + digest([original["run_id"], quota]),
                            quota_migration=dict(previous_run_id=original["run_id"],
                                                 previous_targets=original["targets"],
                                                 previous_manifest_sha256=file_sha(source / "manifest.json"),
                                                 revision=pipeline.git_revision(), preserved=len(rows),
                                                 transferred=len(rows) - len(overflow), overflow=len(overflow)))
            manifest.pop("artifacts_sha256", None)
            manifest.pop("status", None)
            write(work / "manifest.json", manifest)
            pipeline.atomic_text(work / "overflow.jsonl", "".join(json_text(row) + "\n" for row in overflow))
            work.rename(output)


def phase_targets(manifest, passed):
    if passed:
        return manifest["targets"]
    return {category: {variant: manifest["baseline"][category][variant] + count
                       for variant, count in zip(VARIANTS, PILOT[category], strict=True)}
            for category in pipeline.CATEGORIES}


def original_scenarios(output, category, config, processed):
    from cgraph.corpus200_ragas_graph import PERSONAS, distinct_sources, graph_load, subgraphs

    graph = graph_load(read(output / "ragas_graph.json"))
    for turn in range(config.max_passes):
        seed = config.seed + turn
        views = subgraphs(graph, category, seed)
        if category == pipeline.CATEGORIES[2]:
            views = sorted(views, key=lambda view: view.relationships[0].get_property("summary_similarity"),
                           reverse=True)
        for view in views:
            if view.relationships and not distinct_sources(view.relationships[0]):
                continue
            nodes = sorted(view.nodes, key=lambda node: str(node.id))
            node_ids = [str(node.id) for node in nodes]
            key = digest([category, seed, node_ids])
            if key in processed:
                continue
            contexts = [dict(node.properties["document_metadata"], text=node.properties["page_content"])
                        for node in nodes]
            focus = [dict(entities=node.get_property("entities"), themes=node.get_property("themes")) for node in nodes]
            edge = view.relationships[0] if view.relationships else None
            yield dict(id=key, category=category, variant="original", contexts=contexts, seed=seed,
                       nodes=node_ids, edge=str(edge.id) if edge else None, focus=focus,
                       summary_similarity=edge.get_property("summary_similarity") if edge else None,
                       persona=PERSONAS[int(key[:8], 16) % len(PERSONAS)][0])


def paraphrase_scenarios(rows, category, config, processed):
    used = {row["original_question_id"] for row in rows if row["variant"] == "paraphrase"}
    originals = sorted((row for row in rows if row["variant"] == "original" and row["question_type"] == category),
                       key=lambda row: digest([config.seed, row["question_id"]]))
    for parent in originals:
        key = parent["question_id"]
        if key in used:
            continue
        for attempt in range(config.paraphrase_attempts):
            identifier = digest(["paraphrase", key, attempt])
            if identifier not in processed:
                yield dict(id=identifier, category=category, variant="paraphrase",
                           contexts=parent["contexts"], original=parent, attempt=attempt)
                break


def candidate(scenario, draft):
    question = draft.get("question")
    if not isinstance(question, str) or not question.strip().endswith("?"):
        raise InvalidResult("invalid_question")
    if scenario["variant"] == "paraphrase":
        return pipeline.rewrite_row(scenario["original"], question)
    answer = draft.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        raise InvalidResult("empty_answer")
    contexts = scenario["contexts"]
    category = scenario["category"]
    return dict(question_id="q-" + scenario["id"][:32], question_type=category, variant="original",
                original_question_id=None, question=question.strip(), reference_answer=answer.strip(),
                reference_contexts=[ctx["text"] for ctx in contexts],
                document_ids=[ctx["document_id"] for ctx in contexts], contexts=contexts,
                ragas_synthesizer=category + "_query_synthesizer", ragas_query_style=None,
                ragas_query_length=None, ragas_persona=scenario["persona"],
                evidence=pipeline.evidence_spans(draft.get("quotes"), contexts))


def prepare(store, batch, drafts, args, manifest, config):
    from cgraph.corpus200_ragas_graph import LocalE5

    if batch.get("prepared") is not None:
        raise ValueError("Этот пакет уже подготовлен")
    if not args.author or not args.author.strip():
        raise ValueError("Укажите фактического автора через --author")
    pipeline.verified_embedding(Path(manifest["embedding_model"]), config)
    rows = store.rows("question") + [item["question"] for item in store.rows("codex_overflow")]
    embeddings = LocalE5(Path(manifest["embedding_model"]), store, None, threading.Event())
    embeddings.batch_size = 8
    index = pipeline.DuplicateIndex(rows, embeddings, config, None)
    prepared = {}
    for scenario in tqdm(batch["scenarios"], desc="E5 и структура", unit="вопрос"):
        key = scenario["id"]
        try:
            if key not in drafts:
                raise InvalidResult("no_draft")
            row = candidate(scenario, drafts[key])
            indexed, close = index.local(row, index.items)
            index.add(row, indexed)
            prepared[key] = dict(row=row, neighbors=close[:config.semantic_candidate_limit])
        except InvalidResult as exc:
            prepared[key] = dict(reject=str(exc))
    store.put("codex_batch", batch["id"], dict(batch, prepared=prepared, author=args.author.strip(),
                                             draft_sha256=file_sha(args.file), drafts=drafts))


def check_review(review, row, neighbors):
    if review.get("reject"):
        raise InvalidResult(str(review["reject"]))
    for field in ("reviewer", "blind_answer"):
        if not isinstance(review.get(field), str) or not review[field].strip():
            raise ValueError(f"Отсутствует обязательное поле проверки {field}")
    missing = review.get("missing")
    if (not isinstance(missing, dict) or set(missing) != set(row["document_ids"])
            or any(not isinstance(value, str) or not value.strip() for value in missing.values())):
        raise InvalidResult("source_necessity")
    if review.get("duplicate") is not False:
        raise InvalidResult("duplicate_or_unresolved")
    if neighbors and (not isinstance(review.get("duplicate_reason"), str) or not review["duplicate_reason"].strip()):
        raise ValueError("Для E5-соседей требуется содержательное решение")
    pipeline.verify_verdict(dict(review, needed_document_ids=list(missing), quotes=row["evidence"]), row,
                            original=row if row["variant"] == "paraphrase" else None)


def accept(store, batch, reviews, manifest, docs):
    if batch.get("prepared") is None:
        raise ValueError("Сначала выполните prepare")
    if not {key for key, result in batch["prepared"].items() if "row" in result} <= reviews.keys():
        raise ValueError("Проверка должна содержать решение по каждому подготовленному вопросу")
    additions, decisions, overflow = [], {}, []
    current = store.rows("question")
    quota = phase_targets(manifest, store.get("codex", "pilot"))
    counts = Counter((row["question_type"], row["variant"]) for row in current)
    parents = {row["question_id"] for row in current if row["variant"] == "original"}
    for scenario in batch["scenarios"]:
        key = scenario["id"]
        result = batch["prepared"][key]
        reason = result.get("reject")
        if reason is None:
            row, review = result["row"], reviews[key]
            try:
                check_review(review, row, result["neighbors"])
            except InvalidResult as exc:
                reason = str(exc)
            else:
                trace = dict(question_id=row["question_id"], method=METHOD, scenario_id=key,
                             scenario={field: scenario[field] for field in
                                       ("nodes", "edge", "seed", "attempt", "summary_similarity")
                                       if field in scenario}, generator=batch["author"], batch_id=batch["id"],
                             draft_sha256=batch["draft_sha256"], review=review, e5_neighbors=result["neighbors"],
                             graph_sha256=manifest["graph_sha256"])
                cell = row["question_type"], row["variant"]
                parent = row["original_question_id"]
                if manifest.get("quota_migration") and (counts[cell] >= quota[cell[0]][cell[1]]
                                                        or (parent and parent not in parents)):
                    overflow.append(dict(question=row, provenance=trace, reason="pending_at_retarget"))
                    reason = "accepted_outside_quota"
                else:
                    counts[cell] += 1
                    additions.append((row, trace))
        decisions[key] = dict(category=scenario["category"], variant=scenario["variant"],
                              reason=reason or "accepted")
    rows = current + [row for row, _ in additions]
    pipeline.validate_rows(rows, quota, docs, partial=True, chunks=manifest["dataset"] == ragas_corpus.DATASETS[-1])
    with store.transaction() as db:
        for row, trace in additions:
            Store.write(db, "question", row["question_id"], row)
            Store.write(db, "question_provenance", row["question_id"], trace)
        for key, item in decisions.items():
            Store.write(db, "candidate", key, item)
        for item in overflow:
            Store.write(db, "codex_overflow", item["question"]["question_id"], item)
        Store.write(db, "codex_batch", batch["id"], dict(batch, reviews=reviews, done=True))


def next_batch(args, store, config, manifest, counts, passed):
    from itertools import islice

    processed = {scenario["id"] for batch in store.rows("codex_batch") for scenario in batch["scenarios"]}
    quota = phase_targets(manifest, passed)
    scenarios = []
    for variant in VARIANTS:
        for category in pipeline.CATEGORIES:
            if args.category and category != args.category:
                continue
            size = min(args.size - len(scenarios), quota[category][variant] - counts[category][variant])
            if size <= 0:
                continue
            pool = (original_scenarios(args.output, category, config, processed) if variant == "original"
                    else paraphrase_scenarios(store.rows("question"), category, config, processed))
            scenarios.extend(islice(pool, size))
    if not scenarios:
        return None
    key = f"{store.count('codex_batch') + 1:04d}"
    batch = dict(id=key, scenarios=scenarios, scheduler_git_revision=pipeline.git_revision())
    store.put("codex_batch", key, batch)
    return batch


def materials(output, batch):
    key = batch["id"]
    write(output / f"{key}-scenarios.json", batch["scenarios"])
    if batch.get("prepared") is not None:
        blind = [dict(id=key, question=item["row"]["question"], category=item["row"]["question_type"],
                      contexts=item["row"]["contexts"]) for key, item in batch["prepared"].items() if "row" in item]
        write(output / f"{key}-blind.json", blind)
        write(output / f"{key}-prepared.json", batch["prepared"])


def status(output, store, manifest, docs):
    batches = store.rows("codex_batch")
    rows = store.rows("question")
    counts = Counter((row["question_type"], row["variant"]) for row in rows)
    decisions = Counter(row["reason"] for row in store.rows("candidate") if row["reason"])
    pending = next((batch for batch in batches if not batch.get("done")), None)
    accepted = sum(counts.values())
    target = manifest["question_count"]
    inherited = sum(sum(cell.values()) for cell in manifest["baseline"].values())
    pilot = store.get("codex", "pilot")
    pilot_state = "PASS" if pilot else "ожидает проверки" if accepted - inherited == 50 else "в работе"
    coverage = {doc["document_id"]: Counter() for doc in docs}
    for row in rows:
        for doc_id in row["document_ids"]:
            coverage[doc_id][row["variant"]] += 1
            coverage[doc_id][row["question_type"]] += 1
    covered = sum(counts["original"] > 0 for counts in coverage.values())
    write(output / "coverage.json", dict(documents=len(docs), covered_by_originals=covered,
                                         uncovered=[key for key, counts in coverage.items() if not counts["original"]],
                                         by_document=coverage))
    overflow = store.rows("codex_overflow")
    if overflow or manifest.get("quota_migration"):
        pipeline.atomic_text(output / "overflow.jsonl", "".join(json_text(row) + "\n" for row in overflow))
    lines = [f"# {manifest['dataset']} · {METHOD}", "", f"Принято **{accepted}/{target}**. "
             f"Унаследовано {inherited}, новых {accepted - inherited}. Пилот — {pilot_state}.",
             "", "| Категория | Оригиналы | Перефразирования |", "| --- | ---: | ---: |"]
    for category, cell in manifest["targets"].items():
        lines.append(f"| {category} | {counts[category, 'original']}/{cell['original']} | "
                     f"{counts[category, 'paraphrase']}/{cell['paraphrase']} |")
    completed = [batch["id"] for batch in batches if batch.get("done")]
    lines += ["", f"Обработаны пакеты {', '.join(completed) or '—'}. "
              f"Сценариев {sum(len(batch['scenarios']) for batch in batches if batch.get('done'))}.",
              f"Текущий пакет — {pending['id'] if pending else '—'}.",
              f"Осталось принять {target - accepted}.",
              f"Принято сверх квот и сохранено отдельно — {len(overflow)}.",
              f"Покрытие оригиналами — {covered}/{len(docs)} документов. Детали в `coverage.json`.",
              f"Checkpoint — `{output / 'state.sqlite3'}`.", "",
              "Для продолжения выполнить `next` с тем же `--output` и следовать docs/RAGAS_CODEX.md.", ""]
    pipeline.atomic_text(output / "STATE.md", "\n".join(lines))
    write(output / "progress.json", dict(accepted=accepted, new=accepted-inherited, pilot=pilot_state,
                                         completed_batches=completed, pending=pending["id"] if pending else None,
                                         decisions=dict(decisions)))


class NoExternalUsage:
    def stats(self):
        return dict(prompt_tokens=0, completion_tokens=0, cache_hits=0, external_llm_requests=0)


def run(args, store, manifest, config, docs):
    action = args.action
    passed = store.get("codex", "pilot")
    counts = pipeline.validate_rows(store.rows("question"), phase_targets(manifest, passed), docs, partial=True,
                                    chunks=manifest["dataset"] == ragas_corpus.DATASETS[-1])
    batch = next((item for item in store.rows("codex_batch") if not item.get("done")), None)
    if action == "next":
        batch = batch or next_batch(args, store, config, manifest, counts, passed)
        if batch:
            materials(args.output, batch)
            print(batch["id"])
        elif counts != phase_targets(manifest, passed):
            raise ValueError("Нет доступных сценариев для выбранных квот")
    elif action in {"prepare", "accept"}:
        if not args.file or not batch:
            raise ValueError("Нужны активный пакет и --file")
        items = records(read(args.file), {scenario["id"] for scenario in batch["scenarios"]})
        if action == "prepare":
            prepare(store, batch, items, args, manifest, config)
            materials(args.output, store.get("codex_batch", batch["id"]))
        else:
            accept(store, batch, items, manifest, docs)
    elif action == "pilot-pass":
        if passed or counts != phase_targets(manifest, None) or batch or not args.file:
            raise ValueError("Пилот должен содержать 50 новых принятых записей по заданным квотам")
        verdict = read(args.file)
        if not isinstance(verdict, dict) or verdict.get("status") != "PASS" or not verdict.get("review"):
            raise ValueError("Требуется отчёт о прохождении отдельной проверки пилота")
        store.put("codex", "pilot", verdict)
    elif action == "export":
        if not passed or counts != manifest["targets"] or batch:
            raise ValueError("Итоговый экспорт требует пройденного пилота и всех целевых квот")
        pipeline.report(args.output, store, NoExternalUsage(), manifest, "COMPLETE", export=True)
        report_path = args.output / "REPORT.md"
        report = report_path.read_text(encoding="utf-8").split("\n", 1)[1]
        pipeline.atomic_text(report_path, f"# {manifest['dataset']} · {METHOD}\n" + report)
        exported = read(args.output / "manifest.json")
        exported["artifacts_sha256"]["REPORT.md"] = file_sha(report_path)
        exported["artifacts_sha256"]["coverage.json"] = file_sha(args.output / "coverage.json")
        if (args.output / "overflow.jsonl").is_file():
            exported["artifacts_sha256"]["overflow.jsonl"] = file_sha(args.output / "overflow.jsonl")
        write(args.output / "manifest.json", exported)
    status(args.output, store, manifest, docs)


def main(argv=None):
    os.environ["RAGAS_DO_NOT_TRACK"] = "true"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("init", "retarget", "next", "prepare", "accept", "status", "pilot-pass", "export"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--input-root", type=Path)
    parser.add_argument("--input-sha256")
    parser.add_argument("--embedding-model", type=Path, default=EMBEDDING)
    parser.add_argument("--category", choices=pipeline.CATEGORIES)
    parser.add_argument("--size", type=int, choices=range(10, 21), default=15)
    parser.add_argument("--file", type=Path)
    parser.add_argument("--author")
    args = parser.parse_args(argv)
    args.output = args.output.resolve()
    if args.action in {"init", "retarget"} and not args.source:
        parser.error(f"{args.action} требует --source")
    if args.action in {"init", "retarget", "prepare"}:
        print("ВНИМАНИЕ: ЛОКАЛЬНАЯ ПРОВЕРКА ГРАФА ИЛИ E5 МОЖЕТ ЗАНЯТЬ ВРЕМЯ.", flush=True)
    with FileLock(str(args.output) + ".lock", timeout=0):
        if args.action == "init":
            initialize(args)
        elif args.action == "retarget":
            migrate_targets(args)
        manifest = read(args.output / "manifest.json")
        args.corpus = manifest["dataset"]
        args.input_root = Path(manifest["input_root"]) if manifest["input_root"] else None
        args.input_sha256 = manifest["input_sha256"]
        docs, corpus_sha, manifest_sha = ragas_corpus.load(args)
        if (corpus_sha != manifest["corpus_sha256"] or manifest_sha != manifest["corpus_manifest_sha256"]
                or file_sha(args.output / "ragas_graph.json") != manifest["graph_sha256"]):
            raise ValueError("Изменились закреплённые входы эксперимента")
        config = pipeline.Config.model_validate(read(args.output / "configuration.json"))
        if digest(config.model_dump()) != manifest["configuration_sha256"]:
            raise ValueError("Изменился закреплённый профиль проверок")
        with closing(Store(args.output / "state.sqlite3", legacy=False)) as store:
            run(args, store, manifest, config, docs)


if __name__ == "__main__":
    main()
