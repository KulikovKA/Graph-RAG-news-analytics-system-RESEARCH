"""Генератор тестовых наборов RAGAS для закреплённых научных корпусов."""

import argparse
import json
import os
import re
import sqlite3
import sys
import tempfile
import threading
import time
import tomllib
from contextlib import closing
from pathlib import Path
from uuid import uuid4

import httpx

from cgraph import corpus200_ragas as pipeline, ragas_corpus
from cgraph.corpus200_ragas_api import Groq, InvalidResult, ProviderError, RunStopped, Store, digest, file_sha, json_text
from cgraph.ragas_batch import BatchSettings
from cgraph.ragas_local import DEFAULT_NER
from cgraph.ragas_router import Ledger, Router, RouterConfig, default_ledger

DEFAULT_ROUTER = pipeline.ROOT / "config/ragas_router.toml"
LEGACY_CODE = {
    "corpus200_ragas.py": "cca3382d0e0a58dde1122726eacfbb10d7a76e8f4fc979602fa1e8f3ec6f3341",
    "corpus200_ragas_api.py": "df9987a75a6d0cb900c7e7de7019dc3b7f001383f9e0afa2c92ad3ff53af82b2",
    "corpus200_ragas_graph.py": "92339e8a775f2bbe23848d9b70e36ee1b15e3c8c46d04a1072703cff5746086b",
}
LEGACY_LOCK = "60c387eee50dd6e2241e0c61fc2ba01b9f59d7ed721e7f348e69cab6a926ee63"
V2_CODE_DIGEST = "58c3ac9a68052f823d8b02f686d7e6790243e40eb054c96a727863dc37bdfc2c"
V3_CODE_DIGESTS = {
    "71f3836613af0208ac6326d4c70bbaa0a57fd351527b2d6af88f1c53ba6340d3",  # dfab021
    "3faa7cbb4911ab7214a98306118ef8866d365267b6a39408679b76695c272308",  # 3e1c218
    "fd6a1cddd89f350426be165d4fc61ea790cb0ef65cb4d5f4f4d63dd5cf159edb",  # 61e5cd8
}


def quota_history(manifest):
    uri = Path(manifest["quota_db"]).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        return {role: dict(calls=calls, prompt=prompt, completion=completion, accounted=charged, last_id=last)
                for role, calls, prompt, completion, charged, last in db.execute(
                    "SELECT role,COUNT(*),COALESCE(SUM(prompt),0),COALESCE(SUM(completion),0),"
                    "COALESCE(SUM(charged),0),MAX(id) FROM calls WHERE scope=? AND run=? GROUP BY role",
                    (manifest["quota_scope"], manifest["run_id"]),
                )}


def migrate(args, config, routing, docs, corpus_sha, corpus_manifest_sha, batch=None):
    from cgraph.corpus200_ragas_graph import graph_load, source_node

    previous_v3 = getattr(args, "from_v3", None)
    from_version = 3 if previous_v3 else 2 if batch else 1
    source = (previous_v3 or (args.from_v2 if batch else args.from_v1)).resolve(strict=True)
    output = args.output.resolve()
    if output.exists() or output.is_relative_to(source):
        raise ValueError("Для миграции нужен новый каталог вне исходного запуска")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".ragas-migrate-", dir=output.parent) as temp:
        work = Path(temp) / "copy"
        work.mkdir()
        original = (source / "state.sqlite3").as_uri() + "?mode=ro"
        with closing(sqlite3.connect(original, uri=True)) as src, closing(sqlite3.connect(work / "state.sqlite3")) as dst:
            src.backup(dst)
            if dst.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
                raise ValueError("SQLite integrity_check завершился ошибкой")
        with closing(Store(work / "state.sqlite3", legacy=False)) as store:
            old = store.get("run", "manifest")
            if not old or old.get("schema_version") != from_version or old["dataset"] != "Corpus200":
                raise ValueError(f"Нужен исходный checkpoint Corpus200 RAGAS v{from_version}")
            selected = set(old["document_ids"])
            docs = [doc for doc in docs if doc["document_id"] in selected]
            config_data = config.model_dump(mode="json")
            source_config = config_data | ({"router": old["router"]} if batch else {})
            if previous_v3:
                source_config["batch"] = old["batch"]
            if json.loads((source / "configuration.json").read_text(encoding="utf-8")) != source_config:
                raise ValueError(f"Конфигурация v{from_version} не совпадает с исходным запуском")
            expected = pipeline.build_manifest(old["question_count"], docs, corpus_sha, config,
                                               corpus_manifest_sha=corpus_manifest_sha,
                                               routing=routing if batch else None, scope=args.quota_scope,
                                               batch=batch if previous_v3 else None)
            if batch:
                authorized = V3_CODE_DIGESTS if previous_v3 else {V2_CODE_DIGEST}
                if digest(old["code_sha256"]) not in authorized:
                    raise ValueError(f"Checkpoint записан неизвестной версией v{from_version}")
                expected["code_sha256"] = old["code_sha256"]
                expected["quota_db"] = str(args.quota_db.resolve())
            else:
                expected["code_sha256"] = LEGACY_CODE
                expected["lock_sha256"] = LEGACY_LOCK
            differences = [field for field, value in expected.items() if old.get(field) != value]
            if differences:
                raise ValueError(f"Несовместимые поля checkpoint v{from_version} — {', '.join(differences)}")

            payload = store.get("graph", "complete")
            graph_stage = store.get("stage", "graph")
            if payload is None or graph_stage is None:
                raise ValueError("В checkpoint отсутствует завершённый граф Corpus200")
            graph_file = (source / "ragas_graph.json").read_bytes()
            if json.loads(graph_file) != payload:
                raise ValueError("Файл графа отличается от SQLite checkpoint")
            graph = graph_load(payload)
            expected_nodes = [source_node(doc) for doc in docs]
            if (len(graph.nodes) != len(expected_nodes)
                    or graph_stage != {"nodes": len(graph.nodes), "relationships": len(graph.relationships)}):
                raise ValueError("Граф не соответствует завершённому этапу")
            for node, expected_node in zip(graph.nodes, expected_nodes, strict=True):
                if (node.id != expected_node.id or node.type != expected_node.type
                        or any(node.properties.get(key) != value for key, value in expected_node.properties.items())):
                    raise ValueError("Узлы графа расходятся с исходным снимком")
            if (len({edge.id for edge in graph.relationships}) != len(graph.relationships)
                    or any(edge.source.id == edge.target.id for edge in graph.relationships)):
                raise ValueError("Повторные рёбра или петли в checkpoint")
            stages = [stage for stage in pipeline.STAGES if store.get("stage", stage) is not None]
            if stages != list(pipeline.STAGES[:len(stages)]):
                raise ValueError("Нарушена последовательность завершённых этапов")
            if args.count is not None or args.smoke_documents is not None:
                raise ValueError("Миграция наследует размер набора и список документов")
            questions = store.rows("question")
            counts = pipeline.validate_rows(questions, old["targets"], docs, partial="validate" not in stages)
            for variant, stage in (("original", "originals"), ("paraphrase", "paraphrases")):
                if stage in stages and any(row[variant] != old["targets"][name][variant] for name, row in counts.items()):
                    raise ValueError(f"Checkpoint завершённого этапа {stage} расходится с целевым размером")
            accepted = sum(row["reason"] == "accepted" for row in store.rows("candidate"))
            if accepted != len(questions):
                raise ValueError("Счётчик принятых кандидатов расходится с вопросами")
            new = pipeline.build_manifest(old["question_count"], docs, corpus_sha, config,
                                          corpus_manifest_sha=corpus_manifest_sha, routing=routing,
                                          scope=args.quota_scope, batch=batch)
            migration = dict(graph_sha256=digest(payload), questions_sha256=digest(questions), stages=stages,
                             nodes=len(graph.nodes), relationships=len(graph.relationships), questions=len(questions))
            if batch:
                migration["quota_history"] = quota_history(old)
            new.update(run_id=old["run_id"] if batch else "v1-" + digest(old), quota_db=str(args.quota_db.resolve()),
                       started_utc=old["started_utc"], initial_git_revision=pipeline.git_revision(), migration=migration)
            with store.transaction() as db:
                archive = (f"v3_manifest_{digest(old['code_sha256'])[:12]}" if previous_v3
                           else "v2_manifest" if batch else "legacy_manifest")
                Store.write(db, "run", archive, old)
                Store.write(db, "run", "manifest", new)
            (work / "ragas_graph.json").write_bytes(graph_file)
            for name in ("questions.jsonl", "questions.csv"):
                if "export" in stages:
                    raw = (source / name).read_bytes()
                    exported = json.loads((source / "manifest.json").read_text(encoding="utf-8"))["artifacts_sha256"]
                    (work / name).write_bytes(raw)
                    if file_sha(work / name) != exported[name]:
                        raise ValueError(f"Повреждён исходный экспорт {name}")
            configuration = config_data | {"router": new["router"]}
            if batch:
                configuration["batch"] = new["batch"]
            pipeline.atomic_text(work / "configuration.json", json_text(configuration) + "\n")
            files = {path.name: file_sha(path) for path in work.iterdir() if path.suffix in (".json", ".jsonl", ".csv")}
            pipeline.atomic_text(work / "manifest.json", json_text(new | {"status": "MIGRATED",
                                                                         "artifacts_sha256": files}) + "\n")
        if output.exists():
            raise ValueError("Каталог миграции уже существует")
        work.rename(output)
    print(json_text({"migration": "PASS", "output": str(output), **migration}))
    return 0


FIXTURES = (
    (
        "Two trays were dried together. The copper tray retained 17 grams of powder after drying. "
        "The ceramic tray retained 23 grams of powder after drying.",
        "Which tray retained more powder, and how many grams did it retain?",
        "ceramic", 23, "The ceramic tray retained 23 grams of powder after drying.",
    ),
    (
        "At noon, Station Ash recorded 41 millimeters of rain. Station Birch recorded 14 millimeters of rain at noon.",
        "Which station recorded less rain, and how many millimeters did it record?",
        "birch", 14, "Station Birch recorded 14 millimeters of rain at noon.",
    ),
    (
        "The February inventory lists 32 items for the north depot. The March inventory lists 27 items "
        "for the north depot. The south depot had 29 items in March.",
        "Which depot had more items in March, and how many items did it have?",
        "south", 29, "The south depot had 29 items in March.",
    ),
)
DIAGNOSTIC_NAMES = {
    "ceramic": {"ceramic", "ceramic tray", "the ceramic tray"},
    "birch": {"birch", "station birch", "the birch station", "birch station"},
    "south": {"south", "south depot", "the south depot"},
}


def diagnose(args, config, routing):
    key = pipeline.secret()
    if not key:
        raise ProviderError("В окружении или .env отсутствует GROQ_API_KEY")
    compare = args.stage == "compare"
    if compare and not args.confirm_free_tier:
        raise ValueError("Для сравнения подтвердите бюджет запросов через --confirm-free-tier")
    with pipeline.http_client(key, config, 1) as client:
        response = client.get(Groq.BASE + "/models")
        if response.status_code != 200:
            raise ProviderError(f"Groq GET /models HTTP {response.status_code}")
        models = {row["id"] for row in response.json()["data"] if row.get("active", True)}
        listing = {model.model: model.model in models for model in routing.models.values()}
        listing["llama-3.3-70b-versatile"] = "llama-3.3-70b-versatile" in models
        print(json_text({"listed": listing}))
        if not args.confirm_free_tier:
            return 0
        budget = config.groq.model_copy(update={"max_attempts": 1})
        stop = threading.Event()
        rows = {}
        with (closing(Store(":memory:", legacy=False)) as store,
              closing(Ledger(args.quota_db.resolve(), args.quota_scope, uuid4().hex, budget)) as ledger):
            router = Router(client, ledger, store, routing, pipeline.tokenizer(), config.seed, stop)
            for alias, model in routing.models.items():
                if model.model not in models:
                    rows[model.model] = {"status": "NOT LISTED"}
                    continue
                results = []
                fixtures = FIXTURES if compare else ((None, 'Return JSON {"ok": true}.', None, None, None),)
                for source, question, target, amount, quote in fixtures:
                    data = json_text(dict(source=source, question=question))
                    prompt = ("Using only the source, return the lowercase name as name, the integer as amount, "
                              "and one full sentence copied verbatim as quote. " + data) if compare else question
                    try:
                        body = router.complete(prompt, system=pipeline.SOURCE_RULE, max_completion_tokens=256,
                                               role="validation", only=alias)
                        answer = router.parse_object(body)
                        if compare:
                            name = answer.get("name")
                            correct = (isinstance(name, str) and pipeline.normalized(name) in DIAGNOSTIC_NAMES[target]
                                       and type(answer.get("amount")) is int
                                       and answer["amount"] == amount)
                            exact = answer.get("quote") == quote
                            results.append(dict(status="PASS" if correct and exact else "FAIL",
                                                answer_correct=correct, exact_quote=exact))
                        else:
                            results.append(dict(status="PASS" if answer == {"ok": True} else "FAIL"))
                    except (ProviderError, InvalidResult) as exc:
                        results.append(dict(status="BLOCKED" if isinstance(exc, ProviderError) else "FAIL",
                                            error=str(exc)))
                rows[model.model] = {"cases": results}
            result = dict(mode=args.stage, seed=config.seed, fixtures_sha256=digest(FIXTURES) if compare else None,
                          models=rows, usage=router.stats())
        print(json_text(result))
        if args.diagnostic_report:
            args.diagnostic_report.parent.mkdir(parents=True, exist_ok=True)
            pipeline.atomic_text(args.diagnostic_report, json_text(result) + "\n")
        return int(not any(case["status"] == "PASS" for row in rows.values() for case in row.get("cases", [])))


def log_mlflow(uri, manifest, status, counts, stats):
    api = uri.rstrip("/") + "/api/2.0/mlflow/"
    token = os.environ.get("MLFLOW_TRACKING_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    experiment = os.environ.get("MLFLOW_EXPERIMENT_ID", "0")
    run_key = manifest["run_id"]
    stamp = int(time.time() * 1000)
    metrics = {key: stats[key] for key in ("prompt_tokens", "completion_tokens", "accounted_tokens", "cache_hits",
                                         "fallback_attempts", "http_seconds")}
    metrics.update({f"accepted.{category}.{variant}": count for (category, variant), count in counts.items()})
    for model, row in stats["models"].items():
        model = re.sub(r"[^a-zA-Z0-9_.\-/]", "_", model)
        metrics.update({f"{model}.{key}": row[key] for key in
                        ("prompt_tokens", "completion_tokens", "http_seconds", "fallback_attempts")})
        metrics.update({f"{model}.status.{key}": count for key, count in row["status"].items()})
        metrics.update({f"{model}.remaining.{key}": amount for key, amount in row["remaining"].items()})
    step = sum(stats["status"].values())
    for stage, measurements in stats.get("local_graph", {}).items():
        metrics.update({f"local.{stage}.{key}": value for key, value in measurements.items()})
    try:
        with httpx.Client(headers=headers, timeout=8, follow_redirects=False) as client:
            def post(route, data):
                response = client.post(api + route, json=data)
                response.raise_for_status()
                return response.json()

            found = post("runs/search", dict(experiment_ids=[experiment], max_results=2,
                                             filter=f"tags.ragas_run_id = '{run_key}'")).get("runs", [])
            if len(found) > 1:
                raise ValueError("Несколько MLflow runs с одним ragas_run_id")
            tags = [dict(key="ragas_run_id", value=run_key), dict(key="dataset", value=manifest["dataset"]),
                    dict(key="corpus_sha256", value=manifest["corpus_sha256"])]
            run = found[0] if found else post("runs/create", dict(experiment_id=experiment,
                     run_name=f"RAGAS {manifest['dataset']}", start_time=stamp, tags=tags))["run"]
            run_id = run["info"]["run_id"]
            post("runs/log-batch", dict(run_id=run_id, metrics=[
                dict(key=name, value=float(value), timestamp=stamp, step=step) for name, value in metrics.items()
            ], tags=[dict(key="ragas_status", value=status)]))
            if status in ("PASS", "FAIL"):
                post("runs/update", dict(run_id=run_id, status="FINISHED" if status == "PASS" else "FAILED",
                                         end_time=stamp))
            return dict(status="PASS", run_id=run_id)
    except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
        return dict(status="BLOCKED", error_type=type(exc).__name__)


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", choices=ragas_corpus.DATASETS, default="Corpus200")
    parser.add_argument("--input-root", type=Path)
    parser.add_argument("--input-sha256")
    parser.add_argument("--config", type=Path, default=pipeline.DEFAULT_CONFIG)
    parser.add_argument("--router-config", type=Path, default=DEFAULT_ROUTER)
    parser.add_argument("--profile", choices=("v2", "v3"), default="v3")
    parser.add_argument("--batch-config", type=Path)
    parser.add_argument("--quota-db", type=Path, default=default_ledger())
    parser.add_argument("--quota-scope", default="groq-default")
    parser.add_argument("--stage", choices=("all", "audit", "probe", "compare", "migrate", *pipeline.STAGES), default="all")
    parser.add_argument("--from-v1", type=Path)
    parser.add_argument("--from-v2", type=Path)
    parser.add_argument("--from-v3", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--diagnostic-report", type=Path)
    parser.add_argument("--embedding-model", type=Path, default=pipeline.ROOT.parent / "embedding-models/intfloat__e5-small-v2")
    parser.add_argument("--ner-model", type=Path, default=DEFAULT_NER)
    parser.add_argument("--workers", type=pipeline.positive, default=3)
    parser.add_argument("--count", type=pipeline.positive)
    parser.add_argument("--smoke-documents", type=pipeline.smoke_size)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--confirm-free-tier", action="store_true")
    parser.add_argument("--free-providers", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--single-protocol", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    from filelock import Timeout

    os.environ["RAGAS_DO_NOT_TRACK"] = "true"
    args = parse_args(argv)
    try:
        config = pipeline.Config.model_validate(tomllib.loads(args.config.read_text(encoding="utf-8")))
        routing = RouterConfig.model_validate(tomllib.loads(args.router_config.read_text(encoding="utf-8")))
        batch = None
        if args.profile == "v3" or args.from_v2 or args.from_v3:
            batch = BatchSettings.model_validate(tomllib.loads(args.batch_config.read_text(encoding="utf-8"))
                                                 if args.batch_config else {})
        if not args.quota_scope.strip():
            raise ValueError("Нужен непустой --quota-scope")
        if args.stage in ("probe", "compare"):
            return diagnose(args, config, routing)
        if args.stage not in ("audit", "migrate") and args.output is None:
            raise ValueError("Укажите отдельный каталог --output")
        if args.output and args.quota_db.resolve().is_relative_to(args.output.resolve()):
            raise ValueError("Реестр квот должен быть вне каталога конкретного запуска")
        if args.stage == "migrate" and (args.corpus != "Corpus200" or
                                        sum(bool(value) for value in (args.from_v1, args.from_v2, args.from_v3)) != 1
                                        or not args.output or args.resume):
            raise ValueError("Для миграции Corpus200 укажите --from-v3, --from-v2 или --from-v1 и новый --output")
        if args.corpus != "Corpus200" or args.stage == "migrate":
            print("ВНИМАНИЕ: ПРОВЕРКА ЗАКРЕПЛЁННЫХ ВХОДОВ МОЖЕТ ЗАНЯТЬ ВРЕМЯ.", flush=True)
        docs, corpus_sha, manifest_sha = ragas_corpus.load(args)
        if args.stage == "audit":
            pipeline.verified_embedding(args.embedding_model, config)
            print(json_text(dict(dataset=args.corpus, documents=len(docs), corpus_sha256=corpus_sha,
                                 corpus_manifest_sha256=manifest_sha)))
            return 0
        if os.environ.get("PYTHONHASHSEED") != str(config.seed):
            raise ValueError(f"Перед запуском установите PYTHONHASHSEED={config.seed}")
        if args.stage == "migrate":
            return migrate(args, config, routing, docs, corpus_sha, manifest_sha,
                           batch if args.from_v2 or args.from_v3 else None)
        if args.stage in ("all", "graph", "originals", "paraphrases"):
            print("ВНИМАНИЕ: ЭТАП МОЖЕТ ЗАНЯТЬ ДЛИТЕЛЬНОЕ ВРЕМЯ И РАСХОДУЕТ КВОТУ GROQ.", flush=True)
        return pipeline.run(args, config, docs, corpus_sha, dataset=args.corpus,
                            corpus_manifest_sha=manifest_sha, routing=routing, batch=batch)
    except (OSError, ValueError, ProviderError, RunStopped, sqlite3.Error, Timeout, httpx.HTTPError, KeyError) as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
