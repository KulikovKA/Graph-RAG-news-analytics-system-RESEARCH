"""Локальный расширенный бенчмарк COMP-RET-003 для Corpus200 Hop Extension v1."""

import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from itertools import product
from pathlib import Path
import subprocess
import sys

import run_comp_ret_002 as base

PUBLISHED = "765c4d71c8933e4b21d4228b254fb2054b8e1d12"
PUBLISHED_DIR = "reports/retrieval/comp-ret-002-corpus200-hop-extension-v1"
EXPERIMENTS = tuple(f"EXP-{i:02}" for i in range(1, 7))


def parser():
    cli = base.parser()
    cli.description = __doc__
    cli.add_argument("--experiment", action="append", choices=("all", *EXPERIMENTS),
                     help="Повторяемый флаг, по умолчанию all")
    cli.add_argument("--source-run", type=Path, default=base.ROOT / "artifacts/comparison/COMP-RET-002")
    cli.add_argument("--top-k-sweep", action="store_true", help="Добавить живой Top-20/30/50 к EXP-01")
    return cli


class PublishedSource:
    def __init__(self, path, ids, baseline):
        from cgraph.comparison.storage import checked, digest, file_sha
        from comp_ret_003_trials import paired_cohorts

        def published(name):
            return json.loads(subprocess.check_output(
                ["git", "-C", str(base.ROOT), "show", f"{PUBLISHED}:{PUBLISHED_DIR}/{name}"]))

        self.marker = checked(path / "complete.json")
        previous = checked(path / "manifest.json")
        self.manifest_sha = digest(previous)
        if (self.marker != published("complete.json")["payload"] or
                self.marker != dict(rows=1500, external_network_attempts=0, manifest_sha256=self.manifest_sha)
                or previous != published("manifest.json")["payload"] or set(previous["questions"]) != set(ids)):
            raise ValueError("Нужен завершённый опубликованный прогон COMP-RET-002")
        for field in ("corpus_sha256", "questions_sha256", "index_sha256", "graph_sha256", "frozen_sha256",
                      "selected", "main", "gliner", "packages"):
            if previous[field] != baseline[field]:
                raise ValueError(f"Вход {field} отличается от COMP-RET-002")
        self.paths = {(method, key): path / "checkpoints" / (digest((method, key)) + ".json")
                      for method, key in product(base.METHODS, ids)}
        if set(self.paths.values()) != set((path / "checkpoints").glob("*.json")):
            raise ValueError("Нужны все 1500 checkpoint опубликованного прогона")
        self.identity = digest({p.name: file_sha(p) for p in self.paths.values()})
        raw = published("per_question.json")["quality"]
        self.cohorts = paired_cohorts(raw)
        if Counter(self.cohorts.values()) != {"loss": 27, "win": 32, "tie": 181, "single_hop": 60}:
            raise ValueError(f"Когорты COMP-RET-002 изменились: {Counter(self.cohorts.values())}")
        self.quality = {}
        meta = {"method", "question_id", "question_type", "view", "required_steps", "unavailable",
                "tokens", "packing_seconds"}
        for record in raw:
            key = (record["method"], record["question_id"], record["view"])
            if key in self.quality:
                raise ValueError("Повтор опубликованной метрики")
            self.quality[key] = (dict(metrics={k: v for k, v in record.items() if k not in meta},
                                      unavailable=json.loads(record["unavailable"])), record.get("tokens"))
        if len(self.quality) != 13500:
            raise ValueError("Неполная публикация COMP-RET-002")

    def question(self, qid):
        from cgraph.comparison.storage import checked

        output = {}
        for method in base.METHODS:
            row = checked(self.paths[method, qid])
            if ((row["method"], row["question_id"], row["manifest_sha256"]) != (method, qid, self.manifest_sha)
                    or len(row["views"]) != 9):
                raise ValueError("Checkpoint другого прогона")
            for view, scores in row["views"].items():
                tokens = row["contexts"].get(view.removeprefix("tokens"), {}).get("tokens")
                if (scores, tokens) != self.quality[method, qid, view]:
                    raise ValueError(f"{qid}/{method}/{view}: расхождение с опубликованными метриками")
            output[method] = row
        return output


def evaluate_question(query, gold, source, experiments, top_sweep, tokenizer, documents, make_live):
    from cgraph.comparison.storage import digest
    from comp_ret_003_trials import (BUDGETS, FULL_METHOD, PATH_BUDGETS, PATH_LIMITS, TOP_LIMITS,
                                     Evaluator, evaluate_stages, rank_documents)

    qid = gold["question_id"]
    prior = source.question(qid)
    evaluator = Evaluator(gold, tokenizer, documents)
    observations, diagnosis = [], []
    live = make_live(query) if experiments != ("EXP-01",) or top_sweep else None
    replay_timing = dict(measurement="checkpoint", retrieval_seconds=None, reranking_seconds=None,
                         nodes_read=None, edges_read=None, returned_paths=None, candidates_examined=None,
                         candidate_documents=None)

    def replay(experiment, method, budgets):
        observations.append(evaluator.observation(experiment, method, 5 if "graph" in method else None, 20,
                            budgets, prior[method]["ranking"], replay_timing, prior[method]))

    def search(experiment, method, budgets, limit=5, top=20, check=False):
        candidates, timing = live.run(method, limit)
        ranked = rank_documents(candidates, top)
        observations.append(evaluator.observation(experiment, method, limit if "graph" in method else None, top,
                            budgets, ranked, timing, prior[method] if check else None))
        return ranked

    for experiment in experiments:
        if experiment == "EXP-01":
            for method in base.METHODS:
                replay(experiment, method, BUDGETS)
                if top_sweep:
                    for top in TOP_LIMITS:
                        search(experiment, method, BUDGETS, top=top, check=top == 20)
        elif experiment == "EXP-02":
            for method in ("graph", "hybrid_graph"):
                ranked = search(experiment, method, (4096,), check=True)
                packed = evaluator.pack_cache[digest(ranked), 20, 4096][0]
                prepared = live.graph_input(method)
                fused_ids = ([row["document_id"] for row in live.run(method)[0]] if method == "hybrid_graph" else None)
                diagnosis.append(dict(method=method, cohort=source.cohorts[qid],
                                      stages=evaluate_stages(prepared.stages_for(5), gold,
                                                             [row["document_id"] for row in ranked],
                                                             packed["document_ids"], fused_ids),
                                      final_documents=len(ranked)))
        elif experiment in ("EXP-03", "EXP-04"):
            search(experiment, "hybrid", PATH_BUDGETS, check=True)
            method = "graph" if experiment == "EXP-03" else "hybrid_graph"
            for limit in PATH_LIMITS:
                search(experiment, method, PATH_BUDGETS, limit=limit, check=limit == 5)
        elif experiment == "EXP-05" or (experiment == "EXP-06" and "EXP-05" not in experiments):
            for method in base.METHODS:
                replay(experiment, method, BUDGETS)
            search(experiment, FULL_METHOD, BUDGETS)
    return dict(question_id=qid, question_type=gold["question_type"],
                required_steps=len(gold["evidence_provenance"]), observations=observations, diagnosis=diagnosis)


def run(args, blocked):
    import torch
    from transformers.utils.logging import disable_progress_bar
    from filelock import FileLock
    from tqdm import tqdm
    from cgraph.comparison.adapters import GraphReplay
    from cgraph.comparison.contracts import Query
    from cgraph.comparison.storage import checked, digest, file_sha, save
    from cgraph.query_analysis import E3Extractor, QueryAnalyzer
    from comp_ret_003_trials import (BUDGETS, FULL_WEIGHTS, PATH_BUDGETS, PATH_LIMITS, TOP_LIMITS, LiveRetrieval,
                                     PreviousEmbeddingCache)
    from comp_ret_003_report import export

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    disable_progress_bar()
    output = args.output
    manifest_path = output / "manifest.json"
    if args.resume and not manifest_path.is_file():
        raise ValueError("--resume требует существующий manifest.json")
    if not args.resume and output.exists() and any(p.name != ".lock" for p in output.iterdir()):
        raise ValueError("Используйте новый output или --resume")
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / ".lock"), timeout=0), ExitStack() as run_stack:
        completed_path = output / "complete.json"
        if args.resume and completed_path.exists():
            saved = checked(manifest_path)
            identity = digest(saved)
            if (saved["mode"] != ("smoke" if args.smoke else "evaluation")
                    or tuple(saved["experiments"]) != args.experiment or saved["top_sweep"] != args.top_k_sweep
                    or checked(completed_path) != dict(manifest_sha256=identity, questions=len(saved["questions"]),
                                                      external_network_attempts=0)
                    or any(not (output / name).is_file() for name in ("summary.json", "REPORT.md", "mlflow.json"))):
                raise ValueError("Маркер завершения не соответствует запрошенному прогону")
            for qid in saved["questions"]:
                row = checked(output / "checkpoints" / f"{digest(qid)}.json")
                if (row["question_id"], row["manifest_sha256"]) != (qid, identity):
                    raise ValueError("Несовместимый checkpoint завершённого прогона")
            tqdm.write(f"COMP-RET-003 уже завершён: {output}")
            return 0
        phase, check_memory, snapshot_memory = run_stack.enter_context(
            base.watch_memory(int(args.max_rss_gib * 1024**3), output))
        check_memory()
        # Исходный preflight повторно проверяет зафиксированные данные и модели.
        original_smoke, args.smoke = args.smoke, False
        frozen, dataset, documents, corpus, graph_seal, tokenizer, baseline, primitives, mlflow = base.preflight(args)
        args.smoke = original_smoke
        source = PublishedSource(args.source_run, [q["question_id"] for q in dataset], frozen)
        baseline.encoder.cache = PreviousEmbeddingCache(args.source_run / "cache", baseline.encoder)
        dataset = base.sample_questions(dataset, args.smoke)
        files = sorted((base.ROOT / "scripts").glob("comp_ret_003_*.py"))
        files.append(Path(__file__).resolve())
        manifest = dict(schema="comp-ret-003-v1", stage="COMP-RET-003", mode="smoke" if args.smoke else "evaluation",
                        experiments=args.experiment, questions=[q["question_id"] for q in dataset],
                        source_commit=PUBLISHED, source_manifest_sha256=source.manifest_sha,
                        source_checkpoints_sha256=source.identity, frozen=frozen, top_sweep=args.top_k_sweep,
                        budgets=BUDGETS, path_budgets=PATH_BUDGETS, path_limits=PATH_LIMITS, top_limits=TOP_LIMITS,
                        full_weights=FULL_WEIGHTS, statistic_samples=10000, seed=base.SEED,
                        code={p.name: file_sha(p) for p in files})
        identity = digest(manifest)
        if args.resume and digest(checked(manifest_path)) != identity:
            raise ValueError("Checkpoint относится к другим данным, настройкам или коду")
        if not args.resume:
            if manifest_path.exists():
                raise ValueError("Каталог уже занят другим запуском")
            save(manifest_path, manifest)
        completed, pending = {}, []
        finished_configs = Counter()
        for gold in dataset:
            qid = gold["question_id"]
            path = output / "checkpoints" / f"{digest(qid)}.json"
            if path.exists():
                row = checked(path)
                if (row["question_id"], row["manifest_sha256"]) != (qid, identity):
                    raise ValueError("Несовместимый checkpoint")
                completed[qid] = path
                finished_configs.update(obs["experiment"] for obs in row["observations"])
            else:
                pending.append((gold, path))
        if args.stop_after:
            pending = pending[:args.stop_after]
        graph, analyzer = None, None
        if pending and (args.experiment != ("EXP-01",) or args.top_k_sweep):
            phase[0] = "graph_setup"
            check_memory()
            graph = GraphReplay(graph_seal, corpus)
            check_memory()
            graph.configure_linker(baseline.encoder, tokenizer)
            analyzer = QueryAnalyzer(E3Extractor(args.gliner), threshold=frozen["gliner_threshold"])

        expanded = {method for exp, method in (("EXP-03", "graph"), ("EXP-04", "hybrid_graph"))
                    if exp in args.experiment}

        def work(gold):
            def make_live(query):
                return LiveRetrieval(baseline, primitives, graph, analyzer, frozen["selected"], query, expanded)

            return evaluate_question(Query(gold["question"]), gold, source, args.experiment, args.top_k_sweep,
                                     tokenizer, documents, make_live)

        phase[0] = "questions"
        count = 0
        sizes = {"EXP-01": 5 * (1 + len(TOP_LIMITS) * args.top_k_sweep), "EXP-02": 2,
                 "EXP-03": 1 + len(PATH_LIMITS), "EXP-04": 1 + len(PATH_LIMITS), "EXP-05": 6,
                 "EXP-06": 0 if "EXP-05" in args.experiment else 6}
        with ExitStack() as stack:
            bar = stack.enter_context(tqdm(total=len(dataset), initial=len(completed), desc="COMP-RET-003",
                                           unit="вопрос"))
            bars = {exp: stack.enter_context(tqdm(total=len(dataset) * sizes[exp], initial=finished_configs[exp],
                                                  desc=exp, unit="конфиг", leave=False))
                    for exp in args.experiment if sizes[exp]}
            pool = stack.enter_context(ThreadPoolExecutor(max_workers=args.workers))
            for offset in range(0, len(pending), args.workers):
                check_memory()
                batch = {pool.submit(work, gold): path for gold, path in pending[offset:offset + args.workers]}
                for future in as_completed(batch):
                    row = future.result()
                    if blocked:
                        raise RuntimeError(f"Заблокированы сетевые вызовы: {blocked}")
                    path = batch[future]
                    save(path, dict(row, manifest_sha256=identity, workers=args.workers))
                    completed[row["question_id"]] = path
                    count += 1
                    for experiment, units in Counter(o["experiment"] for o in row["observations"]).items():
                        bars[experiment].update(units)
                    bar.update()
                check_memory()
        if args.stop_after and count == args.stop_after:
            return 75
        if len(completed) != len(dataset):
            raise RuntimeError("Неполный прогон")
        phase[0] = "reporting"
        del graph, analyzer, baseline
        import gc
        gc.collect()
        export(output, manifest, completed, dataset, source.cohorts, mlflow, snapshot_memory, check_memory)
        if blocked:
            raise RuntimeError(f"Заблокированы сетевые вызовы: {blocked}")
        save(output / "complete.json", dict(manifest_sha256=identity, questions=len(dataset),
                                            external_network_attempts=len(blocked)))
    return 0


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    requested = args.experiment or ["all"]
    args.experiment = EXPERIMENTS if "all" in requested else tuple(e for e in EXPERIMENTS if e in requested)
    if args.top_k_sweep and "EXP-01" not in args.experiment:
        cli.error("--top-k-sweep требует EXP-01")
    if not 0 < args.max_rss_gib < float("inf") or (args.stop_after is not None and args.stop_after < 1):
        cli.error("--max-rss-gib и --stop-after должны быть положительными")
    default = "COMP-RET-003-smoke" if args.smoke else "COMP-RET-003"
    args.output = (args.output or base.ROOT / "artifacts/comparison" / default).resolve()
    origin = args.source_run.resolve()
    args.calibration_dir = (args.calibration_dir or args.comparison_root /
        "artifacts/comparison/COMP-RET-001-Corpus200-live-audit").resolve()
    protected = (origin, args.calibration_dir, base.ROOT / PUBLISHED_DIR)
    if any(args.output.is_relative_to(path) for path in protected):
        cli.error("Для COMP-RET-003 нужен отдельный output")
    comparison_src = args.comparison_root.resolve() / "src"
    if not (comparison_src / "cgraph/comparison/adapters.py").is_file():
        cli.error(f"Отсутствует локальная инфраструктура COMP-RET-001: {comparison_src}")
    sys.path.insert(0, str(comparison_src))
    sys.path.append(str(args.mlflow_deps.resolve()))
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", RAGAS_DO_NOT_TRACK="true",
                      HF_HUB_DISABLE_TELEMETRY="1", MLFLOW_DISABLE_TELEMETRY="true",
                      MLFLOW_ENABLE_SYSTEM_METRICS_LOGGING="false",
                      OMP_NUM_THREADS="4", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                      TOKENIZERS_PARALLELISM="false", MPLCONFIGDIR=str(args.output / "mpl"))
    blocked = base.block_external_network()
    print("ПРЕДУПРЕЖДЕНИЕ: ЛОКАЛЬНЫЙ ПРОГОН МОЖЕТ ЗАГРУЗИТЬ ГРАФ CORPUS200 И МОДЕЛИ В ПАМЯТЬ.",
          file=sys.stderr, flush=True)
    try:
        with base.quiet_empty_context_warning():
            return run(args, blocked)
    except KeyboardInterrupt:
        print("Прервано. Для продолжения укажите --resume с тем же --output и режимом.", file=sys.stderr)
        return 130
    except (OSError, ValueError, MemoryError, ImportError) as error:
        print(f"COMP-RET-003: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
