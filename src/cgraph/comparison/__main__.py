"""PowerShell-friendly CLI; модели/API включаются только явными флагами."""

import argparse
from pathlib import Path
import sys

from tqdm import tqdm

from .adapters import Encoder, TextTokenizer, build_index, main_primitives, seal_graph
from .contracts import ROOT, audit_split, load_corpus, questions, seal_corpus, validate_documents
from .planning import plan, validate_config
from .storage import Cache, checked, digest, file_sha, read, save


def features(args):
    from cgraph.query_analysis import E3Extractor, QueryAnalyzer, E3_HASHES
    if not args.allow_local_models:
        raise ValueError("GLiNER требует --allow-local-models")
    if args.output.exists():
        raise ValueError("Нужен новый features output; per-query cache поддерживает resume")
    model = args.model_root.resolve()
    pins = {name: file_sha(model / name) for name in E3_HASHES}
    if pins != E3_HASHES:
        raise ValueError("GLiNER файлы отличаются от существующего E3 pin")
    recipe = dict(threshold=0.15, model=pins, implementation=file_sha(ROOT / "src/cgraph/query_analysis.py"))
    analyzer = QueryAnalyzer(E3Extractor(model), threshold=0.15)
    cache = Cache(args.cache, recipe)
    dataset = checked(args.plan)
    audit_split(dataset["questions"], dataset["split"])
    selected = [row for row in dataset["questions"]
                if dataset["split"]["assignments"][row["question_id"]] == args.phase]
    output = {}
    for row in tqdm(selected, desc=f"Query-only analysis ({args.phase})", unit="query"):
        text = row["question"]
        output[digest(text)] = cache.get("query_analysis", text, lambda: analyzer.analyze(text))[0]
    save(args.output, dict(recipe=recipe, queries=output, phase=args.phase, plan_sha256=digest(dataset)))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    def command(name, *fields):
        cmd = sub.add_parser(name)
        for field in fields:
            cmd.add_argument("--" + field.replace("_", "-"), type=Path, required=True)
        return cmd
    cmd = command("seal-corpus", "input_root", "output")
    cmd.add_argument("--corpus", required=True)
    cmd.add_argument("--input-sha256")
    command("pin-model", "model_root", "output")
    command("seal-graph", "corpus_seal", "graph_root", "output")
    command("plan", "corpus_seal", "questions", "config", "output")
    cmd = command("features", "plan", "model_root", "cache", "output")
    cmd.add_argument("--phase", choices=("calibration", "test"), default="calibration")
    cmd.add_argument("--allow-local-models", action="store_true")
    cmd = command("index", "corpus_seal", "recipe", "cache", "config", "output")
    cmd.add_argument("--allow-local-models", action="store_true")
    cmd = command("run", "corpus_seal", "plan", "index", "main_root", "recipe", "cache", "config", "output")
    cmd.add_argument("--phase", required=True, choices=("calibration", "test", "ablation"))
    cmd.add_argument("--smoke", action="store_true", help="Только контрольный профиль и до трёх calibration-вопросов")
    cmd.add_argument("--stop-after", type=int, help="Приостановить после N новых checkpoint")
    cmd.add_argument("--workers", type=int, choices=(1, 4), default=1)
    cmd.add_argument("--reuse-sequential", type=Path, help="Каталог остановленного последовательного calibration")
    for field in ("graph_seal", "features", "frozen"):
        cmd.add_argument("--" + field.replace("_", "-"), type=Path)
    cmd.add_argument("--allow-local-models", action="store_true")
    command("freeze", "calibration", "output")
    command("report", "run")
    cmd = command("mlflow", "run")
    cmd.add_argument("--uri", required=True)
    cmd = command("paired", "left", "right", "output")
    cmd.add_argument("--paired-views", action="store_true")
    cmd = command("e2e", "retrieval_run", "config", "output")
    cmd.add_argument("--allow-api", action="store_true")
    command("e2e-report", "run")
    cmd = command("e2e-mlflow", "run")
    cmd.add_argument("--uri", required=True)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command in ("index", "features", "run", "e2e", "seal-graph"):
        print("ПРЕДУПРЕЖДЕНИЕ: ОПЕРАЦИЯ МОЖЕТ БЫТЬ ДЛИТЕЛЬНОЙ; МОДЕЛИ И API ТРЕБУЮТ ЯВНЫХ ФЛАГОВ.",
              file=sys.stderr, flush=True)
    if args.command == "seal-corpus":
        seal_corpus(args.corpus, args.input_root, args.input_sha256, args.output)
    elif args.command == "pin-model":
        import tomllib
        source = tomllib.loads((ROOT / "config/corpus200_ragas.toml").read_text(encoding="utf-8"))
        folder = args.model_root.resolve()
        pins = source["embedding_files"]
        if any(file_sha(folder / name) != pin for name, pin in pins.items()):
            raise ValueError("E5 отличается от закреплённой версии")
        model = dict(root=str(folder), tokenizer=str(folder / "tokenizer.json"),
                     files=[dict(path=str(folder / name), sha256=pin) for name, pin in pins.items()])
        if args.output.exists():
            raise ValueError("Recipe уже закреплён")
        from .storage import atomic
        atomic(args.output, dict(model=model, revision=source["embedding_revision"],
            tokenizer=str(folder / "tokenizer.json"), tokenizer_sha256=pins["tokenizer.json"]))
    elif args.command == "seal-graph":
        seal_graph(args.graph_root, load_corpus(args.corpus_seal), args.output)
    elif args.command == "plan":
        corpus = load_corpus(args.corpus_seal)
        config = validate_config(read(args.config))
        dataset = questions(args.questions, validate_documents(corpus["documents"]))
        result = plan(dataset, corpus["corpus"], config)
        result["question_source_corpus_sha256"] = digest(corpus)
        result["question_source_corpus"] = corpus["corpus"]
        result["question_source_manifest_sha256"] = corpus["source_manifest_sha256"]
        result["question_source_documents"] = {d["document_id"]: d["text_sha256"] for d in corpus["documents"]}
        if args.output.exists():
            raise ValueError("Plan неизменен: укажите новый output")
        save(args.output, result)
    elif args.command == "features":
        features(args)
    elif args.command in ("index", "run"):
        corpus = load_corpus(args.corpus_seal)
        config = validate_config(read(args.config))
        recipe = read(args.recipe)
        tokenizer = TextTokenizer(recipe.get("tokenizer"), recipe.get("tokenizer_sha256"),
                                  fixture=bool(recipe.get("fixture") and corpus.get("fixture")))
        cache = Cache(args.cache, {"embedding_recipe": recipe})
        encoder = Encoder(recipe, cache, allow_models=args.allow_local_models)
        if args.command == "index":
            build_index(corpus, tokenizer, encoder, config["chunk_tokens"], args.output)
        else:
            from .runner import evaluate
            primitive, main_id = main_primitives(args.main_root)
            feature_data = checked(args.features) if args.features else None
            try:
                evaluate(config, corpus, checked(args.plan), checked(args.index), primitive, main_id,
                         tokenizer, encoder, args.output, phase=args.phase, smoke=args.smoke,
                         stop_after=args.stop_after, workers=args.workers, reuse_sequential=args.reuse_sequential,
                         graph_seal=checked(args.graph_seal) if args.graph_seal else None,
                         features=feature_data, frozen=checked(args.frozen) if args.frozen else None)
            except InterruptedError as exc:
                print(exc, file=sys.stderr)
                return 75
    elif args.command == "freeze":
        from .runner import freeze
        freeze(args.calibration, args.output)
    elif args.command == "report":
        from .reporting import export
        export(args.run)
    elif args.command == "mlflow":
        from .reporting import log_mlflow
        print(log_mlflow(args.run, args.uri))
    elif args.command == "paired":
        from .runner import load_run
        from .metrics import paired
        a, left = load_run(args.left)
        b, right = load_run(args.right)
        if a["phase"] != "test" or b["phase"] != "test":
            raise ValueError("Парное сравнение требует test")
        if args.paired_views:
            names = {r["corpus"] for r in left + right}
            if names != {"Corpus500-Abstract-Paired", "Corpus500-FullText-Paired"}:
                raise ValueError("--paired-views допускает только Abstract/Fulltext")
        result = {}
        for method in a["selected"]:
            for scope in ("shared", "fulltext_only"):
                aa = [r for r in left if r["method"] == method and r["answer_scope"] == scope]
                bb = [r for r in right if r["method"] == method and r["answer_scope"] == scope]
                if aa or bb:
                    result[method + "/" + scope] = {m: paired(aa, bb, m, cross_corpus=args.paired_views)
                        for m in ("recall@20", "ndcg@10", "all_required@20")}
        save(args.output, result)
    elif args.command == "e2e":
        from .generation import run_e2e
        run_e2e(args.retrieval_run, args.output, read(args.config), allow_api=args.allow_api)
    elif args.command == "e2e-report":
        from .generation import export_e2e
        export_e2e(args.run)
    elif args.command == "e2e-mlflow":
        from .generation import log_e2e
        print(log_e2e(args.run, args.uri))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
