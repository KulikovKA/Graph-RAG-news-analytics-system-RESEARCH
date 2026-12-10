"""Кеширование и оценка одного вопроса на независимых профилях."""

from time import perf_counter

from comp_ret_004_grid import profile_graph, profile_ranking
from comp_ret_004_evaluation import QuestionEvaluator, graph_input, window_references
from .ofat_plan import digest


STAGE_NAMES = ("entity_linking", "seeds", "bfs", "evidence", "path_rerank", "windows", "ranking", "top_k", "context_packing")
RETRIEVAL_TIMES = ("retrieval_seconds", "reranking_seconds", "rrf_seconds")


def cached(cache, kind, key, compute):
    """Возвращает длительность чтения отдельно от исходного измерения."""
    start = perf_counter()
    value = cache.get(kind, key)
    if value is not None:
        return value, True, perf_counter() - start
    value = compute()
    cache.put(kind, key, value)
    return value, False, None


def resolve_windows(documents, references):
    windows = []
    for ref in references:
        document = documents.get(ref["document_id"])
        start, end = ref["start"], ref["end"]
        if (document is None or ref["text_sha256"] != document["text_sha256"]
                or not 0 <= start < end <= len(document["text"])):
            raise ValueError("Невалидная ссылка на окно Corpus200")
        windows.append(dict(ref, text=document["text"][start:end]))
    return windows


def stage_quality(stages, required):
    previous, output = None, []
    required = set(required)
    for stage in STAGE_NAMES:
        if stage not in stages:
            continue
        present = required.intersection(stages[stage])
        output.append(dict(stage=stage, recall=len(present) / len(required),
                           lost=None if previous is None else len(previous - present),
                           gained=None if previous is None else len(present - previous)))
        previous = present
    return output


def check_control(published, ranked, context, scores=None, ranking_hash=None):
    old = published["views"]["tokens4096"]
    ranking = published.get("ranking")
    packed = published.get("contexts", {}).get("4096", {})
    if ranking is not None and (window_references(ranking) != ranked[:20]
                                or window_references(packed["windows"]) != context["windows"]
                                or packed["tokens"] != context["tokens"]):
        raise ValueError("Окна контрольного профиля отличаются от COMP-RET-002")
    if "tokens" in old and old["tokens"] != context["tokens"]:
        raise ValueError("Количество токенов контроля отличается от COMP-RET-003")
    if "ranking_sha256" in published and published["ranking_sha256"] != ranking_hash:
        raise ValueError("Хеш ранжирования контроля отличается от COMP-RET-003")
    if scores is not None and any(scores.get(key) != value for key, value in old["metrics"].items()):
        raise ValueError("Метрики контрольного профиля отличаются от опубликованных")
    return old


class QuestionRun:
    def __init__(self, runtime, gold, version):
        self.runtime, self.gold = runtime, gold
        question_id = gold["question_id"]
        self.query_key = digest([runtime.cache_identity, version, question_id, gold["question"]])
        self.label_key = digest([gold["qrels"], gold["document_ids"], gold["evidence_provenance"]])
        self.state = None
        self.evaluator = None

    def get_evaluator(self):
        if self.evaluator is None:
            self.evaluator = QuestionEvaluator(self.runtime, self.gold)
        return self.evaluator

    def get_ranking(self, parameters):
        rank = profile_ranking(parameters)
        traversal = profile_graph(parameters)
        key = digest([self.query_key, traversal, rank.method, rank.paths, rank.fusion, len(self.runtime.documents)])

        def compute():
            if self.state is None:
                self.state = self.runtime.prepare(self.gold["question"], self.gold["question_id"])
            start = perf_counter()
            graph = graph_input(self.state, traversal)
            [(rows, telemetry)] = self.state.rankings(rank.method, graph, rank.paths, (rank.fusion,),
                                                      top_limit=len(self.runtime.documents))
            wall = perf_counter() - start
            self.get_evaluator().rank_keys(rows)
            stages = telemetry.get("stages", {})
            stages = {name: docs for name, docs in stages.items() if name != "ner"}
            stages["ranking"] = [row["document_id"] for row in rows]
            timing = {field: telemetry[field] for field in RETRIEVAL_TIMES}
            diagnostics = {field: telemetry.get(field) for field in (
                "mentions", "linked_entities", "seeds", "returned_paths", "selected_vertices", "selected_edges",
                "candidates_examined", "nodes_read", "edges_read", "candidate_documents", "limits_hit",
                "budgets_reached", "evidence_cache_hits", "evidence_cache_misses",
            )}
            for name in ("linking_candidates", "merged_seeds", "applied_seeds"):
                if name in telemetry:
                    diagnostics[name] = len(telemetry[name])
            return dict(ranking=window_references(rows), stages=stages, diagnostics=diagnostics, timing=timing,
                        retrieval_wall_seconds=wall, graph_cache_hit=telemetry.get("graph_cache_hit"),
                        stage_cache_hits=telemetry.get("stage_cache_hits", ()), top20_sha256=digest(rows[:20]))

        return cached(self.runtime.cache, "ofat_rank", key, compute)

    async def evaluate(self, trial, published=None):
        profile = trial.profile
        key = digest([self.query_key, self.label_key, trial.key])
        start = perf_counter()
        stored = self.runtime.cache.get("ofat_profile", key)
        if stored is not None:
            return dict(stored, measurement=dict(stored["measurement"], profile_cache_hit=True,
                                                 retrieval_observation="profile_cache"),
                        timing=dict(stored["timing"], first_retrieval_wall_seconds=stored["timing"]["retrieval_wall_seconds"],
                                    retrieval_wall_seconds=None, profile_cache_read_seconds=perf_counter() - start))

        ranking, ranking_hit, ranking_read = self.get_ranking(profile)
        top, budget = profile["top_k"], profile["budget"]
        prefix = ranking["ranking"][:top]
        # Ранжирование уже отсечено до Top-K, повторный предел в упаковке избыточен.
        pack_key = digest([self.query_key, prefix, budget])

        def pack():
            evaluator = self.get_evaluator()
            windows = resolve_windows(self.runtime.documents, prefix)
            context, seconds = evaluator.packing(windows, evaluator.rank_keys(windows), top, budget)
            return dict(windows=window_references(context["windows"]), tokens=context["tokens"], seconds=seconds)

        context, pack_hit, pack_read = cached(self.runtime.cache, "ofat_pack", pack_key, pack)
        old = (check_control(published, ranking["ranking"], context, ranking_hash=ranking["top20_sha256"])
               if published else None)
        metric_key = digest([self.query_key, self.label_key, context["windows"], top])
        start = perf_counter()
        metric = self.runtime.cache.get("ofat_scores", metric_key)
        metric_hit = metric is not None
        metric_read = perf_counter() - start if metric_hit else None
        if not metric_hit:
            if published and published.get("ranking") is not None:
                metric = dict(scores=old["metrics"], unavailable=old["unavailable"], seconds=None,
                              published=True)
            else:
                evaluator = self.get_evaluator()
                windows = resolve_windows(self.runtime.documents, context["windows"])
                start = perf_counter()
                scores, unavailable = await evaluator.score(windows, evaluator.rank_keys(windows), top)
                metric = dict(scores=scores, unavailable=unavailable, seconds=perf_counter() - start,
                              published=False)
            self.runtime.cache.put("ofat_scores", metric_key, metric)
        if published:
            check_control(published, ranking["ranking"], context, metric["scores"], ranking["top20_sha256"])
        stage_docs = dict(ranking["stages"], top_k=[row["document_id"] for row in prefix],
                          context_packing=[row["document_id"] for row in context["windows"]])
        required = set(self.gold["document_ids"])
        candidates = stage_docs.get("windows", stage_docs["ranking"])
        timing = dict(ranking["timing"], retrieval_wall_seconds=None if ranking_hit else ranking["retrieval_wall_seconds"],
                      ranking_cache_read_seconds=ranking_read, packing_seconds=context["seconds"],
                      packing_cache_read_seconds=pack_read, metrics_seconds=metric["seconds"],
                      metrics_cache_read_seconds=metric_read)
        latency = sum(ranking["timing"].values())
        scores = metric["scores"]
        metrics = dict(scores, tokens=context["tokens"], documents=len(context["windows"]),
                       document_recall=scores["recall"], all_required_documents=scores["all_required"],
                       candidate_recall=len(required.intersection(candidates)) / len(required),
                       latency_seconds=latency, retrieval_with_packing_seconds=latency + context["seconds"])
        diagnostics = dict(ranking["diagnostics"], top_k_reached=len(prefix) == top,
                           context_budget_reached=context["tokens"] >= budget)
        observation = "uncached_stages"
        if ranking_hit:
            observation = "ranking_cache"
        elif ranking["graph_cache_hit"] or ranking["stage_cache_hits"] or diagnostics["evidence_cache_hits"]:
            observation = "mixed_stages"
        row = dict(key=trial.key, question_id=self.gold["question_id"], metrics=metrics, timing=timing,
                   diagnostics=diagnostics, stages=stage_quality(stage_docs, required),
                   measurement=dict(ranking_cache_hit=ranking_hit, packing_cache_hit=pack_hit,
                                    metrics_cache_hit=metric_hit, graph_cache_hit=ranking["graph_cache_hit"],
                                    stage_cache_hits=ranking["stage_cache_hits"], retrieval_observation=observation,
                                    profile_cache_hit=False, published_metrics=metric["published"]),
                   unavailable=metric["unavailable"], context_key=pack_key)
        self.runtime.cache.put("ofat_profile", key, row)
        return row
