# EXP-08

Исследовательская оценка на вопросах калибровки.
Все 300 вопросов использованы в предыдущих экспериментах.
Интервалы — 95% парный bootstrap по компонентам общих источников, 2000 повторов.
Задержка поиска — сумма отнесённых фаз, включая сохранённые измерения общих вычислений.
Наблюдения без попаданий в кеш, с переиспользованными этапами и чтением кеша помечены в per-question CSV.
Совместные профили оцениваются отдельно по выбранным пользователем значениям.

## Наблюдаемые максимумы AllRequiredEvidence на multi-hop

- bm25 — 0.704167, профили: bm25-20, bm25-50, bm25-100
- dense — 0.708333, профили: dense-20, dense-50, dense-100
- full_hybrid_graph — 0.725000, профили: full_hybrid_graph-20, full_hybrid_graph-50, full_hybrid_graph-100
- graph — 0.379167, профили: graph-20, graph-50, graph-100
- hybrid — 0.729167, профили: hybrid-20, hybrid-50, hybrid-100
- hybrid_graph — 0.750000, профили: hybrid_graph-20, hybrid_graph-50, hybrid_graph-100

## Файлы

- [Агрегаты](summary.csv)
- [Метрики по вопросам](per_question_metrics.csv)
- [Диагностика](diagnostics.csv)
- [Полная сводка и парные сравнения](summary.json)
- [Времена](timings.json)
- [Pareto](pareto.csv)
- [Limit frequencies](limit_frequencies.csv)
- [plots/all_required_evidence.png](plots/all_required_evidence.png)
- [plots/evidence_recall.png](plots/evidence_recall.png)
- [plots/precision.png](plots/precision.png)
- [plots/recall.png](plots/recall.png)
- [plots/f1.png](plots/f1.png)
- [plots/mrr.png](plots/mrr.png)
- [plots/map.png](plots/map.png)
- [plots/ndcg.png](plots/ndcg.png)
- [plots/hit_rate.png](plots/hit_rate.png)
- [plots/tokens.png](plots/tokens.png)
- [plots/latency_seconds.png](plots/latency_seconds.png)
- [plots/candidate_recall.png](plots/candidate_recall.png)
- [plots/seeds.png](plots/seeds.png)
- [plots/returned_paths.png](plots/returned_paths.png)
- [plots/nodes_read.png](plots/nodes_read.png)
- [plots/edges_read.png](plots/edges_read.png)
- [plots/stage_loss.png](plots/stage_loss.png)
- [plots/all_required_evidence_delta.png](plots/all_required_evidence_delta.png)
- [plots/evidence_recall_delta.png](plots/evidence_recall_delta.png)
- [plots/recall_delta.png](plots/recall_delta.png)
- [plots/quality_categories.png](plots/quality_categories.png)
- [plots/stage_losses.png](plots/stage_losses.png)
- [plots/quality_latency_pareto.png](plots/quality_latency_pareto.png)
