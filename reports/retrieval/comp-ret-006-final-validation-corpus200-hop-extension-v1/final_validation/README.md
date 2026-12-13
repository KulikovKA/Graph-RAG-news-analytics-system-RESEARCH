# COMP-RET-006 · Совместная проверка на калибровочном наборе

Исследовательская оценка на вопросах калибровки.
Все 300 вопросов использованы в предыдущих экспериментах.
Интервалы — 95% парный bootstrap по компонентам общих источников, 2000 повторов.
Задержка поиска — сумма отнесённых фаз, включая сохранённые измерения общих вычислений.
Наблюдения без попаданий в кеш, с переиспользованными этапами и чтением кеша помечены в per-question CSV.
Совместные профили оцениваются отдельно по выбранным пользователем значениям.

## Наблюдаемые максимумы AllRequiredEvidence на multi-hop

- bm25 — 0.754167, профили: bm25
- dense — 0.741667, профили: dense
- full_hybrid_graph — 0.766667, профили: full_hybrid_graph
- graph — 0.545833, профили: graph
- hybrid — 0.775000, профили: hybrid
- hybrid_graph — 0.800000, профили: hybrid_graph

## Файлы

- [Агрегаты](summary.csv)
- [Метрики по вопросам](per_question_metrics.csv)
- [Диагностика](diagnostics.csv)
- [Полная сводка и парные сравнения](summary.json)
- [Времена](timings.json)
- [Pareto](pareto.csv)
- [Limit frequencies](limit_frequencies.csv)
- [Сравнение на multi-hop](comparison_multi_hop.csv)
- [Парные статистические тесты](paired_statistics.csv)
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

## Сравнение выбранных конфигураций

- [Парные сравнения шести архитектур и интервалы](pairwise_architectures.csv)
- [pareto_latency_seconds.csv](pareto_latency_seconds.csv)
- [plots/pareto_latency_seconds.png](plots/pareto_latency_seconds.png)
- [pareto_tokens.csv](pareto_tokens.csv)
- [plots/pareto_tokens.png](plots/pareto_tokens.png)
