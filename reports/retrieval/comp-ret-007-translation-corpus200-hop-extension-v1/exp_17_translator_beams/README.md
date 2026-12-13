# COMP-RET-007 · EXP-17

Оценка на калибровочных вопросах Corpus200. Ошибки обработки остаются в знаменателе ARE.
Bootstrap по компонентам источников, 2000 повторов, seed 20261203. Интервалы exploratory.
В повторах из кеша замеры этапов сохраняются. Поле attributed — сумма этапов, fresh_stage_sum использует замеры с прогретыми моделями и без кеша запросов.
Формальные метрики и косинус E5 — диагностические признаки, смысловые ошибки оцениваются по разметке.
Профиль переводчика выбирает пользователь. ARE и две задержки представлены на Pareto совместно по архитектурам.

- [Итоги](summary.csv)
- [Парные сравнения](pairwise_statistics.csv)
- [Переводы](translations.jsonl)
- [Метрики перевода](translation_metrics.csv)
- [Агрегаты переводчика](translation_aggregate.csv)
- [Лимиты retrieval](limit_frequencies.csv)
- [Ошибки](translation_errors.csv)
- [Pareto](pareto.csv)

- [plots/all_required_evidence_multi_hop.png](plots/all_required_evidence_multi_hop.png)
- [plots/evidence_recall_multi_hop.png](plots/evidence_recall_multi_hop.png)
- [plots/ndcg_multi_hop.png](plots/ndcg_multi_hop.png)
- [plots/mrr_multi_hop.png](plots/mrr_multi_hop.png)
- [plots/map_multi_hop.png](plots/map_multi_hop.png)
- [plots/f1_multi_hop.png](plots/f1_multi_hop.png)
- [plots/retention_multi_hop.png](plots/retention_multi_hop.png)
- [plots/delta_are_multi_hop.png](plots/delta_are_multi_hop.png)
- [plots/linked_entities_multi_hop.png](plots/linked_entities_multi_hop.png)
- [plots/seeds_multi_hop.png](plots/seeds_multi_hop.png)
- [plots/stage_loss_multi_hop.png](plots/stage_loss_multi_hop.png)
- [plots/latency_seconds_multi_hop.png](plots/latency_seconds_multi_hop.png)
- [plots/end_to_end_attributed_stage_sum_seconds_multi_hop.png](plots/end_to_end_attributed_stage_sum_seconds_multi_hop.png)
- [plots/all_required_evidence_all.png](plots/all_required_evidence_all.png)
- [plots/all_required_evidence_single_hop_specific.png](plots/all_required_evidence_single_hop_specific.png)
- [plots/all_required_evidence_multi_hop_specific.png](plots/all_required_evidence_multi_hop_specific.png)
- [plots/all_required_evidence_multi_hop_abstract.png](plots/all_required_evidence_multi_hop_abstract.png)
- [plots/chrf_beams.png](plots/chrf_beams.png)
- [plots/bleu_beams.png](plots/bleu_beams.png)
- [plots/semantic_similarity_beams.png](plots/semantic_similarity_beams.png)
- [plots/translation_latency_beams.png](plots/translation_latency_beams.png)
- [plots/translation_success_beams.png](plots/translation_success_beams.png)
- [plots/error_rate_beams.png](plots/error_rate_beams.png)
- [plots/validation_failure_beams.png](plots/validation_failure_beams.png)
- [plots/protected_retry_beams.png](plots/protected_retry_beams.png)
- [plots/pareto_are_end_to_end_attributed_stage_sum_seconds.png](plots/pareto_are_end_to_end_attributed_stage_sum_seconds.png)
- [plots/pareto_are_translation_latency.png](plots/pareto_are_translation_latency.png)
- [plots/pareto_semantic_similarity_translation_latency.png](plots/pareto_semantic_similarity_translation_latency.png)
