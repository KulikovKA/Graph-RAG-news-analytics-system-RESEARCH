# COMP-RET-010 · Translation Quality Finalization

Основной разрез — отложенные multi-hop вопросы. ALL_DESCRIPTIVE включает CALIBRATION.
E5 cosine сравнивает принятые английские переводы с EN Original. End-to-end latency — сумма стадий.
FRR и FAR используют независимую разметку. Пропуски означают отсутствие подходящих измерений.
Pareto учитывает два ARE, latency и peak RSS. Peak RSS включает консервативную атрибуцию пика сессии.

| Конфигурация | Mean ARE | Hybrid Graph ARE | PASS | Средняя latency, с | Peak RSS, GiB | Pareto |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| A0 | 68.68% | 79.12% | 92.31% | 2.260 | 4.457 | Да |
| A1 | 52.38% | 59.34% | 72.53% | 2.260 | 4.457 | Нет |
| A2 | 52.38% | 59.34% | 72.53% | 2.260 | 4.457 | Нет |
| A3 | 56.96% | 64.84% | 79.12% | 2.558 | 4.457 | Нет |
| A4 | 56.96% | 64.84% | 79.12% | 2.558 | 4.457 | Нет |
| B0 | 57.88% | 65.93% | 75.82% | 8.098 | 13.066 | Нет |
| EN_ORIGINAL | 80.95% | 87.91% | 100.00% | 0.000 | — | — |
| HY_MT3_7B_Q4_V1 | 72.89% | 82.42% | 94.51% | 8.098 | 13.066 | Да |
| MARIAN_BEAMS_2 | 66.30% | 75.82% | 94.51% | 1.259 | — | — |
| MARIAN_BEAMS_4 | 67.77% | 78.02% | 94.51% | 2.084 | — | — |

Парные эффекты и интервалы находятся в paired_statistics.csv. Отсутствие значимого различия не является критерием эквивалентности.

## Publication

Completed run on 300 questions, with 18,000 retrieval observations and 35 unique new generations. The primary cohort contains 91 multi-hop questions from the retrospective holdout. Independent translation labels were unavailable for this run.

A2 and A4 used terminology hints on seven questions, all outside the primary held-out multi-hop cohort. Their matching primary scores provide no estimate of the effect of active hints on that cohort.

The metric tables and paired statistics were recomputed from sealed checkpoints for publication. Candidate texts, reviewer packets, checkpoints, caches and server logs are kept in the local run. The checksums and run counts are in [publication.json](publication.json). See the [validator audit](../AUDIT.md) and [experiment protocol](../../../../docs/architecture/COMP_RET_010.md).
