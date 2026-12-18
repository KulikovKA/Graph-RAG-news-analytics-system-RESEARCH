# COMP-RET-011 · Аппаратное ускорение

## Исполнение

- EXP-21A · COMPLETE
- EXP-21B · COMPLETE
- EXP-21C · COMPLETE
- EXP-21D · COMPLETE

- A/A0 · COMPLETE · измерено
- A/A1 · COMPLETE · измерено
- A/A2 · COMPLETE · измерено

- B/B0 · COMPLETE · измерено
- B/B1 · COMPLETE · измерено
- B/B2 · COMPLETE · измерено
- B/B3 · UNSUPPORTED · VitisAIExecutionProvider отсутствует в $RESEARCH\artifacts\.venv-comp-ret-011-npu\Scripts\python.exe: [WinError 2] Не удается найти указанный файл

- C/C0 · COMPLETE · измерено
- C/C1 · COMPLETE · измерено
- C/C2 · UNSUPPORTED · VitisAIExecutionProvider отсутствует в $RESEARCH\artifacts\.venv-comp-ret-011-npu\Scripts\python.exe: [WinError 2] Не удается найти указанный файл

- D/H0 · COMPLETE · измерено
- D/H1 · COMPLETE · измерено
- D/H2 · COMPLETE · измерено
- D/H3 · UNSUPPORTED · VitisAIExecutionProvider отсутствует в $RESEARCH\artifacts\.venv-comp-ret-011-npu\Scripts\python.exe: [WinError 2] Не удается найти указанный файл
- D/H4 · COMPLETE · измерено

Итоговый профиль · `H4`

## Warm latency

| Этап | Режим | Набор | n | Mean, с | p50, с | p95, с | Парный speedup |
|---|---|---|---:|---:|---:|---:|---:|
| EXP-21A | A0 | full | 300 | 2.2167 | 2.2588 | 2.8880 | 1.0000 |
| EXP-21A | A2 | full | 300 | 1.3052 | 1.3299 | 1.6753 | 1.6985 |
| EXP-21A | A0 | pilot | 30 | 2.2192 | 2.3109 | 2.7498 | 1.0000 |
| EXP-21A | A1 | pilot | 30 | 1.9591 | 1.9491 | 2.4362 | 1.1856 |
| EXP-21A | A2 | pilot | 30 | 1.2597 | 1.3169 | 1.5832 | 1.7548 |
| EXP-21B | B0 | batch1 | 30 | 0.0270 | 0.0247 | 0.0408 | 1.0000 |
| EXP-21B | B1 | batch1 | 30 | 0.0155 | 0.0153 | 0.0203 | 1.6149 |
| EXP-21B | B2 | batch1 | 30 | 0.1297 | 0.1257 | 0.2224 | 0.1964 |
| EXP-21B | B0 | batch16 | 30 | 1.6878 | 1.6830 | 1.7570 | 1.0000 |
| EXP-21B | B1 | batch16 | 30 | 2.7708 | 2.7659 | 2.9138 | 0.6085 |
| EXP-21B | B2 | batch16 | 30 | 1.4043 | 1.4008 | 1.4400 | 1.2015 |
| EXP-21C | C0 | dense | 30 | 0.0005 | 0.0004 | 0.0007 | 1.0000 |
| EXP-21C | C1 | dense | 30 | 0.0024 | 0.0018 | 0.0026 | 0.2538 |
| EXP-21D | H0 | pilot | 30 | 4.9722 | 5.0229 | 6.5266 | 1.0000 |
| EXP-21D | H1 | pilot | 30 | 4.2960 | 4.4383 | 5.9434 | 1.1317 |
| EXP-21D | H2 | pilot | 30 | 5.6161 | 5.4470 | 7.8812 | 0.9222 |
| EXP-21D | H4 | pilot | 30 | 3.9753 | 4.0168 | 5.5094 | 1.2505 |

## HOLDOUT multi-hop

| Сравнение | Архитектура | Метрика | CPU | Кандидат | Δ, п.п. | 95% CI, п.п. |
|---|---|---|---:|---:|---:|---:|
| A/A2 | hybrid_graph | all_required_evidence | 0.8462 | 0.8462 | 0.0000 | [0.0000, 0.0000] |
| A/A2 | mean_six | all_required_evidence | 0.7289 | 0.7381 | 0.9158 | [-1.2121, 4.0230] |
| A/A2 | mean_six | evidence_recall | 0.8489 | 0.8562 | 0.7326 | [-0.8865, 2.0115] |
| D/full/H4 | hybrid_graph | all_required_evidence | 0.8462 | 0.8462 | 0.0000 | [0.0000, 0.0000] |
| D/full/H4 | mean_six | all_required_evidence | 0.7289 | 0.7381 | 0.9158 | [-1.2121, 4.0230] |
| D/full/H4 | mean_six | evidence_recall | 0.8489 | 0.8562 | 0.7326 | [-0.8865, 2.0115] |

## Наблюдения

Латентность измерена по запросам после прогрева. Сводка и парные оценки доступны в CSV.
Windows GPU Performance Counters дают выборочные значения GPU памяти и загрузки процессов.
Пропуски счётчиков, NPU telemetry и отдельное время DMA обозначены как NOT AVAILABLE.
Память iGPU и NPU использует общую RAM. RSS и ёмкости устройства указываются отдельно.
Отдельные значения профилирования подтверждают выполнение, а парные CI оценивают качество.
Отсутствие значимого различия не устанавливает эквивалентность.

- [are_evidence_recall](plots/are_evidence_recall.png)
- [breakdown](plots/breakdown.png)
- [embedding_latency](plots/embedding_latency.png)
- [embedding_similarity](plots/embedding_similarity.png)
- [embedding_throughput](plots/embedding_throughput.png)
- [end_to_end_latency](plots/end_to_end_latency.png)
- [memory](plots/memory.png)
- [speedup](plots/speedup.png)
- [top_k_overlap](plots/top_k_overlap.png)
- [translation_latency](plots/translation_latency.png)
- [translation_tokens](plots/translation_tokens.png)
- [vector_search_latency](plots/vector_search_latency.png)

## ?????????? ? ????????

????????? ????????? ???? ??????? ?????? ???????????? ??????? recovery-v2. CPU A0 ???????????? ?? ??????????? ??????????? ?????? ????????? ???????. ????????? ???? ??????? ???????, ???, ??????? ?????? ?????? ? ????????????????? ??????? ??????. ????????????? ???????? GPU ? ?????????? ONNX ????????? ? [device_evidence.json](device_evidence.json). ?????? ????????? ???????? ? ????????? ??????????, ?????????? ???? ???????? ???????????. HOLDOUT ???????????????, ????????? ????????? ??????????????? ??????? ?????? MVP.
