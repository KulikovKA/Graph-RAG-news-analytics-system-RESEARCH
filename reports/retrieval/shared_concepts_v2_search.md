# Поиск по Corpus130 и Shared Concepts V2

Скрипт принимает один англоязычный вопрос и переиспользует Query Analysis с GLiNER `0.15`, Entity Linking V2 с E5-small-v2, FIFO BFS, Evidence Extraction и реранкер C с отбором до пяти путей. Параметры BFS профиля C составляют 5 физических переходов, 50 соседей, 200 кандидатов, 1 000 прочитанных строк смежности, 32 seeds и 10 секунд на транзакцию обхода. [`search_shared_concepts_v2.py`](../../scripts/search_shared_concepts_v2.py)

Entity Linking использует готовые Name и Context S1 векторы, обязательный порог Name и формулу `alpha * s_name + (1 - alpha) * s_context`. Скрипт выбирает Top-K для каждого упоминания, оставляет один seed на сущность с максимальным score и передаёт до 32 seeds в BFS. Без `--threshold-score` действует C1, с порогом действует C2.

Скрипт читает `artifacts/relex_corpus100_shared_concepts_v2_no_similar_to/CURRENT.json` и использует URI и базу из этого указателя. ID поколения и SHA-256 файлового каталога сверяются с документом-якорем Neo4j до и после обхода. До двух рёбер `HAS_SHARED_CONCEPT` образуют один переход Entity → Concept → Entity. Факты `RELEX_REL` сохраняют исходную тройку, документ и направление. `RELEX_MENTIONS` остаётся provenance. Цитаты проходят существующую проверку источника, ревизии, хеша текста и Unicode offsets. В JSON выводятся кандидаты BFS, решения реранкера, Top-5 с цитатами и время каждого этапа.

## Запуск

Из корня RESEARCH, с установленными локальными моделями и доступом к читаемой базе Neo4j. Значения Entity Linking в примере использовались для smoke-проверки.

```powershell
$env:PYTHONUTF8 = '1'
$question = 'Why use a tanh ansatz to find optical soliton solutions?'
$neo4jEnv = '..\Graph-based RAG for article analysis\.env.secrets'
uv run --no-sync python scripts/search_shared_concepts_v2.py $question --threshold-name 0.80 --alpha 0.50 --top-k 10 --neo4j-env $neo4jEnv
```

Вместо `--neo4j-env` можно использовать `NEO4J_PASSWORD` и `NEO4J_USER` из окружения. Для другого опубликованного каталога или локальной копии E5 доступны `--graph-root` и `--e5-model`.

## Проверки

**PASS** для 168 целевых unit-тестов. Покрыты исторический поиск, Entity Linking V2, формат одной исходной тройки, ограничения обхода и отказ при расхождении поколения или хеша каталога.

```powershell
uv run --no-sync python -m pytest tests/test_entity_linking_v2.py tests/test_graph_retrieval.py tests/test_retrieval_types.py tests/test_evidence_extraction.py tests/test_path_reranking.py tests/test_fact_aware_reranking.py tests/test_query_analysis.py tests/test_corpus_graph_v2.py tests/test_append_corpus30.py -q
```

**PASS** для трёх одиночных запусков CLI на существующих вопросах из `benchmark_3a5_2/questions_draft.jsonl`. Поколение `2d7019bf29d3b809884cd3e939a2a463a7f7eeb0506dce3ec065cab08cc9721c` содержало 130 документов и 5 317 сущностей. Для всех трёх запусков использованы Name `0.80`, alpha `0.50`, Top-K `10`. В C2 дополнительно передан Score `0.80`.

| Вопрос | EL | Упоминания | Seeds | Пути BFS | С концептом | Допущены к ранжированию | Top-5 | BFS, с | Всего, с |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `3A52-A04` | C1 | 3 | 17 | 200 | 0 | 200 | 5 | 3,83 | 66,39 |
| `3A52-A06` | C2 | 2 | 10 | 200 | 0 | 200 | 5 | 3,54 | 69,67 |
| `3A52-C09` | C1 | 6 | 25 | 200 | 45 | 155 | 5 | 3,66 | 62,08 |

Во всех трёх запусках достигнут бюджет кандидатов. В `3A52-C09` также достигнут лимит соседей. Отдельное чтение Neo4j подтвердило все 15 цитат из семи документов по ID исходной тройки, её концам, ревизии, хешу и точному срезу текста. Устаревшее поколение было отклонено в реальной базе даже с пустым набором seeds. Первый пробный запуск до изменения Cypher достиг 10-секундного таймаута. При повторе после привязки поиска сущностей к существующему индексу по `RELEXEntity.key` BFS уложился в лимит.

Дополнительный read-only тест на Corpus130 запустил BFS от сущности с существующим концептом и фактами в другом документе. Из 200 путей с междокументным концептуальным переходом 147 содержали факты с подтверждёнными цитатами. BFS занял 3,14 с.

`graphify update .` инкрементально обработал 10 изменённых файлов. Запрос к обновлённому индексу нашёл CLI и проверку поколения.

## Запуск существующих benchmark-скриптов

Скрипт `study_entity_linking_v2.py` читает текущие векторы Corpus130 и сравнивает политики линковки. Укажите путь к уже замороженному JSONL со сплитами `calibration` и `holdout`. Формат файла описан в инструкции исследования. [Entity Linking V2](entity_linking_v2/README.md)

```powershell
$questionsPath = 'ПУТЬ_К_ГОТОВОМУ_РАЗМЕЧЕННОМУ_JSONL'
$runPath = 'artifacts/entity_linking_v2/run-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
uv run --no-sync python scripts/study_entity_linking_v2.py --questions $questionsPath --output $runPath
```

Исторический end-to-end runner `run_integrated_benchmark.py` требует снимок Neo4j Stage 2G.3 и старый индекс Entity Linking. Для профиля C сначала выполните preflight с файлом подключения к экземпляру со снимком, затем запустите оценку. Для возобновления передайте тот же `--output-dir` и добавьте `--resume`. [Stage 3A.5.7](benchmark_3a5_2/INTEGRATED_BENCHMARK_README.md)

```powershell
$runner = 'reports/retrieval/benchmark_3a5_2/run_integrated_benchmark.py'
$historicalNeo4jEnv = 'ПУТЬ_К_ENV_БАЗЫ_STAGE_2G_3'
$runPath = 'artifacts/benchmark_3a5_7/profile-c-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
uv run --no-sync python $runner --preflight --variants C --neo4j-env $historicalNeo4jEnv
uv run --no-sync python $runner --variants C --neo4j-env $historicalNeo4jEnv --output-dir $runPath
```

Для Corpus130 в этом изменении добавлен CLI одного вопроса. Интегрированную оценку Corpus130 с Gold исторический runner не выполняет. Полный benchmark и перебор параметров в рамках этих проверок не запускались.
