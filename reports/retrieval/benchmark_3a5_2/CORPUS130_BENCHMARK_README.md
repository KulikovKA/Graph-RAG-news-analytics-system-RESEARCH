# Benchmark Corpus130 и Shared Concepts V2

Runner использует 30 исходных вопросов из `questions_draft.jsonl` с неизменным текстом и порядком. Количественное сравнение включает 25 утверждённых вопросов A–C. Пять вопросов D имеют черновую разметку и выводятся отдельно. Фиксированная конфигурация Entity Linking — C1, Name `0.85`, alpha `0.50`, Top-K `10`. Параметры FIFO BFS и реранкера C берутся из существующего поискового пайплайна.

Перед загрузкой весов runner проверяет SHA-256 исходного JSONL, все 89 размеченных фрагментов по точным offsets и 30 исходных документов по тексту, ревизии, хешу и метаданным. Документы сверяются с файловым поколением и с Neo4j. В поиск передаётся только текст вопроса. Gold используется после поиска и ранжирования.

Архив профиля C проверяется по SHA-256 и парам «группа, ID, текст вопроса». `comparison.csv` и `results.json` сопоставляют результаты только по уже завершённым парам A–C. Снимок Stage 2G.3 содержал 30 документов, Corpus130 содержит 130. Дельты отражают совместное изменение корпуса, графа и линковки. Документы вне старого Gold учитываются в числе найденных документов и могут быть релевантны.

## Полный запуск

Выполните из корня RESEARCH с установленными локальными моделями. Runner выбирает поколение и адрес Neo4j из `CURRENT.json` и открывает транзакции чтения. Значения `NEO4J_USER` и `NEO4J_PASSWORD` можно передать через окружение вместо файла.

```powershell
$env:PYTHONUTF8 = '1'
$runner = 'reports/retrieval/benchmark_3a5_2/run_corpus130_benchmark.py'
$neo4jEnv = '..\Graph-based RAG for article analysis\.env.secrets'
$runDir = 'artifacts/retrieval/corpus130-benchmark/run-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
uv run --no-sync python $runner --output-dir $runDir --neo4j-env $neo4jEnv
```

Для короткого запуска задайте новый каталог и добавьте `--question-id A04 D01`. Для продолжения используйте прежний `$runDir` и то же поколение, код и веса. Выбор вопросов восстанавливается из `config.json`.

```powershell
uv run --no-sync python $runner --output-dir $runDir --neo4j-env $neo4jEnv --resume
```

Runner сохраняет атомарный checkpoint после каждого вопроса и пропускает уже проверенные записи при resume. Артефакты и обе модели загружаются один раз за процесс. В отчёте по попыткам холодная загрузка измеряется отдельно от времени обработки вопросов.

## Результаты запуска

- `comparison.md`, `comparison.csv`, `results.json` содержат Gold Recall micro/macro, Factual Recall, AllRequired, Window Overlap, Candidate Recall, числа документов и время этапов. `results.json` также содержит парные дельты и отдельную диагностику D.
- `per_question.jsonl` содержит конфигурацию поиска по вопросу через связь с `config.json`, упоминания, seeds, пути-кандидаты, Top-5, цитаты и timing. `per_question.csv` содержит метрики, числа документов и timing по каждому вопросу.
- `config.json` фиксирует SHA-256 вопросов, кода, файлов моделей и исторического baseline, а также опубликованное поколение. `manifest.json` хранит попытки, статусы и время загрузки.

## Выполненные проверки

**PASS**, 144 целевых unit-теста.

```powershell
uv run --no-sync python -m pytest tests/test_corpus130_benchmark.py tests/test_integrated_benchmark.py tests/test_query_analysis.py tests/test_entity_linking.py tests/test_entity_linking_v2.py tests/test_graph_retrieval.py tests/test_evidence_extraction.py tests/test_path_reranking.py -q
```

**PASS**, smoke 2/2 на поколении `2d7019bf29d3b809884cd3e939a2a463a7f7eeb0506dce3ec065cab08cc9721c`. На `A04` профиль C и Corpus130-C1 получили одинаковые Gold Recall, Factual Recall, Window Overlap и Candidate Recall `1.00`. Найдено два и четыре фактологических документа соответственно. `D01` отражён только в диагностике. Независимое чтение Neo4j подтвердило 10 цитат из девяти документов. Холодная загрузка в этом запуске заняла 23,98 с для артефактов и векторов, 26,64 с для GLiNER и 0,38 с для E5. Обработка вопросов заняла 2,80 и 2,70 с по wall time. Артефакты локально в `artifacts/retrieval/corpus130-benchmark/smoke-20261129-221055/`.

**PASS**, resume в отдельном каталоге с сохранённым checkpoint `A04` обработал только `D01` и сформировал отчёт 2/2. Полный прогон Corpus130 оставлен для запуска пользователем. Исторические значения профиля C по 25 вопросам доступны в `historical_c_all_25` файла `results.json`.
