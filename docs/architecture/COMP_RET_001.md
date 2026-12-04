# COMP-RET-001 — сравнительная оценка retrieval

## SPEC

Вопрос: даёт ли утверждённый Shared Concepts V2 выигрыш в поиске всех источников
multi-hop относительно BM25, Dense и Hybrid при одинаковом корпусе и бюджете?
Фальсифицируемая гипотеза: парная разность AllRequired@20 GraphRAG−Dense
положительна, её 95% cluster-bootstrap CI не включает ноль. Отсутствие такого
результата опровергает заявленный выигрыш. Инфраструктурные fixtures эту гипотезу
не проверяют. Архитектура графа и завершённые результаты неизменны.

Опоры: config/shared_concepts_v2_search.json, reports/retrieval/shared_concepts_v2_search.md,
benchmark_3a5_9/VERIFICATION.md и утверждённый config/shared_concepts_v2_approved.json.
Предыдущие BFS (5/50/200/1000/32) достигали candidate budget; Name 0.80 и 0.85
проверялись ранее. Это основания короткого OFAT sweep, а не доказательство
оптимальности на новых корпусах. EC/CC, memberships и EE не калибруются.

Пять методов: BM25; Dense; BM25+Dense RRF; graph-only; graph+Dense RRF.
Неграфовые методы получают только text chunks и query text. Gold, reference_answer,
reference_contexts, document_ids вопроса и split не передаются адаптерам.
Graph-only не использует document-vector fallback. Дополнительный единый
reranker включается/выключается для всех методов после формирования кандидатов.

Корпусы и namespaces закреплены config/comparison/corpora.json. Существующие
ragas_corpus validators проверяют Corpus200, Random, Balanced и paired manifest,
лицензии PDF, ID, порядок, SHA текстов и точные offsets. Незавершённый Fulltext
не получает выдуманный pin: оператор фиксирует SHA готового paired manifest
после DAG. Работать можно только с отдельной неизменной копией входов.
Для графа используется опубликованный payload.json, CURRENT, verification и каталог.
При staged публикации также проверяется `validation.json`. Исторический Corpus200
в режиме `phase=None` доказывает публикацию сохранённым PASS read-back. Для него
сверяются хеши CURRENT, payload, каталога и связанных артефактов, graph inputs,
числа объектов и digest read-back, пересчитанный по локальной проекции штатной
сериализацией. Для проверки Neo4j не нужен.
Latency относится к локальному replay проекции, а не к Neo4j серверу.

Вопросы: экспорт JSON/JSONL ragas_codex.py, без чтения/изменения state.sqlite3.
Связные компоненты original/paraphrase и общих source ID попадают целиком в
calibration либо test. Проверка пересечений обязательна; слишком крупная
компонента, пустой split или неизвестный родитель — явная ошибка. Доля test
приближённая из-за групп. Для принятого Corpus200 из 300 вопросов требуется
точное разбиение 90/210 без разделения компонент. Для paired используется один question/split manifest;
Fulltext-only помечается отдельным полем answer_scope=fulltext_only.
В Abstract такие вопросы — диагностические unanswerable, отдельно от основных
answerable метрик. Random/Balanced имеют различные наборы: агрегаты описательны,
парный тест между ними запрещён без одинаковых вопросов/источников.

Retrieval оценивается по уникальным document ID. Precision@K=hits/K (включая
незаполненные места), Recall@K=hits/число известных релевантных документов,
HitRate=I(hits>0), MRR=1/ранг первого релевантного, nDCG — gain 2^grade−1,
discount log2(rank+1), ideal из известных qrels. AllRequired — все document_ids
в Top-K, только multi-hop. K=1,3,5,10,20. Пустая разметка отклоняется.
При неполной разметке Precision/nDCG — оценки относительно известных qrels,
Recall — known-relevance recall, не corpus recall; публикуются unjudged fraction,
judged precision, qrels_complete. Неизвестные документы не объявляются ложными.
Макроусреднение по вопросам, отдельно тип, variant и answer_scope. CI и paired
разности — resampling по original-family; 2000 повторов, seed 20261203.
Сравнения exploratory, без коррекции множественности; causal claims запрещены.

Latency включает query embedding, поиск, fusion, rerank, упаковку контекста;
cache hits помечены и не смешиваются с cold measurements. mean/median/p95,
sampled peak RSS процесса, candidates examined, logical adjacency rows/nodes,
точное число токенов контекста, build seconds/bytes и graph payload bytes.
Логические чтения не равны физическим disk/Neo4j operations. Индексы fulltext
chunked тем же tokenizer, контекст ограничен одинаково для всех методов.

Генерация — отдельная стадия на сохранённом retrieval, с едиными model/revision,
prompt SHA, temperature, seed, max output tokens. Генератор не видит Gold.
Judge видит Gold только после генерации. Faithfulness, Answer Relevancy,
Answer Correctness импортируются из отдельного offline scorer с rubric/model
manifest; пропуски не трактуются как нули. Эта поставка не вызывает LLM API.

## DESIGN → TASKS/TESTS

Уточнение пользователя: общий набор Corpus200 — 300, Random/Balanced — по 500,
Paired — общий 500. Это суммарные размеры calibration+test. До retrieval
детерминированно выбираются полные original-family, затем source-disjoint split
(по умолчанию test 70%), затем стратифицированный E2E test subset (80, конфиг
допускает 60–100). Подвыборка сохраняется до calibration и не зависит от scores.
Retrieval оценивает весь test; E2E — только зафиксированный subset.

Новые модули cgraph.comparison: contracts, storage, adapters, metrics, runner,
reporting, CLI. MAIN выносит существующий BM25 и общий RRF в чистый модуль.
NER признаки создаются отдельно для calibration и test. Manifest признаков
привязан к плану и содержит только тексты текущего split; применяемый к test
frozen config сохраняет тот же рецепт признаков. Smoke использует базовый
профиль и до одного calibration-вопроса на категорию. Фиксация финалиста
из smoke запрещена.
Публикуемые manifests включают code SHA/digests, input/model/config hashes,
seed, splits, budgets и индекс. Изменение любого из них отвергает resume.
Checkpoint — atomic replace с checksum, эксклюзивный FileLock; cache по content
hash и recipe; время cached replay учитывается отдельно. Старые artifacts не
перезаписываются. Откат — удаление только нового worktree/ветки по решению
владельца, без изменений источников.

Приёмка: пять разных channel plans; baseline isolation; метрики с ручными
значениями; grouping/paraphrase/source leakage; malformed/null/duplicate IDs;
offset/hash/namespace mismatch; graph cycles/self-loop existing validators;
resume после interruption и отказ при drift/corruption; deterministic sweep
без Cartesian explosion; freeze выбирается только calibration; paired alignment;
JSON/CSV/Markdown/PNG; MLflow logging только агрегатов/без текстов; generation
schema и общие параметры. Всё проверяется маленькими синтетическими fixtures.

Бюджет текущей поставки: внешние API 0, downloads 0, тяжёлые модели 0,
Neo4j reads/writes 0, полные эксперименты 0. Будущие запуски последовательны,
ограничены max_trials, max_seconds и max RSS; сначала новый preflight.
Стоп: drift input/checkpoint, leakage, нехватка памяти/времени, неготовый граф,
отсутствие локального model pin. Не подбирать параметры по test. Frozen config
записывается до test; повторный подбор требует нового experiment ID.

## VERIFY → REVIEW → PUBLISH

Первоначальная проверка fixtures описана в [VERIFICATION.md](../../reports/retrieval/comparison_infra/VERIFICATION.md).
Последующая проверка реальных артефактов и smoke Corpus200 описаны в [CORPUS200_LIVE_AUDIT.md](../../reports/retrieval/comparison_infra/CORPUS200_LIVE_AUDIT.md).
Полноценные корпусные прогоны остаются NOT RUN.
