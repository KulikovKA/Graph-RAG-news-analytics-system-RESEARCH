# CORPUS500-KG-001 — проверка DAG Corpus500

Дата: 2026-12-01. SPEC: `docs/architecture/corpus500_graph_dags.md`.
Исходный RESEARCH commit: `351badd5bfc162988b0d7fe07754a8f8a5b21e44`.
Исходный MAIN commit: `005296f68befa39d9ba0d16d1b837ef65e187be3`.
Ветки: RESEARCH `design-v2-sequential-kg`, MAIN `main`. Push запрещён пользователем.
Субагенты не создавались; самостоятельная проверка и отдельное итоговое review
выполнены основным агентом. Изменения посторонних файлов не включаются.

## Архитектура по Graphify

Отдельного Graphify MCP tool в сессии нет; установленный Graphify вызван через
terminal tool. До чтения исходников выполнен `graphify query` по
`research_corpus_increment`, checkpoint, Docker/Airflow/Neo4j и Corpus500.
Исходный индекс: 8937 узлов. Затем проверены пути:

```text
graphify path scripts_research_corpus_increment scripts_shared_concepts_v2_pipeline
graphify path scripts_research_corpus_increment_prepare_delta scripts_corpus_graph_v2_neo4j
```

Graphify локализовал `prepare_delta` (scripts/research_corpus_increment.py:142),
`Run.documents` (scripts/build_corpus_graph.py:217), `run_graph`
(scripts/corpus_graph_v2.py), `run_catalog` (scripts/shared_concepts_v2_pipeline.py)
и `publish_append` (scripts/corpus_graph_v2_neo4j.py). Raw source использован
для проверки найденных контрактов. Физические Airflow DAG и Docker mounts
обнаружены в MAIN; RESEARCH-индекс их не содержал.
Пути подтверждены как EXTRACTED: прямой `imports_from` в SCV2 pipeline и
`prepare_delta ← contains ← research_corpus_increment → imports → Neo4j publisher`.
Короткие имена были неоднозначны; использованы точные node IDs индекса.

Новый маршрут: ручной DAG → launcher/общий lock → 10 последовательных партий →
для каждого этапа отдельный процесс → исходный `prepare_delta` → исходный
`run_graph/run_catalog` с изолированным namespace → атомарный Neo4j append и
точный read-back. Чекпоинты и имена каталогов стабильны между Airflow run-id.

## Контракт → реализация → проверка

| Требование | Реализация / свидетельство | Результат |
| --- | --- | --- |
| Готовые выборки 500+500, без сети | `config/corpus500_graph_inputs.json`, `snapshot()`; SHA-256 manifest/documents, уникальные ID, пересечение с Corpus200 | PASS: focused tests, live loading |
| Исходные NER/RE/ER/E5/SCV2, без SIMILAR_TO | `prepare_delta`, `run_graph`, неизменённые inference/SCV2 и approved config | PASS: regression tests; финальный live audit ниже |
| 10 последовательных партий по 50 | Production constants, один `build_batches`; smoke 2×1 | PASS: контракт; полный объём NOT RUN |
| Checkpoint/resume и защита от дублей | `batch_phase`, `CURRENT/PENDING`, атомарный append, стабильный batch path | PASS: synthetic interruption after commit и перед этапом; live ниже |
| Изоляция данных/индексов/артефактов | namespace в payload/request/catalog/cache, отдельное index property, внешний hash | финальный live audit ниже |
| Прогресс в Task Logs | real tqdm → stdout, `python -u`, merged stderr, bounded refresh, ANSI filtering | PASS: Airflow tests; live ниже |
| MLflow CPU/RSS/durations/counts | per-phase tree RSS, CPU seconds, существующий tracking/outbox | PASS: schema/client tests; live delivery ниже |
| Сериализация тяжёлых этапов | pool=1 для двух новых DAG и тяжёлых этапов старого; FileLock | PASS: DagBag tests; live окна ниже |
| Старый DAG совместим | default publication разрешает только явно разрешённые Corpus500 рядом; прежний payload проверяется точно | PASS: synthetic allowlist/rejection; live preflight ниже |

## Изменённые компоненты

RESEARCH: два модуля графа получили явный namespace с сохранением default;
добавлены runner, launcher с отдельным процессом на этап, tqdm adapter,
ограниченный smoke controller/auditor, pin входов, SPEC и focused tests.
MAIN: новые DAG в `airflow/dags/research_corpus500_graphs.py`, общий pool
у тяжёлых этапов старого `research_corpus_increment`, узкое расширение
MLflow schema для CPU/RSS, tests и эксплуатационная инструкция
`docs/specs/CORPUS500-KG-001.md`. Compose, контейнеры, модели и approved config
не менялись. Pipeline algorithms, EE/EC/CC и evidence offsets не менялись.

Live runtime: Python 3.11.9, torch 2.11.0+cpu, numpy 2.4.1,
transformers 5.1.0, tokenizers 0.22.2; CPU, один model worker, два threads.
E5 revision `ffb93f3bd4047442299a41ebb6fa998a38507c52`, S1, seed 42.
Approved config SHA-256 `74d06195e9a80feed9c2e028021d039d42813fa65ae2ced4dba4ac1bcacfff2a`.
Все model-file SHA и runtime/code SHA записаны в checksum-защищённых
`artifacts/corpus500_graphs/corpus500_smoke_kg002_*/batch-*/stages.json` и
`result.json`. Exact commands и environment привязаны к существующим Docker mounts.

## Выполненные автоматические проверки

```powershell
# RESEARCH, Python 3.11:
uv run --no-sync python -m pytest tests/test_corpus500_graph.py tests/test_corpus_graph_v2.py tests/test_research_corpus_increment.py tests/test_corpus500.py -q
# 42 passed
uv run --no-sync python -m pytest tests/test_shared_concepts_v2.py -q
# 35 passed: EC/CC, слияния и отрицательные случаи на synthetic fixtures

# MAIN:
uv run --no-sync python -m pytest tests/unit/test_tracking_schema.py tests/unit/test_tracking_client.py -q
# 22 passed

docker cp '../Graph-based RAG for article analysis/tests/unit/test_corpus500_graph_dags.py' article-tracking-airflow-scheduler-1:/tmp/test_corpus500_graph_dags.py
docker exec article-tracking-airflow-scheduler-1 python /tmp/test_corpus500_graph_dags.py
# Ran 6 tests — OK (реальный DagBag Airflow 2.11)
docker exec article-tracking-airflow-scheduler-1 airflow dags list-import-errors -o json
# []
# MAIN, focused lint:
uv run --no-sync ruff check airflow/dags/research_corpus500_graphs.py src/project_tracking/schema.py tests/unit/test_corpus500_graph_dags.py
# All checks passed!
```

Synthetic tests отдельно проверяют два namespace, два поколения, сохранность
стороннего узла, повтор после commit до CURRENT без новых writes, подмену
policy/manifest/documents, duplicate IDs, пересечение корпусов, порядок этапов,
failed-status, fresh subprocess для второй партии и отмену process group.
Это не измерения качества моделей или benchmark-корпуса.

## Live smoke: история исправления и финальная проверка

Первый технический запуск `corpus500_smoke_interrupt` не дошёл до task из-за
logical date на секунду в будущем. Smoke controller теперь задаёт прошедшую дату.
В namespace `kg001` остановка после NER и последующее чтение checkpoint
подтверждены. Вторая партия выявила повторный `torch.set_num_interop_threads`
при инициализации E5 в одном процессе. Исправление: отдельный процесс на этап,
модели выгружаются вместе с процессом. `corpus500_smoke_process_resume` Random
завершился SUCCESS, продолжив вторую партию с embeddings без повторного NER/RE/ER.
Старые smoke артефакты и данные сохранены как evidence, не очищались.

Проверка старого CLI `research_corpus_increment.py --preflight --docker` была
остановлена: загрузка исторических JSON (payload 562,7 MiB, catalog 1176,8 MiB)
потребовала несколько GiB RAM. Результат полного исторического preflight —
BLOCKED по ресурсному бюджету этой проверки; не PASS. Вместо него выполнены
focused regression tests, namespace-read и exact hash всего защищённого графа.
Старый DAG с записью в Corpus200 намеренно не запускался.

Для финальной версии выбран новый namespace `corpus500_smoke_kg002_{random,balanced}`.
Проверяются те же первые два документа каждого frozen экспорта; дополнительной
выборки и API-вызовов нет. Полные 1000 документов не запускались.

```powershell
docker exec article-tracking-airflow-scheduler-1 airflow pools set research_corpus500_heavy 1 corpus500_serial_builds
docker exec -e PYTHONPATH=/opt/research/src article-tracking-airflow-scheduler-1 /opt/research-venv/bin/python /opt/research/scripts/corpus500_smoke_control.py capture --smoke kg002
docker exec article-tracking-airflow-scheduler-1 python /opt/research/scripts/corpus500_smoke_control.py trigger --smoke kg002 --corpora random --run-id corpus500_final_interrupt --stop-after 1:ner
# После ожидаемой ошибки:
docker exec article-tracking-airflow-scheduler-1 python /opt/research/scripts/corpus500_smoke_control.py trigger --smoke kg002 --run-id corpus500_final_resume
```

Защищённый baseline kg002: 9696 узлов, 34969 связей,
SHA-256 `3ca3d1e84a533c6f3d139df1c31b4bbcc403b9df692c74f2e779733e6edbd116`.
Он включает Corpus200 и оставленные kg001; любые их изменения запрещены.
Corpus200 CURRENT SHA-256:
`18816aba86f32812e83c8173a046e3caf5e07a722fbbdf00c856e450d5e810d8`.
Проверяется также неизменность всех внешних индексов.

Финальный Random: `corpus500_final_resume` SUCCESS. Две партии по одному
документу; 2 документа, 59 сущностей, 29 RELEX_REL, 59 RELEX_MENTIONS,
0 концептов/членств. Sampled peak RSS 2583097344 bytes (2,41 GiB), CPU 302,23 s.
Этапы wall: NER 114,412 s; RE 108,160 s; ER 0,910 s; embeddings 50,754 s;
Shared Concepts 1,181 s; validation 0,395 s; publish 95,600 s.
NER checkpoint W7237340997 завершён `20:11:35.467108 UTC`, до старта
resume task `20:11:52.085769 UTC`. Повторный inference NER первой партии
не выполнялся. Все длительности включают ранее успешную NER-попытку.

Финальный Balanced: `corpus500_final_resume` SUCCESS. Две партии по одному
документу; 2 документа, 78 сущностей, 82 RELEX_REL, 78 RELEX_MENTIONS,
0 концептов/членств. Sampled peak RSS 2563768320 bytes (2,39 GiB), CPU 303,14 s.
Этапы wall: NER 118,464 s; RE 97,491 s; ER 0,937 s; embeddings 49,009 s;
Shared Concepts 1,222 s; validation 0,453 s; publish 99,909 s.

Окна task выполнения UTC: Random `20:11:52.085769–20:17:30.563726`, Balanced
`20:17:32.185164–20:23:58.212116`. Перекрытия нет, pool slots=1.
Оба полных smoke Task Logs содержат NER/RE/ER/E5/EE/EC/CC/Neo4j/read-back,
batch и tqdm count/%/elapsed/ETA/rate; ANSI escape codes отсутствуют.
EC/CC на этих двух парах реальных документов имеют нулевые очереди; это
честно отражено в логах, непустые слияния проверены synthetic tests.

`corpus500_final_replay` SUCCESS для обоих DAG: Random 4,89 s, Balanced 5,22 s.
Все 40 JSON-файлов каждого корпуса (80 суммарно) имеют прежние SHA-256;
CURRENT, поколения и результаты не изменились. Модельные этапы пропущены,
в replay-логах есть только финальный read-back. MLflow/outbox: `delivered=true`
для обоих resume и обоих replay. Время/CPU в replay-событии описывает сохранённую
сборку; длительность самого replay берётся из окна Airflow TaskInstance.
Раннее failed-событие до исправления partial metrics сохраняется как evidence;
финальный код не подменяет отсутствующие duration/CPU/RSS измерения нулями.

```powershell
docker exec -e PYTHONPATH=/opt/research/src article-tracking-airflow-scheduler-1 /opt/research-venv/bin/python /opt/research/scripts/corpus500_smoke_control.py replay-capture --smoke kg002 --corpora random
docker exec article-tracking-airflow-scheduler-1 python /opt/research/scripts/corpus500_smoke_control.py trigger --smoke kg002 --corpora random --run-id corpus500_final_replay
docker exec -e PYTHONPATH=/opt/research/src article-tracking-airflow-scheduler-1 /opt/research-venv/bin/python /opt/research/scripts/corpus500_smoke_control.py replay-capture --smoke kg002 --corpora balanced
docker exec article-tracking-airflow-scheduler-1 python /opt/research/scripts/corpus500_smoke_control.py trigger --smoke kg002 --corpora balanced --run-id corpus500_final_replay
docker exec -e PYTHONPATH=/opt/research/src article-tracking-airflow-scheduler-1 /opt/research-venv/bin/python /opt/research/scripts/corpus500_smoke_control.py replay-check --smoke kg002
# PASS, по 40 JSON files
docker exec article-tracking-airflow-scheduler-1 python /opt/research/scripts/corpus500_smoke_control.py evidence --smoke kg002
# success/success, pool_slots=1, task_windows_overlap=false, delivered=true
docker exec -e PYTHONPATH=/opt/research/src article-tracking-airflow-scheduler-1 /opt/research-venv/bin/python /opt/research/scripts/corpus500_smoke_control.py audit --smoke kg002 --original-smoke kg001
```

Полный hash-аудит — **PASS**, exit code 0. Все узлы, связи, свойства и индексы
вне kg002 совпали с baseline kg002. Дополнительная проверка исключила все smoke
namespace и получила точное исходное состояние до начала задачи:
9613 узлов, 34845 связей, SHA-256
`c678f529866216f16de8d0d6e2c91069315b35a5deb916cf7e6a97ac427d6524`.
Все исходные индексы и Corpus200 CURRENT также совпали.

| Namespace | Уникальных документов | Сущностей | RELEX_REL | RELEX_MENTIONS | Дубли / cross-namespace / SIMILAR_TO |
| --- | ---: | ---: | ---: | ---: | --- |
| corpus500_smoke_kg002_random | 2 | 59 | 29 | 59 | 0 / 0 / 0 |
| corpus500_smoke_kg002_balanced | 2 | 78 | 82 | 78 | 0 / 0 / 0 |
| исходный Corpus200 | 200 | 8425 | 13506 | 8425 | данные не изменились |

Corpus200 сохранил 988 концептов и 12914 HAS_SHARED_CONCEPT.
Боевые namespace `corpus500_random`, `corpus500_balanced` проверены отдельным
read-only запросом: `nodes={}`, `relationships={}` в обоих. Полный объём не запускался.
Smoke read-back SHA: Random
`2792655898d6bdeb0b416980411553c8b7d99a220498faf0ebdc6b2b2d4a0172`, Balanced
`80510484fcad499754eb44b3cccbde368817b4818f9a142a7c0d6f43010d48ca`.
Локальные evidence: `artifacts/corpus500_graphs/smoke-kg002-audit.json`,
`smoke-kg002-airflow.json`, `smoke-kg002-{random,balanced}-replay.json`.
Датасеты, веса и крупные runtime artifacts в Git не включаются.

## Отдельное итоговое review

PASS: основной агент прочитал полный task diff, сопоставил его со SPEC,
фактическими manifests/схемой payload и выполненными тестами. Frozen SCV2
algorithm, inference, inputs и approved config имеют пустой Git diff.
Проверены namespace в request/catalog/node/edge/index, prefix документов,
parent-generation, порядок стадий, точные offsets и provenance через исходные
валидаторы, ошибки и отмена subprocess, CPU/RSS и отсутствие выдуманных метрик.
После исправления границ процессов final smoke повторён на новом ID.
105 focused tests прошли (42 + 35 RESEARCH, 22 + 6 MAIN), focused Ruff PASS.
Live resume, replay, isolation, Airflow progress и MLflow delivery — PASS.
Full 1000 / throughput / corpus-level quality — NOT RUN; полный исторический
preflight — BLOCKED по бюджету, проверка сохранности Corpus200 — PASS.

## Публикация

Graphify: `graphify update .` в RESEARCH — PASS, 8990 узлов, 17099 связей,
AST-only, без LLM/API. Существующие exclusions сохранены. 439 файлов без
поддерживаемого extractor (включая `.json.gz`, CSV и служебные файлы) пропущены;
индекс не считается полным представлением всех форматов репозитория.
В MAIN та же команда — **BLOCKED**: shrink-guard отказался перезаписывать индекс
из-за отсутствующих сохранённых semantic nodes `graph_gold_pilot24_annotations_reviews_*`.
`--force` не использовался, Gold не читался; исходный индекс MAIN сохранён.
Это ограничение обновления индекса, а не неуспех smoke или DAG.

Режим публикации: локальные task-коммиты в текущих ветках двух
репозиториев после проверки staged diff. Push не выполняется по прямому запрету
пользователя. Существующие product integration/release gates не закрываются
этой исследовательской эксплуатационной проверкой.

## Ограничения

Smoke проверяет эксплуатационные контракты на 4 уникальных реальных документах.
Непустые EC/CC и сложные слияния дополнительно покрыты синтетическими fixtures;
этот smoke не устанавливает качество Shared Concepts и downstream retrieval.
Полный объём, throughput на 500 документах и максимальная память большого
каталога — NOT RUN. Допуск atomic append 384 MiB сохранён; превышение завершает
этап ошибкой, а не изменяет размер партии или пороги. RSS — sampled peak дерева
процессов этапа, CPU — user+system+waited children seconds, не загрузка всей машины.

## Запуск полного объёма пользователем

Команды даны в MAIN `docs/specs/CORPUS500-KG-001.md`; повторены здесь для PowerShell:

```powershell
docker exec article-tracking-airflow-scheduler-1 airflow pools set research_corpus500_heavy 1 corpus500_serial_builds
docker exec article-tracking-airflow-scheduler-1 airflow dags unpause research_corpus500_random
docker exec article-tracking-airflow-scheduler-1 airflow dags unpause research_corpus500_balanced
$logicalDate = (Get-Date).ToUniversalTime().AddMinutes(-2).ToString('o')
$runStamp = (Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmss')
docker exec article-tracking-airflow-scheduler-1 airflow dags trigger research_corpus500_random --run-id "manual500_random_$runStamp" --exec-date $logicalDate
docker exec article-tracking-airflow-scheduler-1 airflow dags trigger research_corpus500_balanced --run-id "manual500_balanced_$runStamp" --exec-date $logicalDate
```

Оба запуска можно поставить в очередь: pool не даст выполнять их одновременно.
После прерывания повторить trigger с новым run-id; порядок документов и каталоги
checkpoint остаются прежними. Изменённые input/code/config вызывают явный отказ.
Логи: Airflow → соответствующий DAG → `build_batches` → Logs; файлы в volume
`/opt/airflow/logs/dag_id=<DAG>/run_id=<RUN>/task_id=build_batches/attempt=1.log`.
