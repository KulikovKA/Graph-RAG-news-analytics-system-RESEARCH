# CORPUS500-PAIRED-001 — проверка реализации и live smoke

Дата: 2026-12-01 UTC. Итог: **PASS — DAG реализован, live smoke 5 пар и replay
проверены**. Полный сбор 500 **NOT RUN**, по запросу пользователя.

Трассировка: запрос → [SPEC/DESIGN/критерии](../../docs/architecture/CORPUS500_PAIRED.md)
→ baseline CORPUS500-001 → `src/cgraph/corpus500_paired.py` и MAIN
`airflow/dags/research_corpus500_paired.py` → focused tests → evidence ниже
→ отдельная личная проверка → локальные task-коммиты. Push запрещён.
Субагенты не создавались. Продуктовые I-AIR/I-OBS этим smoke не закрываются.

## Архитектура и границы

Первое изучение выполнено через `graphify query` в RESEARCH и MAIN, затем
прочитаны найденные `corpus500.py`, `ner_v2/openalex.py`, `ner_v2/io.py`,
`research_corpus500.py`, `project_tracking/client.py` и `schema.py`.
Исходный DAG остаётся неизменным: discovery → filtering → random → balanced
→ validation → export → MLflow. Новая цепочка использует готовые экспорты:
prepare_sources → refresh_links → shuffle_candidates → download_pdfs →
export_pairs → verify_pairs → mlflow_logging.

Baseline к моменту финальной проверки: RESEARCH `8c7e16`, MAIN `0804a23`.
В этих ветках уже есть независимые изменения предыдущей задачи Corpus500 KG;
они не включаются в текущие коммиты. Рабочий AGENTS.md и `.codex/config.toml`
не изменялись этой задачей. Старые корпуса, модели, namespaces, пороги и графы
Neo4j не менялись. Код нового сборщика не импортирует Neo4j или модели.
Данные читаются только из двух фиксированных экспортов, Corpus200 не читается.
Проверены их исходные SHA до и после smoke/replay.

Новые файлы RESEARCH: модуль, focused tests, спецификация, данный отчёт,
независимый verifier и два JSON evidence. Изменены только optional extra и lock.
MAIN: новый DAG, runbook, тесты DAG, узкое расширение allowlist MLflow для
конкретного dag_id; Dockerfile research runtime подключает новый frozen extra.
Общий tracking client и прежние DAG не изменены.

## Реальный запуск

Airflow DAG/run: `research_corpus500_paired` / `paired_smoke_20261201_v1`.
Конфигурация: `{"smoke":true,"seed":5002026,"workers":2}`.
Run key: `9a4281f08d47a5d87960c2a9cc447bbab196604d90b9bee3fd72e1d27cfa37cf`.
Выход в MAIN:
`data/corpus500/paired/9a4281f08d47a5d87960c2a9cc447bbab196604d90b9bee3fd72e1d27cfa37cf/`.
Манифест SHA256:
`cee9926d2d677c168b100f17be57dcf0faa40a9e3d2e7a1b3e2740bbc9fd44f0`.

Все семь задач **success**. После полного Clear того же run все семь снова
**success**. Каждый research stage пишет `PASS immutable replay ... count=5`.
Независимая сверка всех файлов до/после replay подтвердила неизменность SHA,
включая captures, URL checkpoints, permutation, PDF, JSONL и манифесты.
На диске ровно 5 PDF; новые PDF/API captures при replay не создавались.

| Измерение | Результат |
| --- | ---: |
| Исходные аннотации | 1000 |
| Обновлённые пакеты OpenAlex по 50 ID | 20 |
| Статьи с OA PDF links | 647 |
| Проверенные кандидаты до заполнения цели | 14 |
| Принятые PDF / парные аннотации | 5 / 5 |
| Отклонённые кандидаты | 9 |
| HTTP attempts / retries | 18 / 4 |
| Полученные PDF bytes | 39 690 479 |
| Accepted / attempted | 5/14 = 0.3571428571 |
| Лицензии выбранных PDF | 4 cc-by, 1 cc-by-sa |

PDF failures по событиям, а не уникальным статьям: html_response=4,
http_unavailable=4, network_error=5. Повторы входят в эти числа.
Основная последовательность принятых ID:
`W7225091892`, `W7238394620`, `W7147641773`, `W7225607476`, `W7225246532`.

| primary_topic.domain | Кандидаты | Smoke |
| --- | ---: | ---: |
| 1 — Life Sciences | 107 | 1 |
| 2 — Social Sciences | 204 | 2 |
| 3 — Physical Sciences | 177 | 1 |
| 4 — Health Sciences | 159 | 1 |

Измеренные успешные этапы по `time.monotonic()`, включая чтение входов:
prepare_sources=0.659853 s, refresh_links=19.707881 s,
shuffle_candidates=1.349682 s, download_pdfs=92.725125 s.
Это не полная длительность DagRun: export/verify/scheduling в сумму не входят.
Метрики `stages_succeeded`/`stages_failed` в данном событии — бинарный итог
финальной проверки; реальные состояния всех семи задач сохранены отдельно.

Среда live: Airflow 2.11.0, research Python 3.11.9, pypdf 7.2.0,
requests 2.34.2, tqdm 4.70.1, filelock 4.2.9. Существующий research runtime
использует свои overrides; frozen project extra содержит filelock 4.2.4.
Фактические версии, code/config/source hashes записаны в identity. Изменение
версий между попытками блокирует checkpoint replay. Был установлен только
новый pypdf; образ целиком не пересобирался (**NOT RUN**, тяжёлая сборка не нужна
для этого smoke). Dockerfile подключает extra для последующих сборок.

Первый запуск остановился **до исполнения prepare_sources**: часы Docker
сдвинулись назад и Airflow счёл execution_date будущей. Это эксплуатационный
FAIL с сохранённым логом, не результат скачивания. После Clear того же run
сбор прошёл. В runbook команды задают logical date на две минуты в прошлом.

## MLflow и доказательства

**PASS — delivered и read-back через REST**. Эксперимент `data_expansion`,
experiment_id=1, run `90287033f0ae4d7184d3c273ec5fc940`, status FINISHED.
Прочитаны seed, target=5, workers=2, manifest/config hashes и числовые метрики,
совпадающие с manifest. Replay использовал то же событие и тот же MLflow run.
Первый инфраструктурный отказ сохранён отдельно как FAILED
`6f8d41a85d134377b2f6ab3ca5b78487` и не переписан как успех.

- [smoke_evidence.json](smoke_evidence.json): identity, исходные SHA,
  порядок ID, DOI, лицензии, SHA текстов/PDF, размеры/страницы, полный hash list
  артефактов и `replay_unchanged=true`.
- [airflow_mlflow_evidence.json](airflow_mlflow_evidence.json): состояния задач,
  выдержки реальных Task Logs с tqdm/ETA и replay, REST read-back MLflow.
- [verify_smoke.py](verify_smoke.py): отдельная проверка, не импортирующая
  реализацию сборщика. Пересобирает OA population из 1000 captures, независимо
  повторяет RNG, проверяет префикс, исходные документы, порядок, PDF и все SHA.
  Команда из RESEARCH: `.venv/Scripts/python.exe reports/corpus500_paired/verify_smoke.py`.

Полные URL, OA evidence и лицензии хранятся в рабочих манифестах и captures;
в Git и MLflow не публикуются тексты аннотаций, PDF, API keys или снимок корпуса.

## Выполненные проверки

**PASS — 36 focused pytest-проверок RESEARCH**, включая 14 проверок прежнего
сборщика и 22 новых. Сначала полный focused запуск дал 34 PASS; затем добавлены
две отдельные регрессии cross-corpus duplicate/snapshot mismatch, итоговый
новый файл дал 22 PASS. Команды (из RESEARCH, `PYTHONPATH=src`, `PYTHONUTF8=1`):

```powershell
.venv/Scripts/python.exe -m pytest tests/test_corpus500_paired.py tests/test_corpus500.py -q
.venv/Scripts/python.exe -m pytest tests/test_corpus500_paired.py -q
uv lock --check
git diff --check
```

Проверены: строгие параметры; хеши входов; snapshot mismatch; дубликаты между
источниками; OA-only и URL dedup; неполный API batch; checkpoint replay;
shuffle всех кандидатов; отсутствие квот; медленный ранний результат против
быстрого позднего; workers ≤2 в fixture; fallback URL/статьи; KeyboardInterrupt
и продолжение; duplicate PDF; дефицит; HTML/усечённый/повреждённый/encrypted PDF;
timeout/429/retries, отсутствие повторов для 403; изменение seed и corruption.
Синтетический smoke на 5 PDF **не** считается подтверждением качества корпуса.

**PASS — 22 pytest-проверки MAIN**, schema/client regression:

```powershell
uv run --no-sync pytest tests/unit/test_tracking_schema.py tests/unit/test_tracking_client.py -q
uv run --no-sync ruff check airflow/dags/research_corpus500_paired.py tests/unit/test_research_corpus500_paired_dag.py src/project_tracking/schema.py
```

**PASS — 3 теста нового DAG через настоящий DagBag Airflow 2.11**:

```powershell
docker cp tests/unit/test_research_corpus500_paired_dag.py article-tracking-airflow-scheduler-1:/tmp/test_research_corpus500_paired_dag.py
docker exec -e PAIRED_DAG_FILE=/opt/airflow/dags/research_corpus500_paired.py article-tracking-airflow-scheduler-1 python /tmp/test_research_corpus500_paired_dag.py -v
```

Команды выполняются из MAIN. Подменённые subprocess/MLflow в unit tests
отделены от живого smoke и REST read-back. Проверены граф зависимостей,
manual/paused/max_active_runs/max_active_tasks, no XCom, unbuffered logs,
параметры, credentials isolation, fail-closed финал и scoped metrics allowlist.

## Отдельное REVIEW и ограничения

Лично перечитаны весь новый модуль, DAG, schema diff, Dockerfile, spec и тесты.
При отдельной проверке использованы реальные два экспорта и captures, а не
только passing fixtures: 1000 исходных ID, 647 пригодных ID, точная перестановка,
успешный префикс до 5, точное равенство исходных аннотаций и конечных ID/order,
валидность PDF и контрольные суммы. Новые комментарии написаны по-русски.
Одна дополнительная зависимость обоснована проверкой структуры PDF;
новых сервисов, ML моделей, абстракций и механизмов публикации графа нет.

**NOT RUN**: полный набор 500, stress/performance на 500, downstream ML/KG
и оценка корпусного качества. Успех на пяти документах не доказывает, что
из 647 ссылок будут доступны 500 PDF. При дефиците новый DAG выдаёт FAIL,
не выдаёт меньший корпус за Corpus500 и сохраняет audit/checkpoints.
PDF/статья связываются по OA provenance OpenAlex; автоматическая семантическая
экспертиза содержания PDF не выполняется. Доступность меняется со временем,
OA/исходное Random+Balanced объединение создаёт selection bias.

## Graphify и публикация

RESEARCH: `graphify update .` **PASS**, AST-only, без LLM/API;
9050 nodes, 17310 edges, 259 communities. Corpus/model/cache exclusions сохранены.
Предупреждение extractor: 439 неподдерживаемых файлов не представлены в индексе.

MAIN: `graphify update .` **FAIL (защитный отказ)**: обновление потеряло бы
сохранённые semantic nodes `graph_gold_pilot24_annotations_reviews_*`.
Принудительный rebuild/shrink не выполнялся, прежний граф сохранён. Это
ограничение навигационного индекса, не ошибка DAG или исследовательского графа.
LLM labels/semantic extraction не запускались.

После финальных проверок сохраняются только файлы данной задачи в двух
локальных коммитах на текущих ветках (`design-v2-sequential-kg`, `main`).
Unrelated/untracked corpus/model/cache/graphify файлы не staged.
**Push NOT RUN — прямой запрет пользователя.** DAG после smoke возвращён на паузу.
Команды следующего ручного smoke/full запуска и восстановления — MAIN
`airflow/RESEARCH_CORPUS500_PAIRED.md`. Полный сбор не запускался автоматически.
