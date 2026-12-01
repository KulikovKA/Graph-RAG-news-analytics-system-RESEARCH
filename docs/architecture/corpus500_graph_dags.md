# CORPUS500-KG-001 — два изолированных пакетных DAG

## SPEC

Вопрос: можно ли перенести рабочий инкрементальный NER → RE → ER → E5 →
Shared Concepts V2 → Neo4j на готовые Corpus500 без повторной выборки?
Гипотеза: десять последовательных поколений по 50 документов дают ровно 500
уникальных документов в каждом namespace; повтор и восстановление не меняют
уже опубликованное поколение и данные вне namespace.

Baseline: `research_corpus_increment.py`, `corpus_graph_v2.py`, утверждённый
`config/shared_concepts_v2_approved.json`; альтернативы алгоритмов не исследуются.
Сохраняются модели, версии, seed, evidence offsets, EE/EC/CC и отсутствие SIMILAR_TO.
Вход: существующий экспорт `research_corpus500`, snapshot November 2026,
run `6c9c88c39fee9e81d86ec4200fc08b9e0e5e0c647aa58003b6b6b0c94bdbf27c`.
Проверяются SHA-256 manifest и документов, порядок, 500 уникальных ID,
непересечение корпусов и Corpus200. Provenance и условия OpenAlex наследуются
из экспорта; Gold, CAL и HOLDOUT не используются.

Namespace: только `corpus500_random`, `corpus500_balanced`; smoke имеет отдельные
`corpus500_smoke_*`. Существующие namespace и Corpus200 не изменяются.
Новые контейнеры, скачивание, sampling, training и полный прогон запрещены.

## DESIGN

Параметризовать только namespace в существующей сборке/публикации, оставив
прежние defaults и строгий режим Corpus200. Новые DAG используют отдельный
runner, стабильные каталоги batch-01…batch-10 и checksum-защищённые checkpoint.
Публикация атомарная; CURRENT меняется после read-back; повтор после commit
до файлового checkpoint распознаётся по generation. Внешний namespace
сверяется до/после записи. Индексы имеют отдельные имена и составной ключ
namespace-specific property `<namespace>_key`; векторные индексы не создаются.

Каждый DAG ручной, max_active_runs=1. Одна задача держит общий Airflow pool
на протяжении всех партий; FileLock защищает также прямой запуск. Один
модельный worker, 2 CPU threads; штатные лимиты 8192 MiB / 21600 s на этап.
Каталог checkpoint на Docker volume, отдельный для каждого корпуса/партии. Каждый
этап запускается отдельным unbuffered Python subprocess, как в исходном DAG:
повторная инициализация E5 в одном процессе несовместима с PyTorch interop threads.
Rollback: остановить новый DAG, сохранить PENDING и checkpoint, исправить
причину и повторить запуск. Никаких очисток исторических данных.

Реальный tqdm передаётся построчно с ограничением частоты в Task Logs через
unbuffered subprocess (stdout + stderr); batch, count, %, rate, elapsed и ETA
при известном total. Неизвестный total CC не подменяется выдуманной оценкой.
MLflow/outbox сохраняет длительности этапов, CPU seconds, peak RSS и counts.

## TASKS / TESTS / критерии

1. Manifest/schema/порядок/дубликаты/подмена snapshot: focused contract tests.
2. Два поколения, повтор, отказ между этапами и после commit: regression tests
   и live smoke 2×1 документа в каждом из двух тестовых namespace.
3. Изоляция: exact read-back, cross-namespace=0, внешний hash до/после,
   Corpus200 CURRENT и payload не меняются.
4. Airflow: DagBag без новых import errors; живой smoke task и сохранённый
   Task Log содержат tqdm NER/RE/ER/E5/EC/CC/write/validation.
5. Ресурсы: общий pool=1; второй запуск ожидает; timeout/failure не отмечается
   success; MLflow delivered либо durable queued.
6. Старые focused tests остаются зелёными; полный прогон 1000 NOT RUN.

Smoke бюджет: 4 уникальных документа (2×1 в каждом корпусе); при исправлении
ошибки допускается повтор на тех же 4 документах в новом smoke ID. Один worker,
2 threads, до 30 минут
на документ, без API-вызовов/скачиваний. При ошибке целостности остановиться.
Метрики: точное число объектов по типам в namespace, число уникальных document_id,
0 cross-namespace и SIMILAR_TO; длительности wall/CPU в секундах, RSS в байтах.
Это эксплуатационная проверка, не оценка качества корпуса; доверительные
интервалы и downstream улучшения не заявляются.

## VERIFY / REVIEW / PUBLISH

Команды, версии, результаты PASS/FAIL/BLOCKED/NOT RUN, ограничения и личное
ревью полного diff фиксируются в новом отчёте. Завершённые reports не меняются.
Коммиты локальные; push запрещён текущим запросом пользователя.
